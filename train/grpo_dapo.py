"""Multi-Turn GRPO / DAPO Trainer with Live vLLM LoRA Sync & All 4 Guardrails (Section 5 of SPEC.md).

Guardrails enforced automatically:
  1. Live LoRA weight sync check (`verify_live_lora_sync`): verifies vLLM `LoRARequest` actually
     samples from updated Step-N LoRA weights before training begins (hard-fails if frozen).
  2. Assistant-only loss & KL masking (`env.masking.build_assistant_loss_mask`): zero gradients and
     zero KL penalty on system prompt, Turn-0 diff, assistant headers, and tool outputs.
  3. Zero silent truncation (`assert_zero_truncation`): hard-asserts `truncated_frac == 0.0` every step.
  4. DAPO dynamic zero-variance group filtering: drops all-0 and all-1 groups from the gradient update
     while logging `zero_variance_group_frac`, BUG vs CLEAN rewards, KL, naive-vs-dual reward-hack
     catches, and full step wall-clock breakdown to Mac `/telemetry`.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import os
import random
import shutil
import subprocess
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

from env.masking import (
    assert_zero_truncation,
    build_assistant_loss_mask,
    shift_for_causal_lm,
)
from env.rollout import EpisodeRecord, RolloutEngine, SandboxClient, VLLMLocalGenerator
from env.protocol import MAX_CONTEXT_TOKENS, MAX_TURNS

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


@dataclass
class DAPOFilterResult:
    active_episodes: List[EpisodeRecord]
    advantages: List[float]
    total_groups: int
    zero_var_groups: int
    zero_var_frac: float


def compute_dapo_advantages(
    episodes: List[EpisodeRecord], *, drop_zero_variance: bool = True
) -> DAPOFilterResult:
    """Group episodes by task_id, compute GRPO group-normalized advantages, and apply DAPO filtering."""
    by_task: Dict[str, List[EpisodeRecord]] = defaultdict(list)
    for ep in episodes:
        by_task[ep.task_id].append(ep)

    active_eps: List[EpisodeRecord] = []
    advs: List[float] = []
    total_groups = len(by_task)
    zero_var_groups = 0

    for tid in sorted(by_task.keys()):
        grp = by_task[tid]
        rewards = [float(e.reward) for e in grp]
        mean_r = sum(rewards) / len(rewards)
        var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
        std_r = var_r**0.5
        if std_r < 1e-6:
            zero_var_groups += 1
            if drop_zero_variance:
                continue
            grp_advs = [0.0 for _ in rewards]
        else:
            grp_advs = [(r - mean_r) / (std_r + 1e-8) for r in rewards]

        active_eps.extend(grp)
        advs.extend(grp_advs)

    zv_frac = zero_var_groups / max(1, total_groups)
    return DAPOFilterResult(
        active_episodes=active_eps,
        advantages=advs,
        total_groups=total_groups,
        zero_var_groups=zero_var_groups,
        zero_var_frac=zv_frac,
    )


def schulman_k3_kl(ref_logp, pol_logp):
    """Exact non-negative Schulman k3 KL estimator: exp(ref - pol) - (ref - pol) - 1."""
    import torch

    log_r = ref_logp - pol_logp
    return torch.exp(log_r) - log_r - 1.0


def gpu_mem_gb() -> Tuple[float, float]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    used_mb, total_mb = [float(x.strip()) for x in out.splitlines()[0].split(",")]
    return used_mb / 1024.0, total_mb / 1024.0


def verify_live_lora_sync(llm: Any, model: Any, tmp_dir: Path) -> None:
    """Guardrail #1: Prove vLLM LoRARequest samples from newly updated LoRA weights (not frozen step 0)."""
    import torch
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest

    probe_prompt = "def buggy_sort(xs):\n    return "
    sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=5)

    p0 = tmp_dir / "sync_probe_0"
    p1 = tmp_dir / "sync_probe_1"
    for d in (p0, p1):
        if d.exists():
            shutil.rmtree(d)

    # Save initial LoRA (step 0) and query vLLM top-1 logprob
    model.save_pretrained(p0)
    out0 = llm.generate(
        [probe_prompt],
        sp,
        lora_request=LoRARequest("sync_probe_0", 1, str(p0)),
        use_tqdm=False,
    )[0]
    lp0 = {tok_id: info.logprob for tok_id, info in out0.outputs[0].logprobs[0].items()}

    # Perturb LoRA B weights slightly (temporarily), save as step 1, verify vLLM logprobs shift
    saved_b: Dict[str, Any] = {}
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.requires_grad and "lora_B" in name:
                saved_b[name] = p.detach().clone()
                p.add_(0.05)

    try:
        model.save_pretrained(p1)
        out1 = llm.generate(
            [probe_prompt],
            sp,
            lora_request=LoRARequest("sync_probe_1", 2, str(p1)),
            use_tqdm=False,
        )[0]
        lp1 = {tok_id: info.logprob for tok_id, info in out1.outputs[0].logprobs[0].items()}
    finally:
        # Restore exact initial weights
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in saved_b:
                    p.copy_(saved_b[name])
        shutil.rmtree(p0, ignore_errors=True)
        shutil.rmtree(p1, ignore_errors=True)

    common = set(lp0) & set(lp1)
    max_diff = max((abs(lp0[k] - lp1[k]) for k in common), default=1.0)
    if lp0 == lp1 or max_diff < 1e-4:
        raise RuntimeError(
            f"GUARDRAIL #1 FAILED: vLLM LoRARequest produced identical logprobs after weight update! "
            f"(lp0={lp0}, lp1={lp1})"
        )
    print(f"[PASS] Guardrail #1 (Live vLLM LoRA weight sync): max logprob delta={max_diff:.4f} (> 1e-4)")


def _push_checkpoint(
    adapter_dir: Path,
    *,
    step: int,
    run_id: str,
    hf_repo: str,
    sandbox_url: str,
    sandbox_token: str,
) -> None:
    if hf_repo and os.environ.get("HF_TOKEN"):
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ["HF_TOKEN"])
        api.create_repo(hf_repo, private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(adapter_dir),
            repo_id=hf_repo,
            path_in_repo=f"{run_id}/step_{step}",
        )
        print(f"[ckpt] Pushed step {step} LoRA adapter to HF Hub: {hf_repo}/{run_id}/step_{step}")


async def train_grpo_dapo(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM
    from vllm.lora.request import LoRARequest

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    # 1. Load train-only tasks (hard anti-leakage assertion)
    splits = json.loads(Path(args.splits).read_text(encoding="utf-8"))
    train_repos = set(splits["repos"]["train"])
    val_repos = set(splits["repos"]["val"])
    test_repos = set(splits["repos"]["test"])
    assert train_repos.isdisjoint(val_repos) and train_repos.isdisjoint(test_repos)

    all_tasks = {
        d["task_id"]: d
        for d in (
            json.loads(ln)
            for ln in Path(args.tasks).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        )
    }
    train_tasks = [all_tasks[tid] for tid in splits["task_ids"]["train"] if tid in all_tasks]
    for t in train_tasks:
        assert t["repo_key"] in train_repos
    bug_pool = [t for t in train_tasks if t["is_buggy"]]
    clean_pool = [t for t in train_tasks if not t["is_buggy"]]
    print(f"[rlvr] Loaded train pool: {len(train_tasks)} tasks ({len(bug_pool)} BUG, {len(clean_pool)} CLEAN)")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)

    # 2. Initialize vLLM with prefix caching + sleep mode + live LoRA enabled
    print(f"[rlvr] Starting vLLM ({args.base_model}, enable_lora=True, max_lora_rank={args.lora_r})...")
    llm = LLM(
        model=args.base_model,
        dtype="bfloat16",
        enable_prefix_caching=True,
        enable_sleep_mode=True,
        enable_lora=True,
        max_lora_rank=max(32, args.lora_r),
        max_loras=2,
        gpu_memory_utilization=args.vllm_gpu_util,
        max_model_len=args.max_seq_len + 256,
        enforce_eager=True,
    )

    # Sleep vLLM while loading training policy, then wake for Guardrail #1 sync test
    llm.sleep(level=1)
    torch.cuda.empty_cache()

    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": 0},
    )
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()

    start_step = 1
    if args.resume_from:
        resume_dir = Path(args.resume_from)
        model = PeftModel.from_pretrained(base_model, resume_dir / "adapter", is_trainable=True)
        st = json.loads((resume_dir / "trainer_state.json").read_text())
        start_step = int(st["step"]) + 1
        print(f"[rlvr] Resumed RL LoRA from {resume_dir} -> starting at step {start_step}")
    else:
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(base_model, lora_cfg)
    model.train()

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)

    # 3. Guardrail #1: Verify live vLLM LoRA weight sync BEFORE Step 1
    live_lora_root = Path(args.work_dir) / "live_lora"
    live_lora_root.mkdir(parents=True, exist_ok=True)
    llm.wake_up()
    verify_live_lora_sync(llm, model, live_lora_root)

    if args.only_test_sync:
        print("[PASS] --only-test-sync completed cleanly.")
        return

    ckpt_root = Path(args.output_dir) / args.run_id
    ckpt_root.mkdir(parents=True, exist_ok=True)

    async with SandboxClient(args.sandbox_url, args.sandbox_token, timeout_s=90.0) as sb:
        for step in range(start_step, args.total_steps + 1):
            t_step0 = time.perf_counter()

            # Balanced batch sampling (~65% BUG, ~35% CLEAN per step)
            n_clean = max(1, round(args.tasks_per_step * 0.35))
            n_bug = max(1, args.tasks_per_step - n_clean)
            batch_tasks = rng.sample(bug_pool, min(n_bug, len(bug_pool))) + rng.sample(
                clean_pool, min(n_clean, len(clean_pool))
            )
            rng.shuffle(batch_tasks)

            # Save current RL LoRA adapter for live vLLM rollout sync
            t_sync = time.perf_counter()
            step_lora_dir = live_lora_root / f"step_{step}"
            if step_lora_dir.exists():
                shutil.rmtree(step_lora_dir)
            model.save_pretrained(step_lora_dir)
            # Keep only latest 2 live_lora dirs on disk
            old_dir = live_lora_root / f"step_{step - 2}"
            if old_dir.exists():
                shutil.rmtree(old_dir, ignore_errors=True)

            if step > start_step:
                llm.wake_up()
            lora_req = LoRARequest(f"rl_step_{step}", step + 10, str(step_lora_dir))
            sync_s = time.perf_counter() - t_sync

            # Rollout phase (N tasks x G rollouts in lockstep turns with prefix caching)
            gen = VLLMLocalGenerator(
                llm=llm,
                tokenizer=tokenizer,
                lora_request=lora_req,
                max_model_len=args.max_seq_len,
            )
            engine = RolloutEngine(gen, sb, max_turns=args.max_turns, pytest_timeout_s=10.0)
            episodes, r_stats = await engine.run_batch(
                batch_tasks,
                group_size=args.group_size,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
            )

            # Sleep vLLM before backward pass
            t_sleep = time.perf_counter()
            llm.sleep(level=1)
            torch.cuda.empty_cache()
            sleep_s = time.perf_counter() - t_sleep

            # Metrics across ALL rollouts (before DAPO filtering)
            bug_eps = [e for e in episodes if e.is_buggy]
            clean_eps = [e for e in episodes if not e.is_buggy]
            bug_rew = sum(e.reward for e in bug_eps) / max(1, len(bug_eps))
            clean_rew = sum(e.reward for e in clean_eps) / max(1, len(clean_eps))
            all_rew = sum(e.reward for e in episodes) / max(1, len(episodes))
            inv_rate = sum(e.invalid_calls for e in episodes) / max(1, sum(e.turns for e in episodes))
            naive_fp = sum(1 for e in episodes if e.naive_single_commit_reward > 0.5 and e.reward < 0.5)
            p_sum = sum(sum(e.prompt_tokens_per_turn) for e in episodes)
            c_sum = sum(sum(e.cached_tokens_per_turn) for e in episodes)
            cache_rate = c_sum / max(1, p_sum)

            # DAPO dynamic zero-variance group filtering
            dapo = compute_dapo_advantages(episodes, drop_zero_variance=args.dapo_filter)

            t_bwd = time.perf_counter()
            kl_mean = 0.0
            pg_loss_mean = 0.0
            grad_norm = 0.0
            max_seq_seen = 0

            if dapo.active_episodes:
                masked_batch = [
                    build_assistant_loss_mask(
                        tokenizer,
                        ep.messages,
                        max_seq_len=args.max_seq_len,
                        strict_no_truncation=True,
                    )
                    for ep in dapo.active_episodes
                ]
                # Guardrail #3: hard-assert zero silent truncation
                assert_zero_truncation(masked_batch)
                max_seq_seen = max(m.seq_len for m in masked_batch)

                # Pre-compute frozen pi_ref (disable_adapter -> exact SFT anchor) and old_logps
                # Slice hidden states ONLY at assistant positions BEFORE lm_head (saves ~7 GiB VRAM!)
                ref_lps = []
                old_lps = []
                tensors = []
                with torch.no_grad():
                    for mt in masked_batch:
                        inp_l, lbl_l, msk_l = shift_for_causal_lm(mt.input_ids, mt.loss_mask)
                        inp = torch.tensor([inp_l], device="cuda", dtype=torch.long)
                        labels = torch.tensor(lbl_l, device="cuda", dtype=torch.long)
                        mask_bool = torch.tensor([bool(m) for m in msk_l], device="cuda", dtype=torch.bool)
                        asst_labels = labels[mask_bool]
                        tensors.append((inp, asst_labels, mask_bool))

                        with model.disable_adapter():
                            r_hid = model.base_model.model.model(input_ids=inp).last_hidden_state[0, mask_bool, :]
                            r_logits = model.base_model.model.lm_head(r_hid).float()
                            ref_lps.append(
                                F.log_softmax(r_logits, dim=-1).gather(-1, asst_labels.unsqueeze(-1)).squeeze(-1)
                            )
                        o_hid = model.base_model.model.model(input_ids=inp).last_hidden_state[0, mask_bool, :]
                        o_logits = model.base_model.model.lm_head(o_hid).float()
                        old_lps.append(
                            F.log_softmax(o_logits, dim=-1).gather(-1, asst_labels.unsqueeze(-1)).squeeze(-1)
                        )

                # GRPO/DAPO clipped surrogate + assistant-masked Schulman k3 KL backward pass
                optimizer.zero_grad(set_to_none=True)
                n_act = len(tensors)
                kl_vals: List[float] = []
                pg_vals: List[float] = []
                for (inp, asst_labels, mask_bool), ref_lp, old_lp, adv_val in zip(
                    tensors, ref_lps, old_lps, dapo.advantages
                ):
                    if asst_labels.numel() == 0:
                        continue
                    p_hid = model.base_model.model.model(input_ids=inp).last_hidden_state[0, mask_bool, :]
                    pol_logits = model.base_model.model.lm_head(p_hid).float()
                    pol_lp = F.log_softmax(pol_logits, dim=-1).gather(-1, asst_labels.unsqueeze(-1)).squeeze(-1)

                    ratio = torch.exp(pol_lp - old_lp)
                    # Asymmetric DAPO clip-higher: [1 - clip_low, 1 + clip_high]
                    clipped = torch.clamp(ratio, 1.0 - args.clip_low, 1.0 + args.clip_high)
                    pg_loss = -torch.minimum(ratio * adv_val, clipped * adv_val).mean()

                    kl_loss = schulman_k3_kl(ref_lp, pol_lp).mean()

                    loss = (pg_loss + args.kl_beta * kl_loss) / n_act
                    loss.backward()
                    pg_vals.append(float(pg_loss.item()))
                    kl_vals.append(float(kl_loss.item()))

                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                kl_mean = sum(kl_vals) / len(kl_vals)
                pg_loss_mean = sum(pg_vals) / len(pg_vals)

            bwd_s = time.perf_counter() - t_bwd
            step_total_s = time.perf_counter() - t_step0
            smi_used, smi_total = gpu_mem_gb()

            print(
                f"[rlvr] step={step}/{args.total_steps} | rew={all_rew:.3f} (bug={bug_rew:.3f}, clean={clean_rew:.3f}) | "
                f"zv_grp={dapo.zero_var_frac:.2f} ({dapo.zero_var_groups}/{dapo.total_groups}) | "
                f"kl={kl_mean:.5f} | gnorm={grad_norm:.3f} | inv={inv_rate:.3f} | "
                f"cache={cache_rate:.2f} | naive_fp={naive_fp} | max_len={max_seq_seen} | "
                f"vram={smi_used:.1f}/{smi_total:.0f}G | "
                f"t={step_total_s:.1f}s (gen={r_stats.gen_s:.1f}s tool={r_stats.tool_s:.1f}s ver={r_stats.verify_s:.1f}s bwd={bwd_s:.1f}s)"
            )

            # Mirror telemetry JSONL to Mac every step
            try:
                await sb._post_retry(
                    "/telemetry",
                    {
                        "run_id": args.run_id,
                        "step": step,
                        "metrics": {
                            "reward_mean": round(all_rew, 4),
                            "bug_reward_mean": round(bug_rew, 4),
                            "clean_reward_mean": round(clean_rew, 4),
                            "zero_variance_group_frac": round(dapo.zero_var_frac, 4),
                            "active_trajectories": len(dapo.active_episodes),
                            "kl": round(kl_mean, 6),
                            "pg_loss": round(pg_loss_mean, 5),
                            "grad_norm": round(grad_norm, 4),
                            "invalid_tool_rate": round(inv_rate, 4),
                            "prefix_cache_hit_rate": round(cache_rate, 4),
                            "naive_single_commit_fp": naive_fp,
                            "max_seq_len": max_seq_seen,
                            "truncated_frac": 0.0,
                            "vram_gb": round(smi_used, 2),
                            "sync_s": round(sync_s, 2),
                            "gen_s": r_stats.gen_s,
                            "tool_s": r_stats.tool_s,
                            "verify_s": r_stats.verify_s,
                            "sleep_s": round(sleep_s, 2),
                            "bwd_s": round(bwd_s, 2),
                            "step_total_s": round(step_total_s, 2),
                        },
                    },
                )
            except Exception as e:
                print(f"[warn] telemetry mirror failed: {e}")

            # Periodic off-Colab checkpoint save
            if step % args.save_every == 0 or step == args.total_steps:
                s_dir = ckpt_root / f"step_{step}"
                a_dir = s_dir / "adapter"
                a_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(a_dir)
                (s_dir / "trainer_state.json").write_text(
                    json.dumps({"step": step, "run_id": args.run_id, "base_model": args.base_model}, indent=2)
                )
                print(f"[ckpt] Saved local step {step} -> {s_dir}")
                _push_checkpoint(
                    a_dir,
                    step=step,
                    run_id=args.run_id,
                    hf_repo=args.hf_repo,
                    sandbox_url=args.sandbox_url,
                    sandbox_token=args.sandbox_token,
                )

    del model, base_model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    print("[rlvr] Training complete.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-turn GRPO/DAPO RLVR trainer")
    parser.add_argument("--base-model", default="models/qwen7b_sft_v2_merged")
    parser.add_argument("--tasks", default="data/tasks.jsonl")
    parser.add_argument("--splits", default="data/splits.json")
    parser.add_argument("--run-id", default="grpo_dapo_v1")
    parser.add_argument("--output-dir", default="checkpoints/rlvr")
    parser.add_argument("--work-dir", default="/tmp/repro_rl_work")
    parser.add_argument("--resume-from", default="")
    parser.add_argument("--total-steps", type=int, default=150)
    parser.add_argument("--tasks-per-step", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--max-turns", type=int, default=MAX_TURNS)
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--max-seq-len", type=int, default=MAX_CONTEXT_TOKENS)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--kl-beta", type=float, default=0.04)
    parser.add_argument("--clip-low", type=float, default=0.2)
    parser.add_argument("--clip-high", type=float, default=0.28)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--vllm-gpu-util", type=float, default=0.45)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--no-dapo-filter", dest="dapo_filter", action="store_false")
    parser.add_argument("--only-test-sync", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hf-repo", default=os.environ.get("HF_CKPT_REPO", ""))
    parser.add_argument("--sandbox-url", default=os.environ.get("SANDBOX_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--sandbox-token", default=os.environ.get("SANDBOX_TOKEN", ""))
    args = parser.parse_args()
    asyncio.run(train_grpo_dapo(args))


if __name__ == "__main__":
    main()
