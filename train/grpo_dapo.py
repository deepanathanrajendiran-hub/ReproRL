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
import math
import os
import random
import shutil
import subprocess
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx

from env.masking import (
    assert_gen_train_equivalence,
    assert_zero_truncation,
    build_assistant_loss_mask,
    shift_for_causal_lm,
)
from env.protocol import MAX_CONTEXT_TOKENS, MAX_TURNS, assert_format_tokens_trained
from env.rollout import EpisodeRecord, RolloutEngine, SandboxClient, VLLMLocalGenerator
from train.model_utils import (
    assert_text_only_lora,
    build_lora_config,
    build_vllm_kwargs,
    compute_assistant_logits,
    inspect_text_linear_modules,
    load_trainable_model,
)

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

    log_r = torch.clamp(ref_logp - pol_logp, -20.0, 20.0)
    return torch.exp(log_r) - log_r - 1.0


def compute_scheduled_lr(
    step: int,
    total_steps: int,
    base_lr: float,
    *,
    lr_min: float = 0.0,
    schedule: str = "constant",
    warmup_steps: int = 0,
) -> float:
    """Compute step learning rate (1-indexed step) with optional linear warmup and cosine decay."""
    if warmup_steps > 0 and step <= warmup_steps:
        return float(base_lr) * (float(step) / float(warmup_steps))
    if schedule == "constant":
        return float(base_lr)
    if schedule == "cosine":
        anchor = max(1, int(warmup_steps))
        denom = max(1, int(total_steps) - anchor)
        prog = min(1.0, max(0.0, (step - anchor) / denom))
        return float(lr_min) + 0.5 * (float(base_lr) - float(lr_min)) * (1.0 + math.cos(math.pi * prog))
    raise ValueError(f"Unknown lr schedule: {schedule}")


def compute_verdict_mix(
    episodes: Sequence[EpisodeRecord], *, max_turns: int = MAX_TURNS
) -> Dict[str, float]:
    """Compute per-label verdict breakdown including early vs forced-turn CLEAN-on-BUG drift metrics."""
    bug_eps = [e for e in episodes if e.is_buggy]
    clean_eps = [e for e in episodes if not e.is_buggy]

    b_n = len(bug_eps)
    b_win = sum(1 for e in bug_eps if e.reward > 0.5)
    b_called_bug = sum(1 for e in bug_eps if e.verdict == "BUG")
    b_called_clean = sum(1 for e in bug_eps if e.verdict == "CLEAN")
    b_early_clean = sum(1 for e in bug_eps if e.verdict == "CLEAN" and e.turns <= max_turns)
    b_forced_clean = sum(1 for e in bug_eps if e.verdict == "CLEAN" and e.turns > max_turns)
    b_timeout = sum(1 for e in bug_eps if e.verdict not in ("BUG", "CLEAN"))

    c_n = len(clean_eps)
    c_win = sum(1 for e in clean_eps if e.reward > 0.5)
    c_called_bug = sum(1 for e in clean_eps if e.verdict == "BUG")
    c_timeout = sum(1 for e in clean_eps if e.verdict not in ("BUG", "CLEAN"))

    return {
        "bug_called_bug_frac": round(b_called_bug / max(1, b_n), 4),
        "bug_precision": round(b_win / max(1, b_called_bug), 4),
        "bug_called_clean_frac": round(b_called_clean / max(1, b_n), 4),
        "bug_early_clean_frac": round(b_early_clean / max(1, b_n), 4),
        "bug_forced_clean_frac": round(b_forced_clean / max(1, b_n), 4),
        "bug_timeout_frac": round(b_timeout / max(1, b_n), 4),
        "clean_called_clean_frac": round(c_win / max(1, c_n), 4),
        "clean_called_bug_frac": round(c_called_bug / max(1, c_n), 4),
        "clean_timeout_frac": round(c_timeout / max(1, c_n), 4),
    }


class EpochTaskSampler:
    """Epoch-shuffled without-replacement sampler with exact resume state and optional all-1 cooldown."""

    def __init__(self, pool: Sequence[Dict[str, Any]], rng: random.Random) -> None:
        self._pool = list(pool)
        self._by_id: Dict[str, Dict[str, Any]] = {
            str(item.get("task_id", id(item))): item for item in self._pool
        }
        self._rng = rng
        self._queue: List[Dict[str, Any]] = []
        self._all_one_streak: Dict[str, int] = {}
        self._skip_next: set[str] = set()

    def sample(self, k: int) -> List[Dict[str, Any]]:
        if not self._pool or k <= 0:
            return []
        picked: List[Dict[str, Any]] = []
        picked_ids: set[str] = set()
        target = min(k, len(self._pool))
        while len(picked) < target:
            if not self._queue:
                self._queue = list(self._pool)
                self._rng.shuffle(self._queue)
            item = self._queue.pop()
            tid = str(item.get("task_id", id(item)))
            if tid in self._skip_next:
                self._skip_next.discard(tid)
                continue
            if tid in picked_ids:
                self._queue.insert(0, item)
                continue
            picked_ids.add(tid)
            picked.append(item)
        return picked

    def record_outcomes(
        self, task_rewards: Dict[str, Sequence[float]], *, all_one_cooldown_streak: int = 0
    ) -> None:
        """Track consecutive all-1 outcomes; if streak reaches threshold, cool task down for 1 draw."""
        for tid, rewards in task_rewards.items():
            if tid not in self._by_id or not rewards:
                continue
            if all(float(r) > 0.5 for r in rewards):
                nxt = self._all_one_streak.get(tid, 0) + 1
                if all_one_cooldown_streak > 0 and nxt >= all_one_cooldown_streak:
                    self._skip_next.add(tid)
                    self._all_one_streak[tid] = 0
                else:
                    self._all_one_streak[tid] = nxt
            else:
                self._all_one_streak[tid] = 0
                self._skip_next.discard(tid)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "queue_ids": [str(item.get("task_id", id(item))) for item in self._queue],
            "all_one_streak": dict(self._all_one_streak),
            "skip_next": sorted(self._skip_next),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        q_ids = state.get("queue_ids", [])
        self._queue = [self._by_id[tid] for tid in q_ids if tid in self._by_id]
        self._all_one_streak = {
            str(k): int(v) for k, v in state.get("all_one_streak", {}).items() if str(k) in self._by_id
        }
        self._skip_next = {str(tid) for tid in state.get("skip_next", []) if str(tid) in self._by_id}


def compute_lora_delta_w_fro(
    pairs: Sequence[Tuple[Any, Any]], *, scale: float
) -> float:
    """Exact Frobenius norm sqrt(sum ||scale * (B @ A)||_F^2) via low-rank trace identity.

    Uses `||scale * (B @ A)||_F^2 = scale^2 * tr((B^T B)(A A^T))`, multiplying only `(r, r)` matrices
    with zero dense `(out, in)` materialization.
    """
    import torch

    sq_sum = 0.0
    scale_sq = float(scale) ** 2
    with torch.no_grad():
        for a_mat, b_mat in pairs:
            a_f = a_mat.detach().float()
            b_f = b_mat.detach().float()
            btb = b_f.T @ b_f
            aat = a_f @ a_f.T
            sq_sum += scale_sq * float((btb * aat).sum().item())
    return math.sqrt(max(0.0, sq_sum))


def snapshot_trainable_params(model: Any) -> Dict[str, Any]:
    """Return detached float32 CPU snapshots of all trainable parameters for movement tracking."""
    return {
        name: p.detach().float().cpu().clone()
        for name, p in model.named_parameters()
        if p.requires_grad
    }


def compute_adapter_movement(
    model: Any,
    init_params: Dict[str, Any],
    prev_params: Dict[str, Any],
    *,
    lora_scale: float,
) -> Dict[str, float]:
    """Measure total adapter displacement from init, single-step delta, lora_B norm, and exact ||ΔW||_F."""
    import torch

    init_sq = 0.0
    step_sq = 0.0
    b_sq = 0.0
    lora_a: Dict[str, Any] = {}
    lora_b: Dict[str, Any] = {}

    with torch.no_grad():
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            cur = p.detach().float().cpu()
            if name in init_params:
                d_init = cur - init_params[name]
                init_sq += float((d_init * d_init).sum().item())
            if name in prev_params:
                d_step = cur - prev_params[name]
                step_sq += float((d_step * d_step).sum().item())
            prev_params[name] = cur

            if ".lora_A." in name:
                prefix = name.split(".lora_A.", 1)[0]
                lora_a[prefix] = p
            elif ".lora_B." in name:
                prefix = name.split(".lora_B.", 1)[0]
                lora_b[prefix] = p
                b_sq += float((cur * cur).sum().item())

    pairs = [(lora_a[k], lora_b[k]) for k in lora_a if k in lora_b]
    dw_fro = compute_lora_delta_w_fro(pairs, scale=lora_scale)
    return {
        "adapter_l2": round(math.sqrt(max(0.0, init_sq)), 6),
        "lora_b_l2": round(math.sqrt(max(0.0, b_sq)), 6),
        "step_delta_l2": round(math.sqrt(max(0.0, step_sq)), 6),
        "effective_delta_w_fro": round(dw_fro, 6),
    }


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


def _sleep_vllm(llm: Any) -> None:
    """Reset prefix cache (if supported) before sleeping vLLM so APC + sleep never desync."""
    import torch

    if hasattr(llm, "reset_prefix_cache"):
        try:
            llm.reset_prefix_cache()
        except Exception:
            pass
    llm.sleep(level=1)
    torch.cuda.empty_cache()


def _verify_single_step_backward_and_template(
    model: Any, tokenizer: Any, *, smoke_seq_len: int = 12288
) -> None:
    """Smoke-test Qwen3.5/Qwen2.5 template equivalence, backbone slicing, and a realistic 12k GRPO backward."""
    import importlib.util
    import torch
    import torch.nn.functional as F

    has_fla = importlib.util.find_spec("fla") is not None
    has_cc1d = importlib.util.find_spec("causal_conv1d") is not None
    print(f"[rlvr] Fast kernels: flash-linear-attention={has_fla}, causal-conv1d={has_cc1d}")

    sample_msgs = [
        {"role": "system", "content": "You are a code review agent."},
        {"role": "user", "content": "Repository: demo\nPR Diff:\n- return a + b\n+ return a - b"},
        {
            "role": "assistant",
            "content": (
                "<think>\nCheck the function before testing.\n</think>\n"
                '<action>{"name":"read_file","args":{"path":"a.py","start_line":1,"end_line":20}}</action>'
            ),
        },
        {"role": "user", "content": "[read_file output]\n1: def f(a, b): return a - b"},
        {
            "role": "assistant",
            "content": (
                "<think>\nThe diff inverted + to -.\n</think>\n"
                '<action>{"name":"submit","args":{"verdict":"BUG","test_code":"def test_f(): assert f(1,2)==3"}}</action>'
            ),
        },
    ]
    mt = assert_gen_train_equivalence(tokenizer, sample_msgs, max_seq_len=MAX_CONTEXT_TOKENS)
    inp_l, lbl_l, msk_l = shift_for_causal_lm(mt.input_ids, mt.loss_mask)
    inp = torch.tensor([inp_l], device="cuda", dtype=torch.long)
    labels = torch.tensor(lbl_l, device="cuda", dtype=torch.long)
    mask_bool = torch.tensor([bool(m) for m in msk_l], device="cuda", dtype=torch.bool)
    asst_labels = labels[mask_bool]

    with torch.no_grad(), model.disable_adapter():
        ref_logits = compute_assistant_logits(model, inp, mask_bool)
        ref_lp = F.log_softmax(ref_logits, dim=-1).gather(-1, asst_labels.unsqueeze(-1)).squeeze(-1)

    pol_logits = compute_assistant_logits(model, inp, mask_bool)
    pol_lp = F.log_softmax(pol_logits, dim=-1).gather(-1, asst_labels.unsqueeze(-1)).squeeze(-1)
    kl0 = float(schulman_k3_kl(ref_lp, pol_lp).mean().item())
    loss = F.cross_entropy(pol_logits, asst_labels, reduction="mean")
    loss.backward()
    grad_nonzero = sum(
        1 for p in model.parameters() if p.requires_grad and p.grad is not None and p.grad.abs().sum().item() > 0
    )
    model.zero_grad(set_to_none=True)
    if grad_nonzero == 0:
        raise RuntimeError("Smoke backward produced zero non-zero LoRA gradients!")
    print(
        f"[PASS] Template + Backbone + Backward smoke: seq_len={mt.seq_len}, asst_toks={mt.assistant_tokens}, "
        f"init_kl={kl0:.6f}, loss={float(loss.item()):.4f}, nonzero_lora_grads={grad_nonzero}"
    )

    if smoke_seq_len > 0:
        # Realistic GRPO single-trajectory stress test at `smoke_seq_len` (~12k tokens, ~1800 asst tokens)
        torch.cuda.reset_peak_memory_stats()
        t_long = time.perf_counter()
        pad_seq = list(inp_l)
        pad_lbl = list(lbl_l)
        pad_msk = list(msk_l)
        while len(pad_seq) < smoke_seq_len:
            pad_seq.extend(inp_l)
            pad_lbl.extend(lbl_l)
            pad_msk.extend(msk_l)
        pad_seq = pad_seq[:smoke_seq_len]
        pad_lbl = pad_lbl[:smoke_seq_len]
        # Keep realistic assistant token fraction (~15%, ~1800 tokens)
        pad_msk = [m if i >= smoke_seq_len - 3600 else 0 for i, m in enumerate(pad_msk[:smoke_seq_len])]
        if sum(pad_msk) == 0:
            pad_msk[-64:] = [1] * 64

        l_inp = torch.tensor([pad_seq], device="cuda", dtype=torch.long)
        l_lbl = torch.tensor(pad_lbl, device="cuda", dtype=torch.long)
        l_msk = torch.tensor([bool(m) for m in pad_msk], device="cuda", dtype=torch.bool)
        l_asst = l_lbl[l_msk]

        with torch.no_grad():
            with model.disable_adapter():
                r_lp = F.log_softmax(compute_assistant_logits(model, l_inp, l_msk), dim=-1).gather(
                    -1, l_asst.unsqueeze(-1)
                ).squeeze(-1)
            o_lp = F.log_softmax(compute_assistant_logits(model, l_inp, l_msk), dim=-1).gather(
                -1, l_asst.unsqueeze(-1)
            ).squeeze(-1)

        p_lp = F.log_softmax(compute_assistant_logits(model, l_inp, l_msk), dim=-1).gather(
            -1, l_asst.unsqueeze(-1)
        ).squeeze(-1)
        ratio = torch.exp(p_lp - o_lp)
        pg_loss = -torch.minimum(ratio * 1.0, torch.clamp(ratio, 0.8, 1.28) * 1.0).mean()
        kl_loss = schulman_k3_kl(r_lp, p_lp).mean()
        (pg_loss + 0.04 * kl_loss).backward()
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        long_dt = time.perf_counter() - t_long
        peak_alloc_gb = torch.cuda.max_memory_allocated() / (1024**3)
        smi_used, smi_total = gpu_mem_gb()
        del l_inp, l_lbl, l_msk, l_asst, r_lp, o_lp, p_lp, ratio, pg_loss, kl_loss
        torch.cuda.empty_cache()
        print(
            f"[PASS] Long-seq GRPO step benchmark: seq_len={smoke_seq_len}, asst_toks={sum(pad_msk)}, "
            f"ref+old+pol+bwd={long_dt:.2f}s | peak_torch={peak_alloc_gb:.2f} GiB | "
            f"nvidia_smi={smi_used:.1f}/{smi_total:.0f} GiB"
        )


async def train_grpo_dapo(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F
    from peft import PeftModel, get_peft_model
    from transformers import AutoTokenizer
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
    val_tasks = [all_tasks[tid] for tid in splits["task_ids"]["val"] if tid in all_tasks]
    for t in val_tasks:
        assert t["repo_key"] in val_repos
    bug_pool = [t for t in train_tasks if t["is_buggy"]]
    clean_pool = [t for t in train_tasks if not t["is_buggy"]]
    print(
        f"[rlvr] Loaded train pool: {len(train_tasks)} tasks ({len(bug_pool)} BUG, {len(clean_pool)} CLEAN) | "
        f"val pool: {len(val_tasks)} tasks"
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if hasattr(tokenizer, "get_added_vocab"):
        assert_format_tokens_trained(tokenizer)

    _, total_gpu_gb = gpu_mem_gb()
    cpu_offload = args.cpu_offload_policy or (total_gpu_gb < 60.0 and not args.no_cpu_offload_policy)
    print(f"[rlvr] GPU total={total_gpu_gb:.1f} GiB | cpu_offload_policy={cpu_offload}")

    # 2. Initialize vLLM with prefix caching + sleep mode + live LoRA enabled
    print(f"[rlvr] Starting vLLM ({args.base_model}, enable_lora=True, max_lora_rank={args.lora_r})...")
    vllm_kwargs = build_vllm_kwargs(
        args.base_model,
        max_model_len=args.max_seq_len + 256,
        gpu_memory_utilization=args.vllm_gpu_util,
        enable_prefix_caching=not args.disable_prefix_caching,
        enable_sleep_mode=True,
        enable_lora=True,
        max_lora_rank=max(32, args.lora_r),
        max_loras=4,
    )
    llm = LLM(**vllm_kwargs)
    vllm_asleep = False

    def _ensure_vllm_asleep() -> float:
        nonlocal vllm_asleep
        if vllm_asleep:
            return 0.0
        t0 = time.perf_counter()
        _sleep_vllm(llm)
        vllm_asleep = True
        return time.perf_counter() - t0

    def _ensure_vllm_awake() -> float:
        nonlocal vllm_asleep
        if not vllm_asleep:
            return 0.0
        t0 = time.perf_counter()
        if cpu_offload:
            model.to("cpu")
        torch.cuda.empty_cache()
        llm.wake_up()
        vllm_asleep = False
        return time.perf_counter() - t0

    # Sleep vLLM while loading training policy, then wake for Guardrail #1 sync test
    _ensure_vllm_asleep()

    base_model = load_trainable_model(args.base_model, device_map={"": 0})
    print(f"[rlvr] Text linear modules: {inspect_text_linear_modules(base_model)}")

    start_step = 1
    resume_dir: Optional[Path] = None
    if args.resume_from and args.init_from:
        raise ValueError("Pass only one of --resume-from or --init-from")
    if args.resume_from:
        resume_dir = Path(args.resume_from)
        model = PeftModel.from_pretrained(base_model, resume_dir / "adapter", is_trainable=True)
        st = json.loads((resume_dir / "trainer_state.json").read_text())
        start_step = int(st["step"]) + 1
        print(f"[rlvr] Resumed RL LoRA from {resume_dir} -> starting at step {start_step}")
    elif args.init_from:
        init_dir = Path(args.init_from)
        adapter_src = init_dir / "adapter" if (init_dir / "adapter").exists() else init_dir
        model = PeftModel.from_pretrained(base_model, adapter_src, is_trainable=True)
        print(f"[rlvr] Warm-started fresh run '{args.run_id}' from LoRA {adapter_src} -> starting at step 1")
    else:
        lora_cfg = build_lora_config(
            base_model,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            include_linear_attn=args.lora_include_linear_attn,
        )
        model = get_peft_model(base_model, lora_cfg)
    model.train()
    attached = assert_text_only_lora(model)

    active_peft_cfg = model.peft_config.get("default")
    eff_r = int(getattr(active_peft_cfg, "r", args.lora_r))
    eff_alpha = float(getattr(active_peft_cfg, "lora_alpha", args.lora_alpha))
    lora_scale = eff_alpha / max(1, eff_r)

    n_bug_step = (
        args.bug_tasks_per_step
        if args.bug_tasks_per_step > 0
        else max(1, args.tasks_per_step - max(1, round(args.tasks_per_step * 0.35)))
    )
    n_clean_step = (
        args.clean_tasks_per_step
        if args.clean_tasks_per_step > 0
        else max(1, round(args.tasks_per_step * 0.35))
    )
    bug_g = args.bug_group_size if args.bug_group_size > 0 else args.group_size
    clean_g = args.clean_group_size if args.clean_group_size > 0 else args.group_size
    val_g = args.val_group_size if args.val_group_size > 0 else 8
    end_step = (
        min(args.total_steps, args.stop_after_step)
        if args.stop_after_step > 0
        else args.total_steps
    )

    trainable = [p for p in model.parameters() if p.requires_grad]
    print(
        f"[rlvr] LoRA r={eff_r} alpha={eff_alpha:g} (scale={lora_scale:g}) | attached={attached} | "
        f"trainable={sum(p.numel() for p in trainable)/1e6:.2f}M params | "
        f"lr={args.lr:g} ({args.lr_schedule}, min={args.lr_min:g}, warmup={args.warmup_steps}) "
        f"kl_beta={args.kl_beta:g} ppo_epochs={args.ppo_epochs} | "
        f"batch={n_bug_step}x{bug_g} BUG + {n_clean_step}x{clean_g} CLEAN ({n_bug_step*bug_g + n_clean_step*clean_g} eps/step) | "
        f"steps={start_step}..{end_step}/{args.total_steps}"
    )
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
    if resume_dir is not None:
        opt_path = resume_dir / "optimizer.pt"
        if opt_path.exists():
            optimizer.load_state_dict(torch.load(opt_path, map_location="cuda", weights_only=False))
            for pg in optimizer.param_groups:
                pg["lr"] = args.lr
            print(f"[rlvr] Restored AdamW optimizer state from {opt_path} (lr={args.lr:g})")
        rng_path = resume_dir / "rng_state.json"
        if rng_path.exists():
            rs = json.loads(rng_path.read_text(encoding="utf-8"))
            rng.setstate((rs["version"], tuple(rs["internalstate"]), rs["gauss_next"]))
            print(f"[rlvr] Restored task sampler RNG state from {rng_path}")

    # Verify template equivalence + backbone slicing + backward pass (and 12k benchmark on --only-test-sync)
    _verify_single_step_backward_and_template(
        model,
        tokenizer,
        smoke_seq_len=args.smoke_seq_len if args.only_test_sync else 0,
    )

    # 3. Guardrail #1: Verify live vLLM LoRA weight sync BEFORE Step 1
    live_lora_root = Path(args.work_dir) / "live_lora"
    live_lora_root.mkdir(parents=True, exist_ok=True)
    _ensure_vllm_awake()
    verify_live_lora_sync(llm, model, live_lora_root)

    if args.only_test_sync:
        smi_used, smi_total = gpu_mem_gb()
        print(f"[PASS] --only-test-sync completed cleanly (vram={smi_used:.1f}/{smi_total:.0f}G).")
        return

    ckpt_root = Path(args.output_dir) / args.run_id
    ckpt_root.mkdir(parents=True, exist_ok=True)

    # Snapshot initial & rolling LoRA params for exact per-step movement tracking (CPU float32, ~116 MB)
    init_params = snapshot_trainable_params(model)
    prev_params = {k: v.clone() for k, v in init_params.items()}
    bug_sampler = EpochTaskSampler(bug_pool, rng)
    clean_sampler = EpochTaskSampler(clean_pool, rng)
    if resume_dir is not None:
        sampler_path = resume_dir / "sampler_state.json"
        if sampler_path.exists():
            ss = json.loads(sampler_path.read_text(encoding="utf-8"))
            bug_sampler.load_state_dict(ss.get("bug", {}))
            clean_sampler.load_state_dict(ss.get("clean", {}))
            print(
                f"[rlvr] Restored exact task sampler queues from {sampler_path} "
                f"(bug_q={len(bug_sampler._queue)}, clean_q={len(clean_sampler._queue)})"
            )
    last_opt_ckpt: Optional[Path] = None
    early_clean_warn_streak = 0

    async with SandboxClient(args.sandbox_url, args.sandbox_token, timeout_s=90.0) as sb:
        for step in range(start_step, end_step + 1):
            t_step0 = time.perf_counter()

            step_lr = compute_scheduled_lr(
                step,
                args.total_steps,
                args.lr,
                lr_min=args.lr_min,
                schedule=args.lr_schedule,
                warmup_steps=args.warmup_steps,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = step_lr

            batch_tasks = bug_sampler.sample(n_bug_step) + clean_sampler.sample(n_clean_step)
            rng.shuffle(batch_tasks)
            batch_group_sizes = [bug_g if t["is_buggy"] else clean_g for t in batch_tasks]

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

            _ensure_vllm_awake()
            lora_req = LoRARequest(f"rl_step_{step}", step + 10, str(step_lora_dir))
            sync_s = time.perf_counter() - t_sync

            # Rollout phase (N tasks x per-task G rollouts in lockstep turns with prefix caching)
            gen = VLLMLocalGenerator(
                llm=llm,
                tokenizer=tokenizer,
                lora_request=lora_req,
                max_model_len=args.max_seq_len,
            )
            engine = RolloutEngine(gen, sb, max_turns=args.max_turns, pytest_timeout_s=10.0)
            episodes, r_stats = await engine.run_batch(
                batch_tasks,
                group_sizes=batch_group_sizes,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
            )

            # Update lightweight online cooldown tracker (CLEAN only when enabled; BUG tasks never dropped)
            if args.clean_all_one_cooldown > 0:
                clean_outcomes: Dict[str, List[float]] = defaultdict(list)
                for ep in episodes:
                    if not ep.is_buggy:
                        clean_outcomes[ep.task_id].append(float(ep.reward))
                clean_sampler.record_outcomes(
                    clean_outcomes, all_one_cooldown_streak=args.clean_all_one_cooldown
                )

            # Sleep vLLM before backward pass
            sleep_s = _ensure_vllm_asleep()
            if cpu_offload:
                model.to("cuda")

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
            kl_pre = 0.0
            pg_loss_mean = 0.0
            grad_norm = 0.0
            ratio_clip_frac = 0.0
            max_seq_seen = 0

            if dapo.active_episodes:
                # Drop trailing non-assistant observations (after the last assistant turn, causal mask=0)
                # so CONTEXT_LIMIT/TIMEOUT episodes never inflate seq_len past max_seq_len.
                def _trim_trailing_user(msgs: List[Dict[str, str]]) -> List[Dict[str, str]]:
                    end = len(msgs)
                    while end > 0 and msgs[end - 1].get("role") != "assistant":
                        end -= 1
                    return msgs[:end] if end > 0 else msgs

                # Hard gen-vs-train prefix equivalence + Guardrail #3 zero-truncation check on every episode
                masked_batch = [
                    assert_gen_train_equivalence(
                        tokenizer,
                        _trim_trailing_user(ep.messages),
                        expected_prompt_lens=ep.prompt_tokens_per_turn or None,
                        max_seq_len=args.max_seq_len,
                    )
                    for ep in dapo.active_episodes
                ]
                assert_zero_truncation(masked_batch)
                max_seq_seen = max(m.seq_len for m in masked_batch)

                # Pre-compute frozen pi_ref ONCE (disable_adapter -> exact initial policy anchor).
                # Slice hidden states ONLY at assistant positions BEFORE lm_head (saves ~7 GiB VRAM!).
                # `old_lps` is captured from ppo_ep==0 (lora_dropout=0.0 -> exact match, saves 1 full fwd pass!).
                ref_lps = []
                tensors = []
                with torch.no_grad(), model.disable_adapter():
                    for mt in masked_batch:
                        inp_l, lbl_l, msk_l = shift_for_causal_lm(mt.input_ids, mt.loss_mask)
                        inp = torch.tensor([inp_l], device="cuda", dtype=torch.long)
                        labels = torch.tensor(lbl_l, device="cuda", dtype=torch.long)
                        mask_bool = torch.tensor([bool(m) for m in msk_l], device="cuda", dtype=torch.bool)
                        asst_labels = labels[mask_bool]
                        tensors.append((inp, asst_labels, mask_bool))

                        r_logits = compute_assistant_logits(model, inp, mask_bool)
                        ref_lps.append(
                            F.log_softmax(r_logits, dim=-1).gather(-1, asst_labels.unsqueeze(-1)).squeeze(-1)
                        )

                # Multi-epoch GRPO/DAPO clipped surrogate + assistant-masked Schulman k3 KL backward pass
                n_act = len(tensors)
                n_epochs = max(1, int(args.ppo_epochs))
                old_lps: List[Optional[Any]] = [None] * n_act
                gnorms: List[float] = []

                for ppo_ep in range(n_epochs):
                    optimizer.zero_grad(set_to_none=True)
                    kl_vals: List[float] = []
                    pg_vals: List[float] = []
                    clipped_toks = 0
                    total_asst_toks = 0

                    for idx, ((inp, asst_labels, mask_bool), ref_lp, adv_val) in enumerate(
                        zip(tensors, ref_lps, dapo.advantages)
                    ):
                        if asst_labels.numel() == 0:
                            continue
                        pol_logits = compute_assistant_logits(model, inp, mask_bool)
                        pol_lp = F.log_softmax(pol_logits, dim=-1).gather(-1, asst_labels.unsqueeze(-1)).squeeze(-1)

                        if ppo_ep == 0:
                            old_lp = pol_lp.detach()
                            old_lps[idx] = old_lp
                        else:
                            old_lp = old_lps[idx]

                        ratio = torch.exp(torch.clamp(pol_lp - old_lp, -20.0, 20.0))
                        # Asymmetric DAPO clip-higher: [1 - clip_low, 1 + clip_high]
                        lo, hi = 1.0 - args.clip_low, 1.0 + args.clip_high
                        clipped = torch.clamp(ratio, lo, hi)
                        pg_loss = -torch.minimum(ratio * adv_val, clipped * adv_val).mean()
                        kl_loss = schulman_k3_kl(ref_lp, pol_lp).mean()

                        if ppo_ep > 0:
                            with torch.no_grad():
                                if adv_val > 0:
                                    clipped_toks += int((ratio > hi).sum().item())
                                elif adv_val < 0:
                                    clipped_toks += int((ratio < lo).sum().item())
                                total_asst_toks += int(asst_labels.numel())

                        loss = (pg_loss + args.kl_beta * kl_loss) / n_act
                        loss.backward()
                        pg_vals.append(float(pg_loss.item()))
                        kl_vals.append(float(kl_loss.item()))

                    gnorms.append(float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item()))
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    ep_kl = sum(kl_vals) / max(1, len(kl_vals))
                    if ppo_ep == 0:
                        kl_pre = ep_kl
                    kl_mean = ep_kl
                    pg_loss_mean = sum(pg_vals) / max(1, len(pg_vals))
                    ratio_clip_frac = (clipped_toks / total_asst_toks) if total_asst_toks > 0 else 0.0

                grad_norm = sum(gnorms) / max(1, len(gnorms))
                del tensors, ref_lps, old_lps
                torch.cuda.empty_cache()

            move = compute_adapter_movement(model, init_params, prev_params, lora_scale=lora_scale)
            bwd_s = time.perf_counter() - t_bwd
            step_total_s = time.perf_counter() - t_step0
            smi_used, smi_total = gpu_mem_gb()

            mix = compute_verdict_mix(episodes, max_turns=args.max_turns)
            if mix["bug_early_clean_frac"] > 0.20:
                early_clean_warn_streak += 1
            else:
                early_clean_warn_streak = 0

            print(
                f"[rlvr] step={step}/{args.total_steps} | lr={step_lr:.2e} | "
                f"rew={all_rew:.3f} (bug={bug_rew:.3f}, clean={clean_rew:.3f}) | "
                f"mix=B:{mix['bug_called_bug_frac']:.0%}(p={mix['bug_precision']:.0%}) "
                f"eC:{mix['bug_early_clean_frac']:.0%} fC:{mix['bug_forced_clean_frac']:.0%} | "
                f"zv_grp={dapo.zero_var_frac:.2f} ({dapo.zero_var_groups}/{dapo.total_groups}) | "
                f"kl={kl_mean:.5f} (pre={kl_pre:.5f}) | clip={ratio_clip_frac:.3f} | gnorm={grad_norm:.3f} | "
                f"dw_fro={move['effective_delta_w_fro']:.4f} b_l2={move['lora_b_l2']:.4f} d_step={move['step_delta_l2']:.4f} | "
                f"inv={inv_rate:.3f} | cache={cache_rate:.2f} | naive_fp={naive_fp} | max_len={max_seq_seen} | "
                f"vram={smi_used:.1f}/{smi_total:.0f}G | "
                f"t={step_total_s:.1f}s (gen={r_stats.gen_s:.1f}s tool={r_stats.tool_s:.1f}s ver={r_stats.verify_s:.1f}s bwd={bwd_s:.1f}s)"
            )
            if early_clean_warn_streak >= 2:
                print(
                    f"[warn] DRIFT ALERT at step {step}: bug_early_clean_frac={mix['bug_early_clean_frac']:.2%} "
                    f"for {early_clean_warn_streak} consecutive steps!"
                )

            step_metrics = {
                "lr": round(step_lr, 8),
                "reward_mean": round(all_rew, 4),
                "bug_reward_mean": round(bug_rew, 4),
                "clean_reward_mean": round(clean_rew, 4),
                **mix,
                "zero_variance_group_frac": round(dapo.zero_var_frac, 4),
                "active_trajectories": len(dapo.active_episodes),
                "ppo_epochs": max(1, int(args.ppo_epochs)),
                "kl": round(kl_mean, 6),
                "kl_pre": round(kl_pre, 6),
                "ratio_clip_frac": round(ratio_clip_frac, 4),
                "pg_loss": round(pg_loss_mean, 5),
                "grad_norm": round(grad_norm, 4),
                "adapter_l2": move["adapter_l2"],
                "lora_b_l2": move["lora_b_l2"],
                "step_delta_l2": move["step_delta_l2"],
                "effective_delta_w_fro": move["effective_delta_w_fro"],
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
            }
            with (ckpt_root / "training_metrics.jsonl").open("a", encoding="utf-8") as mf:
                mf.write(json.dumps({"step": step, "run_id": args.run_id, **step_metrics}) + "\n")

            # Mirror telemetry JSONL to Mac every step
            try:
                await sb._post_retry(
                    "/telemetry",
                    {
                        "run_id": args.run_id,
                        "step": step,
                        "metrics": step_metrics,
                    },
                )
            except Exception as e:
                print(f"[warn] telemetry mirror failed: {e}")

            do_val = args.val_every > 0 and (step % args.val_every == 0 or step == args.total_steps)
            do_save = (step % args.save_every == 0) or (step == end_step) or (step == args.total_steps) or do_val
            saved_adapter_dir: Optional[Path] = None

            # Periodic checkpoint save (adapter + tokenizer + trainer/optimizer/RNG/sampler state for exact resume)
            if do_save:
                s_dir = ckpt_root / f"step_{step}"
                a_dir = s_dir / "adapter"
                a_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(a_dir)
                tokenizer.save_pretrained(a_dir)
                (s_dir / "trainer_state.json").write_text(
                    json.dumps(
                        {
                            "step": step,
                            "run_id": args.run_id,
                            "base_model": args.base_model,
                            "init_from": args.init_from or None,
                            "lr": step_lr,
                            "base_lr": args.lr,
                            "lr_schedule": args.lr_schedule,
                            "kl_beta": args.kl_beta,
                            "ppo_epochs": args.ppo_epochs,
                            "bug_tasks_per_step": n_bug_step,
                            "clean_tasks_per_step": n_clean_step,
                            "bug_group_size": bug_g,
                            "clean_group_size": clean_g,
                            "effective_delta_w_fro": move["effective_delta_w_fro"],
                            "lora_b_l2": move["lora_b_l2"],
                            "kl": round(kl_mean, 6),
                        },
                        indent=2,
                    )
                )
                opt_ckpt = s_dir / "optimizer.pt"
                torch.save(optimizer.state_dict(), opt_ckpt)
                if last_opt_ckpt is not None and last_opt_ckpt != opt_ckpt and last_opt_ckpt.exists():
                    last_opt_ckpt.unlink(missing_ok=True)
                last_opt_ckpt = opt_ckpt
                rs_ver, rs_int, rs_gauss = rng.getstate()
                (s_dir / "rng_state.json").write_text(
                    json.dumps({"version": rs_ver, "internalstate": list(rs_int), "gauss_next": rs_gauss})
                )
                (s_dir / "sampler_state.json").write_text(
                    json.dumps({"bug": bug_sampler.state_dict(), "clean": clean_sampler.state_dict()})
                )
                saved_adapter_dir = a_dir
                print(f"[ckpt] Saved local step {step} -> {s_dir}")
                _push_checkpoint(
                    a_dir,
                    step=step,
                    run_id=args.run_id,
                    hf_repo=args.hf_repo,
                    sandbox_url=args.sandbox_url,
                    sandbox_token=args.sandbox_token,
                )

            # Optional in-process full 60-task `val` evaluation (reuses warm vLLM engine, zero reload!)
            if do_val and val_tasks and saved_adapter_dir is not None:
                from eval.headroom_gate import summarize_headroom

                t_val0 = time.perf_counter()
                _ensure_vllm_awake()
                val_lora_req = LoRARequest(f"val_step_{step}", step + 10000, str(saved_adapter_dir))
                val_gen = VLLMLocalGenerator(
                    llm=llm,
                    tokenizer=tokenizer,
                    lora_request=val_lora_req,
                    max_model_len=args.max_seq_len,
                )
                val_engine = RolloutEngine(val_gen, sb, max_turns=args.max_turns, pytest_timeout_s=10.0)
                val_out_dir = Path(args.val_out_dir)
                val_out_dir.mkdir(parents=True, exist_ok=True)
                val_json = val_out_dir / f"headroom_gate_val_{args.run_id}_step{step}.json"
                val_ep_jsonl = val_out_dir / f"headroom_gate_val_{args.run_id}_step{step}.episodes.jsonl"
                if val_ep_jsonl.exists():
                    val_ep_jsonl.unlink()

                val_eps: List[EpisodeRecord] = []
                n_val_batches = math.ceil(len(val_tasks) / args.val_batch_size)
                print(
                    f"[val] Starting full val eval at step {step}: {len(val_tasks)} tasks x {val_g} "
                    f"(batch_size={args.val_batch_size})..."
                )
                for vb in range(n_val_batches):
                    vchunk = val_tasks[vb * args.val_batch_size : (vb + 1) * args.val_batch_size]
                    veps, vstats = await val_engine.run_batch(
                        vchunk,
                        group_size=val_g,
                        temperature=args.temperature,
                        max_tokens=args.max_tokens,
                    )
                    val_eps.extend(veps)
                    with val_ep_jsonl.open("a", encoding="utf-8") as vf:
                        for ve in veps:
                            vf.write(json.dumps(asdict(ve)) + "\n")
                    v_rew = sum(e.reward for e in veps) / max(1, len(veps))
                    print(
                        f"[val] step={step} batch {vb + 1}/{n_val_batches}: rew={v_rew:.3f} | "
                        f"t={vstats.total_s:.1f}s (gen={vstats.gen_s:.1f}s tool={vstats.tool_s:.1f}s ver={vstats.verify_s:.1f}s)"
                    )

                val_summary = summarize_headroom(val_eps, k_values=(1, 4, min(8, val_g)))
                val_json.write_text(
                    json.dumps(
                        {
                            "config": {
                                "split": "val",
                                "model": args.base_model,
                                "run_id": args.run_id,
                                "step": step,
                                "lora_path": str(saved_adapter_dir),
                                "group_size": val_g,
                                "max_turns": args.max_turns,
                                "temperature": args.temperature,
                            },
                            "summary": val_summary,
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                val_min = (time.perf_counter() - t_val0) / 60.0
                print(
                    f"[val] COMPLETE step={step} ({val_min:.1f} min) | "
                    f"BUG pass@1={val_summary['bug_metrics'].get('pass@1'):.4f} "
                    f"pass@4={val_summary['bug_metrics'].get('pass@4'):.4f} "
                    f"pass@8={val_summary['bug_metrics'].get('pass@8'):.4f} | "
                    f"CLEAN={val_summary['clean_restraint_acc']:.4f} | "
                    f"inv={val_summary['invalid_tool_rate']:.4f} | "
                    f"turns={val_summary['avg_turns_to_solve']} | saved -> {val_json}"
                )
                try:
                    await sb._post_retry(
                        "/telemetry",
                        {
                            "run_id": f"{args.run_id}_val",
                            "step": step,
                            "metrics": val_summary,
                        },
                    )
                except Exception as e:
                    print(f"[warn] val telemetry mirror failed: {e}")

    del model, base_model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    print("[rlvr] Training complete.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-turn GRPO/DAPO RLVR trainer")
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--tasks", default="data/tasks.jsonl")
    parser.add_argument("--splits", default="data/splits.json")
    parser.add_argument("--run-id", default="grpo_dapo_qwen35_v1")
    parser.add_argument("--output-dir", default="checkpoints/rlvr")
    parser.add_argument("--work-dir", default="/tmp/repro_rl_work")
    parser.add_argument("--resume-from", default="")
    parser.add_argument("--init-from", default="", help="Warm-start LoRA adapter from prior checkpoint for a fresh step-1 run")
    parser.add_argument("--total-steps", type=int, default=150)
    parser.add_argument("--stop-after-step", type=int, default=0, help="Stop cleanly after this step while keeping total-steps schedule (0=off)")
    parser.add_argument("--tasks-per-step", type=int, default=4)
    parser.add_argument("--bug-tasks-per-step", type=int, default=0, help="Explicit BUG tasks/step (0 = 65% of --tasks-per-step)")
    parser.add_argument("--clean-tasks-per-step", type=int, default=0, help="Explicit CLEAN tasks/step (0 = 35% of --tasks-per-step)")
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--bug-group-size", type=int, default=0, help="Explicit rollouts per BUG task (0 = --group-size)")
    parser.add_argument("--clean-group-size", type=int, default=0, help="Explicit rollouts per CLEAN task (0 = --group-size)")
    parser.add_argument("--val-group-size", type=int, default=8, help="Rollouts per task during in-process val eval")
    parser.add_argument("--clean-all-one-cooldown", type=int, default=0, help="Skip a CLEAN task once after N consecutive all-1 draws (0=off)")
    parser.add_argument("--ppo-epochs", type=int, default=1, help="Gradient updates per rollout batch (e.g. 2 for DAPO)")
    parser.add_argument("--max-turns", type=int, default=MAX_TURNS)
    parser.add_argument("--max-tokens", type=int, default=1536)
    parser.add_argument("--max-seq-len", type=int, default=MAX_CONTEXT_TOKENS)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--lr-min", type=float, default=0.0, help="Final LR for cosine schedule")
    parser.add_argument("--lr-schedule", default="constant", choices=["constant", "cosine"])
    parser.add_argument("--warmup-steps", type=int, default=0, help="Linear warmup steps before schedule")
    parser.add_argument("--kl-beta", type=float, default=0.04)
    parser.add_argument("--clip-low", type=float, default=0.2)
    parser.add_argument("--clip-high", type=float, default=0.28)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-include-linear-attn", action="store_true")
    parser.add_argument("--vllm-gpu-util", type=float, default=0.75)
    parser.add_argument("--cpu-offload-policy", action="store_true")
    parser.add_argument("--no-cpu-offload-policy", action="store_true")
    parser.add_argument("--disable-prefix-caching", action="store_true")
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--val-every", type=int, default=0, help="Run full 60-task val eval every N steps (0=off)")
    parser.add_argument("--val-batch-size", type=int, default=8, help="Batch size for in-process val eval")
    parser.add_argument("--val-out-dir", default="results", help="Output dir for in-process val JSON/episodes")
    parser.add_argument("--no-dapo-filter", dest="dapo_filter", action="store_false")
    parser.add_argument("--only-test-sync", action="store_true")
    parser.add_argument("--smoke-seq-len", type=int, default=12288, help="Long-seq GRPO VRAM/speed benchmark length for --only-test-sync")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hf-repo", default=os.environ.get("HF_CKPT_REPO", ""))
    parser.add_argument("--sandbox-url", default=os.environ.get("SANDBOX_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--sandbox-token", default=os.environ.get("SANDBOX_TOKEN", ""))
    args = parser.parse_args()
    asyncio.run(train_grpo_dapo(args))


if __name__ == "__main__":
    main()
