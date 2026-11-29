#!/usr/bin/env python3
"""Section 3 Verification: RL & Inference Stack Compatibility on Colab GPU.

Verifies:
  3.1 Clean imports (torch, vllm, verl, ray, peft, transformers) + Ray GPU actor sanity
  3.2 vLLM loads Qwen2.5-Coder-7B-Instruct with enable_prefix_caching=True and
      enable_sleep_mode=True; verifies turn-2 prefix cache hit > 0 and sleep/wake VRAM drop
  3.3 Single-GPU colocation (sleeping vLLM + LoRA policy + explicit KL ref):
      2 dummy GRPO/LoRA steps with prompt_len=4096, response_len=1024, G=8,
      recording peak VRAM and step timing without OOM.
"""

from __future__ import annotations

import gc
import os
import subprocess
import sys
import time
from dataclasses import dataclass

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

MODEL_ID = os.environ.get("TEST_MODEL", "Qwen/Qwen2.5-Coder-7B-Instruct")
PROMPT_LEN = int(os.environ.get("TEST_PROMPT_LEN", "4096"))
RESPONSE_LEN = int(os.environ.get("TEST_RESPONSE_LEN", "1024"))
GROUP_SIZE = int(os.environ.get("TEST_GROUP_SIZE", "8"))
NUM_STEPS = int(os.environ.get("TEST_STEPS", "2"))


def gpu_mem_gb() -> tuple[float, float]:
    """Return (nvidia_smi_used_gb, nvidia_smi_total_gb)."""
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    used_mb, total_mb = [float(x.strip()) for x in out.splitlines()[0].split(",")]
    return used_mb / 1024.0, total_mb / 1024.0


def section_3_1_imports_and_ray() -> None:
    print("\n=== 3.1 Clean Imports & Ray GPU Sanity ===")
    import peft
    import ray
    import torch
    import transformers
    import verl
    import vllm
    from verl.trainer.ppo import core_algos

    print(
        f"[PASS] Imports OK: torch={torch.__version__} (cuda={torch.version.cuda}), "
        f"vllm={vllm.__version__}, verl={getattr(verl, '__version__', 'installed')}, "
        f"ray={ray.__version__}, peft={peft.__version__}, transformers={transformers.__version__}"
    )
    assert hasattr(core_algos, "compute_grpo_outcome_advantage"), "verl GRPO helper missing"
    print("[PASS] verl.trainer.ppo.core_algos.compute_grpo_outcome_advantage available")

    ray.init(ignore_reinit_error=True, include_dashboard=False, logging_level="ERROR")

    @ray.remote(num_gpus=1)
    def _gpu_ping():
        import torch as _t

        return _t.cuda.get_device_name(0), _t.cuda.is_bf16_supported()

    dev_name, bf16 = ray.get(_gpu_ping.remote())
    ray.shutdown()
    print(f"[PASS] Ray single-GPU task succeeded: device={dev_name}, bf16={bf16}")


def section_3_2_vllm_prefix_cache_and_sleep():
    print(f"\n=== 3.2 vLLM Prefix Caching & Sleep Mode ({MODEL_ID}) ===")
    import torch
    from vllm import LLM, SamplingParams

    used0, total = gpu_mem_gb()
    print(f"[INFO] Initial VRAM: {used0:.2f} / {total:.2f} GiB")

    t_load = time.perf_counter()
    llm = LLM(
        model=MODEL_ID,
        dtype="bfloat16",
        enable_prefix_caching=True,
        enable_sleep_mode=True,
        gpu_memory_utilization=0.45,
        max_model_len=PROMPT_LEN + RESPONSE_LEN + 256,
        enforce_eager=True,  # Faster startup + cleaner sleep/wake memory reclamation
    )
    load_s = time.perf_counter() - t_load
    used_loaded, _ = gpu_mem_gb()
    print(f"[PASS] vLLM loaded in {load_s:.1f}s | VRAM={used_loaded:.2f} / {total:.2f} GiB")

    # Build a ~1200-token shared repo + system prefix for a 2-turn rollout
    shared_prefix = (
        "You are an automated bug reproduction engineer. Inspect the repository diff and write a failing pytest.\n\n"
        + "\n".join(
            f"def module_helper_{i}(x: int, y: int) -> int:\n"
            f"    '''Compute deterministic checksum step {i} for pipeline validation.'''\n"
            f"    return (x * {i + 3} + y * {i + 7}) ^ {i * 13}\n"
            for i in range(45)
        )
        + "\nDiff:\n- return a + b\n+ return a - b\n\nTurn 1: State the file to inspect and tool call:\n"
    )
    sp = SamplingParams(temperature=0.0, max_tokens=48)

    t1_start = time.perf_counter()
    out1 = llm.generate([shared_prefix], sp, use_tqdm=False)[0]
    t1_ms = (time.perf_counter() - t1_start) * 1000.0
    t1_prompt_toks = len(out1.prompt_token_ids)
    t1_cached = getattr(out1, "num_cached_tokens", None)

    turn2_prompt = (
        shared_prefix
        + out1.outputs[0].text
        + "\n[Tool Output: read_file]: line 12: def add(a, b): return a - b\nTurn 2: Write pytest reproducer:\n"
    )
    t2_start = time.perf_counter()
    out2 = llm.generate([turn2_prompt], sp, use_tqdm=False)[0]
    t2_ms = (time.perf_counter() - t2_start) * 1000.0
    t2_prompt_toks = len(out2.prompt_token_ids)
    t2_cached = getattr(out2, "num_cached_tokens", None)

    print(
        f"[INFO] Turn 1: prompt_toks={t1_prompt_toks}, cached_toks={t1_cached}, time={t1_ms:.0f}ms\n"
        f"[INFO] Turn 2: prompt_toks={t2_prompt_toks}, cached_toks={t2_cached}, time={t2_ms:.0f}ms"
    )
    if t2_cached is not None and t2_cached > 0:
        hit_pct = 100.0 * t2_cached / max(1, t2_prompt_toks)
        print(f"[PASS] Prefix cache hit on Turn 2: {t2_cached}/{t2_prompt_toks} tokens ({hit_pct:.1f}%)")
    else:
        # Some vLLM versions expose cached tokens differently; fail explicitly if 0/None so we inspect
        raise RuntimeError(f"Expected Turn 2 num_cached_tokens > 0, got {t2_cached}")

    # Test sleep(level=1) -> VRAM should drop substantially
    llm.sleep(level=1)
    torch.cuda.empty_cache()
    time.sleep(0.5)
    used_sleep, _ = gpu_mem_gb()
    freed_gb = used_loaded - used_sleep
    print(f"[INFO] After llm.sleep(level=1): VRAM={used_sleep:.2f} / {total:.2f} GiB (freed {freed_gb:.2f} GiB)")
    if freed_gb < 5.0:
        raise RuntimeError(f"vLLM sleep did not free expected VRAM (only freed {freed_gb:.2f} GiB)")
    print("[PASS] vLLM sleep(level=1) offloaded GPU memory cleanly")

    # Verify wake_up works before putting it back to sleep for colocated training
    llm.wake_up()
    out_wake = llm.generate(["def add(a, b): return"], SamplingParams(temperature=0.0, max_tokens=8), use_tqdm=False)[0]
    print(f"[PASS] vLLM wake_up() verified (sample: {out_wake.outputs[0].text.strip()!r})")

    llm.sleep(level=1)
    torch.cuda.empty_cache()
    return llm


def _gather_token_logps(logits, labels):
    """Memory-efficient per-token log-probabilities for response tokens only."""
    import torch.nn.functional as F

    # logits: [B, T, V], labels: [B, T]
    log_probs = F.log_softmax(logits, dim=-1)
    return torch.gather(log_probs, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)


def section_3_3_colocated_grpo_lora(llm) -> None:
    print(
        f"\n=== 3.3 Single-GPU Colocation GRPO/LoRA Memory Check "
        f"(prompt={PROMPT_LEN}, response={RESPONSE_LEN}, G={GROUP_SIZE}, steps={NUM_STEPS}) ==="
    )
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import SamplingParams

    _, total_gb = gpu_mem_gb()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": 0},
    )
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.train()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[INFO] LoRA policy loaded: trainable={trainable/1e6:.2f}M / {total_params/1e6:.1f}M ({100*trainable/total_params:.2f}%)")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-5,
        betas=(0.9, 0.99),
    )

    # Synthetic full-length trajectories: G x (PROMPT_LEN + RESPONSE_LEN)
    vocab_size = base_model.config.vocab_size
    seq_len = PROMPT_LEN + RESPONSE_LEN
    rewards = torch.tensor(
        [1.0 if i % 2 == 0 else 0.0 for i in range(GROUP_SIZE)],
        device="cuda",
        dtype=torch.float32,
    )
    advantages = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-8)

    kl_beta = 0.04
    clip_eps = 0.2
    peak_smi_gb = 0.0
    peak_torch_gb = 0.0

    for step in range(1, NUM_STEPS + 1):
        t_step = time.perf_counter()

        # Verify colocation round-trip on Step 2: wake vLLM (while LoRA policy stays in VRAM? Or offload!)
        # Test true colocation: check VRAM if we keep LoRA policy on GPU during vLLM wake vs CPU offload
        if step == 2:
            # Offload trainable/base weights or test direct wake_up on 80GB A100
            used_before_wake, _ = gpu_mem_gb()
            llm.wake_up()
            _ = llm.generate(["def f(x):"], SamplingParams(temperature=0.0, max_tokens=16), use_tqdm=False)
            used_during_wake, _ = gpu_mem_gb()
            peak_smi_gb = max(peak_smi_gb, used_during_wake)
            llm.sleep(level=1)
            torch.cuda.empty_cache()
            print(
                f"[PASS] Step {step} vLLM wake/gen/sleep with LoRA model resident: "
                f"before_wake={used_before_wake:.2f} GiB -> wake_peak={used_during_wake:.2f} / {total_gb:.2f} GiB"
            )

        torch.cuda.reset_peak_memory_stats()
        input_ids = torch.randint(10, min(vocab_size, 50000), (GROUP_SIZE, seq_len), device="cuda")
        response_labels = input_ids[:, PROMPT_LEN:]  # [G, RESPONSE_LEN]

        # 1. Explicit KL reference log-probs (adapter disabled -> exact frozen pi_ref)
        ref_logps_list = []
        old_logps_list = []
        with torch.no_grad():
            with model.disable_adapter():
                for i in range(GROUP_SIZE):
                    out_ref = model(input_ids=input_ids[i : i + 1])
                    # Slice logits for response positions only BEFORE softmax to keep VRAM lean!
                    resp_logits = out_ref.logits[:, PROMPT_LEN - 1 : -1, :].float()
                    ref_lp = F.log_softmax(resp_logits, dim=-1).gather(
                        -1, response_labels[i : i + 1].unsqueeze(-1)
                    ).squeeze(-1)
                    ref_logps_list.append(ref_lp)
            for i in range(GROUP_SIZE):
                out_old = model(input_ids=input_ids[i : i + 1])
                resp_logits = out_old.logits[:, PROMPT_LEN - 1 : -1, :].float()
                old_lp = F.log_softmax(resp_logits, dim=-1).gather(
                    -1, response_labels[i : i + 1].unsqueeze(-1)
                ).squeeze(-1)
                old_logps_list.append(old_lp)

        ref_logps = torch.cat(ref_logps_list, dim=0)  # [G, RESPONSE_LEN]
        old_logps = torch.cat(old_logps_list, dim=0)  # [G, RESPONSE_LEN]

        # 2. GRPO backward pass (micro-batch=1, gradient accumulation over G=8 trajectories)
        optimizer.zero_grad(set_to_none=True)
        total_loss_val = 0.0
        total_kl_val = 0.0
        for i in range(GROUP_SIZE):
            out = model(input_ids=input_ids[i : i + 1])
            resp_logits = out.logits[:, PROMPT_LEN - 1 : -1, :].float()
            pol_lp = F.log_softmax(resp_logits, dim=-1).gather(
                -1, response_labels[i : i + 1].unsqueeze(-1)
            ).squeeze(-1)

            ratio = torch.exp(pol_lp - old_logps[i : i + 1])
            adv = advantages[i]
            pg1 = ratio * adv
            pg2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
            pg_loss = -torch.minimum(pg1, pg2).mean()

            # Explicit Schulman k3 KL penalty vs frozen pi_ref
            log_r = ref_logps[i : i + 1] - pol_lp
            kl = (torch.exp(log_r) - log_r - 1.0).mean()

            loss = (pg_loss + kl_beta * kl) / GROUP_SIZE
            loss.backward()
            total_loss_val += loss.item()
            total_kl_val += kl.item() / GROUP_SIZE

        grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0
        ).item()
        optimizer.step()

        step_s = time.perf_counter() - t_step
        torch_peak = torch.cuda.max_memory_allocated() / (1024**3)
        smi_used, _ = gpu_mem_gb()
        peak_torch_gb = max(peak_torch_gb, torch_peak)
        peak_smi_gb = max(peak_smi_gb, smi_used)
        print(
            f"[PASS] GRPO Step {step}/{NUM_STEPS}: time={step_s:.2f}s | "
            f"loss={total_loss_val:.4f}, kl={total_kl_val:.5f}, grad_norm={grad_norm:.3f} | "
            f"torch_peak={torch_peak:.2f} GiB | nvidia_smi={smi_used:.2f} / {total_gb:.2f} GiB"
        )

    headroom = total_gb - peak_smi_gb
    print(
        f"\n[PASS] Section 3.3 Colocation Summary: peak_nvidia_smi={peak_smi_gb:.2f} / {total_gb:.2f} GiB "
        f"(headroom={headroom:.2f} GiB), peak_torch_alloc={peak_torch_gb:.2f} GiB"
    )
    del model, base_model, optimizer
    gc.collect()
    torch.cuda.empty_cache()


def main() -> int:
    section_3_1_imports_and_ray()
    llm = section_3_2_vllm_prefix_cache_and_sleep()
    section_3_3_colocated_grpo_lora(llm)
    print("\n=== ALL SECTION 3 CHECKS PASSED ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
