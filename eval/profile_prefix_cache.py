"""Controlled multi-turn prefix-caching ablation on real RLVR trajectories.

Replays exact turn-by-turn conversation prefixes from saved multi-turn episodes
(default: first 8 tasks x 8 rollouts = 64 trajectories, ~500 turns) through vLLM
with `enable_prefix_caching=True` vs `enable_prefix_caching=False`, holding prompt
tokens and decoded tokens strictly identical (`temperature=0.0`, `ignore_eos=True`)
to isolate prefix-caching prefill and end-to-end generation speedups without
stochastic trajectory-length variance.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List


def build_turn_batches(episodes_jsonl: Path, max_tasks: int) -> List[List[List[Dict[str, str]]]]:
    by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    task_order: List[str] = []
    for ln in episodes_jsonl.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        ep = json.loads(ln)
        tid = ep["task_id"]
        if tid not in by_task:
            if len(task_order) >= max_tasks:
                continue
            task_order.append(tid)
        by_task[tid].append(ep)

    selected = [ep for tid in task_order for ep in by_task[tid]]
    max_turn_count = 0
    for ep in selected:
        msgs = ep["messages"]
        # messages = [system, user0, asst0, user1, asst1, ...]
        n_turns = sum(1 for m in msgs if m.get("role") == "assistant")
        max_turn_count = max(max_turn_count, n_turns)

    turn_batches: List[List[List[Dict[str, str]]]] = []
    for t in range(max_turn_count):
        batch: List[List[Dict[str, str]]] = []
        cut = 2 + 2 * t
        for ep in selected:
            msgs = ep["messages"]
            if len(msgs) >= cut + 1 and msgs[cut]["role"] == "assistant":
                batch.append(msgs[:cut])
        if batch:
            turn_batches.append(batch)
    return turn_batches


def run_mode(
    *,
    model: str,
    lora_path: str,
    enable_prefix_caching: bool,
    turn_batches: List[List[List[Dict[str, str]]]],
    decode_tokens: int,
    max_model_len: int,
    gpu_util: float,
) -> Dict[str, Any]:
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from transformers import AutoConfig, AutoTokenizer
    from vllm import LLM, SamplingParams
    from env.protocol import format_chat_messages

    t_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model)
    cfg = AutoConfig.from_pretrained(model)
    llm_kwargs: Dict[str, Any] = {
        "model": model,
        "dtype": "bfloat16",
        "enable_prefix_caching": enable_prefix_caching,
        "gpu_memory_utilization": gpu_util,
        "max_model_len": max_model_len,
        "enforce_eager": True,
    }
    if hasattr(cfg, "vision_config"):
        llm_kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}
    lora_req = None
    if lora_path:
        from vllm.lora.request import LoRARequest

        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_lora_rank"] = 32
        lora_req = LoRARequest("eval_lora", 1, lora_path)

    llm = LLM(**llm_kwargs)
    load_s = round(time.perf_counter() - t_load, 2)

    # Pre-format all prompts outside timing
    formatted_turns: List[List[str]] = [
        [format_chat_messages(tokenizer, conv, add_generation_prompt=True) for conv in batch]
        for batch in turn_batches
    ]

    # Short warmup (unrelated text so it cannot warm episode prefixes)
    warm_sp = SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True)
    warm_kwargs: Dict[str, Any] = {"use_tqdm": False}
    if lora_req is not None:
        warm_kwargs["lora_request"] = lora_req
    llm.generate(["Warmup sequence for kernel initialization."], warm_sp, **warm_kwargs)

    def _bench(max_toks: int, label: str) -> Dict[str, Any]:
        sp = SamplingParams(temperature=0.0, max_tokens=max_toks, ignore_eos=True)
        # Use a unique nonce comment ONLY when running a second pass inside the same engine?
        # Better: run pure prefill and decode in fresh processes, or run decode FIRST on cold cache
        # then pure prefill in a separate process! We only run one workload per engine here.
        per_turn = []
        tot_prompt = 0
        tot_cached = 0
        tot_comp = 0
        t_all = time.perf_counter()
        for t_idx, prompts in enumerate(formatted_turns):
            t0 = time.perf_counter()
            outs = llm.generate(prompts, sp, **warm_kwargs)
            dt = time.perf_counter() - t0
            p_toks = sum(len(o.prompt_token_ids) for o in outs)
            c_toks = sum(int(getattr(o, "num_cached_tokens", 0) or 0) for o in outs)
            g_toks = sum(len(o.outputs[0].token_ids) for o in outs)
            tot_prompt += p_toks
            tot_cached += c_toks
            tot_comp += g_toks
            per_turn.append(
                {
                    "turn": t_idx + 1,
                    "n_requests": len(prompts),
                    "wall_s": round(dt, 3),
                    "prompt_tokens": p_toks,
                    "cached_tokens": c_toks,
                    "completion_tokens": g_toks,
                    "cache_hit_rate": round(c_toks / max(1, p_toks), 4),
                    "prompt_tok_per_s": round(p_toks / max(1e-6, dt), 1),
                    "total_tok_per_s": round((p_toks + g_toks) / max(1e-6, dt), 1),
                }
            )
            print(
                f"[{label} | pc={enable_prefix_caching}] Turn {t_idx+1}/{len(formatted_turns)} "
                f"(n={len(prompts)}): {dt:.2f}s | prompt={p_toks:,} cached={c_toks:,} "
                f"({100.0*c_toks/max(1,p_toks):.1f}%) | comp={g_toks:,}",
                flush=True,
            )
        wall_s = round(time.perf_counter() - t_all, 3)
        return {
            "label": label,
            "decode_tokens_per_turn": max_toks,
            "n_turns": len(formatted_turns),
            "n_requests_total": sum(len(b) for b in formatted_turns),
            "wall_s": wall_s,
            "prompt_tokens_total": tot_prompt,
            "cached_tokens_total": tot_cached,
            "completion_tokens_total": tot_comp,
            "prefix_cache_hit_rate": round(tot_cached / max(1, tot_prompt), 4),
            "prompt_tok_per_s": round(tot_prompt / max(1e-6, wall_s), 1),
            "completion_tok_per_s": round(tot_comp / max(1e-6, wall_s), 1),
            "total_tok_per_s": round((tot_prompt + tot_comp) / max(1e-6, wall_s), 1),
            "per_turn": per_turn,
        }

    result = _bench(decode_tokens, f"decode{decode_tokens}")
    return {
        "model": model,
        "lora_path": lora_path or None,
        "enable_prefix_caching": enable_prefix_caching,
        "enforce_eager": True,
        "max_model_len": max_model_len,
        "gpu_util": gpu_util,
        "engine_load_s": load_s,
        "benchmark": result,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--episodes-jsonl", default="results/eval_test_v3_step30.episodes.jsonl")
    p.add_argument("--max-tasks", type=int, default=8)
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--lora-path", default="checkpoints/rlvr/grpo_dapo_qwen35_v3/step_30/adapter")
    p.add_argument("--enable-prefix-caching", action="store_true")
    p.add_argument("--decode-tokens", type=int, default=128)
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--gpu-util", type=float, default=0.85)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    turn_batches = build_turn_batches(Path(args.episodes_jsonl), args.max_tasks)
    print(
        f"[profile] Loaded {len(turn_batches)} turn waves ({sum(len(b) for b in turn_batches)} total requests) "
        f"from {args.max_tasks} tasks in {args.episodes_jsonl} | pc={args.enable_prefix_caching} | decode={args.decode_tokens}",
        flush=True,
    )
    res = run_mode(
        model=args.model,
        lora_path=args.lora_path,
        enable_prefix_caching=args.enable_prefix_caching,
        turn_batches=turn_batches,
        decode_tokens=args.decode_tokens,
        max_model_len=args.max_model_len,
        gpu_util=args.gpu_util,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"[profile] Saved -> {out}", flush=True)


if __name__ == "__main__":
    main()
