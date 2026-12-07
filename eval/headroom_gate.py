"""Pass@k Headroom Gate (Section 5 of SPEC.md).

Evaluates a base model across K rollouts per task (default K=8) on `val` (60 unseen-repo tasks)
or a `train` pilot slice, supporting BOTH:
  - `--backend vllm`   (direct in-process vLLM on Colab A100 with prefix caching — fastest!)
  - `--backend openai` (any OpenAI-compatible HTTP endpoint)

Features:
  - Incremental per-batch JSONL checkpointing (`--episodes-jsonl`) so disconnects never lose progress
  - Unbiased Pass@1, Pass@4, Pass@8 (BUG slice) + Clean-Diff Restraint Accuracy (CLEAN slice)
  - Per-repo breakdown, prefix-cache hit rate, invalid-tool rate, avg turns-to-solve
  - Live gradient mass (`0 < pass_rate < 1`), naive-vs-dual reward-hack catch count
  - Automatic gate recommendation: `GO_RLVR` vs `RUN_SFT_WARMUP`
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from env.rollout import (
    BatchGenerator,
    EpisodeRecord,
    OpenAICompatGenerator,
    RolloutEngine,
    SandboxClient,
    VLLMLocalGenerator,
)
from env.protocol import MAX_CONTEXT_TOKENS, MAX_TURNS


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    """Exact unbiased Pass@k estimator (Chen et al., Codex): 1 - C(n-c, k) / C(n, k)."""
    if n < k:
        return 1.0 if c > 0 else 0.0
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def summarize_headroom(
    episodes: List[EpisodeRecord], *, k_values: tuple[int, ...] = (1, 4, 8)
) -> Dict[str, Any]:
    by_task: Dict[str, List[EpisodeRecord]] = defaultdict(list)
    for ep in episodes:
        by_task[ep.task_id].append(ep)

    bug_groups = [eps for eps in by_task.values() if eps[0].is_buggy]
    clean_groups = [eps for eps in by_task.values() if not eps[0].is_buggy]

    bug_pass_at_k: Dict[str, float] = {}
    for k in k_values:
        if bug_groups:
            vals = [
                unbiased_pass_at_k(len(g), sum(1 for e in g if e.reward > 0.5), k)
                for g in bug_groups
            ]
            bug_pass_at_k[f"pass@{k}"] = round(sum(vals) / len(vals), 4)
        else:
            bug_pass_at_k[f"pass@{k}"] = 0.0

    clean_eps = [e for g in clean_groups for e in g]
    clean_restraint = (
        sum(1 for e in clean_eps if e.reward > 0.5) / len(clean_eps) if clean_eps else 0.0
    )

    live_grad_tasks = sum(
        1 for g in by_task.values() if 0 < sum(1 for e in g if e.reward > 0.5) < len(g)
    )
    all_zero_tasks = sum(1 for g in by_task.values() if all(e.reward <= 0.5 for e in g))
    all_one_tasks = sum(1 for g in by_task.values() if all(e.reward > 0.5 for e in g))
    live_grad_frac = live_grad_tasks / max(1, len(by_task))

    # Separate live gradient mass on BUG slice specifically
    bug_live = sum(
        1 for g in bug_groups if 0 < sum(1 for e in g if e.reward > 0.5) < len(g)
    )
    bug_live_frac = bug_live / max(1, len(bug_groups))

    total_turns = sum(e.turns for e in episodes)
    total_invalid = sum(e.invalid_calls for e in episodes)
    invalid_rate = total_invalid / max(1, total_turns)
    solved_turns = [e.turns for e in episodes if e.reward > 0.5]
    avg_turns_to_solve = (sum(solved_turns) / len(solved_turns)) if solved_turns else None

    prompt_tok_sum = sum(sum(e.prompt_tokens_per_turn) for e in episodes)
    cached_tok_sum = sum(sum(e.cached_tokens_per_turn) for e in episodes)
    prefix_cache_rate = (cached_tok_sum / prompt_tok_sum) if prompt_tok_sum > 0 else 0.0

    naive_gamed = sum(
        1 for e in episodes if e.naive_single_commit_reward > 0.5 and e.reward < 0.5
    )

    # Per-repo summary
    by_repo: Dict[str, List[EpisodeRecord]] = defaultdict(list)
    for ep in episodes:
        by_repo[ep.repo_key].append(ep)
    per_repo: Dict[str, Dict[str, Any]] = {}
    for rk, r_eps in sorted(by_repo.items()):
        r_tasks = defaultdict(list)
        for e in r_eps:
            r_tasks[e.task_id].append(e)
        r_bugs = [g for g in r_tasks.values() if g[0].is_buggy]
        r_cleans = [e for g in r_tasks.values() if not g[0].is_buggy for e in g]
        per_repo[rk] = {
            "n_bug_tasks": len(r_bugs),
            "bug_pass@1": round(
                sum(unbiased_pass_at_k(len(g), sum(1 for e in g if e.reward > 0.5), 1) for g in r_bugs)
                / max(1, len(r_bugs)),
                4,
            ),
            "bug_pass@8": round(
                sum(unbiased_pass_at_k(len(g), sum(1 for e in g if e.reward > 0.5), min(8, len(g))) for g in r_bugs)
                / max(1, len(r_bugs)),
                4,
            ),
            "clean_restraint": round(
                sum(1 for e in r_cleans if e.reward > 0.5) / max(1, len(r_cleans)),
                4,
            ),
        }

    p8 = bug_pass_at_k.get("pass@8", 0.0)
    if p8 < 0.20 or invalid_rate > 0.10:
        decision = "RUN_SFT_WARMUP"
    elif live_grad_frac >= 0.35:
        decision = "GO_RLVR"
    else:
        decision = "CHECK_DIFFICULTY_OR_SFT"

    return {
        "n_tasks": len(by_task),
        "n_bug_tasks": len(bug_groups),
        "n_clean_tasks": len(clean_groups),
        "n_episodes": len(episodes),
        "bug_metrics": bug_pass_at_k,
        "clean_restraint_acc": round(clean_restraint, 4),
        "live_gradient_mass_frac": round(live_grad_frac, 4),
        "bug_live_gradient_mass_frac": round(bug_live_frac, 4),
        "all_zero_tasks": all_zero_tasks,
        "all_one_tasks": all_one_tasks,
        "invalid_tool_rate": round(invalid_rate, 4),
        "avg_turns_to_solve": round(avg_turns_to_solve, 2) if avg_turns_to_solve is not None else None,
        "prefix_cache_hit_rate": round(prefix_cache_rate, 4),
        "naive_single_commit_false_positives": naive_gamed,
        "dual_commit_false_positives": 0,
        "per_repo": per_repo,
        "gate_decision": decision,
    }


def _build_generator(args: argparse.Namespace) -> BatchGenerator:
    if args.backend == "anthropic":
        from eval.anthropic_generator import AnthropicGenerator

        return AnthropicGenerator(
            model=args.model,
            thinking=args.thinking,
            effort=args.effort or None,
            max_concurrent=args.max_concurrent,
            usage_path=Path(args.out).with_suffix(".usage.json"),
            resume_usage=not args.no_resume,
        )
    if args.backend == "openai":
        if not args.llm_base_url:
            raise ValueError("--llm-base-url is required when --backend openai")
        return OpenAICompatGenerator(
            base_url=args.llm_base_url,
            model=args.model,
            api_key=args.api_key,
            max_concurrent=args.max_concurrent,
        )

    # Direct in-process vLLM backend (Colab A100)
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from transformers import AutoConfig, AutoTokenizer
    from vllm import LLM

    use_prefix_cache = not getattr(args, "disable_prefix_caching", False)
    print(
        f"[vllm] Loading {args.model} (lora={args.lora_path or None}, "
        f"prefix_caching={use_prefix_cache}, gpu_util={args.gpu_util}, max_len={args.max_model_len})..."
    )
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    cfg = AutoConfig.from_pretrained(args.model)
    llm_kwargs: Dict[str, Any] = {
        "model": args.model,
        "dtype": "bfloat16",
        "enable_prefix_caching": use_prefix_cache,
        "gpu_memory_utilization": args.gpu_util,
        "max_model_len": args.max_model_len,
        "enforce_eager": not args.cuda_graph,
    }
    if hasattr(cfg, "vision_config"):
        # Natively multimodal text+vision checkpoints (e.g. Qwen3.5-9B): disable vision profiling to save VRAM
        llm_kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}
    lora_req = None
    if args.lora_path:
        from vllm.lora.request import LoRARequest

        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_lora_rank"] = 32
        lora_req = LoRARequest("eval_lora", 1, args.lora_path)

    llm = LLM(**llm_kwargs)
    print(f"[vllm] Ready in {time.perf_counter() - t0:.1f}s")
    return VLLMLocalGenerator(
        llm=llm, tokenizer=tokenizer, lora_request=lora_req, max_model_len=args.max_model_len
    )


def _load_existing_episodes(jsonl_path: Path) -> tuple[List[EpisodeRecord], set[str]]:
    if not jsonl_path.exists():
        return [], set()
    eps: List[EpisodeRecord] = []
    by_task: Dict[str, int] = defaultdict(int)
    for ln in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        d = json.loads(ln)
        ep = EpisodeRecord(**d)
        eps.append(ep)
        by_task[ep.task_id] += 1
    return eps, set(by_task.keys())


async def run_headroom_gate(args: argparse.Namespace) -> Dict[str, Any]:
    tasks_jsonl = Path(args.tasks)
    splits_json = Path(args.splits)
    out_path = Path(args.out)
    ep_jsonl = Path(args.episodes_jsonl) if args.episodes_jsonl else out_path.with_suffix(".episodes.jsonl")

    all_tasks = {
        d["task_id"]: d
        for d in (json.loads(ln) for ln in tasks_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    splits = json.loads(splits_json.read_text(encoding="utf-8"))
    selected_ids = splits["task_ids"][args.split]
    tasks = [all_tasks[tid] for tid in selected_ids if tid in all_tasks]
    if args.max_tasks > 0:
        # Round-robin across repos (2 BUG then 1 CLEAN per repo) so smoke slices cover all repos & labels
        by_repo_bug: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        by_repo_clean: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for t in tasks:
            (by_repo_bug if t["is_buggy"] else by_repo_clean)[t["repo_key"]].append(t)
        repos = sorted(set(by_repo_bug) | set(by_repo_clean))
        ordered: List[Dict[str, Any]] = []
        while len(ordered) < args.max_tasks and (any(by_repo_bug.values()) or any(by_repo_clean.values())):
            for rk in repos:
                for _ in range(2):
                    if by_repo_bug[rk] and len(ordered) < args.max_tasks:
                        ordered.append(by_repo_bug[rk].pop(0))
                if by_repo_clean[rk] and len(ordered) < args.max_tasks:
                    ordered.append(by_repo_clean[rk].pop(0))
        tasks = ordered

    all_eps: List[EpisodeRecord] = []
    done_ids: set[str] = set()
    if args.no_resume:
        if ep_jsonl.exists():
            ep_jsonl.unlink()
    else:
        all_eps, done_ids = _load_existing_episodes(ep_jsonl)
        if done_ids:
            print(f"[resume] Loaded {len(all_eps)} episodes across {len(done_ids)} completed tasks from {ep_jsonl}")

    remaining = [t for t in tasks if t["task_id"] not in done_ids]
    print(
        f"[headroom] Split={args.split} | total_tasks={len(tasks)} | remaining={len(remaining)} | "
        f"G={args.group_size} | batch_size={args.batch_size} | backend={args.backend}"
    )

    timing_totals = {"wall_s": 0.0, "gen_s": 0.0, "tool_s": 0.0, "verify_s": 0.0}
    if remaining:
        gen = _build_generator(args)
        ep_jsonl.parent.mkdir(parents=True, exist_ok=True)
        t_all = time.perf_counter()
        async with SandboxClient(args.sandbox_url, args.sandbox_token, timeout_s=90.0) as sb:
            engine = RolloutEngine(gen, sb, max_turns=args.max_turns, pytest_timeout_s=10.0)
            total_batches = math.ceil(len(remaining) / args.batch_size)
            for b_idx in range(total_batches):
                chunk = remaining[b_idx * args.batch_size : (b_idx + 1) * args.batch_size]
                eps, stats = await engine.run_batch(
                    chunk,
                    group_size=args.group_size,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                )
                all_eps.extend(eps)
                timing_totals["gen_s"] += float(stats.gen_s)
                timing_totals["tool_s"] += float(stats.tool_s)
                timing_totals["verify_s"] += float(stats.verify_s)
                with ep_jsonl.open("a", encoding="utf-8") as f:
                    for e in eps:
                        f.write(json.dumps(asdict(e)) + "\n")

                # Running telemetry
                b_rew = sum(e.reward for e in eps) / max(1, len(eps))
                b_inv = sum(e.invalid_calls for e in eps) / max(1, sum(e.turns for e in eps))
                print(
                    f"[headroom] Batch {b_idx + 1}/{total_batches} ({len(chunk)}x{args.group_size}): "
                    f"rew={b_rew:.3f}, inv={b_inv:.3f} | "
                    f"total={stats.total_s:.1f}s (gen={stats.gen_s:.1f}s, tool={stats.tool_s:.1f}s, verify={stats.verify_s:.1f}s)"
                )

                # Mirror batch progress to Mac telemetry if reachable
                try:
                    await sb._post_retry(
                        "/telemetry",
                        {
                            "run_id": f"headroom_{args.split}",
                            "step": b_idx + 1,
                            "metrics": {
                                "batch_reward_mean": round(b_rew, 4),
                                "batch_invalid_rate": round(b_inv, 4),
                                "gen_s": stats.gen_s,
                                "tool_s": stats.tool_s,
                                "verify_s": stats.verify_s,
                                "total_s": stats.total_s,
                            },
                        },
                    )
                except Exception:
                    pass
        timing_totals["wall_s"] = round(time.perf_counter() - t_all, 2)
        timing_totals["gen_s"] = round(timing_totals["gen_s"], 2)
        timing_totals["tool_s"] = round(timing_totals["tool_s"], 2)
        timing_totals["verify_s"] = round(timing_totals["verify_s"], 2)
        print(f"[headroom] Finished {len(remaining)} tasks in {timing_totals['wall_s'] / 60.0:.2f} min")

    # Keep only episodes belonging to the requested task slice
    target_set = {t["task_id"] for t in tasks}
    filtered_eps = [e for e in all_eps if e.task_id in target_set]
    summary = summarize_headroom(filtered_eps, k_values=(1, 4, min(8, args.group_size)))
    if timing_totals["wall_s"] > 0:
        summary["timing"] = timing_totals
    summary["avg_completion_tokens_per_episode"] = round(
        sum(e.completion_tokens_total for e in filtered_eps) / max(1, len(filtered_eps)), 1
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "config": {
                    "split": args.split,
                    "model": args.model,
                    "lora_path": args.lora_path or None,
                    "group_size": args.group_size,
                    "max_turns": args.max_turns,
                    "temperature": args.temperature,
                    "max_tokens": args.max_tokens,
                    "enable_prefix_caching": not getattr(args, "disable_prefix_caching", False),
                },
                "summary": summary,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("\n================ HEADROOM GATE SUMMARY ================")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved summary -> {out_path} | raw episodes -> {ep_jsonl}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Pass@8 evaluation on train, val, or locked test split")
    parser.add_argument("--backend", default="vllm", choices=["vllm", "openai", "anthropic"])
    parser.add_argument("--tasks", default="data/tasks.jsonl")
    parser.add_argument("--splits", default="data/splits.json")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--sandbox-url", default=os.environ.get("SANDBOX_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--sandbox-token", default=os.environ.get("SANDBOX_TOKEN", ""))
    parser.add_argument("--llm-base-url", default="", help="Required only for --backend openai")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--lora-path", default="", help="Optional LoRA adapter directory for vLLM eval")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    parser.add_argument("--thinking", default="between_tools", choices=["between_tools", "adaptive"], help="--backend anthropic only")
    parser.add_argument("--effort", default="", help="--backend anthropic only: low|medium|high (empty = API default)")
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--max-turns", type=int, default=MAX_TURNS)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--max-tasks", type=int, default=0, help="0 = all tasks in split (60 for val, 75 for test)")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-concurrent", type=int, default=16)
    parser.add_argument("--gpu-util", type=float, default=0.80)
    parser.add_argument("--max-model-len", type=int, default=MAX_CONTEXT_TOKENS)
    parser.add_argument("--cuda-graph", action="store_true", help="Enable vLLM CUDA graphs (faster decode when sleep mode is not used)")
    parser.add_argument("--disable-prefix-caching", action="store_true", help="Disable vLLM prefix caching (for systems profiling ablation)")
    parser.add_argument("--out", default="results/headroom_gate_val.json")
    parser.add_argument("--episodes-jsonl", default="")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    asyncio.run(run_headroom_gate(args))


if __name__ == "__main__":
    main()
