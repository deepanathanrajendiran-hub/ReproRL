"""Distill mechanically verified (R = 1.0) multi-turn SFT warmup traces from a teacher via LiteLLM.

Strict anti-leakage guarantees:
  - Runs ONLY on `train` split tasks (`13` train repos, `195` tasks) — hard-asserts zero overlap
    with `val` or `test` repos.
  - Every BUG trace MUST pass the isolated Mac Docker dual-commit verifier (`reward == 1.0`).
  - Filters out malformed tool calls (`invalid_calls == 0`) and blind 1-turn guesses (`turns >= 2`).
  - Every kept turn follows <think>...</think><action>{...}</action>, and every verdict is backed by
    run_pytest (CLEAN needs a passing test). See `is_clean_sft_winner`.
  - Incremental per-batch JSONL saving + resume so disconnects never waste API calls.

Usage:
  LITELLM_API_KEY=<key> SANDBOX_TOKEN=<token> \\
    uv run python -m data.distill_sft \\
      --llm-base-url http://127.0.0.1:4000/v1 \\
      --model chatgpt/gpt-6.1-sol \\
      --attempts-per-task 3 \\
      --max-winners-per-task 2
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
from typing import Any, Dict, List

from env.rollout import EpisodeRecord, OpenAICompatGenerator, RolloutEngine, SandboxClient
from mac_sandbox.runner import ROOT_DIR
from env.protocol import MAX_TURNS, is_well_formed_turn, pytest_exit_codes, normalize_turn


def _load_existing(raw_jsonl: Path) -> tuple[List[dict], Dict[str, int], Dict[str, int]]:
    if not raw_jsonl.exists():
        return [], defaultdict(int), defaultdict(int)
    rows: List[dict] = []
    attempts: Dict[str, int] = defaultdict(int)
    winners: Dict[str, int] = defaultdict(int)
    for ln in raw_jsonl.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        d = json.loads(ln)
        rows.append(d)
        tid = d["task_id"]
        attempts[tid] += 1
        if is_clean_sft_winner(d):
            winners[tid] += 1
    return rows, attempts, winners


def is_clean_sft_winner(ep: Dict[str, Any]) -> bool:
    """Keep ONLY mechanically verified R=1.0 traces that also teach the right process.

    - every assistant turn is <think>2-4 sentences</think> + exactly one <action>{json}</action>
      (after `normalize_turn` drops stray backend text before </action>);
    - no malformed calls and no blind 1-turn guesses;
    - every verdict is backed by run_pytest: BUG traces ran a test, and CLEAN traces ran at least one
      test that PASSED before submitting (SFT v1 taught "no test -> CLEAN" because 70/77 CLEAN traces
      never ran one).
    """
    if not (
        float(ep.get("reward", 0.0)) > 0.5
        and int(ep.get("invalid_calls", 1)) == 0
        and int(ep.get("turns", 0)) >= 2
        and ep.get("verdict") in ("BUG", "CLEAN")
    ):
        return False
    messages = ep.get("messages") or []
    if not all(is_well_formed_turn(normalize_turn(m["content"])) for m in messages if m["role"] == "assistant"):
        return False
    exit_codes = pytest_exit_codes(messages)
    if ep["verdict"] == "CLEAN":
        return 0 in exit_codes
    return bool(exit_codes)


def export_verified_sft(raw_rows: List[dict], out_path: Path, *, max_per_task: int) -> Dict[str, int]:
    """Deduplicate and export clean winning multi-turn trajectories to SFT JSONL.

    Assistant turns are written through `normalize_turn`. When a task has more winners than
    `max_per_task`, traces that ran pytest more than once (the teacher iterated on a test, e.g. fixed its
    own broken test) are kept first: SFT v1 never showed recovery.
    """
    per_task: Dict[str, int] = defaultdict(int)
    seen_assistant_seqs: set[tuple[str, ...]] = set()
    kept: List[dict] = []

    winners = [d for d in raw_rows if is_clean_sft_winner(d)]
    winners.sort(key=lambda d: len(pytest_exit_codes(d["messages"])) < 2)  # stable: iterated first
    for d in winners:
        tid = d["task_id"]
        if per_task[tid] >= max_per_task:
            continue
        messages = [
            {**m, "content": normalize_turn(m["content"])} if m["role"] == "assistant" else m
            for m in d["messages"]
        ]
        asst_sig = (tid, *(m["content"] for m in messages if m["role"] == "assistant"))
        if asst_sig in seen_assistant_seqs:
            continue
        seen_assistant_seqs.add(asst_sig)
        per_task[tid] += 1
        exit_codes = pytest_exit_codes(messages)
        kept.append(
            {
                "task_id": tid,
                "repo_key": d["repo_key"],
                "label": d["label"],
                "is_buggy": d["is_buggy"],
                "turns": d["turns"],
                "verdict": d["verdict"],
                "pytest_exit_codes": exit_codes,
                "iterated": len(exit_codes) >= 2,
                "messages": messages,
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in kept:
            f.write(json.dumps(row) + "\n")

    n_bug = sum(1 for r in kept if r["is_buggy"])
    n_clean = len(kept) - n_bug
    bug_tasks = len({r["task_id"] for r in kept if r["is_buggy"]})
    clean_tasks = len({r["task_id"] for r in kept if not r["is_buggy"]})
    return {
        "total_sft_traces": len(kept),
        "bug_traces": n_bug,
        "clean_traces": n_clean,
        "unique_bug_tasks": bug_tasks,
        "unique_clean_tasks": clean_tasks,
        "iterated_traces": sum(1 for r in kept if r["iterated"]),
    }


async def run_distillation(args: argparse.Namespace) -> Dict[str, Any]:
    tasks_jsonl = Path(args.tasks)
    splits_json = Path(args.splits)
    raw_out = Path(args.raw_out)
    sft_out = Path(args.sft_out)

    splits = json.loads(splits_json.read_text(encoding="utf-8"))
    train_repos = set(splits["repos"]["train"])
    val_repos = set(splits["repos"]["val"])
    test_repos = set(splits["repos"]["test"])
    assert train_repos.isdisjoint(val_repos) and train_repos.isdisjoint(test_repos), "Split leakage detected!"

    all_tasks = {
        d["task_id"]: d
        for d in (json.loads(ln) for ln in tasks_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    train_ids = list(splits["task_ids"]["train"])
    if args.max_tasks > 0:
        train_ids = train_ids[: args.max_tasks]
    tasks = [all_tasks[tid] for tid in train_ids if tid in all_tasks]

    # Hard anti-leakage assertion on every single selected task
    for t in tasks:
        assert t["repo_key"] in train_repos, f"Leakage blocked: {t['task_id']} not in train repos!"

    raw_rows, attempts_map, winners_map = _load_existing(raw_out)
    if raw_rows:
        print(
            f"[resume] Loaded {len(raw_rows)} prior attempts "
            f"({sum(winners_map.values())} clean winners across {sum(1 for v in winners_map.values() if v > 0)} tasks)"
        )

    gen = OpenAICompatGenerator(
        base_url=args.llm_base_url,
        model=args.model,
        api_key=args.api_key,
        max_concurrent=args.max_concurrent,
        use_stop=not args.no_stop,
    )

    raw_out.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    async with SandboxClient(args.sandbox_url, args.sandbox_token, timeout_s=90.0) as sb:
        engine = RolloutEngine(gen, sb, max_turns=args.max_turns, pytest_timeout_s=10.0)

        for round_idx in range(1, args.attempts_per_task + 1):
            todo = [
                t
                for t in tasks
                if winners_map[t["task_id"]] < args.max_winners_per_task
                and attempts_map[t["task_id"]] < round_idx
            ]
            if not todo:
                continue

            print(
                f"\n[distill] === Round {round_idx}/{args.attempts_per_task} | "
                f"remaining_tasks={len(todo)} | model={args.model} ==="
            )
            n_batches = math.ceil(len(todo) / args.batch_size)
            for b in range(n_batches):
                chunk = todo[b * args.batch_size : (b + 1) * args.batch_size]
                eps, stats = await engine.run_batch(
                    chunk,
                    group_size=1,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                )
                batch_wins = 0
                batch_bug_wins = 0
                batch_bugs = 0
                with raw_out.open("a", encoding="utf-8") as f:
                    for e in eps:
                        d = asdict(e)
                        f.write(json.dumps(d) + "\n")
                        raw_rows.append(d)
                        attempts_map[e.task_id] += 1
                        if e.is_buggy:
                            batch_bugs += 1
                        if is_clean_sft_winner(d):
                            winners_map[e.task_id] += 1
                            batch_wins += 1
                            if e.is_buggy:
                                batch_bug_wins += 1

                print(
                    f"  [R{round_idx} B{b+1}/{n_batches}] wins={batch_wins}/{len(eps)} "
                    f"(bug_wins={batch_bug_wins}/{batch_bugs}) | "
                    f"total_winners={sum(winners_map.values())} | "
                    f"time={stats.total_s:.1f}s (gen={stats.gen_s:.1f}s, tool={stats.tool_s:.1f}s, ver={stats.verify_s:.1f}s)"
                )

    summary = export_verified_sft(raw_rows, sft_out, max_per_task=args.max_winners_per_task)
    summary["elapsed_min"] = round((time.perf_counter() - t_start) / 60.0, 2)
    summary["model"] = args.model
    summary["total_raw_attempts"] = len(raw_rows)
    print("\n================ SFT DISTILLATION SUMMARY ================")
    print(json.dumps(summary, indent=2))
    print(f"Saved verified SFT dataset -> {sft_out}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill verified R=1.0 SFT traces on train split via LiteLLM")
    parser.add_argument("--llm-base-url", default=os.environ.get("LITELLM_BASE_URL", "http://127.0.0.1:4000/v1"))
    parser.add_argument("--api-key", default=os.environ.get("LITELLM_API_KEY") or os.environ.get("OPENAI_API_KEY", ""))
    parser.add_argument("--model", required=True, help="Model ID exposed by your LiteLLM proxy")
    parser.add_argument("--sandbox-url", default=os.environ.get("SANDBOX_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--sandbox-token", default=os.environ.get("SANDBOX_TOKEN", ""))
    parser.add_argument("--tasks", default=str(ROOT_DIR / "data" / "tasks.jsonl"))
    parser.add_argument("--splits", default=str(ROOT_DIR / "data" / "splits.json"))
    # v2 = <think>/<action> format, 8 turns, test-backed verdicts. v1 files (old <tool_call> format) stay untouched.
    parser.add_argument("--raw-out", default=str(ROOT_DIR / "data" / "sft_raw_train_v2.jsonl"))
    parser.add_argument("--sft-out", default=str(ROOT_DIR / "data" / "sft_verified_train_v2.jsonl"))
    parser.add_argument("--attempts-per-task", type=int, default=3)
    parser.add_argument("--max-winners-per-task", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-concurrent", type=int, default=8)
    parser.add_argument("--max-turns", type=int, default=MAX_TURNS)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--max-tasks", type=int, default=0, help="0 = all 195 train tasks")
    parser.add_argument("--no-stop", action="store_true", help="Disable stop tokens (for reasoning models)")
    args = parser.parse_args()
    if not args.api_key:
        raise SystemExit("Set LITELLM_API_KEY (or pass --api-key) to authenticate with http://127.0.0.1:4000/v1")
    asyncio.run(run_distillation(args))


if __name__ == "__main__":
    main()
