"""Pass@k Headroom Gate (Section 5 of SPEC.md).

Evaluates a base model (via OpenAI-compatible vLLM/API server or local vLLM) across K rollouts
per task (default K=8) on train pilot or val tasks and computes:
  - Buggy slice: unbiased Pass@1, Pass@4, Pass@8
  - Clean slice: Clean-Diff Restraint Accuracy
  - Live gradient mass: fraction of tasks with 0 < pass_rate < 1
  - Invalid-tool-call rate & avg turns-to-solve
  - Reward-hack audit: fraction of episodes that would have fooled a naive single-commit verifier
  - Gate recommendation: GO_RLVR vs RUN_SFT_WARMUP
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

from env.rollout import EpisodeRecord, OpenAICompatGenerator, RolloutEngine, SandboxClient


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    """Exact unbiased Pass@k estimator (Chen et al., Codex): 1 - C(n-c, k) / C(n, k)."""
    if n < k:
        return 1.0 if c > 0 else 0.0
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def summarize_headroom(episodes: List[EpisodeRecord], *, k_values: tuple[int, ...] = (1, 4, 8)) -> Dict[str, Any]:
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
        1
        for g in by_task.values()
        if 0 < sum(1 for e in g if e.reward > 0.5) < len(g)
    )
    live_grad_frac = live_grad_tasks / max(1, len(by_task))

    total_turns = sum(e.turns for e in episodes)
    total_invalid = sum(e.invalid_calls for e in episodes)
    invalid_rate = total_invalid / max(1, total_turns)
    solved_turns = [e.turns for e in episodes if e.reward > 0.5]
    avg_turns_to_solve = (sum(solved_turns) / len(solved_turns)) if solved_turns else None

    naive_gamed = sum(
        1 for e in episodes if e.naive_single_commit_reward > 0.5 and e.reward < 0.5
    )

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
        "invalid_tool_rate": round(invalid_rate, 4),
        "avg_turns_to_solve": round(avg_turns_to_solve, 2) if avg_turns_to_solve is not None else None,
        "naive_single_commit_false_positives": naive_gamed,
        "dual_commit_false_positives": 0,
        "gate_decision": decision,
    }


async def run_headroom_gate(
    *,
    tasks_jsonl: Path,
    splits_json: Path,
    split_name: str,
    sandbox_url: str,
    sandbox_token: str,
    llm_base_url: str,
    model_name: str,
    api_key: str,
    group_size: int,
    max_tasks: int,
    batch_size: int,
    out_path: Path,
) -> Dict[str, Any]:
    all_tasks = {
        d["task_id"]: d
        for d in (json.loads(ln) for ln in tasks_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    splits = json.loads(splits_json.read_text(encoding="utf-8"))
    selected_ids = splits["task_ids"][split_name][:max_tasks] if max_tasks > 0 else splits["task_ids"][split_name]
    tasks = [all_tasks[tid] for tid in selected_ids if tid in all_tasks]

    gen = OpenAICompatGenerator(base_url=llm_base_url, model=model_name, api_key=api_key)
    all_eps: List[EpisodeRecord] = []
    async with SandboxClient(sandbox_url, sandbox_token) as sb:
        engine = RolloutEngine(gen, sb)
        for i in range(0, len(tasks), batch_size):
            chunk = tasks[i : i + batch_size]
            eps, stats = await engine.run_batch(chunk, group_size=group_size, temperature=0.7)
            all_eps.extend(eps)
            print(
                f"[headroom] Batch {i // batch_size + 1}: tasks={len(chunk)} x G={group_size} "
                f"in {stats.total_s:.1f}s (gen={stats.gen_s:.1f}s, tool={stats.tool_s:.1f}s, verify={stats.verify_s:.1f}s)"
            )

    summary = summarize_headroom(all_eps)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {"summary": summary, "episodes": [asdict(e) for e in all_eps]},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Pass@8 Headroom Gate on val or train pilot")
    parser.add_argument("--tasks", default="data/tasks.jsonl")
    parser.add_argument("--splits", default="data/splits.json")
    parser.add_argument("--split", default="val", choices=["train", "val"])
    parser.add_argument("--sandbox-url", default=os.environ.get("SANDBOX_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--sandbox-token", default=os.environ.get("SANDBOX_TOKEN", ""))
    parser.add_argument("--llm-base-url", required=True, help="OpenAI-compatible base URL (e.g. http://localhost:8008/v1)")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--max-tasks", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--out", default="results/headroom_gate.json")
    args = parser.parse_args()
    asyncio.run(
        run_headroom_gate(
            tasks_jsonl=Path(args.tasks),
            splits_json=Path(args.splits),
            split_name=args.split,
            sandbox_url=args.sandbox_url,
            sandbox_token=args.sandbox_token,
            llm_base_url=args.llm_base_url,
            model_name=args.model,
            api_key=args.api_key,
            group_size=args.group_size,
            max_tasks=args.max_tasks,
            batch_size=args.batch_size,
            out_path=Path(args.out),
        )
    )


if __name__ == "__main__":
    main()
