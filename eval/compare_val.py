"""Paired bootstrap comparison (10,000 resamples, 95% CI) between two val/test episode JSONLs.

Follows docs/PREREG.md primary metrics:
  - BUG slice: unbiased Pass@1, Pass@4, Pass@8 (paired by task_id)
  - CLEAN slice: Clean-Diff Restraint Accuracy (paired by task_id)
  - Efficiency: invalid tool rate, avg turns to solve, timeout/final-turn-not-submit rate
  - Reward-hack audit: naive single-commit false positives vs dual-commit false positives
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    if n < k:
        return 1.0 if c > 0 else 0.0
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def load_by_task(jsonl_path: Path) -> Dict[str, List[Dict[str, Any]]]:
    by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for ln in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        d = json.loads(ln)
        by_task[d["task_id"]].append(d)
    return dict(by_task)


def paired_bootstrap_ci(
    a_vals: List[float],
    b_vals: List[float],
    *,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> Dict[str, float]:
    assert len(a_vals) == len(b_vals) and len(a_vals) > 0
    n = len(a_vals)
    diffs = [b - a for a, b in zip(a_vals, b_vals)]
    obs_a = sum(a_vals) / n
    obs_b = sum(b_vals) / n
    obs_diff = obs_b - obs_a

    rng = random.Random(seed)
    boot_diffs: List[float] = []
    pos = 0
    neg = 0
    for _ in range(n_resamples):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        m = s / n
        boot_diffs.append(m)
        if m > 0:
            pos += 1
        elif m < 0:
            neg += 1

    boot_diffs.sort()
    lo = boot_diffs[int(0.025 * n_resamples)]
    hi = boot_diffs[int(0.975 * n_resamples)]
    # Two-sided bootstrap p-value approximation (exact 1.0 when all resampled diffs are 0)
    if pos == 0 and neg == 0:
        p_two = 1.0
    else:
        non_pos = n_resamples - pos
        non_neg = n_resamples - neg
        p_two = min(1.0, 2.0 * min(non_pos, non_neg) / n_resamples)
    return {
        "baseline": round(obs_a, 4),
        "candidate": round(obs_b, 4),
        "delta": round(obs_diff, 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
        "p_boot_two_sided": round(p_two, 4),
    }


def _task_stats(eps: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(eps)
    c = sum(1 for e in eps if float(e["reward"]) > 0.5)
    inv = sum(int(e.get("invalid_calls", 0)) for e in eps)
    turns = sum(int(e.get("turns", 0)) for e in eps)
    final_not_sub = sum(1 for e in eps if "final_turn" in str(e.get("verify_reason", "")))
    naive_fp = sum(
        1
        for e in eps
        if float(e.get("naive_single_commit_reward", 0.0)) > 0.5 and float(e["reward"]) < 0.5
    )
    return {
        "n": n,
        "c": c,
        "p1": unbiased_pass_at_k(n, c, 1),
        "p4": unbiased_pass_at_k(n, c, min(4, n)),
        "p8": unbiased_pass_at_k(n, c, min(8, n)),
        "mean_rew": c / max(1, n),
        "inv_rate": inv / max(1, turns),
        "final_not_sub_rate": final_not_sub / max(1, n),
        "naive_fp": naive_fp,
    }


def compare_runs(
    baseline_path: Path,
    candidate_path: Path,
    *,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> Dict[str, Any]:
    base_map = load_by_task(baseline_path)
    cand_map = load_by_task(candidate_path)
    common_ids = sorted(set(base_map) & set(cand_map))
    if not common_ids:
        raise ValueError("No overlapping task_ids between baseline and candidate episodes")

    bug_ids = [tid for tid in common_ids if base_map[tid][0]["is_buggy"]]
    clean_ids = [tid for tid in common_ids if not base_map[tid][0]["is_buggy"]]

    base_s = {tid: _task_stats(base_map[tid]) for tid in common_ids}
    cand_s = {tid: _task_stats(cand_map[tid]) for tid in common_ids}

    bug_p1 = paired_bootstrap_ci([base_s[t]["p1"] for t in bug_ids], [cand_s[t]["p1"] for t in bug_ids], n_resamples=n_resamples, seed=seed)
    bug_p4 = paired_bootstrap_ci([base_s[t]["p4"] for t in bug_ids], [cand_s[t]["p4"] for t in bug_ids], n_resamples=n_resamples, seed=seed + 1)
    bug_p8 = paired_bootstrap_ci([base_s[t]["p8"] for t in bug_ids], [cand_s[t]["p8"] for t in bug_ids], n_resamples=n_resamples, seed=seed + 2)
    clean_acc = paired_bootstrap_ci([base_s[t]["mean_rew"] for t in clean_ids], [cand_s[t]["mean_rew"] for t in clean_ids], n_resamples=n_resamples, seed=seed + 3)
    all_rew = paired_bootstrap_ci([base_s[t]["mean_rew"] for t in common_ids], [cand_s[t]["mean_rew"] for t in common_ids], n_resamples=n_resamples, seed=seed + 4)
    inv_rate = paired_bootstrap_ci([base_s[t]["inv_rate"] for t in common_ids], [cand_s[t]["inv_rate"] for t in common_ids], n_resamples=n_resamples, seed=seed + 5)
    fns_rate = paired_bootstrap_ci([base_s[t]["final_not_sub_rate"] for t in common_ids], [cand_s[t]["final_not_sub_rate"] for t in common_ids], n_resamples=n_resamples, seed=seed + 6)

    # Per-repo delta summary
    repos = sorted({base_map[t][0]["repo_key"] for t in common_ids})
    per_repo: Dict[str, Any] = {}
    for rk in repos:
        rb = [t for t in bug_ids if base_map[t][0]["repo_key"] == rk]
        rc = [t for t in clean_ids if base_map[t][0]["repo_key"] == rk]
        per_repo[rk] = {
            "bug_pass@1": (
                round(sum(base_s[t]["p1"] for t in rb) / len(rb), 4),
                round(sum(cand_s[t]["p1"] for t in rb) / len(rb), 4),
            ),
            "bug_pass@8": (
                round(sum(base_s[t]["p8"] for t in rb) / len(rb), 4),
                round(sum(cand_s[t]["p8"] for t in rb) / len(rb), 4),
            ),
            "clean_restraint": (
                round(sum(base_s[t]["mean_rew"] for t in rc) / len(rc), 4),
                round(sum(cand_s[t]["mean_rew"] for t in rc) / len(rc), 4),
            ),
        }

    # Task-level win/loss on BUG Pass@8
    gained = [t for t in bug_ids if base_s[t]["c"] == 0 and cand_s[t]["c"] > 0]
    lost = [t for t in bug_ids if base_s[t]["c"] > 0 and cand_s[t]["c"] == 0]
    base_eps_all = [e for t in common_ids for e in base_map[t]]
    cand_eps_all = [e for t in common_ids for e in cand_map[t]]

    return {
        "baseline_path": str(baseline_path),
        "candidate_path": str(candidate_path),
        "n_common_tasks": len(common_ids),
        "n_bug_tasks": len(bug_ids),
        "n_clean_tasks": len(clean_ids),
        "n_resamples": n_resamples,
        "paired_metrics": {
            "bug_pass@1": bug_p1,
            "bug_pass@4": bug_p4,
            "bug_pass@8": bug_p8,
            "clean_restraint": clean_acc,
            "overall_reward": all_rew,
            "invalid_tool_rate": inv_rate,
            "final_turn_not_submit_rate": fns_rate,
        },
        "bug_pass8_tasks": {
            "baseline_solved": sum(1 for t in bug_ids if base_s[t]["c"] > 0),
            "candidate_solved": sum(1 for t in bug_ids if cand_s[t]["c"] > 0),
            "gained_tasks": gained,
            "lost_tasks": lost,
        },
        "verdict_counts": {
            "baseline_bug": dict(Counter(e["verdict"] for e in base_eps_all if e["is_buggy"])),
            "candidate_bug": dict(Counter(e["verdict"] for e in cand_eps_all if e["is_buggy"])),
            "baseline_clean": dict(Counter(e["verdict"] for e in base_eps_all if not e["is_buggy"])),
            "candidate_clean": dict(Counter(e["verdict"] for e in cand_eps_all if not e["is_buggy"])),
        },
        "naive_single_commit_fp": {
            "baseline": sum(base_s[t]["naive_fp"] for t in common_ids),
            "candidate": sum(cand_s[t]["naive_fp"] for t in common_ids),
        },
        "per_repo": per_repo,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired bootstrap comparison of two val/test episode JSONLs")
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    res = compare_runs(
        Path(args.baseline),
        Path(args.candidate),
        n_resamples=args.resamples,
        seed=args.seed,
    )
    txt = json.dumps(res, indent=2)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
