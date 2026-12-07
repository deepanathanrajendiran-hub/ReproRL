"""Re-grade every winning BUG submission in fresh sandbox containers (flaky-test / reproducibility audit).

Each winning episode's submitted test is sent to the same `/task/{id}/submit` dual-commit verifier used
during evaluation (fresh `docker run --rm` containers per commit, `--network=none`, same 10 s timeout),
`--repeats` times. A win counts as reproduced only if every re-grade returns reward 1.0
(fails on the buggy commit, passes on the fixed commit).

Usage:
    python -m eval.regrade_winners --episodes results/eval_test_v3_step30.episodes.jsonl \
        --out <path>.json --repeats 3
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from env.rollout import SandboxClient


async def regrade(
    episodes_path: Path, *, repeats: int, timeout_s: float, sandbox_url: str, token: str, concurrency: int
) -> Dict[str, Any]:
    eps = [json.loads(ln) for ln in episodes_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    wins = [e for e in eps if e["is_buggy"] and e["reward"] >= 1.0]
    sem = asyncio.Semaphore(concurrency)
    t0 = time.perf_counter()

    async with SandboxClient(sandbox_url, token, timeout_s=120.0) as sb:

        async def one(e: Dict[str, Any]) -> Dict[str, Any]:
            async with sem:
                res = await sb.submit(e["task_id"], e["verdict"], e["submitted_test"], timeout_s=timeout_s)
            return {
                "reward": float(res["reward"]),
                "reason": res["reason"],
                "buggy_exit_code": res.get("buggy_exit_code"),
                "fixed_exit_code": res.get("fixed_exit_code"),
            }

        runs = await asyncio.gather(*(one(e) for e in wins for _ in range(repeats)))

    per_win: List[Dict[str, Any]] = []
    for i, e in enumerate(wins):
        rs = runs[i * repeats : (i + 1) * repeats]
        per_win.append(
            {
                "task_id": e["task_id"],
                "rollout_idx": e["rollout_idx"],
                "original_reason": e.get("verify_reason"),
                "regrade_rewards": [r["reward"] for r in rs],
                "regrade_reasons": sorted({r["reason"] for r in rs}),
                "exit_codes_buggy_fixed": sorted({(r["buggy_exit_code"], r["fixed_exit_code"]) for r in rs}),
            }
        )
    reproduced = [w for w in per_win if all(r == 1.0 for r in w["regrade_rewards"])]
    not_reproduced = [w for w in per_win if w not in reproduced]
    return {
        "episodes_file": str(episodes_path),
        "n_winning_submissions": len(wins),
        "repeats_per_submission": repeats,
        "n_regrades": len(runs),
        "verifier_timeout_s": timeout_s,
        "reproduced_every_time": len(reproduced),
        "not_reproduced": [
            {k: w[k] for k in ("task_id", "rollout_idx", "regrade_rewards", "regrade_reasons")} for w in not_reproduced
        ],
        "regrade_reason_counts": dict(Counter(r["reason"] for r in runs)),
        "wall_s": round(time.perf_counter() - t0, 1),
        "per_win": per_win,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Re-grade winning BUG submissions in fresh sandbox containers")
    p.add_argument("--episodes", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--timeout-s", type=float, default=10.0, help="Same per-commit timeout as the eval verifier")
    p.add_argument("--concurrency", type=int, default=12)
    p.add_argument("--sandbox-url", default=os.environ.get("SANDBOX_URL", "http://127.0.0.1:8000"))
    p.add_argument("--sandbox-token", default=os.environ.get("SANDBOX_TOKEN", ""))
    a = p.parse_args()
    out = asyncio.run(
        regrade(
            Path(a.episodes),
            repeats=a.repeats,
            timeout_s=a.timeout_s,
            sandbox_url=a.sandbox_url,
            token=a.sandbox_token,
            concurrency=a.concurrency,
        )
    )
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(
        f"[regrade] {out['reproduced_every_time']}/{out['n_winning_submissions']} reproduced on all "
        f"{out['repeats_per_submission']} re-grades ({out['n_regrades']} runs, {out['wall_s']} s) "
        f"| reasons={out['regrade_reason_counts']}"
    )


if __name__ == "__main__":
    main()
