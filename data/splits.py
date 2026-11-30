"""Strict repo-disjoint train / val / test split builder with SHA-256 lock."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from mac_sandbox.runner import ROOT_DIR


def build_repo_disjoint_splits(
    tasks_jsonl: Path,
    *,
    output_path: Path,
    val_repo_frac: float = 0.16,
    test_repo_frac: float = 0.24,
    seed: int = 42,
) -> Dict[str, object]:
    tasks = [json.loads(ln) for ln in tasks_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_repo: Dict[str, List[str]] = defaultdict(list)
    for t in tasks:
        by_repo[t["repo_key"]].append(t["task_id"])

    repos = sorted(by_repo.keys())
    if len(repos) < 3:
        raise ValueError(f"Need at least 3 repos for repo-disjoint train/val/test splits (got {len(repos)})")

    rng = random.Random(seed)
    rng.shuffle(repos)

    n_test = max(1, round(len(repos) * test_repo_frac))
    n_val = max(1, round(len(repos) * val_repo_frac))
    if n_test + n_val >= len(repos):
        n_test, n_val = 1, 1

    test_repos = sorted(repos[:n_test])
    val_repos = sorted(repos[n_test : n_test + n_val])
    train_repos = sorted(repos[n_test + n_val :])

    # Hard anti-leakage invariant
    assert set(train_repos).isdisjoint(val_repos)
    assert set(train_repos).isdisjoint(test_repos)
    assert set(val_repos).isdisjoint(test_repos)

    def _ids(rlist: List[str]) -> List[str]:
        out: List[str] = []
        for r in rlist:
            out.extend(sorted(by_repo[r]))
        return out

    payload = {
        "source_jsonl": str(tasks_jsonl.name),
        "seed": seed,
        "repos": {"train": train_repos, "val": val_repos, "test": test_repos},
        "task_ids": {
            "train": _ids(train_repos),
            "val": _ids(val_repos),
            "test": _ids(test_repos),
        },
        "counts": {
            "train": len(_ids(train_repos)),
            "val": len(_ids(val_repos)),
            "test": len(_ids(test_repos)),
        },
    }
    encoded = json.dumps(payload, indent=2, sort_keys=True)
    payload["sha256"] = hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Build frozen repo-disjoint splits.json")
    parser.add_argument("jsonl", help="Path to curated tasks JSONL")
    parser.add_argument("--out", default=str(ROOT_DIR / "data" / "splits.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    res = build_repo_disjoint_splits(Path(args.jsonl), output_path=Path(args.out), seed=args.seed)
    print(json.dumps({"counts": res["counts"], "repos": res["repos"], "sha256": res["sha256"]}, indent=2))


if __name__ == "__main__":
    main()
