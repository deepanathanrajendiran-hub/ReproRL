"""Pre-materialize all .git-stripped task snapshots for a split on Mac disk before Colab connects."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from mac_sandbox.runner import ROOT_DIR
from mac_sandbox.task_store import TaskStore


async def prewarm(split: str, tasks_jsonl: Path, splits_json: Path) -> None:
    t0 = time.perf_counter()
    store = TaskStore(tasks_jsonl=tasks_jsonl)
    splits = json.loads(splits_json.read_text(encoding="utf-8"))
    ids = splits["task_ids"][split] if split != "all" else store.task_ids
    for i, tid in enumerate(ids, 1):
        snap = await store.get_snapshot(tid)
        assert not (snap.visible_dir / ".git").exists()
        assert not (snap.fixed_dir / ".git").exists()
        if i % 15 == 0 or i == len(ids):
            print(f"[prewarm] {i}/{len(ids)} snapshots materialized ({time.perf_counter() - t0:.1f}s)")
    print(f"[done] Pre-warmed {len(ids)} '{split}' snapshots cleanly (.git stripped)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-warm .git-stripped Mac task snapshots")
    parser.add_argument("--split", default="val", choices=["val", "train", "test", "all"])
    parser.add_argument("--tasks", default=str(ROOT_DIR / "data" / "tasks.jsonl"))
    parser.add_argument("--splits", default=str(ROOT_DIR / "data" / "splits.json"))
    args = parser.parse_args()
    asyncio.run(prewarm(args.split, Path(args.tasks), Path(args.splits)))


if __name__ == "__main__":
    main()
