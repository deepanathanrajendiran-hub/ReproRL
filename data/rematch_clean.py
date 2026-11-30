"""Re-match CLEAN tasks for already-curated BUG tasks to eliminate surface-diff metadata leakage.

Matches CLEAN commits from the exact same 22 upstream repos on the full 6-feature vector:
  (num_files, num_hunks, diff_lines, additions, deletions, add_ratio)
using standardized distance + strict `num_files == 1` and `num_hunks <= 2` parity with BUG tasks.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import tempfile
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

from data.build_venv import clone_upstream_repo
from data.curate import (
    CuratedTask,
    DiffStats,
    _checkout_clean_worktree,
    compute_diff_stats,
    get_top_level_tree,
    is_source_py_file,
    normalize_diff,
)
from env.protocol import MAX_DIFF_LINES
from mac_sandbox.runner import DockerSandboxRunner, ROOT_DIR


async def rematch_clean_tasks(tasks_jsonl: Path, *, max_commits: int = 600) -> List[CuratedTask]:
    raw_rows = [json.loads(ln) for ln in tasks_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    bugs_by_repo: Dict[str, List[CuratedTask]] = defaultdict(list)
    for d in raw_rows:
        if d["is_buggy"]:
            bugs_by_repo[d["repo"]].append(CuratedTask(**d))

    runner = DockerSandboxRunner(max_concurrent=8)
    final_tasks: List[CuratedTask] = []

    for repo, bug_tasks in bugs_by_repo.items():
        repo_key = bug_tasks[0].repo_key
        target_cleans = max(1, len(bug_tasks) // 2)
        upstream_dir = clone_upstream_repo(repo, depth=max_commits)
        # Fetch deeper history if shallow clone has fewer commits
        cnt = int(subprocess.check_output(["git", "-C", str(upstream_dir), "rev-list", "--count", "HEAD"], text=True).strip())
        if cnt < max_commits:
            subprocess.run(
                ["git", "-C", str(upstream_dir), "fetch", "--quiet", f"--depth={max_commits}"],
                check=False,
            )
        upstream_tree = get_top_level_tree(upstream_dir)
        verified_smoke_node = bug_tasks[0].gold_fail_to_pass[0] if bug_tasks[0].gold_fail_to_pass else ""

        log_out = subprocess.check_output(
            ["git", "-C", str(upstream_dir), "log", f"-n{max_commits}", "--no-merges", "--format=%H\t%s"],
            text=True,
        ).splitlines()

        clean_candidates: list[tuple[str, str, List[str], DiffStats]] = []
        for line in log_out:
            if "\t" not in line:
                continue
            sha, subject = line.split("\t", 1)
            low_sub = subject.lower()
            if any(w in low_sub for w in ("wip", "bump version", "release ", "revert", "merge ")):
                continue
            par = subprocess.run(
                ["git", "-C", str(upstream_dir), "rev-parse", "--verify", f"{sha}~1"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if par.returncode != 0:
                continue
            changed = subprocess.check_output(
                ["git", "-C", str(upstream_dir), "diff", "--name-only", f"{sha}~1", sha],
                text=True,
            ).splitlines()
            src_py = [f for f in changed if is_source_py_file(f)]
            # Strict parity with BUG tasks (1 modified source .py file)
            if len(src_py) != 1:
                continue
            raw_diff = subprocess.check_output(
                ["git", "-C", str(upstream_dir), "diff", f"{sha}~1", sha, "--", *src_py],
                text=True,
            )
            if not raw_diff.strip():
                continue
            norm_diff = normalize_diff(raw_diff)
            stats = compute_diff_stats(norm_diff)
            if stats.diff_lines < 4 or stats.diff_lines > MAX_DIFF_LINES:
                continue
            # Strict parity: BUG tasks have 88% hunks==1, 12% hunks==2, 0% hunks>=3
            if stats.num_hunks > 2:
                continue
            if not (0.35 <= stats.add_ratio <= 0.85):
                continue
            if stats.additions <= 1 and stats.deletions <= 1 and "__version__" in norm_diff:
                continue
            clean_candidates.append((sha, norm_diff, src_py, stats))

        sorted_bugs = sorted(bug_tasks, key=lambda t: (t.diff_stats["num_hunks"], t.diff_stats["diff_lines"]))
        used_shas: set[str] = set()
        clean_tasks: List[CuratedTask] = []
        tmp_root = Path(tempfile.mkdtemp(prefix=f"rematch_{repo_key}_"))
        try:
            for idx in range(target_cleans):
                q_pos = round(idx * (len(sorted_bugs) - 1) / max(1, target_cleans - 1)) if target_cleans > 1 else 0
                ref = sorted_bugs[q_pos].diff_stats

                def _dist(cand: tuple[str, str, List[str], DiffStats]) -> float:
                    st = cand[3]
                    return (
                        100.0 * abs(st.num_hunks - ref["num_hunks"])
                        + 60.0 * abs(st.add_ratio - ref["add_ratio"])
                        + 2.0 * abs(st.deletions - ref["deletions"])
                        + 1.5 * abs(st.additions - ref["additions"])
                        + 1.0 * abs(st.diff_lines - ref["diff_lines"])
                    )

                ranked = sorted((c for c in clean_candidates if c[0] not in used_shas), key=_dist)
                for sha, norm_diff, src_py, stats in ranked[:8]:
                    clean_dir = tmp_root / f"c_{sha[:8]}"
                    _checkout_clean_worktree(upstream_dir, sha, clean_dir)
                    smoke_ok = True
                    if verified_smoke_node:
                        test_file = verified_smoke_node.split("::", 1)[0]
                        if (clean_dir / test_file).is_file():
                            smoke = await runner.run_pytest_nodes(
                                nodes=[verified_smoke_node],
                                repo_dir=clean_dir,
                                repo_venv=repo_key,
                                timeout_s=6.0,
                            )
                            if smoke.timed_out or smoke.exit_code == 1:
                                smoke_ok = False
                    shutil.rmtree(clean_dir, ignore_errors=True)
                    if not smoke_ok:
                        continue
                    used_shas.add(sha)
                    clean_tasks.append(
                        CuratedTask(
                            task_id=f"clean__{repo_key}__{sha[:10]}",
                            repo=repo,
                            repo_key=repo_key,
                            label="CLEAN",
                            is_buggy=False,
                            base_commit=sha,
                            diff_text=norm_diff,
                            modified_files=src_py,
                            repo_tree=upstream_tree,
                            diff_stats=asdict(stats),
                            clean_commit=sha,
                            clean_smoke_node=verified_smoke_node,
                        )
                    )
                    break
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)

        # Keep exact 2:1 BUG:CLEAN ratio per repo
        kept_bugs = bug_tasks[: len(clean_tasks) * 2] if len(clean_tasks) < target_cleans else bug_tasks
        final_tasks.extend(kept_bugs + clean_tasks)
        print(f"[rematch] {repo_key}: {len(kept_bugs)} BUG + {len(clean_tasks)} CLEAN (pool={len(clean_candidates)})")

    with tasks_jsonl.open("w", encoding="utf-8") as f:
        for t in final_tasks:
            f.write(json.dumps(asdict(t)) + "\n")
    print(f"[done] Re-matched dataset saved: {len(final_tasks)} tasks -> {tasks_jsonl}")
    return final_tasks


if __name__ == "__main__":
    asyncio.run(rematch_clean_tasks(ROOT_DIR / "data" / "tasks.jsonl"))
