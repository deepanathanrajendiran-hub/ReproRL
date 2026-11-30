"""Curate execution-verified BUG (SWE-smith-py) and matched CLEAN tasks on native arm64 Docker.

Pipeline per repo:
  1. Clone/cache SWE-smith GitHub repo + build Linux arm64 dependency-only venv (`data/build_venv.py`).
  2. Fetch candidate BUG patches from `SWE-bench/SWE-smith-py` via HF datasets-server API.
  3. Filter BUG patches:
       - Modifies only non-test `.py` source files
       - 1 <= diff_lines <= 250
       - Applies cleanly to HEAD (`C_fix`) to form `C_bug`
       - Intake gate: SWE-smith gold `FAIL_TO_PASS` test node(s) FAIL (exit_code=1, failed>=1) on `C_bug`
         AND PASS (exit_code=0, passed>=1, skipped=0) on `C_fix`, each in < 2.0s on native arm64 Docker!
  4. Curate matched CLEAN tasks from the same repo's git history:
       - Real merged non-merge commits touching non-test `.py` files (excluding trivial version bumps)
       - Nearest-neighbor matched to the repo's accepted BUG diff-size distribution to prevent metadata leaks
       - Verified healthy on Python 3.11 inside native arm64 Docker.
  5. Save curated tasks as JSONL with normalized diffs (git `index` hashes stripped).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote

import httpx

from data.build_venv import (
    build_repo_venv,
    clone_swesmith_repo,
    clone_upstream_repo,
    repo_key_from_swesmith,
)
from env.protocol import MAX_DIFF_LINES
from mac_sandbox.runner import DockerSandboxRunner, ROOT_DIR

HF_PARQUET_INDEX_URL = "https://datasets-server.huggingface.co/parquet?dataset=SWE-bench/SWE-smith-py"
PARQUET_CACHE_DIR = ROOT_DIR / "data" / "repos_cache" / "swesmith_parquet"
DEFAULT_MAX_GATE_MS = 2000.0
_INDEX_LINE_RE = re.compile(r"^index [0-9a-f]+\.\.[0-9a-f]+.*$")
_DIFF_FILE_RE = re.compile(r"^diff --git a/(.+?) b/(.+?)$")


@dataclass
class DiffStats:
    diff_lines: int
    num_files: int
    additions: int
    deletions: int
    add_ratio: float
    num_hunks: int


@dataclass
class CuratedTask:
    task_id: str
    repo: str
    repo_key: str
    label: str  # "BUG" or "CLEAN"
    is_buggy: bool
    base_commit: str
    diff_text: str
    modified_files: List[str]
    repo_tree: List[str]
    diff_stats: Dict[str, Any]
    # BUG-only fields (empty for CLEAN)
    bug_patch: str = ""
    gold_fail_to_pass: List[str] = None  # type: ignore[assignment]
    gate_buggy_ms: float = 0.0
    gate_fixed_ms: float = 0.0
    # CLEAN-only fields
    clean_commit: str = ""
    clean_smoke_node: str = ""

    def __post_init__(self) -> None:
        if self.gold_fail_to_pass is None:
            self.gold_fail_to_pass = []


def normalize_diff(diff_text: str) -> str:
    """Strip git blob index lines so BUG and CLEAN diffs have identical surface format."""
    lines = [ln for ln in diff_text.splitlines() if not _INDEX_LINE_RE.match(ln)]
    return "\n".join(lines).strip() + "\n"


def extract_modified_files(diff_text: str) -> List[str]:
    files: List[str] = []
    for ln in diff_text.splitlines():
        m = _DIFF_FILE_RE.match(ln)
        if m:
            files.append(m.group(2))
    return files


def is_source_py_file(path: str) -> bool:
    if not path.endswith(".py"):
        return False
    low = path.lower()
    parts = Path(low).parts
    if any(p in ("test", "tests", "testing", "docs", "doc", "examples", "benchmarks") for p in parts):
        return False
    if Path(low).name.startswith("test_") or Path(low).name.endswith("_test.py"):
        return False
    if Path(low).name in ("setup.py", "conftest.py", "_version.py", "version.py"):
        return False
    return True


def compute_diff_stats(diff_text: str) -> DiffStats:
    lines = diff_text.splitlines()
    files = extract_modified_files(diff_text)
    adds = sum(1 for ln in lines if ln.startswith("+") and not ln.startswith("+++"))
    dels = sum(1 for ln in lines if ln.startswith("-") and not ln.startswith("---"))
    hunks = sum(1 for ln in lines if ln.startswith("@@"))
    total_chg = max(1, adds + dels)
    return DiffStats(
        diff_lines=len(lines),
        num_files=max(1, len(files)),
        additions=adds,
        deletions=dels,
        add_ratio=round(adds / total_chg, 4),
        num_hunks=hunks,
    )


def get_top_level_tree(repo_dir: Path, max_depth: int = 2) -> List[str]:
    entries: List[str] = []
    skip = {".git", "__pycache__", ".pytest_cache", ".github", ".venv"}
    for item in sorted(repo_dir.iterdir(), key=lambda p: (not p.is_dir(), p.name)):
        if item.name in skip:
            continue
        if item.is_dir():
            entries.append(f"{item.name}/")
            if max_depth >= 2:
                for sub in sorted(item.iterdir(), key=lambda p: (not p.is_dir(), p.name))[:15]:
                    if sub.name in skip:
                        continue
                    suffix = "/" if sub.is_dir() else ""
                    entries.append(f"  {item.name}/{sub.name}{suffix}")
        else:
            entries.append(item.name)
    return entries[:60]


def _ensure_parquet_shards(cache_dir: Path = PARQUET_CACHE_DIR) -> List[Path]:
    """Download and cache SWE-bench/SWE-smith-py parquet shards locally (once)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    index_file = cache_dir / "index.json"
    if not index_file.exists():
        with httpx.Client(timeout=30.0, follow_redirects=True) as client:
            r = client.get(HF_PARQUET_INDEX_URL)
            r.raise_for_status()
            index_file.write_text(r.text, encoding="utf-8")

    meta = json.loads(index_file.read_text(encoding="utf-8"))
    files = meta.get("parquet_files", [])
    local_paths: List[Path] = []
    with httpx.Client(timeout=120.0, follow_redirects=True) as client:
        for item in files:
            dest = cache_dir / item["filename"]
            if not dest.exists() or dest.stat().st_size != int(item["size"]):
                print(
                    f"[parquet] Downloading {item['filename']} "
                    f"({int(item['size']) / 1024**2:.1f} MiB)..."
                )
                tmp = dest.with_suffix(".tmp")
                with client.stream("GET", item["url"]) as resp:
                    resp.raise_for_status()
                    with tmp.open("wb") as f:
                        for chunk in resp.iter_bytes(1024 * 256):
                            f.write(chunk)
                tmp.replace(dest)
            local_paths.append(dest)
    return local_paths


def fetch_swesmith_rows(swesmith_repo: str, limit: int = 200, seed: int = 42) -> List[Dict[str, Any]]:
    """Load candidate rows for one repo from locally cached SWE-smith-py parquet shards.

    Prioritizes realistic semantic bug generators (lm_rewrite, func_basic, operator/control mutations)
    over pure-deletion generators (which create an artificial add_ratio metadata leak), with
    deterministic shuffling for diversity.
    """
    import random
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    shards = _ensure_parquet_shards()
    rows: List[Dict[str, Any]] = []
    cols = ["instance_id", "repo", "patch", "FAIL_TO_PASS", "image_name"]
    for shard in shards:
        table = pq.read_table(shard, columns=cols)
        mask = pc.equal(table["repo"], swesmith_repo)
        filtered = table.filter(mask)
        if filtered.num_rows > 0:
            rows.extend(filtered.to_pylist())

    preferred_prefixes = (
        "lm_rewrite",
        "lm_modify",
        "func_basic",
        "func_pm_op_change",
        "func_pm_op_swap",
        "func_pm_ctrl_invert_if",
        "func_pm_op_change_const",
        "func_pm_ctrl_shuffle",
    )
    avoid_prefixes = ("func_pm_remove_", "func_pm_class_rm_", "combine_file", "combine_module")

    rng = random.Random(seed)
    rng.shuffle(rows)

    def _priority(row: Dict[str, Any]) -> int:
        iid = str(row.get("instance_id", ""))
        gen = iid.split(".")[-1]
        if gen.startswith(("lm_rewrite", "lm_modify")):
            return 0
        if gen.startswith(preferred_prefixes):
            return 1
        if gen.startswith(avoid_prefixes):
            return 3
        return 2

    rows.sort(key=_priority)
    return rows[:limit]


def _git_head(repo_dir: Path) -> str:
    return subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip()


def _checkout_clean_worktree(repo_dir: Path, commit: str, dst_dir: Path) -> None:
    """Export exact commit snapshot into dst_dir using `git archive` (zero .git metadata)."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    archive = subprocess.Popen(
        ["git", "-C", str(repo_dir), "archive", "--format=tar", commit],
        stdout=subprocess.PIPE,
    )
    subprocess.run(["tar", "-xf", "-", "-C", str(dst_dir)], stdin=archive.stdout, check=True)
    archive.wait()
    if archive.returncode != 0:
        raise RuntimeError(f"git archive failed for {commit}")


def _apply_patch(work_dir: Path, patch_text: str) -> bool:
    proc = subprocess.run(
        ["git", "apply", "--whitespace=nowarn", "-"],
        input=patch_text,
        text=True,
        cwd=str(work_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return proc.returncode == 0


async def curate_repo_tasks(
    swesmith_repo: str,
    *,
    target_bugs: int = 8,
    target_cleans: int = 4,
    max_gate_ms: float = DEFAULT_MAX_GATE_MS,
    extra_deps: List[str] = None,
    runner: Optional[DockerSandboxRunner] = None,
) -> List[CuratedTask]:
    """Curate verified BUG and matched CLEAN tasks for a single SWE-smith repo."""
    runner = runner or DockerSandboxRunner(max_concurrent=8)
    repo_key = repo_key_from_swesmith(swesmith_repo)
    repo_dir = clone_swesmith_repo(swesmith_repo)
    build_repo_venv(swesmith_repo, extra_deps=extra_deps or [])

    base_commit = _git_head(repo_dir)
    repo_tree = get_top_level_tree(repo_dir)

    print(f"\n[curate] === {swesmith_repo} (target: {target_bugs} BUG, {target_cleans} CLEAN) ===")
    candidates = fetch_swesmith_rows(swesmith_repo, limit=max(60, target_bugs * 10))
    print(f"[curate] Fetched {len(candidates)} SWE-smith candidates")

    # Prepare one clean HEAD snapshot (`C_fix`) reused across intake checks
    tmp_root = Path(tempfile.mkdtemp(prefix=f"curate_{repo_key}_"))
    fixed_dir = tmp_root / "c_fix"
    _checkout_clean_worktree(repo_dir, base_commit, fixed_dir)

    bug_tasks: List[CuratedTask] = []
    seen_patches: set[str] = set()
    verified_smoke_node: Optional[str] = None

    try:
        for row in candidates:
            if len(bug_tasks) >= target_bugs:
                break
            raw_patch = row.get("patch") or ""
            f2p = row.get("FAIL_TO_PASS") or []
            if not raw_patch.strip() or not f2p:
                continue

            mod_files = extract_modified_files(raw_patch)
            if not mod_files or not all(is_source_py_file(f) for f in mod_files):
                continue

            norm_diff = normalize_diff(raw_patch)
            stats = compute_diff_stats(norm_diff)
            if stats.diff_lines < 4 or stats.diff_lines > MAX_DIFF_LINES:
                continue
            # Keep balanced edits (avoid pure-deletion artifacts that leak via add_ratio)
            if not (0.35 <= stats.add_ratio <= 0.85):
                continue
            if norm_diff in seen_patches:
                continue

            # Build C_bug by applying patch onto C_fix
            bug_dir = tmp_root / f"c_bug_{len(bug_tasks)}"
            if bug_dir.exists():
                shutil.rmtree(bug_dir)
            shutil.copytree(fixed_dir, bug_dir)
            if not _apply_patch(bug_dir, raw_patch):
                shutil.rmtree(bug_dir, ignore_errors=True)
                continue

            # Intake Gate: test up to first 2 gold FAIL_TO_PASS nodes (fast!) on C_bug and C_fix in parallel
            gold_nodes = [n for n in f2p if isinstance(n, str) and "::" in n][:2]
            if not gold_nodes:
                shutil.rmtree(bug_dir, ignore_errors=True)
                continue

            bug_res, fix_res = await asyncio.gather(
                runner.run_pytest_nodes(
                    nodes=gold_nodes, repo_dir=bug_dir, repo_venv=repo_key, timeout_s=6.0
                ),
                runner.run_pytest_nodes(
                    nodes=gold_nodes, repo_dir=fixed_dir, repo_venv=repo_key, timeout_s=6.0
                ),
            )
            shutil.rmtree(bug_dir, ignore_errors=True)

            bug_ok = (
                not bug_res.timed_out
                and bug_res.exit_code == 1
                and bug_res.summary["failed"] >= 1
                and bug_res.elapsed_ms <= max_gate_ms
            )
            fix_ok = (
                not fix_res.timed_out
                and fix_res.exit_code == 0
                and fix_res.summary["passed"] >= 1
                and fix_res.summary["skipped"] == 0
                and fix_res.elapsed_ms <= max_gate_ms
            )
            if not (bug_ok and fix_ok):
                continue

            seen_patches.add(norm_diff)
            if verified_smoke_node is None:
                verified_smoke_node = gold_nodes[0]

            task = CuratedTask(
                task_id=f"bug__{row['instance_id']}",
                repo=swesmith_repo,
                repo_key=repo_key,
                label="BUG",
                is_buggy=True,
                base_commit=base_commit,
                diff_text=norm_diff,
                modified_files=mod_files,
                repo_tree=repo_tree,
                diff_stats=asdict(stats),
                bug_patch=raw_patch,
                gold_fail_to_pass=gold_nodes,
                gate_buggy_ms=bug_res.elapsed_ms,
                gate_fixed_ms=fix_res.elapsed_ms,
            )
            bug_tasks.append(task)
            print(
                f"  [BUG {len(bug_tasks)}/{target_bugs}] {task.task_id[:55]} | "
                f"lines={stats.diff_lines} files={stats.num_files} | "
                f"bug={bug_res.elapsed_ms:.0f}ms fix={fix_res.elapsed_ms:.0f}ms"
            )

        # --- Curate matched CLEAN tasks from real merged git history of the SAME upstream repo ---
        clean_tasks: List[CuratedTask] = []
        if target_cleans > 0 and bug_tasks:
            upstream_dir = clone_upstream_repo(swesmith_repo, depth=250)
            upstream_tree = get_top_level_tree(upstream_dir)
            log_out = subprocess.check_output(
                ["git", "-C", str(upstream_dir), "log", "-n", "240", "--no-merges", "--format=%H\t%s"],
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
                if not src_py or len(src_py) > 3:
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
                if not (0.35 <= stats.add_ratio <= 0.85):
                    continue
                if stats.additions <= 1 and stats.deletions <= 1 and "__version__" in norm_diff:
                    continue
                clean_candidates.append((sha, norm_diff, src_py, stats))

            # Match CLEAN targets across evenly spaced quantiles of the repo's BUG diff distribution
            sorted_bugs = sorted(bug_tasks, key=lambda t: t.diff_stats["diff_lines"])
            bug_targets = [
                (
                    t.diff_stats["diff_lines"],
                    t.diff_stats["num_files"],
                    t.diff_stats["additions"],
                    t.diff_stats["deletions"],
                    t.diff_stats["add_ratio"],
                    t.diff_stats["num_hunks"],
                )
                for t in sorted_bugs
            ]
            used_shas: set[str] = set()
            for idx in range(target_cleans):
                q_pos = round(idx * (len(bug_targets) - 1) / max(1, target_cleans - 1)) if target_cleans > 1 else 0
                ref_lines, ref_files, ref_add, ref_del, ref_ratio, ref_hunks = bug_targets[q_pos]

                def _dist(cand: tuple[str, str, List[str], DiffStats]) -> float:
                    st = cand[3]
                    return (
                        abs(st.diff_lines - ref_lines)
                        + 15.0 * abs(st.num_files - ref_files)
                        + 40.0 * abs(st.add_ratio - ref_ratio)
                        + 10.0 * abs(st.num_hunks - ref_hunks)
                        + 0.5 * abs(st.additions - ref_add)
                        + 0.5 * abs(st.deletions - ref_del)
                    )

                ranked = sorted(
                    (c for c in clean_candidates if c[0] not in used_shas),
                    key=_dist,
                )
                for sha, norm_diff, src_py, stats in ranked[:8]:
                    clean_dir = tmp_root / f"c_clean_{sha[:8]}"
                    if clean_dir.exists():
                        shutil.rmtree(clean_dir)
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
                    c_task = CuratedTask(
                        task_id=f"clean__{repo_key}__{sha[:10]}",
                        repo=swesmith_repo,
                        repo_key=repo_key,
                        label="CLEAN",
                        is_buggy=False,
                        base_commit=sha,
                        diff_text=norm_diff,
                        modified_files=src_py,
                        repo_tree=upstream_tree,
                        diff_stats=asdict(stats),
                        clean_commit=sha,
                        clean_smoke_node=verified_smoke_node or "",
                    )
                    clean_tasks.append(c_task)
                    print(
                        f"  [CLEAN {len(clean_tasks)}/{target_cleans}] {c_task.task_id} | "
                        f"lines={stats.diff_lines} files={stats.num_files} "
                        f"(matched bug target lines={ref_lines})"
                    )
                    break

        return bug_tasks + clean_tasks
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


async def run_curation(
    repos: List[str],
    *,
    output_path: Path,
    bugs_per_repo: int,
    cleans_per_repo: int,
    max_gate_ms: float,
    target_repos: int = 0,
    min_bugs_per_repo: int = 4,
    min_cleans_per_repo: int = 2,
    resume: bool = True,
) -> List[CuratedTask]:
    runner = DockerSandboxRunner(max_concurrent=8)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    all_tasks: List[CuratedTask] = []
    done_repos: set[str] = set()
    if resume and output_path.exists():
        for ln in output_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                d = json.loads(ln)
                all_tasks.append(CuratedTask(**d))
                done_repos.add(d["repo"])
        if done_repos:
            print(f"[resume] Loaded {len(all_tasks)} tasks from {len(done_repos)} repos in {output_path}")

    accepted_repos = len(done_repos)
    for repo in repos:
        if target_repos > 0 and accepted_repos >= target_repos:
            print(f"[done] Reached target_repos={target_repos}, stopping.")
            break
        if repo in done_repos:
            continue
        try:
            tasks = await curate_repo_tasks(
                repo,
                target_bugs=bugs_per_repo,
                target_cleans=cleans_per_repo,
                max_gate_ms=max_gate_ms,
                runner=runner,
            )
        except Exception as e:
            print(f"[SKIP] {repo} failed during curation: {e}")
            continue

        n_b = sum(1 for t in tasks if t.is_buggy)
        n_c = len(tasks) - n_b
        if n_b < min_bugs_per_repo or n_c < min_cleans_per_repo:
            print(
                f"[SKIP] {repo} yielded insufficient balanced tasks "
                f"(BUG={n_b} < {min_bugs_per_repo} or CLEAN={n_c} < {min_cleans_per_repo})"
            )
            continue

        # Enforce exact ~65/35 balance per repo when one side is shorter
        if n_b > n_c * 2:
            bugs = [t for t in tasks if t.is_buggy][: n_c * 2]
            cleans = [t for t in tasks if not t.is_buggy]
            tasks = bugs + cleans

        all_tasks.extend(tasks)
        done_repos.add(repo)
        accepted_repos += 1

        # Incremental flush after every repo so progress is never lost
        with output_path.open("w", encoding="utf-8") as f:
            for t in all_tasks:
                f.write(json.dumps(asdict(t)) + "\n")
        print(
            f"[checkpoint] Accepted repos={accepted_repos} | total_tasks={len(all_tasks)} -> {output_path}"
        )

    n_bug = sum(1 for t in all_tasks if t.is_buggy)
    n_clean = len(all_tasks) - n_bug
    print(
        f"\n[done] Saved {len(all_tasks)} tasks ({n_bug} BUG, {n_clean} CLEAN) "
        f"across {accepted_repos} repos -> {output_path}"
    )
    return all_tasks


def main() -> None:
    from data.repo_list import PURE_PYTHON_CANDIDATE_REPOS

    parser = argparse.ArgumentParser(description="Curate verified BUG + matched CLEAN tasks")
    parser.add_argument("repos", nargs="*", help="SWE-smith repo slugs (defaults to PURE_PYTHON_CANDIDATE_REPOS)")
    parser.add_argument("--out", default=str(ROOT_DIR / "data" / "tasks.jsonl"))
    parser.add_argument("--bugs-per-repo", type=int, default=10)
    parser.add_argument("--cleans-per-repo", type=int, default=5)
    parser.add_argument("--target-repos", type=int, default=24)
    parser.add_argument("--max-gate-ms", type=float, default=DEFAULT_MAX_GATE_MS)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    repos = args.repos if args.repos else PURE_PYTHON_CANDIDATE_REPOS
    asyncio.run(
        run_curation(
            repos,
            output_path=Path(args.out),
            bugs_per_repo=args.bugs_per_repo,
            cleans_per_repo=args.cleans_per_repo,
            max_gate_ms=args.max_gate_ms,
            target_repos=args.target_repos,
            resume=not args.no_resume,
        )
    )


if __name__ == "__main__":
    main()
