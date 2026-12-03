"""On-demand, .git-stripped task snapshot materializer and cache for Mac sandbox server.

Materializes each curated task's `(visible_dir, fixed_dir)` once from local git caches using
`git archive` (guaranteeing zero `.git` metadata ever enters a sandbox container or tool call).
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

from data.build_venv import REPOS_CACHE_DIR, upstream_owner_repo
from env.local_tools import LocalRepoTools
from mac_sandbox.runner import ROOT_DIR

DEFAULT_TASKS_JSONL = Path(os.environ.get("SANDBOX_TASKS_JSONL", str(ROOT_DIR / "data" / "tasks.jsonl")))
SNAPSHOTS_ROOT = Path(os.environ.get("SANDBOX_SNAPSHOTS_DIR", str(ROOT_DIR / "data" / "snapshots")))


@dataclass(frozen=True)
class TaskMeta:
    task_id: str
    repo: str
    repo_key: str
    label: str
    is_buggy: bool
    base_commit: str
    diff_text: str
    modified_files: list[str]
    repo_tree: list[str]
    bug_patch: str = ""
    clean_commit: str = ""


@dataclass(frozen=True)
class TaskSnapshot:
    meta: TaskMeta
    visible_dir: Path  # C_bug for BUG tasks, C_clean for CLEAN tasks (.git stripped)
    fixed_dir: Path    # C_fix for BUG tasks, same as visible_dir for CLEAN tasks (.git stripped)


def _git_archive_to_dir(git_repo_dir: Path, commit: str, dst_dir: Path) -> None:
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    archive = subprocess.Popen(
        ["git", "-C", str(git_repo_dir), "archive", "--format=tar", commit],
        stdout=subprocess.PIPE,
    )
    subprocess.run(["tar", "-xf", "-", "-C", str(dst_dir)], stdin=archive.stdout, check=True)
    archive.wait()
    if archive.returncode != 0:
        raise RuntimeError(f"git archive failed for {git_repo_dir} @ {commit}")


def _patch_paths(patch_text: str) -> set[str]:
    """Repo-relative paths a unified diff touches (from its `--- a/` and `+++ b/` headers)."""
    paths: set[str] = set()
    for line in patch_text.splitlines():
        for prefix in ("--- a/", "+++ b/"):
            if line.startswith(prefix):
                paths.add(line[len(prefix) :].split("\t", 1)[0].strip())
    return paths


def _read_or_none(path: Path) -> Optional[bytes]:
    return path.read_bytes() if path.is_file() else None


def _apply_patch_strict(work_dir: Path, patch_text: str) -> None:
    # Snapshots live inside the multi_rl git work tree. Without a ceiling, `git apply` discovers that
    # outer repo, resolves the patch paths against its root and silently skips them with exit 0,
    # leaving the "buggy" snapshot byte-identical to the fixed one.
    env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(work_dir.resolve().parent)}
    paths = _patch_paths(patch_text)
    before = {p: _read_or_none(work_dir / p) for p in paths}
    proc = subprocess.run(
        ["git", "apply", "--whitespace=nowarn", "-"],
        input=patch_text,
        text=True,
        cwd=str(work_dir),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git apply failed: {proc.stderr.strip()}")
    # git-independent proof the patch landed: every touched file must actually have changed.
    unchanged = sorted(p for p, old in before.items() if _read_or_none(work_dir / p) == old)
    if not paths or unchanged:
        raise RuntimeError(f"git apply exited 0 but did not modify: {unchanged or 'no file headers in patch'}")


class TaskStore:
    """Loads curated tasks JSONL and lazily materializes .git-free snapshots on Mac disk."""

    def __init__(
        self,
        *,
        tasks_jsonl: Path = DEFAULT_TASKS_JSONL,
        repos_cache_dir: Path = REPOS_CACHE_DIR,
        snapshots_root: Path = SNAPSHOTS_ROOT,
    ) -> None:
        self.tasks_jsonl = Path(tasks_jsonl)
        self.repos_cache_dir = Path(repos_cache_dir)
        self.snapshots_root = Path(snapshots_root)
        self.snapshots_root.mkdir(parents=True, exist_ok=True)
        self._tasks: Dict[str, TaskMeta] = {}
        self._locks: Dict[str, asyncio.Lock] = {}
        self._snapshots: Dict[str, TaskSnapshot] = {}
        if self.tasks_jsonl.exists():
            self.load(self.tasks_jsonl)

    def load(self, jsonl_path: Optional[Path] = None) -> int:
        path = Path(jsonl_path) if jsonl_path is not None else self.tasks_jsonl
        if not path.exists():
            raise FileNotFoundError(f"Tasks JSONL not found: {path}")
        self.tasks_jsonl = path
        loaded: Dict[str, TaskMeta] = {}
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            d = json.loads(ln)
            meta = TaskMeta(
                task_id=d["task_id"],
                repo=d["repo"],
                repo_key=d["repo_key"],
                label=d["label"],
                is_buggy=bool(d["is_buggy"]),
                base_commit=d["base_commit"],
                diff_text=d["diff_text"],
                modified_files=list(d.get("modified_files", [])),
                repo_tree=list(d.get("repo_tree", [])),
                bug_patch=d.get("bug_patch", ""),
                clean_commit=d.get("clean_commit", ""),
            )
            loaded[meta.task_id] = meta
        self._tasks = loaded
        self._snapshots.clear()
        return len(self._tasks)

    def register_inline_snapshot(self, meta: TaskMeta, visible_dir: Path, fixed_dir: Path) -> None:
        """Register an already-materialized snapshot (useful in unit/integration tests)."""
        self._tasks[meta.task_id] = meta
        self._snapshots[meta.task_id] = TaskSnapshot(
            meta=meta, visible_dir=Path(visible_dir), fixed_dir=Path(fixed_dir)
        )

    @property
    def task_ids(self) -> list[str]:
        return sorted(self._tasks.keys())

    def get_meta(self, task_id: str) -> TaskMeta:
        if task_id not in self._tasks:
            raise KeyError(f"Unknown task_id: {task_id}")
        return self._tasks[task_id]

    def _materialize_sync(self, meta: TaskMeta) -> TaskSnapshot:
        safe_id = meta.task_id.replace("/", "_")
        base_dir = self.snapshots_root / safe_id
        marker = base_dir / ".ready"
        visible_dir = base_dir / "visible"
        fixed_dir = base_dir / ("fixed" if meta.is_buggy else "visible")

        if marker.exists() and visible_dir.is_dir() and fixed_dir.is_dir():
            return TaskSnapshot(meta=meta, visible_dir=visible_dir, fixed_dir=fixed_dir)

        if base_dir.exists():
            shutil.rmtree(base_dir)
        base_dir.mkdir(parents=True, exist_ok=True)

        if meta.is_buggy:
            git_dir = self.repos_cache_dir / meta.repo_key
            if not (git_dir / ".git").is_dir():
                raise FileNotFoundError(f"Cached SWE-smith repo not found: {git_dir}")
            _git_archive_to_dir(git_dir, meta.base_commit, fixed_dir)
            shutil.copytree(fixed_dir, visible_dir)
            _apply_patch_strict(visible_dir, meta.bug_patch)
        else:
            owner_repo = upstream_owner_repo(meta.repo)
            upstream_key = "upstream__" + owner_repo.replace("/", "__")
            git_dir = self.repos_cache_dir / upstream_key
            if not (git_dir / ".git").is_dir():
                raise FileNotFoundError(f"Cached upstream repo not found: {git_dir}")
            _git_archive_to_dir(git_dir, meta.clean_commit or meta.base_commit, visible_dir)

        # Defense-in-depth: guarantee .git does not exist in materialized snapshot
        for d in {visible_dir, fixed_dir}:
            git_sub = d / ".git"
            if git_sub.exists():
                shutil.rmtree(git_sub)

        marker.write_text("ok\n", encoding="utf-8")
        return TaskSnapshot(meta=meta, visible_dir=visible_dir, fixed_dir=fixed_dir)

    async def get_snapshot(self, task_id: str) -> TaskSnapshot:
        if task_id in self._snapshots:
            return self._snapshots[task_id]
        meta = self.get_meta(task_id)
        lock = self._locks.setdefault(task_id, asyncio.Lock())
        async with lock:
            if task_id in self._snapshots:
                return self._snapshots[task_id]
            snap = await asyncio.to_thread(self._materialize_sync, meta)
            self._snapshots[task_id] = snap
            return snap

    async def get_local_tools(self, task_id: str) -> LocalRepoTools:
        snap = await self.get_snapshot(task_id)
        return LocalRepoTools(snap.visible_dir)
