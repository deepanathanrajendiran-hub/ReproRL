"""Regression tests for BUG-snapshot materialization (mac_sandbox/task_store.py)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from mac_sandbox import task_store
from mac_sandbox.task_store import _apply_patch_strict

PATCH = """diff --git a/pkg/mod.py b/pkg/mod.py
--- a/pkg/mod.py
+++ b/pkg/mod.py
@@ -1 +1 @@
-x = 1
+x = 2
"""


def _snapshot_inside_outer_repo(tmp_path: Path) -> Path:
    # Mirrors data/snapshots/<task>/visible living inside the multi_rl git work tree.
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    visible = tmp_path / "data" / "snapshots" / "task" / "visible"
    (visible / "pkg").mkdir(parents=True)
    (visible / "pkg" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    return visible


def test_bug_patch_applies_inside_outer_git_repo(tmp_path: Path) -> None:
    visible = _snapshot_inside_outer_repo(tmp_path)
    _apply_patch_strict(visible, PATCH)
    assert (visible / "pkg" / "mod.py").read_text(encoding="utf-8") == "x = 2\n"


def test_silent_noop_apply_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    visible = _snapshot_inside_outer_repo(tmp_path)
    monkeypatch.setattr(
        task_store.subprocess, "run", lambda args, **_: subprocess.CompletedProcess(args, 0, "", "")
    )
    with pytest.raises(RuntimeError, match="did not modify"):
        _apply_patch_strict(visible, PATCH)
