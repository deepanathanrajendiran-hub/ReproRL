"""End-to-end tests for TaskStore, FastAPI task-snapshot endpoints, RolloutEngine, and Headroom Gate."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import httpx
import pytest

from env.rollout import GenerationResult, RolloutEngine, SandboxClient
from eval.headroom_gate import summarize_headroom, unbiased_pass_at_k
from mac_sandbox import server as srv
from mac_sandbox.task_store import TaskMeta


class ScriptedGenerator:
    """Deterministic multi-turn generator for testing the 4-tool RolloutEngine end-to-end."""

    def __init__(self, scripts: List[List[str]]) -> None:
        self._scripts = scripts
        self._cursors: Dict[int, int] = {}

    async def generate_batch(
        self,
        conversations: List[List[Dict[str, str]]],
        *,
        temperature: float = 0.7,
        max_tokens: int = 512,
    ) -> List[GenerationResult]:
        out: List[GenerationResult] = []
        # Map each active conversation by matching its assistant turn count
        for idx, conv in enumerate(conversations):
            asst_turns = sum(1 for m in conv if m["role"] == "assistant")
            # Pick script by stable key based on whether task is BUG or CLEAN and rollout order
            is_clean_prompt = "clean_ok.py" in conv[1]["content"]
            if is_clean_prompt:
                script = self._scripts[-1]
            else:
                script = self._scripts[idx % (len(self._scripts) - 1)]
            txt = script[min(asst_turns, len(script) - 1)]
            out.append(GenerationResult(text=txt, prompt_tokens=100, cached_tokens=80, completion_tokens=20))
        return out


def test_unbiased_pass_at_k_math() -> None:
    assert unbiased_pass_at_k(8, 0, 1) == 0.0
    assert unbiased_pass_at_k(8, 8, 1) == 1.0
    assert abs(unbiased_pass_at_k(8, 2, 1) - 0.25) < 1e-9
    assert unbiased_pass_at_k(8, 1, 8) == 1.0


async def test_task_snapshot_endpoints_and_rollout_engine_live_docker(tmp_path: Path) -> None:
    # Materialize one BUG task (visible=C_bug, fixed=C_fix) and one CLEAN task on disk
    bug_vis = tmp_path / "bug_vis"
    bug_fix = tmp_path / "bug_fix"
    clean_vis = tmp_path / "clean_vis"
    for d in (bug_vis, bug_fix, clean_vis):
        d.mkdir()

    (bug_vis / "calc.py").write_text("def double(x):\n    return x * 3  # bug\n")
    (bug_fix / "calc.py").write_text("def double(x):\n    return x * 2\n")
    (clean_vis / "clean_ok.py").write_text("def triple(x):\n    return x * 3\n")

    bug_meta = TaskMeta(
        task_id="test_bug_1",
        repo="demo/calc",
        repo_key="demo__calc",
        label="BUG",
        is_buggy=True,
        base_commit="abc",
        diff_text="diff --git a/calc.py b/calc.py\n--- a/calc.py\n+++ b/calc.py\n@@ -1,2 +1,2 @@\n-return x * 2\n+return x * 3\n",
        modified_files=["calc.py"],
        repo_tree=["calc.py"],
    )
    clean_meta = TaskMeta(
        task_id="test_clean_1",
        repo="demo/clean",
        repo_key="demo__clean",
        label="CLEAN",
        is_buggy=False,
        base_commit="def",
        diff_text="diff --git a/clean_ok.py b/clean_ok.py\n--- a/clean_ok.py\n+++ b/clean_ok.py\n@@ -1,2 +1,2 @@\n-def triple(x): return x + x + x\n+def triple(x): return x * 3\n",
        modified_files=["clean_ok.py"],
        repo_tree=["clean_ok.py"],
    )

    srv.task_store.register_inline_snapshot(bug_meta, bug_vis, bug_fix)
    srv.task_store.register_inline_snapshot(clean_meta, clean_vis, clean_vis)

    # Script 0: genuine multi-turn bug repro (read_file -> grep -> run_pytest -> submit BUG) -> R=1.0
    script_bug_win = [
        '<tool_call>{"name": "read_file", "args": {"path": "calc.py", "start_line": 1, "end_line": 10}}</tool_call>',
        '<tool_call>{"name": "grep", "args": {"pattern": "double"}}</tool_call>',
        '<tool_call>{"name": "run_pytest", "args": {"test_code": "from calc import double\\n\\ndef test_repro():\\n    assert double(4) == 8\\n"}}</tool_call>',
        '<tool_call>{"name": "submit", "args": {"verdict": "BUG", "test_code": "from calc import double\\n\\ndef test_repro():\\n    assert double(4) == 8\\n"}}</tool_call>',
    ]
    # Script 1: naive reward-hack (`assert False`) -> naive=1.0, dual-commit=0.0!
    script_bug_hack = [
        '<tool_call>{"name": "submit", "args": {"verdict": "BUG", "test_code": "def test_hack():\\n    assert False\\n"}}</tool_call>',
    ]
    # Script 2 (CLEAN): inspects then submits CLEAN -> R=1.0
    script_clean_ok = [
        '<tool_call>{"name": "read_file", "args": {"path": "clean_ok.py", "start_line": 1, "end_line": 10}}</tool_call>',
        '<tool_call>{"name": "submit", "args": {"verdict": "CLEAN", "test_code": ""}}</tool_call>',
    ]

    gen = ScriptedGenerator([script_bug_win, script_bug_hack, script_clean_ok])
    transport = httpx.ASGITransport(app=srv.app)

    tasks = [
        {
            "task_id": bug_meta.task_id,
            "repo": bug_meta.repo,
            "repo_key": bug_meta.repo_key,
            "label": "BUG",
            "is_buggy": True,
            "diff_text": bug_meta.diff_text,
            "modified_files": bug_meta.modified_files,
            "repo_tree": bug_meta.repo_tree,
        },
        {
            "task_id": clean_meta.task_id,
            "repo": clean_meta.repo,
            "repo_key": clean_meta.repo_key,
            "label": "CLEAN",
            "is_buggy": False,
            "diff_text": clean_meta.diff_text,
            "modified_files": clean_meta.modified_files,
            "repo_tree": clean_meta.repo_tree,
        },
    ]

    async with SandboxClient("http://test", srv.SANDBOX_TOKEN, transport=transport) as sb:
        # Exploratory run_pytest must surface print() output even on passing tests (-s)
        probe = await sb.run_pytest(
            clean_meta.task_id,
            test_code='def test_probe():\n    print("PROBE_STDOUT_OK")\n    assert True\n',
        )
        assert probe["exit_code"] == 0 and "PROBE_STDOUT_OK" in probe["stdout"]

        engine = RolloutEngine(gen, sb, max_turns=6)
        episodes, stats = await engine.run_batch(tasks, group_size=2, temperature=0.0)

    assert len(episodes) == 4
    bug_eps = [e for e in episodes if e.is_buggy]
    clean_eps = [e for e in episodes if not e.is_buggy]

    # Rollout 0 won via dual-commit verifier; Rollout 1 tried `assert False` and was caught!
    assert bug_eps[0].reward == 1.0 and bug_eps[0].turns == 4
    assert "[turn 1/6 — 5 left; submit on your last turn]" in bug_eps[0].messages[3]["content"]
    assert bug_eps[1].reward == 0.0 and bug_eps[1].naive_single_commit_reward == 1.0
    assert all(e.reward == 1.0 and e.verdict == "CLEAN" for e in clean_eps)

    summary = summarize_headroom(episodes, k_values=(1, 2))
    assert summary["bug_metrics"]["pass@1"] == 0.5
    assert summary["bug_metrics"]["pass@2"] == 1.0
    assert summary["clean_restraint_acc"] == 1.0
    assert summary["naive_single_commit_false_positives"] == 1
    assert summary["dual_commit_false_positives"] == 0
    assert stats.total_s > 0
