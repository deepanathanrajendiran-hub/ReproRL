"""Unit tests for the 4-tool protocol, caps, and .git/path-traversal protection."""

from __future__ import annotations

import pytest

from env.local_tools import LocalRepoTools
from env.protocol import (
    ALLOWED_TOOLS,
    MAX_DIFF_LINES,
    MAX_GREP_LINES,
    MAX_READ_LINES,
    build_turn0_messages,
    parse_tool_call,
)


def test_parse_valid_4_tools_and_reject_unknown() -> None:
    assert ALLOWED_TOOLS == ("read_file", "grep", "run_pytest", "submit")

    tc = parse_tool_call('<tool_call>{"name": "read_file", "args": {"path": "a.py", "start_line": 1, "end_line": 20}}</tool_call>')
    assert tc is not None and tc.name == "read_file" and tc.args["path"] == "a.py"

    tc_fence = parse_tool_call('```json\n{"name": "submit", "args": {"verdict": "CLEAN", "test_code": ""}}\n```')
    assert tc_fence is not None and tc_fence.name == "submit" and tc_fence.args["verdict"] == "CLEAN"

    # Unknown tool (e.g. bash / shell / git_diff) must be rejected
    assert parse_tool_call('<tool_call>{"name": "bash", "args": {"cmd": "ls"}}</tool_call>') is None
    assert parse_tool_call("no tool call here") is None


def test_turn0_diff_length_gate() -> None:
    small_diff = "\n".join(f"+line {i}" for i in range(10))
    msgs = build_turn0_messages(
        repo_name="demo/repo",
        diff_text=small_diff,
        modified_files=["pkg/mod.py"],
        repo_tree=["pkg/", "tests/"],
    )
    assert len(msgs) == 2 and msgs[0]["role"] == "system" and msgs[1]["role"] == "user"
    assert "demo/repo" in msgs[1]["content"]

    huge_diff = "\n".join(f"+line {i}" for i in range(MAX_DIFF_LINES + 5))
    with pytest.raises(ValueError):
        build_turn0_messages(
            repo_name="demo/repo",
            diff_text=huge_diff,
            modified_files=["pkg/mod.py"],
            repo_tree=["pkg/"],
        )


def test_local_tools_caps_and_security(tmp_path) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("secret=1\n")
    (tmp_path / "big.py").write_text("\n".join(f"line_{i} = {i}" for i in range(1, 301)) + "\n")

    tools = LocalRepoTools(tmp_path)

    # read_file capped at 150 lines
    out = tools.read_file("big.py", start_line=1, end_line=300)
    assert "150: line_150 = 150" in out
    assert "151: line_151 = 151" not in out
    assert f"capped at {MAX_READ_LINES}" in out

    # grep capped at 30 matches and skips .git
    g_out = tools.grep("line_")
    assert f"capped at {MAX_GREP_LINES}" in g_out
    assert "big.py:30:" in g_out
    assert "big.py:31:" not in g_out
    assert tools.grep("secret") == "(no matches)"

    # .git and path traversal denied
    assert "Access denied" in tools.read_file(".git/config")
    assert "denied" in tools.read_file("../etc/passwd").lower()
    assert "denied" in tools.grep("foo", path=".git").lower()
