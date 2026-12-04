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
    parse_tool_call, MAX_TURNS, check_format_tokenization, is_well_formed_turn, pytest_exit_codes, untrained_token_hits,
)


def test_parse_valid_4_tools_and_reject_unknown() -> None:
    assert ALLOWED_TOOLS == ("read_file", "grep", "run_pytest", "submit")

    tc = parse_tool_call(
        '<think>\nThe diff touches a.py, so read it first.\n</think>\n'
        '<action>{"name": "read_file", "args": {"path": "a.py", "start_line": 1, "end_line": 20}}</action>'
    )
    assert tc is not None and tc.name == "read_file" and tc.args["path"] == "a.py"

    # Legacy <tool_call> tags and fenced JSON still parse (keeps invalid-call rates comparable).
    legacy = parse_tool_call('<tool_call>{"name": "grep", "args": {"pattern": "x"}}</tool_call>')
    assert legacy is not None and legacy.name == "grep"
    tc_fence = parse_tool_call('```json\n{"name": "submit", "args": {"verdict": "CLEAN", "test_code": ""}}\n```')
    assert tc_fence is not None and tc_fence.name == "submit" and tc_fence.args["verdict"] == "CLEAN"

    # Unknown tool (e.g. bash / shell / git_diff) must be rejected
    assert parse_tool_call('<action>{"name": "bash", "args": {"cmd": "ls"}}</action>') is None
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
    assert "<action>" in msgs[0]["content"] and "<tool_call>" not in msgs[0]["content"]
    assert f"at most {MAX_TURNS} turns" in msgs[0]["content"]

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

def test_braces_inside_think_are_never_parsed_as_the_call() -> None:
    text = '<think>\nMaybe call {"name": "submit", "args": {"verdict": "BUG"}} later.\n</think>\nno action'
    assert parse_tool_call(text) is None
    text_ok = text.replace("no action", '<action>{"name": "grep", "args": {"pattern": "f"}}</action>')
    tc = parse_tool_call(text_ok)
    assert tc is not None and tc.name == "grep"


def test_well_formed_turn_requires_think_then_exactly_one_action() -> None:
    good = (
        "<think>\nThe test failed with NameError from my own helper, so fix the import.\n</think>\n"
        '<action>{"name": "grep", "args": {"pattern": "def helper"}}</action>'
    )
    assert is_well_formed_turn(good)
    assert not is_well_formed_turn('<action>{"name": "grep", "args": {"pattern": "x"}}</action>')  # no think
    assert not is_well_formed_turn('<think>\nok\n</think>\n<action>{"name": "grep", "args": {}}</action>')  # too short
    two_calls = good + '<action>{"name": "grep", "args": {"pattern": "y"}}</action>'
    assert not is_well_formed_turn(two_calls)
    assert not is_well_formed_turn(good.replace("<action>", "<tool_call>").replace("</action>", "</tool_call>"))


def test_pytest_exit_codes_reads_run_pytest_observations_in_order() -> None:
    msgs = [
        {"role": "user", "content": "[read_file output]\nexit_code=9"},
        {"role": "user", "content": "[run_pytest output]\nexit_code=2 timed_out=False\nSTDOUT:\n"},
        {"role": "assistant", "content": "[run_pytest output]\nexit_code=7"},
        {"role": "user", "content": "[run_pytest output]\nexit_code=0 timed_out=False\nSTDOUT:\n"},
    ]
    assert pytest_exit_codes(msgs) == [2, 0]


def test_untrained_token_guardrail_flags_added_vocabulary_markers() -> None:
    # Fake encoder: "<action>" maps to an added token id, everything else to ordinary ids.
    def encode(s: str) -> list[int]:
        return [151700 if "<action>" in s else 10, 11]

    problems = check_format_tokenization(encode, added_token_ids=[151700])
    assert problems and all("151700" in p for p in problems)
    assert check_format_tokenization(lambda s: [10, 11], added_token_ids=[151700]) == []


def test_real_qwen_tokenizer_encodes_format_with_ordinary_tokens() -> None:
    tokenizers = pytest.importorskip("tokenizers")
    import glob
    import os

    cache = os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/*/tokenizer.json")
    paths = glob.glob(cache)
    if not paths:
        pytest.skip("Qwen2.5-Coder tokenizer not cached locally")
    tok = tokenizers.Tokenizer.from_file(paths[0])
    added = set(tok.get_added_tokens_decoder())
    assert check_format_tokenization(lambda s: tok.encode(s, add_special_tokens=False).ids, added) == []
    # ...whereas the old <tool_call> markers are added-vocabulary tokens.
    assert untrained_token_hits(tok.encode("<tool_call>{}</tool_call>", add_special_tokens=False).ids, added)


def test_parse_tool_call_tolerates_trailing_extra_brace_only() -> None:
    tc = parse_tool_call('<think>\nCheck file.\n</think>\n<action>{"name":"grep","args":{"pattern":"x"}}}</action>')
    assert tc is not None and tc.name == "grep" and tc.args == {"pattern": "x"}
    assert parse_tool_call('<action>{"name":"grep","args":{"pattern":"x"}} trailing_garbage}</action>') is None


def test_cap_text_head_tail_preserves_print_and_pytest_summary() -> None:
    from mac_sandbox.runner import _cap_text

    head = "DEBUG_PRINT_START: value=42\n" + ("a" * 1500)
    tail = ("b" * 1500) + "\nFAILED test_repro.py::test_bug - AssertionError\n1 failed in 0.05s"
    capped = _cap_text(head + tail, max_chars=2000)
    assert len(capped) <= 2000
    assert "DEBUG_PRINT_START: value=42" in capped
    assert "FAILED test_repro.py::test_bug - AssertionError" in capped
    assert "...[truncated]..." in capped


def test_turn_footer_formatting() -> None:
    from env.rollout import format_turn_footer

    assert format_turn_footer(6, 8) == "\n[turn 6/8 — 2 exploration turns left; submit when ready]"
    assert format_turn_footer(7, 8) == "\n[turn 7/8 — 1 exploration turn left; submit when ready]"
    assert "Only `submit` is accepted now" in format_turn_footer(8, 8, final_submit_turn=True)
    assert format_turn_footer(8, 8, final_submit_turn=False) == ""


def test_native_thinking_guardrail_allows_trained_think_only() -> None:
    from env.protocol import assert_format_tokens_trained

    class _ThinkingTok:
        chat_template = "{%- if enable_thinking %}<|im_start|>assistant\n<think>\n{%- endif %}"

        def get_added_vocab(self) -> dict[str, int]:
            return {"<|im_end|>": 151645, "<think>": 151667, "</think>": 151668, "<tool_call>": 151657}

        def convert_tokens_to_ids(self, tok: str) -> int:
            return self.get_added_vocab().get(tok, -1)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            ids = []
            if "<think>" in text:
                ids.append(151667)
            if "</think>" in text:
                ids.append(151668)
            if "<tool_call>" in text:
                ids.append(151657)
            return ids or [10, 11]

    assert_format_tokens_trained(_ThinkingTok())  # must not raise
