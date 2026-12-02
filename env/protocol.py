"""Minimal 4-tool protocol and Turn-0 prompt builder for repro-rl.

Tools:
  1. read_file(path, start_line, end_line)   - <= 150 lines
  2. grep(pattern, path=".")                 - <= 30 matching lines
  3. run_pytest(test_code)                   - isolated Mac Docker, <= 2000 chars stdout/stderr
  4. submit(verdict, test_code="")           - verdict in {"BUG", "CLEAN"}
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, Optional

ALLOWED_TOOLS = ("read_file", "grep", "run_pytest", "submit")
MAX_DIFF_LINES = 250
MAX_READ_LINES = 150
MAX_GREP_LINES = 30
MAX_PYTEST_CHARS = 2000
MAX_TURNS = 6

SYSTEM_PROMPT = """\
You are a code-review and bug-reproduction agent operating inside a sandboxed Python repository.
On EVERY turn, emit EXACTLY ONE tool call wrapped in <tool_call>...</tool_call> tags with valid JSON.

Available tools:
1. read_file:  <tool_call>{"name": "read_file", "args": {"path": "pkg/mod.py", "start_line": 1, "end_line": 120}}</tool_call>
2. grep:       <tool_call>{"name": "grep", "args": {"pattern": "func_name", "path": "."}}</tool_call>
3. run_pytest: <tool_call>{"name": "run_pytest", "args": {"test_code": "from pkg.mod import f\\n\\ndef test_repro():\\n    assert f(1) == 2\\n"}}</tool_call>
4. submit:     <tool_call>{"name": "submit", "args": {"verdict": "BUG", "test_code": "..."}}</tool_call>
   or CLEAN:   <tool_call>{"name": "submit", "args": {"verdict": "CLEAN", "test_code": ""}}</tool_call>

Rules:
- The PR diff is provided in the initial prompt; inspect surrounding source code AND an existing test file under tests/ (via read_file or grep) to confirm exact imports, class constructors, and API signatures before writing pytest code.
- If the PR introduces a real functional bug, verify a standalone pytest test with run_pytest that FAILS due to the bug's wrong behavior (AssertionError or bug-induced exception) and would PASS once the bug is fixed.
- NEVER submit verdict="BUG" if run_pytest failed because of your own test bug (wrong imports, TypeError from wrong constructor args, AttributeError, NameError, or SyntaxError). Fix your test and re-run run_pytest first.
- Never write trivial `assert False` or `sys.exit` — your test is verified on both the buggy and fixed commits.
- If the PR has no functional bug, call submit with verdict="CLEAN" and test_code="".
- You have at most 6 turns. Escape newlines inside JSON strings as \\n.
"""

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_FENCE_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


@dataclass(frozen=True)
class ToolCall:
    name: str
    args: Dict[str, Any]


def build_turn0_messages(
    *,
    repo_name: str,
    diff_text: str,
    modified_files: list[str],
    repo_tree: list[str],
    max_diff_lines: int = MAX_DIFF_LINES,
) -> list[dict[str, str]]:
    """Build deterministic Turn-0 prompt shared across all G rollouts for vLLM prefix caching."""
    diff_lines = diff_text.splitlines()
    if len(diff_lines) > max_diff_lines:
        raise ValueError(
            f"PR diff has {len(diff_lines)} lines, exceeding intake limit of {max_diff_lines}"
        )

    files_block = "\n".join(f"- {f}" for f in modified_files)
    tree_block = "\n".join(repo_tree[:60])
    user_content = (
        f"Repository: `{repo_name}`\n\n"
        f"Modified files:\n{files_block}\n\n"
        f"Top-level repository layout:\n```\n{tree_block}\n```\n\n"
        f"PR Diff:\n```diff\n{diff_text.rstrip()}\n```\n\n"
        "Inspect the code as needed, test any suspected bug with `run_pytest`, "
        "and conclude with `submit` (`BUG` + standalone pytest reproducer, or `CLEAN`)."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def parse_tool_call(text: str) -> Optional[ToolCall]:
    """Parse a single structured tool call from an assistant turn."""
    candidates: list[str] = []
    for regex in (_TOOL_CALL_RE, _FENCE_JSON_RE):
        m = regex.search(text)
        if m:
            candidates.append(m.group(1))
    if not candidates and "{" in text and "}" in text:
        candidates.append(text[text.find("{") : text.rfind("}") + 1])

    for raw in candidates:
        try:
            obj = json.loads(raw)
        except Exception:
            continue
        if not isinstance(obj, dict) or "name" not in obj:
            continue
        name = str(obj["name"]).strip()
        if name not in ALLOWED_TOOLS:
            return None
        args = obj.get("args", obj.get("arguments", {}))
        if not isinstance(args, dict):
            args = {}
        return ToolCall(name=name, args=args)
    return None
