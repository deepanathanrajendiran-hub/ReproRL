"""Minimal 4-tool protocol and Turn-0 prompt builder for repro-rl.

Every assistant turn is a short plain-text rationale followed by exactly one tool call:

    <think>
    2-4 sentences: what the last observation showed and why the next action follows.
    </think>
    <action>{"name": "read_file", "args": {...}}</action>

The markers are plain text on purpose. Qwen2.5's `<tool_call>` / `</tool_call>` are added vocabulary
tokens (ids 151657 / 151658) that a LoRA without embedding training cannot adapt, whereas `<think>` and
`<action>` tokenize into ordinary BPE pieces. `assert_format_tokens_trained` enforces this at startup.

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
from typing import Any, Callable, Dict, Iterable, List, Optional

ALLOWED_TOOLS = ("read_file", "grep", "run_pytest", "submit")
MAX_DIFF_LINES = 250
MAX_READ_LINES = 150
MAX_GREP_LINES = 30
MAX_PYTEST_CHARS = 2000
MAX_TURNS = 8
# Turn-8 prompts reach ~12k tokens in the worst case (val: p95 turn-1 prompt 2.1k tokens + p90 growth of
# 1.3k tokens/turn, plus the think text); 16k leaves room for the completion. It is a cap, not padding.
MAX_CONTEXT_TOKENS = 16384

THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
ACTION_OPEN, ACTION_CLOSE = "<action>", "</action>"
IM_START, IM_END = "<|im_start|>", "<|im_end|>"
STOP_SEQUENCES = [ACTION_CLOSE]
# Length bounds for the <think> text of distilled SFT traces (2-4 short sentences).
MIN_THINK_CHARS = 20
MAX_THINK_CHARS = 800


def should_open_think(tokenizer: Any) -> bool:
    """True for native thinking models (Qwen3 / Qwen3.5) whose chat template expects `<think>\\n`."""
    chat_tpl = str(getattr(tokenizer, "chat_template", "") or "")
    return "enable_thinking" in chat_tpl


def render_chat_prompt(
    messages: Iterable[Dict[str, Any]],
    *,
    add_generation_prompt: bool = False,
    open_think: bool = False,
) -> str:
    """Unified ChatML renderer shared by rollout generation (vLLM) and training (masking / GRPO).

    Preserves `<think>...</think>` blocks across all prior assistant turns so that:
      1. Multi-turn GRPO/SFT sees the exact same token prefixes as rollout generation.
      2. vLLM automatic prefix caching remains valid across turns instead of invalidating on strip.
      3. Incremental prefix masking never crashes on system-only prefixes (unlike Qwen3.5 default Jinja).
    """
    parts: List[str] = []
    for msg in messages:
        parts.append(f"{IM_START}{msg['role']}\n{msg['content']}{IM_END}\n")
    if add_generation_prompt:
        if open_think:
            parts.append(f"{IM_START}assistant\n{THINK_OPEN}\n")
        else:
            parts.append(f"{IM_START}assistant\n")
    return "".join(parts)


def format_chat_messages(
    tokenizer: Any,
    messages: List[Dict[str, Any]],
    *,
    add_generation_prompt: bool = False,
) -> str:
    """Single source of truth for turning a message list into prompt text for both generation & training.

    Uses `render_chat_prompt` for all ChatML tokenizers (Qwen2.5, Qwen3, Qwen3.5) so generation and
    training are bit-identical and preserve `<think>` blocks; falls back to `tokenizer.apply_chat_template`
    only for non-ChatML tokenizers or unit-test fakes without a Jinja `chat_template`.
    """
    chat_tpl = str(getattr(tokenizer, "chat_template", "") or "")
    if IM_START in chat_tpl:
        return render_chat_prompt(
            messages,
            add_generation_prompt=add_generation_prompt,
            open_think=should_open_think(tokenizer),
        )
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
    )

SYSTEM_PROMPT = """\
You are a code-review and bug-reproduction agent working inside a sandboxed Python repository.
Decide whether the PR diff introduces a functional bug, and back your verdict with a pytest test.

Every turn has exactly this shape:
<think>
2-4 short sentences: what the last observation showed and why your next action follows from it.
</think>
<action>{"name": "<tool>", "args": {...}}</action>

Tools (exactly one per turn, valid JSON inside <action>...</action>):
1. read_file:  <action>{"name": "read_file", "args": {"path": "pkg/mod.py", "start_line": 1, "end_line": 120}}</action>
2. grep:       <action>{"name": "grep", "args": {"pattern": "func_name", "path": "."}}</action>
3. run_pytest: <action>{"name": "run_pytest", "args": {"test_code": "from pkg.mod import f\\n\\ndef test_f():\\n    assert f(1) == 2\\n"}}</action>
4. submit:     <action>{"name": "submit", "args": {"verdict": "BUG", "test_code": "<your failing test>"}}</action>
   or CLEAN:   <action>{"name": "submit", "args": {"verdict": "CLEAN", "test_code": ""}}</action>

Workflow:
- Read only what you need: the changed code and, if unsure about imports or constructors, one existing test.
- Run a focused test of the changed behavior early (by turn 3 or 4) and let its output guide you.
  Run a test before EVERY verdict, BUG or CLEAN.
- Read the pytest output before deciding:
  * AssertionError, or an exception raised inside the library code, showing the PR's wrong behavior
    -> submit BUG with that test.
  * An error caused by your test itself (ImportError, NameError, SyntaxError, missing fixture, wrong
    arguments or attribute names in your test) -> fix the test and run it again. Never submit BUG on it.
  * The test passes -> the changed behavior is correct for that case; try one more edge case the diff
    suggests, or submit CLEAN.
- Submit CLEAN only after a test of the changed behavior has passed.
- Never write trivial `assert False` or `sys.exit`: a BUG test is checked on both the buggy and the fixed commit.
- You have at most 8 turns; keep 2 of them for testing and submitting. Escape newlines inside JSON strings as \\n.
"""

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_ACTION_RE = re.compile(r"<action>\s*(\{.*?\})\s*</action>", re.DOTALL)
_LEGACY_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_FENCE_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_PYTEST_EXIT_RE = re.compile(r"^\[run_pytest output\]\nexit_code=(-?\d+)")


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
        "Inspect the code as needed, test the changed behavior with `run_pytest`, "
        "and conclude with `submit` (`BUG` + standalone pytest reproducer, or `CLEAN`)."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def split_think(text: str) -> tuple[str, str]:
    """Return (think text, rest of the turn with the think block removed); think is "" if absent."""
    m = _THINK_RE.search(text)
    if not m:
        return "", text
    return m.group(1).strip(), text[: m.start()] + text[m.end() :]


def parse_tool_call(text: str) -> Optional[ToolCall]:
    """Parse a single structured tool call from an assistant turn.

    Braces inside <think> are never parsed as the call. Legacy <tool_call> tags, fenced JSON and bare
    JSON are still accepted so the invalid-call rate stays comparable with older runs.
    """
    _, rest = split_think(text)
    candidates: list[str] = []
    for regex in (_ACTION_RE, _LEGACY_TOOL_CALL_RE, _FENCE_JSON_RE):
        m = regex.search(rest)
        if m:
            candidates.append(m.group(1))
    if not candidates and "{" in rest and "}" in rest:
        candidates.append(rest[rest.find("{") : rest.rfind("}") + 1])

    for raw in candidates:
        s = raw.lstrip()
        try:
            obj = json.loads(s)
        except Exception:
            try:
                obj, end_idx = json.JSONDecoder().raw_decode(s)
                tail = s[end_idx:].strip()
                if tail and not set(tail) <= {"}"}:
                    continue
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


def is_well_formed_turn(
    text: str, *, min_think_chars: int = MIN_THINK_CHARS, max_think_chars: int = MAX_THINK_CHARS
) -> bool:
    """Strict format check for distilled SFT turns: a <think> block of bounded length followed by
    exactly one <action>{json}</action> and nothing else."""
    if not text.lstrip().startswith(THINK_OPEN):
        return False
    think, rest = split_think(text)
    if not (min_think_chars <= len(think) <= max_think_chars):
        return False
    rest = rest.strip()
    if not (rest.startswith(ACTION_OPEN) and rest.endswith(ACTION_CLOSE)):
        return False
    if len(_ACTION_RE.findall(rest)) != 1:
        return False
    return parse_tool_call(text) is not None

def normalize_turn(text: str, *, max_junk_chars: int = 120) -> str:
    """Drop stray text between the action JSON and </action>, leaving everything else unchanged.

    Teacher artifact: the ChatGPT backend ignores the stop sequence and sometimes appends fragments such
    as ` most user response?` after the JSON. The executed call is exactly the parsed JSON, so cutting the
    fragment is faithful to what ran. Turns that cannot be repaired are returned unchanged.
    """
    if is_well_formed_turn(text):
        return text
    think, rest = split_think(text)
    start, end = rest.find(ACTION_OPEN), rest.rfind(ACTION_CLOSE)
    if start < 0 or end <= start:
        return text
    body = rest[start + len(ACTION_OPEN) : end].lstrip()
    try:
        _, json_end = json.JSONDecoder().raw_decode(body)
    except ValueError:
        return text
    junk = body[json_end:]
    if len(junk) > max_junk_chars or ACTION_OPEN in junk or rest[:start].strip() or rest[end + len(ACTION_CLOSE) :].strip():
        return text
    repaired = f"{THINK_OPEN}\n{think}\n{THINK_CLOSE}\n{ACTION_OPEN}{body[:json_end]}{ACTION_CLOSE}"
    return repaired if is_well_formed_turn(repaired) else text


def pytest_exit_codes(messages: List[Dict[str, str]]) -> List[int]:
    """Exit codes of every run_pytest observation in a conversation, in order."""
    codes: List[int] = []
    for m in messages:
        if m.get("role") == "user":
            hit = _PYTEST_EXIT_RE.match(m.get("content", ""))
            if hit:
                codes.append(int(hit.group(1)))
    return codes


def format_example_turn() -> str:
    """A representative assistant turn, used to check how the format markers tokenize in context."""
    return (
        f"{THINK_OPEN}\nThe diff changes how the parser handles empty input.\n{THINK_CLOSE}\n"
        f'{ACTION_OPEN}{{"name": "run_pytest", "args": {{"test_code": "def test_x():\\n    assert 1\\n"}}}}{ACTION_CLOSE}'
    )


def untrained_token_hits(token_ids: Iterable[int], added_token_ids: Iterable[int]) -> List[int]:
    """Token ids that are added-vocabulary entries (possibly untrained embeddings a LoRA cannot fix)."""
    added = set(added_token_ids)
    return sorted({t for t in token_ids if t in added})


def check_format_tokenization(
    encode: Callable[[str], List[int]], added_token_ids: Iterable[int]
) -> List[str]:
    """Problems found when the protocol markers map onto added-vocabulary tokens (empty list = OK)."""
    added = set(added_token_ids)
    problems: List[str] = []
    for sample in (THINK_OPEN, THINK_CLOSE, ACTION_OPEN, ACTION_CLOSE, format_example_turn()):
        hits = untrained_token_hits(encode(sample), added)
        if hits:
            problems.append(f"{sample[:40]!r} encodes to added-vocabulary token ids {hits}")
    return problems


def get_untrained_added_token_ids(tokenizer: Any) -> set[int]:
    """Return added-vocabulary token ids that should never appear as LoRA training targets.

    Always allows chat-template end markers (`<|im_end|>`, `<|endoftext|>`). For native thinking models
    (`should_open_think(tokenizer)`), also allows their trained `<think>` and `</think>` tokens.
    """
    added = set(tokenizer.get_added_vocab().values())
    allowed_tokens = ["<|im_end|>", "<|endoftext|>"]
    if should_open_think(tokenizer):
        allowed_tokens.extend([THINK_OPEN, THINK_CLOSE])
    for tok in allowed_tokens:
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0:
            added.discard(tid)
    return added


def assert_format_tokens_trained(tokenizer: Any) -> None:
    """Fail fast if the <think>/<action> format would be learned through added (untrained) tokens.

    Works with Hugging Face tokenizers (`get_added_vocab`, `encode`).
    Native thinking models (e.g. Qwen3 / Qwen3.5 whose chat_template exposes `enable_thinking`)
    train dedicated `<think>` / `</think>` added tokens; those are allowed while `<action>` / `</action>`
    must still tokenize to ordinary BPE pieces.
    """
    added = get_untrained_added_token_ids(tokenizer)
    problems = check_format_tokenization(lambda s: tokenizer.encode(s, add_special_tokens=False), added)
    if problems:
        raise RuntimeError("Untrained-token guardrail failed:\n  " + "\n  ".join(problems))
