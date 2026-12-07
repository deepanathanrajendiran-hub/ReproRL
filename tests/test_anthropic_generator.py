"""Frontier eval backend: request shape, stop-sequence restoration, and usage/cost accounting."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from env.protocol import build_turn0_messages, is_well_formed_turn
from eval.anthropic_generator import AnthropicGenerator, finalize_text, split_system


def _resp(text: str, stop_reason: str = "stop_sequence", **usage) -> SimpleNamespace:
    u = {"input_tokens": 10, "cache_creation_input_tokens": 100, "cache_read_input_tokens": 1000, "output_tokens": 50}
    u.update(usage)
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        stop_reason=stop_reason,
        usage=SimpleNamespace(**u),
    )


class _FakeMessages:
    def __init__(self, replies) -> None:
        self.replies = list(replies)
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.replies.pop(0)


def _turn0():
    return build_turn0_messages(repo_name="r", diff_text="--- a/m.py\n+++ b/m.py\n", modified_files=["m.py"], repo_tree=["m.py"])


def test_split_system_moves_leading_system_and_rejects_prefill() -> None:
    system, msgs = split_system(_turn0())
    assert system.startswith("You are a code-review") and [m["role"] for m in msgs] == ["user"]
    with pytest.raises(ValueError):
        split_system(_turn0() + [{"role": "assistant", "content": "<think>"}])
    with pytest.raises(ValueError):
        split_system([{"role": "user", "content": "u"}, {"role": "system", "content": "late"}])


def test_finalize_text_restores_stripped_stop_and_keeps_first_action() -> None:
    body = '<think>\nThe diff changes x; grep for its callers first.\n</think>\n<action>{"name": "grep", "args": {"pattern": "x", "path": "."}}'
    assert is_well_formed_turn(finalize_text(body, "stop_sequence"))
    two = body + '</action><action>{"name": "submit"}</action>'
    assert finalize_text(two, "end_turn").count("<action>") == 1
    assert finalize_text("no action here", "end_turn") == "no action here"


async def test_generate_batch_request_shape_and_usage(tmp_path: Path) -> None:
    body = '<think>\nRead the changed module before testing it.\n</think>\n<action>{"name": "read_file", "args": {"path": "m.py"}}'
    fake = SimpleNamespace(messages=_FakeMessages([_resp(body), _resp("", stop_reason="refusal")]))
    gen = AnthropicGenerator(model="claude-sonnet-5-5", client=fake, usage_path=tmp_path / "u.json")
    first, refused = await gen.generate_batch([_turn0(), _turn0()], temperature=0.7, max_tokens=1536)

    kw = fake.messages.calls[0]
    assert kw["thinking"] == {"type": "between_tools"} and kw["stop_sequences"] == ["</action>"]
    assert kw["max_tokens"] == 1536 and "temperature" not in kw and kw["cache_control"] == {"type": "ephemeral"}
    assert kw["system"].startswith("You are a code-review") and kw["messages"][0]["role"] == "user"
    assert is_well_formed_turn(first.text) and refused.text == ""
    assert (first.prompt_tokens, first.cached_tokens, first.completion_tokens) == (1110, 1000, 50)

    usage = json.loads((tmp_path / "u.json").read_text())
    assert usage["requests"] == 2 and usage["stop_reasons"] == {"stop_sequence": 1, "refusal": 1}
    # 2 x (10*2 + 100*2.5 + 1000*0.1 + 50*10) / 1e6
    assert usage["estimated_cost_usd"] == pytest.approx(2 * 870 / 1e6)


def test_rejects_unknown_thinking_mode() -> None:
    with pytest.raises(ValueError):
        AnthropicGenerator(model="claude-sonnet-5-5", thinking="disabled", client=SimpleNamespace())

def test_adapt_for_claude_drops_visible_think_requests_only() -> None:
    from eval.anthropic_generator import adapt_for_claude

    system, msgs = split_system(_turn0())
    err = {"role": "user", "content": "[Tool Error] Reply with <think>...</think> followed by exactly one valid JSON tool call inside <action>...</action> using one of: read_file, grep, run_pytest, submit."}
    new_system, new_msgs = adapt_for_claude(system, msgs + [{"role": "assistant", "content": "x"}, err])
    assert "<think>" not in new_system and "<think>" not in new_msgs[-1]["content"]
    # Everything after the turn-format block (tools, workflow) is unchanged.
    assert new_system.split("Tools (exactly one per turn")[1] == system.split("Tools (exactly one per turn")[1]
    assert new_msgs[:2] == msgs + [{"role": "assistant", "content": "x"}]
    with pytest.raises(ValueError):
        adapt_for_claude("a different system prompt", msgs)

async def test_outage_retry_then_empty_turn_and_usage_resume(tmp_path: Path) -> None:
    import anthropic
    import httpx2

    req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    err = anthropic.InternalServerError("boom", response=httpx2.Response(500, request=req), body=None)

    class _Flaky:
        def __init__(self, fails: int) -> None:
            self.fails, self.calls = fails, 0

        async def create(self, **kwargs):
            self.calls += 1
            if self.calls <= self.fails:
                raise err
            return _resp('<action>{"name": "grep", "args": {"pattern": "x", "path": "."}}')

    usage = tmp_path / "u.json"
    flaky = SimpleNamespace(messages=_Flaky(fails=2))
    gen = AnthropicGenerator(model="claude-sonnet-5-5", client=flaky, usage_path=usage, outage_retries=3, outage_backoff_s=0)
    (ok,) = await gen.generate_batch([_turn0()])
    assert flaky.messages.calls == 3 and ok.text.endswith("</action>") and gen.usage["server_errors"] == 0

    dead = SimpleNamespace(messages=_Flaky(fails=99))
    gen2 = AnthropicGenerator(model="claude-sonnet-5-5", client=dead, usage_path=usage, resume_usage=True, outage_retries=2, outage_backoff_s=0)
    (empty,) = await gen2.generate_batch([_turn0()])
    saved = json.loads(usage.read_text())
    assert empty.text == "" and dead.messages.calls == 3
    # The resumed segment keeps the first segment's request and token counts.
    assert saved["requests"] == 1 and saved["server_errors"] == 1 and saved["segments"] == 2 and saved["output_tokens"] == 50
