"""SFT v2 winner filter: <think>/<action> format, test-backed verdicts, and iterated traces kept first."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from data.distill_sft import export_verified_sft, is_clean_sft_winner
from env import rollout
from env.protocol import is_well_formed_turn, normalize_turn
import asyncio


def _turn(think: str, call: dict) -> dict:
    return {"role": "assistant", "content": f"<think>\n{think}\n</think>\n<action>{json.dumps(call)}</action>"}


def _pytest_obs(code: int) -> dict:
    return {"role": "user", "content": f"[run_pytest output]\nexit_code={code} timed_out=False\nSTDOUT:\n\nSTDERR:\n"}


READ = _turn("The diff changes parse(); read it before testing.", {"name": "read_file", "args": {"path": "m.py"}})
OBS = {"role": "user", "content": "[read_file output]\n1: def parse(x): ..."}
TEST = _turn("Exercise the changed branch with an empty string.", {"name": "run_pytest", "args": {"test_code": "def test_a(): pass"}})
CLEAN = _turn("The focused test passed, so the change behaves correctly.", {"name": "submit", "args": {"verdict": "CLEAN", "test_code": ""}})
BUG = _turn("The assertion shows the wrong result, so submit it.", {"name": "submit", "args": {"verdict": "BUG", "test_code": "def test_a(): assert 0"}})


def _ep(task_id: str, verdict: str, messages: list[dict], **kw) -> dict:
    turns = sum(1 for m in messages if m["role"] == "assistant")
    base = {"task_id": task_id, "repo_key": "r", "label": verdict, "is_buggy": verdict == "BUG", "turns": turns,
            "invalid_calls": 0, "verdict": verdict, "reward": 1.0, "messages": messages}
    return {**base, **kw}


def test_clean_winner_requires_a_passing_test() -> None:
    assert not is_clean_sft_winner(_ep("c", "CLEAN", [READ, OBS, CLEAN]))  # no test: the SFT v1 shortcut
    assert not is_clean_sft_winner(_ep("c", "CLEAN", [READ, OBS, TEST, _pytest_obs(1), CLEAN]))  # only failing
    assert is_clean_sft_winner(_ep("c", "CLEAN", [READ, OBS, TEST, _pytest_obs(0), CLEAN]))


def test_bug_winner_requires_a_test_run_and_the_format() -> None:
    assert not is_clean_sft_winner(_ep("b", "BUG", [READ, OBS, BUG]))
    assert is_clean_sft_winner(_ep("b", "BUG", [READ, OBS, TEST, _pytest_obs(1), BUG]))
    bare = {"role": "assistant", "content": '<action>{"name": "read_file", "args": {"path": "m.py"}}</action>'}
    assert not is_clean_sft_winner(_ep("b", "BUG", [bare, OBS, TEST, _pytest_obs(1), BUG]))  # no <think>
    assert not is_clean_sft_winner(_ep("b", "BUG", [READ, OBS, TEST, _pytest_obs(1), BUG], reward=0.0))


def test_export_keeps_iterated_traces_first(tmp_path: Path) -> None:
    single = _ep("t", "BUG", [READ, OBS, TEST, _pytest_obs(1), BUG])
    fix = _turn("My test hit a NameError from a missing import; fix it and rerun.", {"name": "run_pytest", "args": {"test_code": "import m\ndef test_a(): pass"}})
    iterated = _ep("t", "BUG", [READ, OBS, TEST, _pytest_obs(2), fix, _pytest_obs(1), BUG])
    out = tmp_path / "sft.jsonl"
    summary = export_verified_sft([single, iterated], out, max_per_task=1)
    rows = [json.loads(ln) for ln in out.read_text().splitlines()]
    assert summary["total_sft_traces"] == 1 and summary["iterated_traces"] == 1
    assert rows[0]["pytest_exit_codes"] == [2, 1] and rows[0]["iterated"]


@pytest.mark.asyncio
async def test_openai_generator_keeps_only_the_first_action(monkeypatch: pytest.MonkeyPatch) -> None:
    replies = iter([
        '<think>\nRead it.\n</think>\n<action>{"name": "grep", "args": {}}</action>\n<action>{"name": "submit"}</action>',
        '<think>\nCut off.\n</think>\n<action>{"name": "grep", "args": {}}',
    ])

    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["stop"] == ["</action>"]
        return httpx.Response(200, json={"choices": [{"message": {"content": next(replies)}}], "usage": {}})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(rollout.httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    gen = rollout.OpenAICompatGenerator(base_url="http://x/v1", model="m", max_concurrent=1)
    first, second = await gen.generate_batch([[{"role": "user", "content": "a"}], [{"role": "user", "content": "b"}]])
    assert first.text.endswith('"args": {}}</action>') and first.text.count("<action>") == 1
    assert second.text.endswith("</action>")

def test_stray_backend_text_before_action_close_is_repaired_on_export(tmp_path: Path) -> None:
    junk_bug = {"role": "assistant", "content": BUG["content"].replace("</action>", " most user response?</action>")}
    ep = _ep("j", "BUG", [READ, OBS, TEST, _pytest_obs(1), junk_bug])
    assert not is_well_formed_turn(junk_bug["content"]) and is_clean_sft_winner(ep)
    out = tmp_path / "sft.jsonl"
    export_verified_sft([ep], out, max_per_task=2)
    last = json.loads(out.read_text())["messages"][-1]["content"]
    assert last == BUG["content"] and is_well_formed_turn(last)
    # A second call smuggled into the junk is not repaired.
    two = {"role": "assistant", "content": BUG["content"].replace("</action>", ' <action>{"name": "grep"}</action>')}
    assert normalize_turn(two["content"]) == two["content"]

async def test_openai_generator_retries_a_read_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ReadTimeout("slow backend", request=request)
        return httpx.Response(200, json={"choices": [{"message": {"content": READ["content"]}}], "usage": {}})

    real_client, real_sleep = httpx.AsyncClient, asyncio.sleep
    monkeypatch.setattr(rollout.httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr(rollout.asyncio, "sleep", lambda s: real_sleep(0))
    gen = rollout.OpenAICompatGenerator(base_url="http://x/v1", model="m", max_concurrent=1)
    (res,) = await gen.generate_batch([[{"role": "user", "content": "a"}]])
    assert calls["n"] == 2 and res.text == READ["content"]
