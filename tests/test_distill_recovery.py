"""Recovery-trace builder: broken test variants, prefix resumption, and the masked broken turn."""

from __future__ import annotations

import json
from typing import Dict, List

from data.distill_recovery import _export_row, broken_turn, broken_variants, first_test_turn, is_recovery_winner
from env.protocol import is_well_formed_turn
from env.rollout import GenerationResult, RolloutEngine

TEST = """import pytest
from pkg.mod import parse, render


def test_parse():
    assert parse("") == render(None)
"""


def test_broken_variants_cover_missing_import_and_wrong_module() -> None:
    variants = dict(broken_variants(TEST, {"pkg"}))
    assert "from pkg.utils import parse, render" in variants["wrong_module"]
    assert "from pkg.mod import render" in variants["missing_import"]  # `parse` dropped -> NameError
    assert "from pkg.mod import parse, render" not in variants["missing_import"]
    # Repo-related variants come before stdlib/pytest ones; unparsable code yields nothing.
    assert broken_variants(TEST, {"pkg"})[0][0] in ("wrong_module", "missing_import")
    assert broken_variants("def broken(:\n", {"pkg"}) == []


def test_broken_turn_is_well_formed_and_first_test_turn_is_found() -> None:
    turn = broken_turn("Run a focused test of the changed parser branch.", "def test_a():\n    assert 1\n")
    assert is_well_formed_turn(turn["content"])
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, turn]
    assert first_test_turn(msgs) == 2


class _OneShot:
    def __init__(self, text: str) -> None:
        self.text = text
        self.seen: List[List[Dict[str, str]]] = []

    async def generate_batch(self, conversations, *, temperature=0.7, max_tokens=512):
        self.seen.extend([list(c) for c in conversations])  # snapshot: the engine appends to these lists
        return [GenerationResult(text=self.text) for _ in conversations]


class _Sandbox:
    async def submit(self, task_id, verdict, test_code="", timeout_s=10.0):
        return {"reward": 1.0, "reason": "dual_commit_verified", "naive_single_commit_reward": 1.0}


async def test_run_batch_resumes_from_prefix_and_counts_its_turns() -> None:
    submit = '<think>\nThe fixed test fails on the assertion, so submit it.\n</think>\n<action>{"name":"submit","args":{"verdict":"BUG","test_code":"x"}}</action>'
    gen = _OneShot(submit)
    prefix = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
        broken_turn("Run a focused test.", "def test_a(): pass"),
        {"role": "user", "content": "[run_pytest output]\nexit_code=1 timed_out=False\nSTDOUT:\nNameError\nSTDERR:\n"},
    ]
    task = {"task_id": "t", "repo_key": "r", "label": "BUG", "is_buggy": True}
    engine = RolloutEngine(gen, _Sandbox(), max_turns=8)
    (ep,), _ = await engine.run_batch([task], prefixes=[prefix])
    assert gen.seen[0] == prefix  # the teacher continued from the broken state
    assert ep.turns == 2 and ep.reward == 1.0 and ep.messages[: len(prefix)] == prefix

    # Exhausted budget: a prefix already at max_turns generates nothing.
    engine_full = RolloutEngine(_OneShot(submit), _Sandbox(), max_turns=1)
    (ep_full,), _ = await engine_full.run_batch([task], prefixes=[prefix])
    assert ep_full.turns == 1 and not ep_full.done


def test_export_masks_only_the_broken_turn() -> None:
    read = '<think>\nRead the changed parser before testing it.\n</think>\n<action>{"name":"read_file","args":{"path":"m.py"}}</action>'
    fixed = '<think>\nNameError came from my test; import parse and rerun.\n</think>\n<action>{"name":"run_pytest","args":{"test_code":"y"}}</action>'
    submit = '<think>\nThe assertion now shows the wrong result; submit.\n</think>\n<action>{"name":"submit","args":{"verdict":"BUG","test_code":"y"}}</action>'
    obs = lambda c: {"role": "user", "content": f"[run_pytest output]\nexit_code={c} timed_out=False\nSTDOUT:\n\nSTDERR:\n"}
    msgs = [
        {"role": "system", "content": "s"}, {"role": "user", "content": "u"},
        {"role": "assistant", "content": read}, {"role": "user", "content": "[read_file output]\n1: x"},
        broken_turn("Run a focused test of parse.", "def test_a(): parse"), obs(1),
        {"role": "assistant", "content": fixed}, obs(1),
        {"role": "assistant", "content": submit},
    ]
    ep = {"task_id": "t", "repo_key": "r", "label": "BUG", "is_buggy": True, "turns": 4, "invalid_calls": 0,
          "verdict": "BUG", "reward": 1.0, "messages": msgs}
    assert is_recovery_winner(ep)
    row = _export_row(ep, masked_index=4, kind="missing_import")
    flags = [m.get("train", True) for m in row["messages"] if m["role"] == "assistant"]
    assert flags == [True, False, True, True] and row["pytest_exit_codes"] == [1, 1]
    json.dumps(row)  # serializable
