"""Unit tests for DAPO dynamic zero-variance filtering and verified SFT dataset integrity."""

from __future__ import annotations

import json
from pathlib import Path

from env.protocol import parse_tool_call, is_well_formed_turn, pytest_exit_codes
from env.rollout import EpisodeRecord
from train.grpo_dapo import compute_dapo_advantages


def _ep(task_id: str, idx: int, reward: float, is_buggy: bool = True) -> EpisodeRecord:
    return EpisodeRecord(
        task_id=task_id,
        repo_key="demo__repo",
        label="BUG" if is_buggy else "CLEAN",
        is_buggy=is_buggy,
        rollout_idx=idx,
        messages=[],
        done=True,
        turns=3,
        reward=reward,
    )


def test_dapo_drops_zero_variance_groups_and_normalizes_mixed() -> None:
    eps = [
        # Group A: all-0 (must be dropped)
        _ep("t_zero", 0, 0.0),
        _ep("t_zero", 1, 0.0),
        _ep("t_zero", 2, 0.0),
        _ep("t_zero", 3, 0.0),
        # Group B: all-1 (must be dropped)
        _ep("t_one", 0, 1.0),
        _ep("t_one", 1, 1.0),
        _ep("t_one", 2, 1.0),
        _ep("t_one", 3, 1.0),
        # Group C: mixed 50/50 (must be kept with +/-1 advantages)
        _ep("t_mix", 0, 1.0),
        _ep("t_mix", 1, 0.0),
        _ep("t_mix", 2, 1.0),
        _ep("t_mix", 3, 0.0),
    ]

    res = compute_dapo_advantages(eps, drop_zero_variance=True)
    assert res.total_groups == 3
    assert res.zero_var_groups == 2
    assert abs(res.zero_var_frac - (2 / 3)) < 1e-9
    assert len(res.active_episodes) == 4
    assert all(e.task_id == "t_mix" for e in res.active_episodes)
    assert abs(sum(res.advantages)) < 1e-6
    assert res.advantages[0] > 0.99 and res.advantages[1] < -0.99

    # Without DAPO filtering, all 12 episodes stay with 0.0 advantages on zero-variance groups
    res_nodrop = compute_dapo_advantages(eps, drop_zero_variance=False)
    assert len(res_nodrop.active_episodes) == 12


def test_verified_sft_dataset_zero_leakage_and_valid_tool_calls() -> None:
    sft_path = Path("data/sft_verified_train_v2.jsonl")
    if not sft_path.exists():
        return
    splits = json.loads(Path("data/splits.json").read_text(encoding="utf-8"))
    train_repos = set(splits["repos"]["train"])
    val_test_repos = set(splits["repos"]["val"]) | set(splits["repos"]["test"])

    rows = [json.loads(ln) for ln in sft_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) >= 100
    for r in rows:
        assert r["repo_key"] in train_repos
        assert r["repo_key"] not in val_test_repos
        assert r["turns"] >= 2
        asst_msgs = [m["content"] for m in r["messages"] if m["role"] == "assistant"]
        assert len(asst_msgs) == r["turns"]
        for txt in asst_msgs:
            assert is_well_formed_turn(txt), f"Malformed <think>/<action> turn in SFT trace {r['task_id']}"
        codes = pytest_exit_codes(r["messages"])
        assert codes, f"Verdict without any run_pytest in {r['task_id']}"
        if r["verdict"] == "CLEAN":
            assert 0 in codes, f"CLEAN trace without a passing test in {r['task_id']}"
