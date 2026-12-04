"""Unit tests for DAPO dynamic zero-variance filtering and verified SFT dataset integrity."""

from __future__ import annotations

import json
import math
from pathlib import Path

from env.protocol import parse_tool_call, is_well_formed_turn, pytest_exit_codes
from env.rollout import EpisodeRecord
from train.grpo_dapo import (
    EpochTaskSampler,
    compute_adapter_movement,
    compute_dapo_advantages,
    compute_lora_delta_w_fro,
    snapshot_trainable_params,
)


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


def test_epoch_task_sampler_covers_pool_evenly() -> None:
    import random

    pool = [{"task_id": f"t_{i}"} for i in range(10)]
    sampler = EpochTaskSampler(pool, random.Random(7))
    seen: list[str] = []
    for _ in range(4):
        batch = sampler.sample(3)
        assert len(batch) == 3
        assert len({b["task_id"] for b in batch}) == 3
        seen.extend(b["task_id"] for b in batch)
    # First 10 picks must cover every task exactly once (without replacement per epoch)
    assert set(seen[:10]) == {f"t_{i}" for i in range(10)}


def test_lora_delta_w_fro_matches_dense_and_movement_scales_linearly() -> None:
    import pytest

    torch = pytest.importorskip("torch")
    import torch.nn as nn

    torch.manual_seed(0)
    a1 = torch.randn(4, 16)
    b1 = torch.randn(12, 4) * 0.1
    a2 = torch.randn(4, 8)
    b2 = torch.randn(6, 4) * 0.2
    scale = 2.0

    dense = math.sqrt(
        float(((scale * (b1 @ a1)) ** 2).sum().item())
        + float(((scale * (b2 @ a2)) ** 2).sum().item())
    )
    fast = compute_lora_delta_w_fro([(a1, b1), (a2, b2)], scale=scale)
    assert abs(dense - fast) < 1e-5

    # Dummy LoRA-like module to test snapshot + step movement scaling
    class DummyLoRA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer0 = nn.Module()
            self.layer0.lora_A = nn.ModuleDict({"default": nn.Linear(16, 4, bias=False)})
            self.layer0.lora_B = nn.ModuleDict({"default": nn.Linear(4, 12, bias=False)})
            nn.init.zeros_(self.layer0.lora_B["default"].weight)

    m = DummyLoRA()
    init_p = snapshot_trainable_params(m)
    prev_p = {k: v.clone() for k, v in init_p.items()}
    m0 = compute_adapter_movement(m, init_p, prev_p, lora_scale=2.0)
    assert m0["effective_delta_w_fro"] == 0.0 and m0["lora_b_l2"] == 0.0

    with torch.no_grad():
        m.layer0.lora_B["default"].weight.add_(0.01)
    m1 = compute_adapter_movement(m, init_p, prev_p, lora_scale=2.0)
    with torch.no_grad():
        m.layer0.lora_B["default"].weight.add_(0.01)
    m2 = compute_adapter_movement(m, init_p, prev_p, lora_scale=2.0)
    # Doubling step count in same direction must double effective_delta_w_fro & lora_b_l2
    assert abs(m2["effective_delta_w_fro"] - 2.0 * m1["effective_delta_w_fro"]) < 1e-4
    assert abs(m2["lora_b_l2"] - 2.0 * m1["lora_b_l2"]) < 1e-4
    assert abs(m2["step_delta_l2"] - m1["step_delta_l2"]) < 1e-4
