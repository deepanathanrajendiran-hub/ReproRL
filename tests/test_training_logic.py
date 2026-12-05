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
    compute_scheduled_lr,
    compute_verdict_mix,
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


def test_scheduled_lr_warmup_and_cosine_decay() -> None:
    assert compute_scheduled_lr(1, 30, 2e-5, schedule="constant") == 2e-5
    # 2-step warmup + cosine decay 8e-6 -> 1e-6 over 30 steps
    lr1 = compute_scheduled_lr(1, 30, 8e-6, lr_min=1e-6, schedule="cosine", warmup_steps=2)
    lr2 = compute_scheduled_lr(2, 30, 8e-6, lr_min=1e-6, schedule="cosine", warmup_steps=2)
    lr16 = compute_scheduled_lr(16, 30, 8e-6, lr_min=1e-6, schedule="cosine", warmup_steps=2)
    lr30 = compute_scheduled_lr(30, 30, 8e-6, lr_min=1e-6, schedule="cosine", warmup_steps=2)
    assert abs(lr1 - 4e-6) < 1e-12
    assert abs(lr2 - 8e-6) < 1e-12
    assert abs(lr16 - 4.5e-6) < 1e-12  # exact midpoint (16-2)/(30-2) = 0.5
    assert abs(lr30 - 1e-6) < 1e-12


def test_verdict_mix_splits_early_and_forced_clean_on_bug() -> None:
    def _mk(tid: str, is_buggy: bool, verdict: str, turns: int, reward: float) -> EpisodeRecord:
        return EpisodeRecord(
            task_id=tid,
            repo_key="r",
            label="BUG" if is_buggy else "CLEAN",
            is_buggy=is_buggy,
            rollout_idx=0,
            messages=[],
            done=True,
            turns=turns,
            verdict=verdict,
            reward=reward,
        )

    eps = [
        _mk("b1", True, "BUG", 5, 1.0),
        _mk("b2", True, "BUG", 7, 0.0),
        _mk("b3", True, "CLEAN", 6, 0.0),   # early CLEAN
        _mk("b4", True, "CLEAN", 9, 0.0),   # forced CLEAN (> max_turns=8)
        _mk("b5", True, "TIMEOUT", 9, 0.0),
        _mk("c1", False, "CLEAN", 6, 1.0),
        _mk("c2", False, "BUG", 7, 0.0),
    ]
    mix = compute_verdict_mix(eps, max_turns=8)
    assert mix["bug_called_bug_frac"] == 0.4
    assert mix["bug_precision"] == 0.5
    assert mix["bug_called_clean_frac"] == 0.4
    assert mix["bug_early_clean_frac"] == 0.2
    assert mix["bug_forced_clean_frac"] == 0.2
    assert mix["bug_timeout_frac"] == 0.2
    assert mix["clean_called_clean_frac"] == 0.5
    assert mix["clean_called_bug_frac"] == 0.5


def test_epoch_task_sampler_state_dict_and_cooldown() -> None:
    import random

    pool = [{"task_id": f"t_{i}"} for i in range(8)]
    rng1 = random.Random(123)
    s1 = EpochTaskSampler(pool, rng1)
    b1 = s1.sample(3)
    state = s1.state_dict()
    rng_state = rng1.getstate()

    # Exact resume produces bit-identical remaining draws
    rng2 = random.Random(999)
    rng2.setstate(rng_state)
    s2 = EpochTaskSampler(pool, rng2)
    s2.load_state_dict(state)
    assert [x["task_id"] for x in s1.sample(5)] == [x["task_id"] for x in s2.sample(5)]
    assert [x["task_id"] for x in s1.sample(4)] == [x["task_id"] for x in s2.sample(4)]

    # Cooldown skips a 2x all-1 task once without infinite looping even on tiny pool
    tiny = [{"task_id": f"c_{i}"} for i in range(3)]
    sc = EpochTaskSampler(tiny, random.Random(5))
    sc.record_outcomes({"c_0": [1.0, 1.0], "c_1": [1.0, 1.0], "c_2": [1.0, 1.0]}, all_one_cooldown_streak=2)
    assert not sc._skip_next
    sc.record_outcomes({"c_0": [1.0, 1.0], "c_1": [1.0, 1.0], "c_2": [1.0, 1.0]}, all_one_cooldown_streak=2)
    assert sc._skip_next == {"c_0", "c_1", "c_2"}
    drawn = sc.sample(2)
    assert len(drawn) == 2
    assert len(sc._skip_next) == 0


def test_rollout_engine_asymmetric_group_sizes() -> None:
    import asyncio
    from env.rollout import GenerationResult, RolloutEngine

    class DummyGen:
        async def generate_batch(self, prompts, *, temperature=0.7, max_tokens=512, stop=None):
            return [
                GenerationResult(text='<think>Clean.</think>\n<action>{"name":"submit","args":{"verdict":"CLEAN"}}</action>')
                for _ in prompts
            ]

    class DummySandbox:
        async def submit(self, task_id, verdict, test_code="", timeout_s=10.0):
            return {"reward": 1.0 if verdict == "CLEAN" else 0.0, "naive_single_commit_reward": 0.0, "reason": "ok"}

    tasks = [
        {"task_id": "bug_1", "repo": "r", "repo_key": "r", "label": "BUG", "is_buggy": True, "diff_text": "", "modified_files": [], "repo_tree": ""},
        {"task_id": "cln_1", "repo": "r", "repo_key": "r", "label": "CLEAN", "is_buggy": False, "diff_text": "", "modified_files": [], "repo_tree": ""},
    ]
    eng = RolloutEngine(DummyGen(), DummySandbox(), max_turns=2)
    eps, _ = asyncio.run(eng.run_batch(tasks, group_sizes=[4, 2]))
    assert len(eps) == 6
    assert sum(1 for e in eps if e.task_id == "bug_1") == 4
    assert sum(1 for e in eps if e.task_id == "cln_1") == 2
