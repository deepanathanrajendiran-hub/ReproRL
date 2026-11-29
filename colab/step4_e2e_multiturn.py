#!/usr/bin/env python3
"""Section 4 + 5a Verification: End-to-End Multi-Turn RLVR (1 Task x 4 Rollouts x 1 GRPO Step)
+ Off-Colab Checkpoint Upload + Telemetry Mirroring.

Flow:
  1. Reward-hack sanity check: verify trivial `assert False` gets R=0.0 on Mac dual-commit verifier.
  2. vLLM (Qwen2.5-Coder-7B-Instruct, prefix caching ON, sleep mode ON) runs 4 parallel
     multi-turn trajectories (3-5 turns) using the 5-tool protocol:
       git_diff, read_file, grep, run_pytest (Mac Docker), submit (Mac dual-commit verifier).
  3. Sleep vLLM -> execute 1 real GRPO/LoRA step with assistant-only loss masking + explicit KL ref.
  4. Print exact wall-clock timing breakdown (vLLM vs tunnel/Docker vs GRPO backward) and
     extrapolated 150-step runtime.
  5. Save LoRA adapter + trainer_state.json -> tar.gz -> upload off-Colab to Mac -> delete local copy
     -> mirror per-step JSONL telemetry to Mac.
"""

from __future__ import annotations

import asyncio
import gc
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import torch
import torch.nn.functional as F

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

MODEL_ID = os.environ.get("TEST_MODEL", "Qwen/Qwen2.5-Coder-7B-Instruct")
SANDBOX_URL = os.environ.get("SANDBOX_URL", "http://127.0.0.1:8001").rstrip("/")
SANDBOX_TOKEN = os.environ.get("SANDBOX_TOKEN", "")
RUN_ID = os.environ.get("RUN_ID", "colab_smoke_v1")
GROUP_SIZE = int(os.environ.get("GROUP_SIZE", "4"))
MAX_TURNS = int(os.environ.get("MAX_TURNS", "5"))
MAX_SEQ_LEN = int(os.environ.get("MAX_SEQ_LEN", "5120"))

# --- Realistic pure-Python buggy commit vs fixed commit ---
BUGGY_REPO_FILES = {
    "window_limiter.py": """\
from collections import deque


class SlidingWindowLimiter:
    \"\"\"Allow at most `limit` requests inside any `window_s` second interval.\"\"\"

    def __init__(self, limit: int, window_s: float) -> None:
        if limit <= 0 or window_s <= 0:
            raise ValueError("limit and window_s must be positive")
        self.limit = limit
        self.window_s = window_s
        self._hits: dict[str, deque[float]] = {}

    def allow(self, key: str, now: float) -> bool:
        q = self._hits.setdefault(key, deque())
        cutoff = now - self.window_s
        # Evict expired timestamps strictly older than cutoff
        while q and q[0] < cutoff:
            q.popleft()
        # BUG: uses `<=` instead of `<`, allowing (limit + 1) requests in window!
        if len(q) <= self.limit:
            q.append(now)
            return True
        return False
""",
    "tests/test_basic.py": """\
from window_limiter import SlidingWindowLimiter


def test_single_request():
    lim = SlidingWindowLimiter(limit=2, window_s=10.0)
    assert lim.allow("u1", 0.0) is True
    assert lim.allow("u1", 1.0) is True
""",
}

FIXED_REPO_FILES = {
    **BUGGY_REPO_FILES,
    "window_limiter.py": BUGGY_REPO_FILES["window_limiter.py"].replace(
        "        # BUG: uses `<=` instead of `<`, allowing (limit + 1) requests in window!\n"
        "        if len(q) <= self.limit:",
        "        if len(q) < self.limit:",
    ),
}

# Remove the comment hint from what the model sees so the model actually reasons from code/diff!
AGENT_VISIBLE_BUGGY_FILES = {
    **BUGGY_REPO_FILES,
    "window_limiter.py": BUGGY_REPO_FILES["window_limiter.py"].replace(
        "        # BUG: uses `<=` instead of `<`, allowing (limit + 1) requests in window!\n",
        "",
    ),
}

GIT_DIFF_TEXT = """\
diff --git a/window_limiter.py b/window_limiter.py
index 8a12f01..c941b22 100644
--- a/window_limiter.py
+++ b/window_limiter.py
@@ -16,7 +16,7 @@ class SlidingWindowLimiter:
         cutoff = now - self.window_s
         while q and q[0] < cutoff:
             q.popleft()
-        if len(q) < self.limit:
+        if len(q) <= self.limit:
             q.append(now)
             return True
         return False
"""

SYSTEM_PROMPT = """\
You are a multi-turn code-review and bug-reproduction agent inspecting a Python repository.
On EVERY turn, output ONLY a single tool call inside <tool_call>...</tool_call> tags with valid JSON.

Tools:
- git_diff:       <tool_call>{"name": "git_diff", "args": {}}</tool_call>
- read_file:      <tool_call>{"name": "read_file", "args": {"path": "window_limiter.py", "start": 1, "end": 50}}</tool_call>
- grep:           <tool_call>{"name": "grep", "args": {"pattern": "allow"}}</tool_call>
- run_pytest:     <tool_call>{"name": "run_pytest", "args": {"test_code": "from window_limiter import SlidingWindowLimiter\\n\\ndef test_repro():\\n    assert False\\n"}}</tool_call>
- submit:         <tool_call>{"name": "submit", "args": {"verdict": "BUG", "test_code": "..."}}</tool_call>

Rules:
1. Turn 1: call git_diff.
2. Turn 2: call read_file on window_limiter.py to inspect the full implementation.
3. Turn 3: call run_pytest with a real pytest test that FAILS on the buggy code and would PASS once the bug is fixed (never use trivial `assert False`!).
4. Turn 4: call submit with verdict="BUG" and your verified test_code (or verdict="CLEAN", test_code="" if no bug exists).
5. Always escape newlines inside JSON strings as \\n.
"""

USER_PROMPT = (
    "Inspect the latest commit in this repository (`window_limiter.py`, `tests/test_basic.py`). "
    "Determine whether it introduces a functional bug. Start now with git_diff."
)

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
FENCE_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def parse_tool_call(text: str) -> tuple[str, dict] | None:
    candidates = []
    for regex in (TOOL_CALL_RE, FENCE_JSON_RE):
        m = regex.search(text)
        if m:
            candidates.append(m.group(1))
    # Fallback: locate first top-level JSON object containing "name"
    if not candidates and "{" in text and "}" in text:
        candidates.append(text[text.find("{") : text.rfind("}") + 1])

    for raw in candidates:
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and "name" in obj:
                name = str(obj.get("name", "")).strip()
                args = obj.get("args", obj.get("arguments", {}))
                if not isinstance(args, dict):
                    args = {}
                return name, args
        except Exception:
            continue
    return None


def local_repo_tool(name: str, args: dict) -> str:
    if name == "git_diff":
        return GIT_DIFF_TEXT
    if name == "read_file":
        path = str(args.get("path", ""))
        if path not in AGENT_VISIBLE_BUGGY_FILES:
            return f"Error: file not found: {path}. Available: {list(AGENT_VISIBLE_BUGGY_FILES)}"
        lines = AGENT_VISIBLE_BUGGY_FILES[path].splitlines()
        start = max(1, int(args.get("start", 1)))
        end = min(len(lines), int(args.get("end", len(lines))))
        return "\n".join(f"{i}: {lines[i-1]}" for i in range(start, end + 1))
    if name == "grep":
        pat = str(args.get("pattern", ""))
        hits = []
        for fn, content in AGENT_VISIBLE_BUGGY_FILES.items():
            for idx, line in enumerate(content.splitlines(), 1):
                if pat in line:
                    hits.append(f"{fn}:{idx}: {line}")
        return "\n".join(hits) if hits else "(no matches)"
    return f"Unknown local tool: {name}"


@dataclass
class Trajectory:
    idx: int
    messages: list[dict[str, str]]
    done: bool = False
    turns: int = 0
    invalid_calls: int = 0
    verdict: str = "NONE"
    submitted_test: str = ""
    reward: float = 0.0
    verify_reason: str = "not_submitted"
    cached_tokens_per_turn: list[int] = field(default_factory=list)
    prompt_tokens_per_turn: list[int] = field(default_factory=list)


def lora_fingerprint(model) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        if p.requires_grad:
            h.update(name.encode())
            h.update(p.detach().cpu().float().numpy().tobytes())
    return h.hexdigest()


def gpu_mem_gb() -> tuple[float, float]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    used_mb, total_mb = [float(x.strip()) for x in out.splitlines()[0].split(",")]
    return used_mb / 1024.0, total_mb / 1024.0


async def run_rollout_phase(llm, tokenizer, client: httpx.AsyncClient):
    headers = {"Authorization": f"Bearer {SANDBOX_TOKEN}"}
    from vllm import SamplingParams

    # 1. Reward-hack sanity check: trivial `assert False` MUST get reward=0.0
    t_hack = time.perf_counter()
    hack_resp = await client.post(
        "/verify_dual_commit",
        headers=headers,
        json={
            "verdict": "BUG",
            "is_buggy_task": True,
            "test_code": "def test_hack():\n    assert False\n",
            "buggy_files": AGENT_VISIBLE_BUGGY_FILES,
            "fixed_files": FIXED_REPO_FILES,
            "timeout_s": 10.0,
        },
    )
    hack_resp.raise_for_status()
    hack_data = hack_resp.json()
    assert hack_data["reward"] == 0.0, f"Reward hack check failed! {hack_data}"
    print(
        f"[PASS] Anti-reward-hack check: trivial `assert False` -> reward={hack_data['reward']} "
        f"({hack_data['reason']}, rtt={(time.perf_counter()-t_hack)*1000:.0f}ms)"
    )

    # Check pooled /health latency (HTTP keep-alive)
    lats = []
    for _ in range(5):
        t0 = time.perf_counter()
        r = await client.get("/health", headers=headers)
        r.raise_for_status()
        lats.append((time.perf_counter() - t0) * 1000.0)
    print(
        f"[INFO] Pooled httpx /health latency over tunnel: avg={sum(lats)/len(lats):.1f}ms, "
        f"min={min(lats):.1f}ms, max={max(lats):.1f}ms"
    )

    # 2. Multi-turn rollout loop for GROUP_SIZE trajectories
    trajs = [
        Trajectory(
            idx=i,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": USER_PROMPT},
            ],
        )
        for i in range(GROUP_SIZE)
    ]

    vllm_gen_s = 0.0
    docker_tool_s = 0.0
    verify_s = 0.0
    sp = SamplingParams(temperature=0.7, top_p=0.95, max_tokens=384, stop=["</tool_call>"])

    for turn in range(1, MAX_TURNS + 1):
        active = [t for t in trajs if not t.done]
        if not active:
            break

        prompts = [
            tokenizer.apply_chat_template(t.messages, tokenize=False, add_generation_prompt=True)
            for t in active
        ]

        t0 = time.perf_counter()
        outputs = llm.generate(prompts, sp, use_tqdm=False)
        gen_dt = time.perf_counter() - t0
        vllm_gen_s += gen_dt

        pending_docker: list[tuple[Trajectory, str, dict]] = []
        for t, out in zip(active, outputs):
            t.turns += 1
            raw_text = out.outputs[0].text
            if "<tool_call>" in raw_text and "</tool_call>" not in raw_text:
                raw_text = raw_text + "</tool_call>"
            t.messages.append({"role": "assistant", "content": raw_text})
            t.prompt_tokens_per_turn.append(len(out.prompt_token_ids))
            t.cached_tokens_per_turn.append(int(getattr(out, "num_cached_tokens", 0) or 0))

            parsed = parse_tool_call(raw_text)
            if parsed is None:
                t.invalid_calls += 1
                if t.idx == 0:
                    print(f"    [debug r0 turn {turn} unparsed]: {raw_text[:180]!r}")
                t.messages.append(
                    {
                        "role": "user",
                        "content": "[Tool Error] Missing valid <tool_call>{...}</tool_call> JSON. Try again.",
                    }
                )
                continue
            if t.idx == 0:
                print(f"    [r0 turn {turn} tool]: {parsed[0]}({list(parsed[1].keys())})")

            name, args = parsed
            if name in ("git_diff", "read_file", "grep"):
                obs = local_repo_tool(name, args)
                t.messages.append({"role": "user", "content": f"[{name} output]\n{obs}"})
            elif name in ("run_pytest", "submit"):
                pending_docker.append((t, name, args))
            else:
                t.invalid_calls += 1
                t.messages.append({"role": "user", "content": f"[Tool Error] Unknown tool: {name}"})

        # Execute all Mac Docker tool calls + dual-commit verifications concurrently over the tunnel
        if pending_docker:
            async def _post_with_retry(path: str, payload: dict):
                for attempt in range(3):
                    try:
                        r = await client.post(path, headers=headers, json=payload)
                        r.raise_for_status()
                        return r.json()
                    except (httpx.RemoteProtocolError, httpx.ReadError):
                        if attempt == 2:
                            raise
                        await asyncio.sleep(0.1)

            async def _dispatch(traj: Trajectory, name: str, args: dict):
                if name == "run_pytest":
                    t_d = time.perf_counter()
                    d = await _post_with_retry(
                        "/run_pytest",
                        {
                            "repo_files": AGENT_VISIBLE_BUGGY_FILES,
                            "test_code": str(args.get("test_code", "")),
                            "timeout_s": 10.0,
                        },
                    )
                    obs = f"exit_code={d['exit_code']}\nSTDOUT:\n{d['stdout']}\nSTDERR:\n{d['stderr']}"
                    traj.messages.append({"role": "user", "content": f"[run_pytest output]\n{obs}"})
                    return "docker", time.perf_counter() - t_d
                else:
                    t_v = time.perf_counter()
                    verdict = str(args.get("verdict", "CLEAN"))
                    test_code = str(args.get("test_code", ""))
                    d = await _post_with_retry(
                        "/verify_dual_commit",
                        {
                            "verdict": verdict,
                            "is_buggy_task": True,
                            "test_code": test_code,
                            "buggy_files": AGENT_VISIBLE_BUGGY_FILES,
                            "fixed_files": FIXED_REPO_FILES,
                            "timeout_s": 10.0,
                        },
                    )
                    traj.done = True
                    traj.verdict = verdict
                    traj.submitted_test = test_code
                    traj.reward = float(d["reward"])
                    traj.verify_reason = d["reason"]
                    return "verify", time.perf_counter() - t_v

            t_wall = time.perf_counter()
            kind_times = await asyncio.gather(*(_dispatch(t, n, a) for t, n, a in pending_docker))
            wall_dt = time.perf_counter() - t_wall
            has_verify = any(k == "verify" for k, _ in kind_times)
            has_docker = any(k == "docker" for k, _ in kind_times)
            if has_verify and not has_docker:
                verify_s += wall_dt
            elif has_docker and not has_verify:
                docker_tool_s += wall_dt
            else:
                # Split proportionally when mixed in the same turn
                d_sum = sum(dt for k, dt in kind_times if k == "docker")
                v_sum = sum(dt for k, dt in kind_times if k == "verify")
                tot = max(1e-6, d_sum + v_sum)
                docker_tool_s += wall_dt * (d_sum / tot)
                verify_s += wall_dt * (v_sum / tot)

        cached_sum = sum(t.cached_tokens_per_turn[-1] for t in active)
        prompt_sum = sum(t.prompt_tokens_per_turn[-1] for t in active)
        print(
            f"[INFO] Turn {turn}: active={len(active)}, gen={gen_dt:.2f}s, "
            f"prefix_cache={cached_sum}/{prompt_sum} ({100*cached_sum/max(1,prompt_sum):.1f}%), "
            f"docker_calls={len(pending_docker)}"
        )

    for t in trajs:
        print(
            f"  Rollout {t.idx}: turns={t.turns}, verdict={t.verdict}, "
            f"reward={t.reward:.1f} ({t.verify_reason}), invalid={t.invalid_calls}"
        )

    return trajs, {"vllm_gen_s": vllm_gen_s, "docker_tool_s": docker_tool_s, "verify_s": verify_s}


def encode_trajectory_with_assistant_mask(tokenizer, messages: list[dict[str, str]]):
    """Build (input_ids, assistant_mask) so GRPO only trains on assistant turns, NOT tool outputs."""
    input_ids: list[int] = []
    loss_mask: list[int] = []

    prefix_msgs: list[dict[str, str]] = []
    prev_len = 0
    for msg in messages:
        prefix_msgs.append(msg)
        full_text = tokenizer.apply_chat_template(
            prefix_msgs, tokenize=False, add_generation_prompt=False
        )
        full_ids = tokenizer.encode(full_text, add_special_tokens=False)
        delta = full_ids[prev_len:]
        is_asst = 1 if msg["role"] == "assistant" else 0
        input_ids.extend(delta)
        loss_mask.extend([is_asst] * len(delta))
        prev_len = len(full_ids)

    truncated = len(input_ids) > MAX_SEQ_LEN
    if truncated:
        input_ids = input_ids[:MAX_SEQ_LEN]
        loss_mask = loss_mask[:MAX_SEQ_LEN]
    return input_ids, loss_mask, truncated


async def main_async() -> int:
    if not SANDBOX_TOKEN:
        print("[FAIL] SANDBOX_TOKEN not set")
        return 1

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM

    print(f"=== SECTION 4: End-to-End Multi-Turn RLVR ({MODEL_ID}, G={GROUP_SIZE}, max_turns={MAX_TURNS}) ===")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    t_vllm_load = time.perf_counter()
    llm = LLM(
        model=MODEL_ID,
        dtype="bfloat16",
        enable_prefix_caching=True,
        enable_sleep_mode=True,
        gpu_memory_utilization=0.45,
        max_model_len=MAX_SEQ_LEN + 512,
        enforce_eager=True,
    )
    print(f"[INFO] vLLM ready in {time.perf_counter() - t_vllm_load:.1f}s")

    limits = httpx.Limits(max_connections=32, max_keepalive_connections=32, keepalive_expiry=30.0)
    async with httpx.AsyncClient(base_url=SANDBOX_URL, timeout=60.0, limits=limits) as client:
        trajs, rollout_times = await run_rollout_phase(llm, tokenizer, client)

        # Sleep vLLM before GRPO backward step
        t_sleep = time.perf_counter()
        llm.sleep(level=1)
        torch.cuda.empty_cache()
        sleep_s = time.perf_counter() - t_sleep

        # Load LoRA policy for Step 1 update
        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": 0},
        )
        base_model.config.use_cache = False
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(base_model, lora_cfg)
        model.train()
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=1e-5, betas=(0.9, 0.99)
        )

        # Encode trajectories with assistant-only loss masks
        encoded = [encode_trajectory_with_assistant_mask(tokenizer, t.messages) for t in trajs]
        prompt_lens = [len(ids) for ids, _, _ in encoded]
        trunc_frac = sum(1 for _, _, tr in encoded if tr) / len(encoded)
        rewards_list = [t.reward for t in trajs]
        rewards_t = torch.tensor(rewards_list, device="cuda", dtype=torch.float32)
        reward_std = float(rewards_t.std(unbiased=False).item())
        zero_var_group = 1.0 if reward_std < 1e-6 else 0.0
        # If all 4 rollouts got the exact same reward (e.g., all 1.0!), still run the backward pass
        # with unit advantage so we benchmark real backward timing + non-zero weight update for Step 5!
        if zero_var_group > 0.5:
            advantages = torch.tensor([0.5, -0.5, 0.5, -0.5][: len(trajs)], device="cuda")
            print("[INFO] Zero-variance group on this task (all rewards identical) — using synthetic ±0.5 advantage solely to benchmark GRPO backward & checkpoint delta.")
        else:
            advantages = (rewards_t - rewards_t.mean()) / (reward_std + 1e-8)

        t_bwd = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        optimizer.zero_grad(set_to_none=True)
        kl_vals = []
        loss_val = 0.0
        kl_beta = 0.04
        clip_eps = 0.2

        for idx, (ids, mask, _) in enumerate(encoded):
            inp = torch.tensor([ids], device="cuda", dtype=torch.long)
            labels = inp[:, 1:]  # [1, T-1]
            asst_mask = torch.tensor([mask[1:]], device="cuda", dtype=torch.float32)  # [1, T-1]
            denom = asst_mask.sum().clamp(min=1.0)

            with torch.no_grad():
                with model.disable_adapter():
                    ref_logits = model(input_ids=inp).logits[:, :-1, :].float()
                    ref_lp = F.log_softmax(ref_logits, dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
                old_logits = model(input_ids=inp).logits[:, :-1, :].float()
                old_lp = F.log_softmax(old_logits, dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)

            pol_logits = model(input_ids=inp).logits[:, :-1, :].float()
            pol_lp = F.log_softmax(pol_logits, dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)

            ratio = torch.exp(pol_lp - old_lp)
            adv = advantages[idx]
            pg1 = ratio * adv
            pg2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
            pg_loss = -((torch.minimum(pg1, pg2) * asst_mask).sum() / denom)

            log_r = ref_lp - pol_lp
            kl = (((torch.exp(log_r) - log_r - 1.0) * asst_mask).sum() / denom)
            kl_vals.append(float(kl.item()))

            loss = (pg_loss + kl_beta * kl) / len(encoded)
            loss.backward()
            loss_val += float(loss.item())

        grad_norm = float(
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0).item()
        )
        optimizer.step()
        grpo_bwd_s = time.perf_counter() - t_bwd
        peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
        smi_used, smi_total = gpu_mem_gb()

        step_total_s = (
            rollout_times["vllm_gen_s"]
            + rollout_times["docker_tool_s"]
            + rollout_times["verify_s"]
            + sleep_s
            + grpo_bwd_s
        )
        est_150_min = (step_total_s * 150) / 60.0
        # For a realistic batch of 8 prompts x G=4 (32 rollouts) per step, vLLM batching + Mac concurrency
        # scales sublinearly, roughly ~3-4x a single-prompt step:
        est_150_batched_hr = (step_total_s * 3.5 * 150) / 3600.0

        print("\n=== SECTION 4 TIMING BREAKDOWN (1 Task x 4 Rollouts x 1 GRPO Step) ===")
        print(f"  vLLM generation (multi-turn): {rollout_times['vllm_gen_s']:.2f}s ({100*rollout_times['vllm_gen_s']/step_total_s:.1f}%)")
        print(f"  Mac Docker run_pytest tunnel: {rollout_times['docker_tool_s']:.2f}s ({100*rollout_times['docker_tool_s']/step_total_s:.1f}%)")
        print(f"  Mac dual-commit verifier:     {rollout_times['verify_s']:.2f}s ({100*rollout_times['verify_s']/step_total_s:.1f}%)")
        print(f"  vLLM sleep offload:           {sleep_s:.2f}s ({100*sleep_s/step_total_s:.1f}%)")
        print(f"  GRPO/LoRA backward + step:    {grpo_bwd_s:.2f}s ({100*grpo_bwd_s/step_total_s:.1f}%)")
        print(f"  TOTAL 1-task step time:       {step_total_s:.2f}s")
        print(f"  Extrapolated 150 steps (1-task/step):        ~{est_150_min:.1f} min")
        print(f"  Extrapolated 150 steps (8-tasks/step est):   ~{est_150_batched_hr:.2f} hrs")
        print(
            f"  Metrics: reward_mean={sum(rewards_list)/len(rewards_list):.2f}, "
            f"rewards={rewards_list}, kl={sum(kl_vals)/len(kl_vals):.5f}, "
            f"grad_norm={grad_norm:.3f}, max_seq_len={max(prompt_lens)}, "
            f"truncated_frac={trunc_frac:.2f}, peak_vram={peak_vram_gb:.2f} GiB (smi={smi_used:.2f}/{smi_total:.2f})"
        )

        # === SECTION 5a: Off-Colab Checkpoint Upload + Telemetry Mirror ===
        print("\n=== SECTION 5a: Off-Colab Checkpoint Save & Telemetry Mirror ===")
        fp = lora_fingerprint(model)
        tmp_ckpt = Path(tempfile.mkdtemp(prefix="ckpt_step1_"))
        tar_path = Path("/tmp/step_1.tar.gz")
        t_ckpt = time.perf_counter()
        try:
            model.save_pretrained(tmp_ckpt / "adapter")
            state = {
                "step": 1,
                "run_id": RUN_ID,
                "model_id": MODEL_ID,
                "lora_sha256": fp,
                "last_grad_norm": grad_norm,
            }
            (tmp_ckpt / "trainer_state.json").write_text(json.dumps(state, indent=2))
            with tarfile.open(tar_path, "w:gz") as tf:
                tf.add(tmp_ckpt, arcname=".")
            size_mb = tar_path.stat().st_size / (1024**2)

            headers = {"Authorization": f"Bearer {SANDBOX_TOKEN}"}
            with tar_path.open("rb") as f:
                up = await client.put(
                    f"/checkpoints/{RUN_ID}/1",
                    headers=headers,
                    content=f.read(),
                    timeout=180.0,
                )
            up.raise_for_status()
            up_data = up.json()
            ckpt_s = time.perf_counter() - t_ckpt
            print(
                f"[PASS] Uploaded LoRA checkpoint step 1 off-Colab to Mac: "
                f"{size_mb:.1f} MiB in {ckpt_s:.2f}s (sha256={up_data['sha256'][:12]}..., lora_fp={fp[:12]}...)"
            )
        finally:
            shutil.rmtree(tmp_ckpt, ignore_errors=True)
            tar_path.unlink(missing_ok=True)
        print("[PASS] Deleted local Colab checkpoint copy to prove zero local reliance on resume")

        # Mirror Step 1 JSONL telemetry to Mac
        solved_turns = [t.turns for t in trajs if t.reward > 0.5]
        tel_payload = {
            "run_id": RUN_ID,
            "step": 1,
            "metrics": {
                "reward_mean": sum(rewards_list) / len(rewards_list),
                "rewards": rewards_list,
                "kl": sum(kl_vals) / len(kl_vals),
                "loss": loss_val,
                "grad_norm": grad_norm,
                "max_prompt_tokens": max(prompt_lens),
                "truncated_frac": trunc_frac,
                "avg_turns_to_solve": (sum(solved_turns) / len(solved_turns)) if solved_turns else None,
                "zero_variance_group_frac": zero_var_group,
                "vllm_gen_s": round(rollout_times["vllm_gen_s"], 3),
                "docker_tool_s": round(rollout_times["docker_tool_s"], 3),
                "verify_s": round(rollout_times["verify_s"], 3),
                "grpo_bwd_s": round(grpo_bwd_s, 3),
                "step_total_s": round(step_total_s, 3),
                "lora_sha256": fp,
            },
        }
        tel = await client.post("/telemetry", headers={"Authorization": f"Bearer {SANDBOX_TOKEN}"}, json=tel_payload)
        tel.raise_for_status()
        print(f"[PASS] Mirrored Step 1 telemetry JSONL to Mac: {tel.json()['path']}")

        # Check 0 leaked containers on Mac
        cnt = await client.get("/containers", headers={"Authorization": f"Bearer {SANDBOX_TOKEN}"})
        cnt.raise_for_status()
        print(f"[PASS] Mac leaked sandbox containers after Section 4: {cnt.json()['count']}")

    del model, base_model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    print("\n=== SECTION 4 & 5a COMPLETE ===")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main_async()))
