# Project Spec: `repro-rl` — Execution-Verified Multi-Turn Bug-Repro RLVR

## 1. Core Idea & Why This Project Exists

In `sft-code-review` (Phase 1), fine-tuning Qwen2.5-Coder-7B on static diffs hit a fundamental RLVR wall: ground truth came from single human PR comment threads (noisy, incomplete — even a frontier teacher "false-flagged" 97% of clean diffs), and scoring required a non-deterministic LLM matcher.

`repro-rl` (Phase 2) fixes that by moving code review into sandboxed, multi-turn execution:

- Instead of writing prose about a static diff, the 7B model operates as a multi-turn agent inside a live sandboxed repository at the PR commit.
- Its job is to inspect surrounding code, run experiments via `pytest`, and either:
  1. Prove a bug exists by submitting a standalone reproduction test (`test_repro.py`) that fails on the buggy commit (`C_bug`) AND passes on the fixed commit (`C_fix`), or
  2. Output `CLEAN` when the PR has no bug.
- Reward is **100% deterministic and judge-free** — verified in isolated Docker containers with zero LLM judge anywhere in the training or evaluation loop.

---

## 2. System Architecture (Verified Live on Colab A100-80GB ↔ Mac Docker)

```
[Colab A100-80GB (Python 3.12 uv venv)]       [Mac Apple Silicon (caffeinate -i)]
┌──────────────────────────────────────┐      ┌────────────────────────────────────┐
│ verl / GRPO-DAPO + PEFT LoRA (r=16)  │      │ FastAPI Sandbox Server (:8000)     │
│  ↕ live LoRA weight sync             │◄────►│  ├── Auth + keep-alive (120s)      │
│ vLLM (Qwen2.5-Coder-7B, prefix cache │ssh -R│  ├── Warm arm64 Docker pool (16x)  │
│       + sleep/wake offload)          │http2 │  │   (--network=none, :ro repo,    │
│  └── Checkpoints → private HF Hub    │      │  │    tmpfs /tmp, 10s timeout)     │
└──────────────────────────────────────┘      │  ├── Dual-commit verifier          │
                                              │  └── Mirrored JSONL telemetry      │
                                              └────────────────────────────────────┘
```

- **Container strategy (prevents Colima disk bloat)**: Use 1 shared native `arm64` base image (`python:3.11-slim` + `pytest`) + per-repo cached **Linux `arm64`** venvs (built inside the container into `repo_venvs/<repo>`) mounted read-only (`:ro`) alongside an ephemeral repo checkout with `.git` completely stripped (so the agent can never inspect future fix commits).
- **Non-root isolated execution**: Every container runs as `--user 65534:65534`, `--network=none`, `--read-only`, `--cap-drop=ALL`, `--security-opt=no-new-privileges:true`, `--cpus=1.0`, `--memory=256m`, `--memory-swap=256m`, `--pids-limit=64`, `--tmpfs /tmp:rw,noexec,nosuid,size=64m`, sanitized env vars, and a hard wall-clock timeout with `docker rm -f` cleanup.

---

## 3. Task Formulation, Tools & Verifiable Reward

### Input (Turn 0 prompt — shared across all `G` rollouts for vLLM prefix caching)
- Repository name, PR diff (filtered to `<= 250` lines), list of modified files, and top-level repo tree.
- **PR diff symmetry**: On a `BUG` task, the Turn-0 diff is the **bug-introducing diff** (`C_prev -> C_bug`, e.g., SWE-smith bug patch or real bug-introducing commit), so `BUG` and `CLEAN` tasks have identical direction and cannot be separated by diff direction.
- Hard turn cap: `max_turns = 8` (changed from 6 on 2026-12-03 after SFT v1: 104/258 teacher BUG traces used all 6 turns, leaving no room to fix a broken test). Context cap `MAX_CONTEXT_TOKENS = 16384` (worst-case turn-8 prompt is ~12k tokens); it is a cap, not padding, with 0% prompt truncation still enforced.

### Minimal 4-Tool Interface (`<think>...</think>` + `<action>{...}</action>`)
Every assistant turn is 2–4 sentences of reasoning in `<think>...</think>` followed by exactly one tool call in `<action>{...}</action>` (stop sequence `</action>`). Changed from `<tool_call>` on 2026-12-03: Qwen2.5's `<tool_call>`/`</tool_call>` are added-vocabulary tokens a LoRA without embedding training cannot adapt, while `<think>`/`<action>` tokenize into ordinary BPE pieces (enforced at startup by `env.protocol.assert_format_tokens_trained`). The parser still accepts legacy `<tool_call>` tags so invalid-call rates stay comparable with older runs.
1. `read_file(path, start_line, end_line)` — read up to **150 lines** from the `.git`-stripped repo checkout.
2. `grep(pattern, path=".")` — search repo code, capped at **30 matching lines**.
3. `run_pytest(test_code)` — writes `test_code` as a standalone file outside `/workspace`, executes `pytest` inside an isolated Mac Docker container (`--network=none`, `:ro` repo, `10s` timeout), and returns `{exit_code, stdout, stderr}` (capped at **2,000 chars** each).
4. `submit(verdict, test_code="")` — ends the episode with `verdict ∈ {"BUG", "CLEAN"}`.

### 100% Mechanical Binary Reward (`R ∈ {0.0, 1.0}`)
No partial credit, no LLM judge, no text matching:

- **On a `BUG` task (~65% of dataset)**:
  - `R = 1.0` iff `verdict == "BUG"` AND running `test_code` as a standalone file in two clean isolated containers satisfies BOTH:
    1. **Buggy commit (`C_bug`)**: `pytest` collects `>= 1` test, writes valid JUnit XML with `tests >= 1` and `(failures + errors) >= 1`, and exits with code `1` (test assertion/runtime failure, not collection error or timeout).
    2. **Fixed commit (`C_fix`)**: `pytest` collects `>= 1` test, writes valid JUnit XML with `tests >= 1`, `failures == 0`, `errors == 0`, `skipped == 0`, and exits with code `0`.
  - `R = 0.0` otherwise (including `assert False`, `sys.exit`, `os._exit`, `@pytest.mark.skip`, syntax/collection errors, timeouts, or `verdict == "CLEAN"`).
- **On a `CLEAN` task (~35% of dataset)**:
  - `R = 1.0` iff `verdict == "CLEAN"` (and no spurious failing test required).
  - `R = 0.0` if `verdict == "BUG"` (false alarm) or episode hits `max_turns` without `submit`.

---

## 4. Dataset Design & Anti-Leakage Controls

- **Size & Repos**: 250–400 pure-Python tasks across ~20–25 repos (SWE-smith / R2E-Gym / fast PyPI repos such as `click`, `rich`, `httpx`, `attrs`, `packaging`, `marshmallow`, `jinja2`, `werkzeug`, `urllib3`, `tenacity`, `dateutil`).
- **Intake gate**: Every `BUG` task must have a verified gold test that fails on `C_bug` and passes on `C_fix` in `< 2.0 s` on native `arm64` Docker.
- **Clean-diff matching**: `CLEAN` tasks come from real merged non-buggy PRs from the same repo distribution. Run a metadata-only baseline (diff length, file count, line additions/deletions) before training to prove `BUG` vs `CLEAN` cannot be guessed from surface diff statistics.
- **Strict repo-disjoint splits** (frozen in `data/splits.json` + git-tagged before training):
  - `train`: ~220–260 tasks (~13–15 repos)
  - `val`: ~40–50 tasks (3–4 unseen repos)
  - `test`: ~80–100 tasks (5–6 completely unseen repos — locked until final eval)

---

## 5. Training & Verification Recipe (Multi-Turn GRPO / DAPO)

### Mandatory Guardrails (Verified Before Step 1)
1. **Live LoRA weight sync test**: Confirm Step 2 vLLM rollouts sample from Step 1's updated LoRA weights (`LoRARequest` or merged reload), not frozen Step-0 weights.
2. **Assistant-only loss & KL masking test** (`tests/test_loss_mask.py`): Unit-test that all system/user/tool-output tokens have `loss_mask = 0`; only assistant tokens receive GRPO gradients and KL penalty against the frozen initial policy.
3. **Zero-truncation assertion** (`tests/test_loss_mask.py`): Hard-assert `truncated_frac == 0.0` on every step.
4. **Reward-hack red-team test suite** (`tests/test_reward_hacks.py`): Prove all 6 exploit classes score `R = 0.0` with `0` leaked containers.

### Training Pipeline
1. **Headroom Gate (Pass@8 sweep on train pilot / val with base `Qwen2.5-Coder-7B-Instruct`)**:
   - Measure Pass@1, Pass@8, clean accuracy, invalid-tool rate, and fraction of tasks with `0 < pass_rate < 1`.
   - If Pass@8 `< 20%` or invalid-tool rate `> 10%`: run lightweight multi-turn SFT warmup (500–800 verified winning trajectories on `train` repos only).
   - If `>= 35%` of tasks have live gradient mass (`0 < pass_rate < 1`): go straight to RLVR.
2. **Multi-Turn GRPO / DAPO Run (Colab A100 80GB)**:
   - `Qwen2.5-Coder-7B-Instruct` + LoRA (`r=16` or `32`), `G=8` rollouts/prompt, 4–8 tasks/step (`32` trajectories/step), 150–250 steps (~2.5–4 hrs total).
   - DAPO dynamic zero-variance group filtering (drop all-0 and all-1 groups from updates) + log `zero_variance_group_frac` per step.
   - Push LoRA checkpoints every 25 steps to private HF Hub; mirror per-step JSONL telemetry to Mac.

---

## 6. Pre-Registered Evaluations & Committed Artifacts (`results/`)

1. `results/eval_test.json` — Held-out unseen-repo benchmark (Base 7B vs SFT warmup vs Multi-Turn RLVR, paired bootstrap 95% CIs, 10k resamples).
2. `results/reward_hack_audit.json` — Naive single-commit verifier gaming rate vs 0% under isolated dual-commit verifier.
3. `results/systems_profile.json` — `enable_prefix_caching=True` vs `False` ablation + step wall-clock breakdown.
4. `results/training_curves.json` — Per-step reward (buggy vs clean), KL, `zero_variance_group_frac`, `truncated_frac`, val curve.

## 8. Pre-Test Addendum (2026-12-03, `test` Split Locked)
- **Active Policy Backbone**: `Qwen/Qwen3.5-9B` (`Qwen3_5ForConditionalGeneration`, text-only mode via `limit_mm_per_prompt={"image": 0, "video": 0}`, vision tower frozen and excluded from LoRA). Switched after `Qwen2.5-Coder-7B-Instruct` plateaued at `1/40` (`2.5%`) BUG Pass@8 on full 60-task `val` across Base, SFT v1, and SFT v2, whereas zero-shot `Qwen3.5-9B` reached `14/40` (`35.0%`) BUG Pass@8 (`9.4%` Pass@1, `15.6%` CLEAN) on the full 60-task `val` split.
- **Environment Fixes (Applied Only to Agent Observations, Reward Verifier Unchanged)**:
  - Exploratory `/task/{id}/run_pytest` runs with `-s -q --tb=short` so `print()` probing is visible on passing runs; dual-commit `/task/{id}/submit` remains strictly `-q --tb=short` (no `-s`).
  - `_cap_text` uses `40%` head + `60%` tail truncation (`2000` chars) to retain both early `print()` output and trailing pytest failure summaries.
  - Non-terminal observations append a turn-budget footer, and episodes that finish all `8` exploration turns without submitting receive **1 final submit-only turn** (only `submit` accepted; non-`submit` calls rejected and scored `0.0`).
- **Unified `<think>`-Preserving Chat Template**: `env.protocol.format_chat_messages` renders ChatML identically for vLLM rollouts and `env.masking.build_assistant_loss_mask` (keeping prior `<think>` blocks in context and maintaining prefix cache validity). `env.masking.assert_gen_train_equivalence` hard-fails on any gen-vs-train token prefix drift.
