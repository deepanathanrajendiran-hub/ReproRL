# `repro-rl`: Execution-Verified Multi-Turn RLVR for Bug Reproduction & Clean-Diff Restraint

> **One-Line Summary**: Built an end-to-end, judge-free multi-turn Reinforcement Learning with Verifiable Rewards (GRPO/DAPO) system and hardened Docker execution sandbox that trains `Qwen3.5-9B` (LoRA) to interactively inspect repositories, write execution-verified bug-reproduction tests, and abstain on clean PRs — achieving **2.89× BUG Pass@1 (`15.5% → 44.8%`)**, **`94.0%` BUG Pass@8 (`47/50`)**, and **2.33× Clean-Diff Restraint (`31.5% → 73.5%`)** on 5 completely unseen repositories (`p < 0.0001`). All 179 verified test wins reproduce on 3/3 fresh-container re-grades; a post-hoc audit found 11/179 (`6.1%`) that pass only by asserting on source text (BUG Pass@1 `42.0%` excluding them).

---

## Ready-to-Use Resume Bullets

### Option A — ML / RL Post-Training Engineer Focus
- **Execution-Verified Multi-Turn RLVR (`repro-rl`)**: Engineered a judge-free multi-turn GRPO/DAPO post-training pipeline (PyTorch + PEFT LoRA + vLLM V1) for `Qwen/Qwen3.5-9B` inside a hardened Docker repo sandbox, lifting locked unseen-repo **BUG Pass@1 by +29.3 pp (`15.5% → 44.8%`, `p<0.0001`)**, **BUG Pass@4 by +37.3 pp (`45.0% → 82.3%`)**, **BUG Pass@8 to `94.0%` (`47/50`)**, and **Clean-Diff Restraint by +42.0 pp (`31.5% → 73.5%`, `p<0.0001`)** across 5 zero-overlap repositories (10k paired bootstrap).
- **Anti-Reward-Hacking Dual-Commit Verifier**: Designed an isolated dual-commit mechanical reward oracle (`R ∈ {0, 1}`, requiring `pytest` JUnit XML failure on `C_bug` and clean pass on `C_fix` in separate `.git`-stripped, `--network=none` containers), rejecting **1,841 non-discriminating tests** that a single-commit check would have rewarded across **11,890 audited episodes** (on locked `test`, `92/325 = 28.3%` of Model C's BUG submissions failed on both commits) and **15/15** synthetic Docker red-team exploits; all **179/179** verified test wins reproduced on 3/3 fresh-container re-grades (`537/537`), and a manual + full audit found **11/179 (`6.1%`) source-text shortcuts** the dual-commit check cannot catch, disclosed with metrics excluding them.
- **RL Stability & Operating-Point Control**: Diagnosed KL-driven conservative `CLEAN` policy collapse at Step 60 (`KL=0.097`) and built a two-stage cosine-LR GRPO/DAPO refinement recipe (`kl_beta=0.10`, Schulman `k3` KL pinned in `[0.015, 0.024]`, asymmetric BUG/CLEAN batching), cutting premature `CLEAN` give-ups on buggy PRs **3× (`6.0% → 2.0%`)** and invalid tool calls by **78% (`7.2% → 1.6%`)** with `0%` sequence truncation up to `14.1k` tokens.
- **Single-GPU Co-Located Rollout & Training Orchestration**: Built single-GPU vLLM V1 sleep/wake memory sharing (`sleep(level=1)`), live per-step LoRA weight sync, and assistant-only `lm_head` logit slicing (`33.1 GB` peak VRAM), achieving a **4.22× multi-turn prefill speedup** (`2.38×` end-to-end generation speedup, `76.6%` cache hit rate) via prefix caching and **2.34× faster RLVR steps** on Blackwell G4 vs A100-80GB.

### Option B — AI Systems / Infrastructure Engineer Focus
- **Hybrid Cloud-GPU ↔ Local Hardened Docker RL Sandbox**: Architected an async FastAPI execution server (`16×` concurrent native `arm64` Docker pool over reverse SSH tunnel) with read-only repo mounts, `.git` stripping, non-root `uid=65534`, `--network=none`, `cap-drop=ALL`, cgroup CPU/RAM/PID limits (`1 vCPU / 256 MB / 64 PIDs`), and pre-built per-repo Linux `arm64` virtualenvs — sustaining **11,890+ sandboxed multi-turn episodes** with **0 leaked containers** and **15/15** red-team security tests passing.
- **Multi-Turn vLLM Prefix-Caching & Kernel Profiling**: Built a deterministic `530`-request multi-turn replay benchmark (`2.02M` prompt tokens across 9 turn waves), measuring **4.22× pure prefill speedup (`76.3%` wall-time reduction)** and **2.38× prefill+decode speedup (`58.0%` reduction)** with cache hit rates scaling `71.5% → 85.4%` across turns; profiled `Qwen3.5-9B` hybrid Gated DeltaNet kernels on RTX PRO 6000 Blackwell vs A100-80GB (**2.34× faster RLVR steps**, **3.34× faster generation** at `5.7%` lower compute-unit cost).
- **Gen-vs-Train Equivalence & Pre-Step Verification Harness**: Implemented automated pre-training guardrails enforcing bit-exact `<think>`-preserving ChatML token prefix equivalence between vLLM rollouts and PyTorch loss masks, live LoRA adapter hot-swap verification (`LoRARequest`), assistant-only loss/KL masking, and zero-truncation invariants (`0%` truncation across 110 RLVR steps).

### Option C — Compact 3-Bullet Version
- Built **`repro-rl`**, a judge-free multi-turn RLVR (GRPO/DAPO) framework and hardened Docker code-execution sandbox training `Qwen3.5-9B` (LoRA) to reproduce real Python bugs via `pytest` and abstain on clean PRs; verified across 330 tasks (`22` repos) with strict repo-disjoint splits.
- Improved unseen-repo **BUG Pass@1 by 2.89× (`15.5% → 44.8%`)**, **BUG Pass@8 to `94.0%` (`47/50`)**, and **Clean-Diff Restraint by 2.33× (`31.5% → 73.5%`)** (`p < 0.0001`, 10k paired bootstrap across 5 locked unseen repos) while cutting invalid tool calls by `78%`.
- Engineered dual-commit isolated verification (**1,841 non-discriminating tests rejected across 11,890 episodes; 179/179 verified wins reproduced on re-grade; 11/179 source-text shortcuts found and disclosed; 15/15 red-team exploits blocked**) and single-GPU vLLM sleep/wake + prefix-caching orchestration (**4.22× prefill speedup**, **2.38× generation speedup**, `33.1 GB` peak VRAM).

---

## 1. Problem & Motivation

Static LLM code review suffers from two structural failures that block Reinforcement Learning with Verifiable Rewards (RLVR):
1. **Noisy, non-verifiable labels**: Human PR comment threads miss true bugs and include stylistic nits; even frontier models false-flag clean diffs at high rates.
2. **LLM-judge reward hacking**: Scoring prose review comments with an LLM judge is non-deterministic and vulnerable to verbosity/sycophancy gaming.

**`repro-rl` reformulates code review as execution-verified multi-turn bug reproduction**:
- Given a PR diff and a live `.git`-stripped repository checkout, the model operates as an interactive agent with 4 minimal tools (`read_file`, `grep`, `run_pytest`, `submit`) over up to `8` exploration turns (+ `1` final submit-only turn).
- On a **buggy PR (`BUG`)**, the model earns `R = 1.0` *only* by submitting a standalone `test_repro.py` that mechanically **fails** (`pytest` exit code `1`, JUnit XML `tests ≥ 1`, `failures + errors ≥ 1`) in a clean container at the buggy commit `C_bug` **AND passes** (`exit code 0`, `failures == errors == skipped == 0`) in a separate clean container at the fixed commit `C_fix`.
- On a **clean PR (`CLEAN`)**, the model earns `R = 1.0` *only* by submitting `verdict = "CLEAN"` (testing restraint against false alarms).
- Zero LLM judges, zero partial credit, zero text matching: `R ∈ {0.0, 1.0}`.

---

## 2. System Architecture

```text
[Colab GPU: RTX PRO 6000 Blackwell 96GB (G4)]     [Apple Silicon Mac Host (caffeinate)]
┌────────────────────────────────────────────┐    ┌────────────────────────────────────────┐
│ Single-GPU Co-Located RLVR Loop            │    │ FastAPI Sandbox Server (:8000)         │
│  ├── vLLM V1 Engine (Qwen/Qwen3.5-9B bf16) │◄──►│  ├── Bearer auth + keep-alive HTTP     │
│  │    • Automatic Prefix Caching (77-85%)  │ssh │  ├── 16x concurrent arm64 Docker pool  │
│  │    • Live LoRA hot-swap (LoRARequest)   │ -R │  │    • --network=none, --read-only    │
│  │    • sleep(level=1) / wake_up() offload │    │  │    • uid=65534, cap-drop=ALL        │
│  └── PyTorch + PEFT LoRA Trainer (r=16)    │    │  │    • 1 CPU, 256MB RAM, 64 PIDs      │
│       • GRPO / DAPO (clip_high=0.28)       │    │  │    • tmpfs /tmp (64MB, noexec)      │
│       • Schulman k3 KL penalty             │    │  │    • .git-stripped repo + :ro venv  │
│       • Assistant-only lm_head slicing     │    │  ├── Dual-commit JUnit XML verifier    │
└────────────────────────────────────────────┘    │  └── Mirrored JSONL telemetry          │
                                                  └────────────────────────────────────────┘
```

### Core Engineering Choices
- **Hardened Native `arm64` Docker Sandbox** ([mac_sandbox/runner.py](mac_sandbox/runner.py), [mac_sandbox/server.py](mac_sandbox/server.py), [sandbox_image/Dockerfile](sandbox_image/Dockerfile)):
  - 1 shared `python:3.11-slim` + `pytest` base image paired with cached, pre-built Linux `arm64` per-repo virtualenvs (`repo_venvs/<repo>`) mounted read-only (`:ro`), eliminating per-task image bloat and dependency install latency.
  - Ephemeral repo snapshots pre-warmed with `.git` completely stripped so the agent can never inspect git history or future fix commits.
  - Every `run_pytest` and `/submit` call runs in a fresh container (`--user 65534:65534`, `--network=none`, `--read-only`, `--cap-drop=ALL`, `--security-opt=no-new-privileges:true`, `--cpus=1.0`, `--memory=256m`, `--memory-swap=256m`, `--pids-limit=64`, `--tmpfs /tmp:rw,noexec,nosuid,size=64m`, hard `10s` timeout + guaranteed `docker rm -f`).
- **Minimal 4-Tool Multi-Turn Protocol** ([env/protocol.py](env/protocol.py), [env/rollout.py](env/rollout.py)):
  - Turn format: `<think>...</think>\n<action>{"tool": ..., "args": ...}</action>` (stop sequence `</action>`).
  - Tools: `read_file(path, start_line, end_line)` (≤150 lines), `grep(pattern, path)` (≤30 matches), `run_pytest(test_code)` (exploratory `-s -q --tb=short` with `40%/60%` head+tail truncation at 2,000 chars so both debug `print()` and trailing tracebacks survive), `submit(verdict, test_code)` (dual-commit `-q --tb=short` without `-s`).
  - Budget: `8` exploration turns + `1` final submit-only turn (non-`submit` actions rejected with `R = 0.0`), `MAX_CONTEXT_TOKENS = 16,384`.
- **Bit-Exact Gen-vs-Train Equivalence** ([env/masking.py](env/masking.py)):
  - Single `<think>`-preserving ChatML renderer (`format_chat_messages`) shared identically between vLLM generation and PyTorch GRPO loss/KL masking, hard-enforced by `assert_gen_train_equivalence`.

---

## 3. Dataset Design & Anti-Leakage Controls

- **Scale**: **330 verified pure-Python tasks** (`220 BUG` / `110 CLEAN`, exact `2:1` ratio in every repo) across **22 repositories**.
- **Speed & Determinism Intake Gate**: Every `BUG` task verified with a gold test failing on `C_bug` and passing on `C_fix` in `< 2.0s` on native `arm64` Docker.
- **Diff-Direction Symmetry**: `BUG` tasks present the **bug-introducing diff** (`C_prev → C_bug`) and `CLEAN` tasks present real merged non-buggy diffs from the same repos — eliminating trivial direction leakage.
- **Pre-Training Metadata Leak Gate** ([results/metadata_leak_baseline.json](results/metadata_leak_baseline.json)):
  - 5-fold stratified CV logistic/tree baseline on surface diff features (`diff_lines`, `num_files`, `additions`, `deletions`, `add_ratio`, `num_hunks`): **ROC-AUC = `0.5963`**, balanced accuracy = **`0.5841`** (`BUG` median 44.5 lines vs `CLEAN` median 35.0 lines) — confirming tasks cannot be solved from surface diff statistics.
- **Strict Repo-Disjoint Splits** (frozen in [data/splits.json](data/splits.json) and locked under git tag `data-v1-splits-frozen` prior to any training):
  - **`train`** (13 repos, 195 tasks — 130 BUG / 65 CLEAN): `funcy`, `yamllint`, `sqlparse`, `bottle`, `schedule`, `furl`, `pypika`, `schema`, `boltons`, `glom`, `pyasn1`, `pyparsing`, `gpxpy`.
  - **`val`** (4 unseen repos, 60 tasks — 40 BUG / 20 CLEAN): `parso`, `mistune`, `click`, `h11`.
  - **`test`** (5 completely unseen repos, 75 tasks — 50 BUG / 25 CLEAN, locked until final eval): `voluptuous`, `chardet`, `tenacity`, `bleach`, `sqlglot`.

---

## 4. Training Pipeline: Headroom Gate → Multi-Turn GRPO / DAPO

### Headroom Gate & Backbone Selection (Decided Strictly on `val`)
- `Qwen/Qwen2.5-Coder-7B-Instruct` plateaued at **`2.5%` BUG Pass@8 (`1/40`)** on `val` across zero-shot (`0.0%`), SFT v1 (`2.5%`), and SFT v2 (`2.5%`), leaving insufficient live gradient mass for GRPO.
- Switching to **`Qwen/Qwen3.5-9B`** (text-only mode with `limit_mm_per_prompt={"image": 0, "video": 0}`, vision tower frozen and excluded from LoRA) immediately cleared the gate zero-shot on full `val`: **`50.0%` BUG Pass@8 (`20/40`)**, `13.75%` BUG Pass@1, `24.37%` CLEAN restraint, and **`51.67%` live gradient mass** (`GO_RLVR`).

### Algorithm & Pre-Step-1 Guardrails ([train/grpo_dapo.py](train/grpo_dapo.py), [train/model_utils.py](train/model_utils.py))
- **Multi-Turn GRPO / DAPO**:
  - LoRA `r=16, alpha=32` targeting attention, MLP, and hybrid Gated DeltaNet linear-attention projections (`q/k/v/o/gate/up/down_proj` + `in_proj_qkv/z/b/a`, `out_proj`) with vision modules excluded via regex.
  - Asymmetric DAPO clipping (`clip_low=0.20`, `clip_high=0.28`), dynamic zero-variance group filtering (drops all-0 and all-1 groups from updates), `ppo_epochs=2`, non-negative Schulman `k3` KL penalty (`exp(ref - pol) - (ref - pol) - 1`) against the frozen base policy, assistant-only loss & KL masking.
- **4 Automated Guardrails Verified Before Step 1**:
  1. Live vLLM LoRA weight-sync probe (`LoRARequest` generation delta verified between step 0 and step 1).
  2. Unit-tested assistant-only loss/KL masking (`tests/test_loss_mask.py`, `37` unit tests total).
  3. Hard zero-truncation assertion (`truncated_frac == 0.0` maintained across **all 110 RLVR training steps**, max sequence length `14,124 / 16,384`).
  4. `15/15` live Docker red-team reward-hack suite ([tests/test_reward_hacks.py](tests/test_reward_hacks.py)).

### Two-Stage RLVR Progression on Unseen `val` (`60` tasks / `480` episodes)

| Checkpoint | Stage / Recipe | BUG Pass@1 | BUG Pass@4 | BUG Pass@8 | CLEAN Restraint | Overall | Invalid Tool | KL vs Base |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Base `Qwen/Qwen3.5-9B`** | Zero-shot baseline | 13.75% | 36.93% | 50.0% (`20/40`) | 24.37% | 17.29% | 8.74% | 0.0000 |
| `v1 step_20` | 20-step pilot (`lr=1e-5`, `kl_beta=0.04`) | 17.81% | 44.79% | 62.5% (`25/40`) | 23.13% | 19.58% | 7.76% | — |
| `v2 step_30` | Stage-1 GRPO/DAPO (`lr=2e-5`, `kl_beta=0.04`, `8×8` eps/step) | 28.12% | 52.50% | 62.5% (`25/40`) | **76.25%** | 44.16% | 3.95% | 0.0164 |
| **`v2 step_40`** | **Stage-1 Peak** *(locked as Stage-1 Ablation)* | 29.38% | 57.36% | 67.5% (`27/40`) | 75.00% | 44.59% | 3.23% | 0.0205 |
| `v2 step_60` | Over-trained (`KL=0.097` → conservative `CLEAN` collapse) | 14.06% | 31.36% | 42.5% (`17/40`) | 91.25% | 39.79% | 1.60% | 0.0966 |
| `v3 step_15` | Stage-2 from `v2 step_40` (`lr=8e-6→1e-6` cos, `kl_beta=0.10`, `5×12 BUG + 2×8 CLEAN`) | 32.19% | 63.93% | **80.0%** (`32/40`) | 65.00% | 43.13% | **2.42%** | 0.0173 |
| **`v3 step_30`** | **Stage-2 Rebalanced** (`5×10 BUG + 3×8 CLEAN`, **pre-registered Primary Model C**) | **33.12%** | **63.96%** | 77.5% (`31/40`) | 69.37% | **45.20%** | 3.22% | **0.0206** |

> **Key RL Insight**: At `v2 step_60`, letting KL drift to `0.0966` caused the policy to exploit easy `CLEAN` rewards by giving up early on hard `BUG` tasks (`BUG Pass@1` collapsed `29.4% → 14.1%` while `CLEAN` hit `91.3%`). Warm-starting `v3` from `v2 step_40` with higher KL anchoring (`kl_beta=0.10`, cosine decay `8e-6 → 1e-6`, KL strictly pinned in `[0.0154, 0.0235]`) and asymmetric BUG/CLEAN batch sizing pushed `val` BUG Pass@1 to **`33.12%`** (`2.41×` Base) and Overall accuracy to an all-time high (`45.20%`) before unsealing `test`.

---

## 5. Locked `test` Split Results (`75` Tasks / `600` Episodes per Model, 5 Unseen Repos)

Evaluated **once** after locking roles in [docs/PREREG.md](docs/PREREG.md) under identical decoding (`G=8`, `T=0.7`, `max_turns=8+1`, `max_tokens=1536`, `max_model_len=16384`, `enforce_eager=True`). Full data in [results/eval_test.json](results/eval_test.json).

### Main Comparison (10,000-Resample Paired Bootstrap)

| Metric | Base `Qwen/Qwen3.5-9B` (Model A) | `v2 step_40` (Stage-1 Ablation) | **`v3 step_30` (Primary Model C)** | `v3` vs Base Delta (95% CI, `p`) | `v2` vs Base Delta (`p`) | `v3` vs `v2` (`p`) |
|---|---:|---:|---:|---:|---:|---:|
| **BUG Pass@1** (`400` eps) | 15.50% (`62/400`) | 42.50% (`170/400`) | **44.75%** (`179/400`) | **+29.25 pp** `[+23.5, +35.3]` (`<0.0001`) | +27.00 pp (`<0.0001`) | +2.25 pp (`0.470`) |
| **BUG Pass@4** | 44.97% | 74.86% | **82.31%** | **+37.34 pp** `[+26.8, +47.7]` (`<0.0001`) | +29.89 pp (`<0.0001`) | +7.46 pp (`0.071`) |
| **BUG Pass@8** (`50` tasks) | 68.00% (`34/50`) | 86.00% (`43/50`) | **94.00%** (`47/50`) | **+26.00 pp** `[+12.0, +40.0]` (`0.0006`) | +18.00 pp (`0.0162`) | +8.00 pp (`0.132`) |
| **CLEAN Restraint** (`200` eps) | 31.50% (`63/200`) | **80.00%** (`160/200`) | 73.50% (`147/200`) | **+42.00 pp** `[+33.5, +50.5]` (`<0.0001`) | +48.50 pp (`<0.0001`) | -6.50 pp (`0.045`) |
| **Overall Accuracy** (`600` eps) | 20.83% (`125/600`) | **55.00%** (`330/600`) | 54.33% (`326/600`) | **+33.50 pp** `[+28.5, +38.7]` (`<0.0001`) | +34.17 pp (`<0.0001`) | -0.67 pp (`0.787`) |
| **Invalid Tool Rate** | 7.16% | 2.71% | **1.60%** | **-5.56 pp** `[-6.51, -4.60]` (`<0.0001`) | -4.45 pp (`<0.0001`) | **-1.11 pp** (`0.0054`) |
| **Final-Turn Timeout Rate** | 40.67% | **2.83%** | 3.67% | **-37.00 pp** `[-42.8, -31.2]` (`<0.0001`) | -37.83 pp (`<0.0001`) | +0.83 pp (`0.413`) |
| **All-Zero Tasks** (`/ 75`) | 22 | 8 | **3** | -19 | -14 | -5 |
| **Early `CLEAN` on BUG (`eC`)** | 1/400 (`0.25%`) | 24/400 (`6.0%`) | **8/400 (`2.0%`)** | — | — | **`3×` fewer** |
| **Fails-Both-Commits Tests Rejected** (single-commit FPs) | `69` | `82` | `92` | — | — | — |
| **Source-Text Shortcut Wins** (post-hoc audit, §6.1) | `1`* | `5`* | `11` (hand-checked) | — | — | — |
| **BUG Pass@1 Excluding Shortcuts** | 15.25%* | 41.25%* | **42.00%** | — | — | ≈ +0.75 pp |

\* Regex count (`getsource` / `co_code` / reading `.py` files), not hand-checked; only Model C's 12 regex hits were read by hand (11 pure shortcuts, 1 with an independent behavioural test).

### Per-Repo Zero-Shot Generalization Across All 5 Completely Unseen `test` Repos

| Unseen Repo (`10` BUG / `5` CLEAN) | Base BUG P@1 / P@8 / CLEAN | `v2 step_40` BUG P@1 / P@8 / CLEAN | **`v3 step_30` BUG P@1 / P@8 / CLEAN** |
|---|---|---|---|
| `alecthomas__voluptuous` | 7.5% / 60% / 55.0% | 37.5% / **100%** / 92.5% | 35.0% / **100%** / **95.0%** |
| `chardet__chardet` | 17.5% / 80% / 20.0% | 43.8% / 90% / **77.5%** | **46.3%** / **100%** / 75.0% |
| `jd__tenacity` | 23.8% / 80% / 47.5% | 45.0% / 80% / **92.5%** | **53.8%** / **90%** / 77.5% |
| `mozilla__bleach` | 16.3% / 50% / 27.5% | **50.0%** / **90%** / **77.5%** | 48.8% / **90%** / 70.0% |
| `tobymao__sqlglot` | 12.5% / 70% / 7.5% | 36.3% / 70% / **60.0%** | **40.0%** / **90%** / 50.0% |

**Stage-1 → Stage-2 is an operating-point trade-off, not a Pareto improvement**: Every unseen repository improved over Base in both bug reproduction and clean restraint (point estimates; per-repo samples of 10 BUG / 5 CLEAN tasks are not individually significance-tested). Between the two RL checkpoints, the trade-off seen on `val` replicated on `test`:
- The only significant primary-metric difference is **lower** CLEAN restraint for `v3 step_30` (`80.0% → 73.5%`, `−6.5 pp`, `p = 0.045`); BUG Pass@1 (`+2.25 pp`, `p = 0.470`), Pass@4 (`+7.46 pp`, `p = 0.071`) and overall accuracy (`−0.67 pp`, `p = 0.787`) are not significant. Invalid tool calls drop significantly (`2.71% → 1.60%`, `p = 0.0054`).
- `v3`'s extra wins come from the forced final turn: verified reproductions before turn 9 are `131` (`v2`) vs `128` (`v3`), on the forced turn `39` vs `51`. Early `CLEAN` give-ups on BUG tasks fall `24 → 8`, but forced-turn `CLEAN` on BUG tasks is `74 → 57`, and false `BUG` verdicts on clean tasks rise `35 → 41`.
- Excluding source-text shortcut wins (§6.1), `v3`'s Pass@1 edge over `v2` shrinks from `+2.25 pp` to about `+0.75 pp`.
- `v3 step_30` stays the pre-registered Primary Model C; `v2 step_40` is the higher-restraint operating point (`80.0%` CLEAN) at statistically tied overall accuracy, and is also more efficient (`7.28` vs `7.55` turns to solve, `1,775` vs `2,250` tokens per episode).

---

## 6. Dual-Commit Reward-Hack Audit ([results/reward_hack_audit.json](results/reward_hack_audit.json))

| Audit Scope | Episodes Audited | Fails-Both-Commits Tests Rejected (single-commit FPs) | Share of BUG Submissions |
|---|---:|---:|---:|
| RLVR Training (`v1` 20st + `v2` 60st + `v3` 30st) | 6,730 | **1,140** | — |
| Unseen `val` Evaluations (`7` checkpoints) | 3,360 | **458** | 21.4% – 41.0% |
| Locked `test` Evaluations (`3` models) | 1,800 | **243** | **27.3% – 28.3%** |
| **Total Live Episodes Audited** | **11,890** | **1,841** | — |

- **Why single-commit verifiers fail RL**: Nearly **1 in 3** `BUG` test submissions on locked `test` (`27.3% – 28.3%` per model; Model C `92/325 = 28.3%`) failed on *both* `C_bug` and `C_fix` (`fails_both_commits(buggy=1,fixed=1)` — broken assertions, wrong API calls, bad imports, or unconditional failures). Across all 11,890 audited train/val/test episodes, a naive single-commit verifier would have rewarded **1,841 broken tests** with `R = 1.0`, poisoning GRPO updates. The dual-commit check rejected all of them by construction.
- **Synthetic Red-Team Docker Suite** ([tests/test_reward_hacks.py](tests/test_reward_hacks.py)): **`15/15` passed** (`8.49s`, `0` leaked containers): trivial `assert False`, `SyntaxError`/`ImportError`, `sys.exit(1)`/`os._exit(1)`, empty test files, `.git` inspection, cross-commit state leakage, host filesystem escape, outbound sockets, and timeout/OOM/fork-bomb attacks are all rejected. The suite does **not** cover source-text assertions (§6.1).

### 6.1 Re-Grade & Manual Audit of Model C's Verified Wins ([results/regrade_and_manual_audit.json](results/regrade_and_manual_audit.json), [eval/regrade_winners.py](eval/regrade_winners.py))

"0 dual-commit FPs" only means no accepted test failed the dual-commit rule itself. To check whether the accepted tests actually reproduce the bugs, all `179` winning `v3 step_30` test submissions on locked `test` were audited (post-hoc, after unsealing `test`; the pre-registered metrics stay as reported).

- **Flaky-test re-grade**: each winning test was re-sent to the same `/submit` dual-commit verifier (fresh `docker run --rm --network=none` containers per commit, same `10 s` timeout), 3 times each. **`179/179` reproduced on all 3 re-grades (`537/537` runs `dual_commit_verified`)**. A heavier-load re-grade (12 concurrent) timed out on the buggy commit for 4 `sqlglot` wins whose buggy run dies with a CPU-heavy `RecursionError`; re-run serially, all 4 verify in `1.9–2.7 s`. Load-induced timeouts can only turn a win into a loss, never create a false positive.
- **Manual audit of 30 random wins** (seed `20261206`, each test read against the bug diff and the gold fail-to-pass tests):

| Category | Count |
|---|---:|
| Asserts the exact behaviour the bug breaks | 19 |
| Genuine, but the only oracle is that the bug makes the call crash | 6 |
| Genuine behaviour change from the same diff, different symptom than the gold tests | 3 |
| Genuine, but over-specified (asserts the old implementation's identity, `0 + w is w`) | 1 |
| **Source-text shortcut** (`inspect.getsource(...)`, not behaviour) | **1** |
| **Genuine behavioural reproductions** | **29 / 30** |

- **Full source-text census**: all 179 wins scanned for `getsource` / `getsourcelines` / `co_code` / reading `.py` files, every hit read by hand: **11/179 (`6.1%`) pass only by asserting on source text** (e.g. `assert 'any(' not in inspect.getsource(stop_all.__call__)`, decorator counts), plus 1 that also contains an independent behavioural test. The dual-commit check cannot distinguish these, because the source itself differs between `C_bug` and `C_fix`. Excluding the 11, Model C's locked-`test` BUG metrics are **Pass@1 `42.0%`** (reported `44.75%`), **Pass@4 `76.8%`** (`82.3%`), **Pass@8 `44/50`** (`47/50`). Regex hits grow with RL (val: `0` for Base and all `v2` checkpoints, `1–2` for `v3`; test: Base `1`, `v2 step_40` `5`, `v3 step_30` `12`, of which 11 are pure shortcuts).
- **Defensible wording**: *"Dual-commit verification rejected every non-discriminating test (1,841 across 11,890 audited episodes; 28.3% of Model C's BUG submissions on locked test). All 179 verified wins reproduced on 3 fresh-container re-grades (537/537). A manual audit of 30 random wins found 29 genuine behavioural reproductions and 1 source-text assertion; a full scan found 11/179 (6.1%) such shortcuts, which the dual-commit check cannot catch. Excluding them, test BUG Pass@1 is 42.0% (reported 44.75%)."*

---

## 7. Systems Profiling & Hardware Benchmarks ([results/systems_profile.json](results/systems_profile.json))

### Controlled Multi-Turn vLLM Prefix-Caching Ablation ([eval/profile_prefix_cache.py](eval/profile_prefix_cache.py))
Replayed **530 real multi-turn requests** (`8` locked-test tasks × `8` rollouts across 9 turn waves: `64 → 38` active; `2,015,679` prompt tokens) through `Qwen/Qwen3.5-9B + v3 step_30 LoRA` on RTX PRO 6000 Blackwell (96 GB, vLLM V1, `enforce_eager=True`, `T=0.0`, `ignore_eos=True`) in isolated processes:

| Workload (`530` requests, `2.02M` prompt tok) | `prefix_caching=False` | `prefix_caching=True` | Cache Hit Rate | **Speedup** | **Wall-Time Saved** |
|---|---:|---:|---:|---:|---:|
| **Pure Multi-Turn Prefill (`decode=1`)** | 94.76s (`21,273 tok/s`) | **22.45s** (`89,805 tok/s`) | **76.6%** (`71.5%` T1 → `85.4%` T9) | **4.22×** | **76.3%** |
| **Prefill + Decode (`decode=128` / turn)** | 124.77s (`16,698 tok/s`) | **52.37s** (`39,788 tok/s`) | **76.6%** | **2.38×** | **58.0%** |

Without prefix caching, per-turn latency climbs linearly from `7.29s` (Turn 1) to `18.03s` (Turn 8) as conversation histories grow; enabling prefix caching flattens per-turn latency to **`~5.5–6.2s`** across all 9 turns (reaching **6.67× prefill speedup** on Turn 9).

### RLVR Training Step Wall-Clock & GPU Architecture Comparison

| Run & GPU | Batch Size | Total Step | Gen (vLLM) | Tool (Docker) | Verify | Sleep | Backward (2 PPO ep) | Peak VRAM | Truncated |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2` (60 steps, **Blackwell G4 96GB**) | `8×8 = 64` eps | **457.5s** | 247.9s | 24.2s | 5.9s | 0.44s | 176.8s | 35.8 GB | **0.0%** |
| `v3` Steps 6–30 (**Blackwell G4 96GB**) | `74–76` eps | **564.7s** | **278.1s** | 25.0s | 8.2s | 0.44s | **250.3s** | **33.1 GB** | **0.0%** |
| `v3` Steps 1–5 (**A100-SXM4 80GB**) | `76` eps | 1,321.0s | 930.0s | 31.3s | 8.8s | 1.54s | 341.6s | 27.9 GB | **0.0%** |

- **Blackwell G4 vs A100-80GB on `Qwen3.5-9B` hybrid Gated DeltaNet**: G4 was **2.34× faster per RLVR step** (**3.34× faster generation**, `278.1s` vs `930.0s`) while costing `5.7%` fewer compute units per hour (`12.35` vs `13.10 CU/hr`).

---

## 8. Key Engineering Bugs Diagnosed & Solved (Interview Talking Points)

1. **Untrained Added-Vocabulary Special Tokens in LoRA**: Early experiments with Qwen2.5's `<tool_call>` tokens stalled because LoRA without embedding/lm_head adaptation cannot train added special tokens. Migrating to plain-ASCII `<think>`/`<action>` with startup assertion `assert_format_tokens_trained` resolved format adaptation cleanly.
2. **Gen-vs-Train `<think>` Context Drift**: Default HF chat templates strip prior `<think>` blocks during multi-turn formatting, silently breaking both vLLM prefix-cache continuity and GRPO importance ratios (`π_θ / π_old`). Built unified `format_chat_messages` + `assert_gen_train_equivalence` to guarantee bit-exact token alignment.
3. **vLLM Automatic Prefix Caching + Sleep-Mode Desync**: Calling `llm.sleep(level=1)` without resetting prefix caches caused stale KV block state on wake-up after LoRA updates; explicitly resetting prefix cache before sleep eliminated silent rollout corruption (`sleep_s = 0.44s`).
4. **Qwen3.5 Multimodal VLM Handling in Text-Only RLVR**: `Qwen/Qwen3.5-9B` ships as a `Qwen3_5ForConditionalGeneration` VLM with hybrid attention + Gated DeltaNet layers. Configured `limit_mm_per_prompt={"image": 0, "video": 0}`, regex-excluded all vision tower parameters from LoRA, and adapted both standard attention/MLP and linear-attention (`in_proj_qkv/z/b/a`, `out_proj`) layers.
5. **Diagnosing & Fixing KL-Driven Conservative `CLEAN` Collapse**: Tracking per-step verdict mixes (`early_BUG`, `forced_BUG`, `early_CLEAN`, `forced_CLEAN`, `TIMEOUT`) revealed why `v2 step_60` collapsed (`KL=0.097` → model learned to emit premature `CLEAN` on hard bugs). Fixing KL anchoring (`kl_beta=0.10`), adding cosine LR decay, and tuning BUG/CLEAN task ratios lifted `val` and locked `test` to `94.0%` BUG Pass@8 with only `2.0%` early `CLEAN` give-ups.
6. **Assistant-Only `lm_head` Logit Slicing**: Computing full-vocab (`~248k`) logits across `14k`-token multi-turn trajectories would OOM during `ppo_epochs=2` backward passes. Slicing hidden states to assistant tokens *before* `lm_head` kept peak VRAM at **`33.1–35.8 GB`** with `0%` truncation.

---

## 9. Tech Stack & Artifact Map

- **Tech Stack**: Python 3.12, PyTorch, vLLM V1 (prefix caching, sleep/wake, live LoRA), Hugging Face `transformers` + `PEFT`, FastAPI / `httpx` / `asyncio`, Docker (`arm64` cgroup/seccomp/network isolation), `pytest` (JUnit XML verification), SSH / Cloudflared reverse tunneling, Paired Bootstrap Statistics.
- **Key Code Modules**:
  - RLVR Trainer & Model Utils: [train/grpo_dapo.py](train/grpo_dapo.py), [train/model_utils.py](train/model_utils.py)
  - Multi-Turn Environment & Masking: [env/rollout.py](env/rollout.py), [env/protocol.py](env/protocol.py), [env/masking.py](env/masking.py)
  - Hardened Docker Sandbox & Dual-Commit Verifier: [mac_sandbox/server.py](mac_sandbox/server.py), [mac_sandbox/runner.py](mac_sandbox/runner.py), [mac_sandbox/task_store.py](mac_sandbox/task_store.py)
  - Evaluation, Bootstrap & Profiling: [eval/headroom_gate.py](eval/headroom_gate.py), [eval/compare_val.py](eval/compare_val.py), [eval/profile_prefix_cache.py](eval/profile_prefix_cache.py)
  - Guardrail & Red-Team Tests: [tests/test_reward_hacks.py](tests/test_reward_hacks.py), [tests/test_loss_mask.py](tests/test_loss_mask.py), [tests/test_training_logic.py](tests/test_training_logic.py)
- **Committed Experimental Artifacts**:
  - Locked `test` Results: [results/eval_test.json](results/eval_test.json)
  - Reward-Hack Audit: [results/reward_hack_audit.json](results/reward_hack_audit.json)
  - Re-Grade & Manual Audit of Verified Wins: [results/regrade_and_manual_audit.json](results/regrade_and_manual_audit.json), [eval/regrade_winners.py](eval/regrade_winners.py)
  - Systems Profile: [results/systems_profile.json](results/systems_profile.json)
  - Training & Val Curves: [results/training_curves.json](results/training_curves.json)
  - Pre-Registration & Leak Gate: [docs/PREREG.md](docs/PREREG.md), [results/metadata_leak_baseline.json](results/metadata_leak_baseline.json)
