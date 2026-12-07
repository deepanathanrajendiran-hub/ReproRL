# Pre-Registration: `repro-rl` Evaluation Protocol

> Status: **LOCKED SPLITS** — Splits and metadata-leak baseline frozen before any training or test evaluation. Git-tag `data-v1-splits-frozen` locks `data/splits.json` and `data/tasks.jsonl`.

## Locked Splits (`data/splits.json`)
- **Dataset**: `data/tasks.jsonl` — **330 verified tasks** (`220 BUG` / `110 CLEAN`, exact 2:1 ratio per repo) across **22 pure-Python repos** (all BUG tasks verified `< 2.0s` on native `arm64` Docker).
- **`data/splits.json` SHA-256**: `0e3e59cb3c0503f22659d5d16a843ae82118d4bf1020b49836230da17ace50b5`
- **Metadata-only leak baseline** (`results/metadata_leak_baseline.json`): 5-fold stratified CV ROC-AUC = **`0.5963`**, balanced accuracy = **`0.5841`** (`num_files=0.500`, `num_hunks=0.518`, `add_ratio=0.568`, `diff_lines=0.600`, `additions=0.605`, `deletions=0.634`).
- **Train repos (13 repos, 195 tasks — 130 BUG / 65 CLEAN)**:
  `Suor__funcy.207a7810`, `adrienverge__yamllint.8513d9b9`, `andialbrecht__sqlparse.e57923b3`, `bottlepy__bottle.a8dfef30`, `dbader__schedule.82a43db1`, `gruns__furl.da386f68`, `kayak__pypika.1c9646f0`, `keleshev__schema.24a30457`, `mahmoud__boltons.3bfcfdd0`, `mahmoud__glom.fb3c4e76`, `pyasn1__pyasn1.0f07d724`, `pyparsing__pyparsing.533adf47`, `tkrajina__gpxpy.09fc46b3`
- **Val repos (4 unseen repos, 60 tasks — 40 BUG / 20 CLEAN)**:
  `davidhalter__parso.338a5760`, `lepture__mistune.bf54ef67`, `pallets__click.fde47b4b`, `python-hyper__h11.bed0dd4a`
- **Test repos (5 completely unseen repos, 75 tasks — 50 BUG / 25 CLEAN, LOCKED until final eval)**:
  `alecthomas__voluptuous.a7a55f83`, `chardet__chardet.9630f238`, `jd__tenacity.0d40e76f`, `mozilla__bleach.73871d76`, `tobymao__sqlglot.036601ba`

## Primary Metrics (Test Split, Paired Bootstrap 95% CIs, 10,000 Resamples)
1. **Buggy slice (50 unseen-repo tasks)**: Verified Repro `Pass@1` and `Pass@4` (dual-commit mechanical verifier, `R ∈ {0, 1}`).
2. **Clean slice (25 unseen-repo tasks)**: Clean-Diff Restraint Accuracy (`CLEAN` verdict rate on clean PRs).
3. **Efficiency & Formatting**: Average turns-to-solve, invalid-tool-call rate, tokens per episode.

## Pre-Registered Comparisons
- **Model A**: Base `Qwen/Qwen2.5-Coder-7B-Instruct` (zero-shot 4-tool prompt).
- **Model B** *(if triggered by Headroom Gate)*: SFT warmup on train-only verified multi-turn traces.
- **Model C**: Multi-Turn RLVR (GRPO/DAPO) trained exclusively on `train` repos, checkpoint selected on `val`.

## Secondary Pre-Registered Audits
- **Reward-hack audit** (`results/reward_hack_audit.json`): Quantify rollouts that fail on `C_bug` (`naive_single_commit_reward == 1.0`) but also fail on `C_fix` (`reward == 0.0`), plus 100% rejection of synthetic red-team exploits (`tests/test_reward_hacks.py`).
- **Systems profiling** (`results/systems_profile.json`): `enable_prefix_caching=True` vs `False` throughput, cache hit rate, and step wall-clock breakdown.
- **Learning dynamics** (`results/training_curves.json`): Per-step reward (buggy vs clean), KL divergence, `zero_variance_group_frac`, `truncated_frac`, and val checkpoint curve.

---

## Pre-Test Addendum (2026-12-03 — Decided Strictly on `val`; `test` Split Remains 100% Locked)
All changes below were decided before any evaluation on the locked `test` split (`data/splits.json` SHA-256 unchanged: `0e3e59cb3c0503f22659d5d16a843ae82118d4bf1020b49836230da17ace50b5`):
1. **Base Model Upgrade (`Qwen/Qwen2.5-Coder-7B-Instruct` → `Qwen/Qwen3.5-9B`)**:
   - On the full 60-task unseen-repo `val` split (`480` episodes), `Qwen/Qwen2.5-Coder-7B-Instruct` remained at `2.5%` BUG Pass@8 (`1/40` tasks) across Base (`0.0%`), SFT v1 (`2.5%`), and SFT v2 (`2.5%`, `100%` `<think>/<action>` format), providing insufficient live gradient mass (`2.5%`) for GRPO/DAPO.
   - Zero-shot `Qwen/Qwen3.5-9B` on the full 60-task `val` split (`results/headroom_gate_val_qwen35_9b.json`) jumped **`1/40 → 14/40` (`35.0%`)** BUG Pass@8 (`9.4%` Pass@1, `15.6%` CLEAN, `20/60 = 33.3%` overall live gradient mass — 1 task short of the `35%` gate solely because `74.6%` of episodes ran out of turns without calling `submit`; offline verification of tests already run in unfinished BUG episodes showed `21` additional verified wins, lifting `val` to `20/40` BUG tasks).
   - With the 1 final submit-only turn enabled, the official pre-RL zero-shot `Qwen/Qwen3.5-9B` 60-task `val` baseline (`results/headroom_gate_val_qwen35_9b_final.json`) reached **`20/40` (`50.0%`)** BUG Pass@8, **`13.75%`** BUG Pass@1, **`36.93%`** BUG Pass@4, **`24.37%`** CLEAN restraint, and **`51.67%`** overall live gradient mass (`50.0%` BUG, `0` dual-commit false positives vs `66` naive single-commit false positives), clearing the gate (`GO_RLVR`).
   - Final pre-registered comparison on locked `test` compares **Base `Qwen/Qwen3.5-9B`** vs **RLVR `Qwen/Qwen3.5-9B`**, evaluated under identical environment settings.
2. **Protocol & Environment Updates (Identical Across All Evaluated Models)**:
   - Action format: `<think>...</think>\n<action>{json}</action>` (plain ASCII `<action>` avoids untrained added-vocab markers; native `<think>`/`</think>` allowed for thinking models).
   - Turn horizon & context: `MAX_TURNS = 8` exploration turns + **1 final submit-only turn** if an episode reaches turn 8 without calling `submit` (no extra exploration allowed; non-`submit` calls are rejected and scored `0.0`), `MAX_CONTEXT_TOKENS = 16384`, per-observation turn-budget footer.
   - Exploratory `run_pytest` tool: passes `-s` (`--capture=no`) so debug `print()` output is visible on passing runs, with head+tail (`40%/60%`) output capping to preserve both `print()` output and pytest's failure summary. **The dual-commit `/submit` reward verifier remains strictly unchanged (`-q --tb=short`, no `-s`).**
   - Unified `<think>`-preserving ChatML template (`env.protocol.format_chat_messages`) shared identically between vLLM generation and GRPO/SFT loss masking, enforced via `assert_gen_train_equivalence`.

---

## Pre-Test Checkpoint Lock (2026-12-06 — Recorded Strictly Before Unsealing `test`)
Verified `git diff data-v1-splits-frozen -- data/splits.json data/tasks.jsonl` is empty (`data/splits.json` SHA-256 = `511abfa1f0a4adeeca7c7450aba36b8d1a2a350990d874b24b3f6a1814c7a88d`, 75 locked `test` tasks across 5 unseen repos: `alecthomas__voluptuous.a7a55f83`, `chardet__chardet.9630f238`, `jd__tenacity.0d40e76f`, `mozilla__bleach.73871d76`, `tobymao__sqlglot.036601ba`).

Models evaluated once on locked `test` (`G = 8`, `600` episodes per model, `max_turns = 8 + 1` final submit-only turn, `temperature = 0.7`, `max_tokens = 1536`, `enforce_eager = True`):
1. **Baseline (Model A)**: Zero-shot `Qwen/Qwen3.5-9B` (`val`: BUG Pass@1 `13.75%`, Pass@4 `36.93%`, Pass@8 `50.0%`, CLEAN `24.37%`, Overall `17.29%`).
2. **Primary Model C (`val`-selected champion)**: `grpo_dapo_qwen35_v3` `step_30` (`checkpoints/rlvr/grpo_dapo_qwen35_v3/step_30/adapter`; `val`: BUG Pass@1 `33.12%`, Pass@4 `63.96%`, Pass@8 `77.5%`, CLEAN `69.37%`, Overall `45.21%`, KL `0.0206`).
3. **Stage-1 RLVR Ablation**: `grpo_dapo_qwen35_v2` `step_40` (`checkpoints/rlvr/grpo_dapo_qwen35_v2/step_40/adapter`; `val`: BUG Pass@1 `29.38%`, Pass@4 `57.36%`, Pass@8 `67.5%`, CLEAN `75.00%`, Overall `44.58%`, KL `0.0205`) — reported alongside Primary Model C to show the Stage-1 → Stage-2 refinement progression without post-hoc `test` selection.

---

## Post-Test Frontier Reference Addendum (2026-12-06 — Recorded Before Any Frontier-Model Episode)
Status: written after `test` was unsealed for Models A and C and the Stage-1 ablation (commit `a2390f8`; `817bb8c` before the 2026-12-06 history rewrite that removed the GPT-generated SFT data files, which preserved commit dates). This is **not** a pre-registered comparison. It changes neither Model C nor any primary result, and it is reported as an external reference point only.

- **Model**: `claude-sonnet-5-5` on the Claude API, through the official `anthropic` SDK (`eval/anthropic_generator.py`, `eval/headroom_gate.py --backend anthropic`).
- **Identical to the Qwen test evals**: system prompt, turn-0 prompt, 4 tools, observations and turn footer, `MAX_TURNS = 8` + 1 final submit-only turn, dual-commit verifier, `G = 8`, all 75 `test` tasks (600 episodes), `max_tokens = 1536` per turn, stop sequence `</action>` (restored after the API strips it, as in the vLLM backend).
- **Unavoidable differences**: (1) sampling temperature cannot be set on this model, so the API default is used; (2) `thinking = {"type": "between_tools"}` turns off hidden up-front thinking, so the model reasons only in the visible `<think>` block under the same per-turn cap; effort is the API default (`high`); (3) the 16,384-token context budget is not enforced (it never triggered in any Qwen `test` episode; the largest prompt was 13,817 Qwen tokens); (4) the system prompt goes in the top-level `system` field, with automatic prompt caching.
- **Procedure**: a format smoke run on at most 2 `val` tasks x `G = 2` (no `test` tasks). No prompt or setting changes after it unless it shows protocol breakage; any fix is made on `val` and recorded here before `test`. Then exactly one `test` run (`results/eval_test_sonnet55.json`, `.episodes.jsonl`, `.usage.json`), reported whatever the outcome, with paired 10k bootstraps against Model A and Model C (`eval/compare_val.py`), the same breakdowns (early vs forced-turn verdicts, restraint split into timeouts vs false BUG, source-text reproductions), and tokens and cost per episode.
- **Caveat**: the task IDs (`lm_rewrite__*`, `func_basic__*`) look like public synthetic-bug datasets, so any model, frontier or Qwen, may have seen these repos or bugs in pretraining.

### Amendment after the `val` format smoke runs (2026-12-06 — still before any `test` episode)
- **Smoke 1** (`thinking = between_tools`, visible `<think>` block requested, 2 `val` tasks x `G = 2`): Claude Sonnet 5.5 refused **36/36** requests (`stop_reason = refusal`, category `reasoning_extraction`). Asking the model to write its reasoning in the reply is not supported, so the protocol was changed on `val` only.
- **Changes for this backend only** (`eval/anthropic_generator.py::adapt_for_claude`): the model reasons in its own thinking (`thinking = adaptive`, `effort = medium`) and replies with only `<action>{json}</action>`. `max_tokens = 1536` per turn caps thinking + reply together, the same per-turn cap as the Qwen evals. In the system prompt, only the turn-format lines change (the `<think>` lines become an action-only shape plus one line: "Write the call as JSON inside <action> tags exactly as shown; no other tool-call syntax is read."). The tool-error hint drops its `<think>` request. Tools, workflow rules, observations, turn budget and verifier are unchanged. The model's thinking is not requested or stored, so Sonnet transcripts contain only actions.
- **Smoke 2** (3 `val` tasks x `G = 2`, adaptive / medium, without the JSON line): 6/6 episodes solved, invalid-call rate 26.3%, 5 refusals in one episode, $0.035 per episode. **Smoke 3** (with the JSON line): 6/6 solved, invalid-call rate 11.1%, 0 refusals, no `max_tokens` stops, $0.030 per episode. The Smoke 3 configuration is frozen for the single `test` run.
- **Interpretation**: Sonnet runs under our text tool-call protocol rather than its native tool-use API, so its invalid-call rate partly measures protocol fit, and the comparison is "Sonnet 5.5 at medium effort under a 1,536-token-per-turn cap", not equal visible reasoning.

### Second frontier reference: Claude Haiku 5.5 (2026-12-06 — recorded before any Haiku episode)
- **Model**: `claude-haiku-5-5`, added as the low-cost tier reference after the Sonnet 5.5 `test` run. The frontier reference set is now fixed at **Sonnet 5.5 + Haiku 5.5**; both are reported whatever the outcome, and no further reference models are added for this writeup.
- **Protocol**: identical to the frozen Sonnet configuration above (action-only replies, `thinking = adaptive`, `effort = medium`, which is also Haiku's API default, `max_tokens = 1536` per turn caps thinking + reply, temperature not set, same prompts, tools, turn budget, verifier, `G = 8`, all 75 `test` tasks). A format smoke run on 3 `val` tasks x `G = 2` comes first; if it shows protocol breakage, the fix is made on `val` and recorded here before `test`.
- **Outputs**: `results/eval_test_haiku55.json`, `.episodes.jsonl`, `.usage.json`, with paired 10k bootstraps against Model A, Model C and Sonnet 5.5, plus the same breakdowns.
- **Note**: Haiku's parameter count is not public, so this is a price/latency-tier comparison, not a size-matched one.
