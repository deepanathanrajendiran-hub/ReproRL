# Pre-Registration: `repro-rl` Evaluation Protocol

> Status: **DRAFT** — Freeze metrics, splits (`data/splits.json`), and git-tag before running final `test` evaluation.

## Locked Splits
- `data/splits.json` SHA-256: `<TO_BE_FILLED_BEFORE_TRAINING>`
- Train repos: `<TBD>`
- Val repos (unseen): `<TBD>`
- Test repos (unseen, locked until final eval): `<TBD>`

## Primary Metrics (Test Split, Paired Bootstrap 95% CIs, 10,000 Resamples)
1. **Buggy slice**: Verified Repro `Pass@1` and `Pass@4` (dual-commit mechanical verifier, `R ∈ {0, 1}`).
2. **Clean slice**: Clean-Diff Restraint Accuracy (`CLEAN` verdict rate on clean PRs).
3. **Efficiency & Formatting**: Average turns-to-solve, invalid-tool-call rate, tokens per episode.

## Pre-Registered Comparisons
- **Model A**: Base `Qwen/Qwen2.5-Coder-7B-Instruct` (zero-shot 4-tool prompt).
- **Model B** *(if triggered by Headroom Gate)*: SFT warmup on train-only verified multi-turn traces.
- **Model C**: Multi-Turn RLVR (GRPO/DAPO) trained exclusively on `train` repos, checkpoint selected on `val`.

## Secondary Pre-Registered Audits
- **Metadata-only leak baseline**: Logistic regression / GBDT on `(diff_lines, files_changed, additions, deletions)` must show near-chance AUC on `BUG` vs `CLEAN`.
- **Reward-hack audit**: Quantify rollouts that fail on `C_bug` (would score `1.0` under naive single-commit verifier) but also fail on `C_fix` (`0.0` under dual-commit verifier), plus 100% rejection of synthetic red-team exploits.
- **Systems profiling**: `enable_prefix_caching=True` vs `False` throughput, cache hit rate, and step latency breakdown.
