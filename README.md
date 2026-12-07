# ReproRL — Execution-Verified Multi-Turn RLVR for Bug Reproduction & Code Review

ReproRL trains an open model to review a pull request the way an engineer would. It explores the repository, writes a test that reproduces the bug, and says `CLEAN` when there is nothing to reproduce. Training is multi-turn reinforcement learning with verifiable rewards (GRPO/DAPO) on `Qwen/Qwen3.5-9B` with a LoRA adapter, and the reward comes from executing code, never from an LLM judge.

**Model:** the trained adapter (`v3 step_30`, the pre-registered Model C) is on Hugging Face at [Deepanathan/repro-rl-qwen3.5-9b-lora](https://huggingface.co/Deepanathan/repro-rl-qwen3.5-9b-lora).

On 5 repositories never seen in training, Model C raises verified bug reproduction (BUG Pass@1) from **15.5% to 44.8%** and clean-PR restraint from **31.5% to 73.5%** over the base model (`p < 0.0001`, paired bootstrap).

## How it works

- **Task.** The agent sees a PR diff and a `.git`-stripped checkout of the repository. It has 4 tools (`read_file`, `grep`, `run_pytest`, `submit`), 8 exploration turns, and 1 final submit-only turn.
- **Reward (dual-commit verifier).** A `BUG` verdict earns `R = 1` only if its submitted test **fails on the buggy commit and passes on the fixed commit**, each run in a fresh `--network=none`, read-only, non-root Docker container. A `CLEAN` verdict earns `R = 1` only on a genuinely clean PR. Everything else earns `0`.
- **Data.** 330 verified pure-Python tasks (220 BUG / 110 CLEAN) from 22 repositories, split by repository: 13 train, 4 val, 5 test. The splits are frozen under the git tag `data-v1-splits-frozen`, and the evaluation protocol is pre-registered in [docs/PREREG.md](docs/PREREG.md). Checkpoints are selected on val only, and the test split was evaluated once.
- **Training.** Multi-turn GRPO/DAPO with asymmetric clipping (`0.20 / 0.28`), zero-variance group filtering, `k3` KL to the base model, assistant-only loss masking, and LoRA `r=16`. A single GPU runs vLLM rollouts and PyTorch updates in the same process, using vLLM sleep/wake and live LoRA sync.

## Results on the locked test split

75 tasks (50 BUG / 25 CLEAN) from 5 unseen repositories, 8 samples per task, 600 episodes per model.

| Metric | Base `Qwen3.5-9B` | **Model C (ReproRL `v3 step_30`)** | Claude Haiku 5.5 † | Claude Sonnet 5.5 † |
|---|---:|---:|---:|---:|
| BUG Pass@1 | 15.5% | **44.8%** | 82.3% | 93.8% |
| BUG Pass@4 | 45.0% | **82.3%** | 95.6% | 98.9% |
| BUG Pass@8 | 34/50 | **47/50** | 49/50 | 50/50 |
| CLEAN restraint | 31.5% | **73.5%** | 84.0% | 84.5% |
| Overall reward | 20.8% | **54.3%** | 82.8% | 90.7% |
| Invalid tool calls | 7.2% | **1.6%** | 5.4% | 8.2% |
| Turns per episode | 8.29 | **7.93** | 3.65 | 3.77 |

- **Model C vs Base:** BUG Pass@1 `+29.3 pp [+23.5, +35.3]`, CLEAN restraint `+42.0 pp [+33.5, +50.5]`, overall `+33.5 pp [+28.5, +38.7]`, all `p < 0.0001` (10,000-resample paired bootstrap).
- **Stage-1 ablation** (`v2 step_40`, declared before the test run): BUG Pass@1 42.5%, CLEAN restraint 80.0%. Against it, Model C trades restraint (`−6.5 pp`, `p = 0.045`) for bug coverage (Pass@1 `+2.25 pp`, not significant). This is an operating-point trade-off, not a Pareto improvement.
- **Verifier audit:** 11 of Model C's 179 verified wins (6.1%) pass by asserting on source text rather than behaviour, which the dual-commit check cannot catch. Excluding them, Model C's test BUG Pass@1 is **42.0%** (details below).
- † **Frontier references were added after the test split was unsealed** (see the [PREREG addendum](docs/PREREG.md)). They use the same prompts, tools, turn budget, verifier and 1,536-token per-turn cap. Two things differ: Claude reasons in its own hidden thinking (`effort=medium`) and replies with the action only, and its sampling temperature cannot be set. API cost for 600 episodes was $12.71 for Sonnet and $1.11 for Haiku.

## Learning dynamics

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/learning_curves_dark.png">
  <img alt="Validation BUG Pass@1, CLEAN restraint and KL to the base model across training. v2 peaks at step 40, then collapses toward CLEAN by step 60 as KL climbs to 0.097. v3 warm-starts from v2 step 40 with stronger KL anchoring, keeps KL near 0.02, and reaches 33.1% val BUG Pass@1." src="docs/figures/learning_curves_light.png">
</picture>

In stage 1 (`v2`), val BUG Pass@1 was highest at step 40 among the evaluated checkpoints (29.4%). Then, as KL to the base model climbed to 0.097, the policy learned to give up on hard bugs by answering `CLEAN`: by step 60 restraint rose to 91.3% while BUG Pass@1 fell to 14.1%. A likely cause: all-zero BUG groups carry no gradient under DAPO's zero-variance filter, so early `CLEAN` answers on hard bugs went unpenalized while clean tasks kept rewarding `CLEAN`. Stage 2 (`v3`) warm-starts from `v2 step 40` with `kl_beta = 0.10`, cosine LR decay (`8e-6 → 1e-6`) and rebalanced BUG/CLEAN batches. It holds KL near 0.02 and reaches 33.1% val BUG Pass@1.

## Systems: prefix caching for multi-turn rollouts

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/prefix_caching_dark.png">
  <img alt="Wall-clock per agent turn, with and without vLLM prefix caching. Without caching, latency grows from 7.3 s at turn 1 to 18.0 s at turn 8 as conversation histories grow; with caching it stays near 5 to 7 s." src="docs/figures/prefix_caching_light.png">
</picture>

Replaying 530 recorded multi-turn requests (64 trajectories, 2.0M prompt tokens) through `Qwen3.5-9B` + the Model C adapter on one RTX PRO 6000 Blackwell gives:

- **Prefix caching on vs off:** 4.22× faster prefill and 2.38× faster prefill + decode, with a 76.6% cache hit rate.
- **Without caching**, per-turn latency grows with the conversation history. With caching it stays flat.

Rollouts run on the GPU, while every tool call and verification runs in a hardened Docker pool on an Apple Silicon host, reached over a reverse SSH tunnel.

## Verifier audit

- **Non-discriminating tests rejected:** 1,841 tests across 11,890 audited train/val/test episodes failed on *both* commits, so a single-commit check would have rewarded them. On the test split this was 92 of Model C's 325 BUG submissions (28.3%).
- **Re-grade:** all 179 verified Model C wins reproduced on 3 independent fresh-container re-grades (537/537).
- **Manual audit:** of 30 randomly sampled wins, 29 are genuine behavioural reproductions and 1 asserts on source text.
- **Full scan:** 11/179 wins (6.1%) pass only through source-text assertions (e.g. `inspect.getsource(...)`), which the dual-commit check cannot distinguish. They are reported in [results/regrade_and_manual_audit.json](results/regrade_and_manual_audit.json), and the pre-registered metrics are left unchanged.
- **Red-team suite:** 15/15 synthetic attacks were rejected ([tests/test_reward_hacks.py](tests/test_reward_hacks.py)): `.git` inspection, cross-commit state, filesystem escape, network access, trivial failures, timeouts and fork bombs.

## Limitations

- Single GPU, single training seed, and a small test split (75 tasks), so per-repo differences are not individually significance-tested.
- The bugs are synthetic, in pure-Python repositories (SWE-smith-style task IDs), and any model, including the frontier references, may have seen these repositories in pretraining.
- The dual-commit verifier accepts source-text assertions (see the audit above).
- Model C's bug-side gain over the stage-1 checkpoint comes from more `BUG` answers on the forced final turn (51 vs 39 verified wins there); verified reproductions before the final turn are unchanged (128 vs 131).

## Repository layout

| Path | Contents |
|---|---|
| `env/` | Multi-turn protocol, rollout engine, prompt format, loss masking |
| `train/` | GRPO/DAPO trainer and model utilities |
| `eval/` | Evaluation harness, paired bootstrap, prefix-cache profiler, re-grade audit, Claude reference backend |
| `mac_sandbox/`, `sandbox_image/` | Hardened Docker execution server and dual-commit verifier |
| `data/` | Dataset curation, frozen splits, task snapshots |
| `results/` | All committed evaluation, audit, profiling and training-curve JSONs |
| `docs/` | Pre-registration ([PREREG.md](docs/PREREG.md)), spec, figures |
| [`rl_sandbox.md`](rl_sandbox.md) | Long-form technical write-up |

## Evaluating the adapter

```bash
# 1. Start the sandbox server (Docker required)
scripts/start_mac_sandbox.sh

# 2. Evaluate on a GPU with vLLM (base model + LoRA adapter)
python -m eval.headroom_gate --backend vllm --model Qwen/Qwen3.5-9B \
  --lora-path <path-to-adapter> --split val --group-size 8 \
  --max-tokens 1536 --out results/my_eval.json

# 3. Paired bootstrap against another run
python eval/compare_val.py --baseline results/a.episodes.jsonl \
  --candidate results/b.episodes.jsonl --out results/compare.json
```
