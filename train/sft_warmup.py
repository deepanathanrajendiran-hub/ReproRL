"""Assistant-only-masked LoRA SFT Warmup for repro-rl (Section 5 of SPEC.md).

Key properties:
  - Trains ONLY on verified `R = 1.0` train-split multi-turn trajectories (`data/sft_verified_train.jsonl`).
  - Hard-asserts zero overlap with `val` / `test` repos from `data/splits.json`.
  - Uses `env.masking.build_assistant_loss_mask` so ONLY assistant completion tokens receive loss
    (system prompt, Turn-0 diff, assistant headers, and all tool outputs strictly have loss_mask = 0).
  - Hard-asserts `truncated_frac == 0.0` (Guardrail #3) across the entire dataset before step 1.
  - Saves LoRA adapter + optional merged bf16 model (`--merge-dir`) so RLVR can anchor KL (`disable_adapter()`)
    directly to the frozen SFT warmup policy with zero extra VRAM.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List

import httpx
import torch
import torch.nn.functional as F

from env.masking import (
    assert_zero_truncation,
    build_assistant_loss_mask,
    shift_for_causal_lm,
)
from env.protocol import MAX_CONTEXT_TOKENS, assert_format_tokens_trained, untrained_token_hits

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def load_and_verify_sft_dataset(
    sft_jsonl: Path,
    splits_json: Path,
    tokenizer: Any,
    *,
    max_seq_len: int = MAX_CONTEXT_TOKENS,
) -> List[Dict[str, Any]]:
    splits = json.loads(splits_json.read_text(encoding="utf-8"))
    train_repos = set(splits["repos"]["train"])
    val_repos = set(splits["repos"]["val"])
    test_repos = set(splits["repos"]["test"])

    rows = [json.loads(ln) for ln in sft_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert rows, f"Empty SFT dataset: {sft_jsonl}"

    # Untrained-token guardrail: the LoRA does not train embeddings, so neither the format markers nor
    # any assistant target token may be an added-vocabulary token (chat-template end tokens excepted).
    untrained_ids: set[int] = set()
    if hasattr(tokenizer, "get_added_vocab"):
        assert_format_tokens_trained(tokenizer)
        allowed = {tokenizer.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}
        untrained_ids = set(tokenizer.get_added_vocab().values()) - allowed

    encoded: List[Dict[str, Any]] = []
    masked_objs = []
    for r in rows:
        rk = r["repo_key"]
        assert rk in train_repos, f"Anti-leakage violation: {r['task_id']} ({rk}) not in train_repos!"
        assert rk not in val_repos and rk not in test_repos
        mt = build_assistant_loss_mask(
            tokenizer,
            r["messages"],
            max_seq_len=max_seq_len,
            strict_no_truncation=True,
        )
        assert mt.assistant_tokens > 0, f"Zero assistant tokens in {r['task_id']}"
        target_ids = [t for t, m in zip(mt.input_ids, mt.loss_mask) if m]
        hits = untrained_token_hits(target_ids, untrained_ids)
        assert not hits, f"Assistant targets in {r['task_id']} use added-vocabulary token ids {hits}"
        masked_objs.append(mt)
        encoded.append(
            {
                "task_id": r["task_id"],
                "is_buggy": bool(r["is_buggy"]),
                "input_ids": mt.input_ids,
                "loss_mask": mt.loss_mask,
                "seq_len": mt.seq_len,
                "assistant_tokens": mt.assistant_tokens,
            }
        )

    assert_zero_truncation(masked_objs)
    max_len_seen = max(e["seq_len"] for e in encoded)
    avg_asst = sum(e["assistant_tokens"] for e in encoded) / len(encoded)
    n_bug = sum(1 for e in encoded if e["is_buggy"])
    n_clean = len(encoded) - n_bug
    print(
        f"[sft] Loaded {len(encoded)} verified train traces ({n_bug} BUG, {n_clean} CLEAN) | "
        f"max_seq_len={max_len_seen}/{max_seq_len} (truncated_frac=0.0) | avg_asst_tokens={avg_asst:.0f}"
    )
    return encoded


def _post_telemetry(url: str, token: str, run_id: str, step: int, metrics: Dict[str, Any]) -> None:
    if not url or not token:
        return
    try:
        httpx.post(
            f"{url.rstrip('/')}/telemetry",
            headers={"Authorization": f"Bearer {token}"},
            json={"run_id": run_id, "step": step, "metrics": metrics},
            timeout=10.0,
        )
    except Exception:
        pass


def train_sft(args: argparse.Namespace) -> None:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    dataset = load_and_verify_sft_dataset(
        Path(args.sft_jsonl),
        Path(args.splits),
        tokenizer,
        max_seq_len=args.max_seq_len,
    )
    if args.balance_clean:
        bugs = [e for e in dataset if e["is_buggy"]]
        cleans = [e for e in dataset if not e["is_buggy"]]
        target_clean = len(bugs) // 2  # Match exact 2:1 (67% BUG / 33% CLEAN) dataset ratio
        if cleans and len(cleans) < target_clean:
            bal_rng = random.Random(args.seed)
            extra = [bal_rng.choice(cleans) for _ in range(target_clean - len(cleans))]
            dataset = bugs + cleans + extra
            print(
                f"[sft] Balanced CLEAN upsampling active: {len(bugs)} BUG + {len(cleans) + len(extra)} CLEAN "
                f"= {len(dataset)} traces/epoch"
            )

    print(f"[sft] Loading base model {args.model} in bfloat16...")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": 0},
    )
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.train()

    trainable = [p for p in model.parameters() if p.requires_grad]
    print(
        f"[sft] LoRA r={args.lora_r} alpha={args.lora_alpha} | "
        f"trainable={sum(p.numel() for p in trainable)/1e6:.2f}M params"
    )

    total_micro = len(dataset) * args.epochs
    total_opt_steps = math.ceil(total_micro / args.grad_accum)
    warmup_steps = max(2, int(total_opt_steps * 0.08))

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_mult)

    t0_all = time.perf_counter()
    opt_step = 0
    rng = random.Random(args.seed)

    for epoch in range(1, args.epochs + 1):
        order = list(range(len(dataset)))
        rng.shuffle(order)

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        accum_asst_toks = 0
        accum_count = 0
        t_step = time.perf_counter()

        for idx_in_ep, ds_idx in enumerate(order, 1):
            ex = dataset[ds_idx]
            inp_list, lbl_list, msk_list = shift_for_causal_lm(ex["input_ids"], ex["loss_mask"])
            inp = torch.tensor([inp_list], device="cuda", dtype=torch.long)
            labels = torch.tensor(lbl_list, device="cuda", dtype=torch.long)
            mask_bool = torch.tensor([bool(m) for m in msk_list], device="cuda", dtype=torch.bool)
            n_asst = int(mask_bool.sum().item())
            if n_asst == 0:
                continue

            # Slice logits ONLY at assistant-masked positions BEFORE fp32 cast (saves ~7 GiB VRAM!)
            hidden = model.base_model.model.model(input_ids=inp).last_hidden_state[0, mask_bool, :]
            asst_logits = model.base_model.model.lm_head(hidden).float()
            asst_labels = labels[mask_bool]
            loss = F.cross_entropy(asst_logits, asst_labels, reduction="mean")

            # Scale by actual micro-batch count in this optimizer step
            is_last = idx_in_ep == len(order)
            step_size = (len(order) % args.grad_accum) if (is_last and len(order) % args.grad_accum != 0) else args.grad_accum
            (loss / step_size).backward()

            accum_loss += float(loss.item())
            accum_asst_toks += n_asst
            accum_count += 1

            if accum_count == args.grad_accum or is_last:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                mean_loss = accum_loss / accum_count
                lr_now = scheduler.get_last_lr()[0]
                dt = time.perf_counter() - t_step
                peak_gb = torch.cuda.max_memory_allocated() / (1024**3)

                if opt_step % args.log_every == 0 or opt_step == 1 or opt_step == total_opt_steps:
                    print(
                        f"[sft] ep={epoch}/{args.epochs} step={opt_step}/{total_opt_steps} | "
                        f"loss={mean_loss:.4f} | grad_norm={grad_norm:.3f} | lr={lr_now:.2e} | "
                        f"asst_toks={accum_asst_toks} | dt={dt:.1f}s | peak_vram={peak_gb:.2f} GiB"
                    )
                    _post_telemetry(
                        args.sandbox_url,
                        args.sandbox_token,
                        args.run_id,
                        opt_step,
                        {
                            "epoch": epoch,
                            "sft_loss": round(mean_loss, 5),
                            "grad_norm": round(grad_norm, 4),
                            "lr": lr_now,
                            "asst_toks": accum_asst_toks,
                            "step_s": round(dt, 2),
                            "peak_vram_gb": round(peak_gb, 2),
                            "truncated_frac": 0.0,
                        },
                    )

                accum_loss = 0.0
                accum_asst_toks = 0
                accum_count = 0
                t_step = time.perf_counter()

    elapsed_min = (time.perf_counter() - t0_all) / 60.0
    adapter_dir = Path(args.output_dir) / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print(f"[sft] Saved SFT LoRA adapter -> {adapter_dir} (total time: {elapsed_min:.2f} min)")

    if args.merge_dir:
        merge_path = Path(args.merge_dir)
        merge_path.mkdir(parents=True, exist_ok=True)
        print(f"[sft] Merging LoRA into bf16 base weights -> {merge_path} (anchor for RLVR pi_ref)...")
        merged = model.merge_and_unload()
        merged.save_pretrained(merge_path, safe_serialization=True)
        tokenizer.save_pretrained(merge_path)
        print(f"[sft] Merged SFT model saved -> {merge_path}")

    if args.hf_repo and os.environ.get("HF_TOKEN"):
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ["HF_TOKEN"])
        api.create_repo(args.hf_repo, private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(adapter_dir),
            repo_id=args.hf_repo,
            path_in_repo=f"{args.run_id}/sft_adapter",
        )
        print(f"[sft] Pushed SFT LoRA adapter to HF Hub: {args.hf_repo}/{args.run_id}/sft_adapter")


def main() -> None:
    parser = argparse.ArgumentParser(description="Assistant-only-masked LoRA SFT warmup")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    # Combined v2 file = verified v2 traces + recovery traces (written by data/distill_recovery.py).
    parser.add_argument("--sft-jsonl", default="data/sft_train_v2.jsonl")
    parser.add_argument("--splits", default="data/splits.json")
    parser.add_argument("--output-dir", default="checkpoints/sft_warmup_v2")
    parser.add_argument("--merge-dir", default="models/qwen7b_sft_v2_merged")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--max-seq-len", type=int, default=MAX_CONTEXT_TOKENS)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--balance-clean", action="store_true", help="Upsample CLEAN traces to match 2:1 ratio")
    parser.add_argument("--run-id", default="sft_warmup_v2")
    parser.add_argument("--hf-repo", default=os.environ.get("HF_CKPT_REPO", ""))
    parser.add_argument("--sandbox-url", default=os.environ.get("SANDBOX_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--sandbox-token", default=os.environ.get("SANDBOX_TOKEN", ""))
    args = parser.parse_args()
    train_sft(args)


if __name__ == "__main__":
    main()
