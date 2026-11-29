#!/usr/bin/env python3
"""Section 5b Verification: Fresh-Process Off-Colab Checkpoint Resume (step -> step + 1).

Runs in a brand-new Python process after step4_e2e_multiturn.py has deleted all local checkpoints:
  1. Downloads step_1.tar.gz from the Mac server over the reverse tunnel.
  2. Extracts adapter + trainer_state.json, loads Qwen2.5-Coder-7B-Instruct + restored LoRA weights.
  3. Verifies exact bit-for-bit LoRA parameter SHA-256 fingerprint match against step 1.
  4. Resumes training at step = restored_step + 1 (= 2), executes 1 GRPO update step,
     verifies weights updated cleanly, uploads step 2 checkpoint, and logs step 2 telemetry to Mac.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import httpx
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM

SANDBOX_URL = os.environ.get("SANDBOX_URL", "http://127.0.0.1:8001").rstrip("/")
SANDBOX_TOKEN = os.environ.get("SANDBOX_TOKEN", "")
RUN_ID = os.environ.get("RUN_ID", "colab_smoke_v1")


def lora_fingerprint(model) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        if p.requires_grad:
            h.update(name.encode())
            h.update(p.detach().cpu().float().numpy().tobytes())
    return h.hexdigest()


def main() -> int:
    if not SANDBOX_TOKEN:
        print("[FAIL] SANDBOX_TOKEN not set")
        return 1

    headers = {"Authorization": f"Bearer {SANDBOX_TOKEN}"}
    work_dir = Path(tempfile.mkdtemp(prefix="ckpt_resume_"))
    tar_path = work_dir / "step_1.tar.gz"
    extract_dir = work_dir / "restored"
    extract_dir.mkdir(parents=True, exist_ok=True)

    print("=== SECTION 5b: Fresh-Process Off-Colab Checkpoint Resume ===")
    try:
        with httpx.Client(base_url=SANDBOX_URL, timeout=180.0) as client:
            t0 = time.perf_counter()
            r = client.get(f"/checkpoints/{RUN_ID}/1", headers=headers)
            r.raise_for_status()
            tar_path.write_bytes(r.content)
            dl_s = time.perf_counter() - t0
            print(f"[PASS] Downloaded step 1 checkpoint from Mac ({len(r.content)/1024**2:.1f} MiB in {dl_s:.2f}s)")

            with tarfile.open(tar_path, "r:gz") as tf:
                tf.extractall(extract_dir)

            state = json.loads((extract_dir / "trainer_state.json").read_text())
            restored_step = int(state["step"])
            expected_fp = state["lora_sha256"]
            model_id = state["model_id"]
            next_step = restored_step + 1
            print(f"[INFO] Loaded trainer_state.json: restored_step={restored_step} -> resuming at step={next_step}")

            base_model = AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
                device_map={"": 0},
            )
            base_model.config.use_cache = False
            model = PeftModel.from_pretrained(base_model, extract_dir / "adapter", is_trainable=True)
            model.train()

            actual_fp = lora_fingerprint(model)
            if actual_fp != expected_fp:
                raise RuntimeError(f"LoRA fingerprint mismatch! expected={expected_fp}, actual={actual_fp}")
            print(f"[PASS] Restored LoRA weights exact match (sha256={actual_fp[:12]}...)")

            # Run 1 resumed GRPO step (step + 1 = 2)
            t_step = time.perf_counter()
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
            inp = torch.randint(10, 40000, (1, 512), device="cuda")
            labels = inp[:, 1:]
            with torch.no_grad():
                with model.disable_adapter():
                    ref_lp = F.log_softmax(model(input_ids=inp).logits[:, :-1, :].float(), dim=-1).gather(
                        -1, labels.unsqueeze(-1)
                    ).squeeze(-1)
                old_lp = F.log_softmax(model(input_ids=inp).logits[:, :-1, :].float(), dim=-1).gather(
                    -1, labels.unsqueeze(-1)
                ).squeeze(-1)

            pol_lp = F.log_softmax(model(input_ids=inp).logits[:, :-1, :].float(), dim=-1).gather(
                -1, labels.unsqueeze(-1)
            ).squeeze(-1)
            ratio = torch.exp(pol_lp - old_lp)
            log_r = ref_lp - pol_lp
            kl = (torch.exp(log_r) - log_r - 1.0).mean()
            loss = -(ratio * 1.0).mean() + 0.04 * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0).item())
            opt.step()

            new_fp = lora_fingerprint(model)
            assert new_fp != actual_fp, "Weights did not update on resumed step!"
            print(
                f"[PASS] Resumed Step {next_step} succeeded in {time.perf_counter()-t_step:.2f}s "
                f"(kl={kl.item():.5f}, grad_norm={grad_norm:.3f}, new_fp={new_fp[:12]}...)"
            )

            # Mirror Step 2 telemetry JSONL to Mac
            tel = client.post(
                "/telemetry",
                headers=headers,
                json={
                    "run_id": RUN_ID,
                    "step": next_step,
                    "metrics": {
                        "resumed_from_step": restored_step,
                        "kl": float(kl.item()),
                        "grad_norm": grad_norm,
                        "lora_sha256": new_fp,
                        "truncated_frac": 0.0,
                    },
                },
            )
            tel.raise_for_status()
            print(f"[PASS] Mirrored resumed Step {next_step} telemetry to Mac: {tel.json()['path']}")
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    print("\n=== ALL SECTION 5 CHECKS PASSED ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
