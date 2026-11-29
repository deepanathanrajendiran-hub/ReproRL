#!/usr/bin/env python3
"""Run inside Colab over SSH (inside tmux) to verify Checklist Sections 1 & 2.

Zero extra pip packages required (uses Python stdlib + preinstalled PyTorch).

Usage:
  SANDBOX_TOKEN=<token_from_mac> python3 step1_2_verify.py
  # Optional overrides:
  # SANDBOX_URL=http://127.0.0.1:8000 TEST_CONCURRENCY=16 python3 step1_2_verify.py
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

SANDBOX_URL = os.environ.get("SANDBOX_URL", "http://127.0.0.1:8000").rstrip("/")
SANDBOX_TOKEN = os.environ.get("SANDBOX_TOKEN", "")
CONCURRENCY = int(os.environ.get("TEST_CONCURRENCY", "16"))

results_summary: list[tuple[str, str, str]] = []


def record(section: str, status: str, detail: str) -> None:
    results_summary.append((section, status, detail))
    print(f"[{status:4s}] {section}: {detail}")


def http_json(
    method: str,
    path: str,
    payload: dict | None = None,
    token: str | None = SANDBOX_TOKEN,
    timeout: float = 30.0,
) -> tuple[int, dict | str, float]:
    url = f"{SANDBOX_URL}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            dt_ms = (time.perf_counter() - t0) * 1000.0
            try:
                return resp.status, json.loads(raw), dt_ms
            except json.JSONDecodeError:
                return resp.status, raw, dt_ms
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        dt_ms = (time.perf_counter() - t0) * 1000.0
        try:
            return e.code, json.loads(raw), dt_ms
        except json.JSONDecodeError:
            return e.code, raw, dt_ms


def check_section_1() -> None:
    print("\n=== SECTION 1: SSH & Colab GPU Runtime Basics ===")

    # 1.1 GPU + CUDA + Disk
    try:
        gpu_out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()
        disk = shutil.disk_usage("/")
        free_gb = disk.free / (1024**3)
        total_gb = disk.total / (1024**3)
        shm = shutil.disk_usage("/dev/shm") if os.path.exists("/dev/shm") else None
        shm_gb = (shm.total / (1024**3)) if shm else 0.0
        status = "PASS" if free_gb >= 40.0 else "WARN"
        record(
            "1.1 GPU & Disk",
            status,
            f"GPU=[{gpu_out}] | Disk free={free_gb:.1f}/{total_gb:.1f} GB (need >=40GB) | /dev/shm={shm_gb:.1f} GB",
        )
    except Exception as e:
        record("1.1 GPU & Disk", "FAIL", f"nvidia-smi/disk check failed: {e}")

    # 1.2 tmux session check
    in_tmux = bool(os.environ.get("TMUX"))
    has_tmux = shutil.which("tmux") is not None
    if in_tmux:
        record("1.2 tmux Active", "PASS", f"Running inside tmux ($TMUX={os.environ.get('TMUX')})")
    elif has_tmux:
        record(
            "1.2 tmux Active",
            "WARN",
            "tmux is installed, but you are NOT inside a tmux session yet (run: tmux new -s check)",
        )
    else:
        record("1.2 tmux Active", "FAIL", "tmux is not installed")

    # 1.3 PyTorch + bf16 sanity
    try:
        import torch

        cuda_ok = torch.cuda.is_available()
        bf16_ok = torch.cuda.is_bf16_supported() if cuda_ok else False
        detail = f"torch={torch.__version__}, cuda={torch.version.cuda}, is_available={cuda_ok}, bf16={bf16_ok}"
        if cuda_ok and bf16_ok:
            x = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
            y = (x @ x).sum().item()
            record("1.3 PyTorch + bf16", "PASS", f"{detail}, bf16_matmul_ok (sum={y:.1f})")
        else:
            record("1.3 PyTorch + bf16", "FAIL", detail)
    except Exception as e:
        record("1.3 PyTorch + bf16", "FAIL", f"PyTorch check failed: {e}")


def check_section_2() -> None:
    print(f"\n=== SECTION 2: Reverse Tunnel ({SANDBOX_URL}) -> Mac Docker Sandbox ===")
    if not SANDBOX_TOKEN:
        record("2.0 Token", "FAIL", "SANDBOX_TOKEN env var not set. Pass SANDBOX_TOKEN=<token>.")
        return

    # 2.1 Reverse port forward + bearer auth + /health latency
    try:
        code_noauth, _, _ = http_json("GET", "/health", token=None, timeout=10.0)
        code_bad, _, _ = http_json("GET", "/health", token="invalid-token", timeout=10.0)
        if code_noauth != 401 or code_bad != 403:
            record("2.1a Bearer Auth", "FAIL", f"Expected 401/403, got {code_noauth}/{code_bad}")
        else:
            record("2.1a Bearer Auth", "PASS", "Rejects missing (401) and bad (403) tokens")

        # Warmup + 5 pings
        http_json("GET", "/health", timeout=10.0)
        lats = []
        for _ in range(5):
            code, body, dt_ms = http_json("GET", "/health", timeout=10.0)
            if code != 200:
                raise RuntimeError(f"/health returned HTTP {code}: {body}")
            lats.append(dt_ms)
        avg_ms = sum(lats) / len(lats)
        status = "PASS" if avg_ms < 150.0 else "WARN"
        record(
            "2.1b Tunnel /health Latency",
            status,
            f"avg={avg_ms:.1f}ms, min={min(lats):.1f}ms, max={max(lats):.1f}ms (target <150ms)",
        )
    except Exception as e:
        record(
            "2.1 Reverse Tunnel",
            "FAIL",
            f"Cannot reach {SANDBOX_URL}/health ({e}). Check ssh -R 8000:localhost:8000 and Mac server.",
        )
        return

    # 2.2 Docker execution through tunnel (< 2s, --network=none, read-only)
    try:
        code, body, rtt_ms = http_json(
            "POST",
            "/run_pytest",
            payload={
                "repo_files": {"sut.py": "def mul(a, b):\n    return a * b\n"},
                "test_code": (
                    "import socket, pytest\n"
                    "from sut import mul\n\n"
                    "def test_mul():\n    assert mul(6, 7) == 42\n\n"
                    "def test_no_network():\n"
                    "    s = socket.socket()\n    s.settimeout(1.0)\n"
                    "    with pytest.raises(OSError):\n        s.connect(('1.1.1.1', 80))\n\n"
                    "def test_readonly():\n"
                    "    with pytest.raises(OSError):\n"
                    "        open('/workspace/pwn.txt', 'w').write('x')\n"
                ),
                "timeout_s": 10.0,
            },
        )
        if code == 200 and isinstance(body, dict) and body.get("exit_code") == 0:
            status = "PASS" if rtt_ms < 2000.0 else "WARN"
            record(
                "2.2 Docker /run_pytest",
                status,
                f"exit=0, total_rtt={rtt_ms:.0f}ms, mac_docker={body['elapsed_ms']:.0f}ms (target <2000ms), isolation=OK",
            )
        else:
            record("2.2 Docker /run_pytest", "FAIL", f"HTTP {code}: {body}")
    except Exception as e:
        record("2.2 Docker /run_pytest", "FAIL", str(e))

    # 2.3 Concurrency & cleanup stress test (14 fast + 2 hanging timeout)
    print(f"[INFO] Firing {CONCURRENCY} simultaneous requests through tunnel ({CONCURRENCY - 2} fast + 2 hangs)...")
    t0 = time.perf_counter()

    def _worker(i: int):
        if i < 2:
            payload = {
                "test_code": "import time\ndef test_hang():\n    time.sleep(30)\n",
                "timeout_s": 2.0,
            }
            kind = "hang"
        else:
            payload = {
                "test_code": f"def test_case_{i}():\n    assert ({i} + 1) * 2 == {(i + 1) * 2}\n",
                "timeout_s": 10.0,
            }
            kind = "fast"
        code, body, rtt_ms = http_json("POST", "/run_pytest", payload=payload, timeout=30.0)
        return i, kind, code, body, rtt_ms

    errors = []
    fast_ok = 0
    hang_ok = 0
    fast_rtts = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        futs = [pool.submit(_worker, i) for i in range(CONCURRENCY)]
        for fut in concurrent.futures.as_completed(futs):
            try:
                idx, kind, code, body, rtt_ms = fut.result()
                if code != 200 or not isinstance(body, dict):
                    errors.append(f"req {idx} HTTP {code}: {body}")
                elif kind == "fast":
                    if body.get("exit_code") == 0 and not body.get("timed_out"):
                        fast_ok += 1
                        fast_rtts.append(rtt_ms)
                    else:
                        errors.append(f"fast {idx} bad result: {body}")
                else:
                    if body.get("timed_out") and body.get("exit_code") == 124:
                        hang_ok += 1
                    else:
                        errors.append(f"hang {idx} did not time out: {body}")
            except Exception as e:
                errors.append(repr(e))

    burst_s = time.perf_counter() - t0
    time.sleep(0.5)

    try:
        c_code, c_body, _ = http_json("GET", "/containers", timeout=10.0)
        leaked = c_body.get("count", -1) if (c_code == 200 and isinstance(c_body, dict)) else -1
    except Exception as e:
        leaked = -1
        errors.append(f"/containers check failed: {e}")

    if not errors and fast_ok == CONCURRENCY - 2 and hang_ok == 2 and leaked == 0:
        fast_rtts.sort()
        p50 = fast_rtts[len(fast_rtts) // 2]
        pmax = fast_rtts[-1]
        record(
            "2.3 Concurrency & Cleanup",
            "PASS",
            f"{CONCURRENCY} reqs in {burst_s:.2f}s | fast={fast_ok}/{CONCURRENCY - 2} "
            f"(p50={p50:.0f}ms, max={pmax:.0f}ms) | hangs_killed={hang_ok}/2 | leaked_containers={leaked}",
        )
    else:
        record(
            "2.3 Concurrency & Cleanup",
            "FAIL",
            f"fast={fast_ok}/{CONCURRENCY - 2}, hangs={hang_ok}/2, leaked={leaked}, errors={errors[:3]}",
        )


def main() -> int:
    check_section_1()
    check_section_2()

    print("\n================ SUMMARY ================")
    fails = [r for r in results_summary if r[1] == "FAIL"]
    warns = [r for r in results_summary if r[1] == "WARN"]
    for sec, status, detail in results_summary:
        print(f"  [{status:4s}] {sec}: {detail}")
    print(f"Result: {len(results_summary) - len(fails) - len(warns)} PASS, {len(warns)} WARN, {len(fails)} FAIL")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
