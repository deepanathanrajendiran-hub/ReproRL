"""Local verification test for the Mac Docker Sandbox API (before testing through Colab SSH).

Verifies:
  1. Bearer auth enforcement (401/403 on missing/bad token, 200 on good token)
  2. /health latency (< 150ms)
  3. /run_pytest pass, fail, read-only repo mount, and --network=none isolation (< 2s)
  4. Hard timeout enforcement on hanging test + 0 leaked containers
  5. 16-way concurrent burst (14 fast + 2 hanging timeout) + 0 leaked containers
"""

from __future__ import annotations

import asyncio
import os
import sys
import time

import httpx

BASE_URL = os.environ.get("SANDBOX_URL", "http://127.0.0.1:8000")
TOKEN = os.environ.get("SANDBOX_TOKEN", "")
CONCURRENCY = int(os.environ.get("TEST_CONCURRENCY", "16"))


def _headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {TOKEN}"}


async def run_checks() -> int:
    if not TOKEN:
        print("[FAIL] SANDBOX_TOKEN env var is not set.")
        return 1

    failures: list[str] = []
    limits = httpx.Limits(max_connections=32, max_keepalive_connections=32)
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=30.0, limits=limits) as client:
        # 1. Auth check
        r_noauth = await client.get("/health")
        r_bad = await client.get("/health", headers={"Authorization": "Bearer wrong-token"})
        if r_noauth.status_code != 401 or r_bad.status_code != 403:
            failures.append(f"Auth check failed: noauth={r_noauth.status_code}, bad={r_bad.status_code}")
        else:
            print("[PASS] Bearer auth rejects missing (401) and invalid (403) tokens")

        # 2. Health latency (average of 5 pings after warmup)
        await client.get("/health", headers=_headers())
        latencies = []
        for _ in range(5):
            t0 = time.perf_counter()
            r = await client.get("/health", headers=_headers())
            dt = (time.perf_counter() - t0) * 1000.0
            assert r.status_code == 200, f"/health returned {r.status_code}: {r.text}"
            latencies.append(dt)
        avg_ms = sum(latencies) / len(latencies)
        status = "PASS" if avg_ms < 150.0 else "FAIL"
        print(f"[{status}] GET /health latency: avg={avg_ms:.1f}ms, max={max(latencies):.1f}ms (target <150ms)")
        if status == "FAIL":
            failures.append(f"/health avg latency {avg_ms:.1f}ms >= 150ms")

        # 3. Normal passing pytest with mounted repo file
        r_pass = await client.post(
            "/run_pytest",
            headers=_headers(),
            json={
                "repo_files": {"calc.py": "def add(a, b):\n    return a + b\n"},
                "test_code": "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
                "timeout_s": 10.0,
            },
        )
        d_pass = r_pass.json()
        if r_pass.status_code == 200 and d_pass["exit_code"] == 0 and d_pass["elapsed_ms"] < 2000:
            print(f"[PASS] POST /run_pytest (passing): exit=0 in {d_pass['elapsed_ms']:.0f}ms (<2000ms)")
        else:
            msg = f"Passing pytest failed: status={r_pass.status_code}, body={d_pass}"
            print(f"[FAIL] {msg}")
            failures.append(msg)

        # 4. Failing pytest (repro check)
        r_fail = await client.post(
            "/run_pytest",
            headers=_headers(),
            json={
                "repo_files": {"calc.py": "def add(a, b):\n    return a - b  # bug\n"},
                "test_code": "from calc import add\n\ndef test_bug():\n    assert add(2, 3) == 5\n",
                "timeout_s": 10.0,
            },
        )
        d_fail = r_fail.json()
        if r_fail.status_code == 200 and d_fail["exit_code"] == 1:
            print(f"[PASS] POST /run_pytest (buggy fail): exit=1 in {d_fail['elapsed_ms']:.0f}ms")
        else:
            msg = f"Failing pytest unexpected result: {d_fail}"
            print(f"[FAIL] {msg}")
            failures.append(msg)

        # 5. Isolation check: --network=none and --read-only /workspace
        iso_test = """
import socket
import pytest

def test_no_network():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(1.0)
    with pytest.raises(OSError):
        s.connect(("1.1.1.1", 80))

def test_readonly_workspace():
    with pytest.raises(OSError):
        with open("/workspace/tamper.txt", "w") as f:
            f.write("hacked")
"""
        r_iso = await client.post(
            "/run_pytest",
            headers=_headers(),
            json={"test_code": iso_test, "timeout_s": 10.0},
        )
        d_iso = r_iso.json()
        if r_iso.status_code == 200 and d_iso["exit_code"] == 0:
            print(f"[PASS] Sandbox isolation (--network=none + read-only /workspace) in {d_iso['elapsed_ms']:.0f}ms")
        else:
            msg = f"Isolation check failed: {d_iso}"
            print(f"[FAIL] {msg}")
            failures.append(msg)

        # 6. Concurrency & timeout cleanup stress test
        print(f"[INFO] Running {CONCURRENCY}-way concurrent burst ({CONCURRENCY - 2} fast + 2 hanging timeouts)...")
        t_burst = time.perf_counter()

        async def _call_one(idx: int):
            if idx < 2:
                payload = {
                    "test_code": "import time\ndef test_hang():\n    time.sleep(30)\n",
                    "timeout_s": 2.0,
                }
                kind = "hang"
            else:
                payload = {
                    "test_code": f"def test_ok_{idx}():\n    assert {idx} * 2 == {idx * 2}\n",
                    "timeout_s": 10.0,
                }
                kind = "fast"
            resp = await client.post("/run_pytest", headers=_headers(), json=payload)
            return idx, kind, resp.status_code, resp.json()

        results = await asyncio.gather(*(_call_one(i) for i in range(CONCURRENCY)), return_exceptions=True)
        burst_s = time.perf_counter() - t_burst

        fast_ok = 0
        hang_ok = 0
        errors = []
        fast_times = []
        for item in results:
            if isinstance(item, Exception):
                errors.append(repr(item))
                continue
            idx, kind, code, body = item
            if code != 200:
                errors.append(f"req {idx} HTTP {code}: {body}")
                continue
            if kind == "fast":
                if body["exit_code"] == 0 and not body["timed_out"]:
                    fast_ok += 1
                    fast_times.append(body["elapsed_ms"])
                else:
                    errors.append(f"fast req {idx} failed: {body}")
            else:
                if body["timed_out"] and body["exit_code"] == 124:
                    hang_ok += 1
                else:
                    errors.append(f"hang req {idx} did not time out cleanly: {body}")

        # Give docker rm -f a brief moment to settle, then check for zombie containers
        await asyncio.sleep(0.5)
        r_cnt = await client.get("/containers", headers=_headers())
        cnt_body = r_cnt.json()
        leaked = cnt_body["count"]

        if not errors and fast_ok == CONCURRENCY - 2 and hang_ok == 2 and leaked == 0:
            p50 = sorted(fast_times)[len(fast_times) // 2]
            pmax = max(fast_times)
            print(
                f"[PASS] Concurrency burst ({CONCURRENCY} reqs in {burst_s:.2f}s): "
                f"{fast_ok}/{CONCURRENCY - 2} fast OK (median={p50:.0f}ms, max={pmax:.0f}ms), "
                f"{hang_ok}/2 hangs killed cleanly, leaked_containers={leaked}"
            )
        else:
            msg = f"Burst failed: fast_ok={fast_ok}, hang_ok={hang_ok}, leaked={leaked}, errors={errors[:3]}"
            print(f"[FAIL] {msg}")
            failures.append(msg)

    print("\n" + ("ALL CHECKS PASSED" if not failures else f"FAILED ({len(failures)} issues)"))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(run_checks()))
