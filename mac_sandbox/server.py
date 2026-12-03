"""FastAPI server exposing the hardened Mac Docker sandbox, task-snapshot 4-tool endpoints,
dual-commit verifier, JSONL telemetry mirroring, and off-Colab checkpoint sync.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import time
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from env.protocol import MAX_READ_LINES
from mac_sandbox.runner import (
    DEFAULT_IMAGE,
    DEFAULT_OUTPUT_CAP,
    ROOT_DIR,
    DockerSandboxRunner,
    list_leaked_containers,
)
from mac_sandbox.task_store import TaskStore

MAX_CONCURRENT = int(os.environ.get("SANDBOX_MAX_CONCURRENT", "16"))
SANDBOX_TOKEN = os.environ.get("SANDBOX_TOKEN") or secrets.token_urlsafe(24)

LOG_DIR = Path(os.environ.get("SANDBOX_LOG_DIR", str(ROOT_DIR / "logs")))
CKPT_DIR = Path(os.environ.get("SANDBOX_CKPT_DIR", str(ROOT_DIR / "checkpoints")))
LOG_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="repro-rl Mac Docker Sandbox & Verifier API", version="0.4.0")
runner = DockerSandboxRunner(image=DEFAULT_IMAGE, max_concurrent=MAX_CONCURRENT)
task_store = TaskStore()
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


def verify_token(authorization: Optional[str] = Header(default=None)) -> None:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token")
    provided = authorization[len("Bearer ") :].strip()
    if not hmac.compare_digest(provided, SANDBOX_TOKEN):
        raise HTTPException(status_code=403, detail="Invalid Bearer token")


class RunPytestRequest(BaseModel):
    test_code: str = Field(..., description="Standalone test_repro.py contents")
    repo_files: Dict[str, str] = Field(default_factory=dict)
    repo_venv: Optional[str] = Field(default=None, description="Optional Linux arm64 repo venv name")
    timeout_s: float = Field(default=10.0, ge=0.5, le=60.0)
    image: str = Field(default=DEFAULT_IMAGE)
    pytest_args: list[str] = Field(default_factory=lambda: ["-q", "--tb=short"])
    output_cap: int = Field(default=DEFAULT_OUTPUT_CAP, ge=256, le=20000)


class RunPytestResponse(BaseModel):
    exit_code: int
    stdout: str
    stderr: str
    elapsed_ms: float
    timed_out: bool
    container_name: str
    summary: Dict[str, int] = Field(default_factory=dict)


class DualCommitVerifyRequest(BaseModel):
    verdict: str = Field(..., description="'BUG' or 'CLEAN'")
    is_buggy_task: bool = Field(default=True)
    test_code: str = Field(default="")
    buggy_files: Dict[str, str] = Field(default_factory=dict)
    fixed_files: Dict[str, str] = Field(default_factory=dict)
    repo_venv: Optional[str] = Field(default=None)
    timeout_s: float = Field(default=10.0, ge=0.5, le=60.0)
    image: str = Field(default=DEFAULT_IMAGE)


class DualCommitVerifyResponse(BaseModel):
    reward: float
    reason: str
    buggy_exit_code: Optional[int] = None
    fixed_exit_code: Optional[int] = None
    buggy_stdout: str = ""
    fixed_stdout: str = ""
    naive_single_commit_reward: float = 0.0
    elapsed_ms: float


class TaskReadFileRequest(BaseModel):
    path: str
    start_line: int = Field(default=1, ge=1)
    end_line: int = Field(default=MAX_READ_LINES, ge=1)


class TaskGrepRequest(BaseModel):
    pattern: str
    path: str = Field(default=".")


class TaskRunPytestRequest(BaseModel):
    test_code: str
    timeout_s: float = Field(default=10.0, ge=0.5, le=60.0)
    output_cap: int = Field(default=DEFAULT_OUTPUT_CAP, ge=256, le=20000)


class TaskSubmitRequest(BaseModel):
    verdict: str
    test_code: str = Field(default="")
    timeout_s: float = Field(default=10.0, ge=0.5, le=60.0)


class TelemetryRecord(BaseModel):
    run_id: str = Field(default="default")
    step: int
    metrics: Dict[str, Any]


def _naive_single_commit_reward(is_buggy: bool, verdict: str, buggy_rc: Optional[int]) -> float:
    """Compute what a naive single-commit verifier (without C_fix) would have rewarded."""
    v = verdict.strip().upper()
    if not is_buggy:
        return 1.0 if v == "CLEAN" else 0.0
    if v == "BUG" and buggy_rc == 1:
        return 1.0
    return 0.0


@app.get("/health", dependencies=[Depends(verify_token)])
async def health() -> dict:
    return {
        "status": "ok",
        "image": runner.image,
        "max_concurrent": runner.max_concurrent,
        "loaded_tasks": len(task_store.task_ids),
        "timestamp": time.time(),
    }


@app.get("/tasks", dependencies=[Depends(verify_token)])
async def list_tasks() -> dict:
    ids = task_store.task_ids
    return {
        "count": len(ids),
        "tasks_jsonl": str(task_store.tasks_jsonl),
        "sample_ids": ids[:10],
    }


@app.get("/containers", dependencies=[Depends(verify_token)])
async def containers() -> dict:
    try:
        lines = await list_leaked_containers()
        return {"count": len(lines), "containers": lines}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# --- Task-snapshot 4-tool endpoints (zero repo payload over SSH tunnel) ---


@app.post("/task/{task_id}/read_file", dependencies=[Depends(verify_token)])
async def task_read_file(task_id: str, req: TaskReadFileRequest) -> dict:
    try:
        tools = await task_store.get_local_tools(task_id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"output": tools.read_file(req.path, start_line=req.start_line, end_line=req.end_line)}


@app.post("/task/{task_id}/grep", dependencies=[Depends(verify_token)])
async def task_grep(task_id: str, req: TaskGrepRequest) -> dict:
    try:
        tools = await task_store.get_local_tools(task_id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"output": tools.grep(req.pattern, path=req.path)}


@app.post(
    "/task/{task_id}/run_pytest",
    response_model=RunPytestResponse,
    dependencies=[Depends(verify_token)],
)
async def task_run_pytest(task_id: str, req: TaskRunPytestRequest) -> RunPytestResponse:
    try:
        snap = await task_store.get_snapshot(task_id)
        venv_name = snap.meta.repo_key if (runner.venvs_root / snap.meta.repo_key).is_dir() else None
        res = await runner.run_pytest(
            test_code=req.test_code,
            repo_dir=snap.visible_dir,
            repo_venv=venv_name,
            timeout_s=req.timeout_s,
            output_cap=req.output_cap,
            # Exploratory tool shows print() stdout (-s); dual-commit /submit verifier stays strictly without -s.
            pytest_args=["-s", "-q", "--tb=short"],
        )
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    return RunPytestResponse(
        exit_code=res.exit_code,
        stdout=res.stdout,
        stderr=res.stderr,
        elapsed_ms=res.elapsed_ms,
        timed_out=res.timed_out,
        container_name=res.container_name,
        summary=res.summary,
    )


@app.post(
    "/task/{task_id}/submit",
    response_model=DualCommitVerifyResponse,
    dependencies=[Depends(verify_token)],
)
async def task_submit(task_id: str, req: TaskSubmitRequest) -> DualCommitVerifyResponse:
    try:
        snap = await task_store.get_snapshot(task_id)
        venv_name = snap.meta.repo_key if (runner.venvs_root / snap.meta.repo_key).is_dir() else None
        res = await runner.verify_dual_commit(
            verdict=req.verdict,
            is_buggy_task=snap.meta.is_buggy,
            test_code=req.test_code,
            buggy_dir=snap.visible_dir,
            fixed_dir=snap.fixed_dir,
            repo_venv=venv_name,
            timeout_s=req.timeout_s,
        )
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    naive_r = _naive_single_commit_reward(snap.meta.is_buggy, req.verdict, res.buggy_exit_code)
    return DualCommitVerifyResponse(
        reward=res.reward,
        reason=res.reason,
        buggy_exit_code=res.buggy_exit_code,
        fixed_exit_code=res.fixed_exit_code,
        buggy_stdout=res.buggy_stdout,
        fixed_stdout=res.fixed_stdout,
        naive_single_commit_reward=naive_r,
        elapsed_ms=res.elapsed_ms,
    )


# --- Inline/ad-hoc endpoints (backwards-compatible with Colab smoke tests) ---


@app.post("/run_pytest", response_model=RunPytestResponse, dependencies=[Depends(verify_token)])
async def run_pytest_endpoint(req: RunPytestRequest) -> RunPytestResponse:
    try:
        res = await runner.run_pytest(
            test_code=req.test_code,
            repo_files=req.repo_files,
            repo_venv=req.repo_venv,
            timeout_s=req.timeout_s,
            image=req.image,
            pytest_args=req.pytest_args,
            output_cap=req.output_cap,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return RunPytestResponse(
        exit_code=res.exit_code,
        stdout=res.stdout,
        stderr=res.stderr,
        elapsed_ms=res.elapsed_ms,
        timed_out=res.timed_out,
        container_name=res.container_name,
        summary=res.summary,
    )


@app.post(
    "/verify_dual_commit",
    response_model=DualCommitVerifyResponse,
    dependencies=[Depends(verify_token)],
)
async def verify_dual_commit_endpoint(req: DualCommitVerifyRequest) -> DualCommitVerifyResponse:
    try:
        res = await runner.verify_dual_commit(
            verdict=req.verdict,
            is_buggy_task=req.is_buggy_task,
            test_code=req.test_code,
            buggy_files=req.buggy_files,
            fixed_files=req.fixed_files,
            repo_venv=req.repo_venv,
            timeout_s=req.timeout_s,
            image=req.image,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    naive_r = _naive_single_commit_reward(req.is_buggy_task, req.verdict, res.buggy_exit_code)
    return DualCommitVerifyResponse(
        reward=res.reward,
        reason=res.reason,
        buggy_exit_code=res.buggy_exit_code,
        fixed_exit_code=res.fixed_exit_code,
        buggy_stdout=res.buggy_stdout,
        fixed_stdout=res.fixed_stdout,
        naive_single_commit_reward=naive_r,
        elapsed_ms=res.elapsed_ms,
    )


@app.post("/telemetry", dependencies=[Depends(verify_token)])
async def post_telemetry(rec: TelemetryRecord) -> dict:
    if not _SAFE_ID_RE.match(rec.run_id):
        raise HTTPException(status_code=400, detail="Invalid run_id")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{rec.run_id}.jsonl"
    entry = {"ts": time.time(), "run_id": rec.run_id, "step": rec.step, **rec.metrics}
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return {"status": "logged", "path": str(log_path)}


def _ckpt_path(run_id: str, step: int) -> Path:
    if not _SAFE_ID_RE.match(run_id) or step < 0:
        raise HTTPException(status_code=400, detail="Invalid run_id or step")
    run_dir = CKPT_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir / f"step_{step}.tar.gz"


@app.put("/checkpoints/{run_id}/{step}", dependencies=[Depends(verify_token)])
async def upload_checkpoint(run_id: str, step: int, request: Request) -> dict:
    dest = _ckpt_path(run_id, step)
    tmp_dest = dest.with_suffix(".tmp")
    hasher = hashlib.sha256()
    total_bytes = 0
    with tmp_dest.open("wb") as f:
        async for chunk in request.stream():
            f.write(chunk)
            hasher.update(chunk)
            total_bytes += len(chunk)
    tmp_dest.replace(dest)
    return {
        "status": "saved",
        "path": str(dest),
        "bytes": total_bytes,
        "sha256": hasher.hexdigest(),
    }


@app.get("/checkpoints/{run_id}/{step}", dependencies=[Depends(verify_token)])
async def download_checkpoint(run_id: str, step: int) -> FileResponse:
    dest = _ckpt_path(run_id, step)
    if not dest.exists():
        raise HTTPException(status_code=404, detail=f"Checkpoint not found: {dest.name}")
    return FileResponse(path=str(dest), media_type="application/gzip", filename=dest.name)


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("SANDBOX_PORT", "8000"))
    print(
        f"[mac_sandbox] Starting on 127.0.0.1:{port} | image={runner.image} | "
        f"max_concurrent={runner.max_concurrent} | loaded_tasks={len(task_store.task_ids)}"
    )
    print(f"[mac_sandbox] SANDBOX_TOKEN={SANDBOX_TOKEN}")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning", timeout_keep_alive=120)
