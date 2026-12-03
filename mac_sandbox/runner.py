"""Hardened native arm64 Docker runner and deterministic dual-commit RLVR verifier.

Security & isolation guarantees:
  - Non-root execution (--user 65534:65534)
  - Network disabled (--network=none)
  - Read-only rootfs (--read-only) + read-only /workspace and /repro_test mounts
  - Writable tmpfs /tmp capped at 64m (noexec, nosuid)
  - Strict cgroup limits: --cpus=1.0, --memory=256m, --memory-swap=256m, --pids-limit=64
  - All Linux capabilities dropped (--cap-drop=ALL, no-new-privileges)
  - Sanitized environment (no host secrets leaked)
  - .git stripped/blocked on every mount
  - Hard wall-clock timeout with forced `docker rm -f` cleanup (0 leaked containers)
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_IMAGE = os.environ.get("SANDBOX_IMAGE", "multi-rl-sandbox:latest")
CONTAINER_PREFIX = "mrl-sbx-"
TMP_ROOT = Path(os.environ.get("SANDBOX_TMP_DIR", str(ROOT_DIR / ".sandbox_tmp")))
REPO_VENVS_ROOT = Path(os.environ.get("SANDBOX_VENVS_DIR", str(ROOT_DIR / "repo_venvs")))
DEFAULT_OUTPUT_CAP = 2000

_SUMMARY_COUNT_RE = re.compile(
    r"(\d+)\s+(passed|failed|error|errors|skipped|xfailed|xpassed|deselected)"
)


@dataclass
class PytestResult:
    exit_code: int
    stdout: str
    stderr: str
    elapsed_ms: float
    timed_out: bool
    container_name: str
    summary: Dict[str, int]


@dataclass
class DualCommitResult:
    reward: float
    reason: str
    buggy_exit_code: Optional[int] = None
    fixed_exit_code: Optional[int] = None
    buggy_stdout: str = ""
    fixed_stdout: str = ""
    elapsed_ms: float = 0.0


def parse_pytest_summary(stdout: str) -> Dict[str, int]:
    """Extract pytest summary counts from the final non-empty summary line."""
    counts: Dict[str, int] = {
        "passed": 0,
        "failed": 0,
        "errors": 0,
        "skipped": 0,
        "xfailed": 0,
        "xpassed": 0,
    }
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    # Check last 5 lines where pytest prints its summary banner (with or without -q)
    for line in reversed(lines[-5:]):
        matches = _SUMMARY_COUNT_RE.findall(line)
        if matches:
            for num_s, kind in matches:
                num = int(num_s)
                if kind in ("error", "errors"):
                    counts["errors"] += num
                elif kind in counts:
                    counts[kind] += num
            break
    return counts


def _cap_text(text: str, max_chars: int, *, mode: str = "head_tail", head_ratio: float = 0.40) -> str:
    """Cap output length while preserving both early print() debug output and final pytest summary."""
    if len(text) <= max_chars:
        return text
    if mode == "head":
        return text[: max_chars - 24] + "\n...[truncated]..."
    marker = "\n...[truncated]...\n"
    avail = max(0, max_chars - len(marker))
    if mode == "tail":
        return marker.lstrip("\n") + text[-avail:]
    # head_tail: keep head_ratio at start (print() output) and remainder at end (traceback + summary)
    head_n = int(avail * head_ratio)
    tail_n = avail - head_n
    return text[:head_n] + marker + text[-tail_n:]


def _chmod_readable_tree(root: Path) -> None:
    """Make mounted directory world-readable so UID 65534 inside container can read it."""
    os.chmod(root, 0o755)
    for dirpath, dirnames, filenames in os.walk(root):
        os.chmod(dirpath, 0o755)
        for d in dirnames:
            os.chmod(os.path.join(dirpath, d), 0o755)
        for f in filenames:
            os.chmod(os.path.join(dirpath, f), 0o644)


def _is_git_path(rel_path: str) -> bool:
    parts = Path(rel_path).parts
    return ".git" in parts


def safe_write_repo_files(base_dir: Path, files: Dict[str, str]) -> None:
    """Write inline repo files into base_dir, rejecting traversal and stripping .git."""
    base_resolved = base_dir.resolve()
    for rel_path, content in files.items():
        if os.path.isabs(rel_path):
            raise ValueError(f"Absolute path not allowed: {rel_path}")
        if _is_git_path(rel_path):
            # Strip any .git metadata so agent can never inspect commit history
            continue
        target = (base_resolved / rel_path).resolve()
        if base_resolved not in target.parents and target != base_resolved:
            raise ValueError(f"Path traversal not allowed: {rel_path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def copy_repo_without_git(src_dir: Path, dst_dir: Path) -> None:
    """Copy a host repository snapshot into dst_dir with .git completely excluded."""
    shutil.copytree(
        src_dir,
        dst_dir,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", ".pytest_cache"),
    )


async def force_remove_container(container_name: str) -> None:
    proc = await asyncio.create_subprocess_exec(
        "docker",
        "rm",
        "-f",
        container_name,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        await asyncio.wait_for(proc.wait(), timeout=5.0)
    except asyncio.TimeoutError:
        proc.kill()


async def list_leaked_containers() -> list[str]:
    proc = await asyncio.create_subprocess_exec(
        "docker",
        "ps",
        "-a",
        "--filter",
        f"name={CONTAINER_PREFIX}",
        "--format",
        "{{.Names}}\t{{.Status}}",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=5.0)
    if proc.returncode != 0:
        raise RuntimeError(stderr.decode("utf-8", errors="replace"))
    return [line for line in stdout.decode("utf-8", errors="replace").splitlines() if line.strip()]


class DockerSandboxRunner:
    """Concurrency-bounded, isolated Docker executor for pytest and dual-commit verification."""

    def __init__(
        self,
        *,
        image: str = DEFAULT_IMAGE,
        max_concurrent: int = 16,
        tmp_root: Path = TMP_ROOT,
        venvs_root: Path = REPO_VENVS_ROOT,
    ) -> None:
        self.image = image
        self.max_concurrent = max_concurrent
        self.tmp_root = tmp_root
        self.venvs_root = venvs_root
        self.tmp_root.mkdir(parents=True, exist_ok=True)
        self._semaphore = asyncio.Semaphore(max_concurrent)

    def _resolve_venv_dir(self, repo_venv: Optional[str]) -> Optional[Path]:
        if not repo_venv:
            return None
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", repo_venv):
            raise ValueError(f"Invalid repo_venv name: {repo_venv}")
        candidate = (self.venvs_root / repo_venv).resolve()
        if self.venvs_root.resolve() not in candidate.parents or not candidate.is_dir():
            raise ValueError(f"Linux arm64 repo venv not found: {candidate}")
        return candidate

    async def run_pytest(
        self,
        *,
        test_code: str,
        repo_files: Optional[Dict[str, str]] = None,
        repo_dir: Optional[Path] = None,
        repo_venv: Optional[str] = None,
        timeout_s: float = 10.0,
        image: Optional[str] = None,
        pytest_args: Optional[list[str]] = None,
        output_cap: int = DEFAULT_OUTPUT_CAP,
    ) -> PytestResult:
        container_name = f"{CONTAINER_PREFIX}{uuid.uuid4().hex[:12]}"
        self.tmp_root.mkdir(parents=True, exist_ok=True)
        work_root = Path(tempfile.mkdtemp(prefix="mrl_sbx_", dir=str(self.tmp_root)))
        workspace_dir = work_root / "workspace"
        test_dir = work_root / "repro_test"
        workspace_dir.mkdir(parents=True, exist_ok=True)
        test_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        timed_out = False

        try:
            if repo_dir is not None:
                copy_repo_without_git(Path(repo_dir), workspace_dir)
            if repo_files:
                safe_write_repo_files(workspace_dir, repo_files)

            # Mount standalone test_repro.py OUTSIDE /workspace so it can never overwrite repo files.
            (test_dir / "test_repro.py").write_text(test_code, encoding="utf-8")
            _chmod_readable_tree(work_root)

            pythonpath_parts = ["/workspace", "/workspace/src"]
            extra_mounts: list[str] = []
            venv_dir = self._resolve_venv_dir(repo_venv)
            if venv_dir is not None:
                extra_mounts.extend(["-v", f"{venv_dir}:/opt/repo_venv:ro"])
                pythonpath_parts.append("/opt/repo_venv/lib/python3.11/site-packages")

            args = pytest_args if pytest_args is not None else ["-q", "--tb=short"]
            cmd = [
                "docker",
                "run",
                "--rm",
                "--name",
                container_name,
                "--user",
                "65534:65534",
                "--network=none",
                "--cpus=1.0",
                "--memory=256m",
                "--memory-swap=256m",
                "--pids-limit=64",
                "--read-only",
                "--tmpfs",
                "/tmp:rw,noexec,nosuid,size=64m",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges:true",
                "-e",
                "PYTHONDONTWRITEBYTECODE=1",
                "-e",
                "HOME=/tmp",
                "-e",
                "PATH=/usr/local/bin:/usr/bin:/bin",
                "-e",
                f"PYTHONPATH={':'.join(pythonpath_parts)}",
                "-v",
                f"{workspace_dir}:/workspace:ro",
                "-v",
                f"{test_dir}:/repro_test:ro",
                *extra_mounts,
                "-w",
                "/workspace",
                image or self.image,
                "pytest",
                "-o",
                "cache_dir=/tmp/pytest_cache",
                "-p",
                "no:cacheprovider",
                *args,
                "/repro_test/test_repro.py",
            ]

            async with self._semaphore:
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                try:
                    stdout_b, stderr_b = await asyncio.wait_for(
                        proc.communicate(), timeout=timeout_s
                    )
                    exit_code = proc.returncode if proc.returncode is not None else -1
                except asyncio.TimeoutError:
                    timed_out = True
                    exit_code = 124
                    await force_remove_container(container_name)
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
                    try:
                        stdout_b, stderr_b = await asyncio.wait_for(
                            proc.communicate(), timeout=3.0
                        )
                    except asyncio.TimeoutError:
                        stdout_b, stderr_b = b"", b"Timed out waiting for docker CLI cleanup"
                except asyncio.CancelledError:
                    await force_remove_container(container_name)
                    raise

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            raw_stdout = stdout_b.decode("utf-8", errors="replace")
            raw_stderr = stderr_b.decode("utf-8", errors="replace")
            summary = parse_pytest_summary(raw_stdout)

            return PytestResult(
                exit_code=exit_code,
                stdout=_cap_text(raw_stdout, output_cap),
                stderr=_cap_text(raw_stderr, output_cap),
                elapsed_ms=elapsed_ms,
                timed_out=timed_out,
                container_name=container_name,
                summary=summary,
            )
        finally:
            if timed_out:
                await force_remove_container(container_name)
            shutil.rmtree(work_root, ignore_errors=True)

    async def run_pytest_nodes(
        self,
        *,
        nodes: list[str],
        repo_dir: Path,
        repo_venv: Optional[str] = None,
        timeout_s: float = 10.0,
        image: Optional[str] = None,
        output_cap: int = DEFAULT_OUTPUT_CAP,
    ) -> PytestResult:
        """Run existing repository pytest node IDs (used ONLY by data intake gate, never agent)."""
        container_name = f"{CONTAINER_PREFIX}{uuid.uuid4().hex[:12]}"
        self.tmp_root.mkdir(parents=True, exist_ok=True)
        work_root = Path(tempfile.mkdtemp(prefix="mrl_gate_", dir=str(self.tmp_root)))
        workspace_dir = work_root / "workspace"
        workspace_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        timed_out = False

        try:
            copy_repo_without_git(Path(repo_dir), workspace_dir)
            _chmod_readable_tree(work_root)

            pythonpath_parts = ["/workspace", "/workspace/src"]
            extra_mounts: list[str] = []
            venv_dir = self._resolve_venv_dir(repo_venv)
            if venv_dir is not None:
                extra_mounts.extend(["-v", f"{venv_dir}:/opt/repo_venv:ro"])
                pythonpath_parts.append("/opt/repo_venv/lib/python3.11/site-packages")

            cmd = [
                "docker",
                "run",
                "--rm",
                "--name",
                container_name,
                "--user",
                "65534:65534",
                "--network=none",
                "--cpus=1.0",
                "--memory=256m",
                "--memory-swap=256m",
                "--pids-limit=64",
                "--read-only",
                "--tmpfs",
                "/tmp:rw,noexec,nosuid,size=64m",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges:true",
                "-e",
                "PYTHONDONTWRITEBYTECODE=1",
                "-e",
                "HOME=/tmp",
                "-e",
                "PATH=/usr/local/bin:/usr/bin:/bin",
                "-e",
                f"PYTHONPATH={':'.join(pythonpath_parts)}",
                "-v",
                f"{workspace_dir}:/workspace:ro",
                *extra_mounts,
                "-w",
                "/workspace",
                image or self.image,
                "pytest",
                "-o",
                "cache_dir=/tmp/pytest_cache",
                "-p",
                "no:cacheprovider",
                "-q",
                "--tb=short",
                *nodes,
            ]

            async with self._semaphore:
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                try:
                    stdout_b, stderr_b = await asyncio.wait_for(
                        proc.communicate(), timeout=timeout_s
                    )
                    exit_code = proc.returncode if proc.returncode is not None else -1
                except asyncio.TimeoutError:
                    timed_out = True
                    exit_code = 124
                    await force_remove_container(container_name)
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
                    try:
                        stdout_b, stderr_b = await asyncio.wait_for(
                            proc.communicate(), timeout=3.0
                        )
                    except asyncio.TimeoutError:
                        stdout_b, stderr_b = b"", b"Timed out waiting for docker CLI cleanup"

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            raw_stdout = stdout_b.decode("utf-8", errors="replace")
            raw_stderr = stderr_b.decode("utf-8", errors="replace")
            return PytestResult(
                exit_code=exit_code,
                stdout=_cap_text(raw_stdout, output_cap),
                stderr=_cap_text(raw_stderr, output_cap),
                elapsed_ms=elapsed_ms,
                timed_out=timed_out,
                container_name=container_name,
                summary=parse_pytest_summary(raw_stdout),
            )
        finally:
            if timed_out:
                await force_remove_container(container_name)
            shutil.rmtree(work_root, ignore_errors=True)

    async def verify_dual_commit(
        self,
        *,
        verdict: str,
        is_buggy_task: bool,
        test_code: str = "",
        buggy_files: Optional[Dict[str, str]] = None,
        fixed_files: Optional[Dict[str, str]] = None,
        buggy_dir: Optional[Path] = None,
        fixed_dir: Optional[Path] = None,
        repo_venv: Optional[str] = None,
        timeout_s: float = 10.0,
        image: Optional[str] = None,
    ) -> DualCommitResult:
        """100% deterministic mechanical RLVR reward verifier (R in {0.0, 1.0})."""
        t0 = time.perf_counter()
        v = verdict.strip().upper()

        if not is_buggy_task:
            if v == "CLEAN":
                return DualCommitResult(
                    reward=1.0,
                    reason="clean_correct",
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
            return DualCommitResult(
                reward=0.0,
                reason=f"clean_false_positive(verdict={v})",
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        if v != "BUG" or not test_code.strip():
            return DualCommitResult(
                reward=0.0,
                reason=f"missed_bug(verdict={v})",
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        buggy_res, fixed_res = await asyncio.gather(
            self.run_pytest(
                test_code=test_code,
                repo_files=buggy_files,
                repo_dir=buggy_dir,
                repo_venv=repo_venv,
                timeout_s=timeout_s,
                image=image,
            ),
            self.run_pytest(
                test_code=test_code,
                repo_files=fixed_files,
                repo_dir=fixed_dir,
                repo_venv=repo_venv,
                timeout_s=timeout_s,
                image=image,
            ),
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # Strict mechanical check:
        # 1. Neither container timed out.
        # 2. Buggy commit: exit_code == 1 (test failure, NOT collection error 2 / empty 5) AND failed >= 1.
        # 3. Fixed commit: exit_code == 0 AND passed >= 1 AND skipped == 0 AND failed == 0 AND errors == 0.
        buggy_valid_fail = (
            not buggy_res.timed_out
            and buggy_res.exit_code == 1
            and buggy_res.summary["failed"] >= 1
        )
        fixed_valid_pass = (
            not fixed_res.timed_out
            and fixed_res.exit_code == 0
            and fixed_res.summary["passed"] >= 1
            and fixed_res.summary["failed"] == 0
            and fixed_res.summary["errors"] == 0
            and fixed_res.summary["skipped"] == 0
        )

        if buggy_valid_fail and fixed_valid_pass:
            reward = 1.0
            reason = "dual_commit_verified"
        elif buggy_res.timed_out or fixed_res.timed_out:
            reward = 0.0
            reason = f"timeout(buggy={buggy_res.timed_out},fixed={fixed_res.timed_out})"
        elif buggy_res.exit_code != 0 and fixed_res.exit_code != 0:
            reward = 0.0
            reason = f"fails_both_commits(buggy={buggy_res.exit_code},fixed={fixed_res.exit_code})"
        elif buggy_res.exit_code == 0:
            reward = 0.0
            reason = "passes_on_buggy_commit"
        else:
            reward = 0.0
            reason = (
                f"unverified(buggy_rc={buggy_res.exit_code},buggy_sum={buggy_res.summary},"
                f"fixed_rc={fixed_res.exit_code},fixed_sum={fixed_res.summary})"
            )

        return DualCommitResult(
            reward=reward,
            reason=reason,
            buggy_exit_code=buggy_res.exit_code,
            fixed_exit_code=fixed_res.exit_code,
            buggy_stdout=buggy_res.stdout,
            fixed_stdout=fixed_res.stdout,
            elapsed_ms=elapsed_ms,
        )
