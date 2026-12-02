"""Safe read-only local repository tools (read_file and grep) with .git blocking and caps."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, Union

from env.protocol import MAX_GREP_LINES, MAX_READ_LINES

MAX_READ_CHARS = 4000
MAX_GREP_CHARS = 2500


def _cap_chars(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 24] + "\n...[truncated]..."


def _contains_git_segment(rel_path: str) -> bool:
    return ".git" in Path(rel_path).parts


class LocalRepoTools:
    """Provides read_file (<=150 lines) and grep (<=30 lines) over a .git-free repo snapshot."""

    def __init__(self, source: Union[Path, Dict[str, str]]) -> None:
        if isinstance(source, dict):
            self._files: Dict[str, str] | None = {
                k: v for k, v in source.items() if not _contains_git_segment(k)
            }
            self._root: Path | None = None
        else:
            self._files = None
            self._root = Path(source).resolve()

    def _resolve_disk_path(self, rel_path: str) -> Path:
        assert self._root is not None
        if os.path.isabs(rel_path):
            raise ValueError(f"Absolute path denied: {rel_path}")
        if _contains_git_segment(rel_path):
            raise ValueError(f".git access denied: {rel_path}")
        target = (self._root / rel_path).resolve()
        if target != self._root and self._root not in target.parents:
            raise ValueError(f"Path traversal denied: {rel_path}")
        return target

    def read_file(
        self,
        path: str,
        start_line: int = 1,
        end_line: int = MAX_READ_LINES,
    ) -> str:
        if not path or _contains_git_segment(path):
            return f"[Error] Access denied: {path}"

        start = max(1, int(start_line))
        req_end = max(start, int(end_line))
        capped_end = min(req_end, start + MAX_READ_LINES - 1)
        was_capped = req_end > capped_end

        if self._files is not None:
            if path not in self._files:
                return f"[Error] File not found: {path}"
            lines = self._files[path].splitlines()
        else:
            try:
                target = self._resolve_disk_path(path)
            except ValueError as e:
                return f"[Error] {e}"
            if not target.is_file():
                return f"[Error] File not found: {path}"
            lines = target.read_text(encoding="utf-8", errors="replace").splitlines()

        if start > len(lines):
            return f"[EOF] {path} has {len(lines)} lines (requested start_line={start})"

        actual_end = min(len(lines), capped_end)
        body = "\n".join(f"{i}: {lines[i - 1]}" for i in range(start, actual_end + 1))
        if was_capped and actual_end < len(lines):
            body += f"\n...[capped at {MAX_READ_LINES} lines; file has {len(lines)} total lines]..."
        return _cap_chars(body, MAX_READ_CHARS)

    def grep(self, pattern: str, path: str = ".") -> str:
        if not pattern:
            return "[Error] Empty grep pattern"
        if _contains_git_segment(path):
            return f"[Error] .git access denied: {path}"

        try:
            regex = re.compile(pattern)
        except re.error:
            regex = re.compile(re.escape(pattern))

        hits: list[str] = []
        truncated = False

        if self._files is not None:
            prefix = "" if path in (".", "", "./") else path.rstrip("/")
            for rel, content in sorted(self._files.items()):
                if prefix and not (rel == prefix or rel.startswith(prefix + "/")):
                    continue
                for idx, line in enumerate(content.splitlines(), 1):
                    if regex.search(line):
                        if len(hits) >= MAX_GREP_LINES:
                            truncated = True
                            break
                        hits.append(f"{rel}:{idx}: {line}")
                if truncated:
                    break
        else:
            assert self._root is not None
            try:
                base = self._resolve_disk_path(path)
            except ValueError as e:
                return f"[Error] {e}"

            candidates: list[Path] = []
            if base.is_file():
                candidates = [base]
            elif base.is_dir():
                for dirpath, dirnames, filenames in os.walk(base):
                    dirnames[:] = sorted(
                        d for d in dirnames if d not in (".git", "__pycache__", ".pytest_cache", ".venv")
                    )
                    for fn in sorted(filenames):
                        candidates.append(Path(dirpath) / fn)
            else:
                return f"[Error] Path not found: {path}"

            for fp in candidates:
                rel = fp.relative_to(self._root).as_posix()
                try:
                    raw = fp.read_bytes()
                    if b"\x00" in raw[:1024]:
                        continue
                    text = raw.decode("utf-8", errors="replace")
                except OSError:
                    continue
                for idx, line in enumerate(text.splitlines(), 1):
                    if regex.search(line):
                        if len(hits) >= MAX_GREP_LINES:
                            truncated = True
                            break
                        hits.append(f"{rel}:{idx}: {line}")
                if truncated:
                    break

        if not hits:
            return "(no matches)"
        out = "\n".join(hits)
        if truncated:
            out += f"\n...[capped at {MAX_GREP_LINES} matches]..."
        return _cap_chars(out, MAX_GREP_CHARS)
