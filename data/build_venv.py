"""Build per-repo Linux arm64 dependency-only venvs inside multi-rl-sandbox:latest.

Why dependency-only Linux arm64 venvs?
  - Avoids Colima disk bloat (1 shared base image instead of 25 separate Docker images).
  - Runs natively on Apple Silicon Colima (aarch64 Linux), NOT emulated amd64 and NOT macOS wheels.
  - Installs ONLY third-party dependencies into `repo_venvs/<repo_key>/lib/python3.11/site-packages`
    (never the repo package itself), so `/workspace` and `/workspace/src` always take precedence
    when switching between C_bug and C_fix.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Iterable

from mac_sandbox.runner import DEFAULT_IMAGE, REPO_VENVS_ROOT, ROOT_DIR

REPOS_CACHE_DIR = ROOT_DIR / "data" / "repos_cache"


def repo_key_from_swesmith(swesmith_repo: str) -> str:
    """Convert 'swesmith/pallets__click.fde47b4b' -> 'pallets__click.fde47b4b'."""
    slug = swesmith_repo.split("/", 1)[-1]
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", slug)


def upstream_owner_repo(swesmith_repo: str) -> str:
    """Convert 'swesmith/pallets__click.fde47b4b' -> 'pallets/click'."""
    slug = swesmith_repo.split("/", 1)[-1]
    base = slug.rsplit(".", 1)[0]
    owner, name = base.split("__", 1)
    return f"{owner}/{name}"


def clone_upstream_repo(
    swesmith_repo: str, *, cache_dir: Path = REPOS_CACHE_DIR, depth: int = 250
) -> Path:
    """Clone (or reuse cached) real upstream GitHub repo with history for matched CLEAN commits."""
    owner_repo = upstream_owner_repo(swesmith_repo)
    key = "upstream__" + owner_repo.replace("/", "__")
    dest = cache_dir / key
    if (dest / ".git").is_dir():
        return dest
    cache_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/{owner_repo}.git"
    print(f"[clone-upstream] {url} (depth={depth}) -> {dest}")
    subprocess.run(["git", "clone", "--quiet", f"--depth={depth}", url, str(dest)], check=True)
    return dest


def clone_swesmith_repo(swesmith_repo: str, *, cache_dir: Path = REPOS_CACHE_DIR) -> Path:
    """Clone (or reuse cached) SWE-smith mirror repo from GitHub with full history for CLEAN commits."""
    key = repo_key_from_swesmith(swesmith_repo)
    dest = cache_dir / key
    if (dest / ".git").is_dir():
        return dest
    cache_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/{swesmith_repo}.git"
    print(f"[clone] {url} -> {dest}")
    subprocess.run(["git", "clone", "--quiet", url, str(dest)], check=True)
    return dest


def _chmod_world_readable(root: Path) -> None:
    os.chmod(root, 0o755)
    for dirpath, dirnames, filenames in os.walk(root):
        os.chmod(dirpath, 0o755)
        for d in dirnames:
            p = os.path.join(dirpath, d)
            if not os.path.islink(p):
                os.chmod(p, 0o755)
        for f in filenames:
            p = os.path.join(dirpath, f)
            if not os.path.islink(p):
                os.chmod(p, 0o644)


def build_repo_venv(
    swesmith_repo: str,
    *,
    extra_deps: Iterable[str] = (),
    image: str = DEFAULT_IMAGE,
    venvs_root: Path = REPO_VENVS_ROOT,
    force: bool = False,
) -> Path:
    """Build a Linux arm64 dependency-only site-packages directory for `swesmith_repo`."""
    key = repo_key_from_swesmith(swesmith_repo)
    repo_dir = clone_swesmith_repo(swesmith_repo)
    venv_dir = venvs_root / key
    site_pkgs = venv_dir / "lib" / "python3.11" / "site-packages"
    marker = venv_dir / ".ready"

    if marker.exists() and not force:
        print(f"[venv] Reusing cached Linux arm64 venv: {venv_dir}")
        return venv_dir

    if venv_dir.exists():
        shutil.rmtree(venv_dir)
    site_pkgs.mkdir(parents=True, exist_ok=True)

    # Inside the Linux arm64 container:
    # 1. Inspect the repo package metadata and install ONLY its runtime + test deps (not the repo itself)
    #    by installing into a staging venv, discovering the repo's distribution name, uninstalling the
    #    repo package itself, and copying remaining site-packages to /out_site.
    extra_str = " ".join(extra_deps)
    install_script = f"""
set -euo pipefail
python3 -m venv /tmp/build_venv
/tmp/build_venv/bin/pip install --quiet --upgrade pip setuptools wheel >/dev/null

# Record pre-existing packages
/tmp/build_venv/bin/pip list --format=freeze | cut -d= -f1 | tr '[:upper:]' '[:lower:]' > /tmp/before.txt

# Copy repo to /tmp/src_copy (since /repo is mounted :ro)
cp -a /repo /tmp/src_copy
rm -rf /tmp/src_copy/.git

# Install package + dependencies (also try [test]/[dev] extras if present, ignore if absent)
if ! /tmp/build_venv/bin/pip install --quiet --no-build-isolation /tmp/src_copy 2>/tmp/pip_err.txt; then
    /tmp/build_venv/bin/pip install --quiet /tmp/src_copy
fi

# Find the distribution name installed from /tmp/src_copy and uninstall ONLY that package
PKG_NAME=$(python3 - <<'PY'
import pathlib, tomllib, re
src = pathlib.Path('/tmp/src_copy')
name = ''
pp = src / 'pyproject.toml'
if pp.exists():
    try:
        data = tomllib.loads(pp.read_text())
        name = data.get('project', {{}}).get('name', '') or data.get('tool', {{}}).get('poetry', {{}}).get('name', '')
    except Exception:
        pass
if not name and (src / 'setup.cfg').exists():
    m = re.search(r'^name\\s*=\\s*([^\\s#]+)', (src / 'setup.cfg').read_text(), re.M)
    if m: name = m.group(1)
if not name and (src / "setup.py").exists():
    m = re.search(r"name\\s*=\\s*[\\x22\\x27]([^\\x22\\x27]+)[\\x22\\x27]", (src / "setup.py").read_text())
    if m: name = m.group(1)
print(name.strip())
PY
)
echo "[container] Detected repo package name: ${{PKG_NAME:-<unknown>}}"
if [ -n "$PKG_NAME" ]; then
    /tmp/build_venv/bin/pip uninstall --quiet -y "$PKG_NAME" || true
fi

# Install optional extra test deps (e.g. pytest plugins)
if [ -n "{extra_str}" ]; then
    /tmp/build_venv/bin/pip install --quiet {extra_str}
fi

# Copy third-party site-packages out to mounted host dir (skip pip/setuptools/wheel)
python3 - <<'PY'
import pathlib, shutil
src = pathlib.Path('/tmp/build_venv/lib/python3.11/site-packages')
dst = pathlib.Path('/out_site')
skip_prefixes = ('pip', 'setuptools', 'wheel', '_distutils_hack', 'pkg_resources', 'distutils-precedence')
for item in src.iterdir():
    if item.name.startswith(skip_prefixes) or item.name == '__pycache__':
        continue
    target = dst / item.name
    if item.is_dir():
        shutil.copytree(item, target, dirs_exist_ok=True)
    else:
        shutil.copy2(item, target)
print('[container] Exported', len(list(dst.iterdir())), 'entries to site-packages')
PY
"""

    print(f"[venv] Building Linux arm64 deps for {key} inside {image}...")
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{repo_dir}:/repo:ro",
            "-v",
            f"{site_pkgs}:/out_site:rw",
            image,
            "bash",
            "-c",
            install_script,
        ],
        check=True,
    )

    marker.write_text(f"repo={swesmith_repo}\nimage={image}\n", encoding="utf-8")
    _chmod_world_readable(venv_dir)
    print(f"[venv] Ready: {venv_dir}")
    return venv_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Linux arm64 dependency venv for SWE-smith repos")
    parser.add_argument("repos", nargs="+", help="SWE-smith repo slugs, e.g. swesmith/pallets__click.fde47b4b")
    parser.add_argument("--extra", nargs="*", default=[], help="Extra pip packages (e.g. pytest-mock)")
    parser.add_argument("--force", action="store_true", help="Rebuild venv even if cached")
    args = parser.parse_args()
    for repo in args.repos:
        build_repo_venv(repo, extra_deps=args.extra, force=args.force)


if __name__ == "__main__":
    main()
