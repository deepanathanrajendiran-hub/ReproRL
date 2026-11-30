#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if ! docker info >/dev/null 2>&1; then
  echo "[error] Docker daemon is not reachable. Start Colima first: colima start --cpu 6 --memory 8"
  exit 1
fi

if ! docker image inspect "${SANDBOX_IMAGE:-multi-rl-sandbox:latest}" >/dev/null 2>&1; then
  echo "[info] Building native sandbox image (${SANDBOX_IMAGE:-multi-rl-sandbox:latest})..."
  docker build -t "${SANDBOX_IMAGE:-multi-rl-sandbox:latest}" "$ROOT_DIR/sandbox_image"
fi

# Persist a stable local token in .env so you don't have to re-copy it on restart.
if [[ -z "${SANDBOX_TOKEN:-}" ]]; then
  if [[ -f "$ROOT_DIR/.env" ]]; then
    # shellcheck disable=SC1091
    source "$ROOT_DIR/.env"
  fi
fi

if [[ -z "${SANDBOX_TOKEN:-}" ]]; then
  SANDBOX_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')"
  printf 'SANDBOX_TOKEN=%s\n' "$SANDBOX_TOKEN" > "$ROOT_DIR/.env"
  chmod 600 "$ROOT_DIR/.env"
  echo "[info] Generated new SANDBOX_TOKEN in $ROOT_DIR/.env"
fi

export SANDBOX_TOKEN
export SANDBOX_PORT="${SANDBOX_PORT:-8000}"
export SANDBOX_MAX_CONCURRENT="${SANDBOX_MAX_CONCURRENT:-16}"
export PYTHONPATH="$ROOT_DIR"

echo ""
echo "=================================================================="
echo "Mac Docker Sandbox Server (protected by caffeinate -i)"
echo "  URL:   http://127.0.0.1:${SANDBOX_PORT}"
echo "  TOKEN: ${SANDBOX_TOKEN}"
echo "=================================================================="
echo ""
echo "Keep this terminal open. In another Mac terminal, connect to Colab with:"
echo "  ssh -o ProxyCommand=\"cloudflared access ssh --hostname <COLAB_HOST>\" \\"
echo "      -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \\"
echo "      -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \\"
echo "      -R ${SANDBOX_PORT}:localhost:${SANDBOX_PORT} \\"
echo "      root@<COLAB_HOST>"
echo ""

# Checklist 2.4: prevent macOS idle sleep from killing the reverse tunnel mid-training.
exec caffeinate -i uv run python mac_sandbox/server.py
