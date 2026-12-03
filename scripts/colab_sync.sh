#!/usr/bin/env bash
set -euo pipefail

# Sync lightweight code + frozen dataset metadata (env/, eval/, train/, data/tasks.jsonl, data/splits.json)
# from Mac -> Colab /root/repro-rl.
#
# Supports BOTH:
#   1. Official google-colab-cli session name:  ./scripts/colab_sync.sh repro
#   2. Legacy cloudflared hostname:             ./scripts/colab_sync.sh foo.trycloudflare.com

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <COLAB_SESSION_NAME | COLAB_TRYCLOUDFLARE_HOST>"
  exit 1
fi

TARGET="$1"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ "$TARGET" == *.trycloudflare.com ]]; then
  PROXY_CMD="cloudflared access ssh --hostname ${TARGET}"
  SSH_HOST="root@${TARGET}"
else
  COLAB_BIN="${COLAB_BIN:-$(command -v colab || echo "$HOME/.local/bin/colab")}"
  PROXY_CMD="${COLAB_BIN} ssh --proxy-mode -s ${TARGET}"
  SSH_HOST="root@colab-${TARGET}"
fi

SSH_OPTS=(
  -o "ProxyCommand=${PROXY_CMD}"
  -o ServerAliveInterval=30
  -o ServerAliveCountMax=3
  -o StrictHostKeyChecking=no
  -o UserKnownHostsFile=/dev/null
)

echo "[sync] Packing lightweight code + tasks.jsonl + splits.json (+ sft_verified_train.jsonl if present)..."
SYNC_ITEMS=(env eval train data/tasks.jsonl data/splits.json docs/PREREG.md)
if [[ -f data/sft_verified_train.jsonl ]]; then
  SYNC_ITEMS+=(data/sft_verified_train.jsonl)
fi
if [[ -f data/sft_train_v2.jsonl ]]; then
  SYNC_ITEMS+=(data/sft_train_v2.jsonl)
fi
tar -czf /tmp/repro_rl_sync.tar.gz "${SYNC_ITEMS[@]}"

echo "[sync] Uploading to ${SSH_HOST}:/root/repro-rl..."
ssh "${SSH_OPTS[@]}" "${SSH_HOST}" "mkdir -p /root/repro-rl/results"
scp "${SSH_OPTS[@]}" /tmp/repro_rl_sync.tar.gz "${SSH_HOST}:/tmp/repro_rl_sync.tar.gz"
ssh "${SSH_OPTS[@]}" "${SSH_HOST}" "tar -xzf /tmp/repro_rl_sync.tar.gz -C /root/repro-rl && rm -f /tmp/repro_rl_sync.tar.gz && ls -la /root/repro-rl"
rm -f /tmp/repro_rl_sync.tar.gz

echo ""
echo "[done] Synced to /root/repro-rl on Colab (${TARGET})!"
