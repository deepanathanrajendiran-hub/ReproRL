#!/usr/bin/env bash
set -euo pipefail

# Sync lightweight code + frozen dataset metadata (env/, eval/, train/, data/tasks.jsonl, data/splits.json)
# from Mac -> Colab /root/repro-rl over the cloudflared SSH tunnel.
#
# Usage:
#   ./scripts/colab_sync.sh <COLAB_TRYCLOUDFLARE_HOST>

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <COLAB_TRYCLOUDFLARE_HOST>"
  exit 1
fi

HOST="$1"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

SSH_OPTS=(
  -o "ProxyCommand=cloudflared access ssh --hostname ${HOST}"
  -o ServerAliveInterval=30
  -o ServerAliveCountMax=3
  -o StrictHostKeyChecking=no
  -o UserKnownHostsFile=/dev/null
)

echo "[sync] Packing lightweight code + tasks.jsonl + splits.json..."
tar -czf /tmp/repro_rl_sync.tar.gz \
  env \
  eval \
  train \
  data/tasks.jsonl \
  data/splits.json \
  docs/PREREG.md

echo "[sync] Uploading to root@${HOST}:/root/repro-rl..."
ssh "${SSH_OPTS[@]}" "root@${HOST}" "mkdir -p /root/repro-rl/results"
scp "${SSH_OPTS[@]}" /tmp/repro_rl_sync.tar.gz "root@${HOST}:/tmp/repro_rl_sync.tar.gz"
ssh "${SSH_OPTS[@]}" "root@${HOST}" "tar -xzf /tmp/repro_rl_sync.tar.gz -C /root/repro-rl && rm -f /tmp/repro_rl_sync.tar.gz && ls -la /root/repro-rl"
rm -f /tmp/repro_rl_sync.tar.gz

echo ""
echo "[done] Synced to /root/repro-rl on Colab!"
echo "If /root/rlvr_venv is not installed on this fresh runtime yet, run inside Colab tmux:"
echo "  uv venv --python 3.12 /root/rlvr_venv && uv pip install --python /root/rlvr_venv/bin/python vllm transformers httpx"
echo ""
echo "Then run the Pass@8 Headroom Gate on all 60 val tasks:"
echo "  cd /root/repro-rl && PYTHONPATH=. SANDBOX_URL=http://127.0.0.1:8000 SANDBOX_TOKEN=<TOKEN> \\"
echo "    /root/rlvr_venv/bin/python -u -m eval.headroom_gate --backend vllm --split val --group-size 8 --batch-size 4 --out results/headroom_gate_val.json"
