#!/usr/bin/env bash
# Local LiteLLM proxy that serves your ChatGPT subscription as an OpenAI-compatible API.
#
#   scripts/start_litellm_chatgpt.sh login   # one time: device-code sign-in (prints a URL + code)
#   scripts/start_litellm_chatgpt.sh         # start the proxy on 127.0.0.1:4000 (keep it running)
#
# Install once: uv tool install --python 3.12 'litellm[proxy]'
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

LITELLM_PY="$(uv tool dir)/litellm/bin/python"
LITELLM_BIN="$(uv tool dir --bin)/litellm"
AUTH_FILE="${CHATGPT_TOKEN_DIR:-$HOME/.config/litellm/chatgpt}/${CHATGPT_AUTH_FILE:-auth.json}"

if [[ ! -x "$LITELLM_PY" ]]; then
  echo "[error] LiteLLM is not installed. Run: uv tool install --python 3.12 'litellm[proxy]'"
  exit 1
fi

if [[ "${1:-}" == "login" ]]; then
  # After any code request LiteLLM writes a marker-only auth.json and the next login waits
  # silently for up to 5 min. Clear that marker (it never holds a token) so a code prints now.
  if [[ -f "$AUTH_FILE" ]] && "$LITELLM_PY" -c \
      "import json,sys; sys.exit(0 if list(json.load(open(sys.argv[1]))) == ['device_code_requested_at'] else 1)" \
      "$AUTH_FILE"; then
    rm -f "$AUTH_FILE"
  fi
  echo "[info] Requesting a ChatGPT device code (takes a few seconds)..."
  "$LITELLM_PY" -c "from litellm.llms.chatgpt.authenticator import Authenticator; Authenticator().get_access_token()"
  echo "[ok] ChatGPT token saved to $AUTH_FILE"
  exit 0
fi

if [[ ! -f "$AUTH_FILE" ]]; then
  echo "[error] No ChatGPT login found at $AUTH_FILE. Run: scripts/start_litellm_chatgpt.sh login"
  exit 1
fi

# Local-only proxy key, kept in .env next to SANDBOX_TOKEN (.env is gitignored).
if [[ -f "$ROOT_DIR/.env" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.env"
fi
if [[ -z "${LITELLM_MASTER_KEY:-}" ]]; then
  LITELLM_MASTER_KEY="sk-local-$(python3 -c 'import secrets; print(secrets.token_urlsafe(18))')"
  printf 'LITELLM_MASTER_KEY=%s\n' "$LITELLM_MASTER_KEY" >> "$ROOT_DIR/.env"
  chmod 600 "$ROOT_DIR/.env"
  echo "[info] Generated LITELLM_MASTER_KEY in $ROOT_DIR/.env"
fi
export LITELLM_MASTER_KEY

PORT="${LITELLM_PORT:-4000}"
echo "LiteLLM ChatGPT proxy: http://127.0.0.1:${PORT}/v1  (API key = LITELLM_MASTER_KEY in .env)"
# Bind to localhost only: anyone who can reach this port can spend your ChatGPT quota.
exec "$LITELLM_BIN" --config "$ROOT_DIR/scripts/litellm_chatgpt.yaml" --host 127.0.0.1 --port "$PORT"
