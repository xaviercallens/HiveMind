#!/usr/bin/env bash
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# Turnkey HiveMind Producer Shield + Agent launcher for a local NVIDIA RTX 2070 (8 GiB, Turing sm_75).
#
# Enforces all Dec 27-28 parity & safety lessons:
#   - OLLAMA_CONTEXT_LENGTH=8192 (prevents silent 4,096-token truncation on Ollama's OpenAI endpoint; PR #1318/#1323)
#   - OLLAMA_MAX_LOADED_MODELS=1 (prevents 8 GiB VRAM thrashing across 7B/8B tiers)
#   - --min-free-vram-mib 1536 (keeps <= 6,656 MiB active so desktop/WDDM/display stays safe)
#   - Loopback-only shield (127.0.0.1:8787) with Bearer token; point your HTTPS tunnel at :8787, never :11434
#   - Credentials read from env ONLY (HIVEMIND_API_KEY, HIVEMIND_ENDPOINT_TOKEN); never passed on CLI
#
# Usage:
#   export HIVEMIND_API_KEY="hm-..."
#   export HIVEMIND_ENDPOINT_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
#   export HIVEMIND_PUBLIC_ENDPOINT="https://rtx2070.example.com"
#   bash deploy/rtx2070/start_rtx2070_hivemind_node.sh --profile coder
#   bash deploy/rtx2070/start_rtx2070_hivemind_node.sh --profile sub4gb --dry-run

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
GATEWAY_URL="${HIVEMIND_GATEWAY_URL:-https://hivemind-openrouter-1003063861791.us-central1.run.app}"
PUBLIC_ENDPOINT="${HIVEMIND_PUBLIC_ENDPOINT:-}"
OLLAMA_URL="${OLLAMA_LOCAL_URL:-http://127.0.0.1:11434}"
SHIELD_HOST="127.0.0.1"
SHIELD_PORT="${HIVEMIND_SHIELD_PORT:-8787}"
CONTEXT_TOKENS="${OLLAMA_CONTEXT_LENGTH:-8192}"
GPU_VRAM_MIB=8192
MIN_FREE_VRAM_MIB=1536
MAX_CONCURRENT=1
CONTROL_STATE_FILE="${HIVEMIND_CONTROL_STATE_FILE:-$HOME/.hivemind/rtx2070_control_state.json}"
PROFILE="coder"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)
      PROFILE="${2:?missing value for --profile}"
      shift 2
      ;;
    --gateway)
      GATEWAY_URL="${2:?missing value for --gateway}"
      shift 2
      ;;
    --endpoint)
      PUBLIC_ENDPOINT="${2:?missing value for --endpoint}"
      shift 2
      ;;
    --port)
      SHIELD_PORT="${2:?missing value for --port}"
      shift 2
      ;;
    --context-tokens)
      CONTEXT_TOKENS="${2:?missing value for --context-tokens}"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      sed -n '3,22p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

export OLLAMA_CONTEXT_LENGTH="$CONTEXT_TOKENS"
export OLLAMA_MAX_LOADED_MODELS=1

declare -a ALLOW_ARGS=()
declare -a MODEL_ARGS=()
COST_PER_1K="0.4"
CAPACITY_1K="50"

case "$PROFILE" in
  coder)
    # Fits cleanly <= 5.1 GiB at 8,192 ctx; supports HiveMind coder & GWAYA ladder tiers
    ALLOW_ARGS=(--allow-model "qwen2.5-coder:7b-instruct" --allow-model "qwen2.5-coder:3b-instruct")
    MODEL_ARGS=(--model "coder=qwen2.5-coder:7b-instruct" --model "coder-lite=qwen2.5-coder:3b-instruct")
    COST_PER_1K="0.4"
    CAPACITY_1K="50"
    ;;
  sub4gb)
    # Sub-4GB reasoning + cross-family judge profile (PR #1303, <= 3.1 GiB)
    ALLOW_ARGS=(--allow-model "qwen3:4b" --allow-model "smollm3:3b")
    MODEL_ARGS=(--model "coder-lite=qwen3:4b" --model "gemma-core=smollm3:3b")
    COST_PER_1K="0.2"
    CAPACITY_1K="55"
    ;;
  qwen35)
    # Qwen3 8B hybrid thinking/non-thinking core (PR #1316 reasoning_effort=none, <= 5.6 GiB)
    ALLOW_ARGS=(--allow-model "qwen3:8b")
    MODEL_ARGS=(--model "qwen35-core=qwen3:8b")
    COST_PER_1K="0.4"
    CAPACITY_1K="50"
    ;;
  *)
    echo "Unsupported --profile '$PROFILE' (expected: coder | sub4gb | qwen35)" >&2
    exit 2
    ;;
esac

if [[ "$CONTEXT_TOKENS" -lt 4096 ]]; then
  echo "Refusing --context-tokens $CONTEXT_TOKENS < 4096 (8192 recommended for dogfood parity)." >&2
  exit 2
fi

SHIELD_CMD=(
  python3 "$REPO_ROOT/scripts/hivemind_producer_shield.py"
  --upstream "$OLLAMA_URL"
  --host "$SHIELD_HOST"
  --port "$SHIELD_PORT"
  --max-concurrent "$MAX_CONCURRENT"
  --control-state-file "$CONTROL_STATE_FILE"
  "${ALLOW_ARGS[@]}"
)

AGENT_CMD=(
  python3 "$REPO_ROOT/scripts/hivemind_producer_agent.py"
  --gateway "$GATEWAY_URL"
  --endpoint "${PUBLIC_ENDPOINT:-https://REPLACE_WITH_YOUR_HTTPS_TUNNEL}"
  --local-endpoint "$OLLAMA_URL"
  --execution-class gpu
  --cost-per-1k "$COST_PER_1K"
  --capacity-1k "$CAPACITY_1K"
  --context-tokens "$CONTEXT_TOKENS"
  --gpu-vram-mib "$GPU_VRAM_MIB"
  --min-free-vram-mib "$MIN_FREE_VRAM_MIB"
  --control-state-file "$CONTROL_STATE_FILE"
  --sync-remote-config
  "${MODEL_ARGS[@]}"
)

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[DRY-RUN] RTX 2070 HiveMind Producer Profile: $PROFILE"
  echo "[DRY-RUN] OLLAMA_CONTEXT_LENGTH=$OLLAMA_CONTEXT_LENGTH OLLAMA_MAX_LOADED_MODELS=$OLLAMA_MAX_LOADED_MODELS"
  echo "[DRY-RUN] VRAM guard: total=${GPU_VRAM_MIB}MiB min_free=${MIN_FREE_VRAM_MIB}MiB usable<=6656MiB"
  printf '[DRY-RUN] Shield:'; printf ' %q' "${SHIELD_CMD[@]}"; echo
  printf '[DRY-RUN] Agent :'; printf ' %q' "${AGENT_CMD[@]}"; echo
  exit 0
fi

# Live pre-flight checks (fail closed)
: "${HIVEMIND_API_KEY:?Set HIVEMIND_API_KEY in environment (hm-...) before starting}"
: "${HIVEMIND_ENDPOINT_TOKEN:?Set HIVEMIND_ENDPOINT_TOKEN (>=16 chars) in environment before starting}"
if [[ -z "$PUBLIC_ENDPOINT" || "$PUBLIC_ENDPOINT" != https://* ]]; then
  echo "Set HIVEMIND_PUBLIC_ENDPOINT (or --endpoint) to a valid https:// tunnel URL pointing to 127.0.0.1:${SHIELD_PORT}" >&2
  exit 2
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
  FREE_MIB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
  echo "[PREFLIGHT] GPU='$GPU_NAME' free_vram=${FREE_MIB}MiB (floor=${MIN_FREE_VRAM_MIB}MiB)"
  if [[ "$FREE_MIB" -lt "$MIN_FREE_VRAM_MIB" ]]; then
    echo "Refusing start: free VRAM ${FREE_MIB}MiB < ${MIN_FREE_VRAM_MIB}MiB floor." >&2
    exit 1
  fi
else
  echo "Refusing live GPU start: nvidia-smi not found (use --dry-run on CPU)." >&2
  exit 1
fi

mkdir -p "$(dirname "$CONTROL_STATE_FILE")"
chmod 700 "$(dirname "$CONTROL_STATE_FILE")"

echo "[START] Launching HiveMind Producer Shield on ${SHIELD_HOST}:${SHIELD_PORT} (profile=${PROFILE})..."
"${SHIELD_CMD[@]}" &
SHIELD_PID=$!
trap 'kill "$SHIELD_PID" 2>/dev/null || true' EXIT INT TERM
sleep 2

echo "[START] Launching HiveMind Producer Agent -> ${GATEWAY_URL} (context_tokens=${CONTEXT_TOKENS})..."
exec "${AGENT_CMD[@]}"
