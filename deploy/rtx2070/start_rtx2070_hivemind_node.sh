#!/usr/bin/env bash
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# Turnkey HiveMind Producer Shield + Agent launcher for NVIDIA RTX 2070 (8 GiB, Turing sm_75).
# Enforces OLLAMA_CONTEXT_LENGTH=8192 (#1318/#1323), OLLAMA_MAX_LOADED_MODELS=1,
# --min-free-vram-mib 1536 (<=6,656 MiB active), loopback shield :8787, env-only secrets,
# and optional Crowd-v1 (:8791) co-routing via --route-crowd-v1.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
GATEWAY_URL="${HIVEMIND_GATEWAY_URL:-https://hivemind-openrouter-1003063861791.us-central1.run.app}"
PUBLIC_ENDPOINT="${HIVEMIND_PUBLIC_ENDPOINT:-}"
OLLAMA_URL="${OLLAMA_LOCAL_URL:-http://127.0.0.1:11434}"
CROWD_V1_URL="${HIVEMIND_CROWD_V1_URL:-http://127.0.0.1:8791}"
SHIELD_HOST="127.0.0.1"
SHIELD_PORT="${HIVEMIND_SHIELD_PORT:-8787}"
CONTEXT_TOKENS="${OLLAMA_CONTEXT_LENGTH:-8192}"
GPU_VRAM_MIB=8192
MIN_FREE_VRAM_MIB=1536
PINNED_VRAM_MIB="${HIVEMIND_PINNED_VRAM_MIB:-0}"
CONTROL_STATE_FILE="${HIVEMIND_CONTROL_STATE_FILE:-$HOME/.hivemind/rtx2070_control_state.json}"
PROFILE="coder"
ROUTE_CROWD_V1=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile) PROFILE="${2:?missing --profile}"; shift 2 ;;
    --gateway) GATEWAY_URL="${2:?missing --gateway}"; shift 2 ;;
    --endpoint) PUBLIC_ENDPOINT="${2:?missing --endpoint}"; shift 2 ;;
    --port) SHIELD_PORT="${2:?missing --port}"; shift 2 ;;
    --context-tokens) CONTEXT_TOKENS="${2:?missing --context-tokens}"; shift 2 ;;
    --route-crowd-v1) ROUTE_CROWD_V1=1; shift ;;
    --crowd-v1-url) CROWD_V1_URL="${2:?missing --crowd-v1-url}"; ROUTE_CROWD_V1=1; shift 2 ;;
    --pinned-vram-mib) PINNED_VRAM_MIB="${2:?missing --pinned-vram-mib}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) sed -n '3,7p' "$0"; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

export OLLAMA_CONTEXT_LENGTH="$CONTEXT_TOKENS"
export OLLAMA_MAX_LOADED_MODELS=1

declare -a ALLOW_ARGS=() ROUTE_ARGS=() MODEL_ARGS=() ROUTED_UPSTREAM_ARGS=()
COST_PER_1K="0.4" CAPACITY_1K="50"

case "$PROFILE" in
  moe-inference)
    ALLOW_ARGS=(--allow-model "granite3.1-moe:3b" --allow-model "qwen2.5-coder:7b" --allow-model "qwen2.5-coder:3b")
    MODEL_ARGS=(--model "granite-moe=granite3.1-moe:3b" --model "coder=qwen2.5-coder:7b" --model "coder-lite=qwen2.5-coder:3b")
    COST_PER_1K="0.2" CAPACITY_1K="55" ;;
  coder)
    ALLOW_ARGS=(--allow-model "qwen2.5-coder:7b" --allow-model "qwen2.5-coder:3b")
    MODEL_ARGS=(--model "coder=qwen2.5-coder:7b" --model "coder-lite=qwen2.5-coder:3b") ;;
  sub4gb)
    ALLOW_ARGS=(--allow-model "qwen3:4b" --allow-model "smollm3:3b")
    MODEL_ARGS=(--model "coder-lite=qwen3:4b" --model "gemma-core=smollm3:3b")
    COST_PER_1K="0.2" CAPACITY_1K="55" ;;
  qwen35)
    ALLOW_ARGS=(--allow-model "qwen3:8b")
    MODEL_ARGS=(--model "qwen35-core=qwen3:8b") ;;
  *) echo "Unsupported --profile '$PROFILE' (expected: moe-inference | coder | sub4gb | qwen35)" >&2; exit 2 ;;
esac

if [[ "$ROUTE_CROWD_V1" -eq 1 ]]; then
  ALLOW_ARGS+=(--allow-model "hf.co/Vxtzq/Crowd-v1")
  ROUTE_ARGS+=(--route "hf.co/Vxtzq/Crowd-v1=${CROWD_V1_URL}")
  MODEL_ARGS+=(--model "crowd-v1=hf.co/Vxtzq/Crowd-v1")
  ROUTED_UPSTREAM_ARGS+=(--routed-upstream "hf.co/Vxtzq/Crowd-v1=${CROWD_V1_URL}")
  [[ "$PINNED_VRAM_MIB" -eq 0 ]] && PINNED_VRAM_MIB=1200
fi

[[ "$CONTEXT_TOKENS" -ge 4096 ]] || { echo "Refusing --context-tokens $CONTEXT_TOKENS < 4096." >&2; exit 2; }

SHIELD_CMD=(python3 "$REPO_ROOT/scripts/hivemind_producer_shield.py" --upstream "$OLLAMA_URL"
  --host "$SHIELD_HOST" --port "$SHIELD_PORT" --max-concurrent 1
  --control-state-file "$CONTROL_STATE_FILE" "${ALLOW_ARGS[@]}" "${ROUTE_ARGS[@]}")

AGENT_CMD=(python3 "$REPO_ROOT/scripts/hivemind_producer_agent.py" --gateway "$GATEWAY_URL"
  --endpoint "${PUBLIC_ENDPOINT:-https://REPLACE_WITH_YOUR_HTTPS_TUNNEL}" --local-endpoint "$OLLAMA_URL"
  --execution-class gpu --cost-per-1k "$COST_PER_1K" --capacity-1k "$CAPACITY_1K"
  --context-tokens "$CONTEXT_TOKENS" --gpu-vram-mib "$GPU_VRAM_MIB"
  --pinned-vram-mib "$PINNED_VRAM_MIB" --min-free-vram-mib "$MIN_FREE_VRAM_MIB"
  --control-state-file "$CONTROL_STATE_FILE" --sync-remote-config
  "${MODEL_ARGS[@]}" "${ROUTED_UPSTREAM_ARGS[@]}")

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[DRY-RUN] RTX 2070 Profile=$PROFILE RouteCrowdV1=$ROUTE_CROWD_V1 PinnedMiB=$PINNED_VRAM_MIB"
  echo "[DRY-RUN] OLLAMA_CONTEXT_LENGTH=$OLLAMA_CONTEXT_LENGTH OLLAMA_MAX_LOADED_MODELS=$OLLAMA_MAX_LOADED_MODELS"
  printf '[DRY-RUN] Shield:'; printf ' %q' "${SHIELD_CMD[@]}"; echo
  printf '[DRY-RUN] Agent :'; printf ' %q' "${AGENT_CMD[@]}"; echo
  exit 0
fi

: "${HIVEMIND_API_KEY:?Set HIVEMIND_API_KEY in environment}"
: "${HIVEMIND_ENDPOINT_TOKEN:?Set HIVEMIND_ENDPOINT_TOKEN in environment}"
[[ -n "$PUBLIC_ENDPOINT" && "$PUBLIC_ENDPOINT" == https://* ]] || { echo "Set https:// HIVEMIND_PUBLIC_ENDPOINT" >&2; exit 2; }
command -v nvidia-smi >/dev/null 2>&1 || { echo "Refusing live GPU start: nvidia-smi not found." >&2; exit 1; }
FREE_MIB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
[[ "$FREE_MIB" -ge "$MIN_FREE_VRAM_MIB" ]] || { echo "Refusing start: free VRAM ${FREE_MIB}MiB < ${MIN_FREE_VRAM_MIB}MiB." >&2; exit 1; }

mkdir -p "$(dirname "$CONTROL_STATE_FILE")" && chmod 700 "$(dirname "$CONTROL_STATE_FILE")"
"${SHIELD_CMD[@]}" &
SHIELD_PID=$!
trap 'kill "$SHIELD_PID" 2>/dev/null || true' EXIT INT TERM
sleep 2
exec "${AGENT_CMD[@]}"
