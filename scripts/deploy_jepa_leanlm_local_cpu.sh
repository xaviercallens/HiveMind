#!/usr/bin/env bash
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# One-command local CPU-only deployment of JEPA-LeanLM (Ollama :11434 + FastAPI :8094)
# for personal Linux/macOS machines and local Antigravity (agy) sessions.
set -euo pipefail

MODEL_PROFILE="auto"
START_FASTAPI=1
PORT_FASTAPI=8094

while [ $# -gt 0 ]; do
  case "$1" in
    --profile)
      MODEL_PROFILE="${2:-auto}"
      shift 2
      ;;
    --no-fastapi)
      START_FASTAPI=0
      shift
      ;;
    --port)
      PORT_FASTAPI="${2:-8094}"
      shift 2
      ;;
    *)
      echo "Usage: $0 [--profile auto|1.5b|7b] [--no-fastapi] [--port 8094]" >&2
      exit 2
      ;;
  esac
done

if [ "$MODEL_PROFILE" = "auto" ]; then
  RAM_GB=8
  if [ -r /proc/meminfo ]; then
    RAM_KB="$(awk '/MemTotal:/ {print $2}' /proc/meminfo)"
    RAM_GB="$((RAM_KB / 1024 / 1024))"
  elif command -v sysctl >/dev/null 2>&1; then
    RAM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 8589934592)"
    RAM_GB="$((RAM_BYTES / 1024 / 1024 / 1024))"
  fi
  if [ "$RAM_GB" -ge 8 ]; then
    MODEL_PROFILE="7b"
  else
    MODEL_PROFILE="1.5b"
  fi
fi

if [ "$MODEL_PROFILE" = "7b" ]; then
  HF_MODEL="hf.co/callensxavier/jepa-leanlm-v3-7b-gguf"
  ALIAS_TAG="jepa-leanlm-7b:v3"
else
  HF_MODEL="hf.co/callensxavier/jepa-leanlm-v3-1.5b-gguf"
  ALIAS_TAG="jepa-leanlm:v3"
fi

if ! command -v ollama >/dev/null 2>&1; then
  echo "Ollama not found. Install from https://ollama.com/download (or: curl -fsSL https://ollama.com/install.sh | sh)" >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES=""
export OLLAMA_HOST="127.0.0.1:11434"
export OLLAMA_NUM_GPU="0"

if ! curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  echo "[1/3] Starting Ollama CPU server on http://127.0.0.1:11434 (OLLAMA_NUM_GPU=0)..."
  nohup ollama serve >/tmp/jepa_leanlm_ollama_cpu.log 2>&1 &
  for _ in $(seq 1 30); do
    curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1 && break
    sleep 0.5
  done
fi

echo "[2/3] Pulling ${HF_MODEL} (profile=${MODEL_PROFILE}) and tagging aliases..."
ollama pull "$HF_MODEL"
ollama cp "$HF_MODEL" "$ALIAS_TAG"
ollama cp "$HF_MODEL" jepa-leanlm:latest
ollama cp "$HF_MODEL" jepa-leanlm:v2

echo "[3/3] Ollama CPU ready with tags:"
ollama list | grep -E "NAME|jepa-leanlm" || true

if [ "$START_FASTAPI" = "1" ]; then
  REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
  echo "Starting FastAPI JEPA-LeanLM endpoint on http://127.0.0.1:${PORT_FASTAPI} ..."
  exec python3 "${REPO_ROOT}/scripts/run_jepa_leanlm_endpoint.py" --host 127.0.0.1 --port "${PORT_FASTAPI}"
fi
