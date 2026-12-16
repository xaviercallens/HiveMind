#!/usr/bin/env bash
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# Starts loopback Ollama CPU daemon (127.0.0.1:11434, 0 GPU) and FastAPI JEPA-LeanLM on $PORT.
set -euo pipefail

export CUDA_VISIBLE_DEVICES=""
export OLLAMA_HOST="127.0.0.1:11434"
export OLLAMA_NUM_GPU="0"
export OLLAMA_MODELS="${OLLAMA_MODELS:-/opt/ollama_models}"
export PYTHONPATH="/app/src:${PYTHONPATH:-}"

ollama serve >/tmp/ollama_runtime.log 2>&1 &
OLLAMA_PID=$!

cleanup() {
  kill "$OLLAMA_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

for _ in $(seq 1 60); do
  if curl -sf http://127.0.0.1:11434/api/tags >/dev/null; then
    break
  fi
  sleep 0.5
done

exec python3 /app/scripts/run_jepa_leanlm_endpoint.py --host 0.0.0.0 --port "${PORT:-8080}"
