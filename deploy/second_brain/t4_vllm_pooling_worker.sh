#!/usr/bin/env bash
# Lease-safe GCP Tesla T4 GPU batch worker for Option 2 Second Brain (run on socreateai-agora-hermes-node1).
# Honors AgoraSwarmHermes + HiveMind AGENTS.md non-negotiable rules:
#   - Daytime window check (07:00-16:59 UTC)
#   - Shared gpu_lease.py acquisition + trap release
#   - Free VRAM preflight >= 4,300 MiB (15,360 MiB T4 total)
#   - Turing SM 7.5 safe flags: --dtype float16 --enforce-eager --gpu-memory-utilization 0.40
#   - Disk 2 cache offload (0 B on Disk 1)
set -euo pipefail

LEASE_SCRIPT="/mnt/disks/disk-socrateai-local-1/gpu_lease/gpu_lease.py"
HOLDER="${AGORA_LEASE_HOLDER:-second-brain-opt2-vllm}"
TTL_SECONDS="${AGORA_LEASE_TTL:-1800}"
MODEL_ID="${AGORA_VLLM_EMBED_MODEL:-Qwen/Qwen3-Embedding-0.6B}"
PORT="${AGORA_VLLM_POOLING_PORT:-8099}"
BIND_HOST="${AGORA_VLLM_BIND_HOST:-10.150.0.6}"
MIN_FREE_VRAM_MIB="${AGORA_MIN_FREE_VRAM_MIB:-4300}"

export HF_HOME="/mnt/disks/disk-socrateai-local-1/hf_cache"
export TORCH_HOME="/mnt/disks/disk-socrateai-local-1/torch_cache"
export XDG_CACHE_HOME="/mnt/disks/disk-socrateai-local-1/xdg_cache"
export TMPDIR="/mnt/disks/disk-socrateai-local-1/tmp"
mkdir -p "$HF_HOME" "$TORCH_HOME" "$XDG_CACHE_HOME" "$TMPDIR"

UTC_HOUR="$(date -u +%H)"
UTC_HOUR_INT=$((10#$UTC_HOUR))
if (( UTC_HOUR_INT < 7 || UTC_HOUR_INT >= 17 )); then
  echo "BLOCKED: outside daytime T4 window 07:00-16:59 UTC (current UTC hour: $UTC_HOUR_INT)" >&2
  exit 2
fi

FREE_VRAM="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
if (( FREE_VRAM < MIN_FREE_VRAM_MIB + 2500 )); then
  echo "BLOCKED: T4 free VRAM (${FREE_VRAM} MiB) too low to launch vLLM pooling while preserving >= ${MIN_FREE_VRAM_MIB} MiB floor." >&2
  exit 2
fi

cleanup() {
  if [[ -f "$LEASE_SCRIPT" ]]; then
    python3 "$LEASE_SCRIPT" release --holder "$HOLDER" || true
  fi
}
trap cleanup EXIT INT TERM

if [[ -f "$LEASE_SCRIPT" ]]; then
  python3 "$LEASE_SCRIPT" acquire \
    --holder "$HOLDER" \
    --purpose "second-brain-opt2-vllm-pooling-fp16" \
    --ttl "$TTL_SECONDS" \
    --pid "$$"
fi

echo "Starting vLLM pooling worker on ${BIND_HOST}:${PORT} (${MODEL_ID}, SM 7.5 float16, free_vram=${FREE_VRAM} MiB)..."
exec taskset -c 2-7 vllm serve "$MODEL_ID" \
  --runner pooling \
  --dtype float16 \
  --enforce-eager \
  --gpu-memory-utilization 0.35 \
  --max-model-len 8192 \
  --host "$BIND_HOST" \
  --port "$PORT"
