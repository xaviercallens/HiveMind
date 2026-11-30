#!/usr/bin/env bash
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# Tonight Tesla T4 GPU Runner for Lean 4 JEPA-LLM (FLT + Alpöge/Anthropic RH + OpenAI Navier-Stokes/Euler/TenProofs + PNT+)
# Enforces 100% Disk 2 (/mnt/disks/disk-socrateai-local-1) storage offload to protect Disk 1 (/) and respects T4 >= 4,300 MiB VRAM floor.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DISK2_JEPA_ROOT="/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa"
DISK2_CACHE_ROOT="${DISK2_JEPA_ROOT}/cache_offload"

mkdir -p \
  "${DISK2_CACHE_ROOT}/tmp" \
  "${DISK2_CACHE_ROOT}/hf_home" \
  "${DISK2_CACHE_ROOT}/torch_home" \
  "${DISK2_CACHE_ROOT}/xdg_cache" \
  "${DISK2_CACHE_ROOT}/uv_cache" \
  "${DISK2_CACHE_ROOT}/cargo_target" \
  "${DISK2_CACHE_ROOT}/lake_cache" \
  "${DISK2_CACHE_ROOT}/olean_overlays"

export TMPDIR="${DISK2_CACHE_ROOT}/tmp"
export TEMP="${DISK2_CACHE_ROOT}/tmp"
export TMP="${DISK2_CACHE_ROOT}/tmp"
export HF_HOME="${DISK2_CACHE_ROOT}/hf_home"
export TORCH_HOME="${DISK2_CACHE_ROOT}/torch_home"
export XDG_CACHE_HOME="${DISK2_CACHE_ROOT}/xdg_cache"
export UV_CACHE_DIR="${DISK2_CACHE_ROOT}/uv_cache"
export CARGO_TARGET_DIR="${DISK2_CACHE_ROOT}/cargo_target"
export LAKE_CACHE_DIR="${DISK2_CACHE_ROOT}/lake_cache"
export HIVEMIND_LEAN4_OLEAN_OVERLAY_DIR="${DISK2_CACHE_ROOT}/olean_overlays"

PY_BIN="/mnt/disks/disk-socrateai-local-1/offload_from_boot/autoevolve-venv/bin/python3.11"

echo "[tonight-t4] Disk 1 (/) and Disk 2 (/mnt/disks/disk-socrateai-local-1) free space:"
df -h / /mnt/disks/disk-socrateai-local-1

echo "[tonight-t4] Executing leased Tesla T4 GPU Lean 4 JEPA-LLM run (outputs offloaded to ${DISK2_JEPA_ROOT})..."
cd "${REPO_ROOT}"
python3 scripts/t4_gpu_lease.py run --need-mib 2500 --wait-s 300 -- \
  "${PY_BIN}" scripts/run_lean4_jepa_llm_t4.py \
  --output-dir "${DISK2_JEPA_ROOT}" \
  --max-flt-pairs "${MAX_FLT_PAIRS:-600}" \
  --max-ns-pairs "${MAX_NS_PAIRS:-300}" \
  --max-euler-pairs "${MAX_EULER_PAIRS:-300}" \
  --max-openai-math-pairs "${MAX_OPENAI_MATH_PAIRS:-400}" \
  --max-alpoge-rh-pairs "${MAX_ALPOGE_RH_PAIRS:-400}" \
  --max-openai-ten-proofs-pairs "${MAX_OPENAI_TEN_PROOFS_PAIRS:-250}" \
  --max-pnt-robin-pairs "${MAX_PNT_ROBIN_PAIRS:-250}" \
  --max-physlib-pairs "${MAX_PHYSLIB_PAIRS:-200}" \
  --max-tnlean-pairs "${MAX_TNLEAN_PAIRS:-200}" \
  --max-atlas-pairs "${MAX_ATLAS_PAIRS:-200}" \
  --max-slt-quantum-pairs "${MAX_SLT_QUANTUM_PAIRS:-100}" \
  --steps "${STEPS:-36}" \
  --batch-size "${BATCH_SIZE:-16}" \
  --receipt-out "${DISK2_JEPA_ROOT}/LEAN4_JEPA_LLM_TONIGHT_T4_RECEIPT.json"
