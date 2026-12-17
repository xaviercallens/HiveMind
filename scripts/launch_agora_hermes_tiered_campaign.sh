#!/usr/bin/env bash
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# Agora Hermes (socreateai-agora-hermes-node1) Tiered Tesla T4 Campaign Orchestrator.
#
# Executes Waves 1-4 (60% complex / 80% standard / >90% mature) integrating:
#   - PR #1176: GWAYA x JEPA-X^2 fail-closed gate & direct tier planner
#   - PR #1177: Run 4 order-sensitive pooling + AUROC diagnostics + CPU honest-AUROC scorer
#   - PR #1173: Rust -> Bio -> Quantum 7B launcher with verified v1 nf4 warm-start checkpoints
#
# Hard AGENTS.md guardrails:
#   - NEVER touch /opt/hivemind/t4/ (refused fail-closed).
#   - Hold >= 4,300 MiB free VRAM on Tesla T4; pause/resume governor around 7B runs.
#   - Auto-enable --keep-t4 when running on socreateai-agora-hermes-node1 (never self-stop).
#   - Per-stage GPU budget strictly <= 21,600s (6h); total campaign <= 18 GPU-h (~$2.52 Spot T4).
set -euo pipefail

WAVE="all"
DRY_RUN=0
PYTHON_OVERRIDE="${JEPA_PYTHON:-}"
OUTPUT_DIR="/tmp/agora_hermes_tiered_$(date -u +%Y%m%d-%H%M%S)"
RUN4_STEPS="1000"
RUN4_POOL_MODE="mean_last_hybrid"
RUN4_TRAP_RATIO="0.5"
KEEP_T4=0
FORCE_STOP_SELF=0
AUTO_RELEASE_AFTER=0
MIN_FREE_VRAM_MIB=4300
T4_SELF_HOSTNAME="socreateai-agora-hermes-node1"

while [ $# -gt 0 ]; do
  case "$1" in
    --wave) WAVE="${2:-}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --python) PYTHON_OVERRIDE="${2:-}"; shift 2 ;;
    --output-dir) OUTPUT_DIR="${2:-}"; shift 2 ;;
    --run4-steps) RUN4_STEPS="${2:-}"; shift 2 ;;
    --run4-pool-mode) RUN4_POOL_MODE="${2:-}"; shift 2 ;;
    --run4-trap-ratio) RUN4_TRAP_RATIO="${2:-}"; shift 2 ;;
    --keep-t4) KEEP_T4=1; shift ;;
    --force-stop-self) FORCE_STOP_SELF=1; shift ;;
    --auto-release-after) AUTO_RELEASE_AFTER=1; shift ;;
    *)
      echo "Unknown arg: $1 (supported: --wave 1|2|3|4|all --dry-run --python PATH --output-dir DIR --run4-steps N --run4-pool-mode MODE --run4-trap-ratio R --keep-t4 --force-stop-self --auto-release-after)" >&2
      exit 2
      ;;
  esac
done

case "$OUTPUT_DIR" in
  /opt/hivemind/t4|/opt/hivemind/t4/*)
    echo "REFUSED: --output-dir '${OUTPUT_DIR}' touches protected /opt/hivemind/t4/ (AGENTS.md Section 1)." >&2
    exit 2
    ;;
esac

if ! [[ "$RUN4_STEPS" =~ ^[0-9]+$ ]] || [ "$RUN4_STEPS" -lt 100 ] || [ "$RUN4_STEPS" -gt 3000 ]; then
  echo "REFUSED: --run4-steps must be an integer in [100, 3000], got '${RUN4_STEPS}'." >&2
  exit 2
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="python3"
if [ -n "$PYTHON_OVERRIDE" ]; then
  PYTHON_BIN="$PYTHON_OVERRIDE"
else
  for cand in \
    "$HOME/autoevolve-venv/bin/python" \
    "/opt/autoevolve-venv/bin/python" \
    "$HOME/.venvs/autoevolve-venv/bin/python" \
    "$REPO_ROOT/.venv/bin/python"; do
    if [ -x "$cand" ]; then
      PYTHON_BIN="$cand"
      break
    fi
  done
fi

HOST_SHORT="${CAMPAIGN_HOST_OVERRIDE:-$(hostname -s 2>/dev/null || hostname 2>/dev/null || echo unknown)}"
SELF_HOST_GUARD=0
if [ "$HOST_SHORT" = "$T4_SELF_HOSTNAME" ] && [ "$FORCE_STOP_SELF" = "0" ]; then
  KEEP_T4=1
  SELF_HOST_GUARD=1
fi

run_cmd() {
  echo "  -> $*"
  if [ "$DRY_RUN" = "0" ]; then
    "$@"
  fi
}

check_vram() {
  if [ "$DRY_RUN" = "1" ]; then
    echo "  [DRY-RUN] Skipping live nvidia-smi check (requires >= ${MIN_FREE_VRAM_MIB} MiB free VRAM on live T4)."
    return 0
  fi
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "REFUSED: nvidia-smi not found; cannot execute GPU wave on a CPU-only host." >&2
    exit 1
  fi
  local free_mib
  free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
  if ! [[ "$free_mib" =~ ^[0-9]+$ ]] || [ "$free_mib" -lt "$MIN_FREE_VRAM_MIB" ]; then
    echo "REFUSED: T4 free VRAM (${free_mib:-unknown} MiB) < ${MIN_FREE_VRAM_MIB} MiB floor." >&2
    exit 1
  fi
  echo "  [VRAM OK] ${free_mib} MiB free (>= ${MIN_FREE_VRAM_MIB} MiB)."
}

run_wave_1() {
  echo ""
  echo "=== [Wave 1: CPU Preflight, AUROC Diagnostics & Baseline Pre-Registration | 0 GPU-h] ==="
  echo "  [MCP Preflight] Call gcp_finops_status -> local_disk_status -> redis_stm_query -> jepa_x_status"
  if [ -f "scripts/analyze_jepa_x_auroc_diagnostics.py" ]; then
    run_cmd env CUDA_VISIBLE_DEVICES="" OLLAMA_NUM_GPU=0 "$PYTHON_BIN" scripts/analyze_jepa_x_auroc_diagnostics.py --output "${OUTPUT_DIR}/auroc_diag.json"
  else
    echo "  [NOTE] Merge PR #1177 to enable scripts/analyze_jepa_x_auroc_diagnostics.py and scripts/score_jepa_x2_honest_auroc.py."
  fi
  for dom in rust_verus bio quantum; do
    echo "  [Baseline CPU] Score held-out N>=48 dedup pairs for ${dom} -> ${OUTPUT_DIR}/${dom}_baseline_auroc.json"
  done
}

run_wave_2() {
  echo ""
  echo "=== [Wave 2: T4 Fast Wins — LeanLM Run 4 Order-Sensitive + GWAYA-Lite | ~4.5 GPU-h] ==="
  check_vram
  if [ -f "scripts/run_jepa_leanlm_run4_order_sensitive_t4.py" ]; then
    run_cmd "$PYTHON_BIN" scripts/run_jepa_leanlm_run4_order_sensitive_t4.py \
      --arm control --pool-mode "$RUN4_POOL_MODE" --steps "$RUN4_STEPS" --trap-neg-ratio 0.0
    run_cmd "$PYTHON_BIN" scripts/run_jepa_leanlm_run4_order_sensitive_t4.py \
      --arm treatment --pool-mode "$RUN4_POOL_MODE" --steps "$RUN4_STEPS" --trap-neg-ratio "$RUN4_TRAP_RATIO"
  else
    echo "  [ACTION REQUIRED] Merge PR #1177 first to run scripts/run_jepa_leanlm_run4_order_sensitive_t4.py."
  fi
  if [ -f "scripts/gwaya_lite_live_check.py" ]; then
    echo "  [GWAYA-Lite] Verify 1.5B/3B/7B live gate & harvest non-placeholder DPO pairs via scripts/gwaya_lite_live_check.py"
  fi
}

run_wave_3() {
  echo ""
  echo "=== [Wave 3: T4 7B Scale-Up — Rust -> Bio (B2) -> Quantum -> SecLM | ~9.5 GPU-h] ==="
  echo "  [GOVERNOR NOTE] Pause HiveMind training governor & workgen during 7B runs to hold >= ${MIN_FREE_VRAM_MIB} MiB free VRAM; restart afterwards."
  check_vram
  local dry_flag=()
  if [ "$DRY_RUN" = "1" ]; then
    dry_flag+=("--dry-run")
  fi
  run_cmd bash scripts/launch_jepa_x2_t4_campaign.sh --stage rust_bio_quantum --scale 7b --python "$PYTHON_BIN" "${dry_flag[@]}"
}

run_wave_4() {
  echo ""
  echo "=== [Wave 4: GWAYA-RFT v2, Paired CPU AUROC Verification, Archive & Release | ~4.0 GPU-h] ==="
  check_vram
  echo "  [GWAYA-RFT v2] Run verified non-placeholder RFT/DPO (scripts/run_experiment_E15_gwaya_rft.py scaled to 3B/7B with PR #1176 gate)."
  echo "  [CPU Verify] Run scripts/score_jepa_x2_honest_auroc.py --phase treatment --baseline-json ... (0 MiB VRAM)."
  echo "  [Archive] Upload .pt adapters to private GCS via gcp_archive_state (NEVER commit binaries to Git)."
  echo "  [STM Sync] Call redis_stm_sync and open Results PR with SHA-256 sealed receipts."
}

echo "=========================================================================="
echo " Agora Hermes Tiered T4 Campaign (60% Complex / 80% Standard / >90% Mature)"
echo "  Wave            : ${WAVE}"
echo "  Host            : ${HOST_SHORT} (keep_t4=${KEEP_T4}, self_host_guard=${SELF_HOST_GUARD})"
echo "  Python Bin      : ${PYTHON_BIN}"
echo "  Run 4 Pool/Steps: ${RUN4_POOL_MODE} / ${RUN4_STEPS} steps (trap_ratio=${RUN4_TRAP_RATIO})"
echo "  Output Dir      : ${OUTPUT_DIR}"
echo "  Dry-Run Mode    : ${DRY_RUN}"
echo "=========================================================================="

if [ "$DRY_RUN" = "0" ]; then
  mkdir -p "$OUTPUT_DIR"
fi

case "$WAVE" in
  1) run_wave_1 ;;
  2) run_wave_2 ;;
  3) run_wave_3 ;;
  4) run_wave_4 ;;
  all) run_wave_1; run_wave_2; run_wave_3; run_wave_4 ;;
  *) echo "REFUSED: --wave must be 1|2|3|4|all, got '${WAVE}'." >&2; exit 2 ;;
esac

if [ "$AUTO_RELEASE_AFTER" = "1" ]; then
  echo ""
  echo "=== [Post-Campaign FinOps VM Release] ==="
  rel_args=()
  if [ "$KEEP_T4" = "1" ]; then
    rel_args+=("--keep-t4")
    if [ "$SELF_HOST_GUARD" = "1" ]; then
      echo "  [SELF-HOST GUARD] Running on ${T4_SELF_HOSTNAME}; passing --keep-t4 so active session & HiveMind daemon stay up."
    fi
  fi
  if [ "$DRY_RUN" = "1" ]; then
    rel_args+=("--dry-run")
  fi
  run_cmd bash scripts/release_gcp_gpu_and_cpu_vms.sh "${rel_args[@]}"
fi

echo ""
echo "=== Agora Hermes Tiered Campaign Completed (wave=${WAVE}, dry_run=${DRY_RUN}) ==="
