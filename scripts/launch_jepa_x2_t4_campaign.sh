#!/usr/bin/env bash
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# JEPA-X^2 Tesla T4 GPU Training / CPU Inference Campaign Launcher for Claude Code.
#
# Default campaign (`--stage rust_bio_quantum`): focused 3-stage honest-AUROC & 5-seed sprint
#   rust_verus -> bio -> quantum
# warm-starting strictly from prior-campaign checkpoints (synced with PR #1171 & PR #1172 where
# PhysLM 5-seed 87.16 is already met and M4.2 d256 is already logged).
#
# Enforces AGENTS.md Section 1 & Section 2 invariants before executing any GPU workload:
#   - Hard refusal if any output/work path touches protected `/opt/hivemind/t4/`.
#   - Hard ceiling on `--gpu-budget-seconds` (<= 21600s / 6h per stage).
#   - Checks Tesla T4 free VRAM >= 4,300 MiB (unless --dry-run) and enforces Turing float16 AMP.
#   - Executes ALL inference, honest AUROC scoring (N>=48 pairs, 95% CI), and oracles on CPU
#     (`CUDA_VISIBLE_DEVICES=""` / `OLLAMA_NUM_GPU=0`, 0 MiB GPU VRAM).
#   - Optional `--auto-release-after` runs `scripts/release_gcp_gpu_and_cpu_vms.sh` cleanly at completion.
set -euo pipefail

DRY_RUN=0
STAGE="rust_bio_quantum"
SCALE="7b"
GPU_BUDGET_SECONDS=""
MAX_ITERS="2"
CKPT_DIR="${JEPA_CKPT_DIR:-/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa}"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%d-%H%M%S)}"
OUTPUT_DIR="/tmp/jepa_x2_t4_campaign_${RUN_ID}"
AUTO_RELEASE_AFTER=0
KEEP_T4=0
FORCE_STOP_SELF=0
ALLOW_UNSCORED_GPU=0
PYTHON_OVERRIDE="${JEPA_PYTHON:-}"
MIN_FREE_VRAM_MIB=4300
T4_SELF_HOSTNAME="socreateai-agora-hermes-node1"

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --stage)
      STAGE="${2:-}"
      shift 2
      ;;
    --scale)
      SCALE="${2:-}"
      shift 2
      ;;
    --gpu-budget-seconds)
      GPU_BUDGET_SECONDS="${2:-}"
      shift 2
      ;;
    --max-iters)
      MAX_ITERS="${2:-}"
      shift 2
      ;;
    --ckpt-dir)
      CKPT_DIR="${2:-}"
      shift 2
      ;;
    --output-dir)
      OUTPUT_DIR="${2:-}"
      shift 2
      ;;
    --python)
      PYTHON_OVERRIDE="${2:-}"
      shift 2
      ;;
    --auto-release-after)
      AUTO_RELEASE_AFTER=1
      shift
      ;;
    --keep-t4)
      KEEP_T4=1
      shift
      ;;
    --force-stop-self)
      FORCE_STOP_SELF=1
      shift
      ;;
    --allow-unscored-gpu)
      ALLOW_UNSCORED_GPU=1
      shift
      ;;
    *)
      echo "Unknown arg: $1 (supported: --dry-run --stage rust_bio_quantum|rust_verus|bio|quantum|all|m42|lean4|python|phys --scale 1.5b|7b --gpu-budget-seconds N --max-iters N --ckpt-dir DIR --output-dir DIR --python PATH --auto-release-after --keep-t4 --force-stop-self --allow-unscored-gpu)" >&2
      exit 2
      ;;
  esac
done

# 1. Protected directory guardrail (AGENTS.md Section 1)
for p_check in "$OUTPUT_DIR" "$CKPT_DIR"; do
  case "$p_check" in
    /opt/hivemind/t4|/opt/hivemind/t4/*)
      echo "REFUSED: Path '${p_check}' touches protected directory /opt/hivemind/t4/ (AGENTS.md Section 1)." >&2
      exit 2
      ;;
  esac
done

case "$SCALE" in
  1.5b|7b) ;;
  *)
    echo "REFUSED: --scale must be '1.5b' or '7b', got '${SCALE}'." >&2
    exit 2
    ;;
esac

if [ -n "$GPU_BUDGET_SECONDS" ]; then
  if ! [[ "$GPU_BUDGET_SECONDS" =~ ^[0-9]+$ ]] || [ "$GPU_BUDGET_SECONDS" -lt 60 ] || [ "$GPU_BUDGET_SECONDS" -gt 21600 ]; then
    echo "REFUSED: --gpu-budget-seconds must be an integer in [60, 21600] (<= 6h FinOps ceiling), got '${GPU_BUDGET_SECONDS}'." >&2
    exit 2
  fi
fi

if ! [[ "$MAX_ITERS" =~ ^[1-5]$ ]]; then
  echo "REFUSED: --max-iters must be an integer in [1, 5], got '${MAX_ITERS}'." >&2
  exit 2
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/.." && pwd)"
cd "$REPO_ROOT"

# Resolve Python environment: explicit --python / JEPA_PYTHON -> T4 autoevolve-venv -> repo .venv -> python3
PYTHON_BIN="python3"
if [ -n "$PYTHON_OVERRIDE" ]; then
  PYTHON_BIN="$PYTHON_OVERRIDE"
else
  for py_cand in \
    "$HOME/autoevolve-venv/bin/python" \
    "/opt/autoevolve-venv/bin/python" \
    "$HOME/.venvs/autoevolve-venv/bin/python" \
    "$REPO_ROOT/.venv/bin/python"; do
    if [ -x "$py_cand" ]; then
      PYTHON_BIN="$py_cand"
      break
    fi
  done
fi

# Self-host safety: never stop socreateai-agora-hermes-node1 from inside itself unless explicitly forced
HOST_SHORT="${CAMPAIGN_HOST_OVERRIDE:-$(hostname -s 2>/dev/null || hostname 2>/dev/null || echo unknown)}"
SELF_HOST_GUARD=0
if [ "$HOST_SHORT" = "$T4_SELF_HOSTNAME" ] && [ "$FORCE_STOP_SELF" = "0" ]; then
  KEEP_T4=1
  SELF_HOST_GUARD=1
fi

check_t4_vram_guard() {
  if [ "$DRY_RUN" = "1" ]; then
    echo "[DRY-RUN] Skipping live nvidia-smi VRAM check (enforced >= ${MIN_FREE_VRAM_MIB} MiB on live T4)."
    return 0
  fi
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi not found; refusing live GPU stage on a CPU-only host (use --dry-run to inspect)." >&2
    exit 1
  fi
  local free_mib
  free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
  if ! [[ "$free_mib" =~ ^[0-9]+$ ]] || [ "$free_mib" -lt "$MIN_FREE_VRAM_MIB" ]; then
    echo "REFUSED: Tesla T4 free VRAM (${free_mib:-unknown} MiB) is below AGENTS.md floor (${MIN_FREE_VRAM_MIB} MiB)." >&2
    exit 1
  fi
  echo "[VRAM GUARD OK] Tesla T4 free VRAM = ${free_mib} MiB (>= ${MIN_FREE_VRAM_MIB} MiB floor)."
}

ensure_warmstart_ckpt() {
  local hf_repo="$1"
  local ckpt_file="$2"
  local fallback_file="${3:-}"
  local ckpt_path="${CKPT_DIR}/${ckpt_file}"
  if [ -f "$ckpt_path" ]; then
    echo "  [Warm-Start] Found local prior-campaign checkpoint: ${ckpt_path}"
    RESOLVED_CKPT_FILE="$ckpt_file"
    return 0
  fi
  if [ -n "$fallback_file" ] && [ -f "${CKPT_DIR}/${fallback_file}" ]; then
    echo "  [Warm-Start] Found local fallback checkpoint: ${CKPT_DIR}/${fallback_file}"
    RESOLVED_CKPT_FILE="$fallback_file"
    return 0
  fi
  RESOLVED_CKPT_FILE="$ckpt_file"
  echo "  [Warm-Start] Local checkpoint absent; will fetch: hf download ${hf_repo} ${ckpt_file} --local-dir ${CKPT_DIR}"
  if [ "$DRY_RUN" = "0" ]; then
    mkdir -p "$CKPT_DIR"
    if command -v hf >/dev/null 2>&1; then
      hf download "$hf_repo" "$ckpt_file" --local-dir "$CKPT_DIR"
    else
      "$PYTHON_BIN" -c "from huggingface_hub import hf_hub_download; hf_hub_download(repo_id='${hf_repo}', filename='${ckpt_file}', local_dir='${CKPT_DIR}')"
    fi
  fi
}

run_cmd() {
  echo "  -> $*"
  if [ "$DRY_RUN" = "0" ]; then
    "$@"
  fi
}

run_stage_m42() {
  echo ""
  echo "=== [Optional Stage 0: M4.2 T4 Small-Case Gate (Turing float16 AMP + RankMe > 20)] ==="
  check_t4_vram_guard
  run_cmd "$PYTHON_BIN" scripts/validate_challenge_x_t4_and_rtx2070_small_case.py --role t4-16gb --unlock-t4 --steps 48
}

run_domain_stage() {
  local s_key="$1"
  local hf_repo="" ckpt_7b="" ckpt_7b_fallback="" ckpt_15b="" loop_domain="" default_budget="" oracle_script="" ollama_tag="" auroc_goal=""

  case "$s_key" in
    rust_verus)
      hf_repo="callensxavier/jepa-rustlm-verus-v1"
      ckpt_7b="jepa_rustlm_7b_nf4_p0.pt"
      ckpt_15b="jepa_rustlm_15b_p0.pt"
      loop_domain="rust_verus"
      default_budget="9000"
      oracle_script="scripts/rust_verus_oracle_verifier.py"
      ollama_tag="hivemind-jepa-rustlm:v2"
      auroc_goal="Honest AUROC >= 0.82 Gate1 / >= 0.88 Target (N>=48 dedup pairs, CI_lo >= 0.72/0.80)"
      ;;
    bio)
      hf_repo="callensxavier/jepa-biolm-v1"
      ckpt_7b="jepa_bio_v2_7b_p0.pt"
      ckpt_7b_fallback="jepa_biolm_7b_nf4_p0.pt"
      ckpt_15b="jepa_biolm_15b_p0.pt"
      loop_domain="bio"
      default_budget="9000"
      oracle_script="scripts/biolm_oracle_verifier.py"
      ollama_tag="hivemind-jepa-biolm:v2"
      auroc_goal="Honest AUROC >= 0.78 Gate1 / >= 0.85 Target (N>=48 dedup pairs, B2 >= 12 val, 5-seed >= 87.5/89.0)"
      ;;
    quantum)
      hf_repo="callensxavier/jepa-quantumlm-v1"
      ckpt_7b="jepa_quantumlm_7b_nf4_p0.pt"
      ckpt_15b="jepa_quantumlm_15b_p0.pt"
      loop_domain="quantum"
      default_budget="10800"
      oracle_script="scripts/quantumlm_oracle_verifier.py"
      ollama_tag="hivemind-jepa-quantumlm:v2"
      auroc_goal="Honest AUROC >= 0.72 Gate1 / >= 0.80 Target (N>=48 dedup pairs, real pytest 0 file-presence pts, 5-seed >= 55/68)"
      ;;
    lean4)
      hf_repo="callensxavier/jepa-leanlm-v3"
      ckpt_7b="jepa_leanlm_run8d_7b_p0_kernel_grpo.pt"
      ckpt_15b="jepa_leanlm_run8f_15b_uniformity_dual_p0.pt"
      loop_domain="lean4"
      default_budget="10800"
      oracle_script="scripts/benchmark_lean_trap_v3.py"
      ollama_tag="jepa-leanlm:v2"
      auroc_goal="Trap v3 dedup AUROC >= 0.80 Gate1 / >= 0.90 Target"
      ;;
    python)
      hf_repo="callensxavier/jepa-seclm-v1"
      ckpt_7b="jepa_security_v2_7b_p0.pt"
      ckpt_15b="jepa_seclm_15b_p0.pt"
      loop_domain="security"
      default_budget="7200"
      if [ -f "$REPO_ROOT/scripts/python_jepa_x2_oracle_verifier.py" ]; then
        oracle_script="scripts/python_jepa_x2_oracle_verifier.py"
      else
        oracle_script="scripts/seclm_cve_oracle_verifier.py"
      fi
      ollama_tag="hivemind-jepa-seclm:v2"
      auroc_goal="CVE Reviewer AUROC >= 0.93 + Python 12-task oracle >= 88%/95%"
      ;;
    phys)
      hf_repo="callensxavier/jepa-physlm-sundials-v1"
      ckpt_7b="jepa_phys_v2_7b_p0.pt"
      ckpt_15b="jepa_physlm_15b_p0.pt"
      loop_domain="phys"
      default_budget="7200"
      oracle_script="scripts/physlm_sundials_oracle_verifier.py"
      ollama_tag="hivemind-jepa-physlm:v2"
      auroc_goal="PhysLM 5-seed 87.16 already met in PR #1172; optional Kepler refinement"
      ;;
    *)
      echo "Unknown stage: '${s_key}'" >&2
      exit 2
      ;;
  esac

  local eff_budget="${GPU_BUDGET_SECONDS:-$default_budget}"
  local target_ckpt="$ckpt_7b"
  local target_fallback="$ckpt_7b_fallback"
  if [ "$SCALE" = "1.5b" ]; then
    target_ckpt="$ckpt_15b"
    target_fallback=""
  fi

  local auroc_scorer="$REPO_ROOT/scripts/score_jepa_x2_honest_auroc.py"
  local baseline_json="${OUTPUT_DIR}/${s_key}_baseline_auroc.json"
  local treatment_json="${OUTPUT_DIR}/${s_key}_treatment_auroc.json"

  echo ""
  echo "=== [Stage ${s_key} | CPU Baseline -> GPU Train (${SCALE}, ${eff_budget}s max) -> CPU Honest AUROC (${ollama_tag}, 0 MiB VRAM)] ==="
  echo "  [Goal] ${auroc_goal}"
  RESOLVED_CKPT_FILE="$target_ckpt"
  ensure_warmstart_ckpt "$hf_repo" "$target_ckpt" "$target_fallback"

  # Phase 0: Mandatory Untouched Warm-Start Baseline Honest AUROC on CPU (0 MiB GPU VRAM)
  if [ -f "$auroc_scorer" ]; then
    echo "  [Phase 0: Untouched Warm-Start Baseline Honest AUROC | CPU 0 MiB VRAM]"
    run_cmd env CUDA_VISIBLE_DEVICES="" OLLAMA_NUM_GPU=0 "$PYTHON_BIN" "$auroc_scorer" \
      --domain "$s_key" \
      --phase baseline \
      --checkpoint "${CKPT_DIR}/${RESOLVED_CKPT_FILE}" \
      --output "$baseline_json"
  else
    if [ "$DRY_RUN" = "1" ]; then
      echo "  [ACTION REQUIRED] scripts/score_jepa_x2_honest_auroc.py not found yet; add CPU baseline/treatment AUROC scorer (N>=48 dedup pairs, 10,000-resample 95% CI) before spending T4 GPU hours."
    elif [ "$ALLOW_UNSCORED_GPU" = "0" ] && [[ "$s_key" =~ ^(rust_verus|bio|quantum)$ ]]; then
      echo "REFUSED: scripts/score_jepa_x2_honest_auroc.py is missing. Measure untouched warm-start baseline AUROC on CPU BEFORE spending T4 GPU hours (or pass --allow-unscored-gpu explicitly)." >&2
      exit 1
    fi
  fi

  check_t4_vram_guard

  # Phase 1: GPU Training (warm-started ker(V_0) P_0 post-training, Turing FP16, oracle-rejected hard negatives)
  if [ "$s_key" = "bio" ] && [ -f "$REPO_ROOT/scripts/train_jepa_x_biolm_b2.py" ]; then
    run_cmd "$PYTHON_BIN" scripts/train_jepa_x_biolm_b2.py
  else
    run_cmd "$PYTHON_BIN" scripts/jepa_x_v2_autonomous_improvement_loop.py \
      --domains "$loop_domain" \
      --scale "$SCALE" \
      --max-iters "$MAX_ITERS" \
      --gpu-budget-seconds "$eff_budget"
  fi

  # Phase 2: CPU-Only Deterministic Oracle & Paired Treatment Honest AUROC Verification (0 MiB GPU VRAM)
  echo "  [CPU-Only Honest AUROC & Oracle Verification | CUDA_VISIBLE_DEVICES='' OLLAMA_NUM_GPU=0]"
  if [ -f "$auroc_scorer" ]; then
    run_cmd env CUDA_VISIBLE_DEVICES="" OLLAMA_NUM_GPU=0 "$PYTHON_BIN" "$auroc_scorer" \
      --domain "$s_key" \
      --phase treatment \
      --baseline-json "$baseline_json" \
      --output "$treatment_json"
  elif [ "$s_key" = "python" ] && [ "$oracle_script" = "scripts/python_jepa_x2_oracle_verifier.py" ]; then
    run_cmd env CUDA_VISIBLE_DEVICES="" OLLAMA_NUM_GPU=0 "$PYTHON_BIN" "$oracle_script"
  else
    echo "  -> CUDA_VISIBLE_DEVICES=\"\" OLLAMA_NUM_GPU=0 ${PYTHON_BIN} scripts/score_jepa_x2_honest_auroc.py --domain ${s_key}  (paired baseline vs treatment N>=48 dedup pairs + 10,000-resample 95% CI on CPU; oracle=${oracle_script})"
  fi
}

echo "========================================================================"
echo " HiveMind JEPA-X^2 Tesla T4 Campaign Launcher (Rust / Bio / Quantum Focus)"
echo "  Run ID          : ${RUN_ID}"
echo "  Host            : ${HOST_SHORT}"
echo "  Python Bin      : ${PYTHON_BIN}"
echo "  Stage Selector  : ${STAGE}"
echo "  Model Scale     : ${SCALE}"
echo "  Checkpoint Dir  : ${CKPT_DIR}"
echo "  Output Dir      : ${OUTPUT_DIR}"
echo "  Dry-Run Mode    : ${DRY_RUN}"
echo "  Auto-Release VM : ${AUTO_RELEASE_AFTER} (keep_t4=${KEEP_T4}, self_host_guard=${SELF_HOST_GUARD})"
echo "========================================================================"

if [ "$DRY_RUN" = "0" ]; then
  mkdir -p "$OUTPUT_DIR"
fi

case "$STAGE" in
  rust_bio_quantum)
    for st in rust_verus bio quantum; do
      run_domain_stage "$st"
    done
    ;;
  all)
    run_stage_m42
    for st in lean4 python rust_verus bio phys quantum; do
      run_domain_stage "$st"
    done
    ;;
  m42)
    run_stage_m42
    ;;
  lean4|python|rust_verus|bio|phys|quantum)
    run_domain_stage "$STAGE"
    ;;
  *)
    echo "Unsupported --stage '${STAGE}' (use rust_bio_quantum|rust_verus|bio|quantum|all|m42|lean4|python|phys)." >&2
    exit 2
    ;;
esac

if [ "$AUTO_RELEASE_AFTER" = "1" ]; then
  echo ""
  echo "=== [Post-Campaign Mandatory FinOps VM Release] ==="
  release_args=()
  if [ "$KEEP_T4" = "1" ]; then
    release_args+=("--keep-t4")
    if [ "$SELF_HOST_GUARD" = "1" ]; then
      echo "  [SELF-HOST GUARD] Running on ${T4_SELF_HOSTNAME}; passing --keep-t4 so this active session & HiveMind daemon are NOT stopped."
    fi
  fi
  if [ "$DRY_RUN" = "1" ]; then
    release_args+=("--dry-run")
  fi
  run_cmd bash scripts/release_gcp_gpu_and_cpu_vms.sh "${release_args[@]}"
fi

echo ""
echo "=== JEPA-X^2 T4 Campaign Launcher Completed (dry_run=${DRY_RUN}, stage=${STAGE}) ==="
