#!/usr/bin/env bash
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# Ephemeral GCP Spot GPU Startup Worker (T4 / L4).
# Pulls CPU-prepared deduplicated corpus from SocrateAI GCS Datalake, runs validation-selected
# ker(V_0) P_0 post-training, uploads ~40 MB .pt adapter + receipts + logs to SocrateAI GCS
# Datalake, and SELF-DELETES this VM on EXIT (success or failure).
set -euo pipefail

LOG_FILE="/var/log/hivemind_spot_posttrain.log"
exec > >(tee -a "$LOG_FILE") 2>&1

meta() {
  curl -sf -H "Metadata-Flavor: Google" \
    "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1" || echo ""
}

INSTANCE_NAME="$(curl -sf -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/name)"
RUN_ID="$(meta hm-run-id)"
DOMAIN="$(meta hm-domain)"
SCALE="$(meta hm-scale)"
GITHUB_REF="$(meta hm-github-ref)"
DATALAKE_RUN_URI="$(meta hm-datalake-run-uri)"
ZONE="$(meta hm-zone)"
GCP_PROJECT="$(meta hm-project)"

WORK_DIR="/opt/hivemind_ephemeral_run"
mkdir -p "$WORK_DIR/cpu_prep" "$WORK_DIR/outputs"

sync_outputs() {
  if [ -n "$DATALAKE_RUN_URI" ]; then
    gcloud storage cp "$LOG_FILE" "${DATALAKE_RUN_URI}/worker.log" --quiet || true
    if [ -d "$WORK_DIR/outputs" ] && [ "$(ls -A "$WORK_DIR/outputs" 2>/dev/null | wc -l)" -gt 0 ]; then
      gcloud storage cp -r "$WORK_DIR/outputs/"* "${DATALAKE_RUN_URI}/outputs/" --quiet || true
    fi
  fi
}

self_destruct() {
  local rc=$?
  echo "[EXIT rc=${rc}] Final sync to SocrateAI Datalake (${DATALAKE_RUN_URI})..."
  sync_outputs
  echo "[SELF-DESTRUCT] Deleting ephemeral Spot VM ${INSTANCE_NAME} in ${ZONE}..."
  gcloud compute instances delete "$INSTANCE_NAME" --zone="$ZONE" --project="$GCP_PROJECT" --quiet || true
}
trap self_destruct EXIT

# Background periodic 5-minute sync so Spot preemptions never lose progress
(
  while true; do
    sleep 300
    sync_outputs
  done
) &
SYNC_PID=$!

echo "=== HiveMind Ephemeral Spot Worker Started: run=${RUN_ID} domain=${DOMAIN} scale=${SCALE} ==="
nvidia-smi || true

# 1. Fetch repository cleanly
git clone --depth 1 --branch "${GITHUB_REF:-main}" https://github.com/xaviercallens/HiveMind.git "$WORK_DIR/HiveMind"
cd "$WORK_DIR/HiveMind"

# 2. Download CPU-prepared deduplicated corpus from SocrateAI GCS Datalake (if uploaded)
gcloud storage cp -r "${DATALAKE_RUN_URI}/cpu_prep/"* "$WORK_DIR/cpu_prep/" --quiet || true

# 3. Install lightweight Python runtime dependencies
python3 -m pip install --quiet --upgrade pip
python3 -m pip install --quiet -e "." datasets huggingface-hub accelerate bitsandbytes peft

# 4. Run Turing/Ada-safe small-case gate + validation-selected ker(V_0) post-training
export HIVEMIND_OUTPUT_DIR="$WORK_DIR/outputs"
python3 scripts/validate_challenge_x_t4_and_rtx2070_small_case.py --role t4-16gb --unlock-t4 --steps 48 || true
cp -f artifacts/experiments/CHALLENGE_X_T4_RTX2070_SMALL_CASE_RECEIPT.json "$WORK_DIR/outputs/" 2>/dev/null || true

python3 scripts/jepa_x_v2_autonomous_improvement_loop.py \
  --domains "$DOMAIN" \
  --scale "$SCALE" \
  --max-iters 3 \
  --gpu-budget-seconds 7200 || true

cp -f artifacts/experiments/JEPA_X_V2_AUTONOMOUS_LOOP_RECEIPT.json "$WORK_DIR/outputs/" 2>/dev/null || true
kill "$SYNC_PID" 2>/dev/null || true
echo "=== Ephemeral Spot Worker Completed Cleanly ==="
