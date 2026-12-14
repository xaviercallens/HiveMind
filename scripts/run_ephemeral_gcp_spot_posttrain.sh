#!/usr/bin/env bash
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# Ephemeral Self-Destructing GCP Spot GPU (T4 or L4) Post-Training Launcher + SocrateAI GCS Datalake Sync.
#
# Enforces AGENTS.md Section 2 & gcp-cost-autoscaler-ops FinOps Guardrails:
#   - --provisioning-model=SPOT + --instance-termination-action=DELETE
#   - --max-run-duration (hard GCP-enforced wall-clock auto-delete ceiling, default 3h)
#   - Zero paid static external IPs (ephemeral IP released automatically on VM delete)
#   - Zero daily snapshot schedules attached
#   - Refuses public GCS buckets (checks IAM for allUsers / allAuthenticatedUsers)
#   - Stores all outputs (dedup corpus, ~40 MB P_0 .pt adapter, logs, SHA-256 receipt)
#     in the SocrateAI GCS Datalake:
#       gs://socrateai-datalake-gen-lang-client-0625573011/hivemind_la_ruche_vault/jepa_x/runs/<RUN_ID>/
set -euo pipefail

DRY_RUN=0
GPU_TYPE="t4"
GCP_PROJECT="${GCP_PROJECT:-gen-lang-client-0625573011}"
ZONE=""
DOMAIN="${DOMAIN:-lean4}"
SCALE="${SCALE:-7b}"
MAX_HOURS="${MAX_HOURS:-3}"
DATALAKE_BUCKET="${DATALAKE_BUCKET:-socrateai-datalake-gen-lang-client-0625573011}"
DATALAKE_PREFIX="${DATALAKE_PREFIX:-hivemind_la_ruche_vault/jepa_x}"
CPU_PREP_DIR="${CPU_PREP_DIR:-/tmp/hivemind_jepa_x_cpu_prep}"
RUN_ID="${RUN_ID:-jepa-x-$(date -u +%Y%m%d-%H%M%S)}"
GITHUB_REF="${GITHUB_REF:-main}"

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --gpu)
      GPU_TYPE="${2:-}"
      shift 2
      ;;
    --project)
      GCP_PROJECT="${2:-}"
      shift 2
      ;;
    --zone)
      ZONE="${2:-}"
      shift 2
      ;;
    --domain)
      DOMAIN="${2:-}"
      shift 2
      ;;
    --scale)
      SCALE="${2:-}"
      shift 2
      ;;
    --max-hours)
      MAX_HOURS="${2:-}"
      shift 2
      ;;
    --datalake-bucket)
      DATALAKE_BUCKET="${2:-}"
      shift 2
      ;;
    --cpu-prep-dir)
      CPU_PREP_DIR="${2:-}"
      shift 2
      ;;
    --run-id)
      RUN_ID="${2:-}"
      shift 2
      ;;
    --github-ref)
      GITHUB_REF="${2:-}"
      shift 2
      ;;
    *)
      echo "Unknown arg: $1 (supported: --dry-run --gpu t4|l4 --domain DOMAIN --scale 1.5b|7b --max-hours N --run-id ID --cpu-prep-dir DIR --datalake-bucket BUCKET --zone ZONE --project ID --github-ref REF)" >&2
      exit 2
      ;;
  esac
done

case "$GPU_TYPE" in
  t4)
    MACHINE_TYPE="n1-standard-4"
    ACCEL_FLAG="type=nvidia-tesla-t4,count=1"
    ZONE="${ZONE:-us-east4-b}"
    EST_HOURLY_USD="0.14"
    AMP_POLICY="float16_fp32_master"
    ;;
  l4)
    MACHINE_TYPE="g2-standard-4"
    ACCEL_FLAG="type=nvidia-l4,count=1"
    ZONE="${ZONE:-us-central1-a}"
    EST_HOURLY_USD="0.28"
    AMP_POLICY="bfloat16_fp32_master"
    ;;
  *)
    echo "Unsupported --gpu '$GPU_TYPE' (use t4 or l4)" >&2
    exit 2
    ;;
esac

if ! [[ "$MAX_HOURS" =~ ^[1-6]$ ]]; then
  echo "Refusing --max-hours='$MAX_HOURS' (must be integer 1..6 for strict FinOps safety)." >&2
  exit 2
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/.." && pwd)"
STARTUP_SCRIPT="${REPO_ROOT}/deploy/gcp_spot_posttrain/startup_worker.sh"
if [ ! -f "$STARTUP_SCRIPT" ]; then
  echo "Missing startup worker script: $STARTUP_SCRIPT" >&2
  exit 1
fi

INSTANCE_NAME="hm-spot-${GPU_TYPE}-${RUN_ID}"
INSTANCE_NAME="$(printf '%s' "$INSTANCE_NAME" | tr '[:upper:]_' '[:lower:]-' | cut -c1-60 | sed 's/-*$//')"
DATALAKE_RUN_URI="gs://${DATALAKE_BUCKET}/${DATALAKE_PREFIX}/runs/${RUN_ID}"
DATALAKE_PREP_URI="${DATALAKE_RUN_URI}/cpu_prep"

echo "=== HiveMind Ephemeral Self-Destructing GCP Spot GPU Plan ==="
echo "  Project            : ${GCP_PROJECT}"
echo "  Zone               : ${ZONE}"
echo "  Instance           : ${INSTANCE_NAME}"
echo "  Hardware           : ${MACHINE_TYPE} + ${ACCEL_FLAG} (${AMP_POLICY})"
echo "  Provisioning       : SPOT (termination=DELETE, max-run-duration=${MAX_HOURS}h, no static IP)"
echo "  Est. Cost Ceiling  : ~\$${EST_HOURLY_USD}/hr x ${MAX_HOURS}h (auto-deletes on completion)"
echo "  Domain / Scale     : ${DOMAIN} (${SCALE}) | Git ref: ${GITHUB_REF}"
echo "  CPU Prep Staging   : ${CPU_PREP_DIR}"
echo "  SocrateAI Datalake : ${DATALAKE_RUN_URI}"

if [ "$DRY_RUN" = "1" ]; then
  echo "[DRY-RUN] Verified Spot T4/L4 auto-destructing FinOps plan cleanly; skipping gcloud calls."
  exit 0
fi

# Verify active gcloud authentication
ACTIVE_ACCT="$(gcloud auth list --filter=status:ACTIVE --format='value(account)' 2>/dev/null || true)"
if [ -z "$ACTIVE_ACCT" ]; then
  echo "ERROR: No active gcloud credentials. Run 'gcloud auth login' first." >&2
  exit 1
fi

# Fail-closed privacy check: refuse to upload to any public GCS bucket
IAM_JSON="$(gcloud storage buckets get-iam-policy "gs://${DATALAKE_BUCKET}" --project="$GCP_PROJECT" --format=json)"
if printf '%s' "$IAM_JSON" | grep -Eq '"allUsers"|"allAuthenticatedUsers"'; then
  echo "REFUSED: gs://${DATALAKE_BUCKET} has a public IAM binding; refusing to upload training artifacts." >&2
  exit 1
fi

# Upload local CPU preparatory splits & receipt to SocrateAI GCS Datalake before booting Spot GPU
if [ -d "$CPU_PREP_DIR" ]; then
  echo "[1/2] Uploading CPU preparatory splits -> ${DATALAKE_PREP_URI}/"
  gcloud storage cp -r "${CPU_PREP_DIR}/"* "${DATALAKE_PREP_URI}/" --project="$GCP_PROJECT"
fi
if [ -f "${REPO_ROOT}/artifacts/experiments/JEPA_LEANLM_TRAP_V3_CPU_PREP_RECEIPT.json" ]; then
  gcloud storage cp \
    "${REPO_ROOT}/artifacts/experiments/JEPA_LEANLM_TRAP_V3_CPU_PREP_RECEIPT.json" \
    "${DATALAKE_RUN_URI}/JEPA_LEANLM_TRAP_V3_CPU_PREP_RECEIPT.json" \
    --project="$GCP_PROJECT"
fi

echo "[2/2] Provisioning self-destructing Spot ${GPU_TYPE^^} VM (${INSTANCE_NAME})..."
gcloud compute instances create "$INSTANCE_NAME" \
  --project="$GCP_PROJECT" \
  --zone="$ZONE" \
  --machine-type="$MACHINE_TYPE" \
  --accelerator="$ACCEL_FLAG" \
  --maintenance-policy=TERMINATE \
  --provisioning-model=SPOT \
  --instance-termination-action=DELETE \
  --max-run-duration="${MAX_HOURS}h" \
  --boot-disk-size=120GB \
  --boot-disk-type=pd-balanced \
  --boot-disk-auto-delete \
  --image-family=pytorch-latest-gpu \
  --image-project=deeplearning-platform-release \
  --scopes=https://www.googleapis.com/auth/devstorage.read_write,https://www.googleapis.com/auth/compute \
  --metadata="install-nvidia-driver=True,hm-run-id=${RUN_ID},hm-domain=${DOMAIN},hm-scale=${SCALE},hm-github-ref=${GITHUB_REF},hm-datalake-run-uri=${DATALAKE_RUN_URI},hm-gpu-type=${GPU_TYPE},hm-zone=${ZONE},hm-project=${GCP_PROJECT}" \
  --metadata-from-file="startup-script=${STARTUP_SCRIPT}"

echo ""
echo "=== EPHEMERAL SPOT GPU JOB LAUNCHED ==="
echo "  Monitor logs   : gcloud compute instances get-serial-port-output ${INSTANCE_NAME} --zone=${ZONE} --project=${GCP_PROJECT}"
echo "  Datalake output: gcloud storage ls -r ${DATALAKE_RUN_URI}/"
echo "  Auto-destruct  : VM deletes itself on completion AND hard-caps at ${MAX_HOURS}h via --max-run-duration."
