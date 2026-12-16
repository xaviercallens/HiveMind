#!/usr/bin/env bash
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# Deploy CPU-only JEPA-LeanLM (Ollama + FastAPI) to GCP Cloud Run with strict scale-to-zero autoscaling.
# Enforces AGENTS.md Section 2 & gcp-cost-autoscaler-ops:
#   --min-instances=0  (min replication 0 -> $0.00/mo when idle)
#   --max-instances=2  (1.5B) or 1 (7B) to protect the <= $150/mo GCP budget
#   --cpu-throttling   (request-based CPU billing)
#   --cpu-boost        (fast 0 -> 1 cold start)
#   Artifact Registry cleanup policy (keepCount: 2, delete > 7d)
set -euo pipefail

DRY_RUN=0
PROFILE="1.5b"
GCP_PROJECT="${GCP_PROJECT:-gen-lang-client-0625573011}"
REGION="${REGION:-us-central1}"
SERVICE_NAME="${SERVICE_NAME:-jepa-leanlm-cpu}"
AR_REPO="${AR_REPO:-hivemind}"

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --profile)
      PROFILE="${2:-}"
      shift 2
      ;;
    --project)
      GCP_PROJECT="${2:-}"
      shift 2
      ;;
    --region)
      REGION="${2:-}"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1 (supported: --dry-run, --profile 1.5b|7b, --project ID, --region REGION)" >&2
      exit 2
      ;;
  esac
done

case "$PROFILE" in
  1.5b)
    OLLAMA_HF_MODEL="hf.co/callensxavier/jepa-leanlm-v3-1.5b-gguf"
    CLOUD_RUN_CPU="4"
    CLOUD_RUN_MEMORY="4Gi"
    MAX_INSTANCES="2"
    CONCURRENCY="4"
    ;;
  7b)
    OLLAMA_HF_MODEL="hf.co/callensxavier/jepa-leanlm-v3-7b-gguf"
    CLOUD_RUN_CPU="4"
    CLOUD_RUN_MEMORY="8Gi"
    MAX_INSTANCES="1"
    CONCURRENCY="2"
    ;;
  *)
    echo "Unsupported --profile '$PROFILE' (use 1.5b or 7b)" >&2
    exit 2
    ;;
esac

IMAGE_URI="${REGION}-docker.pkg.dev/${GCP_PROJECT}/${AR_REPO}/${SERVICE_NAME}:${PROFILE}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"

echo "=== HiveMind JEPA-LeanLM CPU Cloud Run Deploy Plan ==="
echo "  Project       : ${GCP_PROJECT}"
echo "  Region        : ${REGION}"
echo "  Service       : ${SERVICE_NAME}"
echo "  Profile       : ${PROFILE} (${OLLAMA_HF_MODEL})"
echo "  Image         : ${IMAGE_URI}"
echo "  Autoscaler    : min-instances=0, max-instances=${MAX_INSTANCES}, concurrency=${CONCURRENCY}"
echo "  Resources     : cpu=${CLOUD_RUN_CPU}, memory=${CLOUD_RUN_MEMORY}, cpu-throttling=true, cpu-boost=true, gen2"
echo "  Idle Cost     : \$0.00/mo (scale-to-zero + request-based billing)"

if [ "$DRY_RUN" = "1" ]; then
  echo "[DRY-RUN] Verified configuration cleanly; skipping gcloud build/deploy."
  exit 0
fi

# 1. Ensure Artifact Registry repository exists with strict cleanup policy (keepCount=2, >7d deleted)
if ! gcloud artifacts repositories describe "$AR_REPO" --location="$REGION" --project="$GCP_PROJECT" >/dev/null 2>&1; then
  gcloud artifacts repositories create "$AR_REPO" \
    --repository-format=docker \
    --location="$REGION" \
    --project="$GCP_PROJECT" \
    --description="HiveMind Cloud Run images"
fi

POLICY_FILE="$(mktemp)"
trap 'rm -f "$POLICY_FILE"' EXIT
cat >"$POLICY_FILE" <<'JSON'
[
  {
    "name": "delete-old-untagged",
    "action": {"type": "Delete"},
    "condition": {"olderThan": "604800s"}
  },
  {
    "name": "keep-latest-two",
    "action": {"type": "Keep"},
    "mostRecentVersions": {"keepCount": 2}
  }
]
JSON
gcloud artifacts repositories set-cleanup-policies "$AR_REPO" \
  --location="$REGION" \
  --project="$GCP_PROJECT" \
  --policy="$POLICY_FILE" >/dev/null || true

# 2. Build container image via Cloud Build (pre-bakes GGUF for fast 0 -> 1 cold starts)
gcloud builds submit "$REPO_ROOT" \
  --project="$GCP_PROJECT" \
  --config=- <<YAML
steps:
  - name: "gcr.io/cloud-builders/docker"
    args:
      - "build"
      - "-f"
      - "deploy/gcp_jepa_leanlm_cpu/Dockerfile"
      - "--build-arg"
      - "OLLAMA_HF_MODEL=${OLLAMA_HF_MODEL}"
      - "-t"
      - "${IMAGE_URI}"
      - "."
images:
  - "${IMAGE_URI}"
YAML

# 3. Deploy to Cloud Run with min-instances=0 and request-based CPU throttling
gcloud run deploy "$SERVICE_NAME" \
  --project="$GCP_PROJECT" \
  --region="$REGION" \
  --image="$IMAGE_URI" \
  --execution-environment=gen2 \
  --allow-unauthenticated \
  --min-instances=0 \
  --max-instances="$MAX_INSTANCES" \
  --cpu="$CLOUD_RUN_CPU" \
  --memory="$CLOUD_RUN_MEMORY" \
  --concurrency="$CONCURRENCY" \
  --timeout=300 \
  --cpu-throttling \
  --cpu-boost \
  --set-env-vars="CUDA_VISIBLE_DEVICES=,OLLAMA_NUM_GPU=0,HIVEMIND_FINOPS_MIN_INSTANCES=0,HIVEMIND_JEPA_PROFILE=${PROFILE}"

SERVICE_URL="$(gcloud run services describe "$SERVICE_NAME" --region="$REGION" --project="$GCP_PROJECT" --format='value(status.url)')"
echo ""
echo "=== LIVE GCP CLOUD RUN ENDPOINT ==="
echo "  URL   : ${SERVICE_URL}"
echo "  Health: curl -s ${SERVICE_URL}/v2/health"
echo "  Prove : curl -s -X POST ${SERVICE_URL}/v2/jepa/prove -H 'Content-Type: application/json' -d '{\"target_signature\":\"theorem t (n : Nat) : n + 0 = n\",\"use_ollama\":true,\"prover_tier\":\"v2\"}'"
