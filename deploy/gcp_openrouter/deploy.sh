#!/usr/bin/env bash
# Deploy the HiveMind OpenRouter gateway to Cloud Run as a PUBLIC service (the app authenticates every request itself
# with hm- API keys; the owner approved public exposure on 2026-10-24).
#
# Required environment:
#   GCP_PROJECT                      Google Cloud project id
#   HIVEMIND_ROUTER_ADMIN_KEY_HASH   HMAC-SHA256 hex of the admin key, keyed with the router secret (see docs)
# Optional environment:
#   REGION (default us-central1), SECRET_NAME (default hivemind-router-secret),
#   SERVICE_ACCOUNT (default hivemind-openrouter@$GCP_PROJECT.iam.gserviceaccount.com),
#   LEDGER_BUCKET (default hivemind-openrouter-ledger-<project number>)
#   HIVEMIND_GOOGLE_CLIENT_ID  OAuth web client id that enables "Sign in with Google" at /signup (passed via
#                              --update-env-vars so extra variables are preserved). HIVEMIND_OPEN_REGISTRATION=0 closes
#                              handle-only registration once Google sign-in works.
#
# Pre-provisioned (one time): the service account, the Secret Manager secret (accessor role for the account) and the
# private versioned GCS bucket (objectAdmin for the account).
#
# Durability: the SQLite ledger is replicated to gs://$LEDGER_BUCKET/router by Litestream and restored on every cold
# start. Scale to zero (--min-instances 0) for cost control (owner decision 2026-11-04, AGENTS.md); while an instance lives its CPU stays allocated (--no-cpu-throttling)
# so Litestream keeps replicating between requests. These flags match the live service.
set -euo pipefail

DRY_RUN=0
if [ "${HIVEMIND_DEPLOY_DRY_RUN:-0}" = "1" ] || [ "${HIVEMIND_DEPLOY_DRY_RUN:-0}" = "true" ]; then
  DRY_RUN=1
fi
for arg in "$@"; do
  case "$arg" in
    --dry-run)
      DRY_RUN=1
      ;;
    *)
      echo "Unknown argument: $arg (supported: --dry-run)" >&2
      exit 2
      ;;
  esac
done

if [ "$DRY_RUN" = "1" ]; then
  GCP_PROJECT="${GCP_PROJECT:-hivemind-dry-run}"
else
  : "${GCP_PROJECT:?set GCP_PROJECT to the Google Cloud project id}"
  : "${HIVEMIND_ROUTER_ADMIN_KEY_HASH:?set HIVEMIND_ROUTER_ADMIN_KEY_HASH to the admin key HMAC hex}"
fi
REGION="${REGION:-us-central1}"
SECRET_NAME="${SECRET_NAME:-hivemind-router-secret}"
SERVICE_ACCOUNT="${SERVICE_ACCOUNT:-hivemind-openrouter@${GCP_PROJECT}.iam.gserviceaccount.com}"
if [ -z "${LEDGER_BUCKET:-}" ]; then
  if [ "$DRY_RUN" = "1" ]; then
    LEDGER_BUCKET="hivemind-openrouter-ledger-dry-run"
  else
    PROJECT_NUMBER="$(gcloud projects describe "$GCP_PROJECT" --format 'value(projectNumber)')"
    LEDGER_BUCKET="hivemind-openrouter-ledger-${PROJECT_NUMBER}"
  fi
fi

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"

sanitize_build_sha() {
  local raw="$1"
  raw="${raw#"${raw%%[![:space:]]*}"}"
  raw="${raw%"${raw##*[![:space:]]}"}"
  local low
  low="$(printf '%s' "$raw" | tr '[:upper:]' '[:lower:]')"
  if [ -z "$low" ] || [ "$low" = "unknown" ]; then
    printf '%s' "unknown"
    return 0
  fi
  if [[ ! "$low" =~ ^[a-z0-9]{6,64}$ ]]; then
    printf '%s' "unknown"
    return 0
  fi
  case "$low" in
    *secret*|*token*|*password*|*passwd*|*apikey*|*bearer*|*aiza*)
      printf '%s' "unknown"
      return 0
      ;;
  esac
  printf '%s' "$low"
}

RAW_BUILD_SHA="${HIVEMIND_BUILD_SHA:-}"
if [ -z "${RAW_BUILD_SHA//[[:space:]]/}" ]; then
  RAW_BUILD_SHA="$(git -C "$repo" rev-parse --short=12 HEAD 2>/dev/null || true)"
fi
BUILD_SHA="$(sanitize_build_sha "$RAW_BUILD_SHA")"

STARTER_GRANT_HMT="${HIVEMIND_STARTER_GRANT_HMT:-0}"
STARTER_GRANTS_PER_IP_24H="${HIVEMIND_STARTER_GRANTS_PER_IP_24H:-5}"
REGISTRATION_BONUS_HMT="${HIVEMIND_REGISTRATION_BONUS_HMT:-0}"
ALLOW_BONUSES="${HIVEMIND_ALLOW_BONUSES:-0}"
PARTNER_TESTING_GRANTS="${HIVEMIND_PARTNER_TESTING_GRANTS:-0}"
if [ "$DRY_RUN" = "1" ]; then
  ADMIN_KEY_HASH_ENV="<redacted>"
else
  ADMIN_KEY_HASH_ENV="${HIVEMIND_ROUTER_ADMIN_KEY_HASH}"
fi
ENV_VARS="HIVEMIND_ROUTER_DB=/data/router.db,HIVEMIND_ROUTER_REPLICA_URL=gcs://${LEDGER_BUCKET}/router,HIVEMIND_ROUTER_ADMIN_KEY_HASH=${ADMIN_KEY_HASH_ENV},HIVEMIND_BUILD_SHA=${BUILD_SHA},HIVEMIND_STARTER_GRANT_HMT=${STARTER_GRANT_HMT},HIVEMIND_STARTER_GRANTS_PER_IP_24H=${STARTER_GRANTS_PER_IP_24H},HIVEMIND_REGISTRATION_BONUS_HMT=${REGISTRATION_BONUS_HMT},HIVEMIND_ALLOW_BONUSES=${ALLOW_BONUSES},HIVEMIND_PARTNER_TESTING_GRANTS=${PARTNER_TESTING_GRANTS}"
[ -n "${HIVEMIND_GOOGLE_CLIENT_ID:-}" ] && ENV_VARS="${ENV_VARS},HIVEMIND_GOOGLE_CLIENT_ID=${HIVEMIND_GOOGLE_CLIENT_ID}"
[ -n "${HIVEMIND_OPEN_REGISTRATION:-}" ] && ENV_VARS="${ENV_VARS},HIVEMIND_OPEN_REGISTRATION=${HIVEMIND_OPEN_REGISTRATION}"

CPU="${CPU:-1}"
MEMORY="${MEMORY:-1Gi}"

if [ "$DRY_RUN" = "1" ]; then
  echo "HIVEMIND_CLOUD_RUN_DEPLOY_DRY_RUN=1"
  echo "service=hivemind-openrouter region=${REGION} project=${GCP_PROJECT} service_account=${SERVICE_ACCOUNT}"
  echo "build_sha=${BUILD_SHA}"
  echo "finops_flags=--min-instances 0 --max-instances 1 --no-cpu-throttling --cpu-boost --cpu ${CPU} --concurrency 80 --memory ${MEMORY} --timeout 600"
  echo "replica_url=gcs://${LEDGER_BUCKET}/router"
  echo "secrets=HIVEMIND_ROUTER_SECRET=${SECRET_NAME}:latest"
  echo "update_env_vars=${ENV_VARS}"
  echo "gcloud_invoked=0"
  exit 0
fi

# Assemble a clean build context: Dockerfile, server.py, entrypoint.sh, requirements.txt and the src/ tree.
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
cp -r "$repo/src" "$stage/src"
cp -r "$repo/scripts" "$stage/scripts"
mkdir -p "$stage/artifacts/mvp" "$stage/artifacts/experiments" "$stage/docs" "$stage/lean4"
cp -f "$repo/artifacts/mvp/"*.json "$stage/artifacts/mvp/" 2>/dev/null || true
cp -f "$repo/artifacts/experiments/GRANITE_ADAPTER_"*.json "$stage/artifacts/experiments/" 2>/dev/null || true
cp -f "$repo/docs/MVP_SCORECARD.md" "$repo/docs/MVP_OWNER_DECISIONS.md" "$stage/docs/" 2>/dev/null || true
cp -f "$repo/lean4/HiveMindSpec.lean" "$stage/lean4/HiveMindSpec.lean" 2>/dev/null || true
find "$stage/src" -name __pycache__ -type d -prune -exec rm -rf {} +
cp "$here/Dockerfile" "$here/server.py" "$here/entrypoint.sh" "$here/requirements.txt" "$stage/"
chmod +x "$stage/entrypoint.sh"

cd "$stage"
gcloud run deploy hivemind-openrouter \
  --project "$GCP_PROJECT" \
  --source . \
  --region "$REGION" \
  --service-account "$SERVICE_ACCOUNT" \
  --allow-unauthenticated \
  --min-instances 0 \
  --max-instances 1 \
  --no-cpu-throttling \
  --cpu-boost \
  --cpu "$CPU" \
  --concurrency 80 \
  --memory "$MEMORY" \
  --timeout 600 \
  --update-env-vars "${ENV_VARS}" \
  --set-secrets "HIVEMIND_ROUTER_SECRET=${SECRET_NAME}:latest"
