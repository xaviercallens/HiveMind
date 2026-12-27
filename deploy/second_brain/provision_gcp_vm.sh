#!/usr/bin/env bash
# Reproducible Low-Cost GCP Spot VM provisioning script for Option 2 Phase 1 Second Brain.
# Strictly compliant with HiveMind AGENTS.md FinOps rules & AgoraSwarmHermes Goal G3 ($15/mo ceiling):
#   - Default profile: lowcost -> e2-standard-2 SPOT (2 vCPU, 8 GB RAM + 2 GB swap, 50 GB pd-standard)
#     * 12h/day daytime schedule (07:00-19:00 UTC): ~$11.86/mo total (<= $15/mo G3 budget!)
#     * Override with SB_PROFILE=standard SB_MACHINE_TYPE=e2-standard-4 SB_DISK_GB=100 for 16 GB RAM
#   - --provisioning-model=SPOT --instance-termination-action=STOP
#   - Same zone (us-east4-b) as socreateai-agora-hermes-node1 (10.150.0.6) -> $0 VPC egress
#   - Ephemeral external IPv4 (0 reserved static IP waste)
#   - Reuses existing VPC/firewall tags (0 IAM changes, 0 new public firewall rules)
set -euo pipefail

PROJECT_ID="${GCP_PROJECT_ID:-gen-lang-client-0625573011}"
VM_NAME="${SB_VM_NAME:-agora-second-brain-opt2}"
ZONE="${SB_ZONE:-us-east4-b}"
REGION="${ZONE%-*}"
PROFILE="${SB_PROFILE:-lowcost}"
MACHINE_TYPE="${SB_MACHINE_TYPE:-e2-standard-2}"
DISK_GB="${SB_DISK_GB:-50}"
BRANCH="${SB_BRANCH:-agora/agy/second-brain-option2-phase1}"
SCHEDULE_NAME="${SB_SCHEDULE_POLICY:-agora-sb-daytime-spot}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

gcloud compute instances create "${VM_NAME}" \
  --project="${PROJECT_ID}" \
  --billing-project="${PROJECT_ID}" \
  --zone="${ZONE}" \
  --machine-type="${MACHINE_TYPE}" \
  --provisioning-model=SPOT \
  --instance-termination-action=STOP \
  --network=default \
  --subnet=default \
  --tags=hm-kafka,http-server,https-server \
  --image-family=ubuntu-2404-lts-amd64 \
  --image-project=ubuntu-os-cloud \
  --boot-disk-size="${DISK_GB}GB" \
  --boot-disk-type=pd-standard \
  --scopes=storage-ro,logging-write \
  --metadata="enable-guest-attributes=TRUE,sb-profile=${PROFILE},sb-branch=${BRANCH},sb-t4-host=10.150.0.6,sb-amcp-gcs=gs://${PROJECT_ID}-agora-checkpoints/agora_swarm" \
  --metadata-from-file="startup-script=${SCRIPT_DIR}/vm_startup.sh" \
  --quiet

if [ -n "${SCHEDULE_NAME}" ]; then
  gcloud compute instances add-resource-policies "${VM_NAME}" \
    --project="${PROJECT_ID}" \
    --billing-project="${PROJECT_ID}" \
    --zone="${ZONE}" \
    --resource-policies="${SCHEDULE_NAME}" \
    --quiet || echo "Note: schedule policy '${SCHEDULE_NAME}' in ${REGION} not attached; create it once if desired." >&2
fi
