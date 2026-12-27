#!/usr/bin/env bash
# Reproducible GCP Spot VM provisioning script for Option 2 Phase 1 Second Brain.
# Strictly compliant with HiveMind AGENTS.md FinOps rules:
#   - --provisioning-model=SPOT --instance-termination-action=STOP
#   - Same zone (us-east4-b) as socreateai-agora-hermes-node1 (10.150.0.6) -> $0 VPC egress
#   - Ephemeral external IPv4 (0 reserved static IP waste)
#   - Reuses existing VPC/firewall tags (0 IAM changes, 0 new public firewall rules)
set -euo pipefail

PROJECT_ID="${GCP_PROJECT_ID:-gen-lang-client-0625573011}"
VM_NAME="${SB_VM_NAME:-agora-second-brain-opt2}"
ZONE="${SB_ZONE:-us-east4-b}"
MACHINE_TYPE="${SB_MACHINE_TYPE:-e2-standard-4}"
BRANCH="${SB_BRANCH:-agora/agy/second-brain-option2-phase1}"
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
  --boot-disk-size=100GB \
  --boot-disk-type=pd-standard \
  --scopes=storage-ro,logging-write \
  --metadata="enable-guest-attributes=TRUE,sb-branch=${BRANCH},sb-t4-host=10.150.0.6,sb-amcp-gcs=gs://${PROJECT_ID}-agora-checkpoints/agora_swarm" \
  --metadata-from-file="startup-script=${SCRIPT_DIR}/vm_startup.sh" \
  --quiet
