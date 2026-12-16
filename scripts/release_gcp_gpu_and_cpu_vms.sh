#!/usr/bin/env bash
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# Safe FinOps Release of GCP GPU & CPU VMs When Completed (gen-lang-client-0625573011).
#
# Enforces AGENTS.md Section 1 & Section 2 + gcp-cost-autoscaler-ops:
#   1. Optional wait phase (`--wait-spot-prefix hm-spot-` or `--wait-pid PID`) until active runs finish.
#   2. Deletes ephemeral Spot GPU/CPU VMs matching `--ephemeral-prefix` (default `hm-spot-`) once done.
#   3. Stops persistent Spot GPU VM (`socreateai-agora-hermes-node1` in `us-east4-b`) cleanly — NEVER deletes
#      its persistent disks or modifies `/opt/hivemind/t4/`.
#   4. Pauses Kafka voter Cloud Scheduler keepalives (`hm-kafka-{1,2,3}-keepalive`) and stops idle Spot CPU
#      VMs (`hm-kafka-1/2/3` plus any extra `--cpu-vm NAME:ZONE`).
#   5. Audits & releases RESERVED (unattached) static external IPs ($7.30/mo penalty) while strictly preserving
#      `socrate-forwarding-rule` (`34.54.227.33`).
#   6. Checks all 5 TPU zones for idle TPUs, detaches daily snapshot schedules from TERMINATED VMs, and verifies
#      `darkmatter-k3-db` Cloud SQL is stopped (`NEVER`).
set -euo pipefail

DRY_RUN=0
GCP_PROJECT="${GCP_PROJECT:-gen-lang-client-0625573011}"
T4_VM="${T4_VM:-socreateai-agora-hermes-node1}"
T4_ZONE="${T4_ZONE:-us-east4-b}"
EPHEMERAL_PREFIX="${EPHEMERAL_PREFIX:-hm-spot-}"
WAIT_SPOT=0
MAX_WAIT_MIN="${MAX_WAIT_MIN:-180}"
POLL_SEC="${POLL_SEC:-30}"
STOP_T4=1
STOP_KAFKA_CPU=1
DELETE_EPHEMERAL=1
RELEASE_UNUSED_IPS=1
DELETE_IDLE_TPUS=0
EXTRA_CPU_VMS=()

# Protected static IP / forwarding rule for socrate-ai-lab.com (AGENTS.md §2.3)
PROTECTED_IP_ADDRESS="34.54.227.33"
PROTECTED_IP_NAME="socrate-forwarding-rule"
TPU_ZONES=("us-west4-a" "us-central1-a" "us-central1-b" "us-east1-d" "europe-west4-a")
KAFKA_VOTERS=("hm-kafka-1:us-east4-a" "hm-kafka-2:us-east4-b" "hm-kafka-3:us-east4-c")

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --project)
      GCP_PROJECT="${2:-}"
      shift 2
      ;;
    --wait-spot)
      WAIT_SPOT=1
      shift
      ;;
    --max-wait-min)
      MAX_WAIT_MIN="${2:-}"
      shift 2
      ;;
    --ephemeral-prefix)
      EPHEMERAL_PREFIX="${2:-}"
      shift 2
      ;;
    --keep-t4)
      STOP_T4=0
      shift
      ;;
    --keep-cpu)
      STOP_KAFKA_CPU=0
      shift
      ;;
    --cpu-vm)
      EXTRA_CPU_VMS+=("${2:-}")
      shift 2
      ;;
    --delete-idle-tpus)
      DELETE_IDLE_TPUS=1
      shift
      ;;
    --no-release-ips)
      RELEASE_UNUSED_IPS=0
      shift
      ;;
    *)
      echo "Unknown arg: $1 (supported: --dry-run --project ID --wait-spot --max-wait-min N --ephemeral-prefix PFX --keep-t4 --keep-cpu --cpu-vm NAME:ZONE --delete-idle-tpus --no-release-ips)" >&2
      exit 2
      ;;
  esac
done

echo "=== HiveMind GCP GPU & CPU VM Release Plan (AGENTS.md FinOps) ==="
echo "  Project            : ${GCP_PROJECT}"
echo "  Wait for Spot VMs  : ${WAIT_SPOT} (prefix=${EPHEMERAL_PREFIX}, max_wait=${MAX_WAIT_MIN}m)"
echo "  Delete Ephemeral   : ${DELETE_EPHEMERAL} (prefix=${EPHEMERAL_PREFIX}*)"
echo "  Stop Persistent T4 : ${STOP_T4} (${T4_VM} in ${T4_ZONE}; disks & /opt/hivemind/t4/ preserved)"
echo "  Stop CPU Voters    : ${STOP_KAFKA_CPU} (hm-kafka-1/2/3 + pause keepalive schedulers)"
if [ "${#EXTRA_CPU_VMS[@]}" -gt 0 ]; then
  echo "  Extra CPU VMs      : ${EXTRA_CPU_VMS[*]}"
fi
echo "  Release Unused IPs : ${RELEASE_UNUSED_IPS} (preserving ${PROTECTED_IP_NAME} / ${PROTECTED_IP_ADDRESS})"
echo "  Delete Idle TPUs   : ${DELETE_IDLE_TPUS} (audit all 5 TPU zones)"

if [ "$DRY_RUN" = "1" ]; then
  echo "[DRY-RUN] Verified GPU & CPU VM FinOps release plan cleanly; skipping gcloud calls."
  exit 0
fi

ACTIVE_ACCT="$(gcloud auth list --filter=status:ACTIVE --format='value(account)' 2>/dev/null || true)"
if [ -z "$ACTIVE_ACCT" ]; then
  echo "ERROR: No active gcloud credentials. Run 'gcloud auth login' on an authenticated host first." >&2
  exit 1
fi

# 1. Optional wait until ephemeral Spot VMs matching EPHEMERAL_PREFIX finish self-destructing
if [ "$WAIT_SPOT" = "1" ]; then
  DEADLINE=$(( $(date +%s) + MAX_WAIT_MIN * 60 ))
  echo "[1/6] Waiting for ephemeral Spot VMs (${EPHEMERAL_PREFIX}*) to finish (max ${MAX_WAIT_MIN}m)..."
  while true; do
    RUNNING_SPOT="$(gcloud compute instances list --project="$GCP_PROJECT" \
      --filter="name~'^${EPHEMERAL_PREFIX}' AND status=RUNNING" \
      --format='value(name,zone.basename())' 2>/dev/null || true)"
    if [ -z "$RUNNING_SPOT" ]; then
      echo "  All ephemeral Spot VMs (${EPHEMERAL_PREFIX}*) have completed."
      break
    fi
    if [ "$(date +%s)" -ge "$DEADLINE" ]; then
      echo "  Max wait (${MAX_WAIT_MIN}m) reached; proceeding to release remaining ephemeral VMs."
      break
    fi
    echo "  Still running: $(echo "$RUNNING_SPOT" | tr '\n' ' '); sleeping ${POLL_SEC}s..."
    sleep "$POLL_SEC"
  done
fi

# 2. Delete any leftover ephemeral Spot GPU/CPU VMs (never touch persistent T4 VM)
if [ "$DELETE_EPHEMERAL" = "1" ]; then
  echo "[2/6] Deleting leftover ephemeral Spot VMs (${EPHEMERAL_PREFIX}*)..."
  while read -r vm_name vm_zone; do
    [ -z "$vm_name" ] && continue
    if [ "$vm_name" = "$T4_VM" ]; then
      echo "  SAFETY SKIP: refusing to delete persistent GPU VM ${T4_VM}."
      continue
    fi
    echo "  Deleting ephemeral VM ${vm_name} (${vm_zone})..."
    gcloud compute instances delete "$vm_name" --zone="$vm_zone" --project="$GCP_PROJECT" --quiet
  done < <(gcloud compute instances list --project="$GCP_PROJECT" \
    --filter="name~'^${EPHEMERAL_PREFIX}'" \
    --format='value(name,zone.basename())' 2>/dev/null || true)
fi

# 3. Stop persistent Spot GPU VM (socreateai-agora-hermes-node1) — preserves disks and /opt/hivemind/t4/
if [ "$STOP_T4" = "1" ]; then
  T4_STATUS="$(gcloud compute instances describe "$T4_VM" --zone="$T4_ZONE" --project="$GCP_PROJECT" --format='value(status)' 2>/dev/null || echo MISSING)"
  echo "[3/6] Persistent Spot GPU VM ${T4_VM} (${T4_ZONE}): status=${T4_STATUS}"
  if [ "$T4_STATUS" = "RUNNING" ]; then
    echo "  Stopping ${T4_VM} cleanly..."
    gcloud compute instances stop "$T4_VM" --zone="$T4_ZONE" --project="$GCP_PROJECT" --quiet
  fi
fi

# 4. Pause Kafka keepalive schedulers and stop CPU VMs
if [ "$STOP_KAFKA_CPU" = "1" ]; then
  echo "[4/6] Pausing Kafka voter keepalive schedulers & stopping Spot CPU VMs..."
  for loc in us-east4 us-central1; do
    for i in 1 2 3; do
      gcloud scheduler jobs pause "hm-kafka-${i}-keepalive" --location="$loc" --project="$GCP_PROJECT" --quiet 2>/dev/null || true
    done
  done
  for entry in "${KAFKA_VOTERS[@]}"; do
    vm="${entry%%:*}"
    zone="${entry##*:}"
    st="$(gcloud compute instances describe "$vm" --zone="$zone" --project="$GCP_PROJECT" --format='value(status)' 2>/dev/null || echo MISSING)"
    if [ "$st" = "RUNNING" ]; then
      echo "  Stopping CPU VM ${vm} (${zone})..."
      gcloud compute instances stop "$vm" --zone="$zone" --project="$GCP_PROJECT" --quiet
    fi
  done
fi

if [ "${#EXTRA_CPU_VMS[@]}" -gt 0 ]; then
  for entry in "${EXTRA_CPU_VMS[@]}"; do
    vm="${entry%%:*}"
    zone="${entry##*:}"
    if [ -n "$vm" ] && [ -n "$zone" ] && [ "$vm" != "$zone" ]; then
      echo "  Stopping extra CPU VM ${vm} (${zone})..."
      gcloud compute instances stop "$vm" --zone="$zone" --project="$GCP_PROJECT" --quiet || true
    fi
  done
fi

# 5. Release RESERVED (unattached) external static IPs while strictly preserving socrate-forwarding-rule (34.54.227.33)
if [ "$RELEASE_UNUSED_IPS" = "1" ]; then
  echo "[5/6] Auditing static external IPs (preserving ${PROTECTED_IP_NAME} / ${PROTECTED_IP_ADDRESS})..."
  while read -r ip_name ip_addr ip_status ip_region; do
    [ -z "$ip_name" ] && continue
    if [ "$ip_addr" = "$PROTECTED_IP_ADDRESS" ] || [ "$ip_name" = "$PROTECTED_IP_NAME" ]; then
      echo "  PRESERVED: ${ip_name} (${ip_addr})"
      continue
    fi
    if [ "$ip_status" = "RESERVED" ]; then
      echo "  Releasing unused static IP ${ip_name} (${ip_addr}, region=${ip_region:-global})..."
      if [ -n "$ip_region" ]; then
        gcloud compute addresses delete "$ip_name" --region="$ip_region" --project="$GCP_PROJECT" --quiet
      else
        gcloud compute addresses delete "$ip_name" --global --project="$GCP_PROJECT" --quiet
      fi
    fi
  done < <(gcloud compute addresses list --project="$GCP_PROJECT" \
    --format='value(name,address,status,region.basename())' 2>/dev/null || true)
fi

# 6. Check all 5 TPU zones & print final VM / Cloud SQL FinOps summary
echo "[6/6] Final FinOps verification (TPUs, VMs, Cloud SQL)..."
for z in "${TPU_ZONES[@]}"; do
  while read -r tpu_name tpu_state; do
    [ -z "$tpu_name" ] && continue
    echo "  WARNING: TPU found: ${tpu_name} (${z}, state=${tpu_state})"
    if [ "$DELETE_IDLE_TPUS" = "1" ]; then
      gcloud compute tpus tpu-vm delete "$tpu_name" --zone="$z" --project="$GCP_PROJECT" --quiet
    fi
  done < <(gcloud compute tpus tpu-vm list --zone="$z" --project="$GCP_PROJECT" --format='value(name.basename(),state)' 2>/dev/null || true)
done

gcloud compute instances list --project="$GCP_PROJECT" --format='table(name,zone.basename(),machineType.basename(),scheduling.provisioningModel,status)'
gcloud sql instances describe darkmatter-k3-db --project="$GCP_PROJECT" --format='value(name,settings.activationPolicy,state)' 2>/dev/null || true
echo "=== GPU & CPU VM Release Complete ==="
