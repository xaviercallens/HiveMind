#!/bin/bash
# Junior companion T4 measurement launcher (owner, 23 Dec 2026: "lance la préparation et la mesure après 16:11").
#   systemd-run --user --unit=junior-t4-measure --collect /bin/bash scripts/junior_companion_t4_measure_launch.sh <rev>
#   bash scripts/junior_companion_t4_measure_launch.sh <rev> --dry-run      # checks once, no waiting, no GPU, no lease
# Waits (every 60 s) until: gwaya-v3b-after-dpo.service is inactive, Ollama has no resident model, the shared GPU lease is
# free, >= 10 GB RAM available (a Lean labelling job uses up to ~13 GB), free VRAM >= 14,000 MiB. Never evicts anything.
# Not before 16:11 UTC (owner). Gives up if not started by 21:00 UTC; exit 75 of the measurement (never started) waits again. Runs the pinned commit <rev> from its own detached worktree. $HOME/ops/PAUSE stops it.
set -u
REV=${1:?usage: launch.sh <git rev> [--dry-run]}; MODE=${2:-}
D=/mnt/disks/disk-socrateai-local-1; L=$D/agora_control/verified_runs/junior_t4_measure; CLONE=$D/hivemind_junior_clone
PY=/home/callensxavier_gmail_com/venv/bin/python; LEASE=$D/gpu_lease/gpu_lease.py; WT=$L/code_$REV
START_BY=$(date -u -d "21:00" +%s); NOT_BEFORE=$(date -u -d "16:11" +%s); MIN_RAM_GB=10; MIN_FREE=14000
mkdir -p $L
say() { echo "$(date -u +%FT%T+00:00) $*" | tee -a $L/run.log; }
conds() {  # prints the first unmet condition, empty if all are met
  [ $(date -u +%s) -ge $NOT_BEFORE ] || { echo "before 16:11 UTC (owner: after 16:11)"; return; }
  systemctl --user is-active --quiet gwaya-v3b-after-dpo.service && { echo "gwaya-v3b-after-dpo.service active"; return; }
  local res; res=$(curl -s -m 10 http://127.0.0.1:11434/api/ps | $PY -c 'import json,sys; print(",".join(m["name"] for m in json.load(sys.stdin).get("models",[])))' 2>/dev/null) || { echo "ollama ps failed"; return; }
  [ -n "$res" ] && { echo "ollama resident: $res"; return; }
  $PY $LEASE status | grep -q '"free": true' || { echo "shared GPU lease held"; return; }
  local ram; ram=$(awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo); [ "$ram" -ge $MIN_RAM_GB ] || { echo "RAM available ${ram} GB < ${MIN_RAM_GB}"; return; }
  local free; free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1); [ -n "$free" ] && [ "$free" -ge $MIN_FREE ] || { echo "free VRAM '${free}' MiB < ${MIN_FREE}"; return; }
}
if [ "$MODE" = "--dry-run" ]; then
  say "DRY RUN rev=$REV; first unmet condition now: '$(conds)'"
  cd $CLONE && git cat-file -e "$REV^{commit}" || { say "rev $REV unknown"; exit 4; }
  CUDA_VISIBLE_DEVICES="" $PY scripts/junior_companion_t4_measure.py --dry-run --out-dir $L/dry > $L/dry_run.json 2>$L/dry_run.err; rc=$?
  say "dry run exit=$rc (report $L/dry_run.json)"; exit $rc
fi
say "launcher start rev=$REV pid=$$"
[ -d $WT ] || git -C $CLONE worktree add -q --detach $WT $REV || { say "worktree failed"; exit 4; }
cd $WT && [ "$(git rev-parse HEAD)" = "$(git -C $CLONE rev-parse $REV^{commit})" ] || { say "worktree not at $REV"; exit 4; }
last=""
while :; do  # rc 75 = never started (lease taken / foreign model / VRAM short in the seconds after conds): wait again
  while :; do
    [ -f $HOME/ops/PAUSE ] && { say "PAUSE file present: not launched"; exit 0; }
    c=$(conds); [ -z "$c" ] && break
    [ "$c" != "$last" ] && say "waiting: $c"; last=$c
    [ $(date -u +%s) -ge $START_BY ] && { say "not started by 21:00 UTC ($c): NOT launched"; exit 75; }
    sleep 60
  done
  HS=$(date -u -d "+100 minutes" +%Y-%m-%dT%H:%M:%S+00:00); OUT=$L/run_$(date -u +%Y%m%dT%H%M%S)
  say "conditions met; measuring at $(git rev-parse --short HEAD), hard stop $HS, out $OUT"
  $PY scripts/junior_companion_t4_measure.py --owner-t4-go --hard-stop-utc $HS --out-dir $OUT >> $L/measure.log 2>&1; rc=$?
  say "measure exit=$rc; free VRAM now $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) MiB"
  [ $rc = 75 ] || exit $rc
  last=""; sleep 60
done
