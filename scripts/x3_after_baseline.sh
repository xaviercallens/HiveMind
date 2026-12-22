#!/usr/bin/env bash
# E17 / JEPA-X3 orchestrator: wait for the X3-0 baseline receipt, check the G0'' receipt, and ONLY then launch X3-2.
#
#   scripts/x3_after_baseline.sh --hard-stop "2026-12-22 23:00" [--dry-run] [options]
#
# This script uses no GPU itself (it runs python checks with CUDA_VISIBLE_DEVICES="" and only calls `ollama ps`, never inference).
# The trainer takes the shared GPU lease itself (scripts/jepax3_x32_trainer.py: holder hivemind-e17-x32, heartbeat) and keeps its own
# >= 4,300 MiB VRAM guard. Order: PAUSE check -> wait for baseline receipt (valid JSON) -> copy it into this repo's
# artifacts/experiments (the trainer looks there) -> G0'' receipt check (scripts/jepax3_g0pp.py --check; G0'' is never recomputed here)
# -> interpreter check (torch with CUDA, tokenizers) -> wait for no resident Ollama model -> PAUSE check again -> trainer under
# `timeout` until the hard stop. Exit codes: 0 trainer ran and exited 0; 2/3/124.. trainer's own (2 = X3-2 NOT RUN, 3 = aborted, resumable);
# 10 PAUSE present; 11 G0'' not passed or missing (X3-2 NOT launched); 12 interpreter lacks CUDA torch; 75 timed out waiting.
# The baseline receipt must be complete (verdict BASELINE_RECORDED, not "partial"); a partial or NOT_RUN receipt keeps the script waiting.
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
AGORA=/mnt/disks/disk-socrateai-local-1/agora_control
BASELINE_DIR="$AGORA/worktrees/x3-0-baseline/artifacts/experiments"   # where launch.sh of x3-0-baseline-20261222 writes (cwd = that worktree)
DATA="$AGORA/exports/e_jepax3_x31"
TOKENIZER=""
PY=/home/callensxavier_gmail_com/HiveMind/.venv/bin/python           # torch 2.6.0+cu124, tokenizers; no stim (not needed for --check)
TRAINER="$REPO/scripts/jepax3_x32_trainer.py"
CHECKER="$REPO/scripts/jepax3_g0pp.py"
OUT=/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/e17_x32
PAUSE_FILE="$HOME/ops/PAUSE"
LOG="$AGORA/verified_runs/x3_after_baseline/run.log"
POLL=60; HARD_STOP=""; DRY=0; OLLAMA_PS="ollama ps"; CUDA_CHECK=1; G0PP=""
while [ $# -gt 0 ]; do case "$1" in
  --hard-stop) HARD_STOP="$2"; shift 2;;     # any `date -d` string, UTC; the trainer is killed then (resumable from its checkpoints)
  --baseline-dir) BASELINE_DIR="$2"; shift 2;;  --data) DATA="$2"; shift 2;;  --tokenizer) TOKENIZER="$2"; shift 2;;
  --python) PY="$2"; shift 2;;  --trainer) TRAINER="$2"; shift 2;;  --checker) CHECKER="$2"; shift 2;;  --out) OUT="$2"; shift 2;;
  --repo) REPO="$2"; shift 2;;  --pause-file) PAUSE_FILE="$2"; shift 2;;  --log) LOG="$2"; shift 2;;  --poll) POLL="$2"; shift 2;;
  --g0pp-receipt) G0PP="$2"; shift 2;;  --ollama-ps) OLLAMA_PS="$2"; shift 2;;  --no-cuda-check) CUDA_CHECK=0; shift;;
  --dry-run) DRY=1; shift;;
  -h|--help) sed -n 2,16p "$0"; exit 0;;
  *) echo "unknown argument $1" >&2; exit 64;; esac; done
[ -n "$HARD_STOP" ] || { echo "--hard-stop is required" >&2; exit 64; }
END=$(date -u -d "$HARD_STOP" +%s) || { echo "bad --hard-stop" >&2; exit 64; }
if [ -z "$TOKENIZER" ]; then
  TOKENIZER=$(ls /mnt/disks/disk-socrateai-local-1/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/*/tokenizer.json 2>/dev/null | head -1)
fi
mkdir -p "$(dirname "$LOG")"
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG" >&2; }
paused() { [ -f "$PAUSE_FILE" ] && { say "PAUSE file present ($PAUSE_FILE): nothing launched"; return 0; }; return 1; }

paused && exit 10
say "start: repo=$REPO baseline_dir=$BASELINE_DIR hard_stop=$HARD_STOP dry_run=$DRY"

# 1. baseline receipt (valid JSON), in the baseline worktree or already in this repo
found=""
while :; do
  for d in "$BASELINE_DIR" "$REPO/artifacts/experiments"; do
    for f in "$d"/E_JEPAX3_GOODVIEWS_X3_0_BASELINE_*.json; do
      # A receipt counts only when it is COMPLETE: scripts/rescore_jepa_x_bio_quantum.py writes {"partial": true, "per_seed": [...]}
      # after each seed and the final receipt (verdict BASELINE_RECORDED) only at the end. Accepting any valid JSON launched
      # X3-2 while X3-0 was still running (2026-12-22 08:55Z).
      [ -f "$f" ] && CUDA_VISIBLE_DEVICES="" "$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if isinstance(d, dict) and d.get('verdict') == 'BASELINE_RECORDED' and not d.get('partial') else 1)" "$f" 2>/dev/null && { found="$f"; break 2; }
    done
  done
  [ -n "$found" ] && break
  [ "$(date -u +%s)" -lt "$END" ] || { say "hard stop reached while waiting for the X3-0 baseline receipt: X3-2 NOT launched"; exit 75; }
  paused && exit 10
  sleep "$POLL"
done
say "X3-0 baseline receipt: $found (sha256 $(sha256sum "$found" | cut -d' ' -f1))"
mkdir -p "$REPO/artifacts/experiments"
[ -e "$REPO/artifacts/experiments/$(basename "$found")" ] || { cp -n "$found" "$REPO/artifacts/experiments/" && say "copied the receipt into $REPO/artifacts/experiments (uncommitted)"; }

# 2. G0'' receipt (computed once, committed in artifacts/experiments; never recomputed here)
if [ -z "$G0PP" ]; then G0PP=$(ls "$REPO"/artifacts/experiments/E_JEPAX3_GOODVIEWS_G0PP_*.json 2>/dev/null | tail -1); fi
if [ -z "$G0PP" ] || ! res=$(CUDA_VISIBLE_DEVICES="" "$PY" "$CHECKER" --check "$G0PP" --data "$DATA" --tokenizer "$TOKENIZER"); then
  say "G0'' NOT passed or missing (${G0PP:-no receipt}): ${res:-}. X3-2 NOT launched"; exit 11
fi
say "G0'' receipt check: $res"

# 3. interpreter with CUDA torch (import only, CUDA hidden so no GPU is touched)
if [ "$CUDA_CHECK" = 1 ]; then
  CUDA_VISIBLE_DEVICES="" "$PY" -c "import torch, tokenizers; assert torch.version.cuda, 'CPU-only torch'" 2>/dev/null \
    || { say "$PY has no CUDA torch/tokenizers: X3-2 NOT launched"; exit 12; }
fi

# 4. never launch over a resident Ollama model (read-only listing, as the X3-0 launcher does)
until [ -z "$($OLLAMA_PS 2>/dev/null | tail -n +2)" ]; do
  [ "$(date -u +%s)" -lt "$END" ] || { say "an Ollama model stayed loaded until the hard stop: X3-2 NOT launched"; exit 75; }
  paused && exit 10
  sleep "$POLL"
done
paused && exit 10
left=$((END - $(date -u +%s)))
[ "$left" -gt 0 ] || { say "hard stop already passed: X3-2 NOT launched"; exit 75; }

# 5. X3-2 (the trainer takes the GPU lease, checks X3-0/G0'/filters/VRAM itself, resumes from its checkpoints if relaunched)
RECEIPT="$REPO/artifacts/experiments/E_JEPAX3_GOODVIEWS_X3_2_$(date -u +%F).json"
CMD=(timeout --signal=TERM --kill-after=120 "$left" nice -n 10 "$PY" "$TRAINER" --tokenizer "$TOKENIZER" --data "$DATA" --out "$OUT"
     --repo "$REPO" --receipt "$RECEIPT")
if [ "$DRY" = 1 ]; then say "DRY RUN, would run: ${CMD[*]}"; exit 0; fi
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
say "launching X3-2 (hard stop in ${left}s): ${CMD[*]}"
"${CMD[@]}" >> "$(dirname "$LOG")/x32.log" 2>&1
rc=$?
say "X3-2 exited rc=$rc (0 done, 2 NOT RUN, 3 aborted/resumable, 124 hard stop)"
exit $rc
