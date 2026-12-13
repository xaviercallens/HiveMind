#!/usr/bin/env bash
# E-JEPAX-BQ re-score (pre-registered in docs/E_JEPAX_BIO_QUANTUM_RESCORE_PREREGISTRATION.md): bio then quantum, 5 seeds each.
set -u
W=/mnt/disks/disk-socrateai-local-1
R=$W/hivemind_work/wt-jepax
PY=$W/offload_from_boot/autoevolve-venv/bin/python3.11
OUT=$W/hivemind_work/jepax_bq
cd "$R"
export PYTHONPATH="$R/scripts:$R/src" HF_HUB_DISABLE_TELEMETRY=1
echo "start $(date -u +%FT%TZ) commit $(git rev-parse --short HEAD)" >> "$OUT/run.log"
$PY -u scripts/rescore_jepa_x_bio_quantum.py --domain bio \
  --checkpoint $W/hivemind_lean4_jepa/jepa_bio_v2_7b_p0.pt --out "$OUT/rescore_bio.json" > "$OUT/bio.log" 2>&1
echo "bio rc=$? $(date -u +%FT%TZ)" >> "$OUT/run.log"
$PY -u scripts/rescore_jepa_x_bio_quantum.py --domain quantum \
  --checkpoint $W/hivemind_lean4_jepa/jepa_quantumlm_7b_nf4_p0.pt --out "$OUT/rescore_quantum.json" > "$OUT/quantum.log" 2>&1
echo "quantum rc=$? $(date -u +%FT%TZ)" >> "$OUT/run.log"
echo done >> "$OUT/run.log"
