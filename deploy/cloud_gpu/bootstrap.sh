#!/usr/bin/env bash
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# Start-up script for a rented GPU pod (Runpod, Vast.ai, OpenRelay): clones the public HiveMind repo at a pinned ref,
# installs the locked environment with uv, then runs the MoE round benchmark and writes a receipt.
# It needs NO secret: the repo, the Crowd-v1 base and the datasets are public. Never put keys or tokens on a rented host.
#
# Environment (set in the template):
#   HM_REF          git ref to test (default: main)
#   HM_PRICE        the pod's USD/hour (required for the cost lines)
#   HM_PROVIDER     label, e.g. runpod-community
#   HM_REAL_DATA    1 = also time with real dataset rows (slower, closer to the T4 campaigns)
#   HM_KEEP_ALIVE   1 = keep the container running after the benchmark (to copy the receipt); default 1
set -euo pipefail
W=${WORKSPACE:-/workspace}
REF=${HM_REF:-main}
PRICE=${HM_PRICE:?set HM_PRICE to the pod price in USD/hour}
PROVIDER=${HM_PROVIDER:-unknown}
mkdir -p "$W" && cd "$W"
command -v git >/dev/null || (apt-get update -qq && apt-get install -y -qq git curl ca-certificates >/dev/null)
command -v uv >/dev/null || (curl -LsSf https://astral.sh/uv/install.sh | sh)
export PATH="$HOME/.local/bin:$PATH"
[ -d HiveMind ] || git clone -q https://github.com/xaviercallens/HiveMind.git
cd HiveMind
git fetch -q origin "$REF" && git checkout -q --detach FETCH_HEAD
echo "HiveMind at $(git rev-parse --short HEAD)"
UV_CACHE_DIR="$W/uv_cache" uv sync --frozen --python 3.11 -q
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
uv run --no-sync python deploy/cloud_gpu/bench_moe_round.py --price-per-hour "$PRICE" --provider "$PROVIDER" \
  --out "$W/bench_${PROVIDER}_synthetic_${STAMP}.json"
if [ "${HM_REAL_DATA:-0}" = "1" ]; then
  uv run --no-sync python deploy/cloud_gpu/bench_moe_round.py --price-per-hour "$PRICE" --provider "$PROVIDER" \
    --real-data --work-root "$W/hm_bench_real" --out "$W/bench_${PROVIDER}_real_${STAMP}.json"
fi
echo "receipts:"; ls -1 "$W"/bench_*.json
if [ "${HM_KEEP_ALIVE:-1}" = "1" ]; then
  echo "benchmark done; container kept alive to copy the receipts (stop the pod when finished)"
  sleep infinity
fi
