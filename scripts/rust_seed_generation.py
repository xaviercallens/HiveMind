#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""GPU seed generation for the Rust part of the Lean/Rust extension (pre-registration §4.2 R-M, §5 step 8; P-B6).

PREPARED, NOT RUN. MultiPL-E Rust sets have no reference solutions, so valid seeds must come from model samples:
``qwen2.5-coder:7b-instruct`` on local Ollama, ``--samples`` per task, each later labelled on CPU by the full test.

Sets:
- ``mbpp-rs`` (default): the source of Rust **part B** data (train / inner-val / held-out of the DPO judge).
- ``humaneval-rs``: **part-A harness controls only** (P-R3 "known-good" bodies, §3.5). These samples are never part-B
  data, because A and B must share no tasks (§9).

Modes:
- ``--dry-run``: no network, no GPU, no torch import. Prints and optionally writes the plan (tasks, calls, estimated
  T4 time). This is the only mode exercised so far.
- real run: needs ``--go`` (owner go for this step), ``--hard-stop-utc`` (ISO with ``+00:00``), a ``--receipt`` path
  that does not exist yet, and must run under the shared T4 lease, e.g.::

    python scripts/t4_gpu_lease.py run --need-mib 6000 --wait-s 600 -- \
      python scripts/rust_seed_generation.py --go --hard-stop-utc 2026-12-24T06:00:00+00:00 \
      --receipt /mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/rust_seeds_v1/mbpp-rs.receipt.json

  The lease check is fail-closed: the lease lock must be held by an ancestor of this process (``/proc/locks``); a
  lock held by an unrelated job means another job owns the GPU, so it refuses.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
MULTIPL_E = Path.home() / ".cache/huggingface/hub/datasets--nuprl--MultiPL-E/snapshots"
LEASE_LOCK = Path("/mnt/disks/disk-socrateai-local-1/hivemind_telemetry/t4_gpu.lock")
OUT_ROOT = Path("/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/rust_seeds_v1")
MODEL = "qwen2.5-coder:7b-instruct"
OLLAMA = "http://127.0.0.1:11434"
SECONDS_PER_CALL = 2.0  # GWAYA v3 per-call time on the T4 (pre-registration §5)
MARGIN = 1.25
SEED = 20261223
PROTECTED = "/opt/hivemind/t4"
INSTRUCTION = ("Complete the following Rust function. Reply with the function body only, then the closing brace.\n\n")


def load_tasks(subset: str) -> tuple[list[dict[str, Any]], Path]:
    import pandas as pd

    found = sorted(MULTIPL_E.glob(f"*/{subset}/test-*.parquet"))
    if len(found) != 1:
        raise SystemExit(f"expected one {subset} parquet, found {len(found)}")
    df = pd.read_parquet(found[0])
    tasks = [{"name": str(r["name"]), "prompt": str(r["prompt"]), "stop": list(r["stop_tokens"])}
             for _, r in df.sort_values("name").iterrows()]
    return tasks, found[0]


def plan(subset: str, samples: int, temperature: float) -> dict[str, Any]:
    tasks, pq = load_tasks(subset)
    calls = len(tasks) * samples
    return {
        "subset": subset, "role": "part-B data (R-M)" if subset == "mbpp-rs" else "part-A harness controls only (P-R3)",
        "source_parquet": str(pq), "source_sha256": hashlib.sha256(pq.read_bytes()).hexdigest(), "tasks": len(tasks),
        "samples_per_task": samples, "calls": calls, "model": MODEL, "temperature": temperature, "seed_base": SEED,
        "options": {"num_ctx": 2048, "num_predict": 512, "temperature": temperature},
        "estimated_t4_s": round(calls * SECONDS_PER_CALL), "estimated_t4_h_with_margin": round(calls * SECONDS_PER_CALL * MARGIN / 3600, 2),
        "labelling": "CPU, after generation: full MultiPL-E main compiled and run (scripts/rust_humaneval_harness.py style)",
        "status": "dry-run plan; no call was made",
    }


def _ancestors(pid: int) -> set[int]:
    out: set[int] = set()
    while pid > 1 and pid not in out:
        out.add(pid)
        try:
            stat = Path(f"/proc/{pid}/stat").read_text()
        except OSError:
            break
        pid = int(stat.rsplit(")", 1)[1].split()[1])
    return out


def lease_held_by_ancestor(lock: Path | None = None) -> bool:
    """True iff the shared T4 lease lock is held by this process or one of its ancestors (the lease wrapper).

    A lock held by an unrelated job (e.g. another experiment under the lease) does NOT count: that job owns the GPU.
    """
    lock = Path(lock or LEASE_LOCK)  # read at call time
    try:
        st = lock.stat()
    except OSError:
        return False
    holders = set()
    for line in Path("/proc/locks").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 6 and parts[1] == "FLOCK":
            try:
                pid = int(parts[4])
                ino = int(parts[5].rsplit(":", 1)[1])
            except (ValueError, IndexError):
                continue
            if ino == st.st_ino:
                holders.add(pid)
    return bool(holders & _ancestors(os.getpid()))


def preflight(args: argparse.Namespace) -> None:
    if not args.go:
        raise SystemExit("refused: the real run needs --go (an owner go for the seed-generation step, P-B6)")
    if not args.hard_stop_utc or args.hard_stop_utc.endswith("Z"):
        raise SystemExit("refused: --hard-stop-utc is required, as ISO with +00:00 (not Z)")
    if datetime.fromisoformat(args.hard_stop_utc) <= datetime.now(timezone.utc):  # noqa: UP017 - py3.10
        raise SystemExit("refused: --hard-stop-utc is in the past")
    if not args.receipt:
        raise SystemExit("refused: --receipt is required")
    r = Path(args.receipt).resolve()
    if str(r).startswith(PROTECTED):
        raise SystemExit(f"refused: receipt under {PROTECTED}")
    if r.exists():
        raise SystemExit(f"refused: receipt {r} exists (never overwritten)")
    if not lease_held_by_ancestor():
        raise SystemExit("refused: not running under scripts/t4_gpu_lease.py (the lease lock is not held by an "
                         "ancestor of this process)")


def generate(args: argparse.Namespace) -> int:
    preflight(args)
    tasks, pq = load_tasks(args.set)
    hard = datetime.fromisoformat(args.hard_stop_utc).timestamp()
    receipt = Path(args.receipt)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    samples_p = receipt.with_suffix(".samples.jsonl")
    n = 0
    t0 = time.time()
    with open(samples_p, "x", encoding="utf-8") as out:
        for t in tasks:
            for s in range(args.samples):
                if time.time() >= hard:
                    break
                body = {"model": MODEL, "prompt": INSTRUCTION + t["prompt"], "stream": False,
                        "options": {"num_ctx": 2048, "num_predict": 512, "temperature": args.temperature,
                                    "seed": SEED + s, "stop": t["stop"]}}
                req = urllib.request.Request(OLLAMA + "/api/generate", data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=120) as resp:
                    txt = json.loads(resp.read())["response"]
                out.write(json.dumps({"name": t["name"], "sample": s, "completion": txt}) + "\n")
                out.flush()
                n += 1
    status = "COMPLETE" if n == len(tasks) * args.samples else "ABORTED"
    receipt.write_text(json.dumps({"plan": plan(args.set, args.samples, args.temperature), "calls_done": n,
                                   "status": status, "seconds": round(time.time() - t0, 1),
                                   "source_parquet": str(pq)}, indent=1) + "\n", encoding="utf-8")
    return 0 if status == "COMPLETE" else 3


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--set", choices=("mbpp-rs", "humaneval-rs"), default="mbpp-rs")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--plan-out", type=Path, default=None)
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--hard-stop-utc", default="")
    ap.add_argument("--receipt", default="")
    args = ap.parse_args(argv)
    if args.dry_run:
        p = plan(args.set, args.samples, args.temperature)
        print(json.dumps(p, indent=1))
        if args.plan_out:
            args.plan_out.write_text(json.dumps(p, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        return 0
    return generate(args)


if __name__ == "__main__":
    sys.exit(main())
