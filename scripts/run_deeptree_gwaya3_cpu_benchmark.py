#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Run and seal the CPU-only (`0 MiB` GPU) JEPA-X^3/X^4 x GWAYA v3/v4 Deep-Tree & Router benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hivemind.jepa.deeptree_pr_decomposer_gwaya3 import (
    run_deeptree_gwaya3_cpu_benchmark,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--receipt",
        "--output",
        dest="receipt",
        type=Path,
        default=ROOT / "artifacts" / "experiments" / "E_DEEPTREE_GWAYA3_CPU_BENCHMARK_2026-12-26.json",
    )
    args = ap.parse_args(argv)

    report = run_deeptree_gwaya3_cpu_benchmark(repo_root=ROOT)
    report["recorded_at_utc"] = datetime.now(UTC).replace(microsecond=0).isoformat()
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
