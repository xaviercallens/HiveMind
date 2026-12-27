#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Run and seal the CPU-only (`0 MiB` GPU) HiveMind Self-Dogfooding & ASH v1.0.0 integration proof."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hivemind.router.hivemind_self_dogfooding import (
    run_hivemind_self_dogfooding_verification,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--receipt",
        "--output",
        dest="receipt",
        type=Path,
        default=ROOT / "artifacts" / "experiments" / "E_HIVEMIND_SELF_DOGFOODING_ASH_V100_2026-12-27.json",
    )
    args = ap.parse_args(argv)

    report = run_hivemind_self_dogfooding_verification()
    report["recorded_at_utc"] = datetime.now(UTC).replace(microsecond=0).isoformat()
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
