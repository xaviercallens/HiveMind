#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CPU-only analytical audit CLI for Mistral 5 (NemoChonk) feasibility & license compliance in HiveMind."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hivemind.jepa.mistral5_feasibility import build_mistral5_feasibility_matrix  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--context-tokens", type=int, default=8_192)
    ap.add_argument(
        "--receipt",
        type=Path,
        default=ROOT / "artifacts" / "experiments" / "E_MISTRAL5_NEMOCHONK_CPU_FEASIBILITY_2026-12-24.json",
    )
    args = ap.parse_args(argv)

    report = build_mistral5_feasibility_matrix(context_tokens=args.context_tokens)
    report["recorded_at_utc"] = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    summary = {
        "schema": report["schema"],
        "t4_gpu_used_mib": report["t4_gpu_used_mib"],
        "specialist_registry_count": report["specialist_registry_count"],
        "receipt_sha256": report["receipt_sha256"],
        "verdicts": [
            {
                "profile": e["profile_id"],
                "quant": e["quant_id"],
                "verdict": e["verdict"],
                "gpu_mib": e["required_gpu_mib"],
                "cpu_gib": e["required_cpu_ram_gib"],
            }
            for e in report["evaluations"]
        ],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
