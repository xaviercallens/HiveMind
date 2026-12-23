#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Write a NEW adapter-registry file for one DPO v4 run, only if every receipt seal and adapter hash verifies.

CPU only: reads receipts and hashes adapter files; loads no model. Refuses to touch an existing registry file.

    CUDA_VISIBLE_DEVICES="" python3 scripts/register_dpo_v4_adapters.py \
        --run-dir /mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/dpo_v4_20261223/quantum \
        --registry artifacts/experiments/E_JEPAX2_DPO_V4_QUANTUM_ADAPTER_REGISTRY_2026-12-23.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hivemind.jepa.dpo_v4_adapter_registration import RegistrationRefused, register_dpo_v4_run  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--registry", type=Path, required=True, help="new file; refused if it exists")
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    args = ap.parse_args(argv)
    try:
        out = register_dpo_v4_run(args.run_dir, args.registry, base_model=args.base_model)
    except RegistrationRefused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    summary = {k: v for k, v in out.items() if k != "seeds"}
    summary["seeds"] = {k: {f: v[f] for f in ("adapter_dir", "heldout_receipt_sha256", "seed_receipt_sha256")}
                        for k, v in out["seeds"].items()}
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
