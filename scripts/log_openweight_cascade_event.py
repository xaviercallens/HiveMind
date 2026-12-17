#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Append-only Open-Weight vs Frontier cascade event logger & Dream JSONL exporter.

Wires `OpenWeightSplitTracker` and `export_cascade_to_dream_jsonl` from
`src/hivemind/jepa/openweight_cascade_monitor.py` (merged in PR #1179) so real local/open-weight
vs frontier routing ratios and failure buckets are persisted and consumed by
`scripts/generate_4h_jepa_x2_progress_report.py`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hivemind.jepa.openweight_cascade_monitor import (  # noqa: E402
    FAILURE_BUCKETS,
    VALID_RESOLVERS,
    OpenWeightSplitTracker,
    export_cascade_to_dream_jsonl,
)

DEFAULT_LOG = ROOT / "artifacts" / "telemetry" / "openweight_cascade_events.jsonl"


def _load_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log", type=Path, default=DEFAULT_LOG)
    ap.add_argument("--record", action="store_true", help="Append one cascade resolution event")
    ap.add_argument("--task-id", default="")
    ap.add_argument("--domain", default="general")
    ap.add_argument("--resolved-by", default="", choices=["", *sorted(VALID_RESOLVERS)])
    ap.add_argument("--wave", type=int, default=1)
    ap.add_argument("--turn1-failure", default=None, choices=[None, *FAILURE_BUCKETS])
    ap.add_argument("--turn2-failure", default=None, choices=[None, *FAILURE_BUCKETS])
    ap.add_argument("--prompt", default="")
    ap.add_argument("--failed-code", default="")
    ap.add_argument("--verified-code", default="")
    ap.add_argument("--verifier-stderr", default="")
    ap.add_argument("--summary", action="store_true", help="Print current open-weight vs frontier summary JSON")
    ap.add_argument("--export-dream-dir", type=Path, default=None, help="Export deduplicated sft/dpo/grpo JSONL for Dream")
    args = ap.parse_args(argv)

    if args.record:
        if not args.task_id or not args.resolved_by:
            print("REFUSED: --record requires --task-id and --resolved-by.", file=sys.stderr)
            return 2
        event: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "task_id": args.task_id,
            "domain": args.domain,
            "resolved_by": args.resolved_by,
            "wave": int(args.wave),
            "turn1_failure_bucket": args.turn1_failure,
            "turn2_failure_bucket": args.turn2_failure,
        }
        if args.prompt and args.failed_code and args.verified_code:
            event.update(
                {
                    "prompt": args.prompt,
                    "failed_code": args.failed_code,
                    "verified_code": args.verified_code,
                    "failure_bucket": args.turn1_failure or args.turn2_failure or "math_or_assertion_fail",
                    "verifier_stderr": args.verifier_stderr,
                }
            )
        args.log.parent.mkdir(parents=True, exist_ok=True)
        with args.log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")

    rows = _load_rows(args.log)
    if args.export_dream_dir is not None:
        counts = export_cascade_to_dream_jsonl(rows, args.export_dream_dir)
        print(json.dumps({"exported_to": str(args.export_dream_dir), **counts}, indent=2, sort_keys=True))

    if args.summary or (not args.record and args.export_dream_dir is None):
        tracker = OpenWeightSplitTracker()
        for r in rows:
            tracker.record(
                task_id=str(r.get("task_id") or "unknown"),
                domain=str(r.get("domain") or "general"),
                resolved_by=str(r["resolved_by"]),
                wave=int(r.get("wave") or 1),
                turn1_failure_bucket=r.get("turn1_failure_bucket"),
                turn2_failure_bucket=r.get("turn2_failure_bucket"),
            )
        print(json.dumps(tracker.summary(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
