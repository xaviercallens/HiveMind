#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CLI entrypoint for JEPA-X multi-domain routing, scorecard, and local project scanning."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from hivemind.jepa.jepa_x_project_scanner import (  # noqa: E402
    format_scan_report_markdown,
    scan_workspace_projects_with_jepa_x,
)
from hivemind.jepa.jepa_x_specialist_router import (  # noqa: E402
    route_jepa_x_prompt,
    summarize_registry_scorecard,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="JEPA-X Multi-Domain Router, Scorecard & Torch-Free Local Project Scanner"
    )
    parser.add_argument("--scorecard", action="store_true", help="Print all promoted JEPA-X ker(V_0) specialists.")
    parser.add_argument("--route", default=None, help="Route a prompt via route_jepa_x_prompt (Lesson I4 + T23).")
    parser.add_argument("--prefer-edge-15b", action="store_true", help="Prefer 1.54B edge scale when routing.")
    parser.add_argument("--scan", action="store_true", help="Scan public local repositories with JEPA-X.")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path("/home/callensxavier_gmail_com"),
        help="Workspace directory containing local repositories.",
    )
    parser.add_argument(
        "--repo",
        action="append",
        default=None,
        help="Specific repository directory name under --workspace (repeatable).",
    )
    parser.add_argument("--live-embed", action="store_true", help="Query :8096 Run 6F CPU embedder (0 MiB VRAM).")
    parser.add_argument("--live-trap", action="store_true", help="Query :8094/v2/jepa/score_trap on Lean theorems.")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional JSON receipt output path.")
    parser.add_argument("--markdown", action="store_true", help="Print Markdown summary table.")
    parser.add_argument("--json", action="store_true", dest="json_output", help="Emit JSON output.")
    args = parser.parse_args(argv)

    if args.scorecard:
        payload = {"specialists": summarize_registry_scorecard()}
        print(json.dumps(payload, indent=2))
        return 0

    if args.route is not None:
        dec = route_jepa_x_prompt(str(args.route), prefer_edge_15b=bool(args.prefer_edge_15b))
        out = {
            "mode": dec.mode,
            "primary_adapter_id": dec.primary_adapter_id,
            "adapter_weights": dec.adapter_weights,
            "recommended_scale": dec.recommended_scale,
            "matched_signals": dec.matched_signals,
            "rationale": dec.rationale,
        }
        print(json.dumps(out, indent=2))
        return 0

    if args.scan or args.repo is not None or args.output_json is not None or args.markdown:
        receipt = scan_workspace_projects_with_jepa_x(
            args.workspace,
            repo_names=args.repo,
            enable_live_embed=bool(args.live_embed),
            enable_live_trap=bool(args.live_trap),
        )
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        if args.json_output or not args.markdown:
            print(json.dumps(receipt, indent=2))
        if args.markdown:
            print(format_scan_report_markdown(receipt))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
