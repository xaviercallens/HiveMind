#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CPU-only Honest AUROC scorer for JEPA-X^2 domains (Rust, Bio, Quantum, Lean, Python, Physics).

Matches the exact Phase 0 / Phase 2 contract of `scripts/launch_jepa_x2_t4_campaign.sh`:
  - `--domain <key> --phase baseline|treatment --checkpoint <path> --output <json>`
  - `--pairs-jsonl <path>` (JSONL rows with `id`, `label` in {0, 1}, `score` or `energy`,
    plus optional `prompt`, `code`, `family`).
  - `--train-jsonl <path>` (optional training texts for char 5-gram Jaccard `< 0.85` dedup).
  - `--baseline-json <path>` (required for paired `delta_auroc` when `--phase treatment`).
  - `--audit-language python|lean4|rust` (optional vendored GWAYA AST filter excluding trivial
    placeholder positives/negatives so AUROC measures real discrimination, not stub detection).

Fail-closed guarantees:
  - Refuses to proceed if `CUDA_VISIBLE_DEVICES` is unset? Sets it only inside `main()` to `""`
    (never at module import time) so pytest collection has zero env side effects.
  - Exits non-zero if `n_pos < min_per_class` or `n_neg < min_per_class` or `n_total < min_pairs`.
  - Emits a SHA-256 sealed JSON receipt with per-item aligned scores so Phase 2 computes an exact
    paired bootstrap `delta_auroc` CI on the identical held-out set.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hivemind.jepa.honest_auroc import (  # noqa: E402
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_MAX_JACCARD,
    DEFAULT_MIN_PAIRS,
    DEFAULT_MIN_PER_CLASS,
    HONEST_AUROC_RECEIPT_SCHEMA,
    bootstrap_auroc_ci,
    filter_near_duplicates,
    paired_delta_auroc_ci,
    seal_receipt,
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            rows.append(obj)
    return rows


def _load_gwaya_auditor() -> Any | None:
    audit_path = ROOT / "third_party" / "gwaya" / "ast_audit.py"
    if not audit_path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_hivemind_scorer_gwaya_ast", audit_path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return getattr(mod, "ZeroStubAudit", None)


def _is_ast_clean(code: str, language: str, auditor: Any) -> bool:
    if language == "python":
        return bool(auditor.audit_python_code(code).is_clean)
    if language == "lean4":
        return bool(auditor.audit_lean_code(code).is_clean)
    if language == "rust":
        return bool(auditor.audit_rust_code(code).is_clean)
    return True


def _extract_score(row: dict[str, Any], *, negate_scores: bool) -> float:
    if "score" in row and row["score"] is not None:
        val = float(row["score"])
        return -val if negate_scores else val
    if "energy" in row and row["energy"] is not None:
        # Convention: lower JEPA energy = more valid -> negate to score
        return -float(row["energy"])
    raise ValueError(f"Row {row.get('id', '<unknown>')} missing numeric 'score' or 'energy' field.")


def main(argv: list[str] | None = None) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("OLLAMA_NUM_GPU", "0")

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--domain", required=True)
    ap.add_argument("--phase", required=True, choices=["baseline", "treatment"])
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--pairs-jsonl", type=Path, default=None)
    ap.add_argument("--train-jsonl", type=Path, default=None)
    ap.add_argument("--baseline-json", type=Path, default=None)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES)
    ap.add_argument("--min-pairs", type=int, default=DEFAULT_MIN_PAIRS)
    ap.add_argument("--min-per-class", type=int, default=DEFAULT_MIN_PER_CLASS)
    ap.add_argument("--min-clusters", type=int, default=0, help="Fail closed if distinct cluster count < N (0 = report power only)")
    ap.add_argument("--max-jaccard", type=float, default=DEFAULT_MAX_JACCARD)
    ap.add_argument("--negate-scores", action="store_true")
    ap.add_argument("--audit-language", default="", choices=["", "python", "lean4", "rust"])
    ap.add_argument("--seed", type=int, default=20261217)
    args = ap.parse_args(argv)

    pairs_path = args.pairs_jsonl or (ROOT / "artifacts" / "experiments" / f"eval_pairs_{args.domain}.jsonl")
    if not pairs_path.is_file():
        print(
            f"REFUSED: held-out pairs file not found: {pairs_path}. "
            "Supply --pairs-jsonl with >= 24 oracle-verified positives and >= 24 oracle-rejected near-misses.",
            file=sys.stderr,
        )
        return 2

    rows = _read_jsonl(pairs_path)
    dropped_dups = 0
    if args.train_jsonl is not None:
        if not args.train_jsonl.is_file():
            print(f"REFUSED: --train-jsonl not found: {args.train_jsonl}", file=sys.stderr)
            return 2
        train_rows = _read_jsonl(args.train_jsonl)
        train_texts: list[str] = []
        for tr in train_rows:
            for k in ("prompt", "code", "text", "view_a", "view_b"):
                if tr.get(k):
                    train_texts.append(str(tr[k]))
        rows, dropped_dups = filter_near_duplicates(rows, train_texts, max_jaccard=float(args.max_jaccard))

    dropped_placeholders = 0
    if args.audit_language:
        auditor = _load_gwaya_auditor()
        if auditor is None:
            print("REFUSED: vendored GWAYA AST auditor unavailable.", file=sys.stderr)
            return 2
        clean_rows: list[dict[str, Any]] = []
        for r in rows:
            code_txt = str(r.get("code") or "")
            if code_txt and not _is_ast_clean(code_txt, args.audit_language, auditor):
                dropped_placeholders += 1
                continue
            clean_rows.append(r)
        rows = clean_rows

    has_clusters = any(str(r.get("cluster") or "").strip() for r in rows)
    pos_items: list[tuple[str, float, str]] = []
    neg_items: list[tuple[str, float, str]] = []
    by_family: dict[str, tuple[list[float], list[float], list[str], list[str]]] = {}
    for idx, r in enumerate(rows):
        item_id = str(r.get("id") or f"row_{idx}")
        label = int(r["label"])
        if label not in (0, 1):
            print(f"REFUSED: row '{item_id}' has invalid label {label} (expected 0 or 1).", file=sys.stderr)
            return 2
        score = _extract_score(r, negate_scores=bool(args.negate_scores))
        cluster_id = str(r.get("cluster") or "").strip() or item_id
        fam = str(r.get("family") or "default")
        fp, fn, fcp, fcn = by_family.setdefault(fam, ([], [], [], []))
        if label == 1:
            pos_items.append((item_id, score, cluster_id))
            fp.append(score)
            fcp.append(cluster_id)
        else:
            neg_items.append((item_id, score, cluster_id))
            fn.append(score)
            fcn.append(cluster_id)

    pos_items.sort(key=lambda x: x[0])
    neg_items.sort(key=lambda x: x[0])
    n_pos, n_neg = len(pos_items), len(neg_items)
    n_total = n_pos + n_neg
    if n_pos < args.min_per_class or n_neg < args.min_per_class or n_total < args.min_pairs:
        print(
            f"REFUSED (small_n_not_informative): got n_pos={n_pos}, n_neg={n_neg} (total={n_total}); "
            f"contract requires n_pos>={args.min_per_class}, n_neg>={args.min_per_class}, total>={args.min_pairs}.",
            file=sys.stderr,
        )
        return 2

    pos_scores = [s for _, s, _ in pos_items]
    neg_scores = [s for _, s, _ in neg_items]
    pos_clusters = [c for _, _, c in pos_items] if has_clusters else None
    neg_clusters = [c for _, _, c in neg_items] if has_clusters else None
    n_clusters = len(set(pos_clusters) | set(neg_clusters)) if (pos_clusters is not None and neg_clusters is not None) else n_total
    if args.min_clusters > 0 and n_clusters < args.min_clusters:
        print(
            f"REFUSED (underpowered_clusters): got n_clusters={n_clusters} < --min-clusters {args.min_clusters}.",
            file=sys.stderr,
        )
        return 2

    stats = bootstrap_auroc_ci(
        pos_scores,
        neg_scores,
        pos_clusters=pos_clusters,
        neg_clusters=neg_clusters,
        n_boot=int(args.n_boot),
        seed=int(args.seed),
        min_clusters_power=int(args.min_pairs),
    )

    family_stats: dict[str, Any] = {}
    for fam, (fp, fn, fcp, fcn) in sorted(by_family.items()):
        if fp and fn:
            family_stats[fam] = bootstrap_auroc_ci(
                fp,
                fn,
                pos_clusters=fcp if has_clusters else None,
                neg_clusters=fcn if has_clusters else None,
                n_boot=min(int(args.n_boot), 2000),
                seed=int(args.seed),
                min_clusters_power=int(args.min_pairs),
            )

    paired: dict[str, Any] | None = None
    if args.phase == "treatment" and args.baseline_json is not None:
        if not args.baseline_json.is_file():
            print(f"REFUSED: --baseline-json not found: {args.baseline_json}", file=sys.stderr)
            return 2
        base_doc = json.loads(args.baseline_json.read_text(encoding="utf-8"))
        base_pos_map = {str(k): float(v) for k, v in base_doc.get("pos_scores_by_id", {}).items()}
        base_neg_map = {str(k): float(v) for k, v in base_doc.get("neg_scores_by_id", {}).items()}
        common_pos = sorted(k for k, _, _ in pos_items if k in base_pos_map)
        common_neg = sorted(k for k, _, _ in neg_items if k in base_neg_map)
        if len(common_pos) != n_pos or len(common_neg) != n_neg:
            print(
                f"REFUSED: baseline/treatment ID mismatch (common pos={len(common_pos)}/{n_pos}, neg={len(common_neg)}/{n_neg}).",
                file=sys.stderr,
            )
            return 2
        treat_pos_map = {k: s for k, s, _ in pos_items}
        treat_neg_map = {k: s for k, s, _ in neg_items}
        treat_pos_c_map = {k: c for k, _, c in pos_items}
        treat_neg_c_map = {k: c for k, _, c in neg_items}
        base_pos_c_map = {str(k): str(v) for k, v in base_doc.get("pos_clusters_by_id", {}).items()}
        base_neg_c_map = {str(k): str(v) for k, v in base_doc.get("neg_clusters_by_id", {}).items()}
        use_paired_clusters = has_clusters or bool(base_pos_c_map and base_neg_c_map)
        paired_pc = [treat_pos_c_map[k] if has_clusters else base_pos_c_map.get(k, k) for k in common_pos] if use_paired_clusters else None
        paired_nc = [treat_neg_c_map[k] if has_clusters else base_neg_c_map.get(k, k) for k in common_neg] if use_paired_clusters else None
        paired = paired_delta_auroc_ci(
            [base_pos_map[k] for k in common_pos],
            [base_neg_map[k] for k in common_neg],
            [treat_pos_map[k] for k in common_pos],
            [treat_neg_map[k] for k in common_neg],
            pos_clusters=paired_pc,
            neg_clusters=paired_nc,
            n_boot=int(args.n_boot),
            seed=int(args.seed),
            min_clusters_power=int(args.min_pairs),
        )

    receipt_body: dict[str, Any] = {
        "schema": HONEST_AUROC_RECEIPT_SCHEMA,
        "generated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "domain": args.domain,
        "phase": args.phase,
        "checkpoint": args.checkpoint,
        "pairs_jsonl": str(pairs_path),
        "cpu_only_vram_mib": 0,
        "bootstrap_unit": stats["bootstrap_unit"],
        "n_clusters": int(n_clusters),
        "dropped_near_duplicates": dropped_dups,
        "dropped_placeholders": dropped_placeholders,
        "max_jaccard": float(args.max_jaccard),
        "metrics": stats,
        "by_family": family_stats,
        "paired_vs_baseline": paired,
        "pos_scores_by_id": {k: round(s, 8) for k, s, _ in pos_items},
        "neg_scores_by_id": {k: round(s, 8) for k, s, _ in neg_items},
    }
    if has_clusters:
        receipt_body["pos_clusters_by_id"] = {k: c for k, _, c in pos_items}
        receipt_body["neg_clusters_by_id"] = {k: c for k, _, c in neg_items}

    receipt = seal_receipt(receipt_body)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[{args.domain}:{args.phase}] AUROC={stats['auroc']:.4f} "
        f"95%CI=[{stats['ci_low']:.4f}, {stats['ci_high']:.4f}] "
        f"(unit={stats['bootstrap_unit']}, n_pos={n_pos}, n_neg={n_neg}, "
        f"n_clusters={n_clusters}, power_ok={stats['power_adequate']}, "
        f"sha256={receipt['receipt_sha256'][:16]}...)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
