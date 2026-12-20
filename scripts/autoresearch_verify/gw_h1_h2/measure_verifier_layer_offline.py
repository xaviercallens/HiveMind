#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""EXPLORATORY offline measurement of the verifier layer on stored E16 candidates (CPU only).  It cannot promote anything.

The GW-H1/H2 Stage-A receipt stores no candidate code, so it cannot be re-verified.  The substitute is the E16 accuracy journal
(MBPP-sanitized, n=257): the data the policy and the false-VERIFIED limits were derived from, i.e. already used.
For each tier the loop's chosen VERIFIED candidate is re-checked: does the layer demote it to AUDITED?  What the loop would do after a
demotion is not measured.  ``hidden`` outcomes are used only to score the layer, never by it.

A has no same-tier pair in E16 (the loop stops at the first accepted candidate).  ``a_cross_tier_proxy`` pairs a tier's accepted
candidate with another tier's: a different design from A, reported only as a proxy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import e15_data as data  # noqa: E402
import gwaya_property_layer as layer  # noqa: E402

TIERS = ("1.5b", "3b", "7b")
PARTNER = {"1.5b": "3b", "3b": "7b", "7b": "3b"}
WORKERS = 2


def score(rows: list[tuple[bool, layer.LayerResult]]) -> dict:
    """rows: (hidden tests pass, layer result) for every candidate that passed the visible test."""
    false = [r for ok, r in rows if not ok]
    true = [r for ok, r in rows if ok]
    kept_false, kept_true = sum(r.verified for r in false), sum(r.verified for r in true)
    kept = kept_false + kept_true
    return {"verified_before": len(rows), "false_before": len(false), "false_rate_before": len(false) / len(rows) if rows else None,
            "false_removed": len(false) - kept_false, "true_before": len(true), "true_lost": len(true) - kept_true,
            "verified_after": kept, "false_after": kept_false, "false_rate_after": kept_false / kept if kept else None,
            "audited_reasons": dict(Counter(r.reason.split(":")[0] for _, r in rows if not r.verified).most_common()),
            "true_lost_reasons": dict(Counter(r.reason.split(":")[0] for r in true if not r.verified).most_common())}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--journal", type=Path, required=True, help="E16_gwaya_lite_t4_journal_acc.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    raw = a.journal.read_bytes()
    recs = {r["key"]: r for r in map(json.loads, raw.decode().splitlines())}
    problems = {p.key: p for p in data.load_mbpp_eval()}
    accepted = {t: {r["problem"]: r for k, r in recs.items() if k.startswith(f"L4096:{t}:") and r["verified_visible"]} for t in TIERS}
    code = {t: {k: data.extract_code(r["text"]) or "" for k, r in accepted[t].items()} for t in TIERS}

    def check(job: tuple[str, str]) -> dict:
        tier, key = job
        p, src = problems[key], code[tier][key]
        args = (p.user_text, p.visible_tests[0], p.setup)
        partner = code[PARTNER[tier]].get(key)
        base = layer.base_check(src, p.visible_tests[0], p.setup)
        b = layer.property_check(src, *args)
        a_proxy = layer.differential_check(src, partner, *args)
        return {"tier": tier, "key": key, "hidden": bool(accepted[tier][key]["functional"]), "base": base, "b": b, "a": a_proxy, "ab": layer.combine([b, a_proxy])}

    jobs = [(t, k) for t in TIERS for k in sorted(accepted[t])]
    with ThreadPoolExecutor(WORKERS) as pool:
        done = list(pool.map(check, jobs))

    tiers = {}
    for t in TIERS:
        rows = [d for d in done if d["tier"] == t]
        tiers[t] = {"n_problems": sum(k.startswith(f"L4096:{t}:") for k in recs),
                    # the visible test is re-run here: a candidate that no longer passes it counts as demoted, and is listed
                    "base_recheck_failures": sorted(d["key"] for d in rows if d["base"].status != layer.AUDITED),
                    "b_properties": score([(d["hidden"], d["b"]) for d in rows]),
                    "a_same_tier_pairs": sum(sum(c["verified"] for c in r["candidates"]) >= 2 for r in accepted[t].values()),
                    "a_cross_tier_proxy": score([(d["hidden"], d["a"]) for d in rows]),
                    "b_and_a_proxy": score([(d["hidden"], d["ab"]) for d in rows]),
                    "identical_partner_code": sum(code[t][d["key"]] == code[PARTNER[t]].get(d["key"]) for d in rows)}
    out = {"schema": "hivemind.autoresearch_verify.verifier_layer.offline.v1",
           "label": "EXPLORATORY on already-used data (E16 MBPP-sanitized); cannot promote anything",
           "journal": a.journal.name, "journal_sha256": hashlib.sha256(raw).hexdigest(),
           "layer_sha256": hashlib.sha256((REPO_ROOT / "scripts" / "gwaya_property_layer.py").read_bytes()).hexdigest(),
           "partner_tier": PARTNER, "tiers": tiers,
           "per_problem": [{"tier": d["tier"], "key": d["key"], "hidden": d["hidden"], "b": [d["b"].status, d["b"].reason[:80]],
                            "a_proxy": [d["a"].status, d["a"].reason[:80]]} for d in done]}
    a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(tiers, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
