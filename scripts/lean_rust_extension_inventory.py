#!/usr/bin/env python3
"""CPU-only inventory for the Lean 4 / Rust-Verus extension pre-registration (draft, 2026-12-23).

Reads existing local files only. It runs no model, no GPU, no Lean, no Verus, no cargo, and writes one JSON
(default: ``artifacts/experiments/E_LEAN_RUST_EXTENSION_INVENTORY_2026-12-23.json``). The counts it gives are the ones
quoted in ``docs/E_LEAN_RUST_EXTENSION_PREREGISTRATION.md`` §2 and §5.

Sections:
  lean     kernel-verified pairs of the 2026-12-20 large Lean corpus per split, and a STATIC upper bound of the
           clusters a mutation builder could use (no kernel check of any mutant was made)
  rust     the 32 wave-2 Rust/Verus clusters: length-only AUROC, how many admit the v3 length window
  multipl  MultiPL-E humaneval-rs / mbpp-rs task counts in the local HF cache
  v4err    descriptive error rates of the DPO v4 adapters on their held-out sets (computed AFTER the v4 results;
           relabels nothing)

The Lean section scans the 3 GB corpus (about 5 minutes on one core).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import statistics
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa")
LEAN_CORPUS = DATA_ROOT / "lean4_large_corpus_20261220"
RUST_WAVE2 = DATA_ROOT / "wave2_heldout_candidates" / "rust_verus.json"
MULTIPL_E = Path.home() / ".cache/huggingface/hub/datasets--nuprl--MultiPL-E/snapshots"
V4_DIR = DATA_ROOT / "dpo_v4_20261223"
DEFAULT_OUT = REPO_ROOT / "artifacts" / "experiments" / "E_LEAN_RUST_EXTENSION_INVENTORY_2026-12-23.json"
SCHEMA = "hivemind.lean_rust_extension.inventory/1"

PROOF_CHARS = (40, 400)
SWAP_PAIRS = (("add", "mul"), ("left", "right"), ("le", "lt"), ("zero", "one"), ("pos", "neg"), ("sub", "add"),
              ("min", "max"), ("inl", "inr"), ("mp", "mpr"), ("succ", "pred"))
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_'.]*")
_NUM = re.compile(r"(?<![A-Za-z_.0-9])\d+(?![.\d])")
_TACTIC = re.compile(r"\b(left|right|constructor|exact|apply|linarith|omega|simp|ring|norm_num|positivity)\b")
_HYP = re.compile(r"\b(?:intro|intros|rintro|obtain|have|fun)\s+⟨?\s*([a-z][A-Za-z0-9_']*)")
_SIMP_LIST = re.compile(r"simp(?: only)?\s*\[([^\]]*)\]")
_PAIR_ID = re.compile(r'"pair_id": "([0-9a-f]+)"')


# --------------------------------------------------------------------------------------------------- pure helpers


def lean_negative_sites(proof: str) -> int:
    """Static count of places where a near-miss mutation could be applied (sibling-name swap, numeral, tactic, line).

    An upper bound only: whether a mutant is a negative is decided by the Lean kernel, never by this count.
    """
    sites = 0
    for tok in _IDENT.findall(proof):
        parts = re.split(r"[._]", tok)
        if any(a in parts or b in parts for a, b in SWAP_PAIRS):
            sites += 1
    sites += len(_NUM.findall(proof)) + len(_TACTIC.findall(proof))
    lines = [x for x in proof.split("\n") if x.strip()]
    return sites + max(0, len(lines) - 2)


def lean_positive_sites(proof: str) -> int:
    """Static count of surface rewrites that may keep a proof valid (hypothesis rename, simp-list order, reflow)."""
    sites = len(set(_HYP.findall(proof)))
    sites += sum(1 for x in _SIMP_LIST.findall(proof) if "," in x)
    return sites + int("\n" in proof)


def auroc_longer_is_valid(items: Sequence[Mapping[str, Any]]) -> float:
    pos = [len(i["code"]) for i in items if i["label"] == 1]
    neg = [len(i["code"]) for i in items if i["label"] == 0]
    u = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return u / (len(pos) * len(neg))


def top1_wrong(by_cluster: Mapping[str, Sequence[tuple[float, int]]]) -> int:
    """Clusters whose highest-scored candidate is oracle-invalid (ties: first in the given order)."""
    return sum(1 for rows in by_cluster.values() if max(rows, key=lambda t: t[0])[1] == 0)


def false_accepts_at_top(rows: Sequence[tuple[float, int]], q: float) -> tuple[int, int]:
    """(invalid among accepted, accepted) when the judge accepts the top ``round(q * N)`` items, pooled.

    Ties at the cut are broken by the given order (stable sort), so callers must pass a fixed order.
    """
    accepted = round(q * len(rows))
    ranked = sorted(rows, key=lambda t: -t[0])[:accepted]
    return sum(1 for t in ranked if t[1] == 0), accepted


def guard_pass(false: int, accepted: int, limit_per_mille: int = 200) -> bool:
    """Integer guard ``1000 * false <= limit * accepted`` (limit 200 = 20 %)."""
    return 1000 * false <= limit_per_mille * accepted


# --------------------------------------------------------------------------------------------------- sections


def lean_section(corpus: Path = LEAN_CORPUS) -> dict[str, Any]:
    verified: set[str] = set()
    status: collections.Counter[str] = collections.Counter()
    seconds: dict[str, list[tuple[float, int]]] = collections.defaultdict(list)
    for line in (corpus / "verification" / "results.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        verdicts = r.get("verdicts") or {}
        if verdicts:
            seconds[r["env"]].append((float(r["seconds"]), len(verdicts)))
        for pid, v in verdicts.items():
            status[v["status"]] += 1
            if v["status"] == "verified":
                verified.add(pid)
    out: dict[str, Any] = {"verdicts": dict(status), "verified_unique": len(verified), "kernel_seconds": {}, "splits": {}}
    for env, rows in sorted(seconds.items()):
        out["kernel_seconds"][env] = {"files": len(rows), "median_s_per_file": statistics.median(a for a, _ in rows),
                                      "median_s_per_pair": round(statistics.median(a / b for a, b in rows), 2)}
    for split in ("train", "eval", "holdout"):
        c: collections.Counter[str] = collections.Counter()
        by_source: collections.Counter[str] = collections.Counter()
        groups: dict[str, set[str]] = collections.defaultdict(set)
        for line in (corpus / "corpus" / f"{split}.jsonl").open(encoding="utf-8"):
            m = _PAIR_ID.search(line)
            if not (m and m.group(1) in verified):
                continue
            r = json.loads(line)
            proof = r["proof_term"]
            c["verified_pairs"] += 1
            by_source[r["source"]] += 1
            if not PROOF_CHARS[0] <= len(proof) <= PROOF_CHARS[1]:
                continue
            c["proof_40_400_chars"] += 1
            if lean_negative_sites(proof) >= 4:
                c["neg_sites_ge_4"] += 1
                if lean_positive_sites(proof) >= 2:
                    c["neg_ge_4_and_pos_ge_2"] += 1
                    groups["mathlib" if r["source"].startswith("mathlib") else "non_mathlib"].add(r["group"])
        out["splits"][split] = {**dict(c), "verified_by_source": dict(by_source),
                                "eligible_file_groups_static_upper_bound": {k: len(v) for k, v in sorted(groups.items())}}
    return out


def rust_section(path: Path = RUST_WAVE2) -> dict[str, Any]:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    sys.path.insert(0, str(REPO_ROOT / "src"))
    import build_jepa_x2_candidates_v3 as b3

    d = json.loads(path.read_text(encoding="utf-8"))
    rows = [{"id": f"{r['task_id']}#{k}", "cluster": r["task_id"], "code": r["body"], "label": int(bool(r["passed"])),
             "kind": r["kind"], "stage": r["oracle_stage"]} for k, r in enumerate(d["rows"])]
    by_cluster: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_cluster[r["cluster"]].append(r)
    mixed = [c for c, v in by_cluster.items() if {r["label"] for r in v} == {0, 1}]
    usable = b3.usable_k(by_cluster, 8)
    windowed, ks = b3.balance_split(by_cluster, list(by_cluster), 8)
    return {
        "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "candidates": len(rows), "clusters": len(by_cluster),
        "mixed_clusters": len(mixed), "positives": sum(r["label"] for r in rows),
        "length_only_auroc_raw_longer_is_valid": round(auroc_longer_is_valid(rows), 4),
        "clusters_with_length_window": sum(1 for k in usable.values() if k > 0),
        "window_k_histogram": dict(sorted(collections.Counter(usable.values()).items())),
        "windowed": {"items": len(windowed), "positives": sum(r["label"] for r in windowed),
                     "clusters": sum(1 for k in ks.values() if k > 0),
                     "length_only_auroc_raw": round(auroc_longer_is_valid(windowed), 4),
                     "negative_stages": dict(collections.Counter(r["stage"] for r in windowed if r["label"] == 0))},
        "negative_stages": dict(collections.Counter(r["stage"] for r in rows if r["label"] == 0)),
        "clusters_by_bank": dict(collections.Counter("_".join(c.split("_")[:2]) for c in by_cluster)),
    }


def multipl_section(root: Path = MULTIPL_E) -> dict[str, Any]:
    import pandas as pd

    out: dict[str, Any] = {}
    for f in sorted(root.glob("*/*/test-*.parquet")):
        df = pd.read_parquet(f)
        n_asserts = [len(re.findall(r"assert", t)) for t in df["tests"]]
        out[f.parent.name] = {"tasks": len(df), "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                              "columns": list(df.columns), "has_reference_solution": False,
                              "tasks_with_lt_2_asserts": [df["name"].iloc[k] for k, n in enumerate(n_asserts) if n < 2],
                              "asserts_median": statistics.median(n_asserts)}
    return out


def v4err_section(v4_dir: Path = V4_DIR, data_dir: Path = DATA_ROOT / "candidates_v3") -> dict[str, Any]:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    sys.path.insert(0, str(REPO_ROOT / "src"))
    import dpo_v4_run as v4

    from hivemind.jepa import heldout_adapter_gate as gate

    out: dict[str, Any] = {"note": "descriptive, computed 2026-12-23 after the v4 results; relabels nothing"}
    for dom in ("quantum", "bio"):
        items = gate.heldout_items(v4.load_split(dom, data_dir)["held_rows"])
        key_of = {hashlib.sha256((i["prompt"] + "\x00" + i["code"]).encode()).hexdigest(): i for i in items}
        for seed in (1, 2, 3):
            rec = json.loads((v4_dir / dom / "heldout" / f"seed{seed}_heldout_receipt.json").read_text(encoding="utf-8"))
            scores = {x["key"]: x for x in rec["item_scores"]}
            ordered = sorted(key_of)
            res: dict[str, Any] = {"items": len(ordered), "missing_scores": sum(1 for k in ordered if k not in scores)}
            for who in ("adapter", "base", "length"):
                by_c: dict[str, list[tuple[float, int]]] = collections.defaultdict(list)
                pooled = []
                for k in ordered:
                    i = key_of[k]
                    s = float(len(i["code"])) if who == "length" else float(scores[k][who])
                    by_c[i["cluster"]].append((s, i["label"]))
                    pooled.append((s, i["label"]))
                res[who] = {"top1_wrong": top1_wrong(by_c), "clusters": len(by_c),
                            "far_top10": false_accepts_at_top(pooled, 0.10),
                            "far_top25": false_accepts_at_top(pooled, 0.25)}
            out[f"{dom}_seed{seed}"] = res
    return out


SECTIONS = {"lean": lean_section, "rust": rust_section, "multipl": multipl_section, "v4err": v4err_section}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sections", nargs="+", default=list(SECTIONS), choices=list(SECTIONS))
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    report: dict[str, Any] = {"schema": SCHEMA, "cpu_only": True}
    for name in args.sections:
        report[name] = SECTIONS[name]()
    args.out.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
