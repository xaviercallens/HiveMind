#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""JEPA-X^2 DPO judge, Lean / Rust part B: the v4 method on ``candidates_lean_v1`` / ``candidates_rust_v1``.

Pre-registration: ``docs/E_LEAN_RUST_EXTENSION_PREREGISTRATION.md`` §4.3, §4.4 (P-B5). This is a THIN runner: it imports
``dpo_v4_run`` and reuses its plan checks, trainer/scorer backends, ``O_EXCL`` held-out markers, sealed receipts and
decision table unchanged. It only adds, in this process:

* a data mode ``--data lean_v1 | rust_v1`` that turns a builder's ``assembled/`` output (``train.jsonl``, ``val.jsonl``,
  ``heldout.jsonl``, ``manifest.json``) into the v4 file layout under ``<out-dir>/data/`` (``<d>_trainval_candidates.jsonl``
  = train + val, ``<d>_train…``, ``<d>_val…``, ``<d>_heldout_candidates.json``) plus a v4-format manifest. It refuses
  unless the builder manifest says ``PASS``, the token filter was applied (P-B4), every file SHA-256 matches the builder
  manifest, and ``labels_sha256`` matches the labels file next to ``assembled/``. A re-run must re-derive byte-identical
  files (the derived manifest is pinned in the sealed ``plan.json``, as v4 pins its committed manifest);
* the split arguments of the new domain: ``--min-val-clusters`` = the builder's inner-val cluster count n_val,
  ``--val-fraction`` = n_val / (train + val clusters) (so the trainer's real and ``--dry-run`` splits agree, as v4's plan
  requires), ``--split-seed 20261222``; the plan step reproduces the trainer's split and refuses unless it equals the
  builder's ``val.jsonl`` clusters (the builder chose them with ``trainer_val_clusters``, the same hash order);
* the held-out floors: N >= 48, >= 24 per class (v4), mixed held-out clusters >= the pre-registered floor (48 Lean,
  36 Rust; §4.1, §8 choice 4); the assembled held-out set must itself reach that floor;
* Lean only: the prompt gets the declaration's " := " (the builder's prompt ends at the signature and candidates start
  with "by"), so the scorer reads a well-formed declaration;
* E1 (false-accepts among the judge's top 10 % of held-out items) and E2-E4 from the held-out receipts' ``item_scores``,
  written to ``<out>/<d>/e1_report.json`` NEXT TO ``final.json``. **Reported only, never part of the verdict** (owner
  decision 1, 23 Dec 2026).

v4's own constants for quantum / bio are never modified (the new domains are added to v4's dicts in THIS process only).

Sub-commands: ``plan`` (CPU), ``train``, ``heldout``, ``run``, ``status``, ``e1`` (recompute the E1 report from existing
receipts; CPU). ``--dry-run``: stub trainer + deterministic hash scorer through the real gate (no GPU, model, lease or
network). Real runs: ``--hard-stop-utc`` (ISO with +00:00) required; exit 75 = deferred, resumable, no verdict.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
for _p in (str(ROOT / "src"), str(SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dpo_v4_run as v4
from dpo_v3_sweep import (
    EX_TEMPFAIL,
    Deferred,
    Refused,
    adapter_hashes,
    read_sealed,
    write_sealed,
)

DATA_ROOT = Path("/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa")
TRAINER_VAL_FRACTION = 0.01  # = build_jepa_x2_candidates_v3.TRAINER_VAL_FRACTION (checked in the tests)

#: data mode -> domain, builder output and frozen floors (prereg §4.1, §4.2, §8 choice 4)
MODES: dict[str, dict[str, Any]] = {
    "lean_v1": {"domain": "lean4", "assembled": DATA_ROOT / "lean_nearmiss_v1" / "assembled",
                "schema": "hivemind.jepa_x2.candidates_lean_v1/1", "heldout_cluster_floor": 48},
    "rust_v1": {"domain": "rust", "assembled": DATA_ROOT / "rust_nearmiss_v1" / "assembled",
                "schema": "hivemind.jepa_x2.candidates_rust_v1/1", "heldout_cluster_floor": 36},
}
#: admission estimate of one training run: v4's measured quantum time (the longest), +25 %
RUN_SECONDS = 1883 * 1.25
E1_FRACTION_NUM, E1_FRACTION_DEN = 1, 10   # top 10 %
E2_FRACTION_NUM, E2_FRACTION_DEN = 1, 4    # top 25 %
E1_MIN_ACCEPTED = 40                       # §2 floor: E1 is "not estimable" below it
E1_BAR_NUM, E1_BAR_DEN = 200, 1000         # 1000 * false <= 200 * A
E1_BOOT = 2000
E1_BOOT_SEED = 20261223
DEPLOY_PREVALENCE = 0.20

DERIVED_SCHEMA = "hivemind.jepa_x2.dpo_lean_rust_data/1"
E1_SCHEMA = "hivemind.jepa_x2.dpo_lean_rust_e1_report/1"


# ------------------------------------------------------------------------------------------------ data mode


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _read_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def _jsonl(rows: Sequence[Mapping[str, Any]]) -> bytes:
    return "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def check_assembled(mode: str, assembled: Path) -> dict[str, Any]:
    """The builder's manifest, after every refusal check of P-B4 / §4.1 step 9."""
    spec = MODES[mode]
    mpath = Path(assembled) / "manifest.json"
    if not mpath.is_file():
        raise Refused(f"{mpath} missing: the {mode} builder has not assembled (run its --stage assemble)")
    man = json.loads(mpath.read_text(encoding="utf-8"))
    if man.get("schema") != spec["schema"]:
        raise Refused(f"{mpath}: schema {man.get('schema')!r} is not {spec['schema']!r}")
    if man.get("status") != "PASS":
        raise Refused(f"{mpath}: builder status {man.get('status')!r} (not PASS): length band, caps, floors or leakage failed")
    if not (man.get("token_filter") or {}).get("applied"):
        raise Refused(f"{mpath}: the 480-token filter was not applied ({man.get('token_filter')}); P-B4 requires it")
    for name in ("train.jsonl", "val.jsonl", "heldout.jsonl"):
        p = Path(assembled) / name
        want = (man.get("files") or {}).get(name)
        if not p.is_file() or want is None or _sha(p.read_bytes()) != want:
            raise Refused(f"{p}: missing or SHA-256 differs from the builder manifest")
    labels = Path(assembled).parent / "labels.jsonl"
    if man.get("labels_sha256") and (not labels.is_file() or _sha(labels.read_bytes()) != man["labels_sha256"]):
        raise Refused(f"{labels}: SHA-256 differs from the builder manifest's labels_sha256 (labels changed after assembly)")
    held = man.get("splits", {}).get("heldout", {})
    if int(held.get("clusters", 0)) < int(spec["heldout_cluster_floor"]):
        raise Refused(f"{mpath}: {held.get('clusters')} held-out clusters < floor {spec['heldout_cluster_floor']}")
    return man


def derive_data(mode: str, assembled: Path, out_dir: Path) -> tuple[Path, Path, dict[str, Any]]:
    """Write the v4 layout under ``<out_dir>/data`` (byte-identical on every call) and return (data_dir, manifest, facts)."""
    spec = MODES[mode]
    d = spec["domain"]
    man = check_assembled(mode, assembled)
    a = Path(assembled)
    train, val, held = (_read_jsonl(a / f"{n}.jsonl") for n in ("train", "val", "heldout"))
    if mode == "lean_v1":
        # the builder's Lean prompt ends at the signature and every candidate starts with its proof term ("by ..."):
        # the scorer reads prompt + code, so the declaration's " := " goes at the end of the prompt (same for every
        # candidate of a cluster, so it carries no label)
        for r in (*train, *val, *held):
            if not str(r.get("prompt", "")).rstrip().endswith(":="):
                r["prompt"] = str(r["prompt"]).rstrip() + " := "
    for name, rows in (("train", train), ("val", val), ("heldout", held)):
        for r in rows:
            if not str(r.get("prompt") or "").strip() or not str(r.get("code") or "").strip() or r.get("label") not in (0, 1):
                raise Refused(f"{mode}/{name}: row {r.get('id')} lacks a prompt, code or 0/1 label")
    cl = {n: {r["cluster"] for r in rows} for n, rows in (("train", train), ("val", val), ("heldout", held))}
    for x, y in (("train", "val"), ("train", "heldout"), ("val", "heldout")):
        if cl[x] & cl[y]:
            raise Refused(f"{mode}: {x} and {y} share clusters {sorted(cl[x] & cl[y])[:3]}")
    blobs = {
        f"{d}_train_candidates.jsonl": _jsonl(sorted(train, key=lambda r: r["id"])),
        f"{d}_val_candidates.jsonl": _jsonl(sorted(val, key=lambda r: r["id"])),
        f"{d}_trainval_candidates.jsonl": _jsonl(sorted(train + val, key=lambda r: r["id"])),
        f"{d}_heldout_candidates.json": (json.dumps(sorted(held, key=lambda r: r["id"]), sort_keys=True,
                                                    ensure_ascii=False, indent=0) + "\n").encode("utf-8"),
    }
    data = Path(out_dir) / "data"
    data.mkdir(parents=True, exist_ok=True)
    for name, b in blobs.items():
        p = data / name
        if p.is_file():
            if p.read_bytes() != b:
                raise Refused(f"{p} exists and differs from a fresh derivation of {a}: the data changed since the first run")
        else:
            p.write_bytes(b)
    assembled_manifest_sha = _sha((a / "manifest.json").read_bytes())
    v4man = {"schema": DERIVED_SCHEMA, "data_mode": mode, "domain": d, "assembled_dir": str(a),
             "manifest_sha256": assembled_manifest_sha, "builder_files": man["files"],
             "labels_sha256": man.get("labels_sha256"),
             "domains": {d: {"files": {k: _sha(v) for k, v in blobs.items()},
                             "allocation": {"val_clusters": sorted(cl["val"])}}}}
    mb = (json.dumps(v4man, indent=1, sort_keys=True) + "\n").encode("utf-8")
    mp = data / "manifest_v4_layout.json"
    if mp.is_file() and mp.read_bytes() != mb:
        raise Refused(f"{mp} differs from a fresh derivation: the builder output changed since the first run")
    mp.write_bytes(mb)
    facts = {"domain": d, "train_clusters": len(cl["train"]), "val_clusters": len(cl["val"]),
             "heldout_clusters_assembled": int(man["splits"]["heldout"]["clusters"]),
             "assembled_manifest_sha256": assembled_manifest_sha}
    return data, mp, facts


def register_domain(mode: str, facts: Mapping[str, Any]) -> str:
    """Add the new domain to v4's dicts in THIS process (v4's quantum / bio entries are never touched)."""
    d = facts["domain"]
    if d in ("quantum", "bio"):
        raise Refused("the Lean / Rust runner never redefines a v4 domain")
    # val_fraction = n_val / N makes round(N * val_fraction) == n_val, so the trainer's real split AND its --dry-run
    # split (min_val_clusters forced to 1, checked by v4's plan) both give the builder's n_val first clusters in the
    # trainer's hash order, i.e. the builder's own trainer_val_clusters(pool, n_val) set (verified by the plan).
    n_val, n_all = int(facts["val_clusters"]), int(facts["train_clusters"]) + int(facts["val_clusters"])
    v4.SPLIT_ARGS[d] = {"val_fraction": n_val / n_all, "min_val_clusters": n_val}
    v4.EXPECTED_SPLIT[d] = (int(facts["train_clusters"]), int(facts["val_clusters"]))
    # the frozen mixed-cluster floor is the pre-registered one (Lean 48, Rust 36; §4.1, §8 choice 4), not the assembled
    # count: the gate drops held-out near-duplicates of training code before scoring, which may remove a few clusters
    v4.FROZEN_HELDOUT_CLUSTERS[d] = int(MODES[mode]["heldout_cluster_floor"])
    v4.RUN_SECONDS[d] = RUN_SECONDS
    if d not in v4.DOMAINS:
        v4.DOMAINS = (*v4.DOMAINS, d)
    import train_jepa_x2_nearmiss_dpo_t4 as trainer

    if d not in trainer.DEFAULT_LANGUAGE_BY_DOMAIN:
        raise Refused(f"the trainer has no language for domain {d!r}")
    return d


# ------------------------------------------------------------------------------------------------ E1 (reported only)


def _top(n: int, num: int, den: int) -> int:
    """round(num/den * n) with halves rounded up (integer arithmetic, no banker's rounding)."""
    return (2 * num * n + den) // (2 * den)


def _wilson(k: int, n: int, z: float = 1.959963984540054) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, c - h), 6), round(min(1.0, c + h), 6)]


def _accept(items: Sequence[Mapping[str, Any]], scores: Sequence[float], num: int, den: int) -> list[int]:
    """Indices of the top ``round(num/den * N)`` items by score; stable on the frozen item order (ties by that order)."""
    order = sorted(range(len(items)), key=lambda i: -scores[i])  # sorted() is stable: ties keep the frozen order
    return order[: _top(len(items), num, den)]


def _false_accepts(items: Sequence[Mapping[str, Any]], scores: Sequence[float], num: int, den: int) -> dict[str, Any]:
    acc = _accept(items, scores, num, den)
    false = sum(1 for i in acc if items[i]["label"] == 0)
    n_pos = sum(1 for i in items if i["label"] == 1)
    n_neg = len(items) - n_pos
    out: dict[str, Any] = {"accepted": len(acc), "false_accepts": false,
                           "rate": None if not acc else round(false / len(acc), 6), "wilson95": _wilson(false, len(acc))}
    tpr = (len(acc) - false) / n_pos if n_pos else 0.0
    fpr = false / n_neg if n_neg else 0.0
    den_r = (1 - DEPLOY_PREVALENCE) * fpr + DEPLOY_PREVALENCE * tpr
    out["rate_at_20pct_valid_prevalence"] = None if den_r == 0 else round((1 - DEPLOY_PREVALENCE) * fpr / den_r, 6)
    return out


def _auroc(items: Sequence[Mapping[str, Any]], scores: Sequence[float]) -> float | None:
    pos = [scores[i] for i, it in enumerate(items) if it["label"] == 1]
    neg = [scores[i] for i, it in enumerate(items) if it["label"] == 0]
    if not pos or not neg:
        return None
    u = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return u / (len(pos) * len(neg))


def _top1_invalid(items: Sequence[Mapping[str, Any]], scores: Sequence[float]) -> dict[str, int]:
    best: dict[str, int] = {}
    for i, it in enumerate(items):
        c = it["cluster"]
        if c not in best or scores[i] > scores[best[c]]:
            best[c] = i
    return {"clusters": len(best), "top1_invalid": sum(1 for i in best.values() if items[i]["label"] == 0)}


def _boot_e1(items: Sequence[Mapping[str, Any]], scores: Sequence[float], n_boot: int = E1_BOOT) -> list[float] | None:
    """Percentile 95 % CI of the E1 rate under a cluster bootstrap (resampled clusters, the top 10 % recomputed)."""
    by: dict[str, list[int]] = {}
    for i, it in enumerate(items):
        by.setdefault(it["cluster"], []).append(i)
    clusters = sorted(by)
    rng = random.Random(E1_BOOT_SEED)
    rates = []
    for _ in range(n_boot):
        idx = [i for c in (rng.choice(clusters) for _ in clusters) for i in by[c]]
        sub = [items[i] for i in idx]
        sc = [scores[i] for i in idx]
        r = _false_accepts(sub, sc, E1_FRACTION_NUM, E1_FRACTION_DEN)
        if r["accepted"]:
            rates.append(r["false_accepts"] / r["accepted"])
    if not rates:
        return None
    rates.sort()
    return [round(rates[int(0.025 * (len(rates) - 1))], 6), round(rates[int(0.975 * (len(rates) - 1))], 6)]


def heldout_items_frozen(held_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    from hivemind.jepa import heldout_adapter_gate as gate

    return gate.heldout_items(held_rows)  # sorted by (cluster, code): the frozen item order


def item_key(prompt: str, code: str) -> str:
    return hashlib.sha256((prompt + "\x00" + code).encode()).hexdigest()  # = the trainer's item_scores key


def e1_for_receipt(items: Sequence[Mapping[str, Any]], receipt: Mapping[str, Any], *, n_boot: int = E1_BOOT) -> dict[str, Any]:
    """E1-E4 of one seed's held-out receipt (adapter, base and length-only). Reported only."""
    rec = {s["key"]: s for s in receipt.get("item_scores") or []}
    if not rec:
        return {"status": "NO_ITEM_SCORES", "missing_items": len(items)}
    # the gate drops held-out near-duplicates of training code before scoring: E1 is computed on the scored items
    missing = [i for i in items if item_key(i["prompt"], i["code"]) not in rec]
    items = [i for i in items if item_key(i["prompt"], i["code"]) in rec]
    ad = [float(rec[item_key(i["prompt"], i["code"])]["adapter"]) for i in items]
    ba = [float(rec[item_key(i["prompt"], i["code"])]["base"]) for i in items]
    ln = [float(len(i["code"])) for i in items]  # length-only, "longer is valid" orientation as the gate's raw AUROC
    out: dict[str, Any] = {"status": "OK", "n_items": len(items), "not_scored_by_gate": len(missing)}
    for name, sc in (("adapter", ad), ("base", ba), ("length_only", ln)):
        e1 = _false_accepts(items, sc, E1_FRACTION_NUM, E1_FRACTION_DEN)
        e1["estimable"] = e1["accepted"] >= E1_MIN_ACCEPTED
        e1["under_20pct_bar"] = (1000 * e1["false_accepts"] <= E1_BAR_NUM * e1["accepted"]) if e1["estimable"] else None
        out[name] = {"E1_top10": e1, "E2_top25": _false_accepts(items, sc, E2_FRACTION_NUM, E2_FRACTION_DEN),
                     "E3_top1_per_cluster": _top1_invalid(items, sc),
                     "E4_one_minus_auroc": None if _auroc(items, sc) is None else round(1 - _auroc(items, sc), 6)}
    out["adapter"]["E1_top10"]["cluster_bootstrap95"] = _boot_e1(items, ad, n_boot) if n_boot else None
    return out


def e1_report(runner: v4.V4Run, domain: str, data_dir: Path, *, n_boot: int = E1_BOOT) -> dict[str, Any] | None:
    """Write ``e1_report.json`` next to ``final.json`` once (never overwritten). Reported only, never gating."""
    final = runner.ddir(domain) / "final.json"
    path = runner.ddir(domain) / "e1_report.json"
    if not final.is_file():
        return None
    if path.is_file():
        return read_sealed(path)
    fin = read_sealed(final)
    sp = v4.load_split(domain, data_dir)
    items = heldout_items_frozen(sp["held_rows"])
    seeds: dict[str, Any] = {}
    for k in v4.SEEDS:
        rp = runner.ddir(domain) / "heldout" / f"seed{k}_heldout_receipt.json"
        seeds[f"seed{k}"] = e1_for_receipt(items, read_sealed(rp), n_boot=n_boot if k == 1 else 0) if rp.is_file() else None
    s1 = (seeds.get("seed1") or {}).get("adapter", {}).get("E1_top10")
    if s1 is None:
        line = "E1 not computed (no seed-1 held-out receipt with item scores)"
    elif not s1["estimable"]:
        line = f"E1 not estimable: A = {s1['accepted']} < {E1_MIN_ACCEPTED} ({s1['false_accepts']} false accepts)"
    else:
        line = (f"E1 seed 1: {s1['false_accepts']}/{s1['accepted']} false accepts; "
                f"{'under' if s1['under_20pct_bar'] else 'over'} the 20 % bar (1000*false <= 200*A)")
    return write_sealed(path, {"schema": E1_SCHEMA, "domain": domain, "final_sha256": fin["receipt_sha256"],
                               "verdict_unchanged": fin["verdict"], "reported_only": True,
                               "note": "owner decision 1 (23 Dec 2026): E1 is reported only and never changes the verdict",
                               "seed1_line": line, "seeds": seeds}, exclusive=True)


# ------------------------------------------------------------------------------------------------ fake backend


class FakeBackend(v4.FakeBackend):
    """v4's stub trainer + hash scorer, also recording ``item_scores`` like the real trainer so E1 is exercised."""

    def score(self, *, domain: str, adapter_dir: Path, receipt_path: Path, seed_k: int, plan: Mapping[str, Any]) -> dict[str, Any]:
        from hivemind.jepa import heldout_adapter_gate as gate

        self.calls.append(("score", domain, seed_k))
        if domain not in self._split:
            self._split[domain] = v4.load_split(domain, self.data_dir)
        sp = self._split[domain]
        labels = {(i["prompt"], i["code"]): i["label"] for i in gate.heldout_items(sp["held_rows"])}
        recorded: list[dict[str, Any]] = []

        def scorer(prompt: str, code: str) -> tuple[float, float]:
            base = self._u("base", domain, code)
            a = base + self.signal * labels[(prompt, code)] * self._u("adapter", domain, seed_k, code)
            recorded.append({"key": item_key(prompt, code), "adapter": a, "base": base})
            return a, base

        trained = [p.to_dict() for p in sp["train_pairs"] + sp["val_pairs"]]
        report = gate.evaluate_heldout(sp["held_rows"], scorer, train_pairs=trained, n_boot=self.n_boot)
        report["item_scores"] = recorded
        return write_sealed(receipt_path, {**report, "schema_fake": v4.FAKE_SCORE_SCHEMA, "fake": True, "domain": domain,
                                           "adapter_dir": str(adapter_dir), "adapter_sha256": adapter_hashes(Path(adapter_dir))},
                            exclusive=True)


# ------------------------------------------------------------------------------------------------ runner


class LeanRustRun(v4.V4Run):
    """v4's runner; the plan additionally pins the derived data manifest (it is not in git)."""

    def __init__(self, *args: Any, derived: Mapping[str, Any], **kw: Any) -> None:
        super().__init__(*args, **kw)
        self.derived = dict(derived)

    def plan(self, domain: str) -> dict[str, Any]:
        p = super().plan(domain)
        pin = self.ddir(domain) / "data_pin.json"
        want = {"data_mode": self.derived["data_mode"], "assembled_manifest_sha256": self.derived["assembled_manifest_sha256"],
                "v4_layout_manifest_sha256": self.derived["v4_layout_manifest_sha256"], "plan_sha256": p["receipt_sha256"]}
        if pin.is_file():
            old = read_sealed(pin)
            if {k: old.get(k) for k in want} != want:
                raise Refused(f"{pin}: the data or plan changed since the first run ({old} vs {want})")
        else:
            write_sealed(pin, want, exclusive=True)
        return p


def build(a: argparse.Namespace) -> tuple[LeanRustRun, str, Path]:
    spec = MODES[a.data]
    assembled = Path(a.assembled or spec["assembled"])
    data_dir, man_path, facts = derive_data(a.data, assembled, a.out_dir)
    domain = register_domain(a.data, facts)
    derived = {"data_mode": a.data, "assembled_manifest_sha256": facts["assembled_manifest_sha256"],
               "v4_layout_manifest_sha256": _sha(man_path.read_bytes())}
    free_fn: Callable[[], int | None] | None = None
    if a.dry_run:
        backend: Any = FakeBackend(data_dir=data_dir, signal=a.dry_signal, n_boot=a.dry_n_boot)
    else:
        import t4_gpu_lease as lease

        free_fn = lease.nvidia_free_mib
        backend = v4.RealBackend(data_dir=data_dir, need_mib=a.need_mib, wait_s=a.wait_s, lock=a.lock, free_fn=free_fn)
    runner = LeanRustRun(a.out_dir, backend, data_dir=data_dir, manifest_path=man_path,
                         hard_stop=v4.parse_utc(a.hard_stop_utc) if a.hard_stop_utc else None, free_fn=free_fn,
                         need_mib=a.need_mib, retry_failed=a.retry_failed, derived=derived)
    return runner, domain, data_dir


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=("plan", "train", "heldout", "run", "status", "e1"))
    ap.add_argument("--data", required=True, choices=sorted(MODES))
    ap.add_argument("--assembled", type=Path, default=None, help="builder assembled/ dir (default: the mode's)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--hard-stop-utc", default=None, help="UTC ISO with +00:00; required for real GPU actions")
    ap.add_argument("--need-mib", type=int, default=7000)
    ap.add_argument("--wait-s", type=float, default=0.0)
    ap.add_argument("--lock", type=Path, default=None)
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--conclude-failed", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--dry-signal", type=float, default=0.6)
    ap.add_argument("--dry-n-boot", type=int, default=200)
    ap.add_argument("--e1-boot", type=int, default=E1_BOOT)
    a = ap.parse_args(argv)
    if a.hard_stop_utc and a.hard_stop_utc.endswith("Z"):
        print("REFUSED: --hard-stop-utc must end with +00:00, not Z (py3.10 fromisoformat)", file=sys.stderr)
        return 2
    if a.action in {"train", "heldout", "run"} and not a.dry_run and a.hard_stop_utc is None:
        print("REFUSED: --hard-stop-utc (UTC ISO) is required for GPU actions.", file=sys.stderr)
        return 2
    try:
        v4.guard_path(a.out_dir)
        runner, d, data_dir = build(a)
        if a.action == "status":
            res: Any = sorted(str(p.relative_to(a.out_dir)) for p in (a.out_dir / d).rglob("*.json")) if (a.out_dir / d).is_dir() else []
        elif a.action == "plan":
            p = runner.plan(d)
            res = {k: p[k] for k in ("domain", "status", "train", "inner_val", "heldout", "receipt_sha256")}
        elif a.action == "train":
            res = runner.train(d)
        elif a.action == "heldout":
            f = runner.heldout(d, conclude_failed=a.conclude_failed)
            res = {"verdict": f["verdict"], "reasons": f["reasons"]}
        elif a.action == "e1":
            res = e1_report(runner, d, data_dir, n_boot=a.e1_boot)
        else:
            if (runner.ddir(d) / "final.json").is_file():
                res = {"domain": d, "status": read_sealed(runner.ddir(d) / "final.json")["verdict"], "note": "final.json present"}
            else:
                res = runner.run(d, conclude_failed=a.conclude_failed)
        if a.action in ("run", "heldout") and (runner.ddir(d) / "final.json").is_file():
            e1 = e1_report(runner, d, data_dir, n_boot=a.e1_boot)
            res = {"result": res, "e1_reported_only": None if e1 is None else e1["seed1_line"]}
        print(json.dumps(res, indent=2, sort_keys=True, default=str))
        if a.action == "run" and not (runner.ddir(d) / "final.json").is_file():
            return 3  # training finished with a FAILED seed: the owner decides (--retry-failed / --conclude-failed)
        return 0
    except Deferred as exc:
        print(f"DEFERRED (resumable, no verdict): {exc}", file=sys.stderr)
        return EX_TEMPFAIL
    except Refused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
