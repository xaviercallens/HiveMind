#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""JEPA-X^2 near-miss DPO v4 runner: one fixed recipe (c1) on ``candidates_v3`` (docs/E_JEPAX2_DPO_V4_PREREGISTRATION.md).

Per domain (quantum, bio), in the pre-registered order (prereg section 4):

    1. check the SHA-256 of every ``candidates_v3`` file against the committed manifest (refuse on any mismatch);
    2. reproduce the trainer's split of ``<d>_trainval_candidates.jsonl`` with the prereg arguments and check it against
       the manifest (cluster ids, not only counts);
    3. train seeds 1, 2, 3 (trainer seed and torch seed 20261223, 20261224, 20261225), recipe c1, 400 steps, no early
       stopping, inner validation scored once at step 400 and reported only; each (domain, seed) is a resumable unit
       with its own sealed receipt;
    4. only when all three seeds are trained: claim the three held-out markers at once (``O_EXCL``), score base and
       adapter of each seed ONCE on ``<d>_heldout_candidates.json`` with ``heldout_adapter_gate.evaluate_heldout``;
    5. apply the pre-registered decision table (section 5) and write ``final.json`` once (never overwritten).

Sub-commands::

    plan     CPU only: data SHA-256 check, split reproduction, held-out facts (no GPU, no model)
    train    train the seeds that are not DONE yet (resumable)
    heldout  the single held-out step + verdict
    run      plan -> train -> heldout
    status   list the receipts that exist

``--dry-run`` replaces training by a stub that writes a fake adapter and scoring by a deterministic hash scorer that is
passed through the REAL ``evaluate_heldout`` (real data, real bootstrap, real decision table, real receipts). It loads no
model, uses no GPU, makes no network call and takes no lease. Dry-run and real receipts never share an output directory.

Guardrails (real runs only): ``--hard-stop-utc`` is required; a unit that cannot finish before it is not started (exit
75, resumable, no verdict); every GPU job runs under the shared T4 lease (``t4_gpu_lease.py``) with >= 4,300 MiB free
VRAM kept; Ollama is only read (``GET /api/ps``), never unloaded; nothing is written under ``/opt/hivemind/t4/``; no
adapter is registered (the trainer runs with ``--eval-steps``, which disables its held-out access and its registry).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

UTC = timezone.utc  # noqa: UP017 - datetime.UTC needs Python 3.11; the project venv is 3.10

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
for _p in (str(ROOT / "src"), str(SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dpo_v3_sweep as v3
from dpo_v3_sweep import (
    EX_TEMPFAIL,
    FLOOR_MIB,
    Deferred,
    Refused,
    adapter_hashes,
    file_sha256,
    guard_path,
    ollama_resident,
    read_sealed,
    seal,
    write_sealed,
)

DATA_DIR = v3.DATA_ROOT / "candidates_v3"
MANIFEST = ROOT / "artifacts" / "experiments" / "E_JEPAX2_CANDIDATES_V3_2026-12-22.json"
TRAINER = v3.TRAINER

DOMAINS = ("quantum", "bio")
SEEDS = (1, 2, 3)
SPLIT_SEED = 20261222
TRAIN_SEEDS = {1: 20261223, 2: 20261224, 3: 20261225}  # --seed and --torch-seed of seed k

#: recipe c1 (prereg section 3) and the fixed v3 settings
RECIPE: dict[str, Any] = {
    "config_id": "c1", "mode": "norm_dpo", "beta": 0.5, "lr": 2e-5, "label_smoothing": 0.05, "steps": 400,
    "gamma": 0.25, "max_len": 512, "max_pairs_per_cluster": 16, "scale": "7b", "pairing": "all", "grad_checkpoint": True,
}

#: prereg section 2 step 5: exact split arguments (identical in dry and real trainer runs)
SPLIT_ARGS: dict[str, dict[str, float]] = {
    "quantum": {"val_fraction": 0.41, "min_val_clusters": 16},
    "bio": {"val_fraction": 0.375, "min_val_clusters": 12},
}
#: (train clusters, inner-val clusters) the split must give (prereg section 2, checked 22 Dec)
EXPECTED_SPLIT = {"quantum": (23, 16), "bio": (20, 12)}

#: decision table (prereg section 5)
MARGIN = 0.01
GAIN_DECIMALS = 6  # the gate rounds AUROCs and deltas to 6 decimals
MIN_N = 48
MIN_PER_CLASS = 24
FROZEN_HELDOUT_CLUSTERS = {"quantum": 48, "bio": 36}
N_BOOT = 10_000

#: cost estimates (prereg section 6): measured v3 c1 run times, +25 % margin
RUN_SECONDS = {"quantum": 1883 * 1.25, "bio": 1181 * 1.25}
LOAD_SECONDS = 120.0
SCORE_SECONDS_PER_ITEM = 0.345

PLAN_SCHEMA = "hivemind.jepa_x2.dpo_v4_plan/1"
UNIT_SCHEMA = "hivemind.jepa_x2.dpo_v4_seed_receipt/1"
FINAL_SCHEMA = "hivemind.jepa_x2.dpo_v4_final/1"
FAKE_SCORE_SCHEMA = "hivemind.jepa_x2.dpo_v4_fake_heldout_eval/1"


# ------------------------------------------------------------------------------------------------ data checks


def load_manifest(path: Path = MANIFEST) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "domains" not in data:
        raise Refused(f"{path} is not a candidates_v3 manifest")
    return data


def data_files(domain: str, data_dir: Path) -> dict[str, Path]:
    d = Path(data_dir)
    return {"trainval": d / f"{domain}_trainval_candidates.jsonl", "train": d / f"{domain}_train_candidates.jsonl",
            "val": d / f"{domain}_val_candidates.jsonl", "heldout": d / f"{domain}_heldout_candidates.json"}


def verify_data(domain: str, data_dir: Path, manifest: Mapping[str, Any]) -> dict[str, str]:
    """SHA-256 of every ``candidates_v3`` file of ``domain``; ``Refused`` if one is missing or differs from the manifest."""
    want = manifest["domains"].get(domain, {}).get("files")
    if not want:
        raise Refused(f"manifest has no files for domain {domain!r}")
    files = data_files(domain, data_dir)
    if set(want) != {p.name for p in files.values()}:
        raise Refused(f"manifest file list {sorted(want)} is not the expected one for {domain}")
    got: dict[str, str] = {}
    for p in files.values():
        if not p.is_file():
            raise Refused(f"data file missing: {p}")
        got[p.name] = file_sha256(p)
        if got[p.name] != want[p.name]:
            raise Refused(f"SHA-256 of {p} is {got[p.name][:16]}..., manifest says {want[p.name][:16]}...: "
                          "the data is not the frozen candidates_v3; refused")
    return got


def _trainer():
    import train_jepa_x2_nearmiss_dpo_t4 as trainer

    return trainer


def load_split(domain: str, data_dir: Path, *, min_val_clusters: int | None = None) -> dict[str, Any]:
    """The trainer's own path on the trainval file: prompts, GWAYA filter, pairs, ``split_clusters_disjoint``.

    ``min_val_clusters=None`` uses the prereg value; ``1`` reproduces the trainer's ``--dry-run`` path.
    """
    from hivemind.jepa import heldout_adapter_gate as gate
    from hivemind.jepa.nearmiss_dpo_objective import (
        build_within_cluster_preference_pairs,
        split_clusters_disjoint,
    )

    trainer = _trainer()
    files = data_files(domain, data_dir)
    prompts = gate.load_task_prompts(domain)
    raw = gate.fill_prompts(trainer._load_candidates(files["trainval"]), prompts)
    pairs, pair_stats = build_within_cluster_preference_pairs(
        raw, domain=domain, max_pairs_per_cluster=int(RECIPE["max_pairs_per_cluster"]),
        language=trainer.DEFAULT_LANGUAGE_BY_DOMAIN[domain])
    sa = SPLIT_ARGS[domain]
    mvc = int(sa["min_val_clusters"]) if min_val_clusters is None else int(min_val_clusters)
    train_pairs, val_pairs, meta = split_clusters_disjoint(pairs, val_fraction=float(sa["val_fraction"]),
                                                           min_val_clusters=mvc, seed=SPLIT_SEED)
    held_rows = gate.fill_prompts(trainer._load_candidates(files["heldout"]), prompts)
    return {"raw": raw, "pairs": pairs, "pair_stats": pair_stats, "train_pairs": train_pairs, "val_pairs": val_pairs,
            "split_meta": meta, "held_rows": held_rows}


def _clusters_of_file(path: Path) -> set[str]:
    rows = _trainer()._load_candidates(path)
    return {str(r.get("cluster") or r.get("task_id")) for r in rows}


def compute_plan(domain: str, *, data_dir: Path, manifest: Mapping[str, Any], dry_run: bool) -> dict[str, Any]:
    """Data check + split reproduction + held-out facts. ``Refused`` on any deviation from the manifest/prereg."""
    from hivemind.jepa import heldout_adapter_gate as gate

    if domain not in SPLIT_ARGS:
        raise Refused(f"domain {domain!r} is not in the v4 preregistration (quantum, bio only)")
    shas = verify_data(domain, data_dir, manifest)
    trainer = _trainer()
    sp = load_split(domain, data_dir)
    dry_sp = load_split(domain, data_dir, min_val_clusters=1)
    tr_c = {p.cluster for p in sp["train_pairs"]}
    va_c = {p.cluster for p in sp["val_pairs"]}
    if ({p.cluster for p in dry_sp["train_pairs"]}, {p.cluster for p in dry_sp["val_pairs"]}) != (tr_c, va_c):
        raise Refused(f"{domain}: the trainer's --dry-run split (min_val_clusters=1) differs from the real one")
    want_tr, want_va = EXPECTED_SPLIT[domain]
    if (len(tr_c), len(va_c)) != (want_tr, want_va):
        raise Refused(f"{domain}: split gives {len(tr_c)} train / {len(va_c)} val clusters, prereg says {want_tr} / {want_va}")
    m = manifest["domains"][domain]
    if va_c != set(m["allocation"]["val_clusters"]):
        raise Refused(f"{domain}: inner-val clusters differ from the manifest's val_clusters")
    files = data_files(domain, data_dir)
    if va_c != _clusters_of_file(files["val"]) or tr_c != _clusters_of_file(files["train"]):
        raise Refused(f"{domain}: reproduced split differs from the frozen train/val files")
    held_items = gate.heldout_items(sp["held_rows"])
    ho_c = {i["cluster"] for i in held_items}
    raw_c = {str(r.get("cluster") or r.get("task_id")) for r in sp["raw"]}
    if raw_c & ho_c:
        raise Refused(f"{domain}: held-out clusters overlap trainval: {sorted(raw_c & ho_c)[:3]}")
    val_items = trainer.inner_val_items(sp["val_pairs"])
    matched_idx = gate.length_matched_subset(held_items)
    matched = [held_items[k] for k in matched_idx]
    return seal(json.loads(json.dumps({
        "schema": PLAN_SCHEMA, "domain": domain, "status": "READY", "dry_run": bool(dry_run),
        "manifest_sha256": manifest.get("manifest_sha256"), "data_sha256": shas,
        "recipe": RECIPE, "split_seed": SPLIT_SEED, "split_args": SPLIT_ARGS[domain], "train_seeds": TRAIN_SEEDS,
        "pair_stats": sp["pair_stats"], "split_meta": sp["split_meta"],
        "train": {"clusters": len(tr_c), "pairs": len(sp["train_pairs"])},
        "inner_val": {"clusters": len(va_c), "pairs": len(sp["val_pairs"]), "items": len(val_items),
                      "positives": sum(i["label"] for i in val_items), "items_sha256": trainer.items_sha256(val_items),
                      "length_only": trainer.length_only_auroc(val_items), "val_clusters": sorted(va_c)},
        "heldout": {"items": len(held_items), "positives": sum(i["label"] for i in held_items), "clusters": len(ho_c),
                    "mixed_clusters": len(gate._mixed_clusters(held_items)), "length_only": trainer.length_only_auroc(held_items),
                    "length_matched": {"items": len(matched), "mixed_clusters": len(gate._mixed_clusters(matched))}},
        "overlap": {"trainval_heldout": 0, "train_val": len(tr_c & va_c)},
        "floors": {"n": MIN_N, "per_class": MIN_PER_CLASS, "mixed_clusters": FROZEN_HELDOUT_CLUSTERS[domain]},
        "margin": MARGIN,
    })))  # JSON round trip: the in-memory plan equals the plan read back from disk


# ------------------------------------------------------------------------------------------------ decision table


def seed_facts(report: Mapping[str, Any], domain: str) -> dict[str, Any]:
    """Size floors, CI lower bounds and point gain of one seed's ``evaluate_heldout`` report (no verdict)."""
    n_pos, n_neg, n_cl = int(report.get("n_pos", 0)), int(report.get("n_neg", 0)), int(report.get("n_clusters", 0))
    floors_failed = []
    if n_pos + n_neg < MIN_N:
        floors_failed.append(f"N={n_pos + n_neg} < {MIN_N}")
    if min(n_pos, n_neg) < MIN_PER_CLASS:
        floors_failed.append(f"per-class N {n_pos}/{n_neg} < {MIN_PER_CLASS}")
    if n_cl < FROZEN_HELDOUT_CLUSTERS[domain]:
        floors_failed.append(f"mixed clusters {n_cl} < {FROZEN_HELDOUT_CLUSTERS[domain]} (frozen count)")
    out: dict[str, Any] = {"n_pos": n_pos, "n_neg": n_neg, "n_clusters": n_cl, "floors_failed": floors_failed}
    if "delta_vs_base" not in report or "delta_vs_length" not in report:
        out["floors_failed"] = floors_failed + ["report has no deltas (one class only?)"]
        return out
    db, dl = report["delta_vs_base"], report["delta_vs_length"]
    adapter, base, length = float(db["treatment_auroc"]), float(db["baseline_auroc"]), float(dl["baseline_auroc"])
    # gain over the best simple baseline = min of the two deltas (both already rounded to 6 decimals by the gate)
    gain = round(min(float(db["delta_auroc"]), float(dl["delta_auroc"])), GAIN_DECIMALS)
    md = report.get("length_matched", {}).get("delta")
    out.update({
        "auroc_adapter": adapter, "auroc_base": base, "auroc_length_only": length,
        "best_simple_baseline": "base" if base >= length else "length_only", "best_simple_auroc": max(base, length),
        "gain_over_best": gain,
        "delta_vs_base": {k: db.get(k) for k in ("delta_auroc", "ci_low", "ci_high")},
        "delta_vs_length": {k: dl.get(k) for k in ("delta_auroc", "ci_low", "ci_high")},
        "length_matched_non_gating": {"n": report.get("length_matched", {}).get("n"),
                                      "clusters": report.get("length_matched", {}).get("clusters"),
                                      "delta": None if md is None else {k: md.get(k) for k in ("delta_auroc", "ci_low", "ci_high")}},
        "gate_verdict_non_gating": report.get("verdict"),
    })
    return out


def decide(reports: Mapping[int, Mapping[str, Any] | None], domain: str) -> dict[str, Any]:
    """Prereg section 5. ``reports[k]`` is seed k's held-out report, or ``None`` when it has no held-out receipt."""
    facts = {f"seed{k}": (None if reports.get(k) is None else seed_facts(reports[k], domain)) for k in SEEDS}
    missing = [k for k in SEEDS if reports.get(k) is None]
    reasons: list[str] = [f"seed {k} has no held-out receipt" for k in missing]
    for k in SEEDS:
        f = facts[f"seed{k}"]
        if f is not None:
            reasons += [f"seed {k}: {r}" for r in f["floors_failed"]]
    if reasons:
        return {"verdict": "INCONCLUSIVE", "reasons": reasons, "seeds": facts}
    s1 = facts["seed1"]
    failed: list[str] = []
    if not s1["delta_vs_base"]["ci_low"] > 0.0:
        failed.append(f"seed 1: CI lower bound of delta vs base {s1['delta_vs_base']['ci_low']} <= 0")
    if not s1["delta_vs_length"]["ci_low"] > 0.0:
        failed.append(f"seed 1: CI lower bound of delta vs length-only {s1['delta_vs_length']['ci_low']} <= 0")
    if not s1["gain_over_best"] >= MARGIN:
        failed.append(f"seed 1: gain over the best simple baseline {s1['gain_over_best']:+.6f} < +{MARGIN}")
    for k in (2, 3):
        g = facts[f"seed{k}"]["gain_over_best"]
        if not g > 0.0:
            failed.append(f"seed {k}: gain over the best simple baseline {g:+.6f} <= 0")
    return {"verdict": "NOT_MET" if failed else "MET", "reasons": failed, "seeds": facts}


# ------------------------------------------------------------------------------------------------ backends


class FakeBackend:
    """CPU stand-in: a stub trainer and a deterministic hash scorer run through the REAL ``evaluate_heldout``.

    ``signal`` shifts the adapter score of valid candidates up (0 = no skill). No model, no GPU, no network.
    """

    fake = True

    def __init__(self, *, data_dir: Path, signal: float = 0.6, n_boot: int = 200) -> None:
        self.data_dir, self.signal, self.n_boot = Path(data_dir), float(signal), int(n_boot)
        self.calls: list[tuple[Any, ...]] = []
        self._split: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _u(*parts: Any) -> float:
        return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF

    def train(self, *, domain: str, seed_k: int, out_dir: Path, plan: Mapping[str, Any], max_gpu_seconds: int) -> dict[str, Any]:
        self.calls.append(("train", domain, seed_k))
        adapter = Path(out_dir) / "adapter"
        adapter.mkdir(parents=True, exist_ok=True)
        (adapter / "adapter_model.safetensors").write_bytes(f"fake:{domain}:{seed_k}".encode())
        (adapter / "adapter_config.json").write_text(json.dumps({"fake": True}), encoding="utf-8")
        iv = plan["inner_val"]
        a = 0.5 + 0.1 * self._u("inner", domain, seed_k)
        steps = int(RECIPE["steps"])
        return {"adapter_dir": str(adapter), "elapsed_s": 0.0, "trainer_receipt_sha256": None,
                "pref_acc_last50": 0.5 + 0.3 * self._u("pref", domain, seed_k),
                "inner_val": {"n_items": iv["items"], "n_clusters": iv["clusters"], "items_sha256": iv["items_sha256"],
                              "base_auroc": 0.5, "length_only": iv["length_only"],
                              "history": [{"step": float(steps), "auroc": a, "delta_vs_base": a - 0.5}],
                              "stopped_early": False, "selected_step": steps, "selected_auroc": a}}

    def score(self, *, domain: str, adapter_dir: Path, receipt_path: Path, seed_k: int, plan: Mapping[str, Any]) -> dict[str, Any]:
        from hivemind.jepa import heldout_adapter_gate as gate

        self.calls.append(("score", domain, seed_k))
        if domain not in self._split:
            self._split[domain] = load_split(domain, self.data_dir)
        sp = self._split[domain]
        labels = {(i["prompt"], i["code"]): i["label"] for i in gate.heldout_items(sp["held_rows"])}

        def scorer(prompt: str, code: str) -> tuple[float, float]:
            label = labels[(prompt, code)]
            base = self._u("base", domain, code)
            return base + self.signal * label * self._u("adapter", domain, seed_k, code), base

        trained = [p.to_dict() for p in sp["train_pairs"] + sp["val_pairs"]]
        report = gate.evaluate_heldout(sp["held_rows"], scorer, train_pairs=trained, n_boot=self.n_boot)
        return write_sealed(receipt_path, {**report, "schema_fake": FAKE_SCORE_SCHEMA, "fake": True, "domain": domain,
                                           "adapter_dir": str(adapter_dir), "adapter_sha256": adapter_hashes(Path(adapter_dir))},
                            exclusive=True)


class RealBackend(v3.RealBackend):
    """Runs the existing trainer as a subprocess under the shared T4 lease (v3's ``_leased``), with v4's arguments."""

    fake = False

    def __init__(self, *, data_dir: Path, need_mib: int, wait_s: float, lock: Path | None,
                 free_fn: Callable[[], int | None]) -> None:
        super().__init__(candidates_dir=data_dir, heldout_dir=data_dir, need_mib=need_mib, wait_s=wait_s, lock=lock,
                         free_fn=free_fn)
        self.data_dir = Path(data_dir)

    def common_args(self, domain: str, seed_k: int, out_dir: Path) -> list[str]:
        sa = SPLIT_ARGS[domain]
        return [sys.executable, str(TRAINER), "--domain", domain,
                "--candidates", str(data_files(domain, self.data_dir)["trainval"]),
                "--output-dir", str(out_dir), "--registry", str(Path(out_dir) / "NO_REGISTRY.json"),
                "--scale", RECIPE["scale"], "--mode", RECIPE["mode"], "--beta", str(RECIPE["beta"]), "--lr", str(RECIPE["lr"]),
                "--label-smoothing", str(RECIPE["label_smoothing"]), "--gamma", str(RECIPE["gamma"]),
                "--max-len", str(RECIPE["max_len"]), "--max-pairs-per-cluster", str(RECIPE["max_pairs_per_cluster"]),
                "--pairing", RECIPE["pairing"], "--val-fraction", str(sa["val_fraction"]),
                "--min-val-clusters", str(sa["min_val_clusters"]), "--split-seed", str(SPLIT_SEED),
                "--seed", str(TRAIN_SEEDS[seed_k]), "--grad-checkpoint"]

    def train_cmd(self, domain: str, seed_k: int, out_dir: Path, max_gpu_seconds: int) -> list[str]:
        # --eval-steps = the final step only: inner val scored once and reported; the trainer then neither touches the
        # held-out set nor writes a registry. No --early-stop-drop (no early stopping in v4).
        return self.common_args(domain, seed_k, out_dir) + [
            "--steps", str(RECIPE["steps"]), "--eval-steps", str(RECIPE["steps"]), "--torch-seed", str(TRAIN_SEEDS[seed_k]),
            "--max-gpu-seconds", str(max(60, min(int(max_gpu_seconds), 21_600)))]

    def score_cmd(self, domain: str, seed_k: int, adapter_dir: Path, receipt_path: Path) -> list[str]:
        return self.common_args(domain, seed_k, Path(receipt_path).parent) + [
            "--score-adapter-dir", str(adapter_dir), "--eval-receipt", str(receipt_path),
            "--heldout-candidates", str(data_files(domain, self.data_dir)["heldout"])]

    def preflight(self) -> None:
        """Before the held-out claim: refuse to claim while another job holds the T4 lease or VRAM is short.

        A lease refusal after the claim would leave the markers set and the domain blocked until the owner decides.
        """
        import t4_gpu_lease as lease

        st = lease.status(self.lock) if self.lock is not None else lease.status()
        if st.get("held"):
            raise Deferred(f"T4 lease held by {st.get('holder')}; held-out markers not claimed")
        free = self.free_fn()
        if free is None or free - self.need_mib < FLOOR_MIB:
            raise Deferred(f"{free} MiB free - {self.need_mib} MiB needed < {FLOOR_MIB} MiB floor; held-out markers not claimed")

    def _run(self, cmd: list[str], what: str) -> None:
        rc = self._leased(cmd)
        if rc == EX_TEMPFAIL:
            raise Deferred(f"{what}: T4 lease or free-VRAM admission failed (exit 75)")
        if rc != 0:
            raise RuntimeError(f"{what} exited {rc}")

    def train(self, *, domain: str, seed_k: int, out_dir: Path, plan: Mapping[str, Any], max_gpu_seconds: int) -> dict[str, Any]:
        out_dir.mkdir(parents=True, exist_ok=True)
        self._run(self.train_cmd(domain, seed_k, out_dir, max_gpu_seconds), "trainer")
        rec = read_sealed(out_dir / f"{domain}_{RECIPE['mode']}_receipt.json")
        if "inner_val" not in rec:
            raise RuntimeError("trainer receipt has no inner_val block")
        hist = [h.get("pref_acc") for h in rec.get("history", []) if h.get("pref_acc") is not None][-50:]
        return {"adapter_dir": rec["adapter_dir"], "elapsed_s": rec["elapsed_s"], "inner_val": rec["inner_val"],
                "trainer_receipt_sha256": rec["receipt_sha256"],
                "pref_acc_last50": (sum(hist) / len(hist)) if hist else None}

    def score(self, *, domain: str, adapter_dir: Path, receipt_path: Path, seed_k: int, plan: Mapping[str, Any]) -> dict[str, Any]:
        self._run(self.score_cmd(domain, seed_k, adapter_dir, receipt_path), "held-out scoring")
        return read_sealed(receipt_path)


# ------------------------------------------------------------------------------------------------ runner


class V4Run:
    def __init__(self, out_dir: Path, backend: Any, *, data_dir: Path = DATA_DIR, manifest_path: Path = MANIFEST,
                 hard_stop: datetime | None, free_fn: Callable[[], int | None] | None = None, need_mib: int = 7000,
                 now_fn: Callable[[], datetime] = lambda: datetime.now(UTC),
                 log: Callable[[str], None] = lambda m: print(m, flush=True), retry_failed: bool = False) -> None:
        guard_path(out_dir)
        self.out, self.backend, self.data_dir = Path(out_dir), backend, Path(data_dir)
        self.manifest = load_manifest(manifest_path)
        self.dry_run = bool(getattr(backend, "fake", False))
        self.hard_stop, self.free_fn, self.need_mib = hard_stop, free_fn, int(need_mib)
        self.now, self.log, self.retry_failed = now_fn, log, retry_failed
        self._plans: dict[str, dict[str, Any]] = {}
        #: admission estimate of one training run; the dry run takes ~1 s of "budget" so --hard-stop-utc is testable
        self.run_seconds = {d: 1.0 for d in DOMAINS} if self.dry_run else dict(RUN_SECONDS)

    def ddir(self, domain: str) -> Path:
        return self.out / domain

    def sdir(self, domain: str, k: int) -> Path:
        return self.ddir(domain) / f"seed{k}"

    # -- plan
    def plan(self, domain: str) -> dict[str, Any]:
        path = self.ddir(domain) / "plan.json"
        if domain in self._plans:  # computed and checked once per process
            return self._plans[domain]
        fresh = compute_plan(domain, data_dir=self.data_dir, manifest=self.manifest, dry_run=self.dry_run)
        if path.is_file():
            old = read_sealed(path)
            if old.get("dry_run") != self.dry_run:
                raise Refused(f"{path} was written by a {'dry' if old.get('dry_run') else 'real'} run; dry-run and real "
                              "receipts never share an output directory")
            if old != fresh:
                raise Refused(f"{path} differs from a fresh plan: the data or the split changed since the first run")
            self._plans[domain] = old
            return old
        self._plans[domain] = write_sealed(path, fresh)
        return self._plans[domain]

    # -- admission
    def _time_left(self) -> float:
        return float("inf") if self.hard_stop is None else (self.hard_stop - self.now()).total_seconds()

    def _admit(self, what: str, need_s: float) -> int:
        left = self._time_left()
        if left < need_s:
            raise Deferred(f"{what}: needs ~{need_s / 60:.0f} min but only {max(left, 0) / 60:.0f} min before --hard-stop-utc")
        if self.free_fn is not None:
            free = self.free_fn()
            if free is None or free - self.need_mib < FLOOR_MIB:
                raise Deferred(f"{what}: {free} MiB free - {self.need_mib} MiB needed < {FLOOR_MIB} MiB floor "
                               "(never evicts another process's model)")
        return 21_600 if left == float("inf") else int(min(left, 21_600))

    # -- one (domain, seed) unit
    def train_seed(self, domain: str, k: int, plan: Mapping[str, Any]) -> dict[str, Any]:
        out = self.sdir(domain, k)
        rpath = out / "seed_receipt.json"
        if rpath.is_file():
            rec = read_sealed(rpath)
            if rec["status"] == "DONE":
                self.log(f"[{domain}/seed{k}] already DONE (SHA verified): skipping")
                return rec
            if not self.retry_failed:
                raise Refused(f"{rpath} is {rec['status']} ({rec.get('error')}); not retried silently, the owner decides "
                              "(--retry-failed)")
        budget = self._admit(f"{domain}/seed{k}", self.run_seconds[domain])
        base = {"schema": UNIT_SCHEMA, "domain": domain, "seed_k": k, "train_seed": TRAIN_SEEDS[k], "recipe": RECIPE,
                "split_seed": SPLIT_SEED, "split_args": SPLIT_ARGS[domain], "plan_sha256": plan["receipt_sha256"],
                "dry_run": self.dry_run, "ollama_resident_before": None if self.dry_run else ollama_resident(),
                "started_utc": self.now().replace(microsecond=0).isoformat()}
        t0 = time.monotonic()
        try:
            res = self.backend.train(domain=domain, seed_k=k, out_dir=out, plan=plan, max_gpu_seconds=budget)
        except Deferred:
            raise
        except Exception as exc:  # noqa: BLE001 - recorded, never retried silently
            return write_sealed(rpath, {**base, "status": "FAILED", "error": f"{type(exc).__name__}: {exc}"})
        got = res["inner_val"]
        if got["items_sha256"] != plan["inner_val"]["items_sha256"]:
            raise Refused(f"{domain}/seed{k}: inner-validation items differ from the plan: not the pre-registered split")
        steps = int(RECIPE["steps"])
        if got.get("truncated_by_time_at_step") is not None or got.get("selected_step") != steps:
            return write_sealed(rpath, {**base, "status": "FAILED", "inner_val": got,
                                        "error": f"training did not reach step {steps} (truncated or stopped)"})
        return write_sealed(rpath, {**base, "status": "DONE", "wall_s": 0.0 if self.dry_run else round(time.monotonic() - t0, 1),
                                    "trainer_elapsed_s": res.get("elapsed_s"), "inner_val_non_gating": got,
                                    "pref_acc_last50_non_gating": res.get("pref_acc_last50"),
                                    "adapter_dir": res["adapter_dir"], "adapter_sha256": adapter_hashes(Path(res["adapter_dir"])),
                                    "trainer_receipt_sha256": res.get("trainer_receipt_sha256")})

    def train(self, domain: str) -> dict[str, Any]:
        plan = self.plan(domain)
        status = {f"seed{k}": self.train_seed(domain, k, plan)["status"] for k in SEEDS}
        return {"domain": domain, "status": "TRAINED" if all(v == "DONE" for v in status.values()) else "HAS_FAILURES",
                "seeds": status}

    # -- the single held-out step
    def heldout(self, domain: str, *, conclude_failed: bool = False) -> dict[str, Any]:
        final = self.ddir(domain) / "final.json"
        if final.is_file():
            raise Refused(f"{final} exists: the verdict is written once and never overwritten")
        plan = self.plan(domain)
        recs: dict[int, dict[str, Any] | None] = {}
        for k in SEEDS:
            rp = self.sdir(domain, k) / "seed_receipt.json"
            if not rp.is_file():
                raise Refused(f"{domain}: seed {k} is not trained; all three seeds finish before any held-out access")
            rec = read_sealed(rp)
            if rec["plan_sha256"] != plan["receipt_sha256"]:
                raise Refused(f"{domain}: seed {k} was trained against a different plan")
            if rec["status"] != "DONE":
                recs[k] = None
                continue
            if adapter_hashes(Path(rec["adapter_dir"])) != rec["adapter_sha256"]:
                raise Refused(f"{domain}: adapter of seed {k} changed since training (SHA-256 mismatch)")
            recs[k] = rec
        failed = [k for k, r in recs.items() if r is None]
        base = {"schema": FINAL_SCHEMA, "domain": domain, "dry_run": self.dry_run, "plan_sha256": plan["receipt_sha256"],
                "recipe": RECIPE, "margin": MARGIN, "floors": plan["floors"],
                "seed_receipts": {f"seed{k}": read_sealed(self.sdir(domain, k) / "seed_receipt.json")["receipt_sha256"] for k in SEEDS},
                "inner_val_non_gating": {f"seed{k}": None if r is None else r["inner_val_non_gating"] for k, r in recs.items()},
                "pref_acc_last50_non_gating": {f"seed{k}": None if r is None else r.get("pref_acc_last50_non_gating")
                                               for k, r in recs.items()}}
        if failed:
            if not conclude_failed:
                raise Refused(f"{domain}: seed(s) {failed} FAILED; the owner decides (--retry-failed to re-train, or "
                              "--conclude-failed to record INCONCLUSIVE without held-out access)")
            dec = decide(dict.fromkeys(SEEDS), domain)  # no held-out access at all: every seed lacks a receipt
            dec["reasons"] = [f"seed {k} FAILED in training" for k in failed] + dec["reasons"]
            return write_sealed(final, {**base, "heldout_accessed": False, "heldout_receipts": {}, **dec}, exclusive=True)
        n_items = int(plan["heldout"]["items"])
        self._admit(f"{domain}/heldout", 1.0 if self.dry_run else 3 * (LOAD_SECONDS + n_items * SCORE_SECONDS_PER_ITEM))
        preflight = getattr(self.backend, "preflight", None)
        if preflight is not None:
            preflight()
        ho = self.ddir(domain) / "heldout"
        ho.mkdir(parents=True, exist_ok=True)
        claimed: list[Path] = []
        try:  # one claim of all three scorings: if any marker exists, nothing is scored
            for k in SEEDS:
                marker = ho / f"seed{k}.lock"
                try:
                    os.close(os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644))
                except FileExistsError as exc:
                    raise Refused(f"{marker} exists: the held-out set was already accessed for this seed; refused "
                                  "(the owner may delete the marker deliberately after a crash)") from exc
                claimed.append(marker)
                marker.write_text(json.dumps({"claimed_utc": self.now().isoformat(), "config": RECIPE["config_id"]}) + "\n",
                                  encoding="utf-8")
        except Refused:
            for m in claimed:
                m.unlink()
            raise
        reports: dict[int, Mapping[str, Any] | None] = {}
        for k in SEEDS:
            try:
                reports[k] = self.backend.score(domain=domain, adapter_dir=Path(recs[k]["adapter_dir"]),
                                                receipt_path=ho / f"seed{k}_heldout_receipt.json", seed_k=k, plan=plan)
            except Deferred as exc:
                # the markers are claimed: this is not resumable; fail closed and leave the decision to the owner
                raise Refused(f"{domain}/seed{k}: held-out scoring deferred AFTER the held-out claim ({exc}); the markers "
                              f"stay, no verdict is written; NOT resumable, the owner decides") from exc
            except Exception as exc:  # noqa: BLE001 - recorded: that seed has no held-out receipt
                self.log(f"[{domain}/seed{k}] held-out scoring FAILED: {type(exc).__name__}: {exc}")
                reports[k] = None
        dec = decide(reports, domain)
        return write_sealed(final, {**base, "heldout_accessed": True,
                                    "heldout_receipts": {f"seed{k}": None if r is None else r["receipt_sha256"]
                                                         for k, r in reports.items()},
                                    "length_only_heldout_plan": plan["heldout"]["length_only"], **dec}, exclusive=True)

    def run(self, domain: str, *, conclude_failed: bool = False) -> dict[str, Any]:
        t = self.train(domain)
        if t["status"] != "TRAINED" and not conclude_failed:
            return t
        fin = self.heldout(domain, conclude_failed=conclude_failed)
        return {"domain": domain, "status": fin["verdict"], "reasons": fin["reasons"], "dry_run": fin["dry_run"]}


# ------------------------------------------------------------------------------------------------ CLI


def parse_utc(text: str) -> datetime:
    dt = datetime.fromisoformat(text.replace("Z", "+00:00"))  # noqa: FURB162 - Python 3.10 rejects "Z"
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=("plan", "train", "heldout", "run", "status"))
    ap.add_argument("--domains", nargs="+", default=list(DOMAINS), choices=DOMAINS)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--hard-stop-utc", default=None, help="UTC ISO time; required for real GPU actions. No unit that cannot "
                    "finish before it is started (exit 75, resumable, no verdict)")
    ap.add_argument("--need-mib", type=int, default=7000, help="peak VRAM of one 7B NF4 run (v3 default)")
    ap.add_argument("--wait-s", type=float, default=0.0, help="wait this long for the T4 lease / free VRAM before exit 75")
    ap.add_argument("--lock", type=Path, default=None)
    ap.add_argument("--retry-failed", action="store_true", help="owner decision: re-train a FAILED seed")
    ap.add_argument("--conclude-failed", action="store_true",
                    help="owner decision: record INCONCLUSIVE for a domain with a FAILED seed, without held-out access")
    ap.add_argument("--dry-run", action="store_true", help="CPU only: stub trainer + hash scorer through the real gate")
    ap.add_argument("--dry-signal", type=float, default=0.6, help="dry run: adapter skill of the fake scorer")
    ap.add_argument("--dry-n-boot", type=int, default=200, help="dry run: bootstrap draws (real runs use the gate's 10,000)")
    a = ap.parse_args(argv)
    gpu_action = a.action in {"train", "heldout", "run"}
    if gpu_action and not a.dry_run and a.hard_stop_utc is None:
        print("REFUSED: --hard-stop-utc (UTC ISO) is required for GPU actions.", file=sys.stderr)
        return 2
    try:
        free_fn: Callable[[], int | None] | None = None
        if a.dry_run:
            backend: Any = FakeBackend(data_dir=a.data_dir, signal=a.dry_signal, n_boot=a.dry_n_boot)
        else:
            import t4_gpu_lease as lease

            free_fn = lease.nvidia_free_mib
            backend = RealBackend(data_dir=a.data_dir, need_mib=a.need_mib, wait_s=a.wait_s, lock=a.lock, free_fn=free_fn)
        runner = V4Run(a.out_dir, backend, data_dir=a.data_dir, manifest_path=a.manifest,
                       hard_stop=parse_utc(a.hard_stop_utc) if a.hard_stop_utc else None, free_fn=free_fn,
                       need_mib=a.need_mib, retry_failed=a.retry_failed)
        results = []
        for d in a.domains:
            if a.action == "status":
                results.append({"domain": d, "files": sorted(str(p.relative_to(a.out_dir)) for p in (a.out_dir / d).rglob("*.json"))
                                if (a.out_dir / d).is_dir() else []})
            elif a.action == "plan":
                p = runner.plan(d)
                results.append({k: p[k] for k in ("domain", "status", "train", "inner_val", "heldout", "receipt_sha256")})
            elif a.action == "train":
                results.append(runner.train(d))
            elif a.action == "heldout":
                f = runner.heldout(d, conclude_failed=a.conclude_failed)
                results.append({"domain": d, "verdict": f["verdict"], "reasons": f["reasons"], "seeds": f["seeds"]})
            else:
                results.append(runner.run(d, conclude_failed=a.conclude_failed))
        print(json.dumps(results, indent=2, sort_keys=True, default=str))
        return 0
    except Deferred as exc:
        print(f"DEFERRED (resumable, no verdict): {exc}", file=sys.stderr)
        return EX_TEMPFAIL
    except Refused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
