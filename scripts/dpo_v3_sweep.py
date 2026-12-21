#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""JEPA-X^2 near-miss DPO v3: honest recipe sweep (see docs/E_JEPAX2_DPO_V3_PREREGISTRATION.md).

Selection uses ONLY an inner validation split carved (cluster-disjoint) from the ``candidates_v2`` training clusters;
the wave-2 held-out set is scored in ONE step per domain, for the single selected configuration and its two
replication seeds. Sub-commands::

    plan       CPU facts: inner split, cluster-overlap proof, length-only AUROC of every split (no GPU, no model)
    grid       train the 8 configurations (resumable), each under the shared T4 lease
    select     apply the pre-registered selection / kill rule -> selection.json (written once)
    replicate  re-train the selected configuration with seeds 2 and 3 (fixed step, no re-selection)
    heldout    the one held-out step: score seeds 1-3 on the wave-2 set, compute the v3 verdict
    run-all    plan -> grid -> select -> replicate -> heldout, stopping at a kill or at --stop-at
    status     print what exists

``--fake`` replaces training and scoring by a deterministic stub (CPU, for tests); everything else (receipts, SHA-256,
resume, selection, locks, stop time, VRAM floor) is the real code path.

Guardrails: >= 4,300 MiB free VRAM (shared lease ``t4_gpu_lease.py``), never unloads or evicts an Ollama model
(only a read-only ``GET /api/ps`` is ever made), never touches ``/opt/hivemind/t4/``, never registers an adapter.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable, Mapping, Sequence

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
for _p in (str(ROOT / "src"), str(SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

PROTECTED_T4_PREFIX = "/opt/hivemind/t4"
FLOOR_MIB = 4300
EX_TEMPFAIL = 75
DATA_ROOT = Path("/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa")
TRAINER = SCRIPTS / "train_jepa_x2_nearmiss_dpo_t4.py"

SPLIT_SEED = 20261221
SEED_BASE = 20261220  # training seed k (1, 2, 3) -> SEED_BASE + k
SEEDS = (1, 2, 3)
EVAL_STEPS = (100, 200, 400)
EARLY_STOP_DROP = 0.02
MAX_STEPS = max(EVAL_STEPS)
MIN_VAL_CLUSTERS = 12
HELDOUT_MIN_CLUSTERS = 23
MARGIN_TIE_DECIMALS = 6
FIXED = {"mode": "norm_dpo", "gamma": 0.25, "max_len": 512, "max_pairs_per_cluster": 16, "scale": "7b"}

#: 2 x 2 x 2 full factorial, beta slowest, label smoothing fastest. c7 is the v2 recipe.
GRID: dict[str, dict[str, float]] = {
    f"c{i + 1}": {"beta": b, "lr": lr, "label_smoothing": ls}
    for i, (b, lr, ls) in enumerate(itertools.product((0.5, 2.0), (2e-5, 5e-5), (0.05, 0.20)))
}

#: per domain: inner-val fraction (so that val >= 12 clusters) and measured seconds per training step (v2 receipts)
DOMAINS: dict[str, dict[str, float]] = {
    "quantum": {"val_fraction": 0.25, "sec_per_step": 3.6},
    "bio": {"val_fraction": 0.30, "sec_per_step": 2.5},
    "rust_verus": {"val_fraction": 0.25, "sec_per_step": 3.0},
}
LOAD_SECONDS = 120.0
SCORE_SECONDS_PER_ITEM = 0.345  # adapter + base, v2 receipts
VAL_ITEM_SECONDS = 0.17  # one forward per item

SWEEP_SCHEMA = "hivemind.jepa_x2.dpo_v3_config_receipt/1"
SELECTION_SCHEMA = "hivemind.jepa_x2.dpo_v3_selection/1"
PLAN_SCHEMA = "hivemind.jepa_x2.dpo_v3_plan/1"
FINAL_SCHEMA = "hivemind.jepa_x2.dpo_v3_final/1"


class Refused(RuntimeError):
    """A pre-registered rule forbids this action."""


class Deferred(RuntimeError):
    """Not now (stop time, VRAM, lease): exit 75, resumable."""


# ------------------------------------------------------------------------------------------------ sealing


def seal(payload: Mapping[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    out["receipt_sha256"] = hashlib.sha256(json.dumps(out, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return out


def read_sealed(path: Path) -> dict[str, Any]:
    """Load a sealed JSON; raise ``Refused`` if the stored hash does not match the content."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if seal(data)["receipt_sha256"] != data.get("receipt_sha256"):
        raise Refused(f"TAMPERED or corrupt receipt (SHA-256 mismatch): {path}")
    return data


def write_sealed(path: Path, payload: Mapping[str, Any], *, exclusive: bool = False) -> dict[str, Any]:
    sealed = seal(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | (os.O_EXCL if exclusive else os.O_TRUNC)
    fd = os.open(path, flags, 0o644)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(sealed, indent=2, sort_keys=True) + "\n")
    return sealed


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def adapter_hashes(adapter_dir: Path) -> dict[str, str]:
    names = ("adapter_model.safetensors", "adapter_config.json")
    missing = [n for n in names if not (Path(adapter_dir) / n).is_file()]
    if missing:
        raise Refused(f"adapter directory {adapter_dir} lacks {missing}")
    return {n: file_sha256(Path(adapter_dir) / n) for n in names}


def guard_path(path: Path) -> None:
    resolved = str(Path(path).expanduser().resolve())
    if resolved == PROTECTED_T4_PREFIX or resolved.startswith(PROTECTED_T4_PREFIX + "/"):
        raise Refused(f"output path {resolved} touches protected {PROTECTED_T4_PREFIX}/")


# ------------------------------------------------------------------------------------------------ pure rules


def train_seed(k: int) -> int:
    return SEED_BASE + int(k)


def estimate_seconds(domain: str, steps: int, n_val_items: int = 200, n_eval: int = len(EVAL_STEPS)) -> float:
    """Worst-case wall seconds of one training run (no early stop): load + steps + base scoring + inner scorings."""
    sps = DOMAINS.get(domain, DOMAINS["quantum"])["sec_per_step"]
    return LOAD_SECONDS + steps * sps + (1 + n_eval) * n_val_items * VAL_ITEM_SECONDS


def config_margin(inner_val: Mapping[str, Any]) -> float | None:
    """Selected-step inner AUROC minus the length-only AUROC of the same items; None if nothing was scored."""
    if inner_val.get("selected_auroc") is None:
        return None
    return float(inner_val["selected_auroc"]) - float(inner_val["length_only"]["auroc"])


def select_config(results: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Pre-registered rule: largest margin; ties (6 decimals) -> smaller selected step -> smaller config id.

    ``results``: config id -> inner_val dict. Kill (``NOT_MET_KILLED``) when the best margin is <= 0.
    """
    rows = []
    for cid, iv in results.items():
        m = config_margin(iv)
        if m is not None:
            rows.append((-round(m, MARGIN_TIE_DECIMALS), int(iv["selected_step"]), int(cid[1:]), cid, m, iv))
    if not rows:
        return {"verdict": "NOT_MET_KILLED", "reason": "no configuration produced an inner-validation score", "ranking": []}
    rows.sort(key=lambda r: r[:3])
    ranking = [{"config": r[3], "margin": r[4], "selected_step": r[1], "inner_auroc": r[5]["selected_auroc"],
                "length_only_auroc": r[5]["length_only"]["auroc"], "base_auroc": r[5].get("base_auroc")} for r in rows]
    best = rows[0]
    if best[4] <= 0.0:
        return {"verdict": "NOT_MET_KILLED", "ranking": ranking,
                "reason": f"best inner-validation margin over the length-only score is {best[4]:+.4f} <= 0 ({best[3]}); "
                          "stop, no more tuning"}
    return {"verdict": "SELECTED", "config": best[3], "selected_step": best[1], "margin": best[4], "ranking": ranking}


def v3_seed_verdict(report: Mapping[str, Any]) -> tuple[str, list[str]]:
    """The v3 gate for one seed, from the fields of a ``heldout_adapter_gate.evaluate_heldout`` report."""
    failed: list[str] = []
    n_clusters = int(report.get("n_clusters", 0))
    matched = report.get("length_matched", {})
    n_matched = int(matched.get("clusters", 0))
    if n_clusters < HELDOUT_MIN_CLUSTERS:
        failed.append(f"mixed clusters {n_clusters} < {HELDOUT_MIN_CLUSTERS}")
    if n_matched < HELDOUT_MIN_CLUSTERS:
        failed.append(f"length-matched clusters {n_matched} < {HELDOUT_MIN_CLUSTERS}")
    if report.get("verdict") == "INCONCLUSIVE":  # the gate's own size floors (N, per-class)
        failed += [f"gate: {r}" for r in report.get("reasons", [])]
    if failed:
        return "INCONCLUSIVE", failed
    if not report["delta_vs_base"]["ci_low"] > 0.0:
        failed.append("delta CI lower bound vs base <= 0")
    if not report["delta_vs_length"]["ci_low"] > 0.0:
        failed.append("delta CI lower bound vs length-only <= 0")
    md = matched.get("delta")
    if md is None or not md["ci_low"] > 0.0:
        failed.append("length-matched delta CI lower bound <= 0")
    return ("NOT_MET", failed) if failed else ("MET", [])


def v3_domain_verdict(reports: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    """Seed 1 must be MET; seeds 2 and 3 need the same sign (point deltas > 0) on all three metrics."""
    seed1, why1 = v3_seed_verdict(reports[1])
    out: dict[str, Any] = {"seed1": {"verdict": seed1, "reasons": why1}, "replication": {}}
    replicated = True
    for k in (2, 3):
        r = reports[k]
        md = r.get("length_matched", {}).get("delta")
        pts = {"delta_vs_base": r["delta_vs_base"]["delta_auroc"], "delta_vs_length": r["delta_vs_length"]["delta_auroc"],
               "delta_length_matched": None if md is None else md["delta_auroc"]}
        ok = all(v is not None and v > 0.0 for v in pts.values())
        out["replication"][f"seed{k}"] = {"points": pts, "same_sign": ok}
        replicated &= ok
    out["verdict"] = "MET" if (seed1 == "MET" and replicated) else ("INCONCLUSIVE" if seed1 == "INCONCLUSIVE" else "NOT_MET")
    return out


# ------------------------------------------------------------------------------------------------ plan (CPU facts)


def _trainer():
    import train_jepa_x2_nearmiss_dpo_t4 as trainer  # noqa: PLC0415 - heavy imports stay inside its main()

    return trainer


def _load_rows(trainer: Any, gate: Any, path: Path, prompts: Mapping[str, str]) -> list[dict[str, Any]]:
    return gate.fill_prompts(trainer._load_candidates(path), prompts)


def compute_plan(domain: str, *, candidates_dir: Path, heldout_dir: Path, split_seed: int = SPLIT_SEED) -> dict[str, Any]:
    """Inner split, overlap proof, length-only AUROC per split, held-out facts. Raises ``Refused`` on any overlap."""
    from hivemind.jepa import heldout_adapter_gate as gate
    from hivemind.jepa.nearmiss_dpo_objective import build_within_cluster_preference_pairs, split_clusters_disjoint

    trainer = _trainer()
    train_file = Path(candidates_dir) / f"{domain}_train_candidates.jsonl"
    held_file = Path(heldout_dir) / f"{domain}.json"
    if not train_file.is_file():
        return seal({"schema": PLAN_SCHEMA, "domain": domain, "status": "SKIPPED_NO_TRAIN_DATA",
                     "detail": f"{train_file} does not exist (no candidates_v2 training file for this domain)"})
    if not held_file.is_file():
        raise Refused(f"held-out file missing: {held_file}")
    cfg = DOMAINS.get(domain, DOMAINS["quantum"])
    prompts = gate.load_task_prompts(domain)
    raw = _load_rows(trainer, gate, train_file, prompts)
    held_rows = _load_rows(trainer, gate, held_file, prompts)
    lang = trainer.DEFAULT_LANGUAGE_BY_DOMAIN[domain]
    pairs, pair_stats = build_within_cluster_preference_pairs(raw, domain=domain, max_pairs_per_cluster=FIXED["max_pairs_per_cluster"],
                                                              language=lang)
    train_pairs, val_pairs, meta = split_clusters_disjoint(pairs, val_fraction=cfg["val_fraction"],
                                                           min_val_clusters=MIN_VAL_CLUSTERS, seed=split_seed)
    held_items = gate.heldout_items(held_rows)
    tr_c = {p.cluster for p in train_pairs}
    va_c = {p.cluster for p in val_pairs}
    ho_c = {i["cluster"] for i in held_items}
    raw_c = {str(r.get("cluster") or r.get("task_id")) for r in raw}
    if tr_c & ho_c or va_c & ho_c or raw_c & ho_c or tr_c & va_c:
        raise Refused(f"cluster overlap: train/held {sorted(tr_c & ho_c)[:3]}, val/held {sorted(va_c & ho_c)[:3]}, "
                      f"raw/held {sorted(raw_c & ho_c)[:3]}, train/val {sorted(tr_c & va_c)[:3]}")
    train_items = gate.heldout_items([p.to_dict() for p in train_pairs])
    val_items = trainer.inner_val_items(val_pairs)
    matched_idx = gate.length_matched_subset(held_items)
    matched = [held_items[k] for k in matched_idx]
    matched_train = trainer.filter_length_matched_pairs(train_pairs, 0.10)

    def side(items: list[dict[str, Any]]) -> dict[str, Any]:
        return {"items": len(items), "positives": sum(i["label"] for i in items),
                "clusters": len({i["cluster"] for i in items}), "length_only": trainer.length_only_auroc(items)}

    return seal({
        "schema": PLAN_SCHEMA, "domain": domain, "status": "READY", "split_seed": split_seed,
        "val_fraction": cfg["val_fraction"], "min_val_clusters": MIN_VAL_CLUSTERS,
        "train_file_sha256": file_sha256(train_file), "heldout_file_sha256": file_sha256(held_file),
        "pair_stats": pair_stats, "split_meta": meta,
        "train": {**side(train_items), "pairs": len(train_pairs)},
        "inner_val": {**side(val_items), "pairs": len(val_pairs), "items_sha256": trainer.items_sha256(val_items),
                      "val_clusters": sorted(va_c)},
        "heldout": {**side(held_items), "mixed_clusters": len(gate._mixed_clusters(held_items)),
                    "length_matched": {"items": len(matched), "mixed_clusters": len(gate._mixed_clusters(matched))}},
        "train_pairs_length_matched_10pct": {"kept": len(matched_train), "of": len(train_pairs)},
        "overlap": {"train_heldout": 0, "val_heldout": 0, "raw_heldout": 0, "train_val": 0},
    })


# ------------------------------------------------------------------------------------------------ backends


class FakeBackend:
    """Deterministic CPU stand-in for training and held-out scoring (tests, ``--fake``)."""

    def __init__(self, inner_auroc: Callable[[str, str, int, int], float] | None = None,
                 heldout_report: Callable[[str, int], dict[str, Any]] | None = None) -> None:
        self.inner_auroc = inner_auroc or self._default_auroc
        self.heldout_report = heldout_report or self._default_report
        self.calls: list[tuple[Any, ...]] = []

    @staticmethod
    def _u(*parts: Any) -> float:
        return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF

    def _default_auroc(self, domain: str, cid: str, step: int, seed: int) -> float:
        return 0.45 + 0.30 * self._u(domain, cid, step, seed)

    def _default_report(self, domain: str, seed: int) -> dict[str, Any]:
        d = 0.05 + 0.02 * self._u(domain, seed)
        return {"verdict": "MET", "reasons": [], "n_pos": 181, "n_neg": 89, "n_clusters": 32,
                "delta_vs_base": {"delta_auroc": d, "ci_low": d - 0.03}, "delta_vs_length": {"delta_auroc": d, "ci_low": d - 0.04},
                "length_matched": {"clusters": 31, "n": 142, "delta": {"delta_auroc": d, "ci_low": d - 0.05}}}

    def train(self, *, domain: str, cid: str, cfg: Mapping[str, float], seed_k: int, steps: int, eval_steps: Sequence[int],
              early_stop_drop: float | None, out_dir: Path, plan: Mapping[str, Any], max_gpu_seconds: int) -> dict[str, Any]:
        self.calls.append(("train", domain, cid, seed_k, steps))
        hist, best, stopped = [], None, False
        for st in eval_steps:
            a = self.inner_auroc(domain, cid, st, seed_k)
            hist.append({"step": float(st), "auroc": a, "delta_vs_base": a - 0.5})
            if best is None or a > best["auroc"] + 1e-12:
                best = {"step": float(st), "auroc": a}
            if early_stop_drop is not None and len(hist) >= 2 and a < max(h["auroc"] for h in hist) - early_stop_drop:
                stopped = True
                break
        adapter = out_dir / "adapter"
        adapter.mkdir(parents=True, exist_ok=True)
        (adapter / "adapter_model.safetensors").write_bytes(f"fake:{domain}:{cid}:{seed_k}:{best['step']}".encode())
        (adapter / "adapter_config.json").write_text(json.dumps({"fake": True}), encoding="utf-8")
        iv = plan["inner_val"]
        return {"adapter_dir": str(adapter), "elapsed_s": 0.0, "inner_val": {
            "n_items": iv["items"], "n_clusters": iv["clusters"], "items_sha256": iv["items_sha256"], "base_auroc": 0.5,
            "length_only": iv["length_only"], "history": hist, "stopped_early": stopped,
            "selected_step": int(best["step"]), "selected_auroc": best["auroc"]}}

    def score(self, *, domain: str, adapter_dir: Path, receipt_path: Path, seed_k: int, plan: Mapping[str, Any]) -> dict[str, Any]:
        self.calls.append(("score", domain, seed_k))
        report = {**self.heldout_report(domain, seed_k), "schema": "fake", "adapter_dir": str(adapter_dir)}
        return write_sealed(receipt_path, report)


class RealBackend:
    """Runs the existing trainer as a subprocess under the shared T4 lease; reads the receipts it writes."""

    def __init__(self, *, candidates_dir: Path, heldout_dir: Path, need_mib: int, wait_s: float, lock: Path | None,
                 free_fn: Callable[[], int | None]) -> None:
        self.candidates_dir, self.heldout_dir = Path(candidates_dir), Path(heldout_dir)
        self.need_mib, self.wait_s, self.lock, self.free_fn = int(need_mib), float(wait_s), lock, free_fn

    def _leased(self, cmd: list[str]) -> int:
        import t4_gpu_lease as lease  # noqa: PLC0415

        kw: dict[str, Any] = {"need_mib": self.need_mib, "wait_s": self.wait_s, "floor_mib": FLOOR_MIB, "free_fn": self.free_fn}
        if self.lock is not None:
            kw["lock"] = self.lock
        return int(lease.run_leased(cmd, **kw))

    def _common(self, domain: str, seed_k: int, out_dir: Path) -> list[str]:
        return [sys.executable, str(TRAINER), "--domain", domain, "--candidates", str(self.candidates_dir / f"{domain}_train_candidates.jsonl"),
                "--output-dir", str(out_dir), "--registry", str(out_dir / "NO_REGISTRY.json"), "--scale", FIXED["scale"],
                "--mode", FIXED["mode"], "--gamma", str(FIXED["gamma"]), "--max-len", str(FIXED["max_len"]),
                "--max-pairs-per-cluster", str(FIXED["max_pairs_per_cluster"]), "--val-fraction", str(DOMAINS[domain]["val_fraction"]),
                "--min-val-clusters", str(MIN_VAL_CLUSTERS), "--seed", str(train_seed(seed_k)), "--split-seed", str(SPLIT_SEED),
                "--grad-checkpoint"]

    def train(self, *, domain: str, cid: str, cfg: Mapping[str, float], seed_k: int, steps: int, eval_steps: Sequence[int],
              early_stop_drop: float | None, out_dir: Path, plan: Mapping[str, Any], max_gpu_seconds: int) -> dict[str, Any]:
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = self._common(domain, seed_k, out_dir) + [
            "--beta", str(cfg["beta"]), "--lr", str(cfg["lr"]), "--label-smoothing", str(cfg["label_smoothing"]),
            "--steps", str(steps), "--eval-steps", ",".join(map(str, eval_steps)), "--torch-seed", str(train_seed(seed_k)),
            "--max-gpu-seconds", str(max(60, min(int(max_gpu_seconds), 21_600)))]
        if early_stop_drop is not None:
            cmd += ["--early-stop-drop", str(early_stop_drop)]
        rc = self._leased(cmd)
        if rc == EX_TEMPFAIL:
            raise Deferred("T4 lease or free-VRAM admission failed (exit 75)")
        if rc != 0:
            raise RuntimeError(f"trainer exited {rc}")
        rec = json.loads((out_dir / f"{domain}_{FIXED['mode']}_receipt.json").read_text(encoding="utf-8"))
        if "inner_val" not in rec:
            raise RuntimeError("trainer receipt has no inner_val block")
        return {"adapter_dir": rec["adapter_dir"], "elapsed_s": rec["elapsed_s"], "inner_val": rec["inner_val"],
                "trainer_receipt_sha256": rec["receipt_sha256"]}

    def score(self, *, domain: str, adapter_dir: Path, receipt_path: Path, seed_k: int, plan: Mapping[str, Any]) -> dict[str, Any]:
        cmd = self._common(domain, seed_k, receipt_path.parent) + [
            "--score-adapter-dir", str(adapter_dir), "--eval-receipt", str(receipt_path),
            "--heldout-candidates", str(self.heldout_dir / f"{domain}.json")]
        rc = self._leased(cmd)
        if rc == EX_TEMPFAIL:
            raise Deferred("T4 lease or free-VRAM admission failed (exit 75)")
        if rc != 0:
            raise RuntimeError(f"held-out scoring exited {rc}")
        return read_sealed(receipt_path)


def ollama_resident(timeout: float = 3.0) -> dict[str, int] | None:
    """Read-only ``GET /api/ps``: which Ollama models are resident. Never unloads or stops anything."""
    import urllib.request

    try:
        req = urllib.request.Request("http://127.0.0.1:11434/api/ps", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - localhost
            return {m["name"]: round(int(m.get("size_vram", 0)) / 2**20) for m in json.load(resp).get("models", [])}
    except Exception:  # noqa: BLE001 - informational only
        return None


# ------------------------------------------------------------------------------------------------ sweep


class Sweep:
    def __init__(self, out_dir: Path, backend: Any, *, candidates_dir: Path, heldout_dir: Path, stop_at: datetime | None,
                 free_fn: Callable[[], int | None] | None = None, need_mib: int = 7000, fake: bool = False,
                 now_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
                 log: Callable[[str], None] = lambda m: print(m, flush=True), retry_failed: bool = False) -> None:
        guard_path(out_dir)
        self.out, self.backend, self.cand, self.held = Path(out_dir), backend, Path(candidates_dir), Path(heldout_dir)
        self.stop_at, self.free_fn, self.need_mib, self.fake = stop_at, free_fn, int(need_mib), fake
        self.now, self.log, self.retry_failed = now_fn, log, retry_failed

    # -- paths
    def ddir(self, domain: str) -> Path:
        return self.out / domain

    def cdir(self, domain: str, cid: str, seed_k: int) -> Path:
        return self.ddir(domain) / cid / f"seed{seed_k}"

    # -- plan
    def plan(self, domain: str) -> dict[str, Any]:
        path = self.ddir(domain) / "plan.json"
        fresh = compute_plan(domain, candidates_dir=self.cand, heldout_dir=self.held)
        if path.is_file():
            old = read_sealed(path)
            if old != fresh:
                raise Refused(f"{path} differs from a fresh plan: the data or the split changed since the first run")
            return old
        return write_sealed(path, fresh)

    # -- admission
    def _time_left(self) -> float:
        return float("inf") if self.stop_at is None else (self.stop_at - self.now()).total_seconds()

    def _admit(self, what: str, need_s: float) -> int:
        left = self._time_left()
        if left < need_s:
            raise Deferred(f"{what}: needs ~{need_s / 60:.0f} min but only {max(left, 0) / 60:.0f} min before --stop-at")
        if self.free_fn is not None:
            free = self.free_fn()
            if free is None or free - self.need_mib < FLOOR_MIB:
                raise Deferred(f"{what}: {free} MiB free - {self.need_mib} MiB needed < {FLOOR_MIB} MiB floor "
                               "(the sweep never evicts another process's model)")
        return int(min(left, 21_600)) if left != float("inf") else 21_600

    # -- one training run
    def _run_unit(self, domain: str, cid: str, seed_k: int, *, steps: int, eval_steps: Sequence[int],
                  early_stop_drop: float | None, plan: Mapping[str, Any]) -> dict[str, Any]:
        out = self.cdir(domain, cid, seed_k)
        rpath = out / "sweep_receipt.json"
        if rpath.is_file():
            rec = read_sealed(rpath)  # raises Refused when tampered
            if rec["status"] == "DONE":
                self.log(f"[{domain}/{cid}/seed{seed_k}] already DONE (SHA verified): skipping")
                return rec
            if not self.retry_failed:
                raise Refused(f"{rpath} is {rec['status']} ({rec.get('error')}); the owner decides (--retry-failed)")
        iv = plan["inner_val"]
        budget = self._admit(f"{domain}/{cid}/seed{seed_k}", estimate_seconds(domain, steps, iv["items"], len(eval_steps)))
        base = {"schema": SWEEP_SCHEMA, "domain": domain, "config_id": cid, "config": GRID[cid], "seed_k": seed_k,
                "train_seed": train_seed(seed_k), "split_seed": SPLIT_SEED, "steps_max": steps, "eval_steps": list(eval_steps),
                "early_stop_drop": early_stop_drop, "plan_sha256": plan["receipt_sha256"],
                "ollama_resident_before": None if self.fake else ollama_resident(),
                "started_utc": self.now().replace(microsecond=0).isoformat()}
        t0 = time.monotonic()
        try:
            res = self.backend.train(domain=domain, cid=cid, cfg=GRID[cid], seed_k=seed_k, steps=steps, eval_steps=eval_steps,
                                     early_stop_drop=early_stop_drop, out_dir=out, plan=plan, max_gpu_seconds=budget)
        except Deferred:
            raise
        except Exception as exc:  # noqa: BLE001 - recorded, never retried silently
            return write_sealed(rpath, {**base, "status": "FAILED", "error": f"{type(exc).__name__}: {exc}"})
        got = res["inner_val"]
        if got["items_sha256"] != iv["items_sha256"]:
            raise Refused(f"{domain}/{cid}: inner-validation items differ from the plan "
                          f"({got['items_sha256'][:12]} vs {iv['items_sha256'][:12]}): the split is not the pre-registered one")
        if abs(got["length_only"]["auroc"] - iv["length_only"]["auroc"]) > 1e-6:
            raise Refused(f"{domain}/{cid}: length-only AUROC of the inner validation differs from the plan")
        return write_sealed(rpath, {**base, "status": "DONE", "wall_s": round(time.monotonic() - t0, 1),
                                    "trainer_elapsed_s": res.get("elapsed_s"), "inner_val": got, "adapter_dir": res["adapter_dir"],
                                    "adapter_sha256": adapter_hashes(Path(res["adapter_dir"])),
                                    "trainer_receipt_sha256": res.get("trainer_receipt_sha256"),
                                    "margin": config_margin(got)})

    # -- stages
    def grid(self, domain: str) -> dict[str, Any]:
        plan = self.plan(domain)
        if plan["status"] != "READY":
            return {"domain": domain, "status": plan["status"]}
        done = {}
        for cid in GRID:
            done[cid] = self._run_unit(domain, cid, 1, steps=MAX_STEPS, eval_steps=EVAL_STEPS, early_stop_drop=EARLY_STOP_DROP, plan=plan)["status"]
        return {"domain": domain, "status": "GRID_COMPLETE" if all(v == "DONE" for v in done.values()) else "GRID_HAS_FAILURES", "configs": done}

    def select(self, domain: str) -> dict[str, Any]:
        path = self.ddir(domain) / "selection.json"
        if path.is_file():
            return read_sealed(path)
        plan = self.plan(domain)
        recs: dict[str, dict[str, Any]] = {}
        for cid in GRID:
            rp = self.cdir(domain, cid, 1) / "sweep_receipt.json"
            if not rp.is_file():
                raise Refused(f"selection needs all {len(GRID)} configurations; {cid} has no receipt")
            rec = read_sealed(rp)
            if rec["status"] != "DONE":
                raise Refused(f"selection needs all configurations DONE; {cid} is {rec['status']}")
            if rec["plan_sha256"] != plan["receipt_sha256"]:
                raise Refused(f"{cid} was run against a different plan")
            recs[cid] = rec
        hashes = {r["inner_val"]["items_sha256"] for r in recs.values()}
        if hashes != {plan["inner_val"]["items_sha256"]}:
            raise Refused("inner-validation item sets differ between configurations")
        verdict = select_config({cid: r["inner_val"] for cid, r in recs.items()})
        return write_sealed(path, {"schema": SELECTION_SCHEMA, "domain": domain, "plan_sha256": plan["receipt_sha256"],
                                   "config_receipts": {cid: r["receipt_sha256"] for cid, r in recs.items()},
                                   "length_only_inner_val": plan["inner_val"]["length_only"], **verdict}, exclusive=True)

    def _selected(self, domain: str) -> dict[str, Any]:
        sel = self.select(domain)
        if sel["verdict"] != "SELECTED":
            raise Refused(f"{domain}: {sel['verdict']} ({sel.get('reason')}); no replication and no held-out scoring")
        return sel

    def replicate(self, domain: str) -> dict[str, Any]:
        sel = self._selected(domain)
        plan = self.plan(domain)
        step = int(sel["selected_step"])
        out = {}
        for k in (2, 3):
            out[f"seed{k}"] = self._run_unit(domain, sel["config"], k, steps=step, eval_steps=(step,), early_stop_drop=None, plan=plan)["status"]
        return {"domain": domain, "config": sel["config"], "step": step, "replications": out}

    def heldout(self, domain: str) -> dict[str, Any]:
        sel = self._selected(domain)
        plan = self.plan(domain)
        if plan["overlap"] != {"train_heldout": 0, "val_heldout": 0, "raw_heldout": 0, "train_val": 0}:
            raise Refused("plan records a cluster overlap")
        ho = self.ddir(domain) / "heldout"
        final = ho / "final.json"
        if final.is_file():
            raise Refused(f"{domain}: the held-out set was already scored once ({final}); a second scoring is refused")
        cid, step = sel["config"], int(sel["selected_step"])
        recs = {}
        for k in SEEDS:
            rp = self.cdir(domain, cid, k) / "sweep_receipt.json"
            if not rp.is_file():
                raise Refused(f"seed {k} of {cid} is not trained: run `replicate` before the held-out step")
            rec = read_sealed(rp)
            if rec["status"] != "DONE" or rec["config_id"] != cid:
                raise Refused(f"seed {k} receipt is {rec['status']} / {rec['config_id']}")
            if k > 1 and rec["steps_max"] != step:
                raise Refused(f"seed {k} was trained for {rec['steps_max']} steps, not the selected {step}")
            if adapter_hashes(Path(rec["adapter_dir"])) != rec["adapter_sha256"]:
                raise Refused(f"adapter of seed {k} changed since training (SHA-256 mismatch)")
            recs[k] = rec
        self._admit(f"{domain}/heldout", 3 * (LOAD_SECONDS + 400 * SCORE_SECONDS_PER_ITEM))
        # one atomic claim of all three scorings: if any marker exists, nothing is scored
        claimed: list[Path] = []
        try:
            for k in SEEDS:
                marker = ho / f"seed{k}.lock"
                marker.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.close(os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644))
                except FileExistsError as exc:
                    raise Refused(f"{marker} exists: the held-out set was already accessed for this seed; refused "
                                  "(the owner may delete the marker deliberately after a crash)") from exc
                claimed.append(marker)
                marker.write_text(json.dumps({"claimed_utc": self.now().isoformat(), "config": cid}) + "\n", encoding="utf-8")
        except Refused:
            for m in claimed:
                m.unlink()
            raise
        reports = {}
        for k in SEEDS:
            reports[k] = self.backend.score(domain=domain, adapter_dir=Path(recs[k]["adapter_dir"]),
                                            receipt_path=ho / f"seed{k}_heldout_receipt.json", seed_k=k, plan=plan)
        verdict = v3_domain_verdict(reports)
        return write_sealed(final, {"schema": FINAL_SCHEMA, "domain": domain, "config": cid, "selected_step": step,
                                    "selection_sha256": sel["receipt_sha256"], "plan_sha256": plan["receipt_sha256"],
                                    "heldout_receipts": {f"seed{k}": reports[k]["receipt_sha256"] for k in SEEDS},
                                    "length_only_heldout": plan["heldout"]["length_only"], **verdict}, exclusive=True)

    def run_all(self, domain: str) -> dict[str, Any]:
        plan = self.plan(domain)
        if plan["status"] != "READY":
            return {"domain": domain, "status": plan["status"], "detail": plan.get("detail")}
        g = self.grid(domain)
        if g["status"] != "GRID_COMPLETE":
            return g
        sel = self.select(domain)
        if sel["verdict"] != "SELECTED":
            return {"domain": domain, "status": sel["verdict"], "reason": sel["reason"]}
        self.replicate(domain)
        fin = self.heldout(domain)
        return {"domain": domain, "status": fin["verdict"], "config": fin["config"]}


# ------------------------------------------------------------------------------------------------ CLI


def parse_stop_at(text: str) -> datetime:
    dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=("plan", "grid", "select", "replicate", "heldout", "run-all", "status"))
    ap.add_argument("--domains", nargs="+", default=["quantum", "bio"], choices=sorted(DOMAINS))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--candidates-dir", type=Path, default=DATA_ROOT / "candidates_v2")
    ap.add_argument("--heldout-dir", type=Path, default=DATA_ROOT / "wave2_heldout_candidates")
    ap.add_argument("--stop-at", default=None, help="hard stop, UTC ISO time (required for GPU actions): no unit that cannot finish is started")
    ap.add_argument("--need-mib", type=int, default=7000, help="peak VRAM of one 7B NF4 run (UNMEASURED default; calibrate on the first run)")
    ap.add_argument("--wait-s", type=float, default=0.0, help="wait this long for the T4 lease / free VRAM before exiting 75")
    ap.add_argument("--lock", type=Path, default=None)
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--fake", action="store_true", help="CPU stub for training and scoring (tests)")
    a = ap.parse_args(argv)
    gpu_action = a.action in {"grid", "replicate", "heldout", "run-all"}
    if gpu_action and not a.fake and a.stop_at is None:
        print("REFUSED: --stop-at (hard stop time, UTC ISO) is required for GPU actions.", file=sys.stderr)
        return 2
    try:
        free_fn: Callable[[], int | None] | None = None
        if a.fake:
            backend: Any = FakeBackend()
        else:
            import t4_gpu_lease as lease  # noqa: PLC0415

            free_fn = lease.nvidia_free_mib
            backend = RealBackend(candidates_dir=a.candidates_dir, heldout_dir=a.heldout_dir, need_mib=a.need_mib,
                                  wait_s=a.wait_s, lock=a.lock, free_fn=free_fn)
        sweep = Sweep(a.out_dir, backend, candidates_dir=a.candidates_dir, heldout_dir=a.heldout_dir,
                      stop_at=parse_stop_at(a.stop_at) if a.stop_at else None, free_fn=free_fn, need_mib=a.need_mib,
                      fake=a.fake, retry_failed=a.retry_failed)
        results = []
        for d in a.domains:
            if a.action == "status":
                results.append({"domain": d, "files": sorted(str(p.relative_to(a.out_dir)) for p in (a.out_dir / d).rglob("*.json"))
                                if (a.out_dir / d).is_dir() else []})
            else:
                fn = {"plan": sweep.plan, "grid": sweep.grid, "select": sweep.select, "replicate": sweep.replicate,
                      "heldout": sweep.heldout, "run-all": sweep.run_all}[a.action]
                results.append(fn(d))
        print(json.dumps(results, indent=2, sort_keys=True, default=str))
        return 0
    except Deferred as exc:
        print(f"DEFERRED (resumable): {exc}", file=sys.stderr)
        return EX_TEMPFAIL
    except Refused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
