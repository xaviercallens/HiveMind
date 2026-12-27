"""E17-R / JEPA-X3R, phase X3R-1: trainer and scorer of docs/E_JEPAX3_X3R_SURFACE_HARD_PREREGISTRATION.md (arms A' and C').

Encoder, loss, optimiser, schedule and the X3-2 retrieval protocol are imported unchanged from scripts/jepax3_x32_trainer.py; the
surface-hard definitions are imported unchanged from scripts/jepax3_x3r0_surface_hard.py. New here: the A'/C' sampler, the surface-hard
checkpoint selection and test scoring, the step-0 encoder, the baselines B1-B5 on test, the gates of section 5, and running in parts.
Choices the plan leaves open: docs/E_JEPAX3_X3R_TRAINER_CHOICES.md. In file names arm A' is "A", arm C' is "C", step-0 encoders "U".

One call = one part = one GPU lease of at most 40 minutes. A part does whole (arm, seed) runs in the order A1 C1 A2 C2 A3 C3; when all six
are done: validation once -> freeze -> test once -> gates -> verdict. Call again with the same arguments while the exit code is 10.
Exit codes: 0 verdict written (or --check-only passed), 2 NOT_RUN, 3 aborted (resumable, not a verdict), 10 part done, call again.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import importlib.util
import json
import math
import os
import signal
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jepax3_x3r0_surface_hard as sh
import jepax3_x32_trainer as x32
from jepax3_x32_trainer import Abort, sha256_file, write_json

REPO = Path(__file__).resolve().parents[1]
SCHEMA = "hivemind.e17r.x3r_1.receipt.v1"
X3R0_SCHEMA = "hivemind.e17r.x3r_0.v8.v1"
PLAN = "docs/E_JEPAX3_X3R_SURFACE_HARD_PREREGISTRATION.md"
PLAN_SHA256 = "e707f974ac9cc604b8d5bbfb44bc89f247390680c435640876f18ea6ece388aa"  # frozen text; an amendment must change this line
CODE = ("jepax3_x3r_trainer.py", "jepax3_x32_trainer.py", "jepax3_x3r0_surface_hard.py", "jepax3_g0pp.py")

# --- section 5, fixed
G1_MIN, G2_MIN, G3_RATIO, FLOOR = 0.01, 0.0, 0.4, 0.03  # G1': >= 0.01; G2': > 0; both also need a 95 % CI lower bound > 0
ARMS, SEEDS = ("A", "C"), x32.SEEDS
ORDER = tuple((arm, seed) for seed in SEEDS for arm in ARMS)  # interleaved: A1 C1 A2 C2 A3 C3
RUNS = tuple(f"{a}{s}" for a, s in ORDER)
G2_BASELINES = ("B1_tfidf_char_3_5", "B2_gate_multiset_canonical", "B2_gate_multiset_literal", "B4_structural_counts",
                "B5_interaction_multiset")  # B3 is excluded (section 5)
STREAM = 44  # sampler stream id: one stream per (seed, step), shared by both arms
REAL = replace(x32.REAL, n_runs=len(RUNS), vram_check_every=5)  # everything else as X3-2

# --- running in parts
LEASE_MAX_S, LEASE_MARGIN_S = 2400, 60  # a part never holds the lease longer than 40 minutes
SCORE_S = 540  # time that must be left to start validation + test in a part (X3-2 needed about 6 minutes for 9 encoders)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")  # noqa: UP017 (X3R-0 runs on Python 3.10)


def digest(obj: dict, key: str) -> str:
    """SHA-256 of the canonical JSON of obj without `key`."""
    body = {k: v for k, v in obj.items() if k != key}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def git_state() -> dict:
    def git(*a):
        return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True, check=False).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "tracked_files_modified": bool(git("status", "--porcelain", "--untracked-files=no"))}


# =========================================================================== data
@dataclass
class Split:
    views: list[dict]
    ids: list[np.ndarray]


def keep_rules(views: list[dict], raw: list[list[int]], collision_families: list[str]) -> list[dict]:
    """A3 as in X3-2 (line numbers of views.jsonl kept), then the A4 rule: a colliding family instance is dropped from TEST."""
    kept, _ = x32.filter_views(views, [len(t) for t in raw])
    kept = [v for v in kept if not (v["split"] == "test" and v["family"] in collision_families)]
    for v in kept:
        v["raw"], v["tokens"] = raw[v["line"]], len(raw[v["line"]])
    return kept


def split_counts(kept: list[dict]) -> dict:
    return {s: {"renderings_after": sum(v["split"] == s for v in kept),
                "classes_after": len({v["class_id"] for v in kept if v["split"] == s})} for s in ("train", "val", "test")}


def local_pairs(lines: dict[str, list[int]], views: list[dict]) -> dict[str, tuple[int, int]]:
    """class -> two views.jsonl line numbers (X3R-0 receipt) to class -> positions in `views`."""
    pos = {v["line"]: i for i, v in enumerate(views)}
    out = {c: (pos[i], pos[j]) for c, (i, j) in lines.items()}
    if any(views[k]["class_id"] != c for c, ij in out.items() for k in ij):
        raise Abort("designated pair list does not belong to these views")
    return out


# =========================================================================== arms A' and C' (section 4)
class TrainPairs:
    """Surface-hard pairs of the train split, and the C' candidates of a pair. X3R-0 (supply) and the sampler use the same code."""

    def __init__(self, views: list[dict]):
        if any(v["split"] != "train" for v in views):
            raise x32.LeakError("the pair samplers take train renderings only")
        self.gm = sh.vectorise([sh.canonical_multiset(v["lang"], v["text"]) for v in views])
        self.log_tokens = np.log([v["tokens"] for v in views])
        self.cls = np.unique([v["class_id"] for v in views], return_inverse=True)[1]
        self.key = [(v["n"], v["prov"], v["lang"]) for v in views]
        groups, by_class = defaultdict(list), defaultdict(list)
        for i, k in enumerate(self.key):
            groups[k].append(i)
            by_class[self.cls[i]].append(i)
        self.groups = {k: np.asarray(g) for k, g in groups.items()}
        self.partners: dict[int, np.ndarray] = {}
        for ii in map(np.asarray, by_class.values()):
            hard = self.gm[ii] @ self.gm[ii].T <= sh.POS_COS_MAX + sh.TIE_TOL
            np.fill_diagonal(hard, False)
            self.partners |= {int(i): ii[row] for i, row in zip(ii, hard) if row.any()}
        self.anchors = sorted(self.partners)

    def cprime(self, a: int, b: int) -> np.ndarray:
        """Train renderings of another class with b's (n, provenance, language), cos(a, b') <= 0.5 and a length within 1.25 x of b."""
        g = self.groups[self.key[b]]
        ok = ((self.cls[g] != self.cls[a]) & (self.gm[g] @ self.gm[a] <= sh.POS_COS_MAX + sh.TIE_TOL)
              & (np.abs(self.log_tokens[g] - self.log_tokens[b]) <= sh.CPRIME_LEN_TOL))
        return g[ok]

    def supply(self) -> dict:
        """Over every ordered (anchor, partner) draw of A': how many have no C' candidate and are redrawn in both arms."""
        n = {a: np.asarray([len(self.cprime(a, b)) for b in self.partners[a]]) for a in self.anchors}
        every = np.concatenate(list(n.values()))
        return {"anchors": len(self.anchors), "ordered_pairs": len(every), "excluded_ordered_pairs": int((every == 0).sum()),
                "anchors_without_any_valid_pair": sum(not x.any() for x in n.values()),
                "redraw_probability": float(np.mean([(x == 0).mean() for x in n.values()])),
                "candidates_median": float(np.median(every)), "candidates_p10": float(np.quantile(every, 0.1))}


class Sampler:
    """The batch of a step depends only on (seed, step): both arms get the same (anchor, true partner) draws, in the same slots."""

    def __init__(self, arm: str, pairs: TrainPairs, ids: list[np.ndarray], seed: int, pairs_per_batch: int):
        self.arm, self.pairs, self.ids, self.seed, self.p = arm, pairs, ids, seed, pairs_per_batch

    def triples(self, step: int) -> list[tuple[int, int, int]]:
        """(a, b, b'): a draw without a C' candidate is redrawn here, so it is redrawn in A' and in C'."""
        rng, out = np.random.default_rng([self.seed, STREAM, step]), []
        for _ in range(1000 * self.p):
            a = self.pairs.anchors[rng.integers(len(self.pairs.anchors))]
            partners = self.pairs.partners[a]
            b = int(partners[rng.integers(len(partners))])
            cand = self.pairs.cprime(a, b)
            if len(cand):
                out.append((a, b, int(cand[rng.integers(len(cand))])))
                if len(out) == self.p:
                    return out
        raise Abort("almost no train pair has a C' candidate")

    def batch(self, step: int) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
        t, second = self.triples(step), {"A": 1, "C": 2}[self.arm]
        return [self.ids[x[0]] for x in t], [self.ids[x[second]] for x in t], np.ones(self.p, dtype=np.float32)


# =========================================================================== surface-hard scores (sections 2.1 and 3)
def surface_ref(train_views: list[dict]) -> dict:
    """Train-split statistics used by B3 (length quartiles) and B4 (z-scores)."""
    z = np.asarray([_struct(v) for v in train_views], dtype=float)
    return {"edges": [float(x) for x in np.percentile([v["tokens"] for v in train_views], [25, 50, 75])],
            "mean": z.mean(axis=0), "sd": np.maximum(z.std(axis=0), 1e-9)}


def _struct(v: dict) -> list[float]:
    return sh.struct_vector(v["n"], sh.gate_ops(v["lang"], v["text"]), v["depth"], v["tokens"])


def surface_baselines(views: list[dict], pairs: dict[str, tuple[int, int]], ref: dict) -> dict:
    """B1-B5 of scripts/jepax3_x3r0_surface_hard.py::baselines_on, but keeping the per-class R@1 that G2' needs.
    X3R-0 checks that this function reproduces the six registered validation values."""
    def cos(counters):
        x = sh.vectorise(counters)
        return x @ x.T
    n = sh.nuisance_vectors(views, ref["edges"])
    sims = {
        "B1_tfidf_char_3_5": sh.tfidf_cosine([v["text"] for v in views]),
        "B2_gate_multiset_canonical": cos([sh.canonical_multiset(v["lang"], v["text"]) for v in views]),
        "B2_gate_multiset_literal": cos([sh.literal_multiset(v["lang"], v["text"]) for v in views]),
        "B3_nuisance_only": n @ n.T,
        "B4_structural_counts": sh.neg_euclid((np.asarray([_struct(v) for v in views], dtype=float) - ref["mean"]) / ref["sd"]),
        "B5_interaction_multiset": cos([sh.interaction_multiset(v["n"], sh.gate_ops(v["lang"], v["text"])) for v in views])}
    classes = [v["class_id"] for v in views]
    return {k: sh.surface_hard_retrieval(s, classes, pairs) for k, s in sims.items()}


def embedding_scores(emb: np.ndarray, views: list[dict], pairs: dict[str, tuple[int, int]]) -> dict:
    """surface_hard_retrieval on the cosine similarity of the embeddings, plus R@5 with the same gallery and tie rule."""
    if not np.isfinite(emb).all():
        raise Abort("non-finite embeddings")
    e = x32._unit(emb.astype(np.float64))
    sim, lab = e @ e.T, np.unique([v["class_id"] for v in views], return_inverse=True)[1]
    out, r5 = sh.surface_hard_retrieval(sim, [v["class_id"] for v in views], pairs), []
    for i, j in pairs.values():
        for q, p in ((i, j), (j, i)):
            other = sim[q][lab != lab[q]]
            above, tied = (other > sim[q, p] + sh.TIE_TOL).sum(), 1 + (np.abs(other - sim[q, p]) <= sh.TIE_TOL).sum()
            r5.append(min(max(5 - above, 0), tied) / tied)
    return out | {"r5": float(np.mean(r5))}


# =========================================================================== gates and verdict (section 5)
def gates(diff_c: dict, diff_surface: dict, best: str, r1: dict[str, float], per_seed: dict[str, dict[int, float]],
          rank: dict[str, float]) -> dict:
    signs = {str(s): per_seed["A"][s] - per_seed["C"][s] for s in SEEDS}
    return {
        "G1": {"pass": diff_c["mean"] >= G1_MIN and diff_c["ci95"][0] > 0, "A_minus_C": diff_c, "min": G1_MIN},
        "G2": {"pass": diff_surface["mean"] > G2_MIN and diff_surface["ci95"][0] > 0, "A_minus_best_surface": diff_surface, "best": best},
        "G3": {"pass": rank["A"] >= G3_RATIO * rank["C"], "rankme_A": rank["A"], "rankme_C": rank["C"], "ratio_min": G3_RATIO},
        "G4": {"pass": all(d > 0 for d in signs.values()), "per_seed_A_minus_C": signs},
        "floor": {"pass": max(r1["A"], r1["C"]) >= FLOOR, "max_r1": max(r1["A"], r1["C"]), "min": FLOOR},
    }


def verdict(preconditions_ok: bool, g: dict | None) -> str:
    """The verdict table of section 5, read from the top: the first line that applies decides."""
    if not preconditions_ok or g is None:
        return "NOT_RUN"
    if not g["G2"]["pass"]:
        return "NOT_MET"            # whatever the floor
    if not g["floor"]["pass"]:
        return "INCONCLUSIVE"       # A' - C' is reported but not read
    if not g["G1"]["pass"]:
        return "NOT_MET"
    if not (g["G3"]["pass"] and g["G4"]["pass"]):
        return "INCONCLUSIVE"
    return "MET"


# =========================================================================== preconditions (section 7)
def check_x3_0(folder: Path) -> dict:
    """Only the complete X3-0 receipt counts: schema, verdict, not partial, seeds exactly 1 to 5."""
    for p in sorted(folder.glob(x32.X3_0_GLOB)):
        with contextlib.suppress(json.JSONDecodeError, OSError, AttributeError, TypeError):
            d = json.loads(p.read_text())
            if (d.get("schema") == "hivemind.jepa_x.rescore.v1" and d.get("verdict") == "BASELINE_RECORDED" and not d.get("partial")
                    and [s.get("seed") for s in d.get("per_seed", [])] == [1, 2, 3, 4, 5]):
                return {"pass": True, "receipt": p.name, "sha256": sha256_file(p)}
    return {"pass": False, "reason": "no complete X3-0 baseline receipt"}


def check_x3r0(path: Path, views: Path, tokenizer: Path) -> dict:
    """X3R-0 receipt: intact, G0''' pass, train/val unchanged, registered values reproduced, bound to these data and tokenizer."""
    if not path.exists():
        return {"pass": False, "reason": f"missing {path.name}"}
    r = json.loads(path.read_text())
    n = {s: len(r.get("designated_pairs", {}).get(s, {})) for s in ("val", "test")}
    checks = {"schema": r.get("schema") == X3R0_SCHEMA, "seal": r.get("receipt_sha256") == digest(r, "receipt_sha256"),
              "g0ppp_pass": r.get("verdict") == "G0PPP_PASS" and r.get("g0_triple_prime", {}).get("condition", {}).get("pass") is True,
              "train_val_unchanged": r.get("identity", {}).get("pass") is True,
              "registered_values_reproduced": r.get("reproduces_registered", {}).get("pass") is True,
              "views": r.get("views_sha256") == sha256_file(views), "tokenizer": r.get("tokenizer_sha256") == sha256_file(tokenizer),
              "plan": r.get("plan_sha256") == PLAN_SHA256, "enough_classes": min(n.values()) >= sh.MIN_EVAL_CLASSES}
    return {"pass": all(checks.values()), "receipt": path.name, "sha256": sha256_file(path), "checks": checks, "eval_classes": n}


# =========================================================================== lease, VRAM and time guards
@contextlib.contextmanager
def gpu_lease(helper: Path, wait_s: float, free_memory=lambda: None):
    """The shared T4 lease, taken once for at most LEASE_MAX_S (never renewed) and always released, after giving the memory back."""
    spec = importlib.util.spec_from_file_location("gpu_lease", helper)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    holder = f"hivemind-e17r-x3r-{os.getpid()}"  # per process: the helper treats equal names as one holder
    if not mod.wait_and_acquire(holder, "E17-R X3R-1, one part", LEASE_MAX_S, timeout_s=wait_s, pid=os.getpid()):
        raise Abort("GPU lease not acquired in time")
    try:
        yield lambda: mod.status().get("holder") == holder
    finally:
        try:
            free_memory()
        finally:
            mod.release(holder)


class Guard:
    """Called every few steps and before every encoding: stops this process on low VRAM, a lost lease or the end of the part."""

    def __init__(self, device, holds_lease, deadline: float):
        self.device, self.holds_lease, self.deadline, self.min_free_mib = device, holds_lease, deadline, None

    def __call__(self) -> None:
        if self.device.type == "cuda":
            free = x32.vram_guard(self.device)["free_mib"]  # Abort below 4,300 MiB
            self.min_free_mib = free if self.min_free_mib is None else min(free, self.min_free_mib)
            if not self.holds_lease():
                raise Abort("GPU lease lost")
        if time.time() > self.deadline:
            raise Abort("end of this part's time; call again to resume from the last checkpoint")

    def fits(self, seconds: float) -> bool:
        return time.time() + seconds <= self.deadline


# =========================================================================== training (x32.train_run with the X3R sampler)
def train_run(arm: str, seed: int, sampler: Sampler, vocab_size: int, cfg, steps: int, run_dir: Path, device, guard, log) -> dict:
    """Resumable: full checkpoint every cfg.save_every steps; candidates saved as weights only."""
    import torch
    done, ck = run_dir / "done.json", run_dir / "last.pt"
    if done.exists():
        return json.loads(done.read_text())
    run_dir.mkdir(parents=True, exist_ok=True)
    model = x32.build_model(seed, cfg, vocab_size)
    init_hash = x32.state_hash(model)
    model.to(device)
    opt, sched = x32.make_optimizer(model, steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start, acc = 0, {"tokens": 0, "wall_s": 0.0, "nonfinite_steps": 0, "resumed_at": []}
    if ck.exists():
        st = torch.load(ck, map_location="cpu", weights_only=False)
        if st["steps"] != steps or st["init_hash"] != init_hash:
            raise Abort(f"{run_dir.name}: checkpoint was made for another step count or init")
        for obj, k in ((model, "model"), (opt, "opt"), (sched, "sched"), (scaler, "scaler")):
            obj.load_state_dict(st[k])
        x32._set_rng_state(st["rng"], device)
        start, acc = st["step"], st["acc"]
        acc["resumed_at"].append(start)
    cands, clock = set(x32.candidate_steps(steps)), {"t": time.time()}

    def on_step(s, last, ntok):
        t = time.time()
        acc["wall_s"], clock["t"] = acc["wall_s"] + t - clock["t"], t
        acc["tokens"] += ntok
        acc["nonfinite_steps"] += not math.isfinite(last["loss"])
        if s % cfg.vram_check_every == 0:
            guard()
        if s in cands:
            torch.save(model.state_dict(), run_dir / f"cand_{s:05d}.pt")
        if s % cfg.save_every == 0 or s == steps:
            tmp = run_dir / "last.pt.tmp"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                        "rng": x32._rng_state(device), "step": s, "steps": steps, "init_hash": init_hash, "acc": acc}, tmp)
            tmp.replace(ck)
            log(f"[{arm}{seed}] step {s}/{steps} loss {last['loss']:.4f} pred {last['pred']:.4f} sigreg {last['sigreg']:.3f}")

    res = x32.train_steps(model, opt, sched, scaler, sampler, device, start, steps, steps, seed, on_step)
    out = {"arm": arm, "seed": seed, "steps": steps, "init_hash": init_hash, "candidates": sorted(cands), **acc,
           "final": {k: res.get(k) for k in ("loss", "pred", "sigreg")}}
    write_json(done, out)
    return out


# =========================================================================== the sealed test split
class SealedTest:
    """The only way to the test split is open(): it needs the frozen validation selection of all six runs, unchanged checkpoint files,
    and a claim that no other selection has made."""

    def __init__(self, split: Split, pairs: dict[str, tuple[int, int]], out: Path):
        self._split, self._pairs, self._out, self.n = split, pairs, out, len(split.views)

    def open(self) -> tuple[Split, dict[str, tuple[int, int]], dict]:
        path = self._out / "val_selection.json"
        if not path.exists():
            raise Abort("test is sealed until the checkpoints are selected on validation and frozen")
        val = json.loads(path.read_text())
        if val["freeze_sha256"] != digest(val, "freeze_sha256") or set(val["selection"]) != set(RUNS):
            raise Abort("the frozen selection was changed or is incomplete")
        for key, s in val["selection"].items():
            if sha256_file(self._out / key / s["file"]) != s["sha256"]:
                raise Abort(f"{key}/{s['file']} changed after the freeze")
        claim = self._out / "test_claim.json"
        try:
            with claim.open("x") as f:
                json.dump({"freeze_sha256": val["freeze_sha256"], "claimed": now()}, f)
        except FileExistsError:
            if json.loads(claim.read_text())["freeze_sha256"] != val["freeze_sha256"]:
                raise Abort("test was already claimed by another frozen selection; it is not scored again") from None
        return self._split, self._pairs, val


def score_once(path: Path, freeze: str, compute) -> dict:
    """Each test item is computed once and saved before anything is shown; later calls read the file."""
    if path.exists():
        r = json.loads(path.read_text())
        if r["freeze_sha256"] != freeze:
            raise Abort(f"{path.name} was scored under another freeze")
        return r
    write_json(path, compute() | {"freeze_sha256": freeze, "scored": now()})
    return json.loads(path.read_text())


# =========================================================================== orchestration
class Run:
    def __init__(self, args, cfg=REAL, fake: bool = False):
        self.a, self.cfg, self.fake, self.out = args, cfg, fake, Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.receipt = {"schema": SCHEMA, "mode": "FAKE: synthetic data on CPU, not a result" if fake else "real", "config": asdict(cfg),
                        "constants": {"G1_MIN": G1_MIN, "G2_MIN": G2_MIN, "G3_RATIO": G3_RATIO, "FLOOR": FLOOR, "ORDER": RUNS,
                                      "SIGREG_LAMBDA": x32.SIGREG_LAMBDA, "LR": x32.LR, "BOOTSTRAP_SEED": x32.BOOTSTRAP_SEED}}

    def log(self, msg: str) -> None:
        line = f"{now()} {msg}"
        print(line, flush=True)
        with (self.out / "log.txt").open("a") as f:
            f.write(line + "\n")

    def finish(self, verdict_: str, reason: str | None = None) -> str:
        """MET / NOT_MET / INCONCLUSIVE go to the receipt (and to --receipt in real mode); every other end goes to status.json only."""
        final = verdict_ in ("MET", "NOT_MET", "INCONCLUSIVE")
        r = self.receipt | {"verdict": ("FAKE_" if self.fake else "") + verdict_, "reason": reason, "finished": now()} | git_state()
        r = json.loads(json.dumps(r))
        r["receipt_sha256"] = digest(r, "receipt_sha256")
        write_json(self.out / ("receipt.json" if final else "status.json"), r)
        if final and self.a.receipt and not self.fake:
            write_json(Path(self.a.receipt), r)
        self.log(f"{r['verdict']}" + (f": {reason}" if reason else ""))
        return verdict_

    # ------------------------------------------------------------------ before the lease: no GPU
    def preconditions(self) -> str | None:
        """Section 7. Returns the reason for NOT_RUN, or None."""
        views, tok = Path(self.a.data) / "views.jsonl", Path(self.a.tokenizer)
        pre = {"plan": {"pass": sha256_file(REPO / PLAN) == PLAN_SHA256, "sha256": sha256_file(REPO / PLAN)},
               "x3_0": check_x3_0(REPO / "artifacts" / "experiments"), "x3r_0": check_x3r0(Path(self.a.x3r0_receipt), views, tok)}
        self.receipt |= {"preconditions": pre, "inputs_sha256": {"plan": pre["plan"]["sha256"], "x3r_0_receipt": pre["x3r_0"].get("sha256"),
                         "x3_0_receipt": pre["x3_0"].get("sha256"), "views": sha256_file(views), "tokenizer": sha256_file(tok)}}
        bad = [k for k, v in pre.items() if not v["pass"]]
        return f"precondition failed: {', '.join(bad)}" if bad else None

    def load(self, tokenize) -> None:
        x3r0 = json.loads(Path(self.a.x3r0_receipt).read_text())
        views = x32.read_jsonl(Path(self.a.data) / "views.jsonl")
        kept = keep_rules(views, tokenize([v["text"] for v in views]), x3r0["core_collisions"]["test_families_dropped"])
        if split_counts(kept) != x3r0["splits"]:
            raise Abort("the A3/A4 filter does not reproduce the X3R-0 split counts")
        x32.check_splits(kept)
        vocab = x32.build_vocab(kept)
        self.vocab_size = len(vocab) + 3
        s = {name: Split(vs, [np.asarray([vocab.get(t, x32.UNK) for t in v["raw"]], dtype=np.int64) for v in vs])
             for name in ("train", "val", "test") for vs in [[v for v in kept if v["split"] == name]]}
        self.train, self.val = s["train"], s["val"]
        self.val_pairs = local_pairs(x3r0["designated_pairs"]["val"], self.val.views)
        self.test = SealedTest(s["test"], local_pairs(x3r0["designated_pairs"]["test"], s["test"].views), self.out)
        self.pairs = TrainPairs(self.train.views)
        self.receipt["data"] = {"splits": split_counts(kept), "vocab_size": self.vocab_size, "arm_supply": x3r0["arm_supply_train"]}

    def bind_manifest(self) -> None:
        """Every part must run with the same inputs, configuration and code as the first one."""
        m = {"inputs": self.receipt["inputs_sha256"], "config": self.receipt["config"], "constants": self.receipt["constants"],
             "code_sha256": {c: sha256_file(REPO / "scripts" / c) for c in CODE}, "mode": self.receipt["mode"]}
        m = json.loads(json.dumps(m))
        path = self.out / "manifest.json"
        if path.exists() and json.loads(path.read_text()) != m:
            raise Abort("inputs, configuration or code changed since the first part")
        write_json(path, m)
        self.receipt["code_sha256"], self.receipt["manifest_sha256"] = m["code_sha256"], sha256_file(path)

    # ------------------------------------------------------------------ under the lease
    def sampler(self, arm: str, seed: int) -> Sampler:
        return Sampler(arm, self.pairs, self.train.ids, seed, self.cfg.pairs_per_batch)

    def probe(self, device, guard) -> dict:
        """A2 rule for 6 runs: 50 steps of arm A' seed 1 (not scored, nothing kept), measured once in the first part."""
        import torch
        path, cfg = self.out / "probe.json", self.cfg
        if path.exists():
            return json.loads(path.read_text())
        model = x32.build_model(1, cfg, self.vocab_size).to(device)
        opt, sched = x32.make_optimizer(model, cfg.steps_nominal)
        t0 = time.time()
        x32.train_steps(model, opt, sched, torch.amp.GradScaler("cuda", enabled=device.type == "cuda"), self.sampler("A", 1), device,
                        0, cfg.probe_steps, cfg.steps_nominal, 1, on_step=lambda *_: guard())
        per_step = (time.time() - t0) / cfg.probe_steps  # train_steps reads the loss every step, so the GPU is synchronised
        sample = self.val.ids[:4 * cfg.eval_batch]
        guard()
        t0 = time.time()
        x32.encode(model, sample, device, cfg.eval_batch)
        per_seq = (time.time() - t0) / len(sample)
        # per run: 4 candidates on val, then test + the H3 train subset for 6 trained and 3 step-0 encoders
        n_eval = 4 * len(self.val.ids) + 1.5 * (self.test.n + 2 * cfg.h3_train_circuits)
        steps, table = x32.choose_steps(per_step, n_eval * per_seq, cfg)
        write_json(path, {"sec_per_step": per_step, "encode_sec_per_seq": per_seq, "chosen_steps": steps, "projection": table,
                          "budget_s": cfg.budget_s, "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                          "recorded": now()})
        return json.loads(path.read_text())

    def validate(self, device, guard) -> None:
        """Validation, once, after all six runs: surface-hard R@1 of every candidate; best wins, ties go to the later step. Then freeze."""
        import torch
        path = self.out / "val_selection.json"
        if path.exists():
            return
        sel, init = {}, {}
        for arm, seed in ORDER:
            key = f"{arm}{seed}"
            info = json.loads((self.out / key / "done.json").read_text())
            init[key] = info["init_hash"]
            model, scores = x32.build_model(seed, self.cfg, self.vocab_size).to(device), {}
            for s in info["candidates"]:
                guard()
                model.load_state_dict(torch.load(self.out / key / f"cand_{s:05d}.pt", map_location=device))
                emb = x32.encode(model, self.val.ids, device, self.cfg.eval_batch)
                scores[s] = embedding_scores(emb, self.val.views, self.val_pairs)["r1"]
            best = max(scores, key=lambda s: (scores[s], s))
            f = f"cand_{best:05d}.pt"
            sel[key] = {"val_r1": {str(k): v for k, v in scores.items()}, "step": best, "file": f, "sha256": sha256_file(self.out / key / f)}
            self.log(f"[val] {key}: {scores} -> step {best}")
        if any(init[f"A{s}"] != init[f"C{s}"] for s in SEEDS):
            raise Abort("the arms of one seed did not start from the same initialisation")
        val = {"selection": sel, "init_hashes": init, "manifest_sha256": self.receipt["manifest_sha256"], "scored": now()}
        write_json(path, val | {"freeze_sha256": digest(val, "freeze_sha256")})

    def score_test(self, device, guard) -> None:
        """Test, once: six frozen encoders, three step-0 encoders, then the surface baselines."""
        import torch
        test, pairs, val = self.test.open()
        n_train, freeze = len(self.train.views), val["freeze_sha256"]
        data = x32.Data(self.train.views + test.views, self.train.ids + test.ids,  # for the X3-2 protocol, H3, probes and RankMe
                        {"train": np.arange(n_train), "test": n_train + np.arange(len(test.views))}, None, self.vocab_size, {})

        def encoder(seed: int, key: str | None) -> dict:
            guard()
            model = x32.build_model(seed, self.cfg, self.vocab_size)
            if x32.state_hash(model) != val["init_hashes"][f"A{seed}"]:
                raise Abort(f"seed {seed}: the step-0 encoder is not the one the runs started from")
            if key:
                model.load_state_dict(torch.load(self.out / key / val["selection"][key]["file"], map_location="cpu"))
            model.to(device)
            emb = x32.encode(model, test.ids, device, self.cfg.eval_batch)
            return {"surface_hard": embedding_scores(emb, test.views, pairs), "secondary": x32.evaluate_test(model, data, self.cfg, device)}

        for arm, seed in ORDER + tuple(("U", s) for s in SEEDS):
            key = f"{arm}{seed}"
            r = score_once(self.out / "test" / f"{key}.json", freeze, lambda seed=seed, k=None if arm == "U" else key: encoder(seed, k))
            self.log(f"[test] {key}: surface-hard R@1 {r['surface_hard']['r1']:.4f} RankMe {r['secondary']['rankme']:.1f}")
        score_once(self.out / "test" / "baselines.json", freeze,
                   lambda: {"baselines": surface_baselines(test.views, pairs, surface_ref(self.train.views))})

    def part(self, device) -> str:
        """One lease. Returns SCORED, PART_DONE (another part is needed) or NOT_RUN (probe below the step floor)."""
        import torch
        not_after = self.a.not_after or math.inf
        rec, guard, cuda = {"started": now(), "runs": []} | git_state(), None, device.type == "cuda"

        def time_for(seconds: float) -> bool:
            if not guard.fits(seconds) and not rec["runs"]:
                raise Abort("not enough time left for one whole run or for the scoring")
            return guard.fits(seconds)
        try:
            wait = min(self.a.lease_wait, not_after - time.time())
            lease = (gpu_lease(Path(self.a.lease), wait, lambda: (gc.collect(), torch.cuda.empty_cache())) if cuda
                     else contextlib.nullcontext(lambda: True))
            with lease as holds_lease:
                guard = Guard(device, holds_lease, min(time.time() + LEASE_MAX_S - LEASE_MARGIN_S, not_after))
                if cuda:
                    rec["vram_at_start"] = x32.cap_allocator(device)
                probe = self.probe(device, guard)
                steps = probe["chosen_steps"]
                if steps is None:
                    return "NOT_RUN"
                for arm, seed in ORDER:
                    key = f"{arm}{seed}"
                    if (self.out / key / "done.json").exists():
                        continue
                    if not time_for(1.05 * steps * probe["sec_per_step"] + 15):  # whole runs only
                        return "PART_DONE"
                    train_run(arm, seed, self.sampler(arm, seed), self.vocab_size, self.cfg, steps, self.out / key, device, guard, self.log)
                    rec["runs"].append(key)
                if not time_for(SCORE_S):
                    return "PART_DONE"
                rec["runs"].append("scoring")
                self.validate(device, guard)
                self.score_test(device, guard)
                return "SCORED"
        except torch.cuda.OutOfMemoryError as e:
            raise Abort("CUDA out of memory under the allocator cap") from e
        finally:
            rec |= {"finished": now(), "ended_by": repr(sys.exc_info()[1]) if sys.exc_info()[1] else "normal end",
                    "min_free_mib": guard and guard.min_free_mib, "device": str(device)}
            if cuda and torch.cuda.is_initialized():
                rec |= {"peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 2**20),
                        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / 2**20)}
            write_json(self.out / f"part_{1 + len(list(self.out.glob('part_*.json'))):02d}.json", rec)

    # ------------------------------------------------------------------ after the lease
    def analyse(self) -> dict:
        """Section 5: per class the mean over seeds, 10,000 paired bootstrap resamples of the test classes, gates."""
        read = {p.stem: json.loads(p.read_text()) for p in sorted((self.out / "test").glob("*.json"))}
        base = read.pop("baselines")["baselines"]
        classes = sorted(base[G2_BASELINES[0]]["per_class_r1"])

        def per_class(arm):
            return np.mean([[read[f"{arm}{s}"]["surface_hard"]["per_class_r1"][c] for c in classes] for s in SEEDS], axis=0)
        best = max(G2_BASELINES, key=lambda k: base[k]["r1"])
        arms = {a: per_class(a) for a in ("A", "C", "U")}
        bs = x32.bootstrap({"A": arms["A"], "B": np.asarray([base[best]["per_class_r1"][c] for c in classes]), "C": arms["C"]},
                           self.cfg.bootstrap)  # "B" is only the slot x32.bootstrap offers for a second paired difference
        r1 = {a: float(v.mean()) for a, v in arms.items()}
        per_seed = {a: {s: read[f"{a}{s}"]["surface_hard"]["r1"] for s in SEEDS} for a in arms}

        def seeds_mean(a, f):
            return float(np.mean([f(read[f"{a}{s}"]) for s in SEEDS]))
        second = {a: {"r5": seeds_mean(a, lambda r: r["surface_hard"]["r5"]), "mrr": seeds_mean(a, lambda r: r["surface_hard"]["mrr"]),
                      "rankme": seeds_mean(a, lambda r: r["secondary"]["rankme"]),
                      "nuisance_probe": {k: seeds_mean(a, lambda r, k=k: r["secondary"]["nuisance_probe"][k]["accuracy"])
                                         for k in ("gate_set", "style")},
                      "x3_2_protocol": {k: seeds_mean(a, lambda r, k=k: x32.macro(r["secondary"]["per_class"], k))
                                        for k in ("r1", "r5", "mrr", "h3_circuit", "h3_class")}} for a in arms}
        g = gates(bs["A_minus_C"], bs["A_minus_B"], best, r1, per_seed, {a: second[a]["rankme"] for a in ("A", "C")})
        return {"test_classes": len(classes), "r1": {"A": bs["arm_A"], "C": bs["arm_C"], "untrained": r1["U"]},
                "per_seed_r1": {a: {str(s): v for s, v in d.items()} for a, d in per_seed.items()},
                "surface_baselines_test": {k: {"r1": v["r1"], "mrr": v["mrr"]} for k, v in base.items()}, "gates": g,
                "secondary_not_gating": second, "A_exceeds_untrained": r1["A"] > r1["U"]}

    def execute(self, tokenize) -> str:
        import torch
        if self.a.receipt and Path(self.a.receipt).exists():
            raise Abort("the result receipt already exists: the test split is scored once")
        reason = self.preconditions()
        if reason:
            return self.finish("NOT_RUN", reason)
        self.load(tokenize)
        if self.a.check_only:
            return self.finish("PRECONDITIONS_OK")
        self.bind_manifest()
        device = torch.device(self.a.device)
        if device.type != "cuda" and not self.fake:
            raise Abort("X3R-1 needs the GPU")
        end = self.part(device)
        if end != "SCORED":
            return self.finish(end, {"PART_DONE": "call again with the same arguments",
                                     "NOT_RUN": "even 1,000 steps exceed the 3.0 h budget (A2)"}[end])
        self.receipt["parts"] = [json.loads(p.read_text()) for p in sorted(self.out.glob("part_*.json"))]
        self.receipt["training"] = {k: json.loads((self.out / k / "done.json").read_text()) for k in RUNS}
        for name in ("probe", "val_selection", "test_claim"):
            self.receipt[name] = json.loads((self.out / f"{name}.json").read_text())
        self.receipt["test_files_sha256"] = {p.name: sha256_file(p) for p in sorted((self.out / "test").glob("*.json"))}
        self.receipt["results"] = res = self.analyse()
        note = None if res["A_exceeds_untrained"] else "R@1(A') does not exceed the untrained encoder"
        return self.finish(verdict(True, res["gates"]), note)


def _utc(text: str) -> float:
    t = datetime.fromisoformat(text)
    if t.tzinfo is None:
        raise argparse.ArgumentTypeError("give a UTC offset, for example 2026-12-27T16:45:00+00:00")
    return t.timestamp()


def _terminated(*_):
    raise Abort("SIGTERM")  # so that the lease is released


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True, help="X3R-0 data folder (views.jsonl with the v8 test split)")
    ap.add_argument("--tokenizer", required=True, help="Qwen2.5-Coder tokenizer.json")
    ap.add_argument("--out", required=True, help="run folder: checkpoints, scores, part records")
    ap.add_argument("--x3r0-receipt", required=True)
    ap.add_argument("--receipt", help="where the final receipt is also written; must not exist yet")
    ap.add_argument("--lease", required=True, help="gpu_lease.py")
    ap.add_argument("--lease-wait", type=float, default=3600, help="seconds to wait for the lease")
    ap.add_argument("--not-after", type=_utc, help="no GPU work after this time, for example 2026-12-27T16:45:00+00:00")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--check-only", action="store_true", help="check every precondition and load the data, then stop; no GPU")
    a = ap.parse_args(argv)
    import torch
    torch.set_num_threads(a.threads)
    signal.signal(signal.SIGTERM, _terminated)
    run = Run(a)
    try:
        v = run.execute(lambda texts: x32.tokenize_qwen(Path(a.tokenizer), texts))
    except Abort as e:
        run.finish("ABORTED", str(e))
        return 3
    return {"NOT_RUN": 2, "PART_DONE": 10}.get(v, 0)


if __name__ == "__main__":
    raise SystemExit(main())
