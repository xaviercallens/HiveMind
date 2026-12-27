"""JEPA-X3, trial X3R-2: a gate-level encoder trained with sibling hard negatives, against the best simple surface method.

Protocol: docs/E_JEPAX3_X3R2_GATE_ENCODER_PREREGISTRATION.md (its text decides; this file implements it). Four steps, each writes one receipt:
  prepare  CPU. Token filter, splits by core variant, designated pairs, surface baselines on VALIDATION, data gate. Test: counts and pairs only.
  select   T4.  The three configurations of the protocol, one seed that is not counted, validation only. Freezes the best one.
  train    T4.  Arms A (same circuit), C (sibling circuit), J (the earlier loss, report only), seeds 1-3. Freezes the weights.
  score    The test split is opened once, for that freeze: arms, untrained encoders and every simple method.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import re
import signal
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jepax3_x3r0_surface_hard as sh
import jepax3_x3r_trainer as tr
import jepax3_x32_trainer as x32

Abort = x32.Abort
SCHEMA = "hivemind.e17r.x3r_2.v1"
PLAN = "docs/E_JEPAX3_X3R2_GATE_ENCODER_PREREGISTRATION.md"
CODE = ("jepax3_x3r2.py", "jepax3_x3r2_data.py", "jepax3_x3r_trainer.py", "jepax3_x32_trainer.py", "jepax3_x3r0_surface_hard.py", "jepax3_g0pp.py")
VARIANTS = {"train": (*range(6), *range(20, 40)), "val": (6, *range(40, 44)), "test": tuple(range(9, 17))}
ARMS, SEEDS, SELECT_SEED = ("A", "C", "J"), (1, 2, 3), 11
CONFIGS = {  # selection grid, in order of size: a tie goes to the first
    "plain": {"dim": 256, "layers": 4, "relabel": False},
    "relabel": {"dim": 256, "layers": 4, "relabel": True},
    "relabel_large": {"dim": 384, "layers": 6, "relabel": True}}
CHECK_EVERY = 500
STEPS, FAMILIES, PER_FAMILY, LR, LR_J, TEMPERATURE, WARMUP, STREAM = 6000, 16, 16, 1e-3, 5e-4, 0.07, 200, 45
MARGIN, SAME_WORLD_MIN = 0.03, 0.01  # owner, 27 December 2026: 3 points above the best simple method
MIN_CLASSES, MIN_FAMILIES = 600, 90
RESAMPLES, BOOT_SEED = 10_000, 20261227
SIMPLE = ("B1_tfidf_char_3_5", "B2_gate_multiset_canonical", "B2_gate_multiset_literal", "B4_structural_counts", "B5_interaction_multiset",
          "B6_interaction_order", "B7_edit_distance")  # B3 (language, n, length) has its own bound


# =========================================================================== circuits as gate tokens
_BINARY = {ast.Add: lambda x, y: x + y, ast.Sub: lambda x, y: x - y, ast.Mult: lambda x, y: x * y, ast.Div: lambda x, y: x / y}


def _value(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id == "pi":
        return math.pi
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return -_value(node.operand) if isinstance(node.op, ast.USub) else _value(node.operand)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        return _BINARY[type(node.op)](_value(node.left), _value(node.right))
    raise Abort("unexpected angle")


def angle(text: str) -> float:
    """A number, `pi`, and + - * / on them. Nothing else is evaluated."""
    s = text.strip().replace("math.pi", "pi").replace("np.pi", "pi")
    try:
        return _value(ast.parse(s, mode="eval").body)
    except (SyntaxError, ZeroDivisionError, RecursionError) as error:
        raise Abort(f"unexpected angle {text!r}") from error


def gates_with_angles(lang: str, text: str) -> list[tuple[str, list[float], tuple[int, ...]]]:
    """(canonical name, angles, qubits) of every gate. Names and qubits must equal those of the parser of the surface baselines."""
    out = []
    for part in (text.split(";") if lang == "qasm" else text.splitlines()):
        m = re.match(r"^\s*([a-z]\w*)\s*(?:\((.*)\))?\s+\w+\[" if lang == "qasm" else r"^\s*[A-Za-z_]\w*\.(\w+)\((.*)\)\s*$", part)
        if not m or m.group(1) in ("qreg", "creg", "include"):
            continue
        name = sh.CANON.get(m.group(1), m.group(1))
        args = m.group(2).split(",") if m.group(2) else []
        if lang == "qasm":
            qubits = tuple(int(x) for x in re.findall(r"\[(\d+)\]", part))
        else:
            k = 3 if name in sh.THREE_Q else 2 if name in sh.TWO_Q else 1
            args, qubits = args[:-k], tuple(int(x) for x in args[-k:])
        out.append((name, [angle(a) for a in args], qubits))
    if [(g, q) for g, _, q in out] != sh.gate_ops(lang, text):
        raise Abort("the two circuit parsers disagree")
    return out


class Codec:
    """One row per gate: type, up to 3 qubits, sin and cos of up to 3 angles. Row 0 holds n. No text, language or provenance is given to the encoder."""

    def __init__(self, names: list[str], longest: int):
        self.names, self.longest = list(names), longest
        self.index = {g: i + 1 for i, g in enumerate(self.names)}

    @classmethod
    def fit(cls, train: list[dict], everything: list[dict]) -> Codec:
        names = sorted({g[0] for v in train for g in v["gates"]})
        if {g[0] for v in everything for g in v["gates"]} - set(names):
            raise Abort("a gate type is missing from the train split")
        return cls(names, 1 + max(len(v["gates"]) for v in everything))

    def encode(self, views: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        """(discrete [views, length, 4], angles [views, length, 6]); type 0 is padding."""
        d, a = np.zeros((len(views), self.longest, 4), np.int64), np.zeros((len(views), self.longest, 6), np.float32)
        for r, v in enumerate(views):
            d[r, 0, 0] = len(self.names) + 1
            d[r, 0, 1] = 5 + v["n"]  # 0 none, 1..5 qubits, 7..10 the size
            for t, (g, angles, qubits) in enumerate(v["gates"], 1):
                d[r, t, 0] = self.index[g]
                d[r, t, 1:1 + len(qubits)] = np.asarray(qubits) + 1
                for j, x in enumerate(angles):
                    a[r, t, 2 * j:2 * j + 2] = math.sin(x), math.cos(x)
        return d, a


def relabelling(rng: np.random.Generator, n: int) -> np.ndarray:
    """Lookup table that renames the qubits 1..n and leaves every other code unchanged."""
    table = np.arange(11)
    table[1:n + 1] = 1 + rng.permutation(n)
    return table


# =========================================================================== data
def variant(v: dict) -> int:
    return int(v["family"].rsplit("-v", 1)[1])


def keep(views: list[dict], lengths: list[int], colliding: list[str]) -> list[dict]:
    """At most 512 tokens, then at least two renderings per class (rules of the earlier trials); an evaluated family with a train core is dropped."""
    where = {x: s for s, xs in VARIANTS.items() for x in xs}
    out = [dict(v, tokens=n, split=where[variant(v)]) for v, n in zip(views, lengths, strict=True) if n <= sh.MAX_TOKENS]
    count = Counter(v["class_id"] for v in out)
    return [v for v in out if count[v["class_id"]] >= 2 and not (v["split"] != "train" and v["family"] in colliding)]


def blocks(views: list[dict]) -> dict[int, list[int]]:
    """One gallery per core variant, so that every query meets about as many candidates as in the earlier trials."""
    out = defaultdict(list)
    for i, v in enumerate(views):
        out[variant(v)].append(i)
    return dict(sorted(out.items()))


def designated(views: list[dict]) -> dict[int, dict[str, tuple[int, int]]]:
    """Per variant: class -> positions, inside the block, of its designated surface-hard pair."""
    out = {}
    for x, ii in blocks(views).items():
        block = [views[i] for i in ii]
        gm = sh.vectorise([sh.canonical_multiset(v["lang"], v["text"]) for v in block])
        out[x] = sh.designated_pairs(block, gm, list(range(len(block))))
    return out


# =========================================================================== the simple methods
def merged_order(v: dict) -> tuple:
    """Which qubits interact, in circuit order; immediate repetitions count once."""
    s = [tuple(sorted(q)) for _, _, q in v["gates"] if len(q) >= 2]
    return tuple(x for i, x in enumerate(s) if not i or s[i - 1] != x)


def edit_distance(a: tuple, b: tuple) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + (x != y)))
        row = new
    return row[-1]


def simple_methods(block: list[dict], pairs: dict[str, tuple[int, int]], ref: dict) -> dict[str, dict]:
    """B1-B5 as registered in December, B6 = counts of the merged interaction order, B7 = its edit distance (0 if n differs)."""
    out = tr.surface_baselines(block, pairs, ref)
    order, classes = [merged_order(v) for v in block], [v["class_id"] for v in block]
    x = sh.vectorise([Counter(o) for o in order])
    out["B6_interaction_order"] = sh.surface_hard_retrieval(x @ x.T, classes, pairs)
    sim, seen = np.full((len(block), len(block)), -1.0), {}
    for q in {i for ij in pairs.values() for i in ij}:
        for m, v in enumerate(block):
            if v["n"] == block[q]["n"]:
                key = (order[q], order[m])
                if key not in seen:
                    seen[key] = 1 - edit_distance(*key) / max(1, *map(len, key))
                sim[q, m] = seen[key]
    out["B7_edit_distance"] = sh.surface_hard_retrieval(sim, classes, pairs)
    return out


def over_blocks(views: list[dict], pairs: dict[int, dict], score) -> dict[str, dict[str, float]]:
    """score(block, positions, pairs) -> {method: result}; per-class R@1 of each method over all variants."""
    out = defaultdict(dict)
    for x, ii in blocks(views).items():
        if pairs[x]:
            for k, r in score([views[i] for i in ii], ii, pairs[x]).items():
                out[k] |= r["per_class_r1"]
    return dict(out)


def mean(per_class: dict[str, float]) -> float:
    return float(np.mean(list(per_class.values())))


# =========================================================================== model
def build(cfg: dict, codec: Codec, seed: int):
    import torch
    from torch import nn

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            d = cfg["dim"]
            self.kind = nn.Embedding(len(codec.names) + 2, d)
            self.qubit = nn.ModuleList(nn.Embedding(11, d) for _ in range(3))
            self.angle, self.place = nn.Linear(6, d), nn.Embedding(codec.longest, d)
            layer = nn.TransformerEncoderLayer(d, 8, 4 * d, 0.0, "gelu", batch_first=True, norm_first=True)
            self.body = nn.TransformerEncoder(layer, cfg["layers"], enable_nested_tensor=False)
            self.head = nn.Linear(d, d)

        def forward(self, d, a):
            keep = d[..., 0] > 0
            h = self.kind(d[..., 0]) + sum(e(d[..., 1 + j]) for j, e in enumerate(self.qubit)) + self.angle(a)
            h = self.body(h + self.place(torch.arange(d.shape[1], device=d.device)), src_key_padding_mask=~keep)
            w = keep[..., None].float()
            return self.head((h * w).sum(1) / w.sum(1))

    torch.manual_seed(seed)
    return Encoder()


class Batches:
    """16 families x 16 classes: the siblings of a family share the core circuit and are the hard negatives. A batch depends only on
    (seed, step), so arms A, C and J get the same anchors, the same true partners and the same relabelling."""

    def __init__(self, train: list[dict], seed: int, relabel: bool):
        self.p, self.seed, self.relabel, self.n = tr.TrainPairs(train), seed, relabel, [v["n"] for v in train]
        self.anchors, self.siblings = defaultdict(lambda: defaultdict(list)), defaultdict(list)
        for i, v in enumerate(train):
            self.siblings[(v["family"], v["prov"], v["lang"])].append(i)
        for a in self.p.anchors:
            self.anchors[train[a]["family"]][train[a]["class_id"]].append(a)
        self.siblings = {k: np.asarray(g) for k, g in self.siblings.items()}
        self.key = [(v["family"], v["prov"], v["lang"]) for v in train]
        self.families = sorted(self.anchors)

    def sibling(self, a: int, b: int) -> np.ndarray:
        """Partners of arm C: another class of the same family, written like b (provenance, language, length), as far from a in gates."""
        g = self.siblings[self.key[b]]
        ok = ((self.p.cls[g] != self.p.cls[a]) & (self.p.gm[g] @ self.p.gm[a] <= sh.POS_COS_MAX + sh.TIE_TOL)
              & (np.abs(self.p.log_tokens[g] - self.p.log_tokens[b]) <= sh.CPRIME_LEN_TOL))
        return g[ok]

    def __call__(self, step: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(anchors, true partners, sibling partners, relabelling tables). A pair without a sibling partner is redrawn for every arm."""
        rng = np.random.default_rng([self.seed, STREAM, step])
        out, tables = [], []
        for f in rng.choice(len(self.families), min(FAMILIES, len(self.families)), replace=False):
            classes = self.anchors[self.families[f]]
            names, table = sorted(classes), None
            for c in rng.permutation(len(names))[:PER_FAMILY]:
                for _ in range(20):
                    a = classes[names[c]][rng.integers(len(classes[names[c]]))]
                    b = int(self.p.partners[a][rng.integers(len(self.p.partners[a]))])
                    s = self.sibling(a, b)
                    if len(s):
                        if table is None:
                            table = relabelling(rng, self.n[a])
                        out.append((a, b, int(s[rng.integers(len(s))])))
                        tables.append(table if self.relabel else np.arange(11))
                        break
        if len(out) < 2:
            raise Abort("no usable train pair")
        a, b, c = np.asarray(out).T
        return a, b, c, np.asarray(tables)


def contrastive(za, zb, ca, cb):
    """Symmetric InfoNCE. A column that shows a class of the row's own pair is not a negative."""
    import torch
    from torch.nn import functional as F
    logits = F.normalize(za, dim=-1) @ F.normalize(zb, dim=-1).T / TEMPERATURE
    own = (ca[:, None] == ca) | (cb[:, None] == cb) | (ca[:, None] == cb)
    own.fill_diagonal_(False)
    other = (ca[:, None] == ca) | (cb[:, None] == cb) | (cb[:, None] == ca)
    other.fill_diagonal_(False)
    y = torch.arange(len(za), device=za.device)
    return (F.cross_entropy(logits.masked_fill(own, -1e4), y) + F.cross_entropy(logits.T.masked_fill(other, -1e4), y)) / 2


def train_one(arm: str, seed: int, cfg: dict, codec: Codec, train: list[dict], device, steps: int, guard, log, ck: Path | None = None) -> tuple[object, dict]:
    """Trains one encoder. With `ck`, the state is saved every CHECK_EVERY steps and when the guard stops the run; a later call resumes there."""
    import torch
    model = build(cfg, codec, seed).to(device)
    d, a = (torch.from_numpy(x).to(device) for x in codec.encode(train))
    batches = Batches(train, seed, cfg["relabel"])
    cls = torch.from_numpy(batches.p.cls).to(device)
    opt = torch.optim.AdamW(model.parameters(), LR_J if arm == "J" else LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / WARMUP) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
    amp, last, bad, first, spent = device.type == "cuda", math.nan, 0, 0, 0.0
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    meta = {"arm": arm, "seed": seed, "config": cfg, "steps": steps}

    def save(step: int) -> None:
        tmp = ck.with_suffix(".tmp")
        torch.save({"meta": meta, "step": step, "spent": spent + time.time() - start, "model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict()}, tmp)
        tmp.replace(ck)
    if ck is not None and ck.exists():
        state = torch.load(ck, map_location=device, weights_only=True)
        if state["meta"] != meta:
            raise Abort(f"{ck.name} was made for other settings")
        for obj, key in ((model, "model"), (opt, "opt"), (sched, "sched"), (scaler, "scaler")):
            obj.load_state_dict(state[key])
        first, spent = state["step"], state["spent"]
        log(f"[{arm}{seed}] resumed at step {first}")
    start = time.time()

    def embed(rows, tables):
        x = d[torch.from_numpy(rows).to(device)]
        table = torch.from_numpy(tables).to(device)
        q = torch.gather(table, 1, x[..., 1:].flatten(1)).view_as(x[..., 1:])
        x = torch.cat([x[..., :1], q], -1)
        length = int((x[..., 0] > 0).sum(1).max())
        return model(x[:, :length], a[torch.from_numpy(rows).to(device)][:, :length])
    for s in range(first, steps):
        if s % 50 == 0:
            try:
                guard()
            except Abort:
                if ck is not None and s > first:
                    save(s)
                raise
        if ck is not None and s % CHECK_EVERY == 0 and s > first:
            save(s)
        ia, ib, ic, tables = batches(s)
        second = ic if arm == "C" else ib
        with torch.autocast("cuda", torch.float16, enabled=amp):
            za, zb = embed(ia, tables), embed(second, tables)
        if arm == "J":
            loss = x32.jepa_loss(za.float(), zb.float(), torch.ones(len(ia), device=device), x32.sigreg_directions(cfg["dim"], seed, s).to(device))[0]
        else:
            loss = contrastive(za.float(), zb.float(), cls[torch.from_numpy(ia).to(device)], cls[torch.from_numpy(second).to(device)])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if s % 50 == 49 or s == steps - 1:
            last = float(loss.detach())
            bad += not math.isfinite(last)
        if s % 1000 == 999:
            log(f"[{arm}{seed}] {s + 1}/{steps} loss {last:.4f} {spent + time.time() - start:.0f} s")
    if bad:
        raise Abort(f"{arm}{seed}: non-finite loss")
    return model, {"arm": arm, "seed": seed, "steps": steps, "last_loss": last, "wall_s": round(spent + time.time() - start, 1)}


def encode(model, codec: Codec, views: list[dict], device) -> np.ndarray:
    import torch
    d, a = codec.encode(views)
    model.train(False)
    with torch.no_grad():
        out = [model(torch.from_numpy(d[i:i + 256]).to(device), torch.from_numpy(a[i:i + 256]).to(device)).float().cpu().numpy()
               for i in range(0, len(views), 256)]
    model.train(True)
    return np.concatenate(out)


def encoder_scores(model, codec: Codec, views: list[dict], pairs: dict[int, dict], device) -> dict[str, float]:
    z = encode(model, codec, views, device)
    return over_blocks(views, pairs, lambda block, ii, p: {"r": tr.embedding_scores(z[ii], block, p)})["r"]


# =========================================================================== statistics and verdict
def clustered(values: dict[str, float]) -> dict:
    """Mean over classes with a 95 % interval; whole family instances are resampled, because their classes share a core circuit."""
    groups = defaultdict(list)
    for c, x in values.items():
        groups[c.rsplit("-c", 1)[0]].append(x)
    total, size = np.asarray([sum(g) for g in groups.values()]), np.asarray([len(g) for g in groups.values()])
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(size), size=(RESAMPLES, len(size)))
    boot = total[idx].sum(1) / size[idx].sum(1)
    return {"mean": mean(values), "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], "classes": len(values), "families": len(size)}


def minus(x: dict[str, float], y: dict[str, float]) -> dict[str, float]:
    if set(x) != set(y):
        raise Abort("the two methods were not scored on the same classes")
    return {c: x[c] - y[c] for c in x}


def decide(arms: dict[str, dict[int, dict[str, float]]], simple: dict[str, dict[str, float]]) -> dict:
    """Section 5 of the protocol. arms[arm][seed] and simple[method] are per-class R@1 on the test split."""
    average = {k: {c: float(np.mean([r[c] for r in runs.values()])) for c in next(iter(runs.values()))} for k, runs in arms.items()}
    best = max(SIMPLE, key=lambda k: mean(simple[k]))
    margin, world = clustered(minus(average["A"], simple[best])), clustered(minus(average["A"], average["C"]))
    seeds = {str(s): mean(r) - mean(simple[best]) for s, r in arms["A"].items()}
    gates = {"P_beats_best_simple_by_3_points": margin["mean"] >= MARGIN and margin["ci95"][0] > 0,
             "S_same_circuit_beats_sibling": world["mean"] >= SAME_WORLD_MIN and world["ci95"][0] > 0,
             "K_every_seed_above_best_simple": all(d > 0 for d in seeds.values())}
    p, s, k = gates.values()
    return {"verdict": "NOT_MET" if not (p and s) else "MET" if k else "INCONCLUSIVE", "gates": gates, "best_simple": best,
            "A_minus_best_simple": margin, "A_minus_C": world, "A_minus_best_simple_per_seed": seeds,
            "r1_arms": {a: clustered(x) for a, x in average.items()}, "r1_simple": {m: clustered(x) for m, x in simple.items()}}


def data_gate(simple_val: dict[str, dict[str, float]], pairs_test: dict[int, dict], overlap: int) -> dict:
    r = {k: mean(x) for k, x in simple_val.items()}
    classes = [c for p in pairs_test.values() for c in p]
    out = {"best_simple_val": max(SIMPLE, key=r.get), "best_simple_val_r1": max(r[k] for k in SIMPLE), "max": sh.SURFACE_MAX,
           "nuisance_val_r1": r["B3_nuisance_only"], "nuisance_max": sh.NUISANCE_MAX, "test_classes": len(classes), "min_classes": MIN_CLASSES,
           "test_families": len({c.rsplit("-c", 1)[0] for c in classes}), "min_families": MIN_FAMILIES, "circuits_in_two_splits": overlap}
    return out | {"pass": overlap == 0 and out["best_simple_val_r1"] <= out["max"] and out["nuisance_val_r1"] <= out["nuisance_max"]
                  and out["test_classes"] >= MIN_CLASSES and out["test_families"] >= MIN_FAMILIES}


# =========================================================================== steps
def bound(out: Path) -> dict:
    """Plan, code and data hashes: every step must see the same ones as `prepare`."""
    here = Path(__file__).resolve().parent
    now = {"plan_sha256": tr.sha256_file(here.parent / PLAN), "code_sha256": {c: tr.sha256_file(here / c) for c in CODE},
           "data_sha256": {s: tr.sha256_file(out / f"{s}.json") for s in ("train", "val", "test")}}
    old = json.loads((out / "prepare.json").read_text())["bound"]
    if old != now:
        raise Abort("the protocol, the code or the data changed since `prepare`")
    return now


def write_once(path: Path, obj: dict) -> dict:
    obj = {"schema": SCHEMA, **obj, "written": tr.now(), "git": tr.git_state()}
    obj["receipt_sha256"] = tr.digest(obj, "receipt_sha256")
    with path.open("x") as f:
        json.dump(obj, f, indent=1)
    return obj


def load(out: Path, split: str) -> tuple[list[dict], dict[int, dict]]:
    d = json.loads((out / f"{split}.json").read_text())
    return d["views"], {int(x): {c: tuple(ij) for c, ij in p.items()} for x, p in d["pairs"].items()}


def prepare(a) -> dict:
    generation = json.loads((a.data / "generation.json").read_text())
    files = {"train": a.data / "train.jsonl", "val": a.data / "val.jsonl", "test": a.data / "test_sealed" / "test.jsonl"}
    if any(tr.sha256_file(p) != generation["sha256"][s] for s, p in files.items()):
        raise Abort("a data file differs from generation.json")
    colliding = sorted({x for s in ("val", "test") for x, _ in generation["core_collisions"][s]})
    views = [v for p in files.values() for v in x32.read_jsonl(p)]
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(a.tokenizer))
    kept = keep(views, [len(e.ids) for e in tok.encode_batch([v["text"] for v in views])], colliding)
    for v in kept:
        v["gates"] = gates_with_angles(v["lang"], v["text"])
    a.out.mkdir(parents=True, exist_ok=True)
    split = {s: [v for v in kept if v["split"] == s] for s in VARIANTS}
    pairs = {s: designated(split[s]) if s != "train" else {} for s in VARIANTS}
    for s in VARIANTS:
        x32.write_json(a.out / f"{s}.json", {"views": split[s], "pairs": pairs[s]})
    ref = tr.surface_ref(split["train"])
    simple = over_blocks(split["val"], pairs["val"], lambda block, _, p: simple_methods(block, p, ref))
    old = {k: mean({c: x for c, x in r.items() if "-v6-" in c}) for k, r in simple.items()}
    here = Path(__file__).resolve().parent
    texts = {s: {v["text"] for v in split[s]} for s in VARIANTS}
    overlap = sum(len(texts[s] & texts[t]) for s, t in (("train", "val"), ("train", "test"), ("val", "test")))
    return write_once(a.out / "prepare.json", {
        "step": "prepare", "generation": generation, "tokenizer_sha256": tr.sha256_file(a.tokenizer), "dropped_families": colliding,
        "counts": {s: {"renderings": len(v), "classes": len({x["class_id"] for x in v}), "families": len({x["family"] for x in v}),
                       "classes_with_pair": sum(map(len, pairs[s].values()))} for s, v in split.items()},
        "text_overlap": overlap, "longest_circuit": max(len(v["gates"]) for v in kept),
        "simple_methods_val": {k: clustered(x) for k, x in simple.items()}, "simple_methods_val_variant_6_only": old,
        "data_gate": data_gate(simple, pairs["test"], overlap), "test_baselines": "not computed",
        "bound": {"plan_sha256": tr.sha256_file(here.parent / PLAN), "code_sha256": {c: tr.sha256_file(here / c) for c in CODE},
                  "data_sha256": {s: tr.sha256_file(a.out / f"{s}.json") for s in VARIANTS}}})


def on_gpu(a, work) -> dict:
    """Runs work(device, guard) under the shared GPU lease, above the memory floor and before the deadline."""
    import torch
    if a.device == "cpu":
        return work(torch.device("cpu"), tr.Guard(torch.device("cpu"), lambda: True, a.deadline))
    device = torch.device(a.device)
    with tr.gpu_lease(a.lease, a.wait_s, torch.cuda.empty_cache) as holds:
        x32.cap_allocator(device)
        guard = tr.Guard(device, holds, min(a.deadline, time.time() + tr.LEASE_MAX_S - tr.LEASE_MARGIN_S))  # the lease is never renewed
        out = work(device, guard)
        return out | {"gpu": torch.cuda.get_device_name(device), "min_free_mib": guard.min_free_mib}


def run(a, name: str, arm: str, seed: int, cfg: dict, codec: Codec, train: list[dict], val, device, guard) -> dict:
    """One training, resumable by whole runs: a finished run is read back, never trained again."""
    import torch
    done, weights = a.out / f"{name}.json", a.out / f"{name}.pt"
    if done.exists():
        r = json.loads(done.read_text())
        if tr.sha256_file(weights) != r["weights_sha256"] or r["config"] != cfg or r["steps"] != a.steps:
            raise Abort(f"{name}: weights or settings changed")
        return r
    ck = a.out / f"{name}.ck.pt"
    model, r = train_one(arm, seed, cfg, codec, train, device, a.steps, guard, lambda s: print(s, flush=True), ck)
    torch.save(model.state_dict(), weights)
    ck.unlink(missing_ok=True)
    z = encode(model, codec, val[0][:2000], device)
    r |= {"config": cfg, "weights_sha256": tr.sha256_file(weights), "val_r1": mean(encoder_scores(model, codec, *val, device)), "rankme_val": x32.rankme(z)}
    x32.write_json(done, r)
    print(name, json.dumps({k: r[k] for k in ("val_r1", "last_loss", "wall_s", "rankme_val")}), flush=True)
    return r


def _codec(a) -> tuple[Codec, list[dict], tuple]:
    train, val = load(a.out, "train")[0], load(a.out, "val")
    info = json.loads((a.out / "prepare.json").read_text())
    if not info["data_gate"]["pass"]:
        raise Abort("NOT RUN: the data gate failed")
    codec = Codec.fit(train, train + val[0])
    codec.longest = 1 + info["longest_circuit"]  # over the three splits: a count of gates, nothing else of the test split is used
    return codec, train, val


def select(a) -> dict:
    hashes = bound(a.out)
    codec, train, val = _codec(a)
    runs = on_gpu(a, lambda device, guard: {"runs": {k: run(a, f"select_{k}", "A", SELECT_SEED, c, codec, train, val, device, guard) for k, c in CONFIGS.items()}})
    r = {k: x["val_r1"] for k, x in runs["runs"].items()}
    return write_once(a.out / "select.json", {"step": "select", "bound": hashes, "val_r1": r, "chosen": max(CONFIGS, key=r.get), **runs})


def train(a) -> dict:
    hashes = bound(a.out)
    chosen = json.loads((a.out / "select.json").read_text())["chosen"]
    codec, data, val = _codec(a)
    order = [(arm, s) for s in SEEDS for arm in ARMS]
    runs = on_gpu(a, lambda device, guard: {"runs": {f"{arm}{s}": run(a, f"{arm}{s}", arm, s, CONFIGS[chosen], codec, data, val, device, guard) for arm, s in order}})
    return write_once(a.out / "freeze.json", {"step": "train", "bound": hashes, "chosen": chosen, **runs})


def score(a) -> dict:
    import torch
    hashes, frozen = bound(a.out), json.loads((a.out / "freeze.json").read_text())
    if frozen["receipt_sha256"] != tr.digest(frozen, "receipt_sha256") or set(frozen["runs"]) != {f"{x}{s}" for x in ARMS for s in SEEDS}:
        raise Abort("the freeze is incomplete or was changed")
    if any(tr.sha256_file(a.out / f"{k}.pt") != r["weights_sha256"] for k, r in frozen["runs"].items()):
        raise Abort("a weight file changed after the freeze")
    codec, data, val = _codec(a)
    cfg, ref, device = CONFIGS[frozen["chosen"]], tr.surface_ref(data), torch.device("cpu")
    # Before the test split is opened, everything that can fail is tried on one validation block: the 12 weight files load and give finite
    # vectors, and the simple methods run. A failure here leaves the test unopened.
    x = next(iter(blocks(val[0])))
    block, sample = [val[0][i] for i in blocks(val[0])[x]], val[0][:64]
    simple_methods(block, val[1][x], ref)
    for key in frozen["runs"]:
        model = build(cfg, codec, 1)
        model.load_state_dict(torch.load(a.out / f"{key}.pt", map_location="cpu", weights_only=True))
        if not np.isfinite(encode(model, codec, sample, device)).all():
            raise Abort(f"{key}: non-finite vectors on validation")
    claim = a.out / "test_claim.json"
    try:
        with claim.open("x") as f:  # exclusive creation: a second call stops here
            json.dump({"freeze": frozen["receipt_sha256"], "claimed": tr.now()}, f)
    except FileExistsError:
        raise Abort("the test split was already opened for this run: " + ("see result.json" if (a.out / "result.json").exists()
                    else "there is no result.json, so the owner decides; nothing is scored again")) from None
    try:
        views, pairs = load(a.out, "test")
        simple = over_blocks(views, pairs, lambda block, _, p: simple_methods(block, p, ref))
        arms, untrained = defaultdict(dict), {}
        for arm in ARMS:
            for s in SEEDS:
                model = build(cfg, codec, s)
                untrained[s] = encoder_scores(model, codec, views, pairs, device) if s not in untrained else untrained[s]
                model.load_state_dict(torch.load(a.out / f"{arm}{s}.pt", map_location="cpu", weights_only=True))
                arms[arm][s] = encoder_scores(model, codec, views, pairs, device)
        return write_once(a.out / "result.json", {
            "step": "score", "bound": hashes, "freeze_sha256": frozen["receipt_sha256"], **decide(arms, simple),
            "r1_untrained": {str(s): mean(x) for s, x in untrained.items()}, "per_class": {"arms": arms, "simple": simple}})
    except BaseException as error:  # the claim stays: the test is not run a second time, whatever happened
        (a.out / "score_error.json").write_text(json.dumps({"error": f"{type(error).__name__}: {error}", "at": tr.now()}))
        raise


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("prepare", "select", "train", "score"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, help="prepare: folder written by jepax3_x3r2_data.py")
    p.add_argument("--tokenizer", type=Path, help="prepare: Qwen2.5-Coder tokenizer.json")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--lease", type=Path, help="select, train on a GPU: path of the lease helper")
    p.add_argument("--wait-s", type=float, default=600)
    p.add_argument("--until", help="select, train: stop at this UTC time, e.g. 2026-12-28T16:30:00+00:00")
    p.add_argument("--steps", type=int, default=STEPS, help="smoke tests only; the protocol fixes the value")
    a = p.parse_args(argv)
    if a.step in ("select", "train") and a.device != "cpu" and not (a.lease and a.until):
        p.error("a GPU step needs --lease and --until")
    if a.step == "prepare" and not (a.data and a.tokenizer):
        p.error("prepare needs --data and --tokenizer")
    signal.signal(signal.SIGTERM, tr._terminated)  # so that the lease is released
    a.deadline = tr._utc(a.until) if a.until else math.inf
    r = {"prepare": prepare, "select": select, "train": train, "score": score}[a.step](a)
    print(json.dumps({k: r[k] for k in ("step", "counts", "data_gate", "val_r1", "chosen", "verdict", "gates", "best_simple", "A_minus_best_simple", "A_minus_C") if k in r}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
