#!/usr/bin/env python3
"""Phase X3-1 of docs/E_JEPAX3_GOOD_VIEWS_PREREGISTRATION.md (E17): classes, views, graph, gate G0.

CPU only, no model is trained. Needs qiskit, stim, numpy, scipy (not project dependencies).

Interpretations fixed here before G0 was computed (the pre-registration leaves them open):

* Graph nodes are renderings (texts) of the TRAIN split. Weight 1.0 joins two renderings of one unitary class,
  0.3 joins renderings of different classes of one family instance, 0 otherwise (no self-loops).
* A family instance is (template kind, n qubits, variant): the variant fixes a core circuit, the classes of the
  family append different local layers to it. The spec's "QFT-n" is one unitary, so it cannot itself hold
  several classes. The coarse reading (kind, n) is reported as a diagnostic only.
* mu_k are the eigenvalues of L = I - D^-1/2 W D^-1/2 in ASCENDING order, mu_1 first. The literal formula
  mu_k - mu_(k+1) is then <= 0 by construction, so delta = |mu_k - mu_(k+1)| at k = 16. A descending
  ("largest eigenvalues") reading is reported as a diagnostic and never decides the verdict.
* Every view circuit is stored as OpenQASM 2 text and as Qiskit Python text; both are renderings (views).
* Grover on n >= 4 qubits acts on a 3-qubit sub-register (a full multi-controlled Z does not fit 512 tokens).
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import stim
from qiskit import QuantumCircuit, qasm2, transpile
from qiskit.quantum_info import Operator

TOL = 1e-9
K = 16
DELTA_MIN = 0.05
MIN_COMPONENTS = 64
FAMILY_WEIGHT = 0.3
KINDS = ("qft", "grover", "ghz", "stabilizer")
CLIFFORD_KINDS = ("ghz", "stabilizer")
BASES = {"ibm": ["rz", "sx", "x", "cx"], "u_cz": ["u", "cz"], "rot_cx": ["rx", "ry", "rz", "cx"]}
LEVELS = (0, 1, 2, 3)
# variant index -> split (a whole family instance lives in one split)
TRAIN_VARIANTS, VAL_VARIANTS, TEST_VARIANTS = range(0, 6), (6,), (7,)
CLASSES_PER_FAMILY = {"train": 22, "val": 8, "test": 8}

Gate = tuple  # (name, params tuple, qubits tuple)


def rng_for(*key) -> random.Random:
    return random.Random(hashlib.sha256(repr(key).encode()).digest())


# --------------------------------------------------------------------------- circuits
def gate(name: str, *qubits: int, p: tuple = ()) -> Gate:
    return (name, tuple(float(x) for x in p), tuple(qubits))


def core_circuit(kind: str, n: int, variant: int, seed: int) -> list[Gate]:
    rng = rng_for("core", seed, kind, n, variant)
    order = list(range(n))
    rng.shuffle(order)
    prefix_set = ("x", "z", "h", "s") if kind in CLIFFORD_KINDS else ("x", "z", "h", "t")
    g = [gate(rng.choice(prefix_set), q) for q in range(n) if rng.random() < 0.7]
    if kind == "qft":
        for i in range(n):
            g.append(gate("h", order[i]))
            g += [gate("cp", order[j], order[i], p=(math.pi / 2 ** (j - i),)) for j in range(i + 1, n)]
        g += [gate("swap", order[i], order[n - 1 - i]) for i in range(n // 2)]
    elif kind == "grover":
        sub = order[: min(n, 3)]
        marked = [rng.randrange(2) for _ in sub]

        def controlled_z():
            if len(sub) == 2:
                return [gate("cz", *sub)]
            return [gate("h", sub[2]), gate("ccx", *sub), gate("h", sub[2])]

        flips = [gate("x", q) for q, bit in zip(sub, marked) if not bit]
        g += [gate("h", q) for q in range(n)]
        g += flips + controlled_z() + flips
        wall = [gate("h", q) for q in sub] + [gate("x", q) for q in sub]
        g += wall + controlled_z() + list(reversed(wall))
    elif kind == "ghz":
        g.append(gate("h", order[0]))
        g += [gate("cx", order[i], order[i + 1]) for i in range(n - 1)]
    else:  # stabilizer: a fixed graph-state encoder
        edges = [(a, b) for a in range(n) for b in range(a + 1, n)]
        g += [gate("h", q) for q in range(n)]
        g += [gate("cz", a, b) for a, b in edges if rng.random() < 0.5] or [gate("cz", *rng.choice(edges))]
        g += [gate("s", q) for q in range(n) if rng.random() < 0.5]
    return g


def member_layer(kind: str, n: int, rng: random.Random) -> list[Gate]:
    names = ["x", "y", "z", "h", "s", "sdg"] + ([] if kind in CLIFFORD_KINDS else ["t", "tdg"])
    g = [gate(rng.choice(names), q) for q in range(n) if rng.random() < 0.6]
    if rng.random() < 0.5:
        g.append(gate(rng.choice(["cx", "cz", "swap"]), *rng.sample(range(n), 2)))
        g.append(gate(rng.choice(names), rng.randrange(n)))
    return g or [gate(rng.choice(names), rng.randrange(n))]


def to_qiskit(n: int, gates: list[Gate]) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    for name, params, qubits in gates:
        getattr(qc, name)(*params, *qubits)
    return qc


def from_qiskit(qc: QuantumCircuit) -> list[Gate]:
    index = {q: i for i, q in enumerate(qc.qubits)}
    return [
        (inst.operation.name, tuple(float(p) for p in inst.operation.params), tuple(index[q] for q in inst.qubits))
        for inst in qc.data
        if inst.operation.name != "barrier"
    ]


# --------------------------------------------------------------------------- rewrites (textbook identities)
def rewrite_hzh(g: list[Gate]) -> list[Gate]:
    out = []
    for name, p, q in g:
        if name in ("x", "z"):
            out += [gate("h", *q), gate("z" if name == "x" else "x", *q), gate("h", *q)]
        else:
            out.append((name, p, q))
    return out


def rewrite_two_qubit(g: list[Gate]) -> list[Gate]:
    """CX conjugated by H on both wires, SWAP = 3 CX, CZ = H CX H."""
    out = []
    for name, p, q in g:
        if name == "cx":
            wall = [gate("h", q[0]), gate("h", q[1])]
            out += wall + [gate("cx", q[1], q[0])] + wall
        elif name == "swap":
            out += [gate("cx", q[0], q[1]), gate("cx", q[1], q[0]), gate("cx", q[0], q[1])]
        elif name == "cz":
            out += [gate("h", q[1]), gate("cx", *q), gate("h", q[1])]
        else:
            out.append((name, p, q))
    return out


def rewrite_reorder(g: list[Gate]) -> list[Gate]:
    """Swap neighbouring gates that act on disjoint qubits (they commute)."""
    out = list(g)
    i = 0
    while i + 1 < len(out):
        if not set(out[i][2]) & set(out[i + 1][2]):
            out[i], out[i + 1] = out[i + 1], out[i]
            i += 2
        else:
            i += 1
    return out


# --------------------------------------------------------------------------- renderings
def fmt_angle(x: float) -> str:
    k = round(x / (math.pi / 16))
    if k and abs(x - k * math.pi / 16) < 1e-13:
        d = math.gcd(abs(k), 16)
        num, den = k // d, 16 // d
        head = "pi" if num == 1 else "-pi" if num == -1 else f"{num}*pi"
        return head if den == 1 else f"{head}/{den}"
    return "0" if abs(x) < 1e-13 else f"{x:.12g}"


def render_qasm(n: int, gates: list[Gate], rng: random.Random) -> str:
    reg = rng.choice(["q", "qr", "wires", "a"])
    sep = rng.choice([",", ", "])
    joiner = rng.choice(["\n", "\n", " "])
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg {reg}[{n}];"]
    for name, params, qubits in gates:
        name = "u3" if name == "u" else "cu1" if name == "cp" else name
        args = f"({sep.join(fmt_angle(p) for p in params)})" if params else ""
        lines.append(f"{name}{args} {sep.join(f'{reg}[{q}]' for q in qubits)};")
    return joiner.join(lines)


def render_python(n: int, gates: list[Gate], rng: random.Random) -> str:
    var = rng.choice(["qc", "circ", "circuit", "c"])
    lines = ["from math import pi", "from qiskit import QuantumCircuit", f"{var} = QuantumCircuit({n})"]
    for name, params, qubits in gates:
        args = [fmt_angle(p) for p in params] + [str(q) for q in qubits]
        lines.append(f"{var}.{name}({', '.join(args)})")
    return "\n".join(lines)


def _number(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name) and node.id == "pi":
        return math.pi
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_number(node.operand)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return _number(node.left) * _number(node.right)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return _number(node.left) / _number(node.right)
    raise ValueError(f"unsupported expression: {ast.dump(node)}")


def parse_python(text: str) -> QuantumCircuit:
    """Read a rendered Qiskit program back without executing it."""
    qc = None
    for stmt in ast.parse(text).body:
        if isinstance(stmt, ast.ImportFrom):
            continue
        if isinstance(stmt, ast.Assign):
            qc = QuantumCircuit(int(_number(stmt.value.args[0])))
            continue
        call = stmt.value
        args = [_number(a) for a in call.args]
        getattr(qc, call.func.attr)(*args)
    return qc


def parse_rendering(lang: str, text: str) -> QuantumCircuit:
    if lang == "qasm":
        return qasm2.loads(text, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
    return parse_python(text)


# --------------------------------------------------------------------------- oracles
def unitary(qc: QuantumCircuit) -> np.ndarray:
    return Operator(qc).data


def equivalent(u1: np.ndarray, u2: np.ndarray, tol: float = TOL) -> bool:
    """max |U1 - e^{i phi} U2| < tol for the phi that best aligns U2 with U1."""
    if u1.shape != u2.shape:
        return False
    overlap = np.vdot(u2, u1)
    if abs(overlap) < 1e-6:
        return False
    return bool(np.abs(u1 - overlap / abs(overlap) * u2).max() < tol)


def fingerprint(u: np.ndarray) -> float:
    """Invariant under global phase, continuous in U: equivalent unitaries have (nearly) equal values."""
    rng = np.random.default_rng(u.shape[0])
    v, w = (rng.normal(size=u.shape[0]) + 1j * rng.normal(size=u.shape[0]) for _ in range(2))
    return float(abs(np.vdot(v / np.linalg.norm(v), u @ (w / np.linalg.norm(w)))))


_QUARTER = {
    "rz": ["I", "S", "Z", "S_DAG"],
    "rx": ["I", "SQRT_X", "X", "SQRT_X_DAG"],
    "ry": ["I", "SQRT_Y", "Y", "SQRT_Y_DAG"],
}
_FIXED = {"h": "H", "x": "X", "y": "Y", "z": "Z", "s": "S", "sdg": "S_DAG", "sx": "SQRT_X", "id": "I",
          "cx": "CX", "cz": "CZ", "swap": "SWAP"}


def _quarter_turns(x: float) -> int | None:
    k = round(x / (math.pi / 2))
    return k % 4 if abs(x - k * math.pi / 2) < 1e-8 else None


def stim_tableau(n: int, gates: list[Gate]) -> stim.Tableau | None:
    """Stim tableau from an explicit gate-name map; None if a gate is not (recognisably) Clifford."""
    ops: list[tuple[str, tuple]] = []
    for name, params, qubits in gates:
        if name in _FIXED:
            ops.append((_FIXED[name], qubits))
            continue
        if name in _QUARTER or name in ("u1", "p"):
            seq = [(name if name in _QUARTER else "rz", params[0])]
        elif name in ("u", "u3"):  # U(theta, phi, lambda) = Rz(phi) Ry(theta) Rz(lambda) up to phase
            seq = [("rz", params[2]), ("ry", params[0]), ("rz", params[1])]
        elif name == "u2":
            seq = [("rz", params[1]), ("ry", math.pi / 2), ("rz", params[0])]
        elif name in ("cp", "cu1") and _quarter_turns(params[0]) in (0, 2):
            if _quarter_turns(params[0]) == 2:
                ops.append(("CZ", qubits))
            continue
        else:
            return None
        for axis, angle in seq:
            k = _quarter_turns(angle)
            if k is None:
                return None
            ops.append((_QUARTER[axis][k], qubits))
    tableau = stim.Tableau(n)
    for name, qubits in ops:
        tableau.append(stim.Tableau.from_named_gate(name), list(qubits))
    return tableau


# --------------------------------------------------------------------------- classes and views
def generate_classes(seed: int, variants_per_split=None, classes_per_family=None) -> tuple[list[dict], dict]:
    variants = variants_per_split or {"train": TRAIN_VARIANTS, "val": VAL_VARIANTS, "test": TEST_VARIANTS}
    per_family = classes_per_family or CLASSES_PER_FAMILY
    seen: dict[int, list[tuple[float, np.ndarray]]] = defaultdict(list)
    classes, stats = [], Counter()
    for split, vs in variants.items():
        for variant in vs:
            for kind in KINDS:
                for n in range(2, 6):
                    family = f"{kind}-{n}-v{variant}"
                    core = core_circuit(kind, n, variant, seed)
                    rng = rng_for("members", seed, family)
                    made = 0
                    for attempt in range(50 * per_family[split]):
                        if made == per_family[split]:
                            break
                        gates = core + member_layer(kind, n, rng)
                        u = unitary(to_qiskit(n, gates))
                        f = fingerprint(u)
                        if any(abs(f - g) < 1e-6 and equivalent(u, v) for g, v in seen[n]):
                            stats["duplicate_unitary_resampled"] += 1
                            continue
                        seen[n].append((f, u))
                        classes.append({"class_id": f"{family}-c{made:02d}", "family": family, "kind": kind,
                                        "n": n, "split": split, "source": gates})
                        made += 1
                    if made < per_family[split]:
                        stats["families_short"] += 1
    return classes, dict(stats)


def view_circuits(cls: dict) -> list[tuple[str, list[Gate]]]:
    """(provenance, gate list) candidates; identical gate lists are kept once."""
    n, src = cls["n"], cls["source"]
    out = [("source", src), ("id_hzh", rewrite_hzh(src)), ("id_two_qubit", rewrite_two_qubit(src)),
           ("id_reorder", rewrite_reorder(src))]
    qc = to_qiskit(n, src)
    for basis, names in BASES.items():
        for level in LEVELS:
            t = transpile(qc, basis_gates=names, optimization_level=level, seed_transpiler=0)
            out.append((f"{basis}-O{level}", from_qiskit(t)))
    unique, texts = [], set()
    for prov, gates in out:
        key = tuple(gates)
        if gates and key not in texts:
            texts.add(key)
            unique.append((prov, gates))
    return unique


def verify_renderings(n: int, reference: np.ndarray, candidates: list[dict], clifford: bool,
                      reference_gates: list[Gate]) -> tuple[list[dict], Counter]:
    """Parse every stored text back and check it. A failing view is dropped, never repaired."""
    stats: Counter = Counter()
    kept, unitaries = [], []
    ref_tab = stim_tableau(n, reference_gates) if clifford else None
    if clifford and ref_tab is None:
        raise RuntimeError("Clifford source not mappable to Stim")
    for view in candidates:
        qc = parse_rendering(view["lang"], view["text"])
        u = unitary(qc)
        ok = equivalent(reference, u)
        if clifford:
            tab = stim_tableau(n, from_qiskit(qc))
            if tab is None:
                stats["stim_unmappable"] += 1
            else:
                stats["stim_checked"] += 1
                if (tab == ref_tab) != ok:
                    raise RuntimeError(f"dense and Stim oracles disagree: {view['text']!r}")
        if not ok:
            stats["dropped_oracle"] += 1
            stats[f"dropped_oracle:{view['prov']}"] += 1
            continue
        view["gate_count"], view["depth"] = qc.size(), qc.depth()
        kept.append(view)
        unitaries.append(u)
    # literal pairwise check of what is kept
    if len(kept) > 1:
        stack = np.stack([u.ravel() for u in unitaries])
        overlaps = stack.conj() @ stack.T
        for i in range(len(kept) - 1):
            phases = overlaps[i + 1:, i] / np.abs(overlaps[i + 1:, i])
            err = np.abs(stack[i] - phases[:, None] * stack[i + 1:]).max()
            stats["pairs_checked"] += len(kept) - 1 - i
            if not err < TOL:
                raise RuntimeError(f"pair check failed in a verified class: {err}")
    return kept, stats


def build_class(cls: dict) -> tuple[list[dict], Counter]:
    n, seed_key = cls["n"], cls["class_id"]
    candidates = []
    for i, (prov, gates) in enumerate(view_circuits(cls)):
        for lang, render in (("qasm", render_qasm), ("python", render_python)):
            candidates.append({"class_id": cls["class_id"], "family": cls["family"], "split": cls["split"],
                               "n": n, "circuit": i, "prov": prov, "lang": lang,
                               "text": render(n, gates, rng_for("style", seed_key, i, lang))})
    reference = unitary(to_qiskit(n, cls["source"]))
    return verify_renderings(n, reference, candidates, cls["kind"] in CLIFFORD_KINDS, cls["source"])


# --------------------------------------------------------------------------- arm C
def arm_c_pairs(views: list[dict], seed: int) -> tuple[list[dict], dict]:
    """For each train rendering, a partner from another class with equal (n, gate count, depth)."""
    buckets: dict[tuple, list[int]] = defaultdict(list)
    train = [i for i, v in enumerate(views) if v["split"] == "train"]
    for i in train:
        buckets[(views[i]["n"], views[i]["gate_count"], views[i]["depth"])].append(i)
    cache: dict[int, np.ndarray] = {}

    def u_of(i: int) -> np.ndarray:
        if i not in cache:
            cache[i] = unitary(parse_rendering(views[i]["lang"], views[i]["text"]))
        return cache[i]

    pairs, unmatched = [], 0
    for i in train:
        v = views[i]
        others = [j for j in buckets[(v["n"], v["gate_count"], v["depth"])] if views[j]["class_id"] != v["class_id"]]
        rng = rng_for("armC", seed, i)
        rng.shuffle(others)
        partner = next((j for j in others if not equivalent(u_of(i), u_of(j))), None)
        if partner is None:
            unmatched += 1
        else:
            pairs.append({"a": i, "b": partner})
    return pairs, {"anchors": len(train), "matched": len(pairs), "unmatched": unmatched,
                   "match_rate": len(pairs) / len(train),
                   "same_family_partner_rate": sum(views[p["a"]]["family"] == views[p["b"]]["family"]
                                                   for p in pairs) / max(1, len(pairs))}


# --------------------------------------------------------------------------- graph and G0
def laplacian_eigenvalues(class_labels: list) -> np.ndarray:
    """All eigenvalues of the normalized Laplacian of one family component given each node's class."""
    labels = np.unique(np.asarray(class_labels), return_inverse=True)[1]
    w = np.where(labels[:, None] == labels[None, :], 1.0, FAMILY_WEIGHT)
    np.fill_diagonal(w, 0.0)
    degree = w.sum(1)
    scale = np.divide(1.0, np.sqrt(degree), out=np.zeros_like(degree), where=degree > 0)
    lap = np.diag((degree > 0).astype(float)) - scale[:, None] * w * scale[None, :]
    return np.linalg.eigvalsh(lap)


def spectrum_report(groups: dict[str, list[str]], k: int = K) -> dict:
    """groups: component key -> class label of each node. Components never share an edge."""
    eig = np.sort(np.concatenate([laplacian_eigenvalues(labels) for _, labels in sorted(groups.items())]))
    sizes = [len(v) for v in groups.values()]
    top = eig[::-1]
    return {
        "nodes": int(sum(sizes)),
        "components": len(sizes),
        "components_size_ge_2": sum(s >= 2 for s in sizes),
        "isolated_nodes": sum(s == 1 for s in sizes),
        "component_size_min_max": [min(sizes), max(sizes)],
        "zero_eigenvalue_multiplicity": int((np.abs(eig) < 1e-8).sum()),
        "k": k,
        "mu_1_to_20_ascending": [float(x) for x in eig[:20]],
        "mu_k": float(eig[k - 1]),
        "mu_k_plus_1": float(eig[k]),
        "literal_mu_k_minus_mu_k_plus_1": float(eig[k - 1] - eig[k]),
        "delta": float(abs(eig[k - 1] - eig[k])),
        "diagnostic_descending": {"mu_k": float(top[k - 1]), "mu_k_plus_1": float(top[k]),
                                  "delta": float(top[k - 1] - top[k])},
    }


def gate_g0(report: dict) -> dict:
    delta_ok = report["delta"] >= DELTA_MIN
    comp_ok = report["components_size_ge_2"] >= MIN_COMPONENTS
    return {"delta_ok": bool(delta_ok), "components_ok": bool(comp_ok), "pass": bool(delta_ok and comp_ok)}


def token_count(text: str) -> int:
    """Proxy tokenizer: words, single punctuation marks. No model tokenizer is specified by the spec."""
    return len(re.findall(r"[A-Za-z]+|\d|[^\sA-Za-z\d]", text))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")


def run(out: Path, seed: int, workers: int, variants=None, per_family=None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    classes, gen_stats = generate_classes(seed, variants, per_family)
    if workers > 1:
        with get_context("spawn").Pool(workers) as pool:
            built = pool.map(build_class, classes, chunksize=8)
    else:
        built = [build_class(c) for c in classes]
    views, stats, kept_classes = [], Counter(), []
    for cls, (kept, s) in zip(classes, built):
        stats += s
        if len({v["circuit"] for v in kept}) < 2:
            stats["classes_dropped_lt2_views"] += 1
            continue
        kept_classes.append(cls)
        views += kept

    split_texts = defaultdict(set)
    for v in views:
        split_texts[v["split"]].add(v["text"])
    overlap = {f"{a}&{b}": len(split_texts[a] & split_texts[b])
               for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    if any(overlap.values()):
        raise RuntimeError(f"splits share renderings: {overlap}")

    pairs, c_stats = arm_c_pairs(views, seed)

    train = [v for v in views if v["split"] == "train"]
    primary, coarse = defaultdict(list), defaultdict(list)
    for v in train:
        primary[v["family"]].append(v["class_id"])
        coarse[v["family"].rsplit("-v", 1)[0]].append(v["class_id"])
    report = spectrum_report(primary)
    g0 = gate_g0(report)

    write_jsonl(out / "classes.jsonl", kept_classes)
    write_jsonl(out / "views.jsonl", views)
    write_jsonl(out / "arm_c_pairs.jsonl", pairs)

    tokens = np.array([token_count(v["text"]) for v in views])
    by_split = {s: {"classes": sum(c["split"] == s for c in kept_classes),
                    "families": len({c["family"] for c in kept_classes if c["split"] == s}),
                    "renderings": sum(v["split"] == s for v in views)} for s in ("train", "val", "test")}
    return {
        "seed": seed,
        "splits": by_split,
        "split_text_overlap": overlap,
        "generator": gen_stats,
        "oracle": {k: v for k, v in sorted(stats.items())},
        "clifford_classes": sum(c["kind"] in CLIFFORD_KINDS for c in kept_classes),
        "arm_c": c_stats,
        "proxy_tokens_per_rendering": {
            "mean": float(tokens.mean()), "p50": float(np.median(tokens)), "p95": float(np.percentile(tokens, 95)),
            "max": int(tokens.max()), "fraction_over_512": float((tokens > 512).mean())},
        "g0": {"primary_family_instance": report, "gate": g0,
               "diagnostic_coarse_family_kind_n": spectrum_report(coarse)},
        "verdict_x31": "G0_PASS" if g0["pass"] else "NOT_RUN (G0 failed: degenerate graph)",
        "data_sha256": {p: sha256_file(out / p) for p in ("classes.jsonl", "views.jsonl", "arm_c_pairs.jsonl")},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True, help="data directory (not in git)")
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args(argv)
    result = run(args.out, args.seed, args.workers)
    args.report.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: result[k] for k in ("splits", "oracle", "arm_c", "proxy_tokens_per_rendering",
                                             "verdict_x31")}, indent=1))
    print(json.dumps(result["g0"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
