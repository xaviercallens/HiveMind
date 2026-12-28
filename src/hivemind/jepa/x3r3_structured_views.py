# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""JEPA-X3 X3R-3 structured-token good-view & hard-sibling-negative generators (CPU, stdlib-only).

Transfers the X3R-2 breakthrough (structured tokens + hard sibling-family negatives, #1327)
beyond the 5-qubit dense-unitary barrier to:
  1. 6..12-qubit Clifford circuits verified by an exact O(n^2) binary symplectic tableau oracle.
  2. Python/C-style guard AST graphs contrasting alpha-equivalent good views against
     1-operator off-by-one / missing-guard CWE sibling negatives.
"""

from __future__ import annotations

import ast
import hashlib
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GATES_1Q = ("H", "S")
GATES_2Q = ("CX", "CZ")


@dataclass(frozen=True)
class GateOp:
    name: str
    qubits: tuple[int, ...]

    def token(self) -> str:
        return f"{self.name}({','.join(str(q) for q in self.qubits)})"


class CliffordTableau:
    """Exact binary symplectic tableau for an n-qubit Clifford unitary (2n Pauli generators)."""

    def __init__(self, n_qubits: int) -> None:
        if n_qubits < 2 or n_qubits > 24:
            raise ValueError(f"n_qubits must be in [2, 24], got {n_qubits}")
        self.n = n_qubits
        # Row i (0..n-1): image of X_i; Row n+i (n..2n-1): image of Z_i.
        self.x = [[1 if r == c else 0 for c in range(n_qubits)] for r in range(2 * n_qubits)]
        self.z = [[1 if r - n_qubits == c else 0 for c in range(n_qubits)] for r in range(2 * n_qubits)]
        self.phase = [0] * (2 * n_qubits)

    def apply(self, op: GateOp) -> None:
        if op.name == "H":
            q = op.qubits[0]
            for r in range(2 * self.n):
                self.phase[r] ^= self.x[r][q] & self.z[r][q]
                self.x[r][q], self.z[r][q] = self.z[r][q], self.x[r][q]
        elif op.name == "S":
            q = op.qubits[0]
            for r in range(2 * self.n):
                self.phase[r] ^= self.x[r][q] & self.z[r][q]
                self.z[r][q] ^= self.x[r][q]
        elif op.name == "CX":
            c, t = op.qubits
            for r in range(2 * self.n):
                self.phase[r] ^= self.x[r][c] & self.z[r][t] & (self.x[r][t] ^ self.z[r][c] ^ 1)
                self.x[r][t] ^= self.x[r][c]
                self.z[r][c] ^= self.z[r][t]
        elif op.name == "CZ":
            c, t = op.qubits
            self.apply(GateOp("H", (t,)))
            self.apply(GateOp("CX", (c, t)))
            self.apply(GateOp("H", (t,)))
        else:
            raise ValueError(f"Unsupported Clifford gate: {op.name}")

    def signature(self) -> str:
        bits = ["".join(str(b) for b in row) for row in self.x + self.z]
        bits.append("".join(str(p) for p in self.phase))
        return hashlib.sha256("|".join(bits).encode("ascii")).hexdigest()


def clifford_signature(n_qubits: int, ops: list[GateOp]) -> str:
    tab = CliffordTableau(n_qubits)
    for op in ops:
        tab.apply(op)
    return tab.signature()


def rewrite_clifford_good_view(n_qubits: int, ops: list[GateOp], rng: random.Random) -> list[GateOp]:
    """Produce a syntactically distinct, tableau-equivalent circuit via exact Clifford identities."""
    out: list[GateOp] = []
    for op in ops:
        if op.name == "CZ" and rng.random() < 0.7:
            c, t = op.qubits
            out.extend([GateOp("H", (t,)), GateOp("CX", (c, t)), GateOp("H", (t,))])
        elif op.name == "CX" and rng.random() < 0.35:
            c, t = op.qubits
            out.extend([GateOp("H", (t,)), GateOp("CZ", (c, t)), GateOp("H", (t,))])
        else:
            out.append(op)
    # Commute adjacent gates acting on disjoint qubits and insert 1 canceling identity pair.
    for i in range(len(out) - 1):
        if set(out[i].qubits).isdisjoint(out[i + 1].qubits) and rng.random() < 0.5:
            out[i], out[i + 1] = out[i + 1], out[i]
    q = rng.randrange(n_qubits)
    pos = rng.randrange(len(out) + 1)
    out[pos:pos] = [GateOp("H", (q,)), GateOp("H", (q,))]
    return out


def mutate_clifford_sibling_negative(n_qubits: int, ops: list[GateOp], rng: random.Random) -> list[GateOp]:
    """Create a hard sibling negative (1-gate perturbation breaking exact tableau equivalence)."""
    base_sig = clifford_signature(n_qubits, ops)
    for _ in range(32):
        cand = list(ops)
        idx = rng.randrange(len(cand))
        op = cand[idx]
        if op.name == "H":
            cand[idx] = GateOp("S", op.qubits)
        elif op.name == "S":
            cand[idx] = GateOp("H", op.qubits)
        elif op.name == "CX":
            cand[idx] = GateOp("CX", (op.qubits[1], op.qubits[0]))
        else:
            cand[idx] = GateOp("CX", op.qubits)
        if clifford_signature(n_qubits, cand) != base_sig:
            return cand
    raise RuntimeError("Failed to generate non-equivalent Clifford sibling negative")


def generate_clifford_x3r3_family(n_qubits: int, depth: int, seed: int) -> dict[str, Any]:
    """Generate one verified (anchor, good_view, sibling_negative) triple for 6..12-qubit Clifford."""
    rng = random.Random(seed)
    ops: list[GateOp] = []
    for _ in range(depth):
        if rng.random() < 0.55:
            c, t = rng.sample(range(n_qubits), 2)
            ops.append(GateOp(rng.choice(GATES_2Q), (c, t)))
        else:
            ops.append(GateOp(rng.choice(GATES_1Q), (rng.randrange(n_qubits),)))
    good = rewrite_clifford_good_view(n_qubits, ops, rng)
    neg = mutate_clifford_sibling_negative(n_qubits, ops, rng)
    sig_anchor = clifford_signature(n_qubits, ops)
    sig_good = clifford_signature(n_qubits, good)
    sig_neg = clifford_signature(n_qubits, neg)
    if sig_anchor != sig_good or sig_anchor == sig_neg:
        raise RuntimeError("Clifford oracle invariant check failed")
    return {
        "domain": "quantum_clifford_6_12q",
        "n_qubits": n_qubits,
        "depth": depth,
        "seed": seed,
        "invariant_sha256": sig_anchor,
        "anchor_tokens": [o.token() for o in ops],
        "good_view_tokens": [o.token() for o in good],
        "sibling_neg_tokens": [o.token() for o in neg],
    }


def ast_structured_tokens(source: str) -> list[str]:
    """Extract alpha-invariant structural AST tokens (node types + operator classes, no var names)."""
    tree = ast.parse(source)
    tokens: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            tokens.append(f"VAR:{type(node.ctx).__name__}")
        elif isinstance(node, ast.Constant):
            tokens.append(f"CONST:{type(node.value).__name__}:{node.value!r}")
        elif isinstance(node, (ast.Compare, ast.BinOp, ast.BoolOp, ast.UnaryOp)):
            tokens.append(type(node).__name__)
        elif isinstance(node, (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq, ast.Add, ast.Sub, ast.And, ast.Or)):
            tokens.append(f"OP:{type(node).__name__}")
        elif isinstance(node, (ast.FunctionDef, ast.If, ast.Return, ast.Subscript)):
            tokens.append(type(node).__name__)
    return tokens


def generate_security_ast_sibling_pair(bound: int) -> dict[str, Any]:
    """Generate a CWE-125 bounds-guard AST good-view pair vs 1-operator off-by-one sibling negative."""
    safe_a = f"def read_elem(buf, idx):\n    if 0 <= idx and idx < {bound}:\n        return buf[idx]\n    return None\n"
    safe_b = f"def fetch_item(arr, pos):\n    if 0 <= pos and pos < {bound}:\n        return arr[pos]\n    return None\n"
    buggy = f"def read_elem(buf, idx):\n    if 0 <= idx and idx <= {bound}:\n        return buf[idx]\n    return None\n"
    return {
        "domain": "security_cwe125_ast",
        "bound": bound,
        "anchor_tokens": ast_structured_tokens(safe_a),
        "good_view_tokens": ast_structured_tokens(safe_b),
        "sibling_neg_tokens": ast_structured_tokens(buggy),
    }


def token_jaccard(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / max(1, len(sa | sb))


def export_x3r3_jsonl(out_path: Path, track: str, n_train: int = 300, n_test: int = 100, seed: int = 20261228) -> dict[str, Any]:
    """Export disjoint train/test structured-token triples JSONL for ``scripts/jepax3_x3r3_train.py``."""
    import json

    rows: list[dict[str, Any]] = []
    for idx in range(n_train + n_test):
        split = "train" if idx < n_train else "test"
        if track == "clifford":
            nq = 6 + (idx % 7)  # 6..12 qubits
            rec = generate_clifford_x3r3_family(n_qubits=nq, depth=12 + (idx % 5), seed=seed + idx * 17)
            fid = f"clifford-q{nq}-{idx:05d}"
        elif track == "security_ast":
            rec = generate_security_ast_sibling_pair(bound=16 + idx * 3)
            fid = f"cwe125-b{16 + idx * 3}-{idx:05d}"
        else:
            raise ValueError(f"Unsupported track: {track!r} (expected 'clifford' or 'security_ast')")
        rows.append({"family_id": fid, "split": split, "anchor_tokens": rec["anchor_tokens"],
                     "good_view_tokens": rec["good_view_tokens"], "sibling_neg_tokens": rec["sibling_neg_tokens"]})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = "\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n"
    out_path.write_text(payload, encoding="utf-8")
    return {"track": track, "n_train": n_train, "n_test": n_test, "sha256": hashlib.sha256(payload.encode()).hexdigest()}


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json

    ap = argparse.ArgumentParser(description="Export JEPA-X3 X3R-3 structured-token JSONL dataset")
    ap.add_argument("--track", choices=("clifford", "security_ast"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-train", type=int, default=300)
    ap.add_argument("--n-test", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261228)
    a = ap.parse_args(argv)
    print(json.dumps(export_x3r3_jsonl(a.out, a.track, a.n_train, a.n_test, a.seed)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

