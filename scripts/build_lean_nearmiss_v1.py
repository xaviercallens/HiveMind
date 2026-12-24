#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Lean 4 near-miss candidate builder ``candidates_lean_v1`` (CPU only; pre-registration §4.1, draft PR #1264).

Rules (``docs/E_LEAN_RUST_EXTENSION_PREREGISTRATION.md`` §4.1):
- source: kernel-verified pairs of the 2026-12-20 corpus (PR #1234), proof 40-400 chars, >= 4 static mutation sites and
  >= 2 static rewrite sites (the inventory's counters); one theorem per file group, seeded hash order (20261222);
- clusters = file groups; corpus ``train`` -> train + inner-val, corpus ``eval`` + ``holdout`` -> held-out, Mathlib never
  held out; the corpus split is file- and statement-disjoint, so cluster disjointness is inherited;
- candidates: the verbatim original proof is never a candidate. Rewrites (hypothesis rename, ``simp [...]`` permutation,
  ``;``/newline reflow, ``exact``/``refine``) are the would-be positives; a mutation on top of a random rewrite
  (sibling-name swap, numeral +-1, closing-tactic swap, line deletion, hypothesis-argument swap) the would-be negatives;
- the Lean kernel is the only authority: error-free with standard axioms -> label 1, any error -> label 0 (error class
  recorded), timeout / abnormal exit / ``sorry`` warning / non-standard axioms / error only at the ``#print`` line ->
  dropped. The original declaration is re-checked in every file as a positive control; if it is not verified the whole
  group is dropped;
- assembly: parse/name-resolution negatives capped at 25 % per split, v3 length windows (0.9, k <= 4 train/val,
  k <= 8 held-out), raw length-only AUROC in [0.40, 0.60] on every split or the build FAILS, leakage audit, manifest.

Stages (each resumable / re-runnable):
  plan      stream the corpus once, write ``plan.jsonl`` (+ sha256) with one selected theorem per file group
  label     per group: candidates -> one truncated copy of the source file -> ``lean --json`` in the source's own
            pre-built env; one JSONL row per group, flushed + fsynced; groups already in ``labels.jsonl`` are skipped
  assemble  windows, caps, splits, audits, manifest (fast, deterministic, no Lean)

Run detached (see the pre-registration amendment of 2026-12-23)::

  systemd-run --user --unit=lean-nearmiss-build --collect -p CPUAffinity=2-7 -p Nice=19 -p IOSchedulingClass=idle \
    -p MemoryMax=14G -p RuntimeMaxSec=21600 -E CUDA_VISIBLE_DEVICES= -E PYTHONHASHSEED=0 \
    -E PATH=$HOME/.elan/bin:/usr/bin:/bin <venv python> scripts/build_lean_nearmiss_v1.py --stage all \
    --deadline 2026-12-23T23:30:00+00:00

No GPU, no model, no network. Never writes under ``/opt/hivemind/t4/`` or into the corpus directory.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import re
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

DATA_ROOT = Path("/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa")
CORPUS = DATA_ROOT / "lean4_large_corpus_20261220"
DEFAULT_OUT = DATA_ROOT / "lean_nearmiss_v1"
PROTECTED = "/opt/hivemind/t4"
SCHEMA = "hivemind.jepa_x2.candidates_lean_v1/1"
GEN_VERSION = 1

SEED = 20261222
PROOF_CHARS = (40, 400)
MAX_POS = 12
MAX_NEG = 12
EASY_CAP = 0.25
LEN_WINDOW = 0.90
K_TRAIN = 4
K_HELDOUT = 8
AUROC_BAND = (0.40, 0.60)
HELDOUT_CLUSTER_TARGET = 64
HELDOUT_ITEM_TARGET = 400  # a target only (E1 reported only since 2026-12-23), never a build failure
VAL_MIN_CLUSTERS = 16
VAL_TARGET_POS = 60
TRAIN_FLOOR = 40
LINK_JACCARD = 0.70
TOKEN_BUDGET = 480
SUFFIX = "_hmnm"  # candidate declaration suffix (no corpus name contains it; checked per file)

CLOSERS = ("linarith", "nlinarith", "omega", "norm_num", "simp", "ring", "positivity", "decide", "aesop")
STATUS_POS = "verified"

class Refused(RuntimeError):
    pass


# --------------------------------------------------------------------------------------------------- small helpers


def now_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()  # noqa: UP017 - py3.10


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hkey(*parts: Any) -> str:
    return hashlib.sha256(":".join(str(p) for p in parts).encode("utf-8")).hexdigest()


def guard_out(path: Path) -> None:
    r = str(Path(path).expanduser().resolve())
    if r == PROTECTED or r.startswith(PROTECTED + "/"):
        raise Refused(f"output {r} touches protected {PROTECTED}/")
    if r == str(CORPUS) or r.startswith(str(CORPUS) + "/"):
        raise Refused(f"output {r} is inside the read-only corpus directory")


def append_fsync(path: Path, row: Mapping[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def jsonl_bytes(rows: Iterable[Mapping[str, Any]]) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode("utf-8")


def read_jsonl(p: Path) -> list[dict[str, Any]]:
    if not p.is_file():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def log(out: Path, msg: str) -> None:
    line = f"{now_utc()} {msg}"
    print(line, flush=True)
    with open(out / "run.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


# --------------------------------------------------------------------------------------------------- lexing helpers

_ID_CH = r"A-Za-z0-9_'!?\u00c0-\u024f\u0370-\u03ff\u1d00-\u1dbf\u2080-\u209c\u2100-\u214f"
_IDENT_RE = re.compile(r"(?<![" + _ID_CH + r".])[A-Za-z_\u00c0-\u024f\u0370-\u03ff][" + _ID_CH + r"]*(?:\.[A-Za-z_\u0370-\u03ff][" + _ID_CH + r"]*)*")
_NUM_RE = re.compile(r"(?<![A-Za-z_.0-9'\u2080-\u2089])\d+(?![.\d\u2080-\u2089A-Za-z_])")
_HYP_RE = re.compile(r"\b(?:intro|intros|rintro|obtain|have|fun)\s+⟨?\s*([a-z][A-Za-z0-9_']*)")
_SIMP_LIST_RE = re.compile(r"(simp(?:_all|a)?(?: only)?\s*\[)([^\]]*)(\])")
_BINDER_RE = re.compile(r"[({\[⦃]\s*([A-Za-z_][A-Za-z0-9_' ]*?)\s*:")
_RESERVED = {"by", "fun", "have", "show", "from", "at", "with", "using", "only", "this", "intro", "exact", "refine",
             "apply", "simp", "rw", "obtain", "rintro", "intros", "calc", "match", "let", "if", "then", "else", "do",
             "in", "def", "theorem", "lemma", "Type", "Prop", "Sort", "rfl", "fun_prop"}

SWAP_PAIRS = (("add", "mul"), ("left", "right"), ("le", "lt"), ("zero", "one"), ("pos", "neg"), ("sub", "add"),
              ("min", "max"), ("inl", "inr"), ("mp", "mpr"), ("succ", "pred"))
_TACTIC_RE = re.compile(r"\b(left|right|constructor|exact|apply|linarith|omega|simp|ring|norm_num|positivity)\b")


def word_sub(text: str, name: str, new: str) -> str:
    pat = re.compile(r"(?<![" + _ID_CH + r".])" + re.escape(name) + r"(?![" + _ID_CH + r"])")
    return pat.sub(new, text)


def split_top_commas(s: str) -> list[str]:
    out, depth, cur = [], 0, []
    for ch in s:
        if ch in "([{⟨":
            depth += 1
        elif ch in ")]}⟩":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur))
    return out


def lean_negative_sites(proof: str) -> int:
    """Same static counter as ``scripts/lean_rust_extension_inventory.py`` (eligibility only; the kernel labels)."""
    import lean_rust_extension_inventory as inv

    return inv.lean_negative_sites(proof)


def lean_positive_sites(proof: str) -> int:
    import lean_rust_extension_inventory as inv

    return inv.lean_positive_sites(proof)


# --------------------------------------------------------------------------------------------------- rewrites


def signature_names(sig: str) -> set[str]:
    names: set[str] = set()
    for grp in _BINDER_RE.findall(sig):
        names |= set(grp.split())
    return names


def hyp_names(proof: str, sig: str) -> list[str]:
    taken = signature_names(sig)
    return sorted({h for h in _HYP_RE.findall(proof) if h not in taken and h not in _RESERVED and h != "_"})


def rewrite_sites(proof: str, sig: str) -> list[tuple[str, int]]:
    """Atomic surface rewrites available on ``proof``: (op, site index)."""
    sites: list[tuple[str, int]] = []
    for k, _ in enumerate(hyp_names(proof, sig)):
        sites.append(("rename", k))
    for k, m in enumerate(_SIMP_LIST_RE.finditer(proof)):
        if len([x for x in split_top_commas(m.group(2)) if x.strip()]) >= 2:
            sites.append(("simp_perm", k))
    for k, _ in enumerate(_semicolon_sites(proof)):
        sites.append(("split_semicolon", k))
    for k, _ in enumerate(_join_sites(proof)):
        sites.append(("join_lines", k))
    for k, _ in enumerate(re.finditer(r"\bexact\s", proof)):
        sites.append(("exact_to_refine", k))
    for k, m in enumerate(re.finditer(r"\brefine\s", proof)):
        sites.append(("refine_to_exact", k))
    return sites


def _semicolon_sites(proof: str) -> list[tuple[int, int]]:
    """(line index, char offset in line) of a top-level ``; `` inside a tactic line (not ``<;>``)."""
    out = []
    for li, line in enumerate(proof.split("\n")):
        depth = 0
        for ci, ch in enumerate(line):
            if ch in "([{⟨":
                depth += 1
            elif ch in ")]}⟩":
                depth -= 1
            elif (ch == ";" and depth == 0 and line[max(0, ci - 1):ci] != "<" and line[ci + 1:ci + 2] != ">"
                  and line[:ci].strip() and line[ci + 1:].strip() and li > 0):
                out.append((li, ci))
    return out


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _join_sites(proof: str) -> list[int]:
    """Line indices i such that lines i and i+1 are consecutive tactic lines at the same indentation."""
    lines = proof.split("\n")
    out = []
    for i in range(1, len(lines) - 1):
        a, b = lines[i], lines[i + 1]
        if a.strip() and b.strip() and _indent(a) == _indent(b) and not a.rstrip().endswith((",", "=>", "by", "·", "<;>")) \
                and not b.lstrip().startswith(("·", "|", "_", "<;>", "calc", "--")) and "--" not in a and "--" not in b:
            out.append(i)
    return out


def apply_rewrite(proof: str, sig: str, op: str, k: int, rng: random.Random) -> str:
    if op == "rename":
        names = hyp_names(proof, sig)
        if k >= len(names):
            return proof
        old = names[k]
        new = f"{old}_{rng.choice('abcdefgh')}{rng.randrange(10)}"
        return word_sub(proof, old, new)
    if op == "simp_perm":
        ms = list(_SIMP_LIST_RE.finditer(proof))
        if k >= len(ms):
            return proof
        m = ms[k]
        items = [x.strip() for x in split_top_commas(m.group(2)) if x.strip()]
        perm = items[:]
        for _ in range(8):
            rng.shuffle(perm)
            if perm != items:
                break
        if perm == items:
            perm = items[1:] + items[:1]
        return proof[:m.start(2)] + ", ".join(perm) + proof[m.end(2):]
    if op == "split_semicolon":
        ss = _semicolon_sites(proof)
        if k >= len(ss):
            return proof
        li, ci = ss[k]
        lines = proof.split("\n")
        line = lines[li]
        lines[li:li + 1] = [line[:ci].rstrip(), " " * _indent(line) + line[ci + 1:].lstrip()]
        return "\n".join(lines)
    if op == "join_lines":
        js = _join_sites(proof)
        if k >= len(js):
            return proof
        i = js[k]
        lines = proof.split("\n")
        lines[i:i + 2] = [lines[i].rstrip() + "; " + lines[i + 1].strip()]
        return "\n".join(lines)
    if op in ("exact_to_refine", "refine_to_exact"):
        a, b = ("exact", "refine") if op == "exact_to_refine" else ("refine", "exact")
        ms = list(re.finditer(rf"\b{a}\s", proof))
        if k >= len(ms):
            return proof
        m = ms[k]
        return proof[:m.start()] + b + proof[m.start() + len(a):]
    raise ValueError(op)


# --------------------------------------------------------------------------------------------------- mutations


def mutation_sites(proof: str, sig: str) -> list[tuple[str, int]]:
    sites: list[tuple[str, int]] = []
    for k, _ in enumerate(_swap_sites(proof)):
        sites.append(("name_swap", k))
    for k, m in enumerate(_NUM_RE.finditer(proof)):
        sites.append(("num_plus", k))
        if int(m.group(0)) > 0:
            sites.append(("num_minus", k))
    lines = proof.split("\n")
    nonempty = [i for i, x in enumerate(lines) if x.strip()]
    if nonempty:
        last = lines[nonempty[-1]].strip()
        if _closer_of(last):
            for k, _ in enumerate(c for c in CLOSERS if c != _closer_of(last)):
                sites.append(("closer_swap", k))
    if len(nonempty) >= 3:
        for k, _ in enumerate(nonempty[1:]):
            sites.append(("delete_line", k))
    for k, _ in enumerate(_arg_swap_sites(proof, sig)):
        sites.append(("arg_swap", k))
    return sites


def _closer_of(line: str) -> str | None:
    """The closing tactic of a last line that is one closer call (``ring``, ``simp [..]``, ``linarith [..]``), else None."""
    m = re.fullmatch(r"(" + "|".join(CLOSERS) + r")(?:\s+only)?(?:\s*\[[^\]]*\])?", line.strip())
    return m.group(1) if m else None


def _swap_sites(proof: str) -> list[tuple[int, int, str]]:
    """(start, end, replacement) for one sibling-name swap inside an identifier."""
    out = []
    for m in _IDENT_RE.finditer(proof):
        tok = m.group(0)
        parts = re.split(r"([._])", tok)
        for pi, part in enumerate(parts):
            for a, b in SWAP_PAIRS:
                for x, y in ((a, b), (b, a)):
                    if part == x:
                        new = parts[:pi] + [y] + parts[pi + 1:]
                        out.append((m.start(), m.end(), "".join(new)))
    seen, uniq = set(), []
    for s in out:
        if s not in seen:
            seen.add(s)
            uniq.append(s)
    return uniq


def _arg_swap_sites(proof: str, sig: str) -> list[tuple[int, int, str]]:
    hyps = signature_names(sig) | set(_HYP_RE.findall(proof))
    hyps = {h for h in hyps if h not in _RESERVED and h != "_"}
    out = []
    pat = re.compile(r"(?<![" + _ID_CH + r".])([A-Za-z_][" + _ID_CH + r"]*) +([A-Za-z_][" + _ID_CH + r"]*)(?![" + _ID_CH + r".])")
    for m in pat.finditer(proof):
        a, b = m.group(1), m.group(2)
        if a in hyps and b in hyps and a != b:
            out.append((m.start(), m.end(), f"{b} {a}"))
    return out


def apply_mutation(proof: str, sig: str, op: str, k: int, rng: random.Random) -> str:
    if op == "name_swap":
        ss = _swap_sites(proof)
        if k >= len(ss):
            return proof
        a, b, new = ss[k]
        return proof[:a] + new + proof[b:]
    if op in ("num_plus", "num_minus"):
        ms = list(_NUM_RE.finditer(proof))
        if k >= len(ms):
            return proof
        m = ms[k]
        n = int(m.group(0)) + (1 if op == "num_plus" else -1)
        return proof[:m.start()] + str(n) + proof[m.end():]
    if op == "closer_swap":
        lines = proof.split("\n")
        idx = [i for i, x in enumerate(lines) if x.strip()][-1]
        line = lines[idx]
        head = _closer_of(line.strip())
        others = [c for c in CLOSERS if c != head]
        if not head or k >= len(others):
            return proof
        lines[idx] = " " * _indent(line) + others[k]  # the whole closing tactic (and its arguments) is replaced
        return "\n".join(lines)
    if op == "delete_line":
        lines = proof.split("\n")
        nonempty = [i for i, x in enumerate(lines) if x.strip()][1:]
        if k >= len(nonempty):
            return proof
        del lines[nonempty[k]]
        return "\n".join(lines)
    if op == "arg_swap":
        ss = _arg_swap_sites(proof, sig)
        if k >= len(ss):
            return proof
        a, b, new = ss[k]
        return proof[:a] + new + proof[b:]
    raise ValueError(op)


def generate_candidates(sig: str, proof: str, pair_id: str, seed: int = SEED) -> list[dict[str, Any]]:
    """Deterministic rewrite (``kind="rewrite"``) and mutant (``kind="mutant"``) candidates; never the original text."""
    rng = random.Random(f"{seed}:{pair_id}")
    rsites = rewrite_sites(proof, sig)
    combos: list[tuple[tuple[str, int], ...]] = [(s,) for s in rsites]
    pairs = [(a, b) for i, a in enumerate(rsites) for b in rsites[i + 1:] if a[0] != b[0] or a[1] != b[1]]
    rng.shuffle(combos)
    rng.shuffle(pairs)
    seen = {proof}
    rewrites: list[dict[str, Any]] = []
    for combo in combos + pairs:
        if len(rewrites) >= MAX_POS:
            break
        text = proof
        for op, k in combo:
            text = apply_rewrite(text, sig, op, k, rng)
        if text in seen or not text.strip():
            continue
        seen.add(text)
        rewrites.append({"kind": "rewrite", "ops": [f"{op}#{k}" for op, k in combo], "mutation": None, "proof": text})
    mutants: list[dict[str, Any]] = []
    if rewrites:
        for _ in range(8 * MAX_NEG):
            if len(mutants) >= MAX_NEG:
                break
            base = rng.choice(rewrites)
            msites = mutation_sites(base["proof"], sig)
            if not msites:
                continue
            kinds = sorted({op for op, _ in msites})
            kind = kinds[len(mutants) % len(kinds)] if rng.random() < 0.7 else rng.choice(kinds)
            op, k = rng.choice([s for s in msites if s[0] == kind])
            text = apply_mutation(base["proof"], sig, op, k, rng)
            if text in seen or not text.strip():
                continue
            seen.add(text)
            mutants.append({"kind": "mutant", "ops": list(base["ops"]), "mutation": f"{op}#{k}", "proof": text})
    out = rewrites + mutants
    for i, c in enumerate(out):
        c["k"] = i
    return out


# --------------------------------------------------------------------------------------------------- check file

_ATTR_PREFIX_RE = re.compile(r"^\s*@\[")
_DOC_PREFIX_RE = re.compile(r"^\s*/--.*?-/\s*", re.DOTALL)
_HEAD_RE = re.compile(r"^((?:(?:private|protected|noncomputable|nonrec)\s+)*(?:theorem|lemma)\s+)(\S+)")


def strip_attributes(sig: str) -> str:
    s = _DOC_PREFIX_RE.sub("", sig, count=1)
    while _ATTR_PREFIX_RE.match(s):
        i = s.index("@[") + 2
        depth = 1
        while i < len(s) and depth:
            depth += {"[": 1, "]": -1}.get(s[i], 0)
            i += 1
        s = s[i:].lstrip()
    return s


def candidate_signature(sig: str, decl_name: str, k: int) -> tuple[str, str]:
    s = strip_attributes(sig)
    m = _HEAD_RE.match(s)
    if not m or m.group(2) != decl_name:
        raise Refused(f"cannot rename declaration head of {decl_name!r}: {s[:80]!r}")
    new = f"{decl_name}{SUFFIX}{k}"
    return m.group(1) + new + s[m.end(2):], new


def build_check_text(text: str, rec: Mapping[str, Any], cands: Sequence[Mapping[str, Any]]) -> tuple[str, dict[str, dict[str, int]]]:
    """File prefix up to the original declaration, the original (control, re-checked) and the candidates; truncated.

    Each block is ``decl\\n\\nset_option pp.fullNames true in\\n#print axioms <name>\\n``; returns the line map
    {key: {first, last, print}} with key ``"orig"`` or ``"c<k>"``.
    """
    if SUFFIX in text:
        raise Refused(f"suffix {SUFFIX} already occurs in the source file")
    a, _b = rec["span"]
    prefix = text[:a]
    if prefix and not prefix.endswith("\n"):
        prefix += "\n"
    out = [prefix]
    line = 1 + prefix.count("\n")
    lines: dict[str, dict[str, int]] = {}

    def block(key: str, decl: str, name: str) -> None:
        nonlocal line
        first = line
        last = line + decl.count("\n")
        lines[key] = {"first": first, "last": last, "print": last + 3}
        out.append(f"{decl}\n\nset_option pp.fullNames true in\n#print axioms {name}\n\n")
        line = last + 5

    block("orig", f"{rec['theorem_signature']} := {rec['proof_term']}", rec["decl_name"])
    for c in cands:
        sig, name = candidate_signature(rec["theorem_signature"], rec["decl_name"], int(c["k"]))
        block(f"c{c['k']}", f"{sig} := {c['proof']}", name)
    return "".join(out), lines


_AXIOMS_MSG_RE = re.compile(r"depends on axioms:\s*\[(?P<ax>[^\]]*)\]")
STANDARD_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
_NAME_ERR_RE = re.compile(r"unknown (identifier|constant|namespace|declaration)|invalid field|invalid dotted identifier"
                          r"|unknown tactic", re.IGNORECASE)
_PARSE_ERR_RE = re.compile(r"^(unexpected |expected |unterminated |missing )|unexpected token|unexpected identifier", re.IGNORECASE)


def error_class(errors: Sequence[str]) -> str:
    first = errors[0] if errors else ""
    if _PARSE_ERR_RE.search(first):
        return "parse"
    if _NAME_ERR_RE.search(first):
        return "name"
    return "semantic"


def judge_blocks(messages: Sequence[Mapping[str, Any]], lines: Mapping[str, Mapping[str, int]], *,
                 returncode: int | None) -> dict[str, dict[str, Any]]:
    """Per-block verdicts. Errors from ``first`` to ``print - 1`` (the ``set_option`` line, where a parse error of a
    truncated proof is reported) belong to the block; an error at the ``#print`` line alone -> ``print_only_error``."""
    out: dict[str, dict[str, Any]] = {}
    for key, ln in lines.items():
        errs: list[str] = []
        print_errs: list[str] = []
        sorry = False
        axioms: list[str] | None = None
        for m in messages:
            pl = int((m.get("pos") or {}).get("line", 0))
            sev = m.get("severity", "")
            data = str(m.get("data", ""))
            if ln["first"] <= pl <= ln["print"] - 1:
                if sev == "error":
                    errs.append(data[:300])
                elif "declaration uses 'sorry'" in data:
                    sorry = True
            elif pl == ln["print"]:
                if sev == "error":
                    print_errs.append(data[:200])
                elif "does not depend on any axioms" in data:
                    axioms = []
                else:
                    mm = _AXIOMS_MSG_RE.search(data)
                    if mm:
                        axioms = [x.strip() for x in mm.group("ax").split(",") if x.strip()]
        if returncode is None:
            v: dict[str, Any] = {"status": "timeout"}
        elif returncode not in (0, 1):
            v = {"status": "abnormal_exit", "returncode": returncode}
        elif errs:
            v = {"status": "error", "error_class": error_class(errs), "errors": errs[:3]}
        elif print_errs:
            v = {"status": "print_only_error", "errors": print_errs[:2]}
        elif sorry:
            v = {"status": "sorry_warning"}
        elif axioms is None:
            v = {"status": "no_axiom_report"}
        elif not set(axioms) <= STANDARD_AXIOMS:
            v = {"status": "nonstandard_axioms", "axioms": axioms}
        else:
            v = {"status": STATUS_POS}
        out[key] = v
    return out


def label_of_status(status: str) -> int | None:
    return 1 if status == STATUS_POS else 0 if status == "error" else None


# --------------------------------------------------------------------------------------------------- prompt


_HEADER_LINE_RE = re.compile(r"^(import|open|namespace|section|variable|universe|noncomputable section|end)\b")


def file_prompt(prefix: str, sig: str) -> str:
    """The file's ``import``/``open``/``namespace``/``section``/``variable``/``universe``/``end`` lines + the signature."""
    from hivemind.jepa.lean4_large_corpus import block_comment_ranges

    ranges = block_comment_ranges(prefix)
    kept, pos = [], 0
    for line in prefix.split("\n"):
        start = pos
        pos += len(line) + 1
        if _HEADER_LINE_RE.match(line) and not any(a <= start < b for a, b in ranges):
            kept.append(line.rstrip())
    return "\n".join(kept + [strip_attributes(sig)])


# --------------------------------------------------------------------------------------------------- plan


def is_mathlib(source: str) -> bool:
    return source.startswith("mathlib")


def eligible(rec: Mapping[str, Any]) -> bool:
    p = rec["proof_term"]
    return PROOF_CHARS[0] <= len(p) <= PROOF_CHARS[1] and lean_negative_sites(p) >= 4 and lean_positive_sites(p) >= 2


def select_per_group(recs: Iterable[Mapping[str, Any]], seed: int = SEED) -> dict[str, dict[str, Any]]:
    """One eligible record per group: the smallest ``sha256(seed:pair_id)``; held-out groups exclude Mathlib."""
    best: dict[str, tuple[str, dict[str, Any]]] = {}
    for r in recs:
        if r["split"] in ("eval", "holdout") and is_mathlib(r["source"]):
            continue
        if not eligible(r):
            continue
        key = hkey(seed, "select", r["pair_id"])
        g = r["group"]
        if g not in best or key < best[g][0]:
            best[g] = (key, dict(r))
    return {g: v[1] for g, v in sorted(best.items())}


def queue_order(plan: Sequence[Mapping[str, Any]], seed: int = SEED) -> list[dict[str, Any]]:
    """Held-out (corpus eval + holdout) groups first, then train; inside each, env by env (one Mathlib build stays
    in the page cache), seeded hash order inside an env."""
    def key(r: Mapping[str, Any]) -> tuple[int, str, str]:
        return (0 if r["split"] in ("eval", "holdout") else 1, str(r.get("env") or ""), hkey(seed, "queue", r["group"]))

    return [dict(r) for r in sorted(plan, key=key)]


def stage_plan(out: Path, corpus: Path, log_to: Path) -> Path:
    plan_p = out / "plan.jsonl"
    if plan_p.is_file():
        log(log_to, f"plan: exists ({sha256_file(plan_p)[:12]}), not rebuilt")
        return plan_p
    from hivemind.jepa.lean4_large_corpus import default_sources

    verified: set[str] = set()
    for line in (corpus / "verification" / "results.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        for pid, v in (r.get("verdicts") or {}).items():
            if v.get("status") == "verified":
                verified.add(pid)
    pid_re = re.compile(r'"pair_id": "([0-9a-f]+)"')
    recs = []
    for split in ("train", "eval", "holdout"):
        for line in (corpus / "corpus" / f"{split}.jsonl").open(encoding="utf-8"):
            m = pid_re.search(line)
            if m and m.group(1) in verified:
                r = json.loads(line)
                recs.append({k: r[k] for k in ("pair_id", "group", "split", "source", "relpath", "span", "decl_name",
                                               "theorem_signature", "proof_term", "file_sha256", "statement_sha256")})
    sel = select_per_group(recs)
    spec = {s.name: s for s in default_sources()}
    for r in sel.values():
        s = spec[r["source"]]
        r["env"] = s.verify_env
        r["file_path"] = str(s.root / r["relpath"])
    rows = queue_order(list(sel.values()))
    write_atomic(plan_p, jsonl_bytes(rows))
    c = collections.Counter((r["split"], "mathlib" if is_mathlib(r["source"]) else "other") for r in rows)
    log(log_to, f"plan: {len(recs)} verified records, {len(rows)} groups {dict(sorted(c.items()))}, sha {sha256_file(plan_p)[:12]}")
    return plan_p


# --------------------------------------------------------------------------------------------------- label


def mem_available_gb() -> float:
    from hivemind.jepa.lean4_large_corpus import mem_available_gb as m

    return m()


def label_group(rec: Mapping[str, Any], workdir: Path, *, timeout_s: float, run=None) -> dict[str, Any]:
    """Generate, check and judge one group. ``run(lean, lean_path, text)`` is injectable for tests."""
    from hivemind.jepa.lean4_large_corpus import (
        VERIFY_ENVS,
        env_lean_path,
        parse_lean_json,
        run_lean_check,
        toolchain_bin,
    )

    base = {"group": rec["group"], "pair_id": rec["pair_id"], "split": rec["split"], "source": rec["source"],
            "env": rec["env"], "gen_version": GEN_VERSION, "checked_utc": now_utc()}
    try:
        raw = Path(rec["file_path"]).read_bytes()
    except OSError as exc:
        return {**base, "group_status": "source_missing", "detail": repr(exc)[:200], "candidates": []}
    if sha256_bytes(raw) != rec["file_sha256"]:
        return {**base, "group_status": "source_changed", "candidates": []}
    text = raw.decode("utf-8", errors="replace")
    cands = generate_candidates(rec["theorem_signature"], rec["proof_term"], rec["pair_id"])
    if not cands:
        return {**base, "group_status": "no_candidates", "candidates": []}
    try:
        check_text, lines = build_check_text(text, rec, cands)
    except Refused as exc:
        return {**base, "group_status": "refused", "detail": str(exc)[:200], "candidates": []}
    prompt = file_prompt(text[: rec["span"][0]], rec["theorem_signature"])
    if run is None:
        env = VERIFY_ENVS[rec["env"]]
        rc, outp, secs = run_lean_check(toolchain_bin(env["toolchain"]), env_lean_path(env), check_text,
                                        timeout_s=timeout_s, memory_mb=0, workdir=workdir)
    else:
        rc, outp, secs = run(check_text)
    verdicts = judge_blocks(parse_lean_json(outp), lines, returncode=rc)
    ctrl = verdicts.pop("orig")
    rows = []
    for c in cands:
        v = verdicts[f"c{c['k']}"]
        rows.append({**c, **v, "label": label_of_status(v["status"])})
    return {**base, "group_status": "ok" if ctrl["status"] == STATUS_POS else "control_failed", "control": ctrl,
            "returncode": rc, "seconds": round(secs, 1), "n_candidates": len(cands), "prompt": prompt,
            "statement_sha256": rec["statement_sha256"], "check_sha256": sha256_bytes(check_text.encode()),
            "candidates": rows}


def stage_label(out: Path, args: argparse.Namespace, *, run=None) -> None:
    plan_p = out / "plan.jsonl"
    plan_sha = sha256_file(plan_p)
    state_p = out / "label_state.json"
    if state_p.is_file():
        st = json.loads(state_p.read_text())
        if st["plan_sha256"] != plan_sha or st["gen_version"] != GEN_VERSION:
            raise Refused("label refused: plan.jsonl or generator version differs from the one labels were made with")
    else:
        write_atomic(state_p, json.dumps({"plan_sha256": plan_sha, "gen_version": GEN_VERSION, "seed": SEED,
                                          "started_utc": now_utc(), "git_head": args.git_head}, indent=1).encode())
    plan = read_jsonl(plan_p)
    if args.max_groups:
        plan = plan[: args.max_groups]
    labels_p = out / "labels.jsonl"
    done = {r["group"] for r in read_jsonl(labels_p)}
    queue = [r for r in plan if r["group"] not in done]
    deadline = datetime.fromisoformat(args.deadline).timestamp() if args.deadline else float("inf")
    log(out, f"label: {len(queue)} groups queued ({len(done)} done), workers<={args.workers}, "
             f"start a lean only if MemAvailable >= {args.min_mem_gb} GB")
    if run is None and queue:
        from hivemind.jepa.lean4_large_corpus import run_kernel_controls

        ctl_p = out / "kernel_controls.json"
        ctl = json.loads(ctl_p.read_text()) if ctl_p.is_file() else {}
        for env in sorted({r["env"] for r in queue}):
            if not ctl.get(env, {}).get("passed"):
                while mem_available_gb() < args.min_mem_gb:
                    time.sleep(30)
                ctl[env] = run_kernel_controls(env, out / "work")
                write_atomic(ctl_p, json.dumps(ctl, indent=1, sort_keys=True).encode())
                log(out, f"kernel controls {env}: {ctl[env]['verdicts']} passed={ctl[env]['passed']}")
            if not ctl[env]["passed"]:  # fail closed for that env only (as the corpus driver does)
                queue = [r for r in queue if r["env"] != env]
                log(out, f"label: env {env} dropped (kernel controls failed); its groups are not labelled")
    work = out / "work"
    margin = args.file_timeout_s + 30
    n = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        inflight: set[Future] = set()
        qi = 0
        while qi < len(queue) or inflight:
            while qi < len(queue) and len(inflight) < args.workers and time.time() + margin < deadline:
                if run is None and mem_available_gb() < args.min_mem_gb:
                    break
                inflight.add(ex.submit(label_group, queue[qi], work, timeout_s=args.file_timeout_s, run=run))
                qi += 1
                if run is None and len(inflight) < args.workers and qi < len(queue):
                    time.sleep(20)  # let the new lean reach its import peak before the memory gate is read again
            if not inflight:
                if time.time() + margin >= deadline or qi >= len(queue):
                    break
                time.sleep(30)
                continue
            fin, inflight = wait(inflight, timeout=60, return_when=FIRST_COMPLETED)
            for f in fin:
                try:
                    row = f.result()
                except Exception as exc:  # noqa: BLE001 - nothing recorded for this group; it is retried on resume
                    log(out, f"label: worker exception {exc!r}")
                    continue
                append_fsync(labels_p, row)
                n += 1
                c = collections.Counter(x["status"] for x in row["candidates"])
                log(out, f"label: {n} {row['split']} {row['group']} {row['group_status']} {row.get('seconds')}s {dict(c)}")
    log(out, f"label: stopped, {n} groups this run, {len(queue) - n} not done")


# --------------------------------------------------------------------------------------------------- assemble


def shingles(text: str, k: int = 5) -> set[str]:
    s = re.sub(r"\s+", " ", text)
    return {s[i:i + k] for i in range(max(1, len(s) - k + 1))}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / max(1, len(a | b))


def raw_length_auroc(items: Sequence[Mapping[str, Any]]) -> float | None:
    pos = [len(i["code"]) for i in items if i["label"] == 1]
    neg = [len(i["code"]) for i in items if i["label"] == 0]
    if not pos or not neg:
        return None
    u = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return u / (len(pos) * len(neg))


def items_from_labels(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    items = []
    for g in rows:
        if g.get("group_status") != "ok":
            continue
        for c in g["candidates"]:
            if c.get("label") is None:
                continue
            items.append({"id": f"{g['pair_id']}#c{c['k']}", "cluster": g["group"], "prompt": g["prompt"],
                          "code": c["proof"], "label": int(c["label"]), "kind": c["kind"], "ops": c["ops"],
                          "mutation": c["mutation"], "error_class": c.get("error_class"), "corpus_split": g["split"],
                          "source": g["source"], "statement_sha256": g["statement_sha256"]})
    return items


def is_easy(item: Mapping[str, Any]) -> bool:
    return item["label"] == 0 and item.get("error_class") in ("parse", "name")


def window_split(by_cluster: Mapping[str, Sequence[dict[str, Any]]], clusters: Sequence[str], k_max: int,
                 seed: int = SEED) -> tuple[list[dict[str, Any]], dict[str, int], list[str]]:
    """v3 length windows with the easy-negative cap: if easy negatives exceed 25 % of the split's negatives,
    clusters (seeded order) are re-windowed without easy negatives until the cap holds."""
    import build_jepa_x2_candidates_v3 as b3

    no_easy: set[str] = set()
    order = sorted(clusters, key=lambda c: hkey(seed, "easycap", c))
    while True:
        pools = {c: [r for r in by_cluster[c] if not (c in no_easy and is_easy(r))] for c in clusters}
        rows, ks = b3.balance_split(pools, clusters, k_max)
        neg = [r for r in rows if r["label"] == 0]
        easy = sum(1 for r in neg if is_easy(r))
        if not neg or 100 * easy <= 100 * EASY_CAP * len(neg) + 1e-9:
            return rows, ks, sorted(no_easy)
        cand = [c for c in order if c not in no_easy and any(is_easy(r) for r in rows if r["cluster"] == c)]
        if not cand:
            return rows, ks, sorted(no_easy)
        no_easy.add(cand[0])


def token_filter(items: Sequence[dict[str, Any]], budget: int = TOKEN_BUDGET) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Drop clusters with any prompt+candidate over ``budget`` Qwen2.5 tokens (local tokenizer, CPU)."""
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-7B-Instruct", local_files_only=True)
    except Exception as exc:  # noqa: BLE001
        return list(items), {"applied": False, "reason": repr(exc)[:200]}
    over = set()
    for i in items:
        if len(tok(i["prompt"] + "\n" + i["code"])["input_ids"]) > budget:
            over.add(i["cluster"])
    return [i for i in items if i["cluster"] not in over], {"applied": True, "budget": budget,
                                                             "clusters_dropped": len(over)}


def stage0_filter(items: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    from hivemind.jepa.gwaya_jepa_x2_bridge import evaluate_gwaya_stage0_gate

    kept, dropped = [], 0
    for i in items:
        if evaluate_gwaya_stage0_gate(i["code"], "lean", oracle_passed=bool(i["label"])).is_ast_clean:
            kept.append(i)
        else:
            dropped += 1
    return kept, dropped


def leakage_links(items: Sequence[Mapping[str, Any]], threshold: float = LINK_JACCARD) -> list[tuple[str, str, list[str]]]:
    info: dict[str, dict[str, Any]] = {}
    for i in items:
        d = info.setdefault(i["cluster"], {"prompt": i["prompt"], "codes": set(), "stmt": i["statement_sha256"]})
        d["codes"].add(i["code"].strip())
    sh = {c: shingles(d["prompt"]) for c, d in info.items()}
    cl = sorted(info)
    links = []
    for x, a in enumerate(cl):
        for b in cl[x + 1:]:
            why = []
            if info[a]["stmt"] == info[b]["stmt"]:
                why.append("statement")
            if info[a]["codes"] & info[b]["codes"]:
                why.append("exact_code")
            if jaccard(sh[a], sh[b]) >= threshold:
                why.append("prompt_jaccard")
            if why:
                links.append((a, b, why))
    return links


def stage_assemble(out: Path, *, use_tokenizer: bool = True, seed: int = SEED) -> dict[str, Any]:
    import build_jepa_x2_candidates_v3 as b3

    labels = read_jsonl(out / "labels.jsonl")
    gstat = collections.Counter(g["group_status"] for g in labels)
    cstat = collections.Counter(c["status"] for g in labels for c in g["candidates"])
    items = items_from_labels(labels)
    raw_all = raw_length_auroc(items)
    items, s0_dropped = stage0_filter(items)
    tok_info: dict[str, Any] = {"applied": False, "reason": "disabled"}
    if use_tokenizer:
        items, tok_info = token_filter(items)
    by_cluster: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for i in sorted(items, key=lambda r: r["id"]):
        by_cluster[i["cluster"]].append(i)
    origin = {c: v[0]["corpus_split"] for c, v in by_cluster.items()}
    links = leakage_links(items)
    groups = b3.link_groups(by_cluster, links)
    members: dict[str, list[str]] = collections.defaultdict(list)
    for c, g in groups.items():
        members[g].append(c)
    held_pool = [c for c in by_cluster if origin[c] in ("eval", "holdout")]
    # a train cluster linked to a held-out one is dropped (train is plentiful); held-out never gives way
    held_groups = {groups[c] for c in held_pool}
    dropped_linked = sorted(c for c in by_cluster if origin[c] == "train" and groups[c] in held_groups)
    k_held = b3.usable_k({c: by_cluster[c] for c in held_pool}, K_HELDOUT)
    held_order = [c for c in sorted(held_pool, key=lambda c: hkey(seed, "heldout", c)) if k_held[c] > 0]
    held: list[str] = []
    for c in held_order:
        if len(held) >= HELDOUT_CLUSTER_TARGET and 2 * sum(k_held[x] for x in held) >= HELDOUT_ITEM_TARGET:
            break
        held.append(c)
    pool = [c for c in by_cluster if origin[c] == "train" and c not in dropped_linked]
    k_tr = b3.usable_k({c: by_cluster[c] for c in pool}, K_TRAIN)
    pool = sorted(c for c in pool if k_tr[c] > 0)
    trace = [(f"held-out: {len(held)} of {len(held_order)} usable clusters (targets {HELDOUT_CLUSTER_TARGET} clusters, "
              f"{HELDOUT_ITEM_TARGET} items)"), f"train pool: {len(pool)} usable clusters, {len(dropped_linked)} dropped as linked to held-out"]
    val: list[str] = []
    if len(pool) >= TRAIN_FLOOR + VAL_MIN_CLUSTERS:
        n_val = VAL_MIN_CLUSTERS
        val = b3.trainer_val_clusters(pool, n_val, seed)
        while sum(k_tr[c] for c in val) < VAL_TARGET_POS and len(pool) - (n_val + 1) >= TRAIN_FLOOR:
            n_val += 1
            val = b3.trainer_val_clusters(pool, n_val, seed)
    train = sorted(set(pool) - set(val))
    straddle = sorted({groups[c] for c in train} & {groups[c] for c in val})
    if straddle:
        bad = {c for c in train if groups[c] in straddle}
        train = sorted(set(train) - bad)
        trace.append(f"dropped {len(bad)} train clusters linked to inner-val")
    splits: dict[str, list[dict[str, Any]]] = {}
    metrics: dict[str, Any] = {}
    ok = True
    for name, cl, k in (("train", train, K_TRAIN), ("val", val, K_TRAIN), ("heldout", held, K_HELDOUT)):
        rows, ks, no_easy = window_split(by_cluster, cl, k, seed)
        for r in rows:
            r["split"] = name
        splits[name] = rows
        auc = raw_length_auroc(rows)
        neg = [r for r in rows if r["label"] == 0]
        easy = sum(1 for r in neg if is_easy(r))
        in_band = auc is not None and AUROC_BAND[0] <= auc <= AUROC_BAND[1]
        cap_ok = 100 * easy <= 100 * EASY_CAP * max(1, len(neg)) + 1e-9
        metrics[name] = {"clusters": sum(1 for v in ks.values() if v > 0), "items": len(rows),
                         "positives": sum(r["label"] for r in rows), "negatives": len(neg), "easy_negatives": easy,
                         "easy_cap_ok": cap_ok, "clusters_rewindowed_without_easy": len(no_easy),
                         "length_only_auroc_raw_longer_is_valid": None if auc is None else round(auc, 6),
                         "length_only_in_band": in_band,
                         "semantic_negatives": sum(1 for r in neg if r.get("error_class") == "semantic"),
                         "error_class_mix": dict(collections.Counter(r.get("error_class") for r in neg)),
                         "mutation_mix_neg": dict(collections.Counter((r["mutation"] or "none").split("#")[0] for r in neg)),
                         "kinds_pos": dict(collections.Counter(r["kind"] for r in rows if r["label"] == 1))}
        ok &= bool(rows) and in_band and cap_ok
    # leakage audit across final splits
    audit: dict[str, int] = {}
    names = list(splits)
    for x, a in enumerate(names):
        for b in names[x + 1:]:
            A, B = splits[a], splits[b]
            audit[f"{a}|{b}:clusters"] = len({r["cluster"] for r in A} & {r["cluster"] for r in B})
            audit[f"{a}|{b}:statements"] = len({r["statement_sha256"] for r in A} & {r["statement_sha256"] for r in B})
            audit[f"{a}|{b}:codes"] = len({r["code"].strip() for r in A} & {r["code"].strip() for r in B})
            pa = {r["cluster"]: shingles(r["prompt"]) for r in A}
            pb = {r["cluster"]: shingles(r["prompt"]) for r in B}
            audit[f"{a}|{b}:prompt_jaccard_ge_0.70"] = sum(1 for u in pa.values() for v in pb.values() if jaccard(u, v) >= LINK_JACCARD)
    ok &= all(v == 0 for v in audit.values())
    ok &= len(train) >= TRAIN_FLOOR and len(val) >= VAL_MIN_CLUSTERS and metrics["heldout"]["clusters"] >= 48
    files = {}
    adir = out / "assembled"
    adir.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        data = jsonl_bytes(sorted(rows, key=lambda r: r["id"]))
        write_atomic(adir / f"{name}.jsonl", data)
        files[f"{name}.jsonl"] = sha256_bytes(data)
    held_items = metrics["heldout"]["items"]
    manifest = {
        "schema": SCHEMA, "gen_version": GEN_VERSION, "seed": seed, "built_utc": "(not recorded: byte-identical builds)",
        "status": "PASS" if ok else "FAIL",
        "labels_sha256": sha256_file(out / "labels.jsonl"), "plan_sha256": sha256_file(out / "plan.jsonl"),
        "groups": dict(gstat), "candidate_statuses": dict(cstat), "items_labelled": len(items) + s0_dropped,
        "length_only_auroc_raw_all_labelled": None if raw_all is None else round(raw_all, 6),
        "stage0_dropped": s0_dropped, "token_filter": tok_info, "trace": trace, "splits": metrics,
        "leakage_audit": audit, "files": files,
        "e1_estimable": round(0.10 * held_items) >= 40,
        "e1_note": "E1 is reported only (owner decision 2026-12-23); the 400-item target is not a build condition",
        "rules": {"proof_chars": PROOF_CHARS, "easy_cap": EASY_CAP, "len_window": LEN_WINDOW, "k_train": K_TRAIN,
                  "k_heldout": K_HELDOUT, "auroc_band": AUROC_BAND, "link_jaccard": LINK_JACCARD},
    }
    write_atomic(adir / "manifest.json", (json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode())
    return manifest


# --------------------------------------------------------------------------------------------------- main


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--stage", choices=("plan", "label", "assemble", "all"), default="all")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--corpus", type=Path, default=CORPUS)
    ap.add_argument("--plan-from", type=Path, default=None, help="copy plan.jsonl from here instead of scanning")
    ap.add_argument("--max-groups", type=int, default=0, help="label only the first N planned groups (smoke)")
    ap.add_argument("--workers", type=int, default=2, help="ceiling; each start is gated by --min-mem-gb")
    ap.add_argument("--min-mem-gb", type=float, default=14.5, help="start a lean only if MemAvailable >= this")
    ap.add_argument("--file-timeout-s", type=float, default=900.0)
    ap.add_argument("--deadline", default="", help="ISO time with +00:00 (no 'Z' on py3.10); no new group after it")
    ap.add_argument("--git-head", default="")
    ap.add_argument("--no-tokenizer", action="store_true")
    args = ap.parse_args(argv)
    if args.deadline.endswith("Z"):
        raise SystemExit("--deadline: use +00:00, not Z (py3.10 fromisoformat)")
    guard_out(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.plan_from and not (args.out / "plan.jsonl").is_file():
        write_atomic(args.out / "plan.jsonl", Path(args.plan_from).read_bytes())
    if args.stage in ("plan", "all"):
        stage_plan(args.out, args.corpus, args.out)
    if args.stage in ("label", "all"):
        stage_label(args.out, args)
    if args.stage in ("assemble", "all"):
        m = stage_assemble(args.out, use_tokenizer=not args.no_tokenizer)
        log(args.out, f"assemble: {m['status']} " + json.dumps({k: {x: v[x] for x in ('clusters', 'items', 'length_only_auroc_raw_longer_is_valid')} for k, v in m['splits'].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
