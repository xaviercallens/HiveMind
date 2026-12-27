# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Large Lean 4 `(theorem_signature, proof_term)` corpus: harvest, dedup, decontaminate, split, kernel-check.

Torch-free and resumable. Stages:

* **Stage A1 (harvest)** -- per source repository: licence per subtree (nearest ``LICENSE``/``COPYING``
  walking up from each file; unknown or non-permissive subtrees are skipped), file-content mirror
  dedup (a file whose bytes were already seen in an earlier source is skipped and recorded as
  ``mirror_of``), extraction of every top-level ``theorem``/``lemma`` whose comment-stripped text has
  no ``sorry``/``admit``/``sorryAx``/``native_decide`` (and no reference to an ``axiom`` declared in the
  same repository), plus decontamination against the evaluation statements (miniF2F, ProofNet ...)
  by statement normalisation and token n-gram containment.
* **Stage A2 (split)** -- global pair dedup on the normalised ``(statement, proof)``; split by *file
  group* (``family:relpath``; FLT-style ``Thm_X``/``S_X`` files share one group) so that no file
  contributes to two splits; an eval/holdout record whose normalised statement also occurs in an
  earlier split (train < eval < holdout) is dropped.
* **Stage B (verify)** -- for files whose imports all resolve to ``.olean`` files of a pre-built
  environment, a temp copy of the file in which every kept declaration is replaced by its extracted
  ``sig := proof`` text and followed by ``#print axioms`` is checked by ``lean --json`` with
  ``LEAN_PATH`` set to the environment (what ``lake env`` does). A pair is *verified* only if its line
  span has no error and no ``sorry`` warning and its axioms are within
  ``{propext, Classical.choice, Quot.sound}``. Nothing else is ever called verified.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hivemind.jepa.paired_view_benchmark_harness import (
    _strip_lean4_comments,
    extract_lean4_paired_view,
)

SCHEMA = "hivemind.jepa.lean4_large_corpus/1"
STANDARD_AXIOMS: frozenset[str] = frozenset({"propext", "Classical.choice", "Quot.sound"})
SPLITS: tuple[str, ...] = ("train", "eval", "holdout")
SPLIT_VERSION = 2  # 2 = competition-problem-id decontamination
CHECK_VERSION = 2  # 2 = `#print axioms` under `pp.fullNames true`

DISK2 = Path("/mnt/disks/disk-socrateai-local-1")
DEFAULT_SOURCES_ROOT = DISK2 / "callensxavier_home_data/SocrateAI-Scientific-Agora-LeanMaster/lean4basesource"
DEFAULT_BENCH_ROOT = DISK2 / "hivemind_lean4_jepa/benchmarks"
DEFAULT_OUT_DIR = DISK2 / "hivemind_lean4_jepa/lean4_large_corpus_20261220"

# Pre-built (read-only) environments: a lake ``packages`` dir with built oleans + the toolchain.
VERIFY_ENVS: dict[str, dict[str, str]] = {
    "v4.34.1@d13f23b723": {
        "packages_dir": str(DISK2 / "AutoevolveAI/formal_.lake-v4341/packages"),
        "toolchain": "leanprover/lean4:v4.34.1",
        "mathlib_rev": "d13f23b723",
    },
    "v4.34.0-rc2@85e3a25e00": {
        "packages_dir": str(DISK2 / "dualscale-lake-v434/packages"),
        "toolchain": "leanprover/lean4:v4.34.0-rc2",
        "mathlib_rev": "85e3a25e00",
    },
    "v4.36.0@fc4f59e577": {
        "packages_dir": str(DISK2 / "leanmaster/qseries_bridge_v436/.lake/packages"),
        "toolchain": "leanprover/lean4:v4.36.0",
        "mathlib_rev": "fc4f59e577",
    },
}


@dataclass(frozen=True)
class SourceSpec:
    """One source tree to harvest."""

    name: str
    root: Path
    family: str = ""  # mirrors/forks share a family so their files share split groups
    verify_env: str | None = None  # key into VERIFY_ENVS; only exact (toolchain, mathlib rev) matches
    toolchain_file: str = "lean-toolchain"

    @property
    def family_key(self) -> str:
        return self.family or self.name


def default_sources(sources_root: Path = DEFAULT_SOURCES_ROOT) -> list[SourceSpec]:
    """The 17 disk-2 repositories plus one Mathlib snapshot (order fixes dedup precedence)."""
    r = sources_root
    out = [
        SourceSpec("openai-math", r / "openai-math", verify_env="v4.34.1@d13f23b723", toolchain_file="lean/lean-toolchain"),
        SourceSpec("openai-navierstokes", r / "openai-navierstokes", verify_env="v4.34.0-rc2@85e3a25e00"),
        SourceSpec("kontorovich-pnt", r / "kontorovich-pnt", verify_env="v4.36.0@fc4f59e577"),
        SourceSpec("anthropics-flt", r / "anthropics-flt", family="flt"),
        SourceSpec("xaviercallens-xflt", r / "xaviercallens-xflt", family="flt"),
        SourceSpec("anthropics-alpoge-riemann-hypothesis", r / "anthropics-alpoge-riemann-hypothesis", family="alpoge-rh"),
        SourceSpec("anthropics-alpoge-rh-original", r / "anthropics-alpoge-rh-original", family="alpoge-rh"),
        SourceSpec("atlas-lean", r / "atlas-lean"),
        SourceSpec("lean-quantum", r / "lean-quantum"),
        SourceSpec("lean-stat-learning-theory", r / "lean-stat-learning-theory"),
        SourceSpec("openai-long-gaps-primes", r / "openai-long-gaps-primes"),
        SourceSpec("openai-prime-gaps-186", r / "openai-prime-gaps-186"),
        SourceSpec("openai-ten-proofs", r / "openai-ten-proofs"),
        SourceSpec("physlib", r / "physlib"),
        SourceSpec("robin1984-rh", r / "robin1984-rh"),
        SourceSpec("tnlean", r / "tnlean"),
        SourceSpec("xaviercallens-mechanica-fluidorum", r / "xaviercallens-mechanica-fluidorum"),
        SourceSpec(
            "mathlib@d13f23b723",
            Path(VERIFY_ENVS["v4.34.1@d13f23b723"]["packages_dir"]) / "mathlib",
            verify_env="v4.34.1@d13f23b723",
        ),
    ]
    return out


# ---------------------------------------------------------------------------
# Licences
# ---------------------------------------------------------------------------

_NON_PERMISSIVE_RE = re.compile(
    r"NonCommercial|BY-NC|no-training|academic and research use only|prohibited|GNU (?:Affero )?General Public|"
    r"\bGPL\b|All rights reserved",
    re.IGNORECASE,
)


def classify_licence_text(text: str) -> tuple[str | None, bool]:
    """Return ``(spdx_or_label, permissive)``. Unknown text gives ``(None, False)``."""
    head = text[:6000]
    if _NON_PERMISSIVE_RE.search(head):
        if re.search(r"NonCommercial|BY-NC", head, re.IGNORECASE):
            return ("CC-BY-NC-4.0" + ("+no-training" if re.search(r"no-training|train", head, re.IGNORECASE) else ""), False)
        return ("non-permissive", False)
    if re.search(r"Apache License", head) and re.search(r"Version 2\.0", head):
        return ("Apache-2.0", True)
    if re.search(r"\bMIT License\b", head) or "Permission is hereby granted, free of charge" in head:
        return ("MIT", True)
    if re.search(r"Redistribution and use in source and binary forms", head):
        return ("BSD", True)
    return (None, False)


_LICENCE_NAME_RE = re.compile(r"^(?:LICEN[CS]E|COPYING)(?:\.[A-Za-z]+)?$", re.IGNORECASE)


def build_licence_map(repo_root: Path) -> dict[str, tuple[str | None, bool, str]]:
    """Map repo-relative directory ('' = root) -> ``(licence, permissive, licence_file)``."""
    out: dict[str, tuple[str | None, bool, str]] = {}
    for dirpath, dirnames, filenames in os.walk(repo_root):
        dirnames[:] = sorted(d for d in dirnames if d not in (".lake", ".git"))
        for fn in filenames:
            if _LICENCE_NAME_RE.match(fn):
                p = Path(dirpath) / fn
                try:
                    text = p.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                rel_dir = str(Path(dirpath).relative_to(repo_root))
                rel_dir = "" if rel_dir == "." else rel_dir
                lic, ok = classify_licence_text(text)
                prev = out.get(rel_dir)
                # a directory with several licence files: keep the most restrictive reading
                if prev is None or (prev[1] and not ok):
                    out[rel_dir] = (lic, ok, str(p.relative_to(repo_root)))
    return out


def licence_for(relpath: str, lic_map: Mapping[str, tuple[str | None, bool, str]]) -> tuple[str | None, bool, str]:
    """Nearest licence walking up from the file's directory; ``(None, False, '')`` if none."""
    d = str(Path(relpath).parent)
    d = "" if d == "." else d
    while True:
        if d in lic_map:
            return lic_map[d]
        if d == "":
            return (None, False, "")
        d = str(Path(d).parent)
        d = "" if d == "." else d


# ---------------------------------------------------------------------------
# Declaration iteration
# ---------------------------------------------------------------------------

_MODS = r"(?:private|protected|public|noncomputable|nonrec|scoped|partial|unsafe)"
_DECL_HEAD_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?:@\[[^\n]*\][ \t]*\n?[ \t]*)*(?:" + _MODS + r"\s+)*(?:theorem|lemma)\s+(?P<name>[^\s:({\[⦃]+)",
    re.MULTILINE,
)
_CMD_START_RE = re.compile(
    r"(?:@\[|/--|/-!|#|(?:" + _MODS + r"|local)\s|"
    r"(?:theorem|lemma|def|instance|example|abbrev|structure|class|inductive|namespace|section|end|open|variable|"
    r"universe|attribute|set_option|macro|macro_rules|syntax|elab|notation|infix|infixl|infixr|prefix|postfix|"
    r"mutual|deriving|initialize|axiom|opaque|import|irreducible_def|alias|export|add_decl_doc|"
    r"register_simp_attr|library_note|suppress_compilation|omit|include|assert_not_exists|proof_wanted|"
    r"unseal|seal|compile_inductive|run_cmd|noncomputable)\b)"
)
_AXIOM_DECL_RE = re.compile(r"(?m)^[ \t]*(?:" + _MODS + r"\s+)*axiom\s+([^\s:({\[⦃]+)")
_FORBIDDEN_RE = re.compile(
    r"\b(?:sorry|admit|sorryAx|native_decide|ofReduceBool|implemented_by|skipKernelTC|p2m_exact_reverting)\b"
)
_SKIP_KERNEL_RE = re.compile(r"debug\.skipKernelTC|debug\.skipKernelTypeCheck")


_COMMENT_TOKEN_RE = re.compile(r'/-|-/|--|"|\\.|\n')


def block_comment_ranges(text: str) -> list[tuple[int, int]]:
    """Half-open ``[start, end)`` ranges of (nested) ``/- ... -/`` comments, skipping strings and ``--``."""
    ranges: list[tuple[int, int]] = []
    depth, start, in_str, in_line = 0, 0, False, False
    for m in _COMMENT_TOKEN_RE.finditer(text):
        tok = m.group()
        i = m.start()
        if in_line:
            if tok == "\n":
                in_line = False
            continue
        if depth:
            if tok == "/-":
                depth += 1
            elif tok == "-/":
                depth -= 1
                if depth == 0:
                    ranges.append((start, m.end()))
            continue
        if in_str:
            if tok == '"':
                in_str = False
            continue
        if tok == '"':
            in_str = True
        elif tok == "--":
            in_line = True
        elif tok == "/-":
            depth, start = 1, i
    if depth:
        ranges.append((start, len(text)))
    return ranges


def _in_ranges(pos: int, starts: Sequence[int], ranges: Sequence[tuple[int, int]]) -> bool:
    k = bisect_right(starts, pos) - 1
    return k >= 0 and ranges[k][0] <= pos < ranges[k][1]


@dataclass(frozen=True)
class DeclSpan:
    name: str
    start: int  # char offset (inclusive)
    end: int  # char offset (exclusive)
    text: str


def iter_theorem_spans(text: str) -> list[DeclSpan]:
    """Top-level ``theorem``/``lemma`` spans: from the head to the next command at indent <= head indent."""
    ranges = block_comment_ranges(text)
    starts = [a for a, _ in ranges]
    line_starts = [0]
    for m in re.finditer("\n", text):
        line_starts.append(m.end())
    out: list[DeclSpan] = []
    for m in _DECL_HEAD_RE.finditer(text):
        s = m.start()
        if _in_ranges(s, starts, ranges):
            continue
        indent = len(m.group("indent").expandtabs(2))
        li = bisect_right(line_starts, m.end()) - 1  # line of the name (attrs may span lines)
        end = len(text)
        for lj in range(li + 1, len(line_starts)):
            ls = line_starts[lj]
            le = line_starts[lj + 1] if lj + 1 < len(line_starts) else len(text)
            line = text[ls:le]
            stripped = line.lstrip(" \t")
            if not stripped.strip():
                continue
            if _in_ranges(ls + (len(line) - len(stripped)), starts, ranges) and not stripped.startswith("/-"):
                continue
            ind = len(line[: len(line) - len(stripped)].expandtabs(2))
            if ind < indent or (ind <= indent and _CMD_START_RE.match(stripped)):
                end = ls
                break
        body = text[s:end].rstrip()
        out.append(DeclSpan(m.group("name"), s, s + len(body), body))
    return out


# ---------------------------------------------------------------------------
# Normalisation & decontamination
# ---------------------------------------------------------------------------

_HEAD_NORM_RE = re.compile(
    r"^\s*(?:@\[[^\]]*\]\s*)*(?:" + _MODS + r"\s+)*(?:theorem|lemma)\s+[^\s:({\[⦃]+", re.DOTALL
)
_TOKEN_RE = re.compile(r"[A-Za-z_\u0370-\u03ff\u1d00-\u1dbf][A-Za-z0-9_.'!?\u0370-\u03ff\u2080-\u2089\u1d00-\u1dbf]*|\d+|\S")


def _strip_safe(text: str) -> str:
    try:
        return _strip_lean4_comments(text)
    except ValueError:
        return text


def normalize_statement(sig_or_statement: str, *, stripped: bool = False) -> str:
    """Comments stripped, ``theorem NAME`` -> ``theorem _``, trailing ``:= ...`` removed, whitespace collapsed."""
    s = sig_or_statement if stripped else _strip_safe(sig_or_statement)
    s = _HEAD_NORM_RE.sub("theorem _", s, count=1)
    idx = _top_level_assign(s)
    if idx >= 0:
        s = s[:idx]
    return " ".join(s.split()).strip()


def normalize_proof(proof: str, *, stripped: bool = False) -> str:
    return " ".join((proof if stripped else _strip_safe(proof)).split()).strip()


def _top_level_assign(s: str) -> int:
    depth = 0
    for i, ch in enumerate(s):
        if ch in "([{⟨⦃":
            depth += 1
        elif ch in ")]}⟩⦄":
            depth = max(0, depth - 1)
        elif ch == ":" and depth == 0 and s.startswith(":=", i):
            return i
    return -1


def tokens(s: str) -> list[str]:
    return _TOKEN_RE.findall(s)


_PROBLEM_ID_RE = re.compile(
    r"(imo|usamo|aime|amc12a|amc12b|amc12|amc10a|amc10b|amc10|putnam)_?(\d{4})_?(?:[pqab]|problem)_?(\d{1,2})(?!\d)"
)


def problem_keys_in(text: str) -> set[str]:
    """Competition problem ids (``imo_1959_1``) named in a path, declaration name or benchmark id."""
    t = re.sub(r"[^a-z0-9_]", "_", text.lower())
    return {f"{c}_{y}_{int(n)}" for c, y, n in _PROBLEM_ID_RE.findall(t)}


def _ngrams(toks: Sequence[str], n: int) -> set[int]:
    return {hash(tuple(toks[i : i + n])) for i in range(len(toks) - n + 1)}


@dataclass
class BenchmarkIndex:
    """Exact normalised statements + token n-gram inverted index of evaluation statements."""

    n: int = 10
    containment: float = 0.6
    exact: dict[str, str] = field(default_factory=dict)  # norm statement -> bench id
    gram_to_ids: dict[int, list[int]] = field(default_factory=lambda: defaultdict(list))
    ids: list[str] = field(default_factory=list)
    gram_counts: list[int] = field(default_factory=list)
    per_benchmark_total: Counter = field(default_factory=Counter)
    problem_keys: dict[str, str] = field(default_factory=dict)  # competition problem id -> bench id

    def add(self, bench: str, item_id: str, statement: str) -> None:
        norm = normalize_statement(statement)
        if not norm:
            return
        full_id = f"{bench}:{item_id}"
        self.exact.setdefault(norm, full_id)
        self.per_benchmark_total[bench] += 1
        for key in problem_keys_in(item_id):
            self.problem_keys.setdefault(key, full_id)
        body = norm.removeprefix("theorem _")
        grams = _ngrams(tokens(body), self.n)
        if not grams:
            return
        k = len(self.ids)
        self.ids.append(full_id)
        self.gram_counts.append(len(grams))
        for g in grams:
            self.gram_to_ids[g].append(k)

    def match(self, statement_norm: str, proof_norm: str = "") -> str | None:
        """Benchmark id that contaminates this pair, else ``None``."""
        if statement_norm in self.exact:
            return self.exact[statement_norm]
        body = statement_norm.removeprefix("theorem _")
        grams = _ngrams(tokens(body + " " + proof_norm), self.n)
        hits: Counter = Counter()
        for g in grams:
            for k in self.gram_to_ids.get(g, ()):
                hits[k] += 1
        for k, c in hits.most_common(3):
            if c >= self.containment * self.gram_counts[k]:
                return self.ids[k]
        return None


def load_benchmark_index(bench_root: Path = DEFAULT_BENCH_ROOT) -> tuple[BenchmarkIndex, dict[str, Any]]:
    """Index every evaluation statement found on disk; return the index and a provenance record."""
    idx = BenchmarkIndex()
    prov: dict[str, Any] = {"files": {}, "missing": []}

    def _jsonl(p: Path, bench: str) -> None:
        if not p.is_file():
            prov["missing"].append(str(p))
            return
        n = 0
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            st = row.get("formal_statement") or row.get("statement") or ""
            if st:
                idx.add(bench, str(row.get("name") or row.get("id") or n), st)
                n += 1
        prov["files"][str(p)] = {"benchmark": bench, "statements": n, "sha256": sha256_file(p)}

    def _verified_json(p: Path, bench: str) -> None:
        if not p.is_file():
            prov["missing"].append(str(p))
            return
        data = json.loads(p.read_text(encoding="utf-8"))
        n = 0
        for row in data.get("items", []):
            st = row.get("formal_statement") or row.get("statement") or ""
            if st:
                idx.add(bench, str(row.get("name") or n), st)
                n += 1
        prov["files"][str(p)] = {"benchmark": bench, "statements": n, "sha256": sha256_file(p)}

    def _lean_tree(d: Path, bench: str) -> None:
        if not d.exists():
            prov["missing"].append(str(d))
            return
        paths = [d] if d.is_file() else sorted(d.rglob("*.lean"))
        n = 0
        for p in paths:
            if ".lake" in p.parts:
                continue
            text = p.read_text(encoding="utf-8", errors="replace")
            for sp in iter_theorem_spans(text):
                idx.add(bench, f"{p.stem}.{sp.name}", sp.text)
                n += 1
        prov["files"][str(d)] = {"benchmark": bench, "statements": n}

    _jsonl(bench_root / "minif2f.jsonl", "miniF2F")
    _jsonl(bench_root / "proofnet.jsonl", "ProofNet")
    _jsonl(bench_root / "ProofNet-lean4" / "proofnet_lean4.jsonl", "ProofNet")
    _verified_json(bench_root / "minif2f_test_v434_verified.json", "miniF2F")
    _verified_json(bench_root / "minif2f_valid_v434_verified.json", "miniF2F")
    _verified_json(bench_root / "proofnet_v434_verified.json", "ProofNet")
    _lean_tree(bench_root / "miniF2F-lean4" / "MiniF2F", "miniF2F")
    _lean_tree(bench_root / "ProofNet-lean4" / "formal", "ProofNet")
    prov["per_benchmark_statements"] = dict(idx.per_benchmark_total)
    prov["exact_unique_statements"] = len(idx.exact)
    prov["ngram_n"] = idx.n
    prov["containment_threshold"] = idx.containment
    return idx, prov


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)


def iter_jsonl(p: Path) -> Iterator[dict[str, Any]]:
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")  # noqa: UP017 - py3.10 has no datetime.UTC


_IMPORT_RE = re.compile(r"(?m)^\s*(?:public\s+)?(?:meta\s+)?import\s+(?:all\s+)?([\w.«»']+)")


_IMPORT_LINE_RE = re.compile(r"^(?:public\s+)?(?:meta\s+)?import\s+(?:all\s+)?(.+)$")


def file_imports(text: str) -> list[str]:
    """Modules imported by the header (comments, ``module`` and ``prelude`` skipped)."""
    out: list[str] = []
    for line in _strip_safe(text[:200_000]).splitlines():
        s = line.strip()
        if not s or s == "module" or s == "prelude":
            continue
        m = _IMPORT_LINE_RE.match(s)
        if not m:
            break
        out.extend(m.group(1).split())
    return out


def read_toolchain(spec: SourceSpec) -> str:
    p = spec.root / spec.toolchain_file
    try:
        return p.read_text(encoding="utf-8").strip().splitlines()[0]
    except (OSError, IndexError):
        return ""


_TEST_DIR_RE = re.compile(r"^(?:test|tests|\w*Test|\w*Tests)$")


def axiom_scope(relpath: str) -> str:
    """Scope of an ``axiom`` declared in ``relpath``: its test root (e.g. ``MathlibTest``) or ``''`` (whole repo).

    Test directories are not imported by library code, so their (deliberate) axioms such as
    ``test_sorry`` only block pairs inside the same test root.
    """
    parts = Path(relpath).parts[:-1]
    for i, part in enumerate(parts):
        if _TEST_DIR_RE.match(part):
            return "/".join(parts[: i + 1])
    return ""


def group_key(family: str, relpath: str) -> str:
    """Split group: one file = one group; ``Thm_X.lean``/``S_X.lean`` statement/solution files share ``X``."""
    stem = Path(relpath).stem
    m = re.match(r"^(?:Thm_|S_)(.+)$", stem)
    if m:
        return f"{family}:stem:{m.group(1)}"
    return f"{family}:{relpath}"


def assign_group_split(key: str, *, eval_fraction: float, holdout_fraction: float, seed: int) -> str:
    """Split of a file group, from a SHA-256 hash of ``seed`` and ``key`` mapped to ``[0, 1)``.

    A value below ``holdout_fraction`` gives ``holdout``, the next ``eval_fraction`` gives ``eval``, the rest
    ``train``. The same key and seed always give the same split. Raises ``ValueError`` unless both fractions are in
    ``[0, 1]`` and sum to at most 1.
    """
    if not (0.0 <= eval_fraction <= 1.0 and 0.0 <= holdout_fraction <= 1.0) or eval_fraction + holdout_fraction > 1.0:
        raise ValueError(
            "eval_fraction and holdout_fraction must be in [0, 1] and sum to at most 1, "
            f"got {eval_fraction} and {holdout_fraction}"
        )
    u = int.from_bytes(hashlib.sha256(f"lean4-large-split:{seed}:{key}".encode()).digest()[:8], "big") / 2.0**64
    if u < holdout_fraction:
        return "holdout"
    if u < holdout_fraction + eval_fraction:
        return "eval"
    return "train"


# ---------------------------------------------------------------------------
# Stage A1: harvest one source
# ---------------------------------------------------------------------------


@dataclass
class HarvestConfig:
    max_decl_chars: int = 20000
    min_proof_chars: int = 2
    max_file_bytes: int = 16_000_000
    eval_fraction: float = 0.05
    holdout_fraction: float = 0.05
    seed: int = 20261220


def harvest_source(
    spec: SourceSpec,
    bench: BenchmarkIndex,
    seen_file_hashes: dict[str, str],
    cfg: HarvestConfig,
    raw_out: Path,
    files_out: Path,
) -> dict[str, Any]:
    """Harvest one source tree into ``raw_out`` (pairs) and ``files_out`` (per-file status). Returns stats."""
    stats: Counter = Counter()
    if not spec.root.is_dir():
        return {"status": "missing_root", "root": str(spec.root)}
    lic_map = build_licence_map(spec.root)
    root_lic = licence_for("x.lean", lic_map)
    toolchain = read_toolchain(spec)
    lean_paths: list[str] = []
    for dirpath, dirnames, filenames in os.walk(spec.root):
        dirnames[:] = sorted(d for d in dirnames if d not in (".lake", ".git", "node_modules"))
        for fn in filenames:
            if fn.endswith(".lean"):
                lean_paths.append(str((Path(dirpath) / fn).relative_to(spec.root)))
    lean_paths.sort()

    # repo-local axioms (first pass over the licensed files only)
    scanned: set[str] = set()
    repo_axioms: dict[str, set[str]] = defaultdict(set)  # scope ('' = whole repo, else test root) -> names
    licences_used: Counter = Counter()
    raw_tmp = raw_out.with_name(raw_out.name + ".tmp")
    files_tmp = files_out.with_name(files_out.name + ".tmp")
    raw_out.parent.mkdir(parents=True, exist_ok=True)
    with open(files_tmp, "w", encoding="utf-8") as ff:
        file_rows: list[dict[str, Any]] = []
        for rel in lean_paths:
            lic, ok, lic_file = licence_for(rel, lic_map)
            row: dict[str, Any] = {"source": spec.name, "relpath": rel, "licence": lic, "licence_file": lic_file}
            p = spec.root / rel
            try:
                data = p.read_bytes()
            except OSError:
                row["status"] = "unreadable"
                file_rows.append(row)
                continue
            fsha = sha256_bytes(data)
            row["sha256"] = fsha
            if not ok:
                row["status"] = "skipped_licence_unknown" if lic is None else "skipped_licence_non_permissive"
            elif fsha in seen_file_hashes:
                row["status"] = "mirror"
                row["mirror_of"] = seen_file_hashes[fsha]
            elif len(data) > cfg.max_file_bytes:
                row["status"] = "too_large"
            else:
                seen_file_hashes[fsha] = f"{spec.name}/{rel}"
                text = data.decode("utf-8", errors="replace")
                if _SKIP_KERNEL_RE.search(text):
                    row["status"] = "skipped_skip_kernel_option"
                else:
                    row["status"] = "scanned"
                    scanned.add(rel)
                    for m in (_AXIOM_DECL_RE.finditer(_strip_safe(text)) if "axiom" in text else ()):
                        name = m.group(1).split(".")[-1]
                        if name:
                            repo_axioms[axiom_scope(rel)].add(name)
                    licences_used[lic or "?"] += 1
            stats[f"files_{row['status']}"] += 1
            file_rows.append(row)
        axiom_res: dict[str, re.Pattern[str] | None] = {}

        def axiom_re_for(rel: str) -> re.Pattern[str] | None:
            scope = axiom_scope(rel)
            if scope not in axiom_res:
                names = repo_axioms.get("", set()) | (repo_axioms.get(scope, set()) if scope else set())
                axiom_res[scope] = (
                    re.compile(r"(?<![\w.])(?:[\w']+\.)*(?:" + "|".join(map(re.escape, sorted(names))) + r")(?![\w'])")
                    if names
                    else None
                )
            return axiom_res[scope]

        with open(raw_tmp, "w", encoding="utf-8") as rf:
            for row in file_rows:
                rel = row["relpath"]
                if rel not in scanned:
                    ff.write(json.dumps(row, sort_keys=True) + "\n")
                    continue
                data = (spec.root / rel).read_bytes()
                if sha256_bytes(data) != row["sha256"]:
                    row["status"] = "changed_during_harvest"
                    ff.write(json.dumps(row, sort_keys=True) + "\n")
                    continue
                text = data.decode("utf-8", errors="replace")
                imports = file_imports(text)
                row["imports"] = imports
                n_kept = 0
                nl_pos = [m.start() for m in re.finditer("\n", text)]
                for sp in iter_theorem_spans(text):
                    stats["decls_seen"] += 1
                    if len(sp.text) > cfg.max_decl_chars:
                        stats["reject_too_long"] += 1
                        continue
                    try:
                        sig, proof = extract_lean4_paired_view(sp.text)
                    except ValueError as exc:
                        stats["reject_hole" if "hole" in str(exc) else "reject_unparsed"] += 1
                        continue
                    clean = sig + "\n" + proof
                    if _FORBIDDEN_RE.search(clean):
                        stats["reject_forbidden_token"] += 1
                        continue
                    axiom_re = axiom_re_for(rel)
                    if axiom_re is not None and axiom_re.search(clean):
                        stats["reject_repo_axiom_reference"] += 1
                        continue
                    if len(proof) < cfg.min_proof_chars:
                        stats["reject_short_proof"] += 1
                        continue
                    st_norm = normalize_statement(sig, stripped=True)
                    pr_norm = normalize_proof(proof, stripped=True)
                    contam = bench.match(st_norm, pr_norm)
                    start_line = bisect_right(nl_pos, sp.start - 1) + 1
                    rec = {
                        "source": spec.name,
                        "family": spec.family_key,
                        "relpath": rel,
                        "file_sha256": row["sha256"],
                        "decl_name": sp.name,
                        "span": [sp.start, sp.end],
                        "start_line": start_line,
                        "end_line": start_line + sp.text.count("\n"),
                        "theorem_signature": sig,
                        "proof_term": proof,
                        "statement_sha256": sha256_bytes(st_norm.encode()),
                        "pair_sha256": sha256_bytes((st_norm + "\n:=\n" + pr_norm).encode()),
                        "licence": row["licence"],
                        "toolchain": toolchain,
                        "group": group_key(spec.family_key, rel),
                        "decontam_match": contam,
                    }
                    rf.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
                    stats["pairs_written"] += 1
                    if contam:
                        stats["pairs_benchmark_contaminated"] += 1
                    n_kept += 1
                row["pairs"] = n_kept
                ff.write(json.dumps(row, sort_keys=True) + "\n")
    os.replace(raw_tmp, raw_out)
    os.replace(files_tmp, files_out)
    return {
        "status": "done",
        "root_licence": root_lic[0],
        "root_licence_permissive": root_lic[1],
        "licence_files": {k or ".": v[0] for k, v in sorted(lic_map.items())},
        "licences_used": dict(licences_used),
        "toolchain": toolchain,
        "lean_files": len(lean_paths),
        "repo_axioms": {k or ".": sorted(v) for k, v in sorted(repo_axioms.items())},
        "stats": dict(stats),
        "raw_sha256": sha256_file(raw_out),
        "files_sha256": sha256_file(files_out),
        "completed_utc": now_utc(),
    }


# ---------------------------------------------------------------------------
# Stage A2: dedup + split
# ---------------------------------------------------------------------------


def build_splits(
    raw_files: Sequence[Path],
    out_dir: Path,
    cfg: HarvestConfig,
    problem_keys: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Global dedup, decontamination drop, file-group split, cross-split statement leakage drop.

    ``problem_keys`` (competition-problem id -> benchmark id, see :func:`problem_keys_in`) also drops
    a pair whose file path or declaration name names a benchmark problem (e.g. Mathlib's
    ``Archive/Imo/Imo1959Q1.lean`` vs miniF2F ``imo_1959_p1``), whatever its formulation.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    pk = problem_keys or {}

    def _contam(rec: Mapping[str, Any]) -> str | None:
        if rec.get("decontam_match"):
            return rec["decontam_match"]
        if pk:
            for key in problem_keys_in(f"{rec['relpath']}/{rec['decl_name']}"):
                if key in pk:
                    return pk[key]
        return None

    seen_pairs: set[str] = set()
    stmt_first_split: dict[str, int] = {}
    order = {s: i for i, s in enumerate(SPLITS)}
    group_split: dict[str, str] = {}
    stats: Counter = Counter()
    per_source: dict[str, Counter] = defaultdict(Counter)
    decontam_by_bench: Counter = Counter()

    # pass 1: decide statement -> earliest split it appears in (train < eval < holdout)
    for rf in raw_files:
        for rec in iter_jsonl(rf):
            if _contam(rec):
                continue
            g = rec["group"]
            sp = group_split.setdefault(
                g,
                assign_group_split(g, eval_fraction=cfg.eval_fraction, holdout_fraction=cfg.holdout_fraction, seed=cfg.seed),
            )
            k = rec["statement_sha256"]
            v = order[sp]
            if k not in stmt_first_split or v < stmt_first_split[k]:
                stmt_first_split[k] = v

    writers = {s: open(out_dir / f"{s}.jsonl.tmp", "w", encoding="utf-8") for s in SPLITS}  # noqa: SIM115 - closed in finally
    dropped = open(out_dir / "dropped.jsonl.tmp", "w", encoding="utf-8")  # noqa: SIM115 - closed in finally
    group_files: dict[str, set[str]] = defaultdict(set)
    file_splits: dict[str, set[str]] = defaultdict(set)
    try:
        for rf in raw_files:
            for rec in iter_jsonl(rf):
                src = rec["source"]
                stats["raw"] += 1
                reason = None
                contam = _contam(rec)
                if contam:
                    reason = "decontaminated" if rec.get("decontam_match") else "decontaminated_problem_id"
                    decontam_by_bench[contam.split(":", 1)[0]] += 1
                    rec["decontam_match"] = contam
                elif rec["pair_sha256"] in seen_pairs:
                    reason = "duplicate_pair"
                else:
                    sp = group_split[rec["group"]]
                    if stmt_first_split[rec["statement_sha256"]] < order[sp]:
                        reason = "statement_in_earlier_split"
                if reason:
                    stats[f"dropped_{reason}"] += 1
                    per_source[src][f"dropped_{reason}"] += 1
                    dropped.write(
                        json.dumps(
                            {"source": src, "relpath": rec["relpath"], "decl_name": rec["decl_name"],
                             "reason": reason, "match": rec.get("decontam_match")},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    continue
                seen_pairs.add(rec["pair_sha256"])
                sp = group_split[rec["group"]]
                rec["split"] = sp
                rec["pair_id"] = sha256_bytes(f"{src}/{rec['relpath']}#{rec['span'][0]}".encode())[:24]
                writers[sp].write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
                stats[f"kept_{sp}"] += 1
                per_source[src][sp] += 1
                file_splits[f"{src}/{rec['relpath']}"].add(sp)
                group_files[rec["group"]].add(sp)
    finally:
        for w in writers.values():
            w.close()
        dropped.close()
    for s in SPLITS:
        os.replace(out_dir / f"{s}.jsonl.tmp", out_dir / f"{s}.jsonl")
    os.replace(out_dir / "dropped.jsonl.tmp", out_dir / "dropped.jsonl")

    files_in_two = sorted(f for f, s in file_splits.items() if len(s) > 1)
    groups_in_two = sorted(g for g, s in group_files.items() if len(s) > 1)
    split_stmt: dict[str, set[str]] = {s: set() for s in SPLITS}
    for s in SPLITS:
        for rec in iter_jsonl(out_dir / f"{s}.jsonl"):
            split_stmt[s].add(rec["statement_sha256"])
    stmt_overlap = {
        f"{a}&{b}": len(split_stmt[a] & split_stmt[b]) for i, a in enumerate(SPLITS) for b in SPLITS[i + 1 :]
    }
    report = {
        "stats": dict(stats),
        "per_source": {k: dict(v) for k, v in sorted(per_source.items())},
        "decontaminated_by_benchmark": dict(decontam_by_bench),
        "split_version": SPLIT_VERSION,
        "files_in_two_splits": len(files_in_two),
        "groups_in_two_splits": len(groups_in_two),
        "statement_overlap_between_splits": stmt_overlap,
        "file_disjoint": not files_in_two and not groups_in_two,
        "statement_disjoint": all(v == 0 for v in stmt_overlap.values()),
        "split_sha256": {s: sha256_file(out_dir / f"{s}.jsonl") for s in SPLITS},
        "split_bytes": {s: (out_dir / f"{s}.jsonl").stat().st_size for s in SPLITS},
        "groups": len(group_split),
        "split_policy": {
            "unit": "file group (family:relpath; Thm_X/S_X share a group)",
            "eval_fraction": cfg.eval_fraction,
            "holdout_fraction": cfg.holdout_fraction,
            "seed": cfg.seed,
        },
        "completed_utc": now_utc(),
    }
    if not report["file_disjoint"]:
        raise AssertionError(f"split leak: {files_in_two[:5]} {groups_in_two[:5]}")
    return report


# ---------------------------------------------------------------------------
# Stage B: kernel verification
# ---------------------------------------------------------------------------


def env_lean_path(env: Mapping[str, str]) -> list[Path]:
    pk = Path(env["packages_dir"])
    return sorted(p for p in pk.glob("*/.lake/build/lib/lean") if p.is_dir())


def toolchain_bin(toolchain: str) -> Path:
    name = toolchain.replace("/", "--").replace(":", "---")
    return Path.home() / ".elan" / "toolchains" / name / "bin" / "lean"


def imports_resolvable(imports: Iterable[str], lean_path: Sequence[Path], toolchain_lib: Path) -> bool:
    """True when every imported module has a ``.olean`` file under one of the ``lean_path`` directories
    (the built packages of the environment) or under ``toolchain_lib`` (the toolchain's own library)."""
    for imp in imports:
        rel = Path(*imp.replace("«", "").replace("»", "").split(".")).with_suffix(".olean")
        if not any((d / rel).is_file() for d in [*lean_path, toolchain_lib]):
            return False
    return True


def build_check_file(text: str, pairs: Sequence[Mapping[str, Any]]) -> tuple[str, dict[str, dict[str, int]]]:
    """Replace each pair's span by ``sig := proof`` + ``#print axioms``; return text and line map per pair_id."""
    out: list[str] = []
    pos = 0
    line = 1
    lines: dict[str, dict[str, int]] = {}
    for rec in sorted(pairs, key=lambda r: r["span"][0]):
        a, b = rec["span"]
        if a < pos:
            continue
        chunk = text[pos:a]
        out.append(chunk)
        line += chunk.count("\n")
        decl = f"{rec['theorem_signature']} := {rec['proof_term']}"
        first = line
        line += decl.count("\n")
        name = rec["decl_name"]
        stmt = f"{decl}\n\nset_option pp.fullNames true in\n#print axioms {name}\n"
        out.append(stmt)
        lines[rec["pair_id"]] = {"first": first, "last": line, "print": line + 3}
        line += 4
        pos = b
    out.append(text[pos:])
    return "".join(out), lines


_AXIOMS_MSG_RE = re.compile(r"depends on axioms:\s*\[(?P<ax>[^\]]*)\]")


def judge_pairs(
    messages: Sequence[Mapping[str, Any]], lines: Mapping[str, Mapping[str, int]], *, returncode: int | None
) -> dict[str, dict[str, Any]]:
    """Per-pair verdict from ``lean --json`` messages. ``verified`` requires the kernel's own axiom report."""
    verdicts: dict[str, dict[str, Any]] = {}
    for pid, ln in lines.items():
        errs = []
        axioms: list[str] | None = None
        for m in messages:
            pl = int((m.get("pos") or {}).get("line", 0))
            sev = m.get("severity", "")
            data = str(m.get("data", ""))
            if ln["first"] <= pl <= ln["last"]:
                if sev == "error":
                    errs.append(data[:300])
                elif "declaration uses 'sorry'" in data:
                    errs.append("uses sorry")
            elif ln["print"] - 1 <= pl <= ln["print"]:
                if sev == "error":
                    errs.append("print: " + data[:200])
                elif "does not depend on any axioms" in data:
                    axioms = []
                else:
                    mm = _AXIOMS_MSG_RE.search(data)
                    if mm:
                        axioms = [x.strip() for x in mm.group("ax").split(",") if x.strip()]
        if returncode is None:
            v = {"status": "timeout"}
        elif returncode not in (0, 1):  # killed by a signal (e.g. OOM): later errors may be missing
            v = {"status": "abnormal_exit", "returncode": returncode}
        elif errs:
            v = {"status": "error", "errors": errs[:3]}
        elif axioms is None:
            v = {"status": "no_axiom_report"}
        elif not set(axioms) <= STANDARD_AXIOMS:
            v = {"status": "nonstandard_axioms", "axioms": axioms}
        else:
            v = {"status": "verified", "axioms": axioms}
        verdicts[pid] = v
    return verdicts


def parse_lean_json(stdout: str) -> list[dict[str, Any]]:
    """Messages of a ``lean --json`` run: one dict per output line that holds a JSON object.

    Lines that do not start with ``{`` and lines that are not valid JSON are skipped.
    """
    msgs = []
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                msgs.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return msgs


def mem_available_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1048576.0
    except OSError:
        pass
    return 0.0


def run_lean_check(
    lean_bin: Path, lean_path: Sequence[Path], text: str, *, timeout_s: float, memory_mb: int, workdir: Path
) -> tuple[int | None, str, float]:
    workdir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".lean", dir=workdir, delete=False, encoding="utf-8") as tf:
        tf.write(text)
        tmp = Path(tf.name)
    env = dict(os.environ)
    env["LEAN_PATH"] = ":".join(str(p) for p in lean_path)
    env["CUDA_VISIBLE_DEVICES"] = ""
    t0 = time.monotonic()
    try:
        cp = subprocess.run(
            [str(lean_bin), "--json", "-j", "1", *([f"--memory={memory_mb}"] if memory_mb > 0 else []), str(tmp)],
            capture_output=True,
            check=False,
            text=True,
            timeout=timeout_s,
            env=env,
            cwd=str(workdir),
        )
        rc: int | None = cp.returncode
        out = cp.stdout + "\n" + cp.stderr
    except subprocess.TimeoutExpired as exc:
        rc = None
        out = (exc.stdout or b"").decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
    finally:
        tmp.unlink(missing_ok=True)
    return rc, out, time.monotonic() - t0


KERNEL_CONTROL_SOURCE = """import Mathlib

axiom hm_cheat : (1 : Nat) = 2

namespace HmKernelControl

open Classical

theorem uses_choice_open (p : Prop) : p ∨ ¬p := by
  exact Classical.em p

theorem good (a b : Nat) : a + b = b + a := by
  omega

theorem wrong : (1 : Nat) = 2 := by
  norm_num

theorem uses_cheat : (1 : Nat) = 2 := by
  exact hm_cheat

theorem uses_wrong : (2 : Nat) = 3 := by
  have := wrong
  omega

end HmKernelControl
"""
KERNEL_CONTROL_EXPECTED = {
    "uses_choice_open": "verified",
    "good": "verified",
    "wrong": "error",
    "uses_cheat": "nonstandard_axioms",
    "uses_wrong": "nonstandard_axioms",
}


def run_kernel_controls(env_key: str, workdir: Path, *, timeout_s: float = 1800.0) -> dict[str, Any]:
    """Positive + negative controls through the real kernel path; ``passed`` iff every verdict is as expected."""
    env = VERIFY_ENVS[env_key]
    pairs = []
    for sp in iter_theorem_spans(KERNEL_CONTROL_SOURCE):
        sig, proof = extract_lean4_paired_view(sp.text)
        pairs.append({"pair_id": sp.name, "span": [sp.start, sp.end], "decl_name": sp.name,
                      "theorem_signature": sig, "proof_term": proof})
    text, lines = build_check_file(KERNEL_CONTROL_SOURCE, pairs)
    rc, out, secs = run_lean_check(toolchain_bin(env["toolchain"]), env_lean_path(env), text,
                                   timeout_s=timeout_s, memory_mb=0, workdir=workdir)
    verdicts = judge_pairs(parse_lean_json(out), lines, returncode=rc)
    got = {k: v["status"] for k, v in verdicts.items()}
    return {"env": env_key, "returncode": rc, "seconds": round(secs, 1), "verdicts": got,
            "expected": KERNEL_CONTROL_EXPECTED, "passed": got == KERNEL_CONTROL_EXPECTED,
            "check_version": CHECK_VERSION}


__all__ = [
    "CHECK_VERSION",
    "SCHEMA",
    "SPLITS",
    "STANDARD_AXIOMS",
    "VERIFY_ENVS",
    "BenchmarkIndex",
    "DeclSpan",
    "HarvestConfig",
    "SourceSpec",
    "assign_group_split",
    "atomic_write_text",
    "axiom_scope",
    "block_comment_ranges",
    "build_check_file",
    "build_licence_map",
    "build_splits",
    "classify_licence_text",
    "default_sources",
    "env_lean_path",
    "file_imports",
    "group_key",
    "harvest_source",
    "imports_resolvable",
    "iter_jsonl",
    "iter_theorem_spans",
    "judge_pairs",
    "licence_for",
    "load_benchmark_index",
    "mem_available_gb",
    "normalize_proof",
    "normalize_statement",
    "parse_lean_json",
    "run_kernel_controls",
    "run_lean_check",
    "sha256_file",
    "toolchain_bin",
]
