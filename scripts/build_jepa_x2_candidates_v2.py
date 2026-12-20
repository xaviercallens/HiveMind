#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""JEPA-X² near-miss DPO training candidates v2: more clusters, held-out-clean, length-balanced (CPU only, no model).

Builds oracle-labelled ``(task, candidate, passed)`` rows for three domains, for ``train_jepa_x2_nearmiss_dpo_t4.py``:

* ``bio``     - BioLM r0 + B2 *train* tasks, B1 tasks (JSON), and pinned-I/O tasks mined from local source trees;
* ``quantum`` - QuantumLM r0 *train* tasks, the *train* split of an external Amendment-Q1 catalogue and its wave-3 /
                wave-4 train builders, all judged by the same executed harnesses (Qiskit / Stim / QuTiP);
* ``shield``  - SecLM *train* tasks (gcc ASan/UBSan or Python PoC + static scanner) and pinned-I/O security helpers.

Held-out hygiene (see :class:`HeldoutIndex`): the 32 clusters of each ``wave2_heldout_candidates/<domain>.json``, every
evaluation-split task of the HiveMind banks, the 48 X3 scoring-only quantum tasks, the external catalogue's own
validation/test_ext/OOD tasks and the 8 SecLM test tasks are off limits. A source task is dropped when its function name
equals a held-out function name, its prompt has char-5-gram Jaccard >= ``PROMPT_JACCARD`` with a held-out prompt, or
its reference / wrong code has Jaccard >= ``TASK_CODE_JACCARD`` with any held-out task code or held-out candidate body.
Every emitted candidate is audited again (``audit_rows``); any hit aborts the build.

Controls: a task is kept only if its reference passes and its wrong code fails the oracle on this machine.

Candidates per task: positives = reference, ``ast.unparse`` reflow, local renames (suffix and same-length), return
wrapping; negatives = wrong code and single-edit mutants of *every* positive variant (so many near-misses have the same
length as some positive). Every candidate is labelled by executing the oracle, never by intent. Per cluster, negatives
are selected to match the positives' lengths, and ids are ordered so the trainer's within-cluster pairing (first
positive x first negatives) pairs length-matched candidates.
"""

from __future__ import annotations

import argparse
import ast
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_jepa_x2_oracle_candidates import (  # noqa: E402
    jaccard,
    py_reformat,
    py_rename_locals,
    py_wrap_return,
    shingles,
)

DATA_ROOT = Path("/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa")
DEFAULT_HELDOUT_DIR = DATA_ROOT / "wave2_heldout_candidates"
DEFAULT_OUT_DIR = DATA_ROOT / "candidates_v2"
DOMAINS = ("bio", "quantum", "shield")
EVAL_SPLITS = frozenset({"test", "test_ext", "val", "validation"})
PROMPT_JACCARD = 0.70
TASK_CODE_JACCARD = 0.70
CANDIDATE_JACCARD = 0.85
MAX_POS_PER_CLUSTER = 8
MAX_NEG_PER_CLUSTER = 16
MUTANTS_PER_VARIANT = 6
TRAINER_MAX_PAIRS = 16
SCHEMA = "hivemind.jepa_x2.candidates_v2/1"


# --------------------------------------------------------------------------------------------------- tasks


def _log(msg: str) -> None:
    print(msg, flush=True)


@dataclass
class SourceTask:
    task_id: str
    domain: str
    prompt: str
    reference_code: str
    wrong_code: str
    test_harness: str
    source: str
    oracle: str  # "exec_harness" | "seclm_asan_poc" | "pinned_io_differential"
    language: str = "python"
    split_in_source: str = "train"
    obj: Any = field(default=None, repr=False)  # original task object when the oracle needs it
    origin: str = ""  # "relative/path.py::function" for mined tasks

    def fn_names(self) -> set[str]:
        return fn_names_of(self.reference_code) | fn_names_of(self.prompt)


def fn_names_of(text: str) -> set[str]:
    names = set(re.findall(r"\bdef\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", text))
    names |= set(re.findall(r"^[A-Za-z_][A-Za-z0-9_ \*]*?\b([A-Za-z_][A-Za-z0-9_]*)\s*\([^;{]*\)\s*\{", text, flags=re.MULTILINE))
    return {n for n in names if n not in {"if", "for", "while", "switch", "return", "main"}}


def _bench_task(t: Any, domain: str, source: str) -> SourceTask:
    return SourceTask(t.task_id, domain, t.prompt, t.reference_code, t.wrong_code, t.test_harness, source, "exec_harness",
                      split_in_source=t.split, obj=t)


def load_hivemind_bank_tasks(domain: str) -> tuple[list[SourceTask], list[Any]]:
    """``(train tasks, evaluation-split tasks)`` of the in-repo banks for ``domain``."""
    if domain == "bio":
        import biolm_b2_task_bank as bb2
        import biolm_oracle_verifier as bv

        banks = (("hivemind:biolm_r0", bv.BIO_BENCHMARK_TASKS), ("hivemind:biolm_b2", bb2.BIO_B2_TASKS))
    elif domain == "quantum":
        import quantum_b2_task_bank as qb2
        import quantumlm_oracle_verifier as qv

        banks = (("hivemind:quantum_r0", qv.QUANTUM_BENCHMARK_TASKS), ("hivemind:quantum_b2", qb2.QUANTUM_B2_TASKS))
    elif domain == "shield":
        import seclm_cve_oracle_verifier as sv

        train = [SourceTask(t.task_id, "shield", t.prompt, t.reference_patch, t.vulnerable_code, t.harness_code,
                            "hivemind:seclm", "seclm_asan_poc", language=t.language, split_in_source=t.split, obj=t)
                 for t in sv.SECURITY_BENCHMARK_TASKS if t.split == "train"]
        return train, [t for t in sv.SECURITY_BENCHMARK_TASKS if t.split != "train"]
    else:
        raise ValueError(domain)
    train = [_bench_task(t, domain, src) for src, bank in banks for t in bank if t.split == "train"]
    evals = [t for _, bank in banks for t in bank if t.split in EVAL_SPLITS]
    return train, evals


def load_task_json(path: Path, domain: str, source: str, *, splits: Sequence[str] | None = None) -> list[SourceTask]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload["tasks"] if isinstance(payload, dict) else payload
    out = []
    for t in rows:
        if splits is not None and t.get("split") not in splits:
            continue
        out.append(SourceTask(str(t["task_id"]), domain, t["prompt"], t["reference_code"], t["wrong_code"], t["test_harness"],
                              source, "exec_harness", split_in_source=str(t.get("split", "?"))))
    return out


def dump_builder_tasks(module_dir: Path, module: str, function: str, python_bin: str) -> list[dict[str, Any]]:
    """Call ``module.function()`` of an external tree in a subprocess and return its task dicts (nothing is written there)."""
    code = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(module_dir)!r})\n"
        f"import {module} as m\n"
        f"print('__TASKS__' + json.dumps(m.{function}()))\n"
    )
    with tempfile.TemporaryDirectory(prefix="jx2_dump_") as td:
        r = subprocess.run([python_bin, "-I", "-B", "-c", code], capture_output=True, text=True, timeout=300, cwd=td,
                           env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"})
    m = re.search(r"__TASKS__(.*)$", r.stdout, flags=re.MULTILINE)
    if r.returncode != 0 or not m:
        raise RuntimeError(f"{module}.{function} failed: {r.stderr[-400:]}")
    return json.loads(m.group(1))


def load_qc_catalogue(qc_dir: Path, python_bin: str) -> tuple[list[SourceTask], list[dict[str, Any]]]:
    """External Amendment-Q1 catalogue: ``(train tasks incl. wave-3/4 builders, its own held-out tasks)``."""
    loop = qc_dir / "solvers" / "quantumlm_loop"
    cat = json.loads((loop / "tasks" / "amendment_q1_tasks.json").read_text(encoding="utf-8"))
    ood = json.loads((loop / "tasks" / "ood_w5_tasks.json").read_text(encoding="utf-8"))
    train = [SourceTask(t["task_id"], "quantum", t["prompt"], t["reference_code"], t["wrong_code"], t["test_harness"],
                        "qc:amendment_q1", "exec_harness") for t in cat if t["split"] == "train"]
    own_heldout = [t for t in cat if t["split"] != "train"] + list(ood)
    for module, fn, label in (("harvest_wave3_expansion_cpu", "build_wave3_expansion_train_tasks", "qc:wave3"),
                              ("harvest_wave4_qc4_cpu", "build_wave4_qc4_train_tasks", "qc:wave4")):
        for t in dump_builder_tasks(loop, module, fn, python_bin):
            if t.get("split") == "train":
                train.append(SourceTask(t["task_id"], "quantum", t["prompt"], t["reference_code"], t["wrong_code"],
                                        t["test_harness"], label, "exec_harness"))
    return train, own_heldout


# Which mined functions belong to a domain (matched on "relative/path.py::name"): bio drops Lean / LLM / ingestion
# helpers that happen to live in the bio trees; shield keeps security and image-protection helpers only.
PIN_EXCLUDE = {"bio": r"(lean|llm|fidelity|runner|ingest|textbook/build)", "shield": r"$^"}
PIN_INCLUDE = {
    "bio": r".",
    "shield": r"(security|password|hash|hmac|_key\b|crypt|sanit|escape|banner_html|psnr|linf|fft_hf|inpainting|roi_mask|shannon)",
}


def load_pinned_tasks(root: Path, domain: str, source: str, python_bin: str, verify: Callable[[SourceTask, str], dict[str, Any]],
                      *, log: Callable[[str], None] | None = None) -> list[SourceTask]:
    """Pinned-I/O tasks from pure functions under ``root``; ``wrong_code`` = first single-edit mutant that fails."""
    import jepa_x2_pinned_io_tasks as pin

    log = log or _log
    out: list[SourceTask] = []
    seen: set[str] = set()
    for fn in pin.extract_pure_functions(root):
        key = f"{fn['path']}::{fn['name']}"
        if fn["name"] in seen or re.search(PIN_EXCLUDE[domain], key, re.I) or not re.search(PIN_INCLUDE[domain], key, re.I):
            continue
        pinned = pin.pin_task(fn, python_bin)
        if pinned is None:
            continue
        sig = pinned["signature"]
        doc = re.sub(r"\s+", " ", pinned["doc"].split("\n\n")[0]).strip()[:320]
        libs = " and NumPy" if "numpy" in pinned["imports"] else ""
        prompt = f"Write `{sig}` in Python{libs}: {doc}\n```python\n{pinned['imports']}def {sig}:\n"
        task = SourceTask(f"pin_{domain}_{fn['name']}", domain, prompt, pinned["reference_code"], "", pinned["test_harness"],
                          source, "pinned_io_differential", origin=key)
        if not verify(task, task.reference_code).get("passed"):
            continue
        import jepa_x2_pinned_io_tasks as _p

        for old, new in _p.iter_mutations():
            if old in task.reference_code:
                m = task.reference_code.replace(old, new, 1)
                if m == task.reference_code:
                    continue
                v = verify(task, m)
                if not v.get("passed") and v.get("stage") != "syntax_error":  # a real near-miss: it runs, and it is wrong
                    task.wrong_code = m
                    break
        if task.wrong_code:
            seen.add(fn["name"])
            out.append(task)
    log(json.dumps({"event": "pinned_tasks", "source": source, "n": len(out)}))
    return out


# --------------------------------------------------------------------------------------------------- held-out index

# Mined functions whose I/O specification is the one of a held-out task although names and code differ (checked by
# hand against the B2 prompts on 2026-12-20). Pearson-with-NaN vs Spearman-with-0 and zrank vs midranks were judged
# different specifications and are kept.
SPEC_OVERLAP_EXCLUSIONS: dict[str, dict[str, str]] = {
    "bio": {
        "residualize_linear": "biob2_test_ols_residualize (OLS residuals, constant-covariate guard; same source file)",
        "pool": "biob2_val_cell_weighted_pseudobulk (cell-weighted mean of expression)",
        "empirical_p": "biob2_val_paired_sign_flip_stat (one-sided (1 + #null >= obs) / (n + 1) p-value)",
    },
}


@dataclass
class HeldoutIndex:
    domain: str
    cluster_ids: set[str] = field(default_factory=set)
    fn_names: set[str] = field(default_factory=set)
    prompts: list[tuple[str, set[str]]] = field(default_factory=list)
    task_codes: list[tuple[str, set[str]]] = field(default_factory=list)
    candidate_bodies: list[tuple[str, set[str]]] = field(default_factory=list)
    sources: dict[str, int] = field(default_factory=dict)
    source_files: set[str] = field(default_factory=set)  # files the held-out tasks were derived from

    def add_task(self, task_id: str, prompt: str, codes: Sequence[str], source: str) -> None:
        self.cluster_ids.add(task_id)
        self.prompts.append((task_id, shingles(prompt)))
        for c in codes:
            if c:
                self.task_codes.append((task_id, shingles(c)))
                self.fn_names |= fn_names_of(c)
        self.fn_names |= fn_names_of(prompt)
        self.sources[source] = self.sources.get(source, 0) + 1

    def add_candidate(self, task_id: str, body: str) -> None:
        self.cluster_ids.add(task_id)
        self.candidate_bodies.append((task_id, shingles(body)))

    @staticmethod
    def _max(sh: set[str], pool: Sequence[tuple[str, set[str]]]) -> tuple[float, str]:
        best, who = 0.0, ""
        for tid, other in pool:
            j = jaccard(sh, other)
            if j > best:
                best, who = j, tid
        return best, who

    def task_leaks(self, task: SourceTask) -> list[str]:
        """Reasons why ``task`` is (a near copy of) a held-out task; empty list = clean."""
        reasons = []
        if task.origin:
            origin_file, _, origin_fn = task.origin.partition("::")
            if origin_file in self.source_files:
                reasons.append(f"derived from the same source file as a held-out task: {origin_file}")
            overlap = SPEC_OVERLAP_EXCLUSIONS.get(self.domain, {}).get(origin_fn)
            if overlap:
                reasons.append(f"same specification as held-out {overlap}")
        if task.task_id in self.cluster_ids:
            reasons.append(f"task_id is held out: {task.task_id}")
        shared = task.fn_names() & self.fn_names
        if shared:
            reasons.append(f"function name held out: {sorted(shared)}")
        jp, who = self._max(shingles(task.prompt), self.prompts)
        if jp >= PROMPT_JACCARD:
            reasons.append(f"prompt Jaccard {jp:.2f} with {who}")
        for kind, code in (("reference", task.reference_code), ("wrong", task.wrong_code)):
            if not code:
                continue
            sh = shingles(code)
            jt, who = self._max(sh, self.task_codes)
            if jt >= TASK_CODE_JACCARD:
                reasons.append(f"{kind} code Jaccard {jt:.2f} with held-out task {who}")
            jc, who = self._max(sh, self.candidate_bodies)
            if jc >= TASK_CODE_JACCARD:
                reasons.append(f"{kind} code Jaccard {jc:.2f} with held-out candidate of {who}")
        return reasons

    def body_leak(self, body: str) -> tuple[float, str]:
        sh = shingles(body)
        a = self._max(sh, self.candidate_bodies)
        b = self._max(sh, self.task_codes)
        return max(a, b)


def build_heldout_index(domain: str, heldout_dir: Path, *, qc_own_heldout: Sequence[Mapping[str, Any]] = ()) -> HeldoutIndex:
    """Everything that must stay unseen for ``domain`` (files AND tasks; asserts the two agree)."""
    idx = HeldoutIndex(domain)
    _, evals = load_hivemind_bank_tasks(domain)
    if domain == "shield":
        for t in evals:
            idx.add_task(t.task_id, t.prompt, [t.reference_patch, t.vulnerable_code], "hivemind:seclm_test")
        return idx
    for t in evals:
        idx.add_task(t.task_id, t.prompt, [t.reference_code, t.wrong_code], f"hivemind:{domain}_eval_splits")
    if domain == "bio":
        import biolm_b2_task_bank as bb2

        for t in evals:
            ref = bb2.BIO_B2_TASK_META.get(t.task_id, {}).get("source_ref", "")
            if ref.startswith("sim/"):  # provenance inside the oncology tree
                idx.source_files.add(ref.split("::")[0])
    f = heldout_dir / f"{domain}.json"
    payload = json.loads(f.read_text(encoding="utf-8"))
    file_clusters = {r["task_id"] for r in payload["rows"]}
    bank_ids = {t.task_id for t in evals}
    missing = file_clusters - bank_ids
    if missing:
        raise RuntimeError(f"held-out file {f} has clusters without a bank task: {sorted(missing)[:5]}")
    for r in payload["rows"]:
        idx.add_candidate(r["task_id"], r["body"])
    idx.sources[f"file:{f.name}"] = len(file_clusters)
    if domain == "quantum":
        import quantum_x3_task_bank as qx3

        for t in qx3.QUANTUM_X3_TASKS:
            idx.add_task(t.task_id, t.prompt, [t.reference_code, t.wrong_code], "hivemind:quantum_x3_scoring_only")
        for t in qc_own_heldout:
            idx.add_task(str(t["task_id"]), t["prompt"], [t["reference_code"], t["wrong_code"]], "qc:own_heldout")
    return idx


def audit_rows(rows: Sequence[Mapping[str, Any]], idx: HeldoutIndex) -> list[dict[str, Any]]:
    """Leaks among emitted candidate rows: held-out cluster id, held-out function name, or near-copy of held-out code."""
    leaks = []
    for r in rows:
        cluster = str(r.get("cluster") or r.get("task_id"))
        body = str(r.get("code") or r.get("body") or "")
        why = []
        if cluster in idx.cluster_ids:
            why.append("cluster id held out")
        shared = fn_names_of(body) & idx.fn_names
        if shared:
            why.append(f"function name held out: {sorted(shared)}")
        j, who = idx.body_leak(body)
        if j >= CANDIDATE_JACCARD:
            why.append(f"body Jaccard {j:.2f} with held-out {who}")
        if why:
            leaks.append({"id": r.get("id"), "cluster": cluster, "reasons": why})
    return leaks


# --------------------------------------------------------------------------------------------------- oracle


def make_verifier(domain: str) -> Callable[[SourceTask, str], dict[str, Any]]:
    import biolm_oracle_verifier as bv
    import quantumlm_oracle_verifier as qv
    import seclm_cve_oracle_verifier as sv

    def verify(task: SourceTask, code: str) -> dict[str, Any]:
        if task.oracle == "seclm_asan_poc":
            return sv.verify_security_patch(task.obj, code)
        if domain == "quantum":
            qt = qv.QuantumBenchmarkTask(task.task_id, "train", "v2", task.task_id, task.prompt, task.reference_code,
                                         task.wrong_code, task.test_harness)
            return qv.verify_quantum_task(qt, code, timeout_s=20.0)
        bt = bv.BioBenchmarkTask(task.task_id, "train", "v2", task.task_id, task.prompt, task.reference_code,
                                 task.wrong_code, task.test_harness)
        return bv.verify_biolm_code_task(bt, code, timeout_s=15.0)

    return verify


# --------------------------------------------------------------------------------------------------- candidates


def same_length_rename(code: str) -> str:
    """Rename function-local variables to *different names of the same length* (semantics- and length-preserving)."""
    tree = ast.parse(code)
    taken = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.arg for n in ast.walk(tree) if isinstance(n, ast.arg)}
    taken |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    taken |= {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    for fn in [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
        a = fn.args
        params = {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs} | {x.arg for x in (a.vararg, a.kwarg) if x}
        declared = {nm for n in ast.walk(fn) if isinstance(n, (ast.Global, ast.Nonlocal)) for nm in n.names}
        stores = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)} - params - declared
        mapping: dict[str, str] = {}
        for name in sorted(stores):
            for repl in ("q", "z", "w", "k", "j"):
                cand = (name[:-1] + repl) if len(name) > 1 else repl
                if cand != name and cand not in taken and cand.isidentifier():
                    mapping[name] = cand
                    taken.add(cand)
                    break
        for n in ast.walk(fn):
            if isinstance(n, ast.Name) and n.id in mapping:
                n.id = mapping[n.id]
    return ast.unparse(tree)


def c_reflow_safe(code: str) -> str:
    """Collapse runs of blank lines and trailing spaces in C (keeps preprocessor lines intact)."""
    return re.sub(r"[ \t]+\n", "\n", re.sub(r"\n{2,}", "\n", code))


def mutate(code: str, limit: int) -> list[str]:
    import jepa_x2_pinned_io_tasks as pin

    out: list[str] = []
    for old, new in pin.iter_mutations():
        if old in code:
            m = code.replace(old, new, 1)
            if m != code and m not in out:
                out.append(m)
        if len(out) >= limit:
            break
    return out


def candidate_texts(task: SourceTask) -> list[tuple[str, str]]:
    """``(kind, code)`` before labelling: positive-intent variants, wrong code, and mutants of every variant."""
    variants: list[tuple[str, str]] = [("reference", task.reference_code)]
    if task.language == "python":
        for kind, fn in (("reflow", py_reformat), ("localrename", py_rename_locals), ("samelen", same_length_rename),
                         ("localwrap", py_wrap_return)):
            try:
                variants.append((kind, fn(task.reference_code)))
            except (SyntaxError, ValueError, RecursionError):
                pass
    else:
        import seclm_cve_oracle_verifier as sv

        variants += [(f"rename{k}", sv.rename_security_code_identifiers(task.reference_code, seed_idx=k)) for k in range(2)]
        variants.append(("reflow", c_reflow_safe(task.reference_code)))
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for kind, code in variants:
        if code and code not in seen:
            seen.add(code)
            out.append((kind, code))
    if task.wrong_code and task.wrong_code not in seen:
        seen.add(task.wrong_code)
        out.append(("wrong", task.wrong_code))
    for kind, code in list(out):
        if kind == "wrong":
            continue
        for i, m in enumerate(mutate(code, MUTANTS_PER_VARIANT)):
            if m not in seen:
                seen.add(m)
                out.append((f"mutant-{kind}-{i}", m))
    return out


def select_length_balanced(pos: list[dict[str, Any]], neg: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Keep <= MAX_POS positives and <= MAX_NEG negatives, negatives chosen to match the positives' lengths.

    Order (it becomes the id order): the first positive is the one closest to the negatives' median length, and the
    negatives are sorted by length distance to it, so the trainer's pairing (first positive x first negatives) is
    length-matched where the data allow.
    """
    if not pos or not neg:
        return pos[:MAX_POS_PER_CLUSTER], neg[:MAX_NEG_PER_CLUSTER]
    pos = sorted(pos, key=lambda r: (r["kind"] != "reference", r["len_chars"]))[: MAX_POS_PER_CLUSTER]
    free = sorted(neg, key=lambda r: r["len_chars"])
    chosen: list[dict[str, Any]] = []
    while free and len(chosen) < MAX_NEG_PER_CLUSTER:
        progressed = False
        for p in pos:
            if not free or len(chosen) >= MAX_NEG_PER_CLUSTER:
                break
            n = min(free, key=lambda r: (abs(r["len_chars"] - p["len_chars"]), r["kind"]))
            chosen.append(n)
            free.remove(n)
            progressed = True
        if not progressed:
            break
    med = statistics.median(r["len_chars"] for r in chosen)
    pos = sorted(pos, key=lambda r: (abs(r["len_chars"] - med), r["kind"]))
    anchor = pos[0]["len_chars"]
    chosen = sorted(chosen, key=lambda r: (abs(r["len_chars"] - anchor), r["kind"]))
    return pos, chosen


def build_domain(tasks: Sequence[SourceTask], idx: HeldoutIndex, verify: Callable[[SourceTask, str], dict[str, Any]], *,
                 workers: int = 2, log: Callable[[str], None] | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[SourceTask]]:
    """``(rows, excluded, kept_tasks)``: decontaminate, dedup, run controls, label, balance."""
    log = log or _log
    excluded: list[dict[str, Any]] = []
    kept: list[SourceTask] = []
    kept_sh: list[tuple[str, set[str]]] = []
    for t in tasks:
        reasons = idx.task_leaks(t)
        if reasons:
            excluded.append({"task_id": t.task_id, "source": t.source, "stage": "heldout_decontamination", "reasons": reasons})
            continue
        sh = shingles(t.reference_code)
        dup = next((tid for tid, o in kept_sh if jaccard(sh, o) >= CANDIDATE_JACCARD), None)
        same_fn = next((k.task_id for k in kept if (k.fn_names() & t.fn_names()) and t.oracle != "seclm_asan_poc"), None)
        if dup or same_fn:
            excluded.append({"task_id": t.task_id, "source": t.source, "stage": "cross_source_dedup",
                             "reasons": [f"duplicate of {dup or same_fn}"]})
            continue
        kept.append(t)
        kept_sh.append((t.task_id, sh))

    def controls(t: SourceTask) -> tuple[SourceTask, bool, bool]:
        return t, bool(verify(t, t.reference_code).get("passed")), bool(t.wrong_code) and not verify(t, t.wrong_code).get("passed")

    with ThreadPoolExecutor(max_workers=workers) as ex:
        ctl = list(ex.map(controls, kept))
    good = []
    for t, ref_ok, wrong_fails in ctl:
        if ref_ok and wrong_fails:
            good.append(t)
        else:
            excluded.append({"task_id": t.task_id, "source": t.source, "stage": "controls",
                             "reasons": [f"reference_passes={ref_ok}", f"wrong_fails={wrong_fails}"]})
    log(json.dumps({"event": "controls", "domain": idx.domain, "in": len(tasks), "after_decontam_dedup": len(kept), "passed_controls": len(good)}))

    jobs = [(t, kind, code) for t in good for kind, code in candidate_texts(t)]

    def label(job: tuple[SourceTask, str, str]) -> dict[str, Any]:
        t, kind, code = job
        v = verify(t, code)
        return {"task": t, "kind": kind, "code": code, "passed": bool(v.get("passed")), "stage": v.get("stage")}

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        labelled = list(ex.map(label, jobs))
    log(json.dumps({"event": "labelled", "domain": idx.domain, "n": len(labelled), "seconds": round(time.perf_counter() - t0, 1)}))

    rows: list[dict[str, Any]] = []
    for t in good:
        mine = [x for x in labelled if x["task"] is t]
        recs = []
        for x in mine:
            if not x["passed"] and x["stage"] == "syntax_error":
                continue  # a candidate that does not even compile is not a near-miss
            j, _ = idx.body_leak(x["code"])
            recs.append({"task_id": t.task_id, "cluster": t.task_id, "domain": t.domain, "prompt": t.prompt, "code": x["code"],
                         "body": x["code"], "kind": x["kind"], "family": x["kind"].split("-")[0], "passed": x["passed"],
                         "label": int(x["passed"]), "oracle": t.oracle, "oracle_stage": x["stage"], "source": t.source,
                         "language": t.language, "len_chars": len(x["code"]), "max_heldout_jaccard": round(j, 4)})
        pos, neg = select_length_balanced([r for r in recs if r["passed"]], [r for r in recs if not r["passed"]])
        if not pos or not neg:
            excluded.append({"task_id": t.task_id, "source": t.source, "stage": "one_label_only",
                             "reasons": [f"positives={len(pos)}", f"negatives={len(neg)}"]})
            continue
        for i, r in enumerate(pos):
            r["id"] = f"{t.task_id}::p{i:02d}"
        for i, r in enumerate(neg):
            r["id"] = f"{t.task_id}::n{i:02d}"
        rows += pos + neg
    emitted = {r["cluster"] for r in rows}
    return rows, excluded, [t for t in good if t.task_id in emitted]


# --------------------------------------------------------------------------------------------------- metrics


def oriented_length_auroc(rows: Sequence[Mapping[str, Any]]) -> float:
    pos = [len(str(r["code"])) for r in rows if int(r["label"]) == 1]
    neg = [len(str(r["code"])) for r in rows if int(r["label"]) == 0]
    if not pos or not neg:
        return float("nan")
    wins = sum(1.0 if p > q else 0.5 if p == q else 0.0 for p in pos for q in neg)
    a = wins / (len(pos) * len(neg))
    return max(a, 1.0 - a)


def domain_metrics(rows: Sequence[Mapping[str, Any]], domain: str) -> dict[str, Any]:
    """What the trainer and the held-out gate will see: trainer-built pairs, length bias, length-matched subset."""
    from hivemind.jepa.heldout_adapter_gate import length_matched_subset
    from hivemind.jepa.nearmiss_dpo_objective import build_within_cluster_preference_pairs

    out: dict[str, Any] = {}
    langs = sorted({str(r.get("language", "python")) for r in rows})
    pairs: list[Any] = []
    stats_all: dict[str, int] = {}
    for lang in langs:
        sub = [r for r in rows if str(r.get("language", "python")) == lang]
        gw = {"python": "python", "c": "cpp"}.get(lang, lang)
        p, st = build_within_cluster_preference_pairs(sub, domain=domain, max_pairs_per_cluster=TRAINER_MAX_PAIRS, language=gw)
        pairs += p
        for k, v in st.items():
            stats_all[k] = stats_all.get(k, 0) + v
    longer = sum(len(p.chosen_code) > len(p.rejected_code) for p in pairs)
    equal = sum(len(p.chosen_code) == len(p.rejected_code) for p in pairs)
    clusters = sorted({r["cluster"] for r in rows})
    mixed = {r["cluster"] for r in rows if r["label"] == 1} & {r["cluster"] for r in rows if r["label"] == 0}
    items = [{"cluster": r["cluster"], "code": r["code"], "label": int(r["label"])} for r in rows]
    lm = length_matched_subset(items)
    rel = [abs(len(p.chosen_code) - len(p.rejected_code)) / max(len(p.chosen_code), len(p.rejected_code)) for p in pairs]
    out.update({
        "clusters": len(clusters), "clusters_with_both_labels": len(mixed), "candidates": len(rows),
        "positives": sum(int(r["label"]) for r in rows), "negatives": sum(1 - int(r["label"]) for r in rows),
        "trainer_pairs": len(pairs), "trainer_pair_stats": stats_all,
        "trainer_pair_clusters": len({p.cluster for p in pairs}),
        "chosen_longer_rate": round(longer / len(pairs), 4) if pairs else None,
        "chosen_equal_length_rate": round(equal / len(pairs), 4) if pairs else None,
        "median_relative_length_gap": round(statistics.median(rel), 4) if rel else None,
        "length_only_auroc_oriented": round(oriented_length_auroc(items), 4),
        "length_matched_items": len(lm), "length_matched_clusters": len({items[k]["cluster"] for k in lm}),
        "estimated_val_clusters_at_0.25": max(1, int(round(len(mixed) * 0.25))),
        "target_clusters": 48, "meets_target_48": len(mixed) >= 48,
        "by_source": {s: len({r["cluster"] for r in rows if r["source"] == s}) for s in sorted({r["source"] for r in rows})},
        "by_oracle": {o: len({r["cluster"] for r in rows if r["oracle"] == o}) for o in sorted({r["oracle"] for r in rows})},
    })
    return out


def baseline_metrics(pairs_path: Path) -> dict[str, Any]:
    """Length bias of an earlier run's train+val pairs, for comparison."""
    pairs = []
    for name in ("train_pairs.jsonl", "val_pairs.jsonl"):
        f = pairs_path / name
        if f.is_file():
            pairs += [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    if not pairs:
        return {}
    longer = sum(len(p["chosen_code"]) > len(p["rejected_code"]) for p in pairs)
    return {"pairs": len(pairs), "clusters": len({p["cluster"] for p in pairs}), "chosen_longer_rate": round(longer / len(pairs), 4)}


# --------------------------------------------------------------------------------------------------- main


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_head(path: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True, timeout=10).strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def shield_heldout_rows(verify: Callable[[SourceTask, str], dict[str, Any]], workers: int) -> list[dict[str, Any]]:
    """Oracle-labelled candidates for the 8 SecLM test tasks (an evaluation file; never training data)."""
    import seclm_cve_oracle_verifier as sv

    tasks = [SourceTask(t.task_id, "shield", t.prompt, t.reference_patch, t.vulnerable_code, t.harness_code, "hivemind:seclm_test",
                        "seclm_asan_poc", language=t.language, split_in_source=t.split, obj=t)
             for t in sv.SECURITY_BENCHMARK_TASKS if t.split != "train"]
    jobs = [(t, k, c) for t in tasks for k, c in candidate_texts(t)]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(lambda j: (j, verify(j[0], j[2])), jobs))
    return [{"task_id": t.task_id, "kind": k, "body": c, "passed": bool(v.get("passed")), "oracle_stage": v.get("stage"),
             "prompt": t.prompt, "language": t.language} for (t, k, c), v in res]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--domains", nargs="+", choices=DOMAINS, default=list(DOMAINS))
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--heldout-dir", type=Path, default=DEFAULT_HELDOUT_DIR)
    ap.add_argument("--b1-json", type=Path, default=None, help="BioLM B1 tasks JSON (all splits are used for training)")
    ap.add_argument("--bio-pin-root", type=Path, nargs="*", default=[], help="source trees mined for pinned-I/O bio tasks")
    ap.add_argument("--shield-pin-root", type=Path, nargs="*", default=[], help="source trees mined for pinned-I/O shield tasks")
    ap.add_argument("--qc-dir", type=Path, default=None, help="external quantum catalogue checkout (Amendment-Q1 layout)")
    ap.add_argument("--baseline-pairs", type=Path, nargs="*", default=[], help="earlier run dirs with train/val_pairs.jsonl")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--audit", type=Path, default=None, help="only audit this candidate file against --domains[0] held-out")
    args = ap.parse_args(argv)

    import biolm_oracle_verifier as bv

    python_bin = str(bv.SCI_VENV_PYTHON) if bv.SCI_VENV_PYTHON.is_file() else sys.executable
    out_dir: Path = args.out_dir
    if str(out_dir.resolve()).startswith("/opt/hivemind/t4"):
        print("REFUSED: protected directory", file=sys.stderr)
        return 2

    qc_train: list[SourceTask] = []
    qc_own: list[dict[str, Any]] = []
    if args.qc_dir is not None and "quantum" in args.domains:
        qc_train, qc_own = load_qc_catalogue(args.qc_dir, python_bin)

    if args.audit is not None:
        dom = args.domains[0]
        idx = build_heldout_index(dom, args.heldout_dir, qc_own_heldout=qc_own)
        raw = args.audit.read_text(encoding="utf-8")
        rows = [json.loads(x) for x in raw.splitlines() if x.strip()] if args.audit.suffix == ".jsonl" else json.loads(raw)["rows"]
        leaks = audit_rows(rows, idx)
        print(json.dumps({"file": str(args.audit), "rows": len(rows), "leaks": len(leaks), "examples": leaks[:5]}, indent=1))
        return 1 if leaks else 0

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "schema": SCHEMA, "written_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "builder": "scripts/build_jepa_x2_candidates_v2.py", "builder_commit": _git_head(REPO_ROOT),
        "thresholds": {"prompt_jaccard": PROMPT_JACCARD, "task_code_jaccard": TASK_CODE_JACCARD,
                       "candidate_jaccard": CANDIDATE_JACCARD, "max_pos_per_cluster": MAX_POS_PER_CLUSTER,
                       "max_neg_per_cluster": MAX_NEG_PER_CLUSTER, "trainer_max_pairs_per_cluster": TRAINER_MAX_PAIRS},
        "oracle_python": python_bin, "domains": {}, "files": {},
        "sources": {"qc_dir": str(args.qc_dir) if args.qc_dir else None, "qc_commit": _git_head(args.qc_dir) if args.qc_dir else None,
                    "b1_json": str(args.b1_json) if args.b1_json else None,
                    "bio_pin_roots": {str(p): _git_head(p) for p in args.bio_pin_root},
                    "shield_pin_roots": {str(p): _git_head(p) for p in args.shield_pin_root}},
        "baselines": {str(p): baseline_metrics(p) for p in args.baseline_pairs},
    }
    previous = out_dir / "manifest.json"
    if previous.is_file():  # keep the metrics of domains not rebuilt in this run (their files are re-hashed below)
        old_manifest = json.loads(previous.read_text(encoding="utf-8"))
        manifest["domains"] = {d: m for d, m in old_manifest.get("domains", {}).items() if d not in args.domains}
        manifest["previous_runs"] = old_manifest.get("previous_runs", []) + [
            {"written_utc": old_manifest.get("written_utc"), "domains": sorted(old_manifest.get("domains", {})),
             "builder_commit": old_manifest.get("builder_commit")}]
    for dom in args.domains:
        verify = make_verifier(dom)
        idx = build_heldout_index(dom, args.heldout_dir, qc_own_heldout=qc_own)
        tasks, _ = load_hivemind_bank_tasks(dom)
        if dom == "bio" and args.b1_json is not None:
            tasks += load_task_json(args.b1_json, "bio", "hivemind:biolm_b1")
        if dom == "quantum":
            tasks += qc_train
        for root in (args.bio_pin_root if dom == "bio" else args.shield_pin_root if dom == "shield" else []):
            tasks += load_pinned_tasks(root, dom, f"pinned:{root.name}", python_bin, verify)
        rows, excluded, good = build_domain(tasks, idx, verify, workers=args.workers)
        leaks = audit_rows(rows, idx)
        if leaks:
            raise RuntimeError(f"{dom}: {len(leaks)} held-out leaks after decontamination, e.g. {leaks[:3]}")
        metrics = domain_metrics(rows, dom)
        metrics["heldout_index"] = {"clusters": len(idx.cluster_ids), "function_names": len(idx.fn_names), "sources": idx.sources}
        metrics["tasks_in"] = len(tasks)
        metrics["tasks_kept"] = len(good)
        metrics["tasks_excluded_by_stage"] = {s: sum(e["stage"] == s for e in excluded) for s in sorted({e["stage"] for e in excluded})}
        cand = out_dir / f"{dom}_train_candidates.jsonl"
        cand.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
        spec = out_dir / f"{dom}_tasks.json"
        spec.write_text(json.dumps([{k: v for k, v in asdict(t).items() if k != "obj"} for t in good], indent=1) + "\n", encoding="utf-8")
        exc = out_dir / f"{dom}_excluded_tasks.json"
        exc.write_text(json.dumps(excluded, indent=1) + "\n", encoding="utf-8")
        manifest["domains"][dom] = metrics
        print(json.dumps({"domain": dom, **{k: v for k, v in metrics.items() if k not in ("trainer_pair_stats", "heldout_index")}}), flush=True)
        if dom == "shield":
            ho = shield_heldout_rows(verify, args.workers)
            hf = out_dir / "shield_heldout_candidates.json"
            hf.write_text(json.dumps({"schema": "hivemind.jepa_x2.honest_auroc/1", "domain": "shield", "bank": "seclm_test",
                                      "note": "evaluation only; never train on these clusters", "rows": ho}, indent=1) + "\n",
                          encoding="utf-8")
    for f in sorted(out_dir.glob("*")):
        if f.is_file() and f.name != "manifest.json":
            manifest["files"][f.name] = {"sha256": _sha256(f), "bytes": f.stat().st_size}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
