#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Oracle-labelled held-out candidates for honest JEPA-X specialist AUROC, model-scored, task-cluster bootstrap CI.

Why: the JEPA-X² dispatch (PR #1173) asks for "honest AUROC on N >= 48 deduplicated pairs with a 95 % CI and a paired
warm-start vs treatment delta", but the domain oracle verifiers only grade single solutions. This script measures it.

Rust/Verus (``--domain rust_verus``), held-out test split only (8 tasks):
  * positives  = the reference body and semantics-preserving alpha-renamings of it;
  * negatives  = the task's known-wrong body and single-edit mutants of the reference (operator / constant / boolean flips);
  * every candidate is labelled by the REAL oracle (Verus + Z3, ``verify_verus_proof``), never by intent;
  * candidates with char 5-gram Jaccard >= 0.85 to any TRAIN-task reference are dropped (no train/test leakage).
Score = mean per-token log-probability of the candidate body given the task prompt (higher = the model prefers it).
AUROC(pass vs fail), 95 % CI from a task-cluster bootstrap (candidates of one task are not independent), and the paired
delta checkpoint - base computed on the same bootstrap resamples. ``--candidates-only`` builds and labels on CPU only.

Bio (``--domain bio``): the 8 held-out BioLM test tasks; positives = reference, ``ast.unparse`` reformat and a renaming
of function-local variables (never parameters); negatives = the known-wrong code and single-edit mutants; every candidate
is labelled by executing the task's BioPython/GUDHI harness (``verify_biolm_code_task``).

``--pairs-jsonl`` also writes the scored candidates in the PR #1177 ``honest_auroc`` schema (``id``, ``label``, ``score``,
``prompt``, ``code``, ``family``, ``cluster``) so the launcher's statistics contract can consume them.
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
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

CKPT_DIR = Path("/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa")
MIN_PER_CLASS = 24
DEDUP_JACCARD = 0.85
# single-edit mutations applied to the reference body: (old, new); each yields at most one mutant (first occurrence)
MUTATIONS: tuple[tuple[str, str], ...] = (
    (">=", ">"), ("<=", "<"), (" > ", " < "), (" < ", " > "), (" + ", " - "), (" - ", " + "),
    ("==", "!="), ("&&", "||"), ("||", "&&"), ("0", "1"), ("1", "0"), ("true", "false"), ("false", "true"),
    (" and ", " or "), (" or ", " and "), ("True", "False"), ("False", "True"), ("[0]", "[1]"), ("[-1]", "[0]"),
)
DEFAULT_CHECKPOINTS = {"rust_verus": "jepa_rustlm_7b_nf4_p0.pt", "bio": "jepa_bio_v2_7b_p0.pt", "quantum": "jepa_quantumlm_7b_nf4_p0.pt"}


def shingles(text: str, k: int = 5) -> set[str]:
    s = re.sub(r"\s+", " ", text)
    return {s[i : i + k] for i in range(max(1, len(s) - k + 1))}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / max(1, len(a | b))


def mutants(body: str, *, limit: int = 6) -> list[str]:
    """Distinct single-edit mutants of ``body`` (first occurrence of each mutation), in MUTATIONS order."""
    out: list[str] = []
    for old, new in MUTATIONS:
        if old in body:
            m = body.replace(old, new, 1)
            if m != body and m not in out:
                out.append(m)
        if len(out) >= limit:
            break
    return out


def reflow(body: str) -> str:
    """The same body on one line (whitespace-only change)."""
    return re.sub(r"\s+", " ", body).strip()


def rename_locals(body: str, suffix: str = "_r") -> str:
    """Rename only ``let``-bound locals (never parameters of the locked signature): semantics-preserving."""
    out = body
    for name in sorted(set(re.findall(r"\blet\s+(?:mut\s+)?([a-z_][a-z0-9_]*)", body)), key=len, reverse=True):
        out = re.sub(rf"\b{re.escape(name)}\b", name + suffix, out)
    return out


def py_reformat(code: str) -> str:
    """Canonical re-serialisation of Python source (drops comments and formatting only)."""
    return ast.unparse(ast.parse(code))


def py_rename_locals(code: str, suffix: str = "_r") -> str:
    """Rename variables assigned inside each function (never its parameters, globals or nonlocals)."""
    tree = ast.parse(code)
    for fn in [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
        a = fn.args
        params = {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs}
        params |= {x.arg for x in (a.vararg, a.kwarg) if x is not None}
        declared = {name for n in ast.walk(fn) if isinstance(n, (ast.Global, ast.Nonlocal)) for name in n.names}
        stores = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)} - params - declared
        for n in ast.walk(fn):
            if isinstance(n, ast.Name) and n.id in stores:
                n.id += suffix
    return ast.unparse(tree)


VALID_BANKS: tuple[str, ...] = ("r0", "b2", "combined")


def py_wrap_return(code: str, var_name: str = "_res") -> str:
    """Bind a function's final `return expr` to a local variable before returning (semantics-preserving)."""
    tree = ast.parse(code)
    changed = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            last = node.body[-1]
            if isinstance(last, ast.Return) and last.value is not None and not isinstance(last.value, ast.Name):
                assign = ast.Assign(targets=[ast.Name(id=var_name, ctx=ast.Store())], value=last.value)
                node.body[-1] = assign
                node.body.append(ast.Return(value=ast.Name(id=var_name, ctx=ast.Load())))
                changed = True
    if not changed:
        return code
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


def auroc(pos: Sequence[float], neg: Sequence[float]) -> float:
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for p in pos:
        for q in neg:
            wins += 1.0 if p > q else (0.5 if p == q else 0.0)
    return wins / (len(pos) * len(neg))


def cluster_bootstrap(rows: Sequence[dict[str, Any]], keys: Sequence[str], *, n_boot: int = 10_000, seed: int = 20261216) -> dict[str, Any]:
    """AUROC per score key with a task-cluster bootstrap CI; if two keys, also the paired delta keys[1] - keys[0]."""
    tasks = sorted({r["task_id"] for r in rows})
    by_task = {t: [r for r in rows if r["task_id"] == t] for t in tasks}

    def au(sample: Sequence[dict[str, Any]], key: str) -> float:
        return auroc([r[key] for r in sample if r["passed"]], [r[key] for r in sample if not r["passed"]])

    point = {k: au(rows, k) for k in keys}
    rng = random.Random(seed)
    boots: dict[str, list[float]] = {k: [] for k in keys}
    deltas: list[float] = []
    for _ in range(n_boot):
        sample = [r for t in (rng.choice(tasks) for _ in tasks) for r in by_task[t]]
        vals = {k: au(sample, k) for k in keys}
        if any(math.isnan(v) for v in vals.values()):  # a resample with one class only: skip
            continue
        for k in keys:
            boots[k].append(vals[k])
        if len(keys) == 2:
            deltas.append(vals[keys[1]] - vals[keys[0]])

    def ci(v: list[float]) -> list[float]:
        v = sorted(v)
        return [round(v[int(0.025 * len(v))], 4), round(v[int(0.975 * len(v)) - 1], 4)] if v else [float("nan")] * 2

    out: dict[str, Any] = {"n_tasks": len(tasks), "n_boot_used": len(boots[keys[0]])}
    for k in keys:
        out[k] = {"auroc": round(point[k], 4), "ci95": ci(boots[k])}
    if len(keys) == 2:
        out["delta"] = {"point": round(point[keys[1]] - point[keys[0]], 4), "ci95": ci(deltas)}
    return out


def _finalize(task_id: str, prompt: str, cands: list[tuple[str, str]], train_refs: list[set[str]], verify) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for kind, body in cands:
        if not body or body in seen:
            continue
        seen.add(body)
        sh = shingles(body)
        max_j = max((jaccard(sh, tr) for tr in train_refs), default=0.0)
        if max_j >= DEDUP_JACCARD:
            continue
        row = {"task_id": task_id, "kind": kind, "body": body, "max_train_jaccard": round(max_j, 4), "prompt": prompt}
        if verify is not None:
            v = verify(body)
            row["passed"] = bool(v.get("passed"))
            row["oracle_stage"] = v.get("stage")
        rows.append(row)
    return rows


def _select_bank_tasks(
    base_tasks: Sequence[Any],
    b2_tasks: Sequence[Any],
    *,
    bank: str,
    include_val: bool = False,
) -> tuple[list[Any], list[Any]]:
    """Return `(train_tasks_all, eval_tasks)` for `bank` in `{'r0', 'b2', 'combined'}` with zero train leakage."""
    if bank not in VALID_BANKS:
        raise ValueError(f"Unsupported bank '{bank}'. Expected one of {VALID_BANKS}.")
    train_all = [t for t in (*base_tasks, *b2_tasks) if t.split == "train"]
    eval_splits = ("test", "test_ext", "val", "validation") if include_val else ("test", "test_ext")
    if bank == "r0":
        pool: Sequence[Any] = base_tasks
    elif bank == "b2":
        pool = b2_tasks
    else:
        pool = (*base_tasks, *b2_tasks)
    seen_ids: set[str] = set()
    eval_tasks: list[Any] = []
    for t in pool:
        if t.split in eval_splits and t.task_id not in seen_ids:
            seen_ids.add(t.task_id)
            eval_tasks.append(t)
    return train_all, eval_tasks


def build_bio_candidates(
    *, mutant_limit: int = 6, label: bool = True, bank: str = "r0", include_val: bool = False
) -> list[dict[str, Any]]:
    """Oracle-labelled candidates for BioLM held-out tasks (`r0`, `b2` Oncology, or `combined`)."""
    import biolm_oracle_verifier as bv

    b2_tasks: Sequence[Any] = ()
    if bank in ("b2", "combined"):
        import biolm_b2_task_bank as bb2

        b2_tasks = bb2.BIO_B2_TASKS
    train_all, eval_tasks = _select_bank_tasks(bv.BIO_BENCHMARK_TASKS, b2_tasks, bank=bank, include_val=include_val)
    return build_python_candidates(
        eval_tasks,
        bv.verify_biolm_code_task,
        mutant_limit=mutant_limit,
        label=label,
        train_tasks=train_all,
        extra_renames=(bank != "r0"),
    )


def build_quantum_candidates(
    *, mutant_limit: int = 6, label: bool = True, bank: str = "r0", include_val: bool = False
) -> list[dict[str, Any]]:
    """Oracle-labelled candidates for QuantumLM held-out tasks (`r0`, `b2` pure-NumPy, or `combined`)."""
    import quantumlm_oracle_verifier as qv

    b2_tasks: Sequence[Any] = ()
    if bank in ("b2", "combined"):
        import quantum_b2_task_bank as qb2

        b2_tasks = qb2.QUANTUM_B2_TASKS
    train_all, eval_tasks = _select_bank_tasks(qv.QUANTUM_BENCHMARK_TASKS, b2_tasks, bank=bank, include_val=include_val)
    return build_python_candidates(
        eval_tasks,
        qv.verify_quantum_task,
        mutant_limit=mutant_limit,
        label=label,
        train_tasks=train_all,
        extra_renames=(bank != "r0"),
    )


def build_python_candidates(
    all_tasks: Sequence[Any],
    verify_fn: Any,
    *,
    mutant_limit: int = 6,
    label: bool = True,
    train_tasks: Sequence[Any] | None = None,
    extra_renames: bool = False,
) -> list[dict[str, Any]]:
    """Shared Python builder: tasks expose split, task_id, prompt, reference_code, wrong_code; verify_fn(task, code)."""
    train_pool = train_tasks if train_tasks is not None else [t for t in all_tasks if t.split == "train"]
    train_refs = [shingles(t.reference_code) for t in train_pool]
    eval_pool = all_tasks if train_tasks is not None else [t for t in all_tasks if t.split in ("test", "test_ext")]
    rows: list[dict[str, Any]] = []
    for task in eval_pool:
        ref = task.reference_code
        cands = [("reference", ref)]
        transforms: list[tuple[str, Any]] = [("reflow", py_reformat), ("localrename", py_rename_locals)]
        if extra_renames:
            transforms.extend(
                [
                    ("localrename_v2", lambda s: py_rename_locals(s, suffix="_v2")),
                    ("localwrap", py_wrap_return),
                    ("localwrap_v2", lambda s: py_wrap_return(s, var_name="_out")),
                ]
            )
        for kind, fn in transforms:
            try:
                cands.append((kind, fn(ref)))
            except SyntaxError:
                pass
        cands += [("wrong_body", task.wrong_code)]
        cands += [(f"mutant_{i}", m) for i, m in enumerate(mutants(ref, limit=mutant_limit))]
        verify = (lambda body, _t=task: verify_fn(_t, body)) if label else None
        rows += _finalize(task.task_id, task.prompt, cands, train_refs, verify)
    return rows


def build_rust_candidates(
    *, renames: int = 3, mutant_limit: int = 6, label: bool = True, bank: str = "r0", include_val: bool = False
) -> list[dict[str, Any]]:
    """Oracle-labelled candidates for Verus held-out tasks (`r0`, `b2`, or `combined`, deduplicated vs train)."""
    import rust_verus_oracle_verifier as rv

    b2_tasks: Sequence[Any] = ()
    if bank in ("b2", "combined"):
        import rust_verus_b2_task_bank as rb2

        b2_tasks = rb2.VERUS_B2_TASKS
    train_all, eval_tasks = _select_bank_tasks(rv.VERUS_BENCHMARK_TASKS, b2_tasks, bank=bank, include_val=include_val)
    train_refs = [shingles(t.reference_body) for t in train_all]
    rows: list[dict[str, Any]] = []
    for task in eval_tasks:
        cands = [("reference", task.reference_body)]
        cands += [(f"rename_{k}", rv.rename_rust_identifiers(task.reference_body, variant_seed=k)) for k in range(1, renames + 1)]
        cands += [("reflow", reflow(task.reference_body)), ("localrename", rename_locals(task.reference_body))]
        cands += [("wrong_body", task.wrong_body)]
        cands += [(f"mutant_{i}", m) for i, m in enumerate(mutants(task.reference_body, limit=mutant_limit))]
        seen: set[str] = set()
        for kind, body in cands:
            if body in seen:
                continue
            seen.add(body)
            sh = shingles(body)
            max_j = max((jaccard(sh, tr) for tr in train_refs), default=0.0)
            if max_j >= DEDUP_JACCARD:
                continue
            row = {"task_id": task.task_id, "kind": kind, "body": body, "max_train_jaccard": round(max_j, 4), "prompt": task.prompt}
            if label:
                v = rv.verify_verus_proof(task, body)
                row["passed"] = bool(v.get("passed"))
                row["oracle_stage"] = v.get("stage")
            rows.append(row)
    return rows


def score_rows(rows: list[dict[str, Any]], checkpoint: Path) -> None:
    """Adds base_score and ckpt_score (mean token log-prob of body | prompt) to every row, on the T4."""
    import torch
    from run_jepa_leanlm_overnight_run6_t4 import load_lambada_prose_eval
    from run_jepa_leanlm_run7_t4 import (
        QWEN25_CODER_7B_LOCAL_DIR,
        STAGE7C_LAYERS,
        calibrate_thin_v0_on_wikitext_cpu_gram,
        completion_logprob_stats,
        load_run7_backbone,
        wrap_backbone_thin_projected_lora,
    )
    from run_jepa_leanlm_run8_overnight_limits_t4 import (
        load_disjoint_lambada_calibration,
    )
    from run_jepa_leanlm_scaleup_run5_t4 import (
        check_vram_guard,
        load_wikitext2_disjoint_prose,
    )

    check_vram_guard("jepa_x2_honest_auroc")
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    d0_wiki, _, _ = load_wikitext2_disjoint_prose(n_d0=128, n_eval=128)
    lamb_eval, _ = load_lambada_prose_eval(n_eval=128)
    lamb_cal, _ = load_disjoint_lambada_calibration(eval_passages=lamb_eval, n_cal=128)
    model, tok = load_run7_backbone(QWEN25_CODER_7B_LOCAL_DIR, load_in_4bit=True, enable_grad_ckpt=False)
    mods = wrap_backbone_thin_projected_lora(model, adapt_layers=STAGE7C_LAYERS)
    v0_map, _ = calibrate_thin_v0_on_wikitext_cpu_gram(model, tok, list(d0_wiki) + list(lamb_cal), mods, eval_batch_size=2)
    sd = ckpt["lora_state_dict"]
    matched = 0
    for name, mod in mods.items():
        if name in sd:
            mod.set_v0(v0_map[name])
            mod.lora_A.data.copy_(sd[name]["lora_A"].to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
            mod.lora_B.data.copy_(sd[name]["lora_B"].to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))
            mod.project_in_place()
            matched += 1
    if matched == 0:
        raise RuntimeError("no adapter module matched the checkpoint")
    model.eval()
    for key, active in (("base_score", False), ("ckpt_score", True)):
        for m in mods.values():
            m.active = active
        with torch.no_grad():
            for s in range(0, len(rows), 2):
                sub = rows[s : s + 2]
                _, mean_lp = completion_logprob_stats(model, tok, [r["prompt"] for r in sub], [r["body"] for r in sub])
                for r, v in zip(sub, mean_lp.cpu().tolist()):
                    r[key] = float(v)
    rows[0]["_modules_matched"] = matched


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--domain", choices=sorted(DEFAULT_CHECKPOINTS), default="rust_verus")
    ap.add_argument("--bank", choices=VALID_BANKS, default="r0", help="task bank: r0 (legacy 8-task), b2 (expanded), or combined")
    ap.add_argument("--include-val", action="store_true", help="include val/validation splits alongside test/test_ext")
    ap.add_argument("--checkpoint", type=Path, default=None, help="default: DEFAULT_CHECKPOINTS[domain] in CKPT_DIR")
    ap.add_argument("--pairs-jsonl", type=Path, default=None, help="also write scored candidates in the #1177 schema")
    ap.add_argument("--candidates-only", action="store_true", help="CPU: build and oracle-label candidates, no model")
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    if args.checkpoint is None:
        args.checkpoint = CKPT_DIR / DEFAULT_CHECKPOINTS[args.domain]
    builders = {"rust_verus": build_rust_candidates, "bio": build_bio_candidates, "quantum": build_quantum_candidates}
    rows = builders[args.domain](bank=args.bank, include_val=args.include_val)
    n_pos, n_neg = sum(r["passed"] for r in rows), sum(not r["passed"] for r in rows)
    n_clusters = len({r["task_id"] for r in rows})
    receipt: dict[str, Any] = {
        "schema": "hivemind.jepa_x2.honest_auroc/1",
        "written_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "domain": args.domain,
        "bank": args.bank,
        "candidates": {"n": len(rows), "n_clusters": n_clusters, "oracle_pass": n_pos, "oracle_fail": n_neg,
                       "by_kind_and_label": sorted({(r["kind"].split("_")[0], r["passed"]) for r in rows}),
                       "dedup_rule": f"char 5-gram Jaccard < {DEDUP_JACCARD} vs every train reference"},
        "n_requirement_met": n_pos >= MIN_PER_CLASS and n_neg >= MIN_PER_CLASS,
        "candidate_set_sha256": hashlib.sha256(json.dumps([[r["task_id"], r["body"], r["passed"]] for r in rows]).encode()).hexdigest(),
    }
    print(json.dumps(receipt["candidates"]), flush=True)
    if not args.candidates_only:
        score_rows(rows, args.checkpoint)
        receipt["checkpoint"] = str(args.checkpoint)
        receipt["modules_matched"] = rows[0].pop("_modules_matched")
        receipt["auroc"] = cluster_bootstrap(rows, ["base_score", "ckpt_score"], n_boot=args.n_boot)
        print(json.dumps(receipt["auroc"]), flush=True)
    if args.pairs_jsonl is not None and not args.candidates_only:
        args.pairs_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.pairs_jsonl.open("w", encoding="utf-8") as fh:
            for i, r in enumerate(rows):
                for phase, key in (("baseline", "base_score"), ("treatment", "ckpt_score")):
                    fh.write(json.dumps({"id": f"{r['task_id']}#{i}", "phase": phase, "label": int(r["passed"]), "score": r[key],
                                         "prompt": r["prompt"], "code": r["body"], "family": r["kind"].split("_")[0],
                                         "cluster": r["task_id"]}) + "\n")
    receipt["rows"] = [{k: v for k, v in r.items() if k != "prompt"} for r in rows]
    receipt["elapsed_seconds"] = round(time.perf_counter() - t0, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def python_candidates_for(eval_tasks: Sequence[Any], train_tasks: Sequence[Any], verify_fn: Any, *, mutant_limit: int = 6,
                          label: bool = True, dedup: bool = True) -> list[dict[str, Any]]:
    """Candidates for explicit ``eval_tasks``, deduplicated (Jaccard < 0.85) against ``train_tasks`` references.

    ``dedup=False`` keeps everything (used to build training pairs from the train tasks themselves).
    """
    train_refs = [shingles(t.reference_code) for t in train_tasks] if dedup else []
    rows: list[dict[str, Any]] = []
    for task in eval_tasks:
        ref = task.reference_code
        cands = [("reference", ref)]
        for kind, fn in (("reflow", py_reformat), ("localrename", py_rename_locals)):
            try:
                cands.append((kind, fn(ref)))
            except SyntaxError:
                pass
        cands += [("wrong_body", task.wrong_code)]
        cands += [(f"mutant_{i}", m) for i, m in enumerate(mutants(ref, limit=mutant_limit))]
        verify = (lambda body, _t=task: verify_fn(_t, body)) if label else None
        rows += _finalize(task.task_id, task.prompt, cands, train_refs, verify)
    return rows


def rust_candidates_for(eval_tasks: Sequence[Any], train_tasks: Sequence[Any], *, renames: int = 3, mutant_limit: int = 6,
                        label: bool = True, dedup: bool = True) -> list[dict[str, Any]]:
    """Verus-labelled candidates for explicit ``eval_tasks`` (see ``python_candidates_for`` for ``dedup``)."""
    import rust_verus_oracle_verifier as rv

    train_refs = [shingles(t.reference_body) for t in train_tasks] if dedup else []
    rows: list[dict[str, Any]] = []
    for task in eval_tasks:
        cands = [("reference", task.reference_body)]
        cands += [(f"rename_{k}", rv.rename_rust_identifiers(task.reference_body, variant_seed=k)) for k in range(1, renames + 1)]
        cands += [("reflow", reflow(task.reference_body)), ("localrename", rename_locals(task.reference_body))]
        cands += [("wrong_body", task.wrong_body)]
        cands += [(f"mutant_{i}", m) for i, m in enumerate(mutants(task.reference_body, limit=mutant_limit))]
        seen: set[str] = set()
        for kind, body in cands:
            if body in seen:
                continue
            seen.add(body)
            sh = shingles(body)
            max_j = max((jaccard(sh, tr) for tr in train_refs), default=0.0)
            if max_j >= DEDUP_JACCARD:
                continue
            row = {"task_id": task.task_id, "kind": kind, "body": body, "max_train_jaccard": round(max_j, 4), "prompt": task.prompt}
            if label:
                v = rv.verify_verus_proof(task, body)
                row["passed"] = bool(v.get("passed"))
                row["oracle_stage"] = v.get("stage")
            rows.append(row)
    return rows
