#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Polite, resumable driver for the large Lean 4 corpus (see ``hivemind.jepa.lean4_large_corpus``).

Stages (each resumable, each writes the manifest):
  harvest  -- per-source raw pairs + per-file status (skips sources whose ``.done.json`` exists)
  split    -- global dedup, decontamination drop, file-group splits
  verify   -- kernel check of eligible files until ``--deadline`` (fail-closed on split hashes)

Output lives under ``--out`` (never in git). CPU only; run it under a systemd transient unit pinned
to the night-queue-free cores, e.g.::

  systemd-run --user --unit=lean4-large-corpus-20261220 --collect -p CPUAffinity=0-1 -p Nice=10 \
    -p IOSchedulingClass=idle -p MemoryMax=14G -p RuntimeMaxSec=... -E CUDA_VISIBLE_DEVICES= \
    /path/to/python scripts/lean4_large_corpus_harvest.py --stage all --deadline 2026-12-21T06:35:00Z
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hivemind.jepa.lean4_large_corpus import (
    CHECK_VERSION,
    DEFAULT_BENCH_ROOT,
    DEFAULT_OUT_DIR,
    DEFAULT_SOURCES_ROOT,
    SCHEMA,
    SPLIT_VERSION,
    SPLITS,
    VERIFY_ENVS,
    HarvestConfig,
    SourceSpec,
    atomic_write_text,
    build_check_file,
    build_splits,
    default_sources,
    env_lean_path,
    file_imports,
    harvest_source,
    imports_resolvable,
    iter_jsonl,
    judge_pairs,
    load_benchmark_index,
    mem_available_gb,
    now_utc,
    parse_lean_json,
    run_kernel_controls,
    run_lean_check,
    sha256_file,
    toolchain_bin,
)


def log(out: Path, msg: str) -> None:
    line = f"[{now_utc()}] {msg}"
    print(line, flush=True)
    with open(out / "run.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_manifest(out: Path) -> dict[str, Any]:
    p = out / "manifest.json"
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"schema": SCHEMA, "created_utc": now_utc()}


def save_manifest(out: Path, m: dict[str, Any]) -> None:
    m["updated_utc"] = now_utc()
    atomic_write_text(out / "manifest.json", json.dumps(m, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def write_sha256sums(out: Path) -> None:
    rows = []
    for p in sorted(out.rglob("*")):
        if not p.is_file() or p.name in ("SHA256SUMS", "run.log") or p.name.endswith(".tmp") or "work" in p.parts:
            continue
        rows.append(f"{sha256_file(p)}  {p.relative_to(out)}")
    atomic_write_text(out / "SHA256SUMS", "\n".join(rows) + "\n")


# ---------------------------------------------------------------- harvest


def stage_harvest(out: Path, sources: list[SourceSpec], cfg: HarvestConfig, m: dict[str, Any]) -> None:
    bench, prov = load_benchmark_index(Path(m.get("bench_root", DEFAULT_BENCH_ROOT)))
    m["benchmarks"] = prov
    m["benchmarks_not_on_disk"] = {
        "Lean-Workbook (internlm)": "HF cache holds only README.md; no data -> not used as source or eval",
        "PutnamBench": "not on disk; receipts' 'putnam' refers to ProofNet formal/Putnam.lean (indexed)",
        "hoskinson-center/proofnet HF arrow (Lean 3)": "superseded by ProofNet-lean4 jsonl + formal/*.lean (indexed)",
    }
    save_manifest(out, m)
    raw_dir = out / "stage_a" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    seen: dict[str, str] = {}
    inv = m.setdefault("sources", {})
    for spec in sources:
        done = raw_dir / f"{spec.name}.done.json"
        files_p = raw_dir / f"{spec.name}.files.jsonl"
        if done.is_file() and files_p.is_file():
            # resume: rebuild the mirror table from the earlier per-file record
            for row in iter_jsonl(files_p):
                if row.get("status") in ("scanned", "skipped_skip_kernel_option", "too_large") and row.get("sha256"):
                    seen.setdefault(row["sha256"], f"{spec.name}/{row['relpath']}")
            inv[spec.name] = json.loads(done.read_text(encoding="utf-8"))
            log(out, f"harvest {spec.name}: already done ({inv[spec.name].get('stats', {}).get('pairs_written', 0)} pairs)")
            continue
        t0 = time.monotonic()
        log(out, f"harvest {spec.name}: start")
        res = harvest_source(spec, bench, seen, cfg, raw_dir / f"{spec.name}.jsonl", files_p)
        res.update({"name": spec.name, "family": spec.family_key, "root": str(spec.root),
                    "verify_env": spec.verify_env, "seconds": round(time.monotonic() - t0, 1)})
        atomic_write_text(done, json.dumps(res, indent=2, sort_keys=True) + "\n")
        inv[spec.name] = res
        save_manifest(out, m)
        log(out, f"harvest {spec.name}: done in {res['seconds']}s stats={res.get('stats')}")
    m["stage_a1"] = {"status": "done", "completed_utc": now_utc()}
    save_manifest(out, m)


# ---------------------------------------------------------------- split


def stage_split(out: Path, sources: list[SourceSpec], cfg: HarvestConfig, m: dict[str, Any]) -> None:
    if m.get("stage_a1", {}).get("status") != "done":
        raise SystemExit("split refused: harvest stage not done")
    raw_hashes = {s.name: m["sources"].get(s.name, {}).get("raw_sha256") for s in sources}
    prev = m.get("splits", {}).get("split_sha256")
    if (
        m.get("stage_a2", {}).get("status") == "done"
        and prev
        and m["splits"].get("raw_sha256") == raw_hashes
        and m["splits"].get("split_version") == SPLIT_VERSION
        and all(
            (out / "corpus" / f"{s}.jsonl").is_file() and sha256_file(out / "corpus" / f"{s}.jsonl") == h
            for s, h in prev.items()
        )
    ):
        log(out, "split: already done, hashes match")
        return
    raw_dir = out / "stage_a" / "raw"
    raw_files = []
    for spec in sources:
        p = raw_dir / f"{spec.name}.jsonl"
        info = m["sources"].get(spec.name, {})
        if not p.is_file():
            continue
        if info.get("raw_sha256") and sha256_file(p) != info["raw_sha256"]:
            raise SystemExit(f"split refused: raw hash mismatch for {spec.name}")
        raw_files.append(p)
    log(out, f"split: {len(raw_files)} raw files")
    bench, _ = load_benchmark_index(Path(m.get("bench_root", DEFAULT_BENCH_ROOT)))
    rep = build_splits(raw_files, out / "corpus", cfg, problem_keys=bench.problem_keys)
    rep["benchmark_problem_ids"] = len(bench.problem_keys)
    rep["split_counts"] = {s: rep["stats"].get(f"kept_{s}", 0) for s in SPLITS}
    rep["raw_sha256"] = raw_hashes
    m["splits"] = rep
    m["stage_a2"] = {"status": "done", "completed_utc": now_utc()}
    save_manifest(out, m)
    write_sha256sums(out)
    log(out, f"split: done counts={rep['split_counts']} file_disjoint={rep['file_disjoint']} "
             f"statement_disjoint={rep['statement_disjoint']} decontam={rep['decontaminated_by_benchmark']}")


# ---------------------------------------------------------------- verify


_STD_SHORT = {"propext", "choice", "Classical.choice", "sound", "Quot.sound"}


def row_accepted(row: dict[str, Any], repo_axioms: dict[str, set[str]]) -> bool:
    """Current-version rows, or v1 rows (no pp.fullNames) that are still sound.

    A v1 row is accepted only if none of its verdicts is ``nonstandard_axioms`` (those may be
    ``choice`` shortened by ``open Classical``: re-checked) and its source declares no axiom whose
    short name could print like a standard one. Verified v1 verdicts then name only standard axioms.
    """
    if row.get("returncode") not in (0, 1, None):
        return False  # killed by a signal: re-check
    if row.get("check_version") == CHECK_VERSION:
        return True
    if row.get("check_version") is not None:
        return False
    if any(v.get("status") == "nonstandard_axioms" for v in row["verdicts"].values()):
        return False
    return not (repo_axioms.get(row["source"], set()) & _STD_SHORT)


def _repo_axiom_names(m: dict[str, Any]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for name, info in m.get("sources", {}).items():
        ax = info.get("repo_axioms") or {}
        vals = ax.values() if isinstance(ax, dict) else [ax]
        out[name] = {a for v in vals for a in v}
    return out


def _order_key(s: str) -> str:
    return hashlib.sha256(("verify-order:" + s).encode()).hexdigest()


def stage_verify(out: Path, sources: list[SourceSpec], args: argparse.Namespace, m: dict[str, Any]) -> None:
    if m.get("stage_a2", {}).get("status") != "done":
        raise SystemExit("verify refused: split stage not done")
    corpus = out / "corpus"
    for s, h in m["splits"]["split_sha256"].items():
        if sha256_file(corpus / f"{s}.jsonl") != h:
            raise SystemExit(f"verify refused: {s}.jsonl hash differs from manifest")
    deadline = datetime.fromisoformat(args.deadline).timestamp()
    spec_by = {s.name: s for s in sources}
    files_status = {}
    for spec in sources:
        fp = out / "stage_a" / "raw" / f"{spec.name}.files.jsonl"
        if fp.is_file() and spec.verify_env:
            for row in iter_jsonl(fp):
                if row.get("status") == "scanned":
                    files_status[(spec.name, row["relpath"])] = row
    envs: dict[str, dict[str, Any]] = {}
    for key, env in VERIFY_ENVS.items():
        lp = env_lean_path(env)
        lean = toolchain_bin(env["toolchain"])
        envs[key] = {"lean_path": lp, "lean": lean, "tc_lib": lean.parent.parent / "lib" / "lean",
                     "ok": bool(lp) and lean.is_file()}
    # eligibility from imports first, so only eligible files' pairs are held in memory
    elig_files: set[tuple[str, str]] = set()
    for (src, rel), row in files_status.items():
        env = envs[spec_by[src].verify_env]
        imports = row.get("imports") or []
        if not imports:  # harvest-time parser stopped at a leading comment block: re-parse
            try:
                imports = file_imports((spec_by[src].root / rel).read_bytes().decode("utf-8", errors="replace"))
            except OSError:
                continue
        if env["ok"] and imports and imports_resolvable(imports, env["lean_path"], env["tc_lib"]):
            elig_files.add((src, rel))
    by_file: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    elig_stats: dict[str, Counter] = defaultdict(Counter)
    seen_files: set[tuple[str, str]] = set()
    for s in SPLITS:
        for rec in iter_jsonl(corpus / f"{s}.jsonl"):
            spec = spec_by.get(rec["source"])
            if not (spec and spec.verify_env):
                continue
            fk = (rec["source"], rec["relpath"])
            st = elig_stats[rec["source"]]
            if fk not in seen_files:
                seen_files.add(fk)
                st["files_with_pairs"] += 1
                if fk in elig_files:
                    st["eligible_files"] += 1
            st["pairs"] += 1
            if fk in elig_files:
                st["eligible_pairs"] += 1
                by_file[fk].append(
                    {k: rec[k] for k in ("pair_id", "span", "decl_name", "theorem_signature", "proof_term", "split")}
                )
    eligible: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for src, rel in by_file:
        eligible[spec_by[src].verify_env].append((src, rel))
    (out / "verification").mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        out / "verification" / "eligible_files.jsonl",
        "".join(json.dumps({"source": a, "relpath": b}) + "\n" for a, b in sorted(by_file)),
    )
    # queue: env by env (page cache stays warm), hash order inside; built after resume filtering
    queue: list[tuple[str, str, str]] = []
    for key in VERIFY_ENVS:
        items = sorted(eligible.get(key, []), key=lambda t: _order_key(f"{t[0]}/{t[1]}"))
        queue.extend((key, s, r) for s, r in items)
    res_p = out / "verification" / "results.jsonl"
    res_p.parent.mkdir(parents=True, exist_ok=True)
    done_files: set[tuple[str, str]] = set()
    if res_p.is_file():
        rax = _repo_axiom_names(m)
        for row in iter_jsonl(res_p):
            if row_accepted(row, rax):
                done_files.add((row["source"], row["relpath"]))
    queue = [q for q in queue if (q[1], q[2]) not in done_files]
    # pass 1: a per-source quota (counting files already done) so every eligible source gets a
    # sample before the largest one fills the night; envs whose kernel was loaded last go first.
    quota = dict(kv.split("=") for kv in args.quota.split(",") if kv) if args.quota else {}
    have = Counter(src for src, rel in done_files if (src, rel) in by_file)
    first: list[tuple[str, str, str]] = []
    rest: list[tuple[str, str, str]] = []
    for q in queue:
        if have[q[1]] < int(quota.get(q[1], 0)):
            first.append(q)
            have[q[1]] += 1
        else:
            rest.append(q)
    env_rank = {k: i for i, k in enumerate(reversed(list(VERIFY_ENVS)))}
    first.sort(key=lambda q: env_rank[q[0]])
    rest.sort(key=lambda q: (q[1].startswith("mathlib"), env_rank[q[0]]))
    queue = first + rest
    log(out, f"verify: quota pass {len(first)} files {dict(Counter(q[1] for q in first))}, then {len(rest)}")
    # fail-closed kernel controls on every env that has work queued
    controls = m.setdefault("kernel_controls", {})
    for key in sorted({q[0] for q in queue}):
        if not envs[key]["ok"]:
            continue
        if not (controls.get(key, {}).get("passed") and controls[key].get("check_version") == CHECK_VERSION):
            controls[key] = run_kernel_controls(key, out / "work")
            save_manifest(out, m)
            log(out, f"kernel controls {key}: {controls[key]['verdicts']} passed={controls[key]['passed']}")
        if not controls[key]["passed"]:
            queue = [q for q in queue if q[0] != key]
            log(out, f"verify: env {key} dropped (controls failed)")
    log(out, f"verify: {len(queue)} files queued ({len(done_files)} already done), workers={args.workers}")
    m["verification"] = {"eligibility": {k: dict(v) for k, v in sorted(elig_stats.items())},
                         "envs": {k: {**VERIFY_ENVS[k], "available": envs[k]["ok"]} for k in VERIFY_ENVS}}
    save_manifest(out, m)
    work = out / "work"

    def check(item: tuple[str, str, str]) -> dict[str, Any]:
        key, src, rel = item
        spec = spec_by[src]
        text = (spec.root / rel).read_bytes().decode("utf-8", errors="replace")
        pairs = by_file[(src, rel)]
        check_text, lines = build_check_file(text, pairs)
        env = envs[key]
        rc, outp, secs = run_lean_check(env["lean"], env["lean_path"], check_text, timeout_s=args.file_timeout_s,
                                        memory_mb=args.lean_memory_mb, workdir=work)
        verdicts = judge_pairs(parse_lean_json(outp), lines, returncode=rc)
        for p in pairs:
            verdicts.setdefault(p["pair_id"], {"status": "overlapping_span_not_checked"})
        return {"source": src, "relpath": rel, "env": key, "returncode": rc, "seconds": round(secs, 1),
                "check_version": CHECK_VERSION, "split_sha256": m["splits"]["split_sha256"],
                "checked_utc": now_utc(), "verdicts": verdicts}

    margin = args.file_timeout_s + 60
    n_done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex, open(res_p, "a", encoding="utf-8") as rf:
        inflight: set[Future] = set()
        qi = 0
        while qi < len(queue) or inflight:
            while qi < len(queue) and len(inflight) < args.workers and time.time() + margin < deadline:
                if mem_available_gb() < args.min_mem_gb:
                    break
                inflight.add(ex.submit(check, queue[qi]))
                qi += 1
            if not inflight:
                if time.time() + margin >= deadline or qi >= len(queue):
                    break
                time.sleep(30)
                continue
            done, inflight = wait(inflight, timeout=60, return_when=FIRST_COMPLETED)
            for f in done:
                try:
                    row = f.result()
                except Exception as exc:  # noqa: BLE001 - keep going; nothing is recorded as verified
                    log(out, f"verify: worker exception {exc!r}")
                    continue
                rf.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                rf.flush()
                n_done += 1
                if n_done % 25 == 0:
                    log(out, f"verify: {n_done} files this run, last {row['source']}/{row['relpath']} {row['seconds']}s")
            if time.time() + margin >= deadline and qi < len(queue) and not inflight:
                break
    log(out, f"verify: stopped, {n_done} files this run, {len(queue) - qi} not attempted")
    summarize_verification(out, m)


def summarize_verification(out: Path, m: dict[str, Any]) -> None:
    res_p = out / "verification" / "results.jsonl"
    current_ids: set[str] = set()
    for s in SPLITS:
        p = out / "corpus" / f"{s}.jsonl"
        if p.is_file():
            for rec in iter_jsonl(p):
                current_ids.add(rec["pair_id"])
    elig_p = out / "verification" / "eligible_files.jsonl"
    elig = {(r["source"], r["relpath"]) for r in iter_jsonl(elig_p)} if elig_p.is_file() else None
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    stale = 0
    not_eligible = 0
    rax = _repo_axiom_names(m)
    if res_p.is_file():
        for row in iter_jsonl(res_p):
            if elig is not None and (row["source"], row["relpath"]) not in elig:
                not_eligible += 1  # checked before the import-parser fix: imports cannot resolve
            elif row_accepted(row, rax):
                latest[(row["source"], row["relpath"])] = row
            else:
                stale += 1
    v1_used = sum(1 for r in latest.values() if r.get("check_version") is None)
    per: dict[str, Counter] = defaultdict(Counter)
    secs: list[float] = []
    for row in latest.values():
        c = per[row["source"]]
        c["files_checked"] += 1
        secs.append(float(row.get("seconds", 0)))
        for pid, v in row["verdicts"].items():
            if pid not in current_ids:
                c["pairs_no_longer_in_corpus"] += 1
                continue
            c["pairs_checked"] += 1
            c[v["status"]] += 1
    ver = m.setdefault("verification", {})
    by_src = {}
    tot: Counter = Counter()
    for src, c in sorted(per.items()):
        e = ver.get("eligibility", {}).get(src, {})
        d = dict(c)
        d["verified_fraction_of_checked"] = round(c["verified"] / c["pairs_checked"], 4) if c["pairs_checked"] else None
        d["eligible_pairs"] = e.get("eligible_pairs", 0)
        d["checked_fraction_of_eligible"] = round(c["pairs_checked"] / e["eligible_pairs"], 4) if e.get("eligible_pairs") else None
        by_src[src] = d
        tot.update(c)
    ver["per_source"] = by_src
    ver["totals"] = dict(tot)
    ver["totals"]["verified_fraction_of_checked"] = round(tot["verified"] / tot["pairs_checked"], 4) if tot["pairs_checked"] else None
    ver["seconds_per_file_median"] = sorted(secs)[len(secs) // 2] if secs else None
    ver["rule"] = ("verified = Lean kernel elaborated the extracted `sig := proof` in its original file "
                   "(other declarations unchanged) with no error/sorry in its span and `#print axioms` within "
                   "{propext, Classical.choice, Quot.sound} (printed with pp.fullNames); LEAN_PATH = pre-built env at the exact pinned "
                   "toolchain + Mathlib rev (equivalent to `lake env`)")
    ver["superseded_rows_ignored"] = stale
    ver["v1_rows_accepted"] = v1_used
    ver["rows_for_ineligible_files_ignored"] = not_eligible
    ver["check_version"] = CHECK_VERSION
    ver["summarized_utc"] = now_utc()
    save_manifest(out, m)
    write_sha256sums(out)


# ---------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["harvest", "split", "verify", "all", "summarize"], default="all")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--sources-root", type=Path, default=DEFAULT_SOURCES_ROOT)
    ap.add_argument("--bench-root", type=Path, default=DEFAULT_BENCH_ROOT)
    ap.add_argument("--only", nargs="*", default=None, help="restrict to these source names")
    ap.add_argument("--deadline", default="2026-12-21T06:35:00Z")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument(
        "--quota",
        default="openai-navierstokes=30,kontorovich-pnt=30,mathlib@d13f23b723=300",
        help="first-pass files per source (src=n,...) before the remainder",
    )
    ap.add_argument("--min-mem-gb", type=float, default=7.0)
    ap.add_argument("--file-timeout-s", type=float, default=900.0)
    ap.add_argument(
        "--lean-memory-mb", type=int, default=0,
        help="lean --memory (0 = off; it counts mmapped oleans and aborts Mathlib imports); the unit's MemoryMax caps RAM",
    )
    args = ap.parse_args(argv)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    sources = default_sources(args.sources_root)
    if args.only:
        sources = [s for s in sources if s.name in set(args.only)]
    cfg = HarvestConfig()
    m = load_manifest(out)
    m["bench_root"] = str(args.bench_root)
    m["config"] = {"harvest": cfg.__dict__, "workers": args.workers, "deadline": args.deadline,
                   "file_timeout_s": args.file_timeout_s, "lean_memory_mb": args.lean_memory_mb,
                   "cpu_affinity": sorted(os.sched_getaffinity(0)), "nice": os.nice(0),
                   "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")}
    save_manifest(out, m)
    log(out, f"start stage={args.stage} pid={os.getpid()} affinity={sorted(os.sched_getaffinity(0))}")
    if args.stage in ("harvest", "all"):
        stage_harvest(out, sources, cfg, m)
    if args.stage in ("split", "all"):
        stage_split(out, sources, cfg, m)
    if args.stage in ("verify", "all"):
        stage_verify(out, sources, args, m)
    if args.stage == "summarize":
        summarize_verification(out, m)
    log(out, "finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
