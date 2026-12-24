#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Rust near-miss candidate builder ``candidates_rust_v1`` (CPU only; pre-registration §4.2 R-M, draft PR #1264).

Rules (``docs/E_LEAN_RUST_EXTENSION_PREREGISTRATION.md`` §4.2, with §4.1 steps 5-9 mirrored from the Lean builder):
- source: ``mbpp-rs`` (MultiPL-E, 354 tasks) model samples written by ``scripts/rust_seed_generation.py``
  (``<seeds>/mbpp-rs.receipt.json`` must say ``COMPLETE``; samples in ``mbpp-rs.receipt.samples.jsonl``);
- one cluster per task. A candidate is a function body (the text after the MultiPL-E prompt, without the closing
  brace; a completion is cut at its first ``"\\n}"``, the MultiPL-E stop token);
- candidates: distinct samples (labelled), then up to 12 positive rewrites (local renames, whitespace reflow) and up to
  12 mutants (one mutation on a randomly drawn valid seed or rewrite) of the valid seeds, all labelled by the test;
- the full MultiPL-E ``main`` is the only authority: ``rustc --edition 2021 -O`` (10 s) then the binary (10 s).
  pass -> label 1; compile error -> label 0, error class ``compile`` (the "easy" class); failing test -> label 0,
  error class ``semantic``; compile or run timeout -> dropped. A mutant that passes is a positive;
- assembly: GWAYA Stage-0 filter (``rust``), token budget 480 (prompt + code, local Qwen2.5 tokenizer), leakage groups
  (function name, exact code, prompt or key-code char-5-gram Jaccard >= 0.70), seeded group order 20261222: held-out
  (target 64 clusters and 400 items, floor 36), inner-val (the trainer's own split, >= 16 clusters, target 60
  positives), train (>= 40); v3 length windows (0.9, k <= 4 train/val, k <= 8 held-out), compile-error negatives
  capped at 25 % per split, raw length-only AUROC in [0.40, 0.60] on every split, leakage audit 0, manifest.

Stages: ``label`` (resumable, one JSONL row per task, fsynced), ``assemble`` (deterministic), ``all``.
Exit codes: 0 PASS (or label only), 3 assemble FAIL, 2 refused. No GPU, no model, no network.
Never writes under ``/opt/hivemind/t4/``.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

DATA_ROOT = Path("/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa")
DEFAULT_OUT = DATA_ROOT / "rust_nearmiss_v1"
DEFAULT_SEEDS = DATA_ROOT / "rust_seeds_v1"
MULTIPL_E = Path.home() / ".cache/huggingface/hub/datasets--nuprl--MultiPL-E/snapshots"
PROTECTED = "/opt/hivemind/t4"
SCHEMA = "hivemind.jepa_x2.candidates_rust_v1/1"
GEN_VERSION = 1
SUBSET = "mbpp-rs"

SEED = 20261222
MAX_POS = 12
MAX_NEG = 12
EASY_CAP = 0.25
LEN_WINDOW = 0.90
K_TRAIN = 4
K_HELDOUT = 8
AUROC_BAND = (0.40, 0.60)
HELDOUT_CLUSTER_TARGET = 64
HELDOUT_ITEM_TARGET = 400  # a target only (E1 reported only since 2026-12-23), never a build failure
HELDOUT_FLOOR = 36
VAL_MIN_CLUSTERS = 16
VAL_TARGET_POS = 60
TRAIN_FLOOR = 40
LINK_JACCARD = 0.70
TOKEN_BUDGET = 480
COMPILE_TIMEOUT_S = 10.0
RUN_TIMEOUT_S = 10.0

STATUS_POS = "pass"


class Refused(RuntimeError):
    """A builder rule forbids this action."""


# --------------------------------------------------------------------------------------------------- small helpers


def now_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()  # noqa: UP017 - py3.10


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_text(s: str) -> str:
    return sha256_bytes(s.encode("utf-8"))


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
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def log(out: Path, msg: str) -> None:
    line = f"{now_utc()} {msg}"
    print(line, flush=True)
    with open(out / "run.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def parse_deadline(text: str) -> float:
    if not text:
        return float("inf")
    if text.endswith("Z"):
        raise Refused("--deadline: use +00:00, not Z (py3.10 fromisoformat)")
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        raise Refused("--deadline needs an explicit +00:00 offset")
    return dt.timestamp()


# --------------------------------------------------------------------------------------------------- tasks and seeds


def entry_name(prompt: str) -> str | None:
    m = re.findall(r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\s*[<(]", prompt)
    return m[-1] if m else None


def load_tasks(root: Path = MULTIPL_E) -> tuple[dict[str, dict[str, Any]], Path]:
    import pandas as pd

    found = sorted(Path(root).glob(f"*/{SUBSET}/test-*.parquet"))
    if len(found) != 1:
        raise Refused(f"expected one {SUBSET} parquet under {root}, found {len(found)}")
    df = pd.read_parquet(found[0])
    tasks = {str(r["name"]): {"name": str(r["name"]), "prompt": str(r["prompt"]), "tests": str(r["tests"])}
             for _, r in df.iterrows()}
    return tasks, found[0]


_FENCE = re.compile(r"```[A-Za-z0-9_+-]*[ \t]*\n(.*?)```", re.DOTALL)
_FN_DEF = re.compile(r"(?m)^[ \t]*(?:pub\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)[^{;]*\{")


def _fallback_body(text: str) -> str | None:
    """A chat-style reply (fenced block and/or a whole ``fn``) reduced to the body of its last non-``main`` fn."""
    m = _FENCE.search(text)
    code = m.group(1) if m else text
    defs = [d for d in _FN_DEF.finditer(code) if d.group(1) != "main"]
    if not defs:
        return code if m else None
    d = defs[-1]
    i, depth = d.end(), 1
    while i < len(code) and depth:
        depth += {"{": 1, "}": -1}.get(code[i], 0)
        i += 1
    return code[d.end(): i - 1] if depth == 0 else None


def body_of(completion: str) -> str:
    """The function body: the completion up to (not including) its first ``"\\n}"`` (the MultiPL-E stop token).

    Fallback for chat-style replies (a fenced block or a whole function): the body of the last non-``main`` fn."""
    if "```" in completion or _FN_DEF.match(completion.lstrip("\n")):
        fb = _fallback_body(completion)
        if fb is not None:
            completion = fb.lstrip("\n")
    i = completion.find("\n}")
    body = completion if i < 0 else completion[:i]
    return body.rstrip() + "\n" if body.strip() else ""


def program(task: Mapping[str, Any], body: str) -> str:
    """prompt + body + the MultiPL-E ``tests`` field (which starts with the closing ``}`` of the function)."""
    tests = task["tests"]
    if not tests.lstrip().startswith("}"):
        tests = "}\n\n" + tests
    return task["prompt"] + body + tests


def load_seeds(seeds_dir: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any], str]:
    """Samples grouped by task name; refuses unless the seed receipt says ``COMPLETE``."""
    rec_p = Path(seeds_dir) / f"{SUBSET}.receipt.json"
    smp_p = Path(seeds_dir) / f"{SUBSET}.receipt.samples.jsonl"
    if not rec_p.is_file() or not smp_p.is_file():
        raise Refused(f"seed receipt or samples missing under {seeds_dir} (run scripts/rust_seed_generation.py first)")
    rec = json.loads(rec_p.read_text(encoding="utf-8"))
    if rec.get("status") != "COMPLETE":
        raise Refused(f"seed receipt status is {rec.get('status')!r}, not COMPLETE: refused")
    by: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in read_jsonl(smp_p):
        if "header" in r:  # first line written by the resumable seed generator
            continue
        by[str(r["name"])].append(r)
    for v in by.values():
        v.sort(key=lambda r: int(r["sample"]))
    return dict(by), rec, sha256_file(smp_p)


# --------------------------------------------------------------------------------------------------- rewrites/mutants

_WORD = r"[A-Za-z_][A-Za-z0-9_]*"
_KEYWORDS = {"let", "mut", "fn", "for", "in", "if", "else", "while", "loop", "return", "match", "true", "false",
             "self", "Self", "as", "ref", "break", "continue", "pub", "struct", "impl", "use", "where", "move", "_"}


def word_sub(text: str, name: str, new: str) -> str:
    return re.sub(r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_!])", new, text)


def _strings_mask(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in re.finditer(r'"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)\'', text)]


def _in(ranges: Sequence[tuple[int, int]], i: int) -> bool:
    return any(a <= i < b for a, b in ranges)


def local_names(body: str) -> list[str]:
    names = re.findall(r"\blet\s+(?:mut\s+)?(" + _WORD + r")\b", body)
    names += re.findall(r"\bfor\s+(" + _WORD + r")\s+in\b", body)
    out: list[str] = []
    for n in names:
        if n not in _KEYWORDS and n not in out:
            out.append(n)
    return out


REWRITE_OPS = ("rename", "indent2", "blankline", "trailing_ws")


def apply_rewrite(body: str, op: str, rng: random.Random) -> str:
    if op == "rename":
        names = local_names(body)
        if not names:
            return body
        n = rng.choice(names)
        new = n + "_v"
        while re.search(r"\b" + re.escape(new) + r"\b", body):
            new += "x"
        return word_sub(body, n, new)
    if op == "indent2":
        return "\n".join(re.sub(r"^((?:    )+)", lambda m: "  " * (len(m.group(1)) // 4), ln) for ln in body.split("\n"))
    if op == "blankline":
        lines = body.split("\n")
        idx = [i for i, ln in enumerate(lines[:-1]) if ln.rstrip().endswith(";")]
        if not idx:
            return body
        i = rng.choice(idx)
        return "\n".join(lines[: i + 1] + [""] + lines[i + 1:])
    if op == "trailing_ws":
        lines = body.split("\n")
        idx = [i for i, ln in enumerate(lines) if ln.strip()]
        if not idx:
            return body
        i = rng.choice(idx)
        lines[i] = lines[i] + " "
        return "\n".join(lines)
    raise ValueError(op)


# (op, pattern, replacement function)
def _mutation_sites(body: str) -> list[tuple[str, int, int, str]]:
    """All (op, start, end, replacement) single-site mutations outside string/char literals."""
    sm = _strings_mask(body)
    sites: list[tuple[str, int, int, str]] = []

    def add(op: str, pat: str, repl: Callable[[re.Match[str]], str | None]) -> None:
        for m in re.finditer(pat, body):
            if _in(sm, m.start()):
                continue
            r = repl(m)
            if r is not None and r != m.group(0):
                sites.append((op, m.start(), m.end(), r))

    add("cmp_lt", r"(?<=\s)(<=|<)(?=\s)", lambda m: "<" if m.group(0) == "<=" else "<=")
    add("cmp_gt", r"(?<=\s)(>=|>)(?=\s)", lambda m: ">" if m.group(0) == ">=" else ">=")
    add("range", r"\.\.=?", lambda m: ".." if m.group(0) == "..=" else "..=")
    add("bound", r"(?<=\.\.)(=?)(\d+)\b", lambda m: m.group(1) + str(int(m.group(2)) + 1))
    add("bound", r"(?<=\.\.)(=?)(\d+)\b", lambda m: m.group(1) + str(int(m.group(2)) - 1) if int(m.group(2)) > 0 else None)
    add("arith", r"(?<=\s)[+-](?=\s)", lambda m: "-" if m.group(0) == "+" else "+")
    add("minmax", r"\b(min|max)(?=\()", lambda m: "max" if m.group(0) == "min" else "min")
    add("bool", r"(?<![A-Za-z0-9_])(true|false)(?![A-Za-z0-9_])", lambda m: "false" if m.group(0) == "true" else "true")
    add("lit01", r"(?<![A-Za-z0-9_.])([01])(?![A-Za-z0-9_.x])", lambda m: "1" if m.group(0) == "0" else "0")
    idx = sorted(set(re.findall(r"\[(" + _WORD + r")\]", body)) - _KEYWORDS)
    if len(idx) >= 2:
        for m in re.finditer(r"\[(" + _WORD + r")\]", body):
            if _in(sm, m.start()) or m.group(1) not in idx:
                continue
            other = idx[(idx.index(m.group(1)) + 1) % len(idx)]
            sites.append(("index_swap", m.start(), m.end(), f"[{other}]"))
    return sites


MUTATION_OPS = ("cmp_lt", "cmp_gt", "range", "bound", "arith", "minmax", "bool", "lit01", "index_swap")


def apply_mutation(body: str, rng: random.Random) -> tuple[str, str] | None:
    sites = _mutation_sites(body)
    if not sites:
        return None
    ops = sorted({s[0] for s in sites})
    op = rng.choice(ops)
    cand = [s for s in sites if s[0] == op]
    _, a, b, r = cand[rng.randrange(len(cand))]
    return body[:a] + r + body[b:], op


def generate_derived(task_name: str, seeds: Sequence[str], seed: int = SEED) -> list[dict[str, Any]]:
    """Up to MAX_POS rewrites and MAX_NEG mutants of the valid ``seeds`` (deterministic)."""
    rng = random.Random(int(hkey(seed, "rust", task_name)[:16], 16))
    seen = set(seeds)
    rewrites: list[dict[str, Any]] = []
    for attempt in range(MAX_POS * 6):
        if len(rewrites) >= MAX_POS:
            break
        base = seeds[rng.randrange(len(seeds))]
        ops = [rng.choice(REWRITE_OPS) for _ in range(1 + (attempt % 2))]
        code = base
        for op in ops:
            code = apply_rewrite(code, op, rng)
        if code in seen or not code.strip():
            continue
        seen.add(code)
        rewrites.append({"kind": "rewrite", "code": code, "ops": ops, "mutation": None})
    mutants: list[dict[str, Any]] = []
    pool = list(seeds) + [r["code"] for r in rewrites]
    for _ in range(MAX_NEG * 6):
        if len(mutants) >= MAX_NEG:
            break
        base = pool[rng.randrange(len(pool))]
        got = apply_mutation(base, rng)
        if got is None or got[0] in seen:
            continue
        seen.add(got[0])
        mutants.append({"kind": "mutant", "code": got[0], "ops": [], "mutation": got[1]})
    return rewrites + mutants


# --------------------------------------------------------------------------------------------------- oracle


def rustc_run(prog: str, *, workdir: Path | None = None) -> dict[str, Any]:
    """Compile with rustc (edition 2021, -O, 10 s) and run (10 s): status pass/compile_error/test_fail/timeout."""
    d = Path(tempfile.mkdtemp(prefix="hmrs_", dir=str(workdir) if workdir else None))
    try:
        (d / "main.rs").write_text(prog, encoding="utf-8")
        try:
            cp = subprocess.run(["rustc", "--edition", "2021", "-O", "-o", str(d / "bin"), str(d / "main.rs")],
                                capture_output=True, text=True, timeout=COMPILE_TIMEOUT_S, check=False)
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "stage": "compile"}
        if cp.returncode != 0:
            first = next((ln for ln in cp.stderr.splitlines() if ln.startswith("error")), cp.stderr[:200])
            return {"status": "compile_error", "detail": first[:200]}
        try:
            r = subprocess.run([str(d / "bin")], capture_output=True, text=True, timeout=RUN_TIMEOUT_S, check=False)
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "stage": "run"}
        if r.returncode == 0:
            return {"status": STATUS_POS}
        return {"status": "test_fail", "detail": (r.stderr.strip().splitlines() or [""])[0][:200]}
    finally:
        shutil.rmtree(d, ignore_errors=True)


def label_of_status(status: str) -> int | None:
    return 1 if status == STATUS_POS else 0 if status in ("compile_error", "test_fail") else None


def error_class_of(status: str) -> str | None:
    return {"compile_error": "compile", "test_fail": "semantic"}.get(status)


def label_task(task: Mapping[str, Any], samples: Sequence[Mapping[str, Any]], *,
               run: Callable[[str], Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """Label the distinct sample bodies, then the rewrites/mutants of the valid ones."""
    run = rustc_run if run is None else run  # resolved at call time (tests patch it)
    t0 = time.monotonic()
    cands: list[dict[str, Any]] = []
    seen: set[str] = set()
    for s in samples:
        body = body_of(str(s.get("completion") or ""))
        if not body or body in seen:
            continue
        seen.add(body)
        cands.append({"kind": "sample", "code": body, "ops": [], "mutation": None, "sample": int(s["sample"])})

    def judge(c: dict[str, Any]) -> dict[str, Any]:
        v = dict(run(program(task, c["code"])))
        st = str(v.get("status"))
        return {**c, "status": st, "detail": v.get("detail"), "label": label_of_status(st), "error_class": error_class_of(st)}

    rows = [judge(c) for c in cands]
    valid = [r["code"] for r in rows if r["label"] == 1]
    if valid:
        rows += [judge(c) for c in generate_derived(task["name"], valid) if c["code"] not in seen]
    for k, r in enumerate(rows):
        r["k"] = k
    return {"task": task["name"], "prompt": task["prompt"], "entry": entry_name(task["prompt"]),
            "gen_version": GEN_VERSION, "n_samples": len(samples), "n_valid_seeds": len(valid),
            "task_status": "ok" if valid else "no_valid_seed", "seconds": round(time.monotonic() - t0, 2),
            "candidates": rows}


def stage_label(out: Path, seeds_dir: Path, *, workers: int = 4, deadline: float = float("inf"),
                tasks: Mapping[str, Mapping[str, Any]] | None = None,
                run: Callable[[str], Mapping[str, Any]] | None = None, max_tasks: int = 0) -> int:
    seeds, rec, seeds_sha = load_seeds(seeds_dir)
    if tasks is None:
        tasks, pq = load_tasks()
        want = (rec.get("plan") or {}).get("source_sha256")
        if want and sha256_file(pq) != want:
            raise Refused("mbpp-rs parquet differs from the one the seeds were generated on")
    missing = sorted(set(seeds) - set(tasks))
    if missing:
        raise Refused(f"samples for unknown tasks: {missing[:3]}")
    state_p = out / "label_state.json"
    if state_p.is_file():
        st = json.loads(state_p.read_text(encoding="utf-8"))
        if st["seeds_sha256"] != seeds_sha or st["gen_version"] != GEN_VERSION:
            raise Refused("label refused: the seed samples or generator version differ from the ones labels were made with")
    else:
        write_atomic(state_p, json.dumps({"seeds_sha256": seeds_sha, "gen_version": GEN_VERSION, "seed": SEED},
                                         indent=1, sort_keys=True).encode())
    labels_p = out / "labels.jsonl"
    done = {r["task"] for r in read_jsonl(labels_p)}
    queue = [n for n in sorted(seeds) if n not in done]
    if max_tasks:
        queue = queue[:max_tasks]
    log(out, f"label: {len(queue)} tasks queued ({len(done)} done), workers={workers}")
    n = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {}
        qi = 0
        while qi < len(queue) or futs:
            while qi < len(queue) and len(futs) < workers and time.time() < deadline:
                name = queue[qi]
                futs[ex.submit(label_task, tasks[name], seeds[name], run=run)] = name
                qi += 1
            if not futs:
                break
            fut = next(iter(futs))
            name = futs.pop(fut)
            try:
                row = fut.result()
            except Exception as exc:  # noqa: BLE001 - not recorded: retried on resume
                log(out, f"label: {name} exception {exc!r}")
                continue
            append_fsync(labels_p, row)
            n += 1
            c = collections.Counter(x["status"] for x in row["candidates"])
            log(out, f"label: {n} {name} {row['task_status']} {row['seconds']}s {dict(c)}")
    left = len([x for x in queue if x not in {r['task'] for r in read_jsonl(labels_p)}])
    log(out, f"label: stopped, {n} tasks this run, {left} not done")
    return left


# --------------------------------------------------------------------------------------------------- assemble


def shingles(text: str, k: int = 5) -> set[str]:
    s = re.sub(r"\s+", " ", text)
    return {s[i: i + k] for i in range(max(1, len(s) - k + 1))}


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
        if g.get("task_status") != "ok":
            continue
        seen: set[str] = set()
        for c in g["candidates"]:
            if c.get("label") is None or c["code"] in seen:
                continue
            seen.add(c["code"])
            items.append({"id": f"{g['task']}#c{c['k']}", "cluster": g["task"], "prompt": g["prompt"],
                          "code": c["code"], "label": int(c["label"]), "kind": c["kind"], "ops": c.get("ops") or [],
                          "mutation": c.get("mutation"), "error_class": c.get("error_class"), "entry": g.get("entry"),
                          "statement_sha256": sha256_text(g["prompt"])})
    return items


def is_easy(item: Mapping[str, Any]) -> bool:
    return item["label"] == 0 and item.get("error_class") == "compile"


def window_split(by_cluster: Mapping[str, Sequence[dict[str, Any]]], clusters: Sequence[str], k_max: int,
                 seed: int = SEED) -> tuple[list[dict[str, Any]], dict[str, int], list[str]]:
    """v3 length windows with the easy-negative cap (as the Lean builder): clusters are re-windowed without
    compile-error negatives, in seeded order, until those are <= 25 % of the split's negatives."""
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


def token_filter(items: Sequence[dict[str, Any]], budget: int = TOKEN_BUDGET,
                 tokenizer: Any = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Drop clusters with any prompt + candidate over ``budget`` Qwen2.5 tokens (local tokenizer, CPU)."""
    tok = tokenizer
    if tok is None:
        try:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-7B-Instruct", local_files_only=True)
        except Exception as exc:  # noqa: BLE001
            return list(items), {"applied": False, "reason": repr(exc)[:200]}
    over = {i["cluster"] for i in items if len(tok(i["prompt"] + i["code"])["input_ids"]) > budget}
    return [i for i in items if i["cluster"] not in over], {"applied": True, "budget": budget,
                                                             "clusters_dropped": len(over)}


def stage0_filter(items: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    from hivemind.jepa.gwaya_jepa_x2_bridge import evaluate_gwaya_stage0_gate

    kept, dropped = [], 0
    for i in items:
        if evaluate_gwaya_stage0_gate(i["code"], "rust", oracle_passed=bool(i["label"])).is_ast_clean:
            kept.append(i)
        else:
            dropped += 1
    return kept, dropped


def leakage_links(by_cluster: Mapping[str, Sequence[Mapping[str, Any]]],
                  threshold: float | None = None) -> list[tuple[str, str, list[str]]]:
    threshold = LINK_JACCARD if threshold is None else threshold
    info = {}
    for c, rows in by_cluster.items():
        valid = sorted(r["code"] for r in rows if r["label"] == 1 and r["kind"] == "sample") or sorted(r["code"] for r in rows)
        info[c] = {"prompt": shingles(rows[0]["prompt"]), "codes": {r["code"].strip() for r in rows},
                   "entry": rows[0].get("entry"), "stmt": rows[0]["statement_sha256"], "key": shingles(valid[0])}
    cl = sorted(info)
    links = []
    for x, a in enumerate(cl):
        for b in cl[x + 1:]:
            A, B = info[a], info[b]
            why = []
            if A["stmt"] == B["stmt"]:
                why.append("statement")
            if A["entry"] and A["entry"] == B["entry"]:
                why.append("function_name")
            if A["codes"] & B["codes"]:
                why.append("exact_code")
            if jaccard(A["prompt"], B["prompt"]) >= threshold:
                why.append("prompt_jaccard")
            if jaccard(A["key"], B["key"]) >= threshold:
                why.append("code_jaccard")
            if why:
                links.append((a, b, why))
    return links


def split_audit(splits: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, int]:
    audit: dict[str, int] = {}
    names = list(splits)
    for x, a in enumerate(names):
        for b in names[x + 1:]:
            A, B = splits[a], splits[b]
            audit[f"{a}|{b}:clusters"] = len({r["cluster"] for r in A} & {r["cluster"] for r in B})
            audit[f"{a}|{b}:statements"] = len({r["statement_sha256"] for r in A} & {r["statement_sha256"] for r in B})
            audit[f"{a}|{b}:codes"] = len({r["code"].strip() for r in A} & {r["code"].strip() for r in B})
            audit[f"{a}|{b}:function_names"] = len({r.get("entry") for r in A if r.get("entry")}
                                                   & {r.get("entry") for r in B if r.get("entry")})
            pa = {r["cluster"]: shingles(r["prompt"]) for r in A}
            pb = {r["cluster"]: shingles(r["prompt"]) for r in B}
            audit[f"{a}|{b}:prompt_jaccard_ge_0.70"] = sum(1 for u in pa.values() for v in pb.values()
                                                           if jaccard(u, v) >= LINK_JACCARD)
    return audit


def stage_assemble(out: Path, *, use_tokenizer: bool = True, seed: int = SEED, tokenizer: Any = None,
                   stage0: bool = True) -> dict[str, Any]:
    import build_jepa_x2_candidates_v3 as b3

    labels_p = out / "labels.jsonl"
    labels = read_jsonl(labels_p)
    if not labels:
        raise Refused(f"no labels in {labels_p}")
    tstat = collections.Counter(g["task_status"] for g in labels)
    cstat = collections.Counter(c["status"] for g in labels for c in g["candidates"])
    items = items_from_labels(labels)
    raw_all = raw_length_auroc(items)
    s0_dropped = 0
    if stage0:
        items, s0_dropped = stage0_filter(items)
    tok_info: dict[str, Any] = {"applied": False, "reason": "disabled"}
    if use_tokenizer:
        items, tok_info = token_filter(items, tokenizer=tokenizer)
    by_cluster: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for i in sorted(items, key=lambda r: r["id"]):
        by_cluster[i["cluster"]].append(i)
    k_held = b3.usable_k(by_cluster, K_HELDOUT)
    usable = sorted(c for c in by_cluster if k_held[c] > 0)
    by_usable = {c: by_cluster[c] for c in usable}
    links = leakage_links(by_usable)
    groups = b3.link_groups(usable, links)
    members: dict[str, list[str]] = collections.defaultdict(list)
    for c in usable:
        members[groups[c]].append(c)
    held: list[str] = []
    trace = [(f"usable clusters (k >= 1 at k_max {K_HELDOUT}): {len(usable)} of {len(by_cluster)}; "
             f"{len(members)} leakage groups")]
    for g in b3.hash_order(members, seed, "heldout"):
        if len(held) >= HELDOUT_CLUSTER_TARGET and 2 * sum(k_held[x] for x in held) >= HELDOUT_ITEM_TARGET:
            break
        if len(usable) - len(held) - len(members[g]) < TRAIN_FLOOR + VAL_MIN_CLUSTERS:
            trace.append("held-out stopped: the train + inner-val pool would fall below its floors")
            break
        held += sorted(members[g])
    held = sorted(held)
    held_groups = {groups[c] for c in held}
    pool = [c for c in usable if groups[c] not in held_groups]
    k_tr = b3.usable_k({c: by_cluster[c] for c in pool}, K_TRAIN)
    pool = sorted(c for c in pool if k_tr[c] > 0)
    trace.append(f"held-out: {len(held)} clusters (targets {HELDOUT_CLUSTER_TARGET} clusters, {HELDOUT_ITEM_TARGET} items, "
                 f"floor {HELDOUT_FLOOR}); train pool {len(pool)}")
    val: list[str] = []
    if len(pool) >= TRAIN_FLOOR + VAL_MIN_CLUSTERS:
        n_val = VAL_MIN_CLUSTERS
        val = b3.trainer_val_clusters(pool, n_val, seed)
        while sum(k_tr[c] for c in val) < VAL_TARGET_POS and len(pool) - (n_val + 1) >= TRAIN_FLOOR:
            n_val += 1
            val = b3.trainer_val_clusters(pool, n_val, seed)
    train = sorted(set(pool) - set(val))
    straddle = {groups[c] for c in train} & {groups[c] for c in val}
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
                         "mutation_mix_neg": dict(collections.Counter(r.get("mutation") or "none" for r in neg)),
                         "kinds_pos": dict(collections.Counter(r["kind"] for r in rows if r["label"] == 1)),
                         "kinds_neg": dict(collections.Counter(r["kind"] for r in neg))}
        ok &= bool(rows) and in_band and cap_ok
    audit = split_audit(splits)
    ok &= all(v == 0 for v in audit.values())
    floors = {"train": metrics["train"]["clusters"] >= TRAIN_FLOOR, "val": metrics["val"]["clusters"] >= VAL_MIN_CLUSTERS,
              "heldout": metrics["heldout"]["clusters"] >= HELDOUT_FLOOR}
    ok &= all(floors.values())
    adir = out / "assembled"
    adir.mkdir(parents=True, exist_ok=True)
    files = {}
    keep = ("id", "cluster", "prompt", "code", "label", "kind", "error_class", "split", "statement_sha256", "mutation",
            "ops", "entry")
    for name, rows in splits.items():
        data = jsonl_bytes(sorted(({k: r.get(k) for k in keep} for r in rows), key=lambda r: r["id"]))
        write_atomic(adir / f"{name}.jsonl", data)
        files[f"{name}.jsonl"] = sha256_bytes(data)
    held_items = metrics["heldout"]["items"]
    manifest = {
        "schema": SCHEMA, "gen_version": GEN_VERSION, "seed": seed, "built_utc": "(not recorded: byte-identical builds)",
        "status": "PASS" if ok else "FAIL", "labels_sha256": sha256_file(labels_p),
        "label_state": json.loads((out / "label_state.json").read_text()) if (out / "label_state.json").is_file() else None,
        "tasks": dict(tstat), "candidate_statuses": dict(cstat), "items_labelled": len(items) + s0_dropped,
        "length_only_auroc_raw_all_labelled": None if raw_all is None else round(raw_all, 6),
        "stage0_dropped": s0_dropped, "token_filter": tok_info, "trace": trace, "floors_met": floors,
        "splits": metrics, "leakage_audit": audit, "leakage_links": len(links), "files": files,
        "e1_estimable": round(0.10 * held_items) >= 40,
        "e1_note": "E1 is reported only (owner decision 2026-12-23); the 400-item target is not a build condition",
        "rules": {"easy_cap": EASY_CAP, "len_window": LEN_WINDOW, "k_train": K_TRAIN, "k_heldout": K_HELDOUT,
                  "auroc_band": AUROC_BAND, "link_jaccard": LINK_JACCARD, "token_budget": TOKEN_BUDGET,
                  "heldout_targets": [HELDOUT_CLUSTER_TARGET, HELDOUT_ITEM_TARGET], "heldout_floor": HELDOUT_FLOOR,
                  "val_min_clusters": VAL_MIN_CLUSTERS, "val_target_pos": VAL_TARGET_POS, "train_floor": TRAIN_FLOOR,
                  "max_pos": MAX_POS, "max_neg": MAX_NEG, "oracle": "rustc --edition 2021 -O, 10 s compile, 10 s run, "
                  "full MultiPL-E main"},
    }
    write_atomic(adir / "manifest.json", (json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode())
    return manifest


# --------------------------------------------------------------------------------------------------- main


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--stage", choices=("label", "assemble", "all"), default="all")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seeds", type=Path, default=DEFAULT_SEEDS)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-tasks", type=int, default=0, help="label only the first N tasks (smoke)")
    ap.add_argument("--deadline", default="", help="ISO time with +00:00 (no 'Z' on py3.10); no new task after it")
    ap.add_argument("--no-tokenizer", action="store_true")
    args = ap.parse_args(argv)
    try:
        deadline = parse_deadline(args.deadline)
        guard_out(args.out)
        args.out.mkdir(parents=True, exist_ok=True)
        if args.stage in ("label", "all"):
            left = stage_label(args.out, args.seeds, workers=args.workers, deadline=deadline, max_tasks=args.max_tasks)
            if left and args.stage == "all":
                log(args.out, f"assemble not run: {left} tasks not labelled (deadline); resumable")
                return 75
        if args.stage in ("assemble", "all"):
            m = stage_assemble(args.out, use_tokenizer=not args.no_tokenizer)
            log(args.out, f"assemble: {m['status']} " + json.dumps(
                {k: {x: v[x] for x in ("clusters", "items", "length_only_auroc_raw_longer_is_valid")}
                 for k, v in m["splits"].items()}))
            return 0 if m["status"] == "PASS" else 3
        return 0
    except Refused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
