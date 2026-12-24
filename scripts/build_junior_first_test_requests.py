#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Freeze the request set of the junior companion's first test (quantum + bio), with controls and an overlap check.

CPU only. For every task of ``junior_first_test_tasks_{quantum,bio}.py``:

1. controls in the GWAYA sandbox itself (``e15_gate.gate``, audit on, the verifier the junior uses): the reference passes
   the visible assert and all hidden asserts; the near-miss ``wrong_code`` fails at least one hidden assert (whether it
   passes the visible one is recorded: that is the false-accept trap a visible-test verifier can fall into);
2. the library cross-checks of the task modules (Qiskit / Stim / QuTiP / Biopython ...), result recorded per task;
3. overlap against what DPO v4 and GWAYA v3/v3b saw: every row of ``candidates_v3`` (both domains, train / val /
   held-out), the domain task banks, the HumanEval v3 split, and the QC repo's ``solvers/quantumlm_loop`` tasks and
   shards. A task is DROPPED (listed, never silently) if its id or entry-point name is defined there, or if the
   5-gram shingle Jaccard of its prompt or of its reference code with any corpus text is >= 0.70 (``LINK_JACCARD``);
4. token count of prompt + reference with the judge's tokenizer (serving cap 512).

Rule fixed before the first run: tasks that fail a control are dropped too (listed). The remaining tasks are written
once (exclusive create) with their sha256; the file is the frozen set, never edited afterwards.

    CUDA_VISIBLE_DEVICES="" python scripts/build_junior_first_test_requests.py \
        --out artifacts/experiments/E_JUNIOR_FIRST_TEST_REQUESTS_2026-12-23.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import glob
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Iterable

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
for _p in (str(ROOT / "src"), str(SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_jepa_x2_candidates_v3 import LINK_JACCARD, fn_names_of, jaccard, shingles  # noqa: E402

UTC = timezone.utc  # noqa: UP017
SCHEMA = "hivemind.junior_companion.first_test_requests/1"
CANDIDATES_V3 = Path("/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/candidates_v3")
HUMANEVAL_SPLIT = ROOT / "artifacts/experiments/GWAYA_V3_HUMANEVAL_SPLIT.json"
QC_REPO = Path("/mnt/disks/disk-socrateai-local-1/junior_qc_src")
TOKENIZER = "Qwen/Qwen2.5-Coder-7B-Instruct"
SERVE_MAX_TOKENS = 512
MODULES = {"quantum": "junior_first_test_tasks_quantum", "bio": "junior_first_test_tasks_bio"}
REQUIRED = ("task_id", "domain", "entry_point", "prompt", "visible_assert", "hidden_asserts", "reference_code", "wrong_code",
            "source", "oracle")
GATE_TIMEOUT_S, GATE_MEM_MB = 10, 2048  # gwaya_lite values


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def strings_of(obj: Any, min_len: int = 40) -> Iterable[str]:
    if isinstance(obj, str):
        if len(obj) >= min_len:
            yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from strings_of(v, min_len)
    elif isinstance(obj, list):
        for v in obj:
            yield from strings_of(v, min_len)


def corpus() -> list[tuple[str, str]]:
    """(origin, text) of everything the junior's judge / verifier evaluations already used."""
    out: list[tuple[str, str]] = []
    for f in sorted(CANDIDATES_V3.glob("*_candidates.json*")):
        if f.suffix == ".jsonl":
            rows = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
        else:
            d = json.loads(f.read_text())
            rows = d if isinstance(d, list) else list(strings_of(d))
        for r in rows:
            for s in strings_of(r):
                out.append((f"candidates_v3/{f.name}", s))
    from hivemind.jepa.heldout_adapter_gate import load_task_prompts

    for dom in ("quantum", "bio"):
        for tid, prompt in load_task_prompts(dom).items():
            out.append((f"task_bank/{dom}/{tid}", prompt))
    for p in json.loads(HUMANEVAL_SPLIT.read_text())["problems"]:
        out.append((f"humaneval_v3/{p['task_id']}", p["prompt"]))
    loop = QC_REPO / "solvers" / "quantumlm_loop"
    for f in sorted(glob.glob(str(loop / "tasks" / "**" / "*"), recursive=True) + glob.glob(str(loop / "shards" / "*.jsonl"))):
        path = Path(f)
        if not path.is_file() or path.suffix not in (".jsonl", ".json", ".py", ".md", ".txt"):
            continue
        text = path.read_text(errors="replace")
        if path.suffix == ".jsonl":
            for line in text.splitlines():
                try:
                    for s in strings_of(json.loads(line)):
                        out.append((f"qc_repo/{path.relative_to(QC_REPO)}", s))
                except ValueError:
                    continue
        else:
            for chunk in text.split("\ndef "):
                if len(chunk) >= 40:
                    out.append((f"qc_repo/{path.relative_to(QC_REPO)}", chunk))
    return out


def overlap(tasks: list[dict], corp: list[tuple[str, str]]) -> dict[str, dict]:
    sh = [(o, t, shingles(t)) for o, t in corp]
    names: dict[str, set[str]] = {}
    for o, t in corp:
        for n in fn_names_of(t):
            names.setdefault(n, set()).add(o)
    ids = {o.rsplit("/", 1)[-1] for o, _ in corp}
    rep = {}
    for task in tasks:
        best = {"prompt": (0.0, None), "code": (0.0, None)}
        for field, text in (("prompt", task["prompt"]), ("code", task["reference_code"])):
            s = shingles(text)
            for o, _, cs in sh:
                j = jaccard(s, cs)
                if j > best[field][0]:
                    best[field] = (j, o)
        name_hits = sorted(names.get(task["entry_point"], set()))[:5]
        reasons = []
        if task["task_id"] in ids:
            reasons.append("task_id already used")
        if name_hits:
            reasons.append(f"entry point {task['entry_point']!r} defined in {name_hits}")
        for field in ("prompt", "code"):
            if best[field][0] >= LINK_JACCARD:
                reasons.append(f"{field} jaccard {best[field][0]:.3f} >= {LINK_JACCARD} with {best[field][1]}")
        rep[task["task_id"]] = {"max_prompt_jaccard": round(best["prompt"][0], 4), "max_prompt_with": best["prompt"][1],
                                "max_code_jaccard": round(best["code"][0], 4), "max_code_with": best["code"][1],
                                "name_hits": name_hits, "drop_reasons": reasons}
    return rep


def controls(task: dict) -> dict:
    import e15_gate as gate_mod

    def ok(code: str, tests: list[str]) -> bool:
        return bool(gate_mod.gate(code, tests, "", GATE_TIMEOUT_S, GATE_MEM_MB, True).accepted)

    r = {"ref_visible": ok(task["reference_code"], [task["visible_assert"]]),
         "ref_hidden": ok(task["reference_code"], list(task["hidden_asserts"])),
         "wrong_visible": ok(task["wrong_code"], [task["visible_assert"]]),
         "wrong_hidden": ok(task["wrong_code"], list(task["hidden_asserts"]))}
    r["pass"] = r["ref_visible"] and r["ref_hidden"] and not r["wrong_hidden"]
    return r


def run_cross_checks(mod_name: str, python: str) -> dict[str, str]:
    """The task module's ``cross_checks()`` in ``python`` (a venv with the libraries); any mismatch fails the freeze."""
    import os

    code = f"import json, {mod_name} as m; print(json.dumps(m.cross_checks()))"
    got = subprocess.run([python, "-c", code], cwd=str(SCRIPTS), capture_output=True, text=True,
                         env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(SCRIPTS)})
    if got.returncode != 0:
        raise SystemExit(f"cross-checks of {mod_name} failed in {python}: {got.stderr[-800:]}")
    return json.loads(got.stdout.strip().splitlines()[-1])


def token_counts(tasks: list[dict]) -> dict[str, int] | None:
    try:
        import os

        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(TOKENIZER)
    except Exception:  # noqa: BLE001  reported as unavailable
        return None
    return {t["task_id"]: len(tok(t["prompt"] + t["reference_code"])["input_ids"]) for t in tasks}


def validate(tasks: list[dict], domain: str) -> None:
    seen = set()
    for t in tasks:
        missing = [k for k in REQUIRED if k not in t]
        if missing or t["domain"] != domain or t["task_id"] in seen:
            raise SystemExit(f"bad task {t.get('task_id')}: missing {missing} or domain/id problem")
        if t["visible_assert"] not in t["hidden_asserts"] or len(t["hidden_asserts"]) < 6:
            raise SystemExit(f"{t['task_id']}: visible assert must be one of >= 6 hidden asserts")
        seen.add(t["task_id"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cross-check-python", action="append", default=[],
                    help="domain=python for that domain's library cross-checks (default: this interpreter)")
    a = ap.parse_args(argv)
    xpy = dict(x.split("=", 1) for x in a.cross_check_python)
    if a.out.exists():
        print(f"REFUSED: {a.out} exists (the set is frozen once)", file=sys.stderr)
        return 2
    qc_commit = subprocess.run(["git", "-C", str(QC_REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    all_tasks, module_sha, xchecks = [], {}, {}
    for dom, mod_name in MODULES.items():
        mod = importlib.import_module(mod_name)
        module_sha[mod_name] = sha256_hex(Path(mod.__file__).read_bytes())
        validate(mod.TASKS, dom)
        xchecks.update(run_cross_checks(mod_name, xpy.get(dom, sys.executable)))
        all_tasks += [dict(t) for t in mod.TASKS]
    corp = corpus()
    ov = overlap(all_tasks, corp)
    ntok = token_counts(all_tasks)
    kept, dropped = [], []
    for t in all_tasks:
        c = controls(t)
        t["controls"] = c
        t["cross_check"] = xchecks.get(t["task_id"])
        t["overlap"] = ov[t["task_id"]]
        t["n_tokens_prompt_plus_reference"] = ntok.get(t["task_id"]) if ntok else None
        reasons = list(ov[t["task_id"]]["drop_reasons"]) + ([] if c["pass"] else [f"control failed: {c}"])
        if t["domain"] == "quantum" and t["source"].get("commit") not in (qc_commit, None) and not str(qc_commit).startswith(str(t["source"].get("commit"))):
            reasons.append(f"source commit {t['source'].get('commit')} != QC clone {qc_commit}")
        (dropped if reasons else kept).append((t, reasons))
    tasks = [t for t, _ in kept]
    ids = [t["task_id"] for t in tasks]
    body = {
        "schema": SCHEMA, "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S+00:00"),
        "rule": __doc__.split("\n\n", 2)[1],
        "cross_check_python": {d: xpy.get(d, sys.executable) for d in MODULES},
        "sources": {"qc_repo": "xaviercallens/SocrateAI-Scientific-QuantumComputing", "qc_commit": qc_commit,
                    "task_modules_sha256": module_sha, "candidates_v3_dir": str(CANDIDATES_V3),
                    "humaneval_split_sha256": sha256_hex(HUMANEVAL_SPLIT.read_bytes()), "corpus_texts": len(corp)},
        "link_jaccard": LINK_JACCARD, "serve_max_tokens": SERVE_MAX_TOKENS,
        "n_by_domain": {d: sum(t["domain"] == d for t in tasks) for d in MODULES},
        "n_with_cross_check": {d: sum(t["domain"] == d and bool(t["cross_check"]) for t in tasks) for d in MODULES},
        "n_wrong_passes_visible": {d: sum(t["domain"] == d and t["controls"]["wrong_visible"] for t in tasks) for d in MODULES},
        "n_over_serve_cap": sum(1 for t in tasks if (t["n_tokens_prompt_plus_reference"] or 0) > SERVE_MAX_TOKENS),
        "token_counts_available": ntok is not None,
        "dropped": [{"task_id": t["task_id"], "reasons": r} for t, r in dropped],
        "ids_sha256": sha256_hex(json.dumps(ids).encode()),
        "tasks": tasks,
    }
    raw = (json.dumps(body, indent=1, sort_keys=True) + "\n").encode()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("xb") as fh:
        fh.write(raw)
    sha = sha256_hex(raw)
    a.out.with_name(a.out.name + ".sha256").write_text(f"{sha}  {a.out.name}\n")
    print(json.dumps({"out": str(a.out), "sha256": sha, "ids_sha256": body["ids_sha256"], "n_by_domain": body["n_by_domain"],
                      "dropped": body["dropped"], "n_with_cross_check": body["n_with_cross_check"],
                      "n_wrong_passes_visible": body["n_wrong_passes_visible"], "n_over_serve_cap": body["n_over_serve_cap"],
                      "max_prompt_jaccard": max((t["overlap"]["max_prompt_jaccard"] for t in all_tasks), default=None),
                      "max_code_jaccard": max((t["overlap"]["max_code_jaccard"] for t in all_tasks), default=None)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
