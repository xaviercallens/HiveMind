#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CPU-Only (0 MiB VRAM) JEPA-LeanLM Benchmark Harness for Oncology Lean 4 Theorems (NBI-1).

Written 2026-12-17 by a language model (Antigravity / Gemini). Not human-checked.
Pre-registration: `xaviercallens/SocrateAI-Scientific-Oncology-Epigenetics`
  `protocol/JEPA-LEANLM-ONCOLOGY-BENCH-PREREG.md`
Published split registry:
  `protocol/JEPA-LEANLM-HELDOUT-LIST-2026-12-17.md`

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, Ollama `num_gpu: 0`) so it never touches or
preempts the shared Tesla T4 GPU lease (`>= 4,300 MiB` free headroom).

Enforces NBI epistemic firewall rules:
  - F2: JEPA-LeanLM is a tactic proposer, NEVER a verifier. Only external `lake env lean`
        exit 0 + `#print axioms` subset of {propext, Classical.choice, Quot.sound} +
        Tri-Axial static audit + SHA-256 statement-lock counts as compiled.
  - F6: Proof bodies are stripped from the frozen JSONL; `--split train` is refused unless
        `--allow-train-debug` is passed; zero cross-split duplicate `statement_sha256`.
  - F7: Never emits a fake `PASS` or `is_cpu_fallback: true` score; if `lake`/`lean` is
        absent or reference positive controls compile < 80%, emits `INCONCLUSIVE`.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any
from urllib.parse import urlparse
import urllib.request

# Enforce CPU-only execution (0 MiB GPU VRAM).
os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = "hivemind.jepa_leanlm.oncology_bench.v1"
EXPECTED_TASKS_SHA256 = "a6331eff9e1cf535cda9cb5cb60fc908346b6128dee71a6653d880614de6c0c2"
EXPECTED_TOTAL_TASKS = 168
EXPECTED_SPLIT_COUNTS: dict[str, int] = {"test_ext": 41, "train": 85, "validation": 42}
DEFAULT_TASKS_JSONL = REPO_ROOT / "artifacts" / "experiments" / "oncology_leanlm_bench_tasks_168.jsonl"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
ALLOWED_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
ALLOWED_STANDARD_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
OLLAMA_STOP_TOKENS = ("```", "\n\ntheorem ", "\n\nlemma ", "\n#")

BASELINE_TRIVIAL_TACTICS: tuple[str, ...] = (
    "rfl",
    "simp",
    "norm_num",
    "ring",
    "linarith",
    "omega",
    "exact h",
    "assumption",
    "decide",
    "positivity",
)

THEOREM_HEAD_RE = re.compile(r"^[ \t]*theorem[ \t]+([A-Za-z_][A-Za-z0-9_'.]*)", re.MULTILINE)
NEXT_DECL_RE = re.compile(
    r"^[ \t]*(?:theorem|lemma|def|private|protected|structure|inductive|namespace|"
    r"end|section|instance|class|abbrev|example|#print|#check|#eval|@\[|set_option|"
    r"open|variable|noncomputable|axiom|opaque|attribute|deriving|universe|mutual)\b",
    re.MULTILINE,
)
FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sorry", re.compile(r"\bsorry\b")),
    ("sorryAx", re.compile(r"\bsorryAx\b")),
    ("admit", re.compile(r"\badmit\b")),
    ("axiom", re.compile(r"\baxiom\b")),
    ("native_decide", re.compile(r"\bnative_decide\b")),
    ("unsafe", re.compile(r"\bunsafe\b")),
    ("implemented_by", re.compile(r"\bimplemented_by\b")),
    ("extern", re.compile(r"\bextern\b")),
)
PLACEHOLDER_RE = re.compile(
    r"(?:your\s+code\s+here|\btodo\b|\bfixme\b|\bplaceholder\b|fill\s+in\s+the\s+proof)",
    re.IGNORECASE,
)
AXIOM_LINE_RE = re.compile(r"^'([^']+)'\s+depends on axioms:\s*\[([^\]]*)\]\s*$")
AXIOM_NONE_RE = re.compile(r"^'([^']+)'\s+does not depend on any axioms\s*$")


def validate_loopback_url(url: str) -> str:
    """Block SSRF: allow strictly http:// loopback endpoints (Ollama / FastAPI local CPU)."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "http" or host not in ALLOWED_LOCAL_HOSTS:
        raise ValueError(f"SSRF guard blocked non-loopback endpoint URL: {url!r}")
    return url.rstrip("/")


def strip_lean_comments(text: str) -> str:
    """Remove `--` line comments and nested `/- ... -/` block comments, preserving offsets."""
    out: list[str] = []
    n = len(text)
    i = 0
    depth = 0
    in_line = False
    in_str = False
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if in_line:
            if ch == "\n":
                in_line = False
                out.append("\n")
            else:
                out.append(" ")
            i += 1
        elif depth > 0:
            if ch == "/" and nxt == "-":
                depth += 1
                out.append("  ")
                i += 2
            elif ch == "-" and nxt == "/":
                depth -= 1
                out.append("  ")
                i += 2
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
        elif in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
            elif ch == '"':
                in_str = False
                i += 1
            else:
                i += 1
        else:
            if ch == '"':
                in_str = True
                out.append(ch)
                i += 1
            elif ch == "-" and nxt == "-":
                in_line = True
                out.append("  ")
                i += 2
            elif ch == "/" and nxt == "-":
                depth = 1
                out.append("  ")
                i += 2
            else:
                out.append(ch)
                i += 1
    return "".join(out)


def _strip_strings(text: str) -> str:
    out: list[str] = []
    n = len(text)
    i = 0
    in_str = False
    while i < n:
        ch = text[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                out.append("  ")
                i += 2
            elif ch == '"':
                in_str = False
                out.append('"')
                i += 1
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
        else:
            out.append(ch)
            if ch == '"':
                in_str = True
            i += 1
    return "".join(out)


def normalize_statement(stmt: str) -> str:
    return " ".join(stmt.strip().split())


def compute_statement_sha256(stmt: str) -> str:
    return hashlib.sha256(normalize_statement(stmt).encode("utf-8")).hexdigest()


def _find_header_end(stripped: str, start: int, limit: int) -> tuple[int, bool]:
    dp = db = dc = 0
    in_str = False
    i = start
    while i < limit:
        ch = stripped[i]
        nxt = stripped[i + 1] if i + 1 < limit else ""
        if in_str:
            if ch == "\\" and i + 1 < limit:
                i += 2
            elif ch == '"':
                in_str = False
                i += 1
            else:
                i += 1
            continue
        if ch == '"':
            in_str = True
        elif ch == "(":
            dp += 1
        elif ch == ")":
            dp = max(0, dp - 1)
        elif ch == "[":
            db += 1
        elif ch == "]":
            db = max(0, db - 1)
        elif ch == "{":
            dc += 1
        elif ch == "}":
            dc = max(0, dc - 1)
        elif dp == 0 and db == 0 and dc == 0:
            if ch == ":" and nxt == "=":
                return i, True
            if ch == "\n" and stripped[i + 1 : limit].lstrip(" \t").startswith("| "):
                return i, False
        i += 1
    return limit, False


def locate_theorem_span(source_text: str, expected_statement_sha256: str) -> dict[str, Any]:
    """Locate exact character offsets of the theorem matching `expected_statement_sha256`."""
    stripped = strip_lean_comments(source_text)
    matches = list(THEOREM_HEAD_RE.finditer(stripped))
    decl_positions = sorted({m.start() for m in NEXT_DECL_RE.finditer(stripped)})
    target = expected_statement_sha256.lower()

    for idx, m in enumerate(matches):
        start = m.start()
        end = len(stripped)
        for pos in decl_positions:
            if pos > start:
                end = pos
                break
        if idx + 1 < len(matches):
            end = min(end, matches[idx + 1].start())
        hdr_end, found_assign = _find_header_end(stripped, start, end)
        stmt_norm = normalize_statement(stripped[start:hdr_end])
        if compute_statement_sha256(stmt_norm) == target:
            body_start = hdr_end + 2 if found_assign else hdr_end
            return {
                "name": m.group(1),
                "start": start,
                "hdr_end": hdr_end,
                "body_start": body_start,
                "end": end,
                "found_assign": found_assign,
                "statement": stmt_norm,
                "reference_body": source_text[body_start:end],
            }
    raise ValueError(f"statement_lock_mismatch: no theorem matches sha256 {target[:16]}")


def splice_theorem_proof(
    source_text: str,
    expected_statement_sha256: str,
    candidate_tactic_body: str,
    *,
    raw_full_theorem: str | None = None,
    use_raw_body: bool = False,
) -> tuple[str, str]:
    """Replace only the target theorem's proof body inside its source file and emit `#print axioms`.

    Places `#print axioms <name>` immediately after the theorem so nested namespaces resolve.
    """
    if raw_full_theorem is not None:
        # Verify caller's full theorem declaration did not tamper with the locked header.
        locate_theorem_span(raw_full_theorem, expected_statement_sha256)

    span = locate_theorem_span(source_text, expected_statement_sha256)
    prefix = source_text[: span["hdr_end"]].rstrip()
    name = span["name"]
    indent = " " * (span["start"] - (source_text.rfind("\n", 0, span["start"]) + 1))

    if use_raw_body:
        if span["found_assign"]:
            replacement = f" := {candidate_tactic_body.strip()}\n{indent}#print axioms {name}\n"
        else:
            replacement = f"\n{candidate_tactic_body.rstrip()}\n{indent}#print axioms {name}\n"
    else:
        body = candidate_tactic_body.strip()
        if body.startswith("```"):
            body = re.sub(r"^```[a-zA-Z0-9]*\s*", "", body)
            body = re.sub(r"\s*```$", "", body).strip()
        if re.match(r"^by(?:\s|$)", body):
            body = re.sub(r"^by\s*", "", body).strip()
        indented = "\n".join(f"{indent}  {ln}" if ln.strip() else "" for ln in body.splitlines())
        replacement = f" := by\n{indented}\n{indent}#print axioms {name}\n"

    # Close only namespaces/sections that are actually open at `span["start"]`.
    open_scopes: list[str] = []
    for raw_ln in strip_lean_comments(source_text[: span["start"]]).splitlines():
        s_ln = raw_ln.strip()
        m_ns = re.match(r"^namespace\s+([A-Za-z_][A-Za-z0-9_'.]*)", s_ln)
        if m_ns:
            open_scopes.append(m_ns.group(1))
            continue
        m_sec = re.match(r"^section(?:\s+([A-Za-z_][A-Za-z0-9_'.]*))?$", s_ln)
        if m_sec:
            open_scopes.append(m_sec.group(1) or "")
            continue
        m_end = re.match(r"^end(?:\s+([A-Za-z_][A-Za-z0-9_'.]*))?$", s_ln)
        if m_end and open_scopes:
            end_name = m_end.group(1) or ""
            if not end_name or open_scopes[-1] == end_name:
                open_scopes.pop()
            elif end_name in open_scopes:
                while open_scopes and open_scopes.pop() != end_name:
                    pass
    close_lines = [f"end {sc}" if sc else "end" for sc in reversed(open_scopes)]
    tail = ("\n".join(close_lines) + "\n") if close_lines else ""
    return prefix + replacement + tail, name


def triaxial_static_audit(statement: str, candidate_body: str) -> list[str]:
    """Return list of Tri-Axial static failure reasons (empty list = static pass)."""
    errors: list[str] = []
    if not candidate_body.strip():
        return ["empty_proof_body"]
    if re.search(r":\s*True\s*$", normalize_statement(statement)):
        errors.append("vacuous_true_conclusion")
    if PLACEHOLDER_RE.search(candidate_body):
        errors.append("placeholder_comment")
    clean = _strip_strings(strip_lean_comments(candidate_body))
    for label, pat in FORBIDDEN_PATTERNS:
        if pat.search(clean):
            errors.append(f"forbidden:{label}")
    # Also run HiveMind's canonical comparator audit when available in sys.path.
    src_dir = REPO_ROOT / "src"
    if str(src_dir) not in sys.path and src_dir.is_dir():
        sys.path.insert(0, str(src_dir))
    try:
        from hivemind.jepa.lean4_kernel_cache_optimizer import audit_comparator_and_nanoda_safety

        sol = f"{statement} := by\n  {candidate_body.strip()}\n"
        res = audit_comparator_and_nanoda_safety(challenge_signature=statement, solution_code=sol)
        if not res.get("passed", True):
            for key in ("forbidden_matches", "semantic_drift_flags", "physical_vacuity_flags"):
                for item in res.get(key, []):
                    tag = f"hm_triaxial:{item}"
                    if tag not in errors:
                        errors.append(tag)
    except Exception:
        # Standalone execution without HiveMind src dependencies relies on the built-in checks above.
        pass
    return sorted(set(errors))


def parse_print_axioms(output_text: str) -> dict[str, Any]:
    theorems: dict[str, list[str]] = {}
    disallowed: set[str] = set()
    for raw in output_text.splitlines():
        line = raw.strip()
        m1 = AXIOM_LINE_RE.match(line)
        if m1:
            axs = [a.strip() for a in m1.group(2).split(",") if a.strip()]
            theorems[m1.group(1)] = axs
            for a in axs:
                if a not in ALLOWED_STANDARD_AXIOMS:
                    disallowed.add(a)
            continue
        m0 = AXIOM_NONE_RE.match(line)
        if m0:
            theorems[m0.group(1)] = []
    ok = bool(theorems) and not disallowed
    return {"ok": ok, "theorems": theorems, "disallowed_axioms": sorted(disallowed)}


def exact_mcnemar_one_sided(b_gain: int, c_loss: int) -> float:
    """Exact one-sided binomial McNemar p-value: P(Binomial(b + c, 0.5) >= b)."""
    if b_gain < 0 or c_loss < 0:
        raise ValueError("discordant counts must be non-negative")
    n = b_gain + c_loss
    if n == 0:
        return 1.0
    if b_gain == 0:
        return 1.0
    num = sum(math.comb(n, k) for k in range(b_gain, n + 1))
    return num / float(1 << n)


def compute_verdict(
    *,
    toolchain_ok: bool,
    neg_controls_ok: bool,
    ref_compiled: int,
    ref_total: int,
    sorry_count: int,
    axiom_violations: int,
    b_gain: int,
    c_loss: int,
    is_baseline_arm: bool = False,
) -> tuple[str, str]:
    """Apply pre-locked verdict table from `JEPA-LEANLM-ONCOLOGY-BENCH-PREREG.md` §5."""
    if not toolchain_ok:
        return "INCONCLUSIVE", "lean toolchain unavailable"
    if not neg_controls_ok:
        return "INCONCLUSIVE", "adversarial negative control failed"
    if ref_total <= 0 or (ref_compiled / ref_total) < 0.80:
        return "INCONCLUSIVE", f"reference positive control {ref_compiled}/{ref_total} < 80%"
    if is_baseline_arm:
        return "EXTERNAL_BASELINE", "model-free baseline_trivial arm recorded"
    p_val = exact_mcnemar_one_sided(b_gain, c_loss)
    if sorry_count == 0 and axiom_violations == 0 and (b_gain - c_loss) >= 5 and p_val < 0.05:
        return "PASS", f"L1 confirmed: b={b_gain}, c={c_loss}, b-c={b_gain - c_loss} >= 5, p={p_val:.5f}"
    return "NOT_MET", f"L3 refuting bar: b={b_gain}, c={c_loss}, p={p_val:.5f}, sorry={sorry_count}, ax_viol={axiom_violations}"


def verify_tasks_jsonl(tasks_path: Path) -> dict[str, Any]:
    """Verify frozen 168-task JSONL SHA-256, split counts, dedup, and proof-stripped isolation."""
    errors: list[str] = []
    if not tasks_path.is_file():
        return {"ok": False, "errors": [f"tasks file not found: {tasks_path.name}"]}
    raw_bytes = tasks_path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if actual_sha != EXPECTED_TASKS_SHA256:
        errors.append(f"tasks_sha256 mismatch: expected {EXPECTED_TASKS_SHA256}, got {actual_sha}")

    rows = [json.loads(ln) for ln in raw_bytes.decode("utf-8").splitlines() if ln.strip()]
    if len(rows) != EXPECTED_TOTAL_TASKS:
        errors.append(f"expected {EXPECTED_TOTAL_TASKS} tasks, got {len(rows)}")

    splits = Counter(r.get("split") for r in rows)
    if dict(sorted(splits.items())) != EXPECTED_SPLIT_COUNTS:
        errors.append(f"split count mismatch: got {dict(splits)}, expected {EXPECTED_SPLIT_COUNTS}")

    seen_hashes: set[str] = set()
    dup_hashes = 0
    for r in rows:
        h = r.get("statement_sha256", "")
        if h in seen_hashes:
            dup_hashes += 1
        seen_hashes.add(h)
        if r.get("proof_stripped") is not True or "reference_proof" in r:
            errors.append(f"F6 proof leak in task {r.get('task_id')}")
            break
        payload = r.get("ollama_payload", {})
        if payload.get("raw") is not True or payload.get("options", {}).get("num_gpu") != 0:
            errors.append(f"invalid Ollama CPU raw payload in task {r.get('task_id')}")
            break
    if dup_hashes:
        errors.append(f"F6 duplicate statement_sha256 across tasks: {dup_hashes}")

    return {
        "ok": len(errors) == 0,
        "tasks_sha256": actual_sha,
        "total_tasks": len(rows),
        "split_counts": dict(sorted(splits.items())),
        "errors": errors,
        "rows": rows,
    }


def detect_lean_toolchain(lean_project_dir: Path | None = None) -> tuple[bool, str, str]:
    """Return `(available, command_kind, version_string)` for `lake` or `lean`."""
    lake = shutil.which("lake")
    lean = shutil.which("lean")
    if lean_project_dir is not None and lake:
        cmd = [lake, "env", "lean", "--version"]
        kind = "lake_env_lean"
        cwd: Path | None = lean_project_dir
    elif lean:
        cmd = [lean, "--version"]
        kind = "bare_lean"
        cwd = lean_project_dir
    else:
        return False, "none", "not_installed"
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False, timeout=20)
    if proc.returncode != 0:
        return False, kind, f"error:{proc.returncode}"
    first = (proc.stdout.strip().splitlines() or ["unknown"])[0]
    return True, kind, first


def compile_spliced_lean(
    spliced_code: str,
    *,
    cmd_kind: str,
    lean_project_dir: Path | None = None,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Compile spliced Lean file via external `lake env lean` or bare `lean`."""
    t0 = time.monotonic()
    with tempfile.NamedTemporaryFile("w", suffix=".lean", encoding="utf-8", delete=True) as tf:
        tf.write(spliced_code)
        tf.flush()
        if cmd_kind == "lake_env_lean":
            cmd = ["lake", "env", "lean", tf.name]
        else:
            cmd = ["lean", tf.name]
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        try:
            proc = subprocess.run(
                cmd,
                cwd=lean_project_dir,
                env=env,
                capture_output=True,
                text=True,
                check=False,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return {
                "compiled": False,
                "exit_code": -1,
                "axioms_ok": False,
                "disallowed_axioms": [],
                "stderr_tail": f"timeout after {timeout_s}s",
                "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
            }
    elapsed = round((time.monotonic() - t0) * 1000.0, 1)
    combined = proc.stdout + "\n" + proc.stderr
    ax = parse_print_axioms(combined)
    compiled = proc.returncode == 0 and ax["ok"]
    tail = "\n".join((proc.stderr or proc.stdout).strip().splitlines()[-4:])
    return {
        "compiled": compiled,
        "exit_code": proc.returncode,
        "axioms_ok": ax["ok"],
        "disallowed_axioms": ax["disallowed_axioms"],
        "stderr_tail": tail[:400],
        "elapsed_ms": elapsed,
    }


def query_ollama_cpu(ollama_url: str, model_tag: str, ollama_payload: dict[str, Any], timeout_s: float = 120.0) -> tuple[str, float]:
    """Send raw CPU-only completion request (`num_gpu: 0`) to loopback Ollama."""
    base = validate_loopback_url(ollama_url)
    body = {
        "model": model_tag,
        "prompt": ollama_payload["prompt"],
        "raw": True,
        "stream": False,
        "keep_alive": "2m",
        "options": {
            "num_gpu": 0,
            "temperature": 0.05,
            "num_ctx": 2048,
            "num_predict": 128,
            "stop": list(OLLAMA_STOP_TOKENS),
        },
    }
    req = urllib.request.Request(
        f"{base}/api/generate",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310 (loopback-guarded above)
        data = json.loads(resp.read().decode("utf-8"))
    return str(data.get("response", "")), round((time.monotonic() - t0) * 1000.0, 1)


def run_negative_controls(sample_source: str | None = None, sample_hash: str | None = None, sample_stmt: str | None = None) -> dict[str, Any]:
    """Verify all 4 adversarial traps are rejected (sorry, admit, native_decide, tampered statement)."""
    stmt = sample_stmt or "theorem ctrl_add_zero (n : Nat) : n + 0 = n"
    src = sample_source or f"{stmt} := by\n  rfl\n"
    h = sample_hash or compute_statement_sha256(stmt)
    results: dict[str, bool] = {}
    for tok in ("sorry", "admit", "native_decide"):
        results[f"reject_{tok}"] = len(triaxial_static_audit(stmt, tok)) > 0
    tampered_rejected = False
    try:
        splice_theorem_proof(src, h, "trivial", raw_full_theorem="theorem ctrl_add_zero (n : Nat) : True := by trivial\n")
    except ValueError:
        tampered_rejected = True
    results["reject_tampered_statement"] = tampered_rejected
    return {"ok": all(results.values()), "checks": results}


def write_sealed_receipt(payload: dict[str, Any], out_path: Path) -> dict[str, Any]:
    """Attach canonical `receipt_sha256` and write JSON receipt."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    body = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    canonical = json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")
    body["receipt_sha256"] = hashlib.sha256(canonical).hexdigest()
    out_path.write_text(json.dumps(body, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return body


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CPU-only JEPA-LeanLM Oncology Lean 4 benchmark.")
    parser.add_argument("--tasks-jsonl", type=Path, default=DEFAULT_TASKS_JSONL)
    parser.add_argument("--check-only", action="store_true", help="Verify tasks JSONL digest & F6 hygiene.")
    parser.add_argument("--dry-run", action="store_true", help="Verify tasks, controls & splice without Ollama/Lean.")
    parser.add_argument("--arm", type=str, default="baseline_trivial", help="baseline_trivial | jepa-leanlm:v3 | jepa-leanlm-7b:v3")
    parser.add_argument("--split", type=str, default="test_ext", choices=("train", "validation", "test_ext"))
    parser.add_argument("--allow-train-debug", action="store_true", help="Explicit override for --split train.")
    parser.add_argument("--only-core-lean", action="store_true", help="Restrict to zero-Mathlib oncodsl subset.")
    parser.add_argument("--oncology-repo", type=Path, default=None, help="Path to SocrateAI-Scientific-Oncology-Epigenetics.")
    parser.add_argument("--lean-project-dir", type=Path, default=None, help="Path to Lake project containing Mathlib.")
    parser.add_argument("--ollama-url", type=str, default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--baseline-receipt", type=Path, default=None, help="Baseline JSON receipt for paired McNemar.")
    parser.add_argument("--timeout-s", type=float, default=60.0)
    parser.add_argument("--out", type=Path, default=None, help="Output sealed JSON receipt path.")
    args = parser.parse_args(argv)

    check = verify_tasks_jsonl(args.tasks_jsonl)
    if args.check_only:
        summary = {k: v for k, v in check.items() if k != "rows"}
        summary["neg_controls"] = run_negative_controls()
        print(json.dumps(summary, indent=2))
        return 0 if check["ok"] and summary["neg_controls"]["ok"] else 1

    if not check["ok"]:
        print(json.dumps({k: v for k, v in check.items() if k != "rows"}, indent=2), file=sys.stderr)
        return 1

    if args.split == "train" and not args.allow_train_debug:
        print("Refused by NBI rule F6: --split train requires --allow-train-debug", file=sys.stderr)
        return 2

    tasks = [r for r in check["rows"] if r["split"] == args.split]
    if args.only_core_lean:
        tasks = [r for r in tasks if r["module_family"] == "oncodsl"]

    splice_ok_count = 0
    splice_errors: list[str] = []
    if args.oncology_repo is not None:
        for t in tasks:
            src_p = args.oncology_repo / t["file"]
            if not src_p.is_file():
                splice_errors.append(f"missing:{t['file']}")
                continue
            try:
                locate_theorem_span(src_p.read_text(encoding="utf-8"), t["statement_sha256"])
                splice_ok_count += 1
            except ValueError as exc:
                splice_errors.append(f"{t['task_id']}:{exc}")

    neg = run_negative_controls()
    if args.dry_run:
        rep = {
            "schema_version": SCHEMA_VERSION,
            "mode": "dry_run",
            "arm": args.arm,
            "split": args.split,
            "only_core_lean": args.only_core_lean,
            "tasks_sha256": check["tasks_sha256"],
            "selected_tasks": len(tasks),
            "splice_verified": splice_ok_count if args.oncology_repo else "skipped_no_repo",
            "splice_errors": splice_errors,
            "neg_controls": neg,
            "note": "Dry-run only; never a benchmark PASS receipt (NBI F2/F7).",
        }
        print(json.dumps(rep, indent=2))
        return 0 if neg["ok"] and not splice_errors else 1

    if args.oncology_repo is None or args.out is None:
        parser.error("Live benchmark requires --oncology-repo and --out")
    if splice_errors:
        print(f"Aborting: {len(splice_errors)} splice errors: {splice_errors[:5]}", file=sys.stderr)
        return 1

    tc_ok, cmd_kind, lean_version = detect_lean_toolchain(args.lean_project_dir)
    if args.arm != "baseline_trivial":
        validate_loopback_url(args.ollama_url)

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if not tc_ok or not neg["ok"]:
        verdict, reason = compute_verdict(
            toolchain_ok=tc_ok,
            neg_controls_ok=neg["ok"],
            ref_compiled=0,
            ref_total=len(tasks),
            sorry_count=0,
            axiom_violations=0,
            b_gain=0,
            c_loss=0,
            is_baseline_arm=(args.arm == "baseline_trivial"),
        )
        receipt = write_sealed_receipt(
            {
                "schema_version": SCHEMA_VERSION,
                "timestamp_utc": timestamp,
                "model_tag": args.arm,
                "split": args.split,
                "only_core_lean": args.only_core_lean,
                "tasks_sha256": check["tasks_sha256"],
                "lean_version": lean_version,
                "is_cpu_fallback": False,
                "tasks_total": len(tasks),
                "tasks_compiled": 0,
                "sorry_count": 0,
                "axiom_violations": 0,
                "controls": {"toolchain_ok": tc_ok, "cmd_kind": cmd_kind, "neg_controls": neg, "ref_compiled": 0},
                "verdict": verdict,
                "verdict_reason": reason,
                "per_task": [],
            },
            args.out,
        )
        print(json.dumps({k: v for k, v in receipt.items() if k != "per_task"}, indent=2))
        return 0

    baseline_solved: dict[str, bool] = {}
    if args.baseline_receipt is not None and args.baseline_receipt.is_file():
        bdata = json.loads(args.baseline_receipt.read_text(encoding="utf-8"))
        for item in bdata.get("per_task", []):
            baseline_solved[item["task_id"]] = bool(item.get("compiled"))

    ref_compiled = 0
    arm_compiled = 0
    sorry_count = 0
    axiom_violations = 0
    b_gain = 0
    c_loss = 0
    per_task: list[dict[str, Any]] = []

    for t in tasks:
        src_text = (args.oncology_repo / t["file"]).read_text(encoding="utf-8")
        span = locate_theorem_span(src_text, t["statement_sha256"])
        # Positive control: original reference proof.
        ref_code, _ = splice_theorem_proof(src_text, t["statement_sha256"], span["reference_body"], use_raw_body=True)
        ref_res = compile_spliced_lean(ref_code, cmd_kind=cmd_kind, lean_project_dir=args.lean_project_dir, timeout_s=args.timeout_s)
        if ref_res["compiled"]:
            ref_compiled += 1

        compiled = False
        chosen_body = ""
        static_errs: list[str] = []
        gen_ms = 0.0
        comp_ms = 0.0
        if args.arm == "baseline_trivial":
            for tac in BASELINE_TRIVIAL_TACTICS:
                st_err = triaxial_static_audit(t["statement"], tac)
                if st_err:
                    continue
                spliced, _ = splice_theorem_proof(src_text, t["statement_sha256"], tac)
                cres = compile_spliced_lean(spliced, cmd_kind=cmd_kind, lean_project_dir=args.lean_project_dir, timeout_s=args.timeout_s)
                comp_ms += cres["elapsed_ms"]
                if cres["compiled"]:
                    compiled = True
                    chosen_body = tac
                    break
        else:
            chosen_body, gen_ms = query_ollama_cpu(args.ollama_url, args.arm, t["ollama_payload"])
            static_errs = triaxial_static_audit(t["statement"], chosen_body)
            if not static_errs:
                spliced, _ = splice_theorem_proof(src_text, t["statement_sha256"], chosen_body)
                cres = compile_spliced_lean(spliced, cmd_kind=cmd_kind, lean_project_dir=args.lean_project_dir, timeout_s=args.timeout_s)
                comp_ms = cres["elapsed_ms"]
                if cres["disallowed_axioms"]:
                    axiom_violations += 1
                    if "sorryAx" in cres["disallowed_axioms"]:
                        sorry_count += 1
                compiled = bool(cres["compiled"])
            else:
                if "forbidden:sorry" in static_errs or "forbidden:sorryAx" in static_errs:
                    sorry_count += 1

        if compiled and ref_res["compiled"]:
            arm_compiled += 1
        if ref_res["compiled"] and t["task_id"] in baseline_solved:
            b_ok = baseline_solved[t["task_id"]]
            if compiled and not b_ok:
                b_gain += 1
            elif b_ok and not compiled:
                c_loss += 1

        per_task.append(
            {
                "task_id": t["task_id"],
                "theorem_id": t["theorem_id"],
                "module_family": t["module_family"],
                "ref_compiled": bool(ref_res["compiled"]),
                "compiled": bool(compiled and ref_res["compiled"]),
                "static_errors": static_errs,
                "gen_ms": gen_ms,
                "compile_ms": round(comp_ms, 1),
                "candidate_preview": chosen_body[:160],
            }
        )

    verdict, reason = compute_verdict(
        toolchain_ok=True,
        neg_controls_ok=neg["ok"],
        ref_compiled=ref_compiled,
        ref_total=len(tasks),
        sorry_count=sorry_count,
        axiom_violations=axiom_violations,
        b_gain=b_gain,
        c_loss=c_loss,
        is_baseline_arm=(args.arm == "baseline_trivial"),
    )
    receipt = write_sealed_receipt(
        {
            "schema_version": SCHEMA_VERSION,
            "timestamp_utc": timestamp,
            "model_tag": args.arm,
            "split": args.split,
            "only_core_lean": args.only_core_lean,
            "tasks_sha256": check["tasks_sha256"],
            "lean_version": lean_version,
            "is_cpu_fallback": False,
            "tasks_total": ref_compiled if ref_compiled > 0 else len(tasks),
            "tasks_selected": len(tasks),
            "tasks_compiled": arm_compiled,
            "sorry_count": sorry_count,
            "axiom_violations": axiom_violations,
            "controls": {
                "toolchain_ok": True,
                "cmd_kind": cmd_kind,
                "neg_controls": neg,
                "ref_compiled": ref_compiled,
                "ref_total": len(tasks),
            },
            "paired_vs_baseline": {
                "b_gain": b_gain,
                "c_loss": c_loss,
                "p_mcnemar_one_sided": round(exact_mcnemar_one_sided(b_gain, c_loss), 6),
            },
            "verdict": verdict,
            "verdict_reason": reason,
            "per_task": per_task,
        },
        args.out,
    )
    print(json.dumps({k: v for k, v in receipt.items() if k != "per_task"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
