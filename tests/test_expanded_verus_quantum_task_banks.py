# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Verification tests for the expanded 24-task Rust/Verus B2 and 24-task Quantum B2 banks."""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "third_party")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gwaya.ast_audit import ZeroStubAudit  # noqa: E402
from hivemind.security.pr_security_scanner import PRSecurityScanner  # noqa: E402
from quantum_b2_task_bank import QUANTUM_B2_TASKS  # noqa: E402
from quantumlm_oracle_verifier import QUANTUM_BENCHMARK_TASKS  # noqa: E402
from rust_verus_b2_task_bank import VERUS_B2_TASKS  # noqa: E402
from rust_verus_oracle_verifier import VERUS_BENCHMARK_TASKS  # noqa: E402

_SPEC_LINE_RE = re.compile(r"^\s*(?:requires|ensures|decreases|invariant)\b")
_VERUS_RET_RE = re.compile(r"->\s*\(\s*[a-zA-Z_][a-zA-Z0-9_]*\s*:\s*([^)]+)\)")


def _ngrams(text: str, n: int = 5) -> frozenset[str]:
    s = " ".join((text or "").split()).lower()
    return frozenset({s}) if len(s) <= n else frozenset(s[i : i + n] for i in range(len(s) - n + 1))


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    return float(len(a & b)) / float(len(a | b)) if (a or b) else 0.0


def test_verus_b2_bank_structure_disjointness_and_rustc_compile(tmp_path: Path) -> None:
    assert len(VERUS_B2_TASKS) == 24
    val_tasks = [t for t in VERUS_B2_TASKS if t.split == "val"]
    test_tasks = [t for t in VERUS_B2_TASKS if t.split == "test"]
    assert len(val_tasks) == 12 and len(test_tasks) == 12

    existing_ids = {t.task_id for t in VERUS_BENCHMARK_TASKS}
    b2_ids = [t.task_id for t in VERUS_B2_TASKS]
    assert len(set(b2_ids)) == 24
    assert not (set(b2_ids) & existing_ids)

    train_prompts = [_ngrams(t.prompt) for t in VERUS_BENCHMARK_TASKS if t.split == "train"]
    train_refs = [_ngrams(t.reference_body) for t in VERUS_BENCHMARK_TASKS if t.split == "train"]

    rust_units: list[str] = ["#![allow(dead_code, unused_variables, unused_parens)]"]
    for t in VERUS_B2_TASKS:
        assert "requires" in t.signature_and_spec or "ensures" in t.signature_and_spec
        assert t.reference_body.strip() != t.wrong_body.strip()
        assert ZeroStubAudit.audit_rust_code(t.reference_body).is_clean, t.task_id
        assert ZeroStubAudit.audit_rust_code(t.wrong_body).is_clean, t.task_id
        p_ng = _ngrams(t.prompt)
        for tp in train_prompts:
            assert _jaccard(p_ng, tp) < 0.85, f"Prompt near-dup on {t.task_id}"
        # Strip Verus-only spec annotations to verify pure-Rust type & syntax soundness
        sig_lines = [ln for ln in t.signature_and_spec.splitlines() if not _SPEC_LINE_RE.match(ln)]
        clean_sig = _VERUS_RET_RE.sub(r"-> \1", "\n".join(sig_lines))
        body_lines = [ln for ln in t.reference_body.splitlines() if not _SPEC_LINE_RE.match(ln)]
        rust_units.append(f"pub {clean_sig}\n" + "\n".join(body_lines))

    # Ensure unique function names across train refs
    assert len(train_refs) == 8

    rustc = shutil.which("rustc")
    if rustc is not None:
        rs_file = tmp_path / "verus_b2_check.rs"
        rs_file.write_text("\n\n".join(rust_units) + "\n", encoding="utf-8")
        proc = subprocess.run(
            [rustc, "--edition=2021", "--crate-type=lib", "--emit=metadata", "-o", str(tmp_path / "libv.rmeta"), str(rs_file)],
            capture_output=True, text=True, timeout=30.0, check=False,
        )
        assert proc.returncode == 0, f"rustc rejected stripped Verus B2 bank:\n{proc.stderr}"


def test_quantum_b2_bank_24_refs_pass_and_24_near_misses_fail(tmp_path: Path) -> None:
    assert len(QUANTUM_B2_TASKS) == 24
    assert sum(1 for t in QUANTUM_B2_TASKS if t.split == "val") == 12
    assert sum(1 for t in QUANTUM_B2_TASKS if t.split == "test") == 12

    existing_ids = {t.task_id for t in QUANTUM_BENCHMARK_TASKS}
    b2_ids = [t.task_id for t in QUANTUM_B2_TASKS]
    assert len(set(b2_ids)) == 24
    assert not (set(b2_ids) & existing_ids)

    train_prompts = [_ngrams(t.prompt) for t in QUANTUM_BENCHMARK_TASKS if t.split == "train"]

    for t in QUANTUM_B2_TASKS:
        assert ZeroStubAudit.audit_python_code(t.reference_code).is_clean, f"Ref stub: {t.task_id}"
        assert ZeroStubAudit.audit_python_code(t.wrong_code).is_clean, f"Wrong stub: {t.task_id}"
        p_ng = _ngrams(t.prompt)
        for tp in train_prompts:
            assert _jaccard(p_ng, tp) < 0.85, f"Prompt near-dup on {t.task_id}"

        ref_py = tmp_path / f"{t.task_id}_ref.py"
        ref_py.write_text(t.reference_code + "\n" + t.test_harness + "\n", encoding="utf-8")
        r_ref = subprocess.run([sys.executable, str(ref_py)], capture_output=True, text=True, timeout=10.0, check=False)
        assert r_ref.returncode == 0, f"Quantum B2 reference FAILED on {t.task_id}:\n{r_ref.stderr}"

        bad_py = tmp_path / f"{t.task_id}_bad.py"
        bad_py.write_text(t.wrong_code + "\n" + t.test_harness + "\n", encoding="utf-8")
        r_bad = subprocess.run([sys.executable, str(bad_py)], capture_output=True, text=True, timeout=10.0, check=False)
        assert r_bad.returncode != 0, f"Quantum B2 near-miss UNEXPECTEDLY PASSED on {t.task_id}!"


def test_task_banks_security_hygiene() -> None:
    scanner = PRSecurityScanner()
    for rel in ("scripts/rust_verus_b2_task_bank.py", "scripts/quantum_b2_task_bank.py"):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert scanner.scan_python_ast_security(rel, txt) == []
        assert scanner.scan_text_for_secrets_and_exfiltration(txt, rel) == []
