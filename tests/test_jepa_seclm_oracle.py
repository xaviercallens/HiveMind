"""Unit tests for JEPA-SecLM deterministic ASan/UBSan + Python PoC security oracle."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ORACLE_PATH = REPO_ROOT / "scripts" / "seclm_cve_oracle_verifier.py"


def _load_oracle():
    name = "seclm_cve_oracle_verifier"
    spec = importlib.util.spec_from_file_location(name, ORACLE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_seclm_oracle_rejects_all_16_vulnerable_and_accepts_all_16_patches() -> None:
    mod = _load_oracle()
    report = mod.self_test_oracle()
    assert report["tasks_total"] == 22
    assert report["vulnerable_rejected"] == 22, f"Some vulnerable baselines were not rejected: {report['details']}"
    assert report["reference_passed"] == 22, f"Some reference patches failed: {report['details']}"
    assert report["all_verified"] is True


def test_seclm_identifier_renaming_preserves_structure() -> None:
    mod = _load_oracle()
    orig = "void safe_copy(char *dst, size_t dst_sz, const char *src) { memcpy(dst, src, 1); }"
    ren = mod.rename_security_code_identifiers(orig, seed_idx=7)
    assert "out_buf_7" in ren and "in_buf_7" in ren and "out_cap_7" in ren
    assert "memcpy" in ren
