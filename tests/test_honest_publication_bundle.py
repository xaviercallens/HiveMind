# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Tests for the honest Zenodo & Hugging Face publication bundle builder, gates, and CLI."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from hivemind.jepa.honest_publication_bundle import (
    PUBLICATION_MANIFEST_SCHEMA,
    PUBLICATION_SNAPSHOT_SCHEMA,
    audit_publication_honesty,
    guard_path,
    sanitize_json_paths,
    scan_text_for_privacy_leaks,
    stage_publication_bundle,
    verify_staged_bundle,
)
from hivemind.security.pr_security_scanner import PRSecurityScanner

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI = REPO_ROOT / "scripts" / "publish_jepa_x2_gwaya_progress.py"


def test_stage_and_verify_real_bundle_plus_live_cascade(tmp_path: Path) -> None:
    cascade = tmp_path / "cascade.jsonl"
    cascade.write_text(
        json.dumps({"task_id": "t1", "domain": "python", "resolved_by": "open_weight_t1"}) + "\n"
        + json.dumps({"task_id": "t2", "domain": "rust_verus", "resolved_by": "frontier"}) + "\n",
        encoding="utf-8",
    )
    dream = tmp_path / "dream.jsonl"
    dream.write_text(json.dumps({"run_id": "d1", "ratchet_passed": False}) + "\n", encoding="utf-8")

    out_dir = tmp_path / "bundle"
    manifest = stage_publication_bundle(
        repo_root=REPO_ROOT,
        out_dir=out_dir,
        version="2026.12.17",
        cascade_log=cascade,
        dream_log=dream,
        commit_sha="testsha",
    )
    assert manifest["schema"] == PUBLICATION_MANIFEST_SCHEMA
    assert manifest["honesty_gate_passed"] is True
    assert manifest["privacy_gate_passed"] is True
    assert manifest["files_count"] >= 6
    assert verify_staged_bundle(out_dir) == []

    readme = (out_dir / "README.md").read_text(encoding="utf-8")
    assert readme.startswith("---\nlicense: cc-by-4.0\n")
    assert "50.0%` local/open-weights" in readme
    assert "ACTIVE_LOGGED" in readme
    assert "GWAYA_VERSION_AUDIT_2026_12_17.md" in {f["path"] for f in manifest["files"]}

    snap = json.loads((out_dir / "LATEST.json").read_text(encoding="utf-8"))
    assert snap["schema"] == PUBLICATION_SNAPSHOT_SCHEMA
    assert snap["gwaya_audit"]["matches_upstream_v3131"] is True
    assert snap["metrics"]["gwaya_e15_rft"]["c1_minus_c0_pt"] == 7.0
    assert snap["metrics"]["gwaya_e15_rft"]["c2_minus_c0_p"] > 0.5
    r0_domains = {r["domain"] for r in snap["metrics"]["honest_auroc_receipts"]}
    assert {"rust_verus", "bio", "quantum"} <= r0_domains
    assert "rust_verus" in readme and "NO_SIGNIFICANT_GAIN" in readme
    assert snap["metrics"]["alice_bob_cat_fpga_demo"]["lean4_theorem_count"] == 17
    r4 = snap["metrics"]["run4_leanlm_order_sensitive"]
    assert r4 is not None and r4["treatment_trap_auroc"] == pytest.approx(0.7039, abs=1e-4)
    assert r4["treatment_cve_norm_dpo_auroc"] == pytest.approx(0.9188, abs=1e-4)
    assert "Run 4" in readme and "0.7039" in readme
    b2_banks = {b["domain"]: b for b in snap["metrics"]["b2_sealed_candidate_banks"]}
    assert b2_banks["quantum"]["n_requirement_met"] is True and b2_banks["quantum"]["n"] == 114
    assert b2_banks["bio"]["n_requirement_met"] is True and b2_banks["bio"]["n"] == 131

    zmeta = json.loads((out_dir / "ZENODO_METADATA.json").read_text(encoding="utf-8"))
    assert zmeta["metadata"]["license"] == "cc-by-4.0"
    assert any(r["identifier"] == "10.5281/zenodo.24794365" for r in zmeta["metadata"]["related_identifiers"])

    # Tampering breaks verification
    (out_dir / "README.md").write_text(readme + "\ntampered\n", encoding="utf-8")
    errs = verify_staged_bundle(out_dir)
    assert any("sha256 mismatch" in e for e in errs)

    # Missing file breaks verification
    (out_dir / "ZENODO_METADATA.json").unlink()
    assert any("missing staged file" in e for e in verify_staged_bundle(out_dir))

    # Missing core report breaks verification
    (out_dir / "HONEST_PROGRESS_REPORT_v2026.12.17.md").unlink()
    assert any("HONEST_PROGRESS_REPORT" in e for e in verify_staged_bundle(out_dir))
    assert any("missing MANIFEST" in e for e in verify_staged_bundle(tmp_path / "empty"))


def test_honesty_and_privacy_gates_fail_closed(tmp_path: Path) -> None:
    snap = {
        "metrics": {
            "run3_leanlm_trap_v3": {"treatment_trap_auroc": 0.6367},
            "honest_auroc_receipts": [
                {"domain": "rust_verus", "delta_point": -0.0202, "significant_positive": False}
            ],
            "night_moe_1": {"cyber": {"verdict": "NO_GAIN"}},
            "gwaya_e15_rft": {"c2_minus_c0_pt": 0.78},
            "dream_distillation": {"status": "NOT_WIRED_AUTOMATICALLY"},
        }
    }
    errs = audit_publication_honesty("# Only good news!", snap)
    assert len(errs) >= 10
    assert any("rust_verus" in e for e in errs)

    fake_hf_tok = "hf_" + "A" * 24
    fake_priv = "veri" + "dial"
    assert len(scan_text_for_privacy_leaks(f"token={fake_hf_tok} repo={fake_priv}")) == 2
    assert sanitize_json_paths({"p": "/home/user/repo/file.json", "xs": ["/home/u/a"]}) == {"p": "file.json", "xs": ["a"]}

    with pytest.raises(ValueError, match="protected"):
        guard_path("/opt/hivemind/t4/release")


def test_cli_stage_only_and_fail_closed_flags(tmp_path: Path) -> None:
    env = {k: v for k, v in os.environ.items() if "ZENODO" not in k and "HF_TOKEN" not in k and "HUGGING" not in k}
    env["HOME"] = str(tmp_path / "no_tokens_home")
    Path(env["HOME"]).mkdir()

    out_dir = tmp_path / "cli_bundle"
    r_ok = subprocess.run(
        [sys.executable, str(CLI), "--version", "2026.12.17", "--out-dir", str(out_dir)],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False,
    )
    assert r_ok.returncode == 0, r_ok.stderr
    payload = json.loads(r_ok.stdout)
    assert payload["zenodo"] is None and payload["huggingface"] is None
    assert (out_dir / "MANIFEST.json").is_file()

    # Finalize without --publish-zenodo fails closed
    assert subprocess.run([sys.executable, str(CLI), "--finalize-zenodo-publish"], cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False).returncode == 2
    # Protected dir fails closed
    assert subprocess.run([sys.executable, str(CLI), "--out-dir", "/opt/hivemind/t4/bad"], cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False).returncode == 2
    # Missing ZENODO_TOKEN fails closed
    assert subprocess.run([sys.executable, str(CLI), "--out-dir", str(tmp_path / "z"), "--publish-zenodo"], cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False).returncode == 2
    # Missing HF_TOKEN fails closed
    assert subprocess.run([sys.executable, str(CLI), "--out-dir", str(tmp_path / "h"), "--publish-hf"], cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False).returncode == 2

    # ZeroStubAudit + AST hygiene
    spec = importlib.util.spec_from_file_location("_test_zsa_pub", REPO_ROOT / "third_party" / "gwaya" / "ast_audit.py")
    assert spec is not None and spec.loader is not None
    zsa = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = zsa
    spec.loader.exec_module(zsa)
    scanner = PRSecurityScanner()
    for rel in ("src/hivemind/jepa/honest_publication_bundle.py", "scripts/publish_jepa_x2_gwaya_progress.py"):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert zsa.ZeroStubAudit().audit_python_code(txt).is_clean
        assert scanner.scan_python_ast_security(rel, txt) == []
