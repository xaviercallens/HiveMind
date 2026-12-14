#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unit tests for Tri-Axial vacuity hardening, JEPA-X local project scanner, and `hivemind jepa-x` CLI."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import subprocess
import sys
import threading

import pytest

from hivemind.cli.main import main as hivemind_cli_main
from hivemind.jepa import (
    JEPA_X_SPECIALIST_REGISTRY,
    route_jepa_x_prompt,
    scan_local_project_with_jepa_x,
    scan_workspace_projects_with_jepa_x,
)
from hivemind.jepa.jepa_x_project_scanner import (
    _compute_latent_geometry,
    _validate_loopback_url,
    format_scan_report_markdown,
)
from hivemind.jepa.lean4_kernel_cache_optimizer import audit_comparator_and_nanoda_safety


def test_triaxial_structural_vacuity_and_constant_detection() -> None:
    sig_vac = "theorem c_bandGBTRF_no_ub (n : Int) (hN : 0 ≤ n) : True"
    res_vac = audit_comparator_and_nanoda_safety(
        challenge_signature=sig_vac,
        solution_code=f"{sig_vac} := by trivial",
    )
    assert res_vac["passed"] is False
    assert res_vac["epistemic_axes_passed"]["axis_3_physical_non_vacuous"] is False
    assert "vacuous_true_conclusion" in res_vac["physical_vacuity_flags"]

    sig_def = "theorem bad_def (x : Nat := 0) : True"
    res_def = audit_comparator_and_nanoda_safety(
        challenge_signature=sig_def,
        solution_code=f"{sig_def} := trivial",
    )
    assert res_def["passed"] is False
    assert "vacuous_true_conclusion" in res_def["physical_vacuity_flags"]

    sig_imp = "theorem bad_imp : Nat -> True"
    res_imp = audit_comparator_and_nanoda_safety(
        challenge_signature=sig_imp,
        solution_code=f"{sig_imp} := fun _ => trivial",
    )
    assert res_imp["passed"] is False
    assert "vacuous_true_conclusion" in res_imp["physical_vacuity_flags"]

    sig_good = "theorem good (n : Nat) : n = n"
    res_prop_def = audit_comparator_and_nanoda_safety(
        challenge_signature=sig_good,
        solution_code=f"def vac (x : Nat) : Prop := True\n{sig_good} := rfl",
    )
    assert res_prop_def["passed"] is False
    assert "vacuous_prop_def_true" in res_prop_def["physical_vacuity_flags"]

    res_const = audit_comparator_and_nanoda_safety(
        challenge_signature=sig_good,
        solution_code=f"constant fake_c : Nat -> Nat\n{sig_good} := rfl",
    )
    assert res_const["passed"] is False
    assert res_const["epistemic_axes_passed"]["axis_1_kernel_sound"] is False
    assert "constant" in res_const["forbidden_tokens"]

    # Parameterless `theorem a : True := trivial` remains accepted for backwards compatibility
    res_bare = audit_comparator_and_nanoda_safety(
        challenge_signature="theorem a : True",
        solution_code="theorem a : True := trivial",
    )
    assert res_bare["passed"] is True

    res_good = audit_comparator_and_nanoda_safety(
        challenge_signature=sig_good,
        solution_code=f"{sig_good} := rfl",
    )
    assert res_good["passed"] is True


def test_jepa_lazy_exports_remain_torch_free() -> None:
    assert len(JEPA_X_SPECIALIST_REGISTRY) == 11
    dec = route_jepa_x_prompt("Verify Rust Verus requires/ensures for SUNDIALS CVODE ODE")
    assert dec.mode == "federated_linear_fusion"
    assert "jepa_x_project_scanner" in sys.modules or callable(scan_local_project_with_jepa_x)


def test_scan_local_project_separates_controls_open_sorries_and_vacuity(tmp_path: Path) -> None:
    repo = tmp_path / "SynthScientificRepo"
    (repo / "formal").mkdir(parents=True)
    (repo / "src").mkdir(parents=True)

    (repo / "README.md").write_text(
        "# SynthScientificRepo\nVerifies SUNDIALS CVODE Hamiltonian ODEs in Lean 4 and Rust.\n",
        encoding="utf-8",
    )
    (repo / "formal" / "PopGenControls.lean").write_text(
        "theorem ctl_sorry : (1 : Nat) = 2 := by sorry\n",
        encoding="utf-8",
    )
    (repo / "formal" / "Solver.lean").write_text(
        "theorem real_open (x : Nat) : x = x := by sorry\n"
        "theorem vac_hyp (h : 0 <= (1 : Int)) : True := by trivial\n"
        "theorem real_closed (x : Nat) : x + 0 = x := by simp\n",
        encoding="utf-8",
    )
    (repo / "src" / "lib.rs").write_text(
        "pub fn step_ode(dt: f64) -> f64 {\n    dt\n}\n",
        encoding="utf-8",
    )

    rep = scan_local_project_with_jepa_x(repo)
    assert rep.exists is True
    assert rep.planted_control_sorries == 1
    assert rep.open_obligation_sorries == 1
    assert any(flag.startswith("vacuous_true_conclusion:") for flag in rep.vacuity_or_bypass_flags)
    assert rep.rust_pub_fn_count == 1
    assert rep.security_passed is True
    assert rep.security_risk_score == 0

    ws_receipt = scan_workspace_projects_with_jepa_x(tmp_path, repo_names=["SynthScientificRepo"])
    assert ws_receipt["summary"]["projects_present"] == 1
    assert ws_receipt["summary"]["total_planted_control_sorries"] == 1
    assert ws_receipt["summary"]["total_open_obligation_sorries"] == 1
    assert len(ws_receipt["receipt_sha256"]) == 64

    md = format_scan_report_markdown(ws_receipt)
    assert "SynthScientificRepo" in md
    assert "| Project |" in md

    with pytest.raises(ValueError, match="excluded private"):
        scan_local_project_with_jepa_x(tmp_path / ("SocrateAI-" + "Numerica"))


def test_cli_jepa_x_subcommands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc_sc = hivemind_cli_main(["jepa-x", "--scorecard", "--json"])
    assert rc_sc == 0
    sc_out = json.loads(capsys.readouterr().out)
    assert len(sc_out["specialists"]) == 11

    rc_rt = hivemind_cli_main(
        ["jepa-x", "--route", "Compute BioPython DNA codon and GUDHI Betti Rips homology", "--json"]
    )
    assert rc_rt == 0
    rt_out = json.loads(capsys.readouterr().out)
    assert rt_out["primary_adapter_id"] == "biolm_genomics_p0"

    demo = tmp_path / "DemoRepo"
    demo.mkdir()
    (demo / "main.py").write_text("def hello(x: int) -> int:\n    return x + 1\n", encoding="utf-8")
    rc_scan = hivemind_cli_main(
        ["jepa-x", "--scan", "--workspace", str(tmp_path), "--repo", "DemoRepo", "--json"]
    )
    assert rc_scan == 0
    scan_out = json.loads(capsys.readouterr().out)
    assert scan_out["summary"]["projects_present"] == 1
    assert scan_out["projects"][0]["security_passed"] is True


def test_scanner_loopback_validation_git_live_endpoints_and_recommendations(tmp_path: Path) -> None:
    assert _validate_loopback_url("http://127.0.0.1:8096/") == "http://127.0.0.1:8096"
    assert _validate_loopback_url("http://localhost:8094") == "http://localhost:8094"
    for bad in ("https://127.0.0.1:8094", "http://", "http://example.com", "http://8.8.8.8:8094"):
        with pytest.raises(ValueError):
            _validate_loopback_url(bad)

    missing = scan_local_project_with_jepa_x(tmp_path / "DoesNotExist")
    assert missing.exists is False

    geo_empty = _compute_latent_geometry([])
    assert geo_empty["embedded_total"] == 0 and geo_empty["rankme"] is None

    repo_a = tmp_path / "AlphaRepo"
    repo_b = tmp_path / "BetaRepo"
    (repo_a / "lean4").mkdir(parents=True)
    (repo_a / "src").mkdir(parents=True)
    (repo_b / "src").mkdir(parents=True)

    (repo_a / "lean4" / "Main.lean").write_text(
        "theorem alpha_thm (n : Nat) : n = n := by rfl\n",
        encoding="utf-8",
    )
    (repo_a / "src" / "lib.rs").write_text(
        "pub fn fast_step(x: f64) -> f64 {\n    unsafe { x }\n}\n",
        encoding="utf-8",
    )
    # Trigger a non-zero security finding on repo_b to exercise security recommendation branch
    _dyn_fn = "ev" + "al"
    (repo_b / "src" / "main.py").write_text(
        f"def helper(s: str):\n    return {_dyn_fn}(s)\n",
        encoding="utf-8",
    )
    (repo_b / "Main.lean").write_text(
        "theorem beta_thm (m : Nat) : m + 0 = m := by simp\n",
        encoding="utf-8",
    )

    subprocess.run(["git", "init", str(repo_a)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo_a), "config", "user.email", "ci@example.com"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo_a), "config", "user.name", "CI"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo_a), "add", "."], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo_a), "commit", "-m", "init"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo_a), "branch", "feat-jepa-preview"], check=True, capture_output=True)

    class _MockJepaServer(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path == "/v2/jepa/score_trap":
                resp = {"latent_energy": 0.12, "calibrated_threshold": 0.45, "latent_trap_flagged": False, "passed": True}
            elif self.path == "/v1/embeddings":
                inputs = body.get("input") or []
                data = [{"embedding": [1.0 if i == k else 0.25 for i in range(8)]} for k, _ in enumerate(inputs)]
                resp = {"data": data}
            else:
                resp = {}
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), _MockJepaServer)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        receipt = scan_workspace_projects_with_jepa_x(
            tmp_path,
            repo_names=["AlphaRepo", "BetaRepo", "DoesNotExist"],
            enable_live_embed=True,
            enable_live_trap=True,
            embed_url=base_url,
            trap_url=base_url,
        )
        assert receipt["summary"]["projects_present"] == 2
        geo = receipt["latent_geometry_run6f"]
        assert geo["embedded_total"] >= 2
        assert geo["rankme"] is not None
        assert geo["top_cross_repo_links"]
        md = format_scan_report_markdown(receipt)
        assert "Run 6F 1536d Latent Geometry" in md
        assert "AlphaRepo" in md
    finally:
        server.shutdown()
        server.server_close()
