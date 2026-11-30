# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Tests for the torch-free pure-NumPy JEPA-LeanLM & J4 Cloud Run OpenRouter runtime."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import hivemind.jepa as jepa_pkg
from hivemind.jepa.jepa_leanlm_lite import (
    JEPA_LEANLM_LITE_SCHEMA,
    SEMANTIC_ROUTING_RECEIPT_OBJECT,
    LiteIndexedLean4Theorem,
    LiteJepaLeanLMEngine,
    LiteJepaSemanticRouter,
    compute_payload_sha256_lite,
    iter_lean_declarations_lite,
    jepa_leanlm_bee_descriptor_lite,
    load_builtin_hivemind_lean4_theorems_lite,
    verify_lite_routing_receipt,
)
from hivemind.router.accounts import RouterStore
from hivemind.router.gateway import create_router_app

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_lite_theorem_loader_extracts_builtin_hivemind_spec(tmp_path: Path) -> None:
    rows = load_builtin_hivemind_lean4_theorems_lite(max_theorems=200)
    assert len(rows) >= 50
    assert all(r["source"] == "hivemind_spec_lean4" for r in rows)
    assert all(r["proof_term"].startswith(":=") for r in rows)

    with pytest.raises(ValueError, match="max_theorems"):
        load_builtin_hivemind_lean4_theorems_lite(max_theorems=0)
    with pytest.raises(ValueError, match="max_theorems"):
        load_builtin_hivemind_lean4_theorems_lite(max_theorems=True)

    assert load_builtin_hivemind_lean4_theorems_lite(spec_path=tmp_path / "missing.lean") == []
    assert iter_lean_declarations_lite("-- no theorems here") == []

    edge_spec = tmp_path / "Edge.lean"
    edge_spec.write_text(
        (
            "theorem no_assign (n : Nat) : n = n\n"
            "theorem too_short (n : Nat) : n = n := a\n"
            "theorem bad_sorry (n : Nat) : n = n := by sorry\n"
            "theorem valid_one (n : Nat) : n = n := rfl\n"
            "theorem valid_one (n : Nat) : n = n := rfl\n"
            "def helper (x : Nat) : Nat := x\n"
            "lemma valid_two (n : Nat) : n + 0 = n := by omega\n"
        ),
        encoding="utf-8",
    )
    edge_rows = load_builtin_hivemind_lean4_theorems_lite(spec_path=edge_spec, max_theorems=1)
    assert len(edge_rows) == 1
    assert "valid_one" in edge_rows[0]["theorem_signature"]
    edge_rows_all = load_builtin_hivemind_lean4_theorems_lite(spec_path=edge_spec, max_theorems=10)
    assert len(edge_rows_all) == 2


def test_lite_semantic_router_accuracy_ood_and_receipt_verification() -> None:
    router = LiteJepaSemanticRouter()
    health = router.health_summary()
    assert health["runtime_backend"] == "numpy_lite"
    assert health["num_alveoles"] == 8
    assert health["is_frozen_cpu"] is True

    secret = "PRIVATE_USER_TOKEN_9981"
    dec_lean = router.route(f"Prove Lean 4 theorem with Mathlib omega without sorry ({secret})")
    d = dec_lean.to_dict()
    assert d["selected_alveole"] == "formal_lean4"
    assert d["openrouter_tier"] == "bee-lean-prover"
    assert d["receipt_verified"] is True
    assert d["runtime_backend"] == "numpy_lite"
    assert secret not in json.dumps(d)

    dec_phys = router.route("Simulate stiff Navier-Stokes vorticity and Hamiltonian Kepler geodesics with SUNDIALS")
    assert dec_phys.selected_alveole == "physics_sim"
    assert dec_phys.openrouter_tier == "bee-rusty-sundials"

    dec_rust = router.route("Implement safe Rust Cargo crate with tokio async and borrow checker lifetimes")
    assert dec_rust.selected_alveole == "systems_rust"
    assert dec_rust.openrouter_tier == "coder"

    dec_py = router.route("Write FastAPI Python endpoint with pydantic asyncio and pytest unit tests")
    assert dec_py.selected_alveole == "code_python"

    # Zero-norm / punctuation-only prompt triggers OOD fallback cleanly
    dec_ood = router.route("!!! ??? ...")
    assert dec_ood.fallback_triggered is True
    assert dec_ood.selected_alveole == "general_chat"
    assert "zero_input_norm" in dec_ood.receipt.fallback_reasons
    assert verify_lite_routing_receipt(dec_ood.receipt) is True

    # Invalid constructor & route inputs fail closed
    with pytest.raises(ValueError, match="feature_dim"):
        LiteJepaSemanticRouter(feature_dim=4)
    with pytest.raises(ValueError, match="seed_pairs"):
        LiteJepaSemanticRouter(seed_pairs=[("hello", "nonexistent_alveole")])
    with pytest.raises(ValueError, match="non-empty"):
        router.route("   ")

    # Receipt tamper detection
    tampered = dec_lean.receipt.to_dict()
    tampered["selected_alveole"] = "bio_med"
    assert verify_lite_routing_receipt(tampered) is False
    assert verify_lite_routing_receipt({"object": "wrong"}) is False
    assert verify_lite_routing_receipt({"object": SEMANTIC_ROUTING_RECEIPT_OBJECT, "schema": "wrong"}) is False
    assert verify_lite_routing_receipt(
        {"object": SEMANTIC_ROUTING_RECEIPT_OBJECT, "schema": JEPA_LEANLM_LITE_SCHEMA, "receipt_sha256": "bad"}
    ) is False
    bad_weights_core: dict[str, Any] = {
        "object": SEMANTIC_ROUTING_RECEIPT_OBJECT,
        "schema": JEPA_LEANLM_LITE_SCHEMA,
        "routing_weights": {},
    }
    bad_weights_core["receipt_sha256"] = compute_payload_sha256_lite(bad_weights_core)
    assert verify_lite_routing_receipt(bad_weights_core) is False
    bad_sum_core: dict[str, Any] = {
        "object": SEMANTIC_ROUTING_RECEIPT_OBJECT,
        "schema": JEPA_LEANLM_LITE_SCHEMA,
        "routing_weights": {"formal_lean4": -0.5, "general_chat": 1.5},
    }
    bad_sum_core["receipt_sha256"] = compute_payload_sha256_lite(bad_sum_core)
    assert verify_lite_routing_receipt(bad_sum_core) is False


def test_lite_engine_retrieve_prove_surprise_and_empty_bank() -> None:
    engine = LiteJepaLeanLMEngine()
    assert len(engine.theorems) >= 50
    counts = engine.counts_by_source()
    assert counts["hivemind_spec_lean4"] == len(engine.theorems)

    ret = engine.retrieve("nf4_double_quant_compression_bound", top_k=3)
    assert ret["runtime_backend"] == "numpy_lite"
    assert len(ret["hits"]) == 3
    assert "nf4" in ret["hits"][0]["theorem_signature"].lower()

    filtered = engine.retrieve("nf4", top_k=3, domain_filter="nonexistent_domain")
    assert filtered["hits"] == []

    # Natural language prove adopts top-1 retrieved theorem
    prv_nl = engine.prove_and_verify("nf4 double quant compression bound", top_k=2, use_ollama=True)
    assert prv_nl["runtime_backend"] == "numpy_lite"
    assert prv_nl["ollama_used"] is False
    assert prv_nl["triaxial_epistemic_audit"]["passed"] is True
    assert prv_nl["receipt_sha256"] == compute_payload_sha256_lite(prv_nl)
    assert prv_nl["jepa_latent_surprise"] >= 0.0

    # Explicit signature prove
    sig = ret["hits"][0]["theorem_signature"]
    prv_sig = engine.prove_and_verify(f"{sig} := by sorry", top_k=2)
    assert prv_sig["triaxial_epistemic_audit"]["passed"] is True

    # Novel signature without high overlap falls through to synthesized branch
    prv_new = engine.prove_and_verify("theorem brand_new_goal_xyz : True", top_k=2)
    assert prv_new["target_signature"] == "theorem brand_new_goal_xyz : True"

    # Empty theorem bank works without crashing
    empty_engine = LiteJepaLeanLMEngine(indexed_theorems=[])
    assert empty_engine.counts_by_source() == {}
    empty_prv = empty_engine.prove_and_verify("prove something abstract")
    assert empty_prv["target_signature"] == "theorem jepa_synthesized_goal : True"
    assert empty_prv["triaxial_epistemic_audit"]["passed"] is True

    # Custom theorem without := prefix on proof_term
    custom = LiteJepaLeanLMEngine(
        indexed_theorems=[
            LiteIndexedLean4Theorem(
                item_id="t1",
                source="custom",
                file_path="custom.lean",
                theorem_signature="theorem id_nat (n : Nat) : n = n",
                proof_term="by rfl",
                identifiers=frozenset({"id_nat", "nat"}),
            )
        ]
    )
    custom_prv = custom.prove_and_verify("theorem id_nat (n : Nat) : n = n")
    assert ":= by rfl" in custom_prv["full_lean4_module"]

    desc = jepa_leanlm_bee_descriptor_lite(
        total_indexed_theorems=len(engine.theorems),
        counts_by_source=counts,
        live_on_swarm=False,
        semantic_router_health=engine.semantic_router.health_summary(),
    )
    assert desc["runtime_backend"] == "numpy_lite"
    assert desc["total_indexed_theorems"] == len(engine.theorems)


def test_jepa_package_lazy_exports_and_dir() -> None:
    assert "LiteJepaLeanLMEngine" in dir(jepa_pkg)
    assert jepa_pkg.LiteJepaSemanticRouter is LiteJepaSemanticRouter
    with pytest.raises(AttributeError, match="no attribute"):
        _ = jepa_pkg.does_not_exist_symbol_xyz  # type: ignore[attr-defined]


def test_cloud_run_openrouter_all_jepa_routes_without_torch_subprocess() -> None:
    """Simulate the 1 GiB Cloud Run container where PyTorch is NOT installed."""
    script = """
import sys
sys.modules["torch"] = None
sys.modules["torch.nn"] = None
sys.modules["torch.nn.functional"] = None

from fastapi.testclient import TestClient
from hivemind.router.accounts import RouterStore
from hivemind.router.gateway import create_router_app
from hivemind.router.usage_capture import classify_prompt_with_jepa_router

store = RouterStore(":memory:", b"0123456789abcdef0123456789abcdef")
app = create_router_app(store)
client = TestClient(app)

desc = client.get("/v1/hivemind/bees/jepa-leanlm")
assert desc.status_code == 200, desc.text
d = desc.json()
assert d["runtime_backend"] == "numpy_lite"
assert d["total_indexed_theorems"] >= 50
assert d["semantic_router"]["runtime_backend"] == "numpy_lite"

ret = client.post("/v1/hivemind/bees/jepa-leanlm/retrieve", json={"query": "nf4_double_quant", "top_k": 3})
assert ret.status_code == 200, ret.text
assert ret.json()["runtime_backend"] == "numpy_lite"
assert len(ret.json()["hits"]) == 3

prv = client.post("/v1/hivemind/bees/jepa-leanlm/prove", json={"prompt": "nf4_double_quant", "top_k": 2})
assert prv.status_code == 200, prv.text
assert prv.json()["triaxial_epistemic_audit"]["passed"] is True
assert prv.json()["runtime_backend"] == "numpy_lite"

aud = client.post(
    "/v1/hivemind/bees/jepa-leanlm/audit",
    json={"challenge_signature": "theorem a : True", "solution_code": "theorem a : True := trivial"},
)
assert aud.status_code == 200, aud.text
assert aud.json()["passed"] is True

rt = client.post("/v1/hivemind/jepa/route", json={"prompt": "Prove Lean 4 theorem with Mathlib omega without sorry"})
assert rt.status_code == 200, rt.text
rj = rt.json()
assert rj["selected_alveole"] == "formal_lean4"
assert rj["openrouter_tier"] == "bee-lean-prover"
assert rj["receipt_verified"] is True
assert rj["runtime_backend"] == "numpy_lite"

uc = classify_prompt_with_jepa_router([{"role": "user", "content": "Prove Lean 4 theorem using omega"}])
assert uc["effective_preferred_tier"] == "bee-lean-prover"
print("TORCH_FREE_CLOUD_RUN_OK")
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "TORCH_FREE_CLOUD_RUN_OK" in proc.stdout


def test_deploy_sh_and_dockerfile_bundle_hivemind_spec_and_pass_dry_run() -> None:
    deploy_sh = REPO_ROOT / "deploy" / "gcp_openrouter" / "deploy.sh"
    dockerfile = REPO_ROOT / "deploy" / "gcp_openrouter" / "Dockerfile"
    assert "HiveMindSpec.lean" in deploy_sh.read_text(encoding="utf-8")
    assert "COPY lean4 /app/lean4" in dockerfile.read_text(encoding="utf-8")

    proc = subprocess.run(
        ["bash", str(deploy_sh), "--dry-run"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "HIVEMIND_CLOUD_RUN_DEPLOY_DRY_RUN=1" in proc.stdout
    assert "gcloud_invoked=0" in proc.stdout

    # Gateway also mounts cleanly with LiteJepaLeanLMEngine explicitly injected
    store = RouterStore(":memory:", b"0123456789abcdef0123456789abcdef")
    lite_engine = LiteJepaLeanLMEngine()
    app = create_router_app(store, jepa_leanlm_engine=lite_engine)
    client = TestClient(app)
    resp = client.get("/v1/hivemind/bees/jepa-leanlm")
    assert resp.status_code == 200
    assert resp.json()["runtime_backend"] == "numpy_lite"
    assert resp.json()["total_indexed_theorems"] == len(lite_engine.theorems)
