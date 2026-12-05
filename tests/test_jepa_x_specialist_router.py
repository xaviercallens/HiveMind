#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unit tests for the modular ker(V_0) JEPA-X Specialist Router (Lesson I4 + Theorem T23)."""

from __future__ import annotations

from hivemind.jepa.jepa_x_specialist_router import (
    JEPA_X_SPECIALIST_REGISTRY,
    resolve_jepa_x_inference_route,
    route_jepa_x_prompt,
    summarize_registry_scorecard,
)


def test_registry_invariants_and_zero_prose_forgetting() -> None:
    assert len(JEPA_X_SPECIALIST_REGISTRY) == 8
    for aid, spec in JEPA_X_SPECIALIST_REGISTRY.items():
        assert spec.adapter_id == aid
        assert 0.0 < spec.score_out_of_100 <= 100.0
        assert abs(spec.wiki_prose_delta) < 0.005, f"Prose drift exceeded threshold for {aid}"
        assert spec.max_p0_annihilation < 1e-5, f"P0 annihilation violated for {aid}"
        assert spec.local_projects
    rows = summarize_registry_scorecard()
    assert len(rows) == 8


def test_lesson_i4_security_reviewer_vs_asan_patcher_separation() -> None:
    review = route_jepa_x_prompt(
        "Perform a CVE security review and CWE vulnerability audit on this xPersonaShield handler."
    )
    assert review.mode == "single_specialist"
    assert review.primary_adapter_id == "seclm_reviewer_p0"

    patch = route_jepa_x_prompt(
        "Patch C function to fix CWE-787 buffer overflow and CWE-416 use-after-free under gcc -fsanitize=address ASan/UBSan."
    )
    assert patch.mode == "single_specialist"
    assert patch.primary_adapter_id == "seclm_asan_patcher_p0"


def test_single_domain_routing_across_all_jepa_x_specialists() -> None:
    assert route_jepa_x_prompt("Prove this Lean 4 Mathlib theorem := by omega").primary_adapter_id == "lean4_prover_p0"
    assert route_jepa_x_prompt("Score epistemic trap and premise retrieval under alpha-renaming").primary_adapter_id == "lean4_trap_scorer_p0"
    assert route_jepa_x_prompt("Verify Rust function with Verus requires/ensures/decreases for u64").primary_adapter_id == "rust_verus_p0"
    assert route_jepa_x_prompt("Compute DNA codon ORF translation and GUDHI Betti Rips topology").primary_adapter_id == "biolm_genomics_p0"
    assert route_jepa_x_prompt("Integrate Hamiltonian Kepler ODE via symplectic Verlet and SUNDIALS CVODE").primary_adapter_id == "physlm_sundials_p0"
    assert route_jepa_x_prompt("Build Qiskit QuantumCircuit for Grover and Stim stabilizer syndrome").primary_adapter_id == "quantum_p0"


def test_theorem_t23_cross_domain_federated_linear_fusion() -> None:
    dec = route_jepa_x_prompt(
        "Verify a Rust Verus requires/ensures solver for a SUNDIALS CVODE symplectic Hamiltonian ODE."
    )
    assert dec.mode == "federated_linear_fusion"
    assert set(dec.adapter_weights.keys()) == {"rust_verus_p0", "physlm_sundials_p0"}
    assert abs(sum(dec.adapter_weights.values()) - 1.0) < 1e-3


def test_fallback_swarm_and_edge_15b_override() -> None:
    dec = route_jepa_x_prompt("Summarize today's meeting notes in French.", prefer_edge_15b=True)
    assert dec.mode == "fallback_swarm"
    assert dec.primary_adapter_id == "jepa_x_6way_swarm_fused_p0"
    assert dec.recommended_scale == "1.5b"


def test_inference_route_resolution_and_server_endpoints() -> None:
    from fastapi.testclient import TestClient
    from hivemind.jepa.jepa_leanlm_server import IndexedLean4Theorem, JepaLeanLMEngine, create_jepa_leanlm_fastapi_app

    exp = resolve_jepa_x_inference_route("hivemind/jepa-physlm-v2", "anything")
    assert exp["adapter_id"] == "physlm_sundials_p0"
    assert exp["ollama_tag"] == "hivemind-jepa-physlm:v2"

    swarm = resolve_jepa_x_inference_route(
        "hivemind/jepa-x-swarm-v2",
        "Build a Qiskit QuantumCircuit Grover search and Stim stabilizer syndrome",
    )
    assert swarm["adapter_id"] == "quantum_p0"
    assert swarm["ollama_tag"] == "hivemind-jepa-quantumlm:v2"

    thms = [
        IndexedLean4Theorem(
            item_id="t1",
            source="builtin",
            file_path="Test.lean",
            theorem_signature="theorem t1 (n : Nat) : n = n",
            proof_term=":= by rfl",
            identifiers=frozenset({"Nat", "t1"}),
        )
    ]
    app = create_jepa_leanlm_fastapi_app(
        JepaLeanLMEngine(indexed_theorems=thms, v2_bank_path=None)
    )
    client = TestClient(app)

    r_models = client.get("/v1/models")
    assert r_models.status_code == 200
    ids = {m["id"] for m in r_models.json()["data"]}
    assert {
        "hivemind/jepa-x-swarm-v2",
        "hivemind/jepa-physlm-v2",
        "hivemind/jepa-rustlm-v2",
        "hivemind/jepa-seclm-v2",
        "hivemind/jepa-biolm-v2",
        "hivemind/jepa-quantumlm-v2",
    } <= ids

    r_jx = client.get("/v2/jepa-x/models")
    assert r_jx.status_code == 200 and len(r_jx.json()["specialists"]) == 8

    r_rt = client.post("/v2/jepa-x/route", json={"prompt": "Integrate Kepler ODE with DOP853"})
    assert r_rt.status_code == 200 and r_rt.json()["adapter_id"] == "physlm_sundials_p0"

    r_chat = client.post(
        "/v1/chat/completions",
        json={
            "model": "hivemind/jepa-rustlm-v2",
            "messages": [{"role": "user", "content": "Verify max3 in Verus"}],
            "use_ollama": False,
        },
    )
    assert r_chat.status_code == 200
    body = r_chat.json()
    assert body["jepa_x_routing"]["adapter_id"] == "rust_verus_p0"
