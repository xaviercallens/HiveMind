# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Deterministic CPU integration tests for JEPA-LeanLM + Paper v4.4.0 J1-J4 + Reine-Cortex Governors in HiveMind."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from hivemind.cli.main import main as hivemind_cli_main
from hivemind.jepa import (
    JepaAlveoleIntegrationRouter,
    JepaLeanLMClient,
    JepaLeanLMClientConfig,
    JepaLeanLMEngine,
    audit_comparator_and_nanoda_safety,
    configure_disk2_cache_offload,
    create_jepa_leanlm_fastapi_app,
    evaluate_jepa_leanlm_governor_promotion,
    harvest_user_and_frontier_lean4_index,
    jepa_leanlm_bee_descriptor,
    load_builtin_hivemind_lean4_theorems,
    validate_loopback_http_url,
    verify_jepa_leanlm_integration_receipt,
    verify_routing_receipt_provenance,
)
from hivemind.jepa.jepa_leanlm_server import IndexedLean4Theorem
from hivemind.router import hivemind_producer_agent
from hivemind.router.accounts import RouterStore
from hivemind.router.catalog import (
    PREWIRED_PARTNER_MODELS,
    catalog_payload,
    normalize_model_alias,
    resolve_producer_quorum_moe_state,
    tier_by_id,
)
from hivemind.router.gateway import create_router_app
from hivemind.router.usage_capture import (
    classify_prompt_intent_and_language,
    classify_prompt_with_jepa_router,
    compute_nocturnal_moe_workunit_weights,
)

TEST_SECRET = b"jepa-leanlm-integration-secret-32b!!"


def _synthetic_theorems() -> list[IndexedLean4Theorem]:
    rows = [
        (
            "thm_tadpole",
            "user_string_vacua_dualscale",
            "DualScaleFoundation/Tadpole.lean",
            "theorem tadpole_conservation (flux n : Nat) (h : flux + n = 24) : n <= 24",
            ":= by omega",
        ),
        (
            "thm_sylvester",
            "user_k3_darkmatter_swampland",
            "Agora/Swampland/LVS_Stability.lean",
            "theorem positive_diagonal_of_sylvester (a b c : Int) (ha : a > 0) (hc : c > 0) : a + c > 0",
            ":= by omega",
        ),
        (
            "thm_dyadic",
            "user_navierstokes_mechanica",
            "MechanicaFluidorum/DyadicShells.lean",
            "theorem dyadic_shell_flux_telescope (f0 f1 f2 : Int) : (f0 - f1) + (f1 - f2) = f0 - f2",
            ":= by omega",
        ),
        (
            "thm_flt_ref",
            "anthropics_flt",
            "anthropics-flt/P2M/Sol/S_Weierstrass.lean",
            "theorem flt_torsion_refl (x : Nat) : x = x",
            ":= rfl",
        ),
    ]
    return [
        IndexedLean4Theorem(
            item_id=item_id,
            source=src,
            file_path=fpath,
            theorem_signature=sig,
            proof_term=prf,
            identifiers=frozenset(w.lower() for w in f"{sig} {prf} {fpath}".replace("(", " ").replace(")", " ").split() if len(w) >= 2),
        )
        for item_id, src, fpath, sig, prf in rows
    ]


def _build_fast_test_engine(tmp_path: Path) -> JepaLeanLMEngine:
    return JepaLeanLMEngine(
        indexed_theorems=_synthetic_theorems(),
        checkpoint_path=tmp_path / "missing_ckpt.pt",
        d_model=32,
        n_heads=4,
        n_layers=1,
        lora_rank=4,
        prefer_cuda=False,
    )


def test_builtin_hivemind_spec_theorems_and_cache_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    builtin = load_builtin_hivemind_lean4_theorems(max_theorems=20)
    assert len(builtin) >= 5
    assert all(row["source"] == "hivemind_spec_lean4" for row in builtin)
    assert all("sorry" not in row["proof_term"] for row in builtin)

    with pytest.raises(ValueError, match="max_theorems"):
        load_builtin_hivemind_lean4_theorems(max_theorems=0)
    assert load_builtin_hivemind_lean4_theorems(spec_path=tmp_path / "does_not_exist.lean") == []

    fallback_dir = tmp_path / "env_cache_root"
    monkeypatch.setenv("HIVEMIND_JEPA_LEANLM_CACHE_DIR", str(fallback_dir))
    cfg = configure_disk2_cache_offload(tmp_path / "unused_default", apply_to_os_environ=False)
    assert cfg.disk2_cache_root == fallback_dir
    assert cfg.lake_cache_dir.is_dir()

    indexed = harvest_user_and_frontier_lean4_index(
        research_roots={},
        lean_sources_root=tmp_path / "no_disk2",
        output_dir=tmp_path / "out_idx",
        max_per_user_repo=4,
        max_per_frontier_repo=0,
        include_builtin_hivemind_spec=True,
        max_builtin_hivemind_spec=10,
    )
    assert len(indexed) >= 5
    assert all(t.source == "hivemind_spec_lean4" for t in indexed)


def test_triaxial_epistemic_audit_rejects_all_three_trap_axes() -> None:
    sig = "theorem ns_energy_bound (u : Nat) : u = u"

    ok = audit_comparator_and_nanoda_safety(
        challenge_signature=sig,
        solution_code=f"import Mathlib\n\n{sig} := rfl\n",
    )
    assert ok["passed"] is True
    assert ok["epistemic_axes_passed"] == {
        "axis_1_kernel_sound": True,
        "axis_2_semantic_preserved": True,
        "axis_3_physical_non_vacuous": True,
    }

    # Axis 1: kernel bypasses + custom axiom
    for bad in ("sorry", "admit", "native_decide", "unsafe def f := 0", "axiom fake_ax : False"):
        res = audit_comparator_and_nanoda_safety(
            challenge_signature=sig,
            solution_code=f"{sig} := by {bad}\n{bad}\n",
        )
        assert res["passed"] is False
        assert res["epistemic_axes_passed"]["axis_1_kernel_sound"] is False

    # Axis 1b: non-standard axiom reported
    bad_ax = audit_comparator_and_nanoda_safety(
        challenge_signature=sig,
        solution_code=f"{sig} := rfl",
        reported_axioms=("propext", "Lean.ofReduceBool"),
    )
    assert bad_ax["passed"] is False
    assert "Lean.ofReduceBool" in bad_ax["disallowed_axioms"]

    # Axis 2: Type-I Semantic Drift
    drift = audit_comparator_and_nanoda_safety(
        challenge_signature=sig,
        solution_code=f"{sig} := by\n  -- [REJECT_SEMANTIC_DRIFT] PhysicalFields_Postulated\n  rfl",
    )
    assert drift["passed"] is False
    assert drift["epistemic_axes_passed"]["axis_2_semantic_preserved"] is False
    assert drift["semantic_drift_flags"]

    # Axis 3: Type-II Physical Vacuity
    vacuity = audit_comparator_and_nanoda_safety(
        challenge_signature=sig,
        solution_code=f"{sig} := by\n  -- [REJECT_PHYSICAL_VACUITY] sub_nanometer_cutoff_0_1nm\n  rfl",
    )
    assert vacuity["passed"] is False
    assert vacuity["epistemic_axes_passed"]["axis_3_physical_non_vacuous"] is False
    assert vacuity["physical_vacuity_flags"]


def test_jepa_leanlm_server_skill_compatibility_ssrf_guard_and_j4_route(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="non-loopback"):
        JepaLeanLMEngine(
            indexed_theorems=_synthetic_theorems(),
            checkpoint_path=tmp_path / "none.pt",
            d_model=32,
            n_heads=4,
            n_layers=1,
            lora_rank=4,
            ollama_url="http://192.168.1.99:11434",
        )

    engine = _build_fast_test_engine(tmp_path)
    app = create_jepa_leanlm_fastapi_app(engine)
    client = TestClient(app)

    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert health["bank_isotropy"]["rankme"] > 1.0
    assert health["semantic_router"]["num_alveoles"] == 8

    models = [m["id"] for m in client.get("/v1/models").json()["data"]]
    assert "hivemind/jepa-leanlm" in models
    assert "jepa-leanlm:latest" in models

    tags = client.get("/api/tags").json()
    assert tags["models"][0]["name"] == "jepa-leanlm:latest"

    # SKILL.md uses `target_signature` in /v1/jepa/prove — must succeed without HTTP 422
    prove_res = client.post(
        "/v1/jepa/prove",
        json={
            "target_signature": "theorem tadpole_conservation (flux n : Nat) (h : flux + n = 24) : n <= 24",
            "domain_filter": "user_string_vacua_dualscale",
            "top_k": 2,
            "use_ollama": False,
        },
    )
    assert prove_res.status_code == 200
    body = prove_res.json()
    assert body["triaxial_epistemic_audit"]["passed"] is True
    assert body["jepa_latent_surprise"] >= 0.0

    # Empty prove payload must fail validation (HTTP 422)
    bad_prove = client.post("/v1/jepa/prove", json={"prompt": "   "})
    assert bad_prove.status_code == 422

    # J4 Semantic Alveole Route endpoint
    secret_tag = "DO_NOT_ECHO_SECRET_PROMPT_42"
    route_res = client.post(
        "/v1/jepa/route",
        json={"prompt": f"Prove Lean 4 Mathlib theorem with omega tactic ({secret_tag})"},
    )
    assert route_res.status_code == 200
    route_json = route_res.json()
    assert route_json["selected_alveole"] == "formal_lean4"
    assert route_json["openrouter_tier"] == "bee-lean-prover"
    assert route_json["receipt_verified"] is True
    assert secret_tag not in route_res.text

    # Ollama generate compatibility
    gen = client.post(
        "/api/generate",
        json={"model": "jepa-leanlm:latest", "prompt": "theorem flt_torsion_refl (x : Nat) : x = x"},
    ).json()
    assert gen["done"] is True
    assert "flt_torsion_refl" in gen["response"]

    # VRAM release fails gracefully when Ollama port is closed
    engine_closed = JepaLeanLMEngine(
        indexed_theorems=_synthetic_theorems(),
        checkpoint_path=tmp_path / "none.pt",
        d_model=32,
        n_heads=4,
        n_layers=1,
        lora_rank=4,
        ollama_url="http://127.0.0.1:1",
    )
    assert engine_closed.release_ollama_vram(timeout_s=0.2) is False


def test_j4_semantic_router_and_reine_cortex_governor_promotion() -> None:
    router = JepaAlveoleIntegrationRouter()
    health = router.health_summary()
    assert health["is_frozen_cpu"] is True
    assert health["prototype_isotropy"]["passed"] is True

    d_lean = router.route("Prove Lean 4 Mathlib theorem using omega tactic without sorry")
    assert d_lean.selected_alveole == "formal_lean4"
    assert d_lean.openrouter_tier == "bee-lean-prover"
    assert verify_routing_receipt_provenance(d_lean.receipt) is True

    d_phys = router.route("Integrate Navier-Stokes vorticity and symplectic Hamiltonian ODE with SUNDIALS CVODE")
    assert d_phys.selected_alveole == "physics_sim"
    assert d_phys.openrouter_tier == "bee-rusty-sundials"

    d_ood = router.route("zzzzz qqqqq xxxxx")
    assert d_ood.fallback_triggered is True
    assert d_ood.selected_alveole == "general_chat"

    # Latest Reine-Cortex NeuroController Governors: PR #1088 (BIC/MDL) + PR #1110 (JS Trust Region)
    arms = {
        "base": {"arm_kind": "base", "nll_mean_diff": 0.0, "ece_diff": 0.0, "general_drift_ratio": 0.0, "n_sel_tokens": 5080},
        "scalar_1dof": {"arm_kind": "scalar", "nll_mean_diff": -0.0040, "ece_diff": -0.0020, "general_drift_ratio": 0.001, "paired_se": 0.0005, "n_sel_tokens": 5080},
        "jepa_js_rank4": {"arm_kind": "james_stein", "rank_k": 4, "shrinkage_factors": [0.95, 0.90, 0.85, 0.80], "nll_mean_diff": -0.0120, "ece_diff": -0.0080, "general_drift_ratio": 0.002, "paired_se": 0.0006, "n_sel_tokens": 5080},
        "full_dof_overfit": {"arm_kind": "full_dof", "full_dim": 1536, "nll_mean_diff": -0.0122, "ece_diff": -0.0080, "general_drift_ratio": 0.002, "paired_se": 0.0009, "n_sel_tokens": 5080},
    }
    base_nll = {
        "D0_general_prose": 2.400,
        "D1_python_systems_code": 1.800,
        "D2_formal_math_lean4": 2.100,
        "D3_computational_physics": 2.000,
    }
    cand_nll_good = {
        "D0_general_prose": 2.398,
        "D1_python_systems_code": 1.790,
        "D2_formal_math_lean4": 1.980,
        "D3_computational_physics": 1.990,
    }
    promoted = evaluate_jepa_leanlm_governor_promotion(
        arm_selection_metrics=arms,
        base_domain_nll=base_nll,
        candidate_domain_nll=cand_nll_good,
        base_routing_simplex=[0.25, 0.25, 0.25, 0.25],
        candidate_routing_simplex=[0.24, 0.25, 0.27, 0.24],
    )
    assert promoted["promoted"] is True
    assert promoted["selected_arm"] == "jepa_js_rank4"  # BIC rejects noisy full_dof_overfit!
    assert promoted["multi_domain_guard_ok"] is True
    assert promoted["js_within_budget"] is True
    assert promoted["lean4_domain_nll_delta"] < 0.0
    assert verify_jepa_leanlm_integration_receipt(promoted) is True

    # Tampered receipt must fail provenance verification
    tampered = dict(promoted)
    tampered["selected_arm"] = "full_dof_overfit"
    assert verify_jepa_leanlm_integration_receipt(tampered) is False

    # Fail-closed when D0 general prose drifts > +1.0%
    cand_nll_drift = dict(cand_nll_good)
    cand_nll_drift["D0_general_prose"] = 2.460  # +2.5% drift
    rejected_drift = evaluate_jepa_leanlm_governor_promotion(
        arm_selection_metrics=arms,
        base_domain_nll=base_nll,
        candidate_domain_nll=cand_nll_drift,
    )
    assert rejected_drift["promoted"] is False
    assert rejected_drift["multi_domain_guard_ok"] is False
    assert rejected_drift["anse_energy"] >= 1e6
    assert verify_jepa_leanlm_integration_receipt(rejected_drift) is True

    # Fail-closed when JS divergence exceeds trust-region budget
    rejected_js = evaluate_jepa_leanlm_governor_promotion(
        arm_selection_metrics=arms,
        base_domain_nll=base_nll,
        candidate_domain_nll=cand_nll_good,
        base_routing_simplex=[0.25, 0.25, 0.25, 0.25],
        candidate_routing_simplex=[0.90, 0.04, 0.03, 0.03],
        js_budget=0.01,
    )
    assert rejected_js["promoted"] is False
    assert rejected_js["js_within_budget"] is False

    with pytest.raises(ValueError, match="Missing canonical domain"):
        evaluate_jepa_leanlm_governor_promotion(
            arm_selection_metrics=arms,
            base_domain_nll={"D0_general_prose": 2.4},
            candidate_domain_nll=cand_nll_good,
        )


def test_jepa_leanlm_client_loopback_validation_and_option_ab_contracts() -> None:
    assert validate_loopback_http_url("http://127.0.0.1:8094/") == "http://127.0.0.1:8094"
    assert validate_loopback_http_url("http://localhost:11434") == "http://localhost:11434"
    assert validate_loopback_http_url("https://prover.example.org", allow_non_loopback=True) == "https://prover.example.org"

    for bad_url in ("", "ftp://127.0.0.1:8094", "http://10.0.0.5:8094", "http://example.com:8094"):
        with pytest.raises(ValueError):
            validate_loopback_http_url(bad_url)
    with pytest.raises(ValueError, match="https"):
        validate_loopback_http_url("http://example.com:8094", allow_non_loopback=True)

    with pytest.raises(ValueError):
        JepaLeanLMClientConfig(timeout_s=0)
    with pytest.raises(ValueError):
        JepaLeanLMClientConfig(num_gpu=-1)
    with pytest.raises(ValueError):
        JepaLeanLMClientConfig(num_ctx=64)
    with pytest.raises(ValueError):
        JepaLeanLMClientConfig(num_predict=0)
    with pytest.raises(ValueError):
        JepaLeanLMClientConfig(ollama_model="  ")

    seen_requests: list[tuple[str, dict[str, Any] | None]] = []

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        seen_requests.append((str(request.url), body))
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "total_indexed_theorems": 42})
        if request.url.path == "/v1/jepa/retrieve":
            return httpx.Response(200, json={"hits": [{"rank": 1, "item_id": "t1"}]})
        if request.url.path == "/v1/jepa/prove":
            return httpx.Response(200, json={"triaxial_epistemic_audit": {"passed": True}})
        if request.url.path == "/v1/jepa/audit":
            return httpx.Response(200, json={"passed": True})
        if request.url.path == "/api/generate":
            if body and body.get("keep_alive") == 0:
                return httpx.Response(200, json={"done": True})
            assert body is not None
            assert body["raw"] is True
            assert body["options"]["num_gpu"] == 26
            assert body["options"]["num_ctx"] == 2048
            assert body["keep_alive"] == "2m"
            return httpx.Response(200, json={"response": "omega\n```", "done": True})
        return httpx.Response(404)

    client = JepaLeanLMClient(transport=httpx.MockTransport(_mock_handler))
    assert client.health()["status"] == "ok"
    assert client.retrieve("tadpole", top_k=2, domain_filter="user_string_vacua")["hits"][0]["rank"] == 1
    assert client.prove("theorem t : True", domain_filter="hivemind_spec", use_ollama=True)["triaxial_epistemic_audit"]["passed"] is True
    assert client.audit(challenge_signature="theorem t : True", solution_code="theorem t : True := trivial")["passed"] is True

    raw_res = client.complete_tactics_ollama_raw(
        "theorem tadpole_flux_bound_24 (flux n : Nat) (h : flux + n = 24) : flux <= 24",
        premise_context=["theorem tadpole_conservation (flux n : Nat) (h : flux + n = 24) : n <= 24"],
    )
    assert raw_res["raw_mode"] is True
    assert raw_res["raw_tactics"] == "omega"
    assert raw_res["triaxial_epistemic_audit"]["passed"] is True

    rel = client.release_vram()
    assert rel["status"] == "vram_released"
    assert any(u.endswith("/api/generate") and b and b.get("keep_alive") == 0 for u, b in seen_requests)


def test_catalog_usage_capture_producer_preset_and_gateway_integration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Catalog & Partner Model wiring
    for alias in (
        "hivemind/jepa-leanlm",
        "jepa-leanlm",
        "jepa-leanlm:latest",
        "hivemind/jepa-lean4",
        "hivemind/bee-jepa-leanlm",
    ):
        assert normalize_model_alias(alias) == "bee-lean-prover"
        tier = tier_by_id(alias)
        assert tier is not None and tier.tier_id == "bee-lean-prover"

    jepa_partner = next(m for m in PREWIRED_PARTNER_MODELS if m.public_id == "hivemind/jepa-leanlm")
    assert jepa_partner.published is True
    assert jepa_partner.hf_repo == "unsloth/DeepSeek-Prover-V2-7B-GGUF"
    assert "hivemind/jepa-leanlm" in resolve_producer_quorum_moe_state(1)["unlocked_moe_models"]

    # 2. Usage capture smart auto-intent routing for Lean 4
    lean_intent = classify_prompt_intent_and_language(
        [{"role": "user", "content": "Prove this Lean 4 Mathlib theorem with omega tactic and zero sorry."}]
    )
    assert lean_intent.task_domain == "formal_lean4"
    assert lean_intent.preferred_tier == "bee-lean-prover"

    jepa_cls = classify_prompt_with_jepa_router(
        [{"role": "user", "content": "Prove Lean 4 theorem tadpole_conservation without sorry using Mathlib omega"}]
    )
    assert jepa_cls["effective_preferred_tier"] == "bee-lean-prover"
    assert jepa_cls["jepa_decision"]["receipt_verified"] is True

    weights = compute_nocturnal_moe_workunit_weights({"formal_lean4": 9000, "coding_python": 1000})
    assert abs(sum(weights.values()) - 1.0) < 1e-3
    assert weights["hivemind/bee-lean-prover"] > weights["hivemind/coder"]

    # 3. Producer agent `--preset jepa-leanlm` maps cleanly to bee-lean-prover / jepa-leanlm:latest
    posted_heartbeats: list[dict[str, Any]] = []

    def _producer_transport(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/hivemind/catalog":
            return httpx.Response(200, json=catalog_payload())
        if request.url.path == "/v1/hivemind/producer/heartbeat":
            posted_heartbeats.append(json.loads(request.content))
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    monkeypatch.setenv("HIVEMIND_API_KEY", "hm-test-producer-key-1234567890")
    rc_prod = hivemind_producer_agent.main(
        [
            "--gateway",
            "http://127.0.0.1:8000",
            "--endpoint",
            "http://127.0.0.1:11434",
            "--preset",
            "jepa-leanlm",
            "--skip-preflight",
            "--once",
        ],
        transport=httpx.MockTransport(_producer_transport),
    )
    assert rc_prod == 0
    assert len(posted_heartbeats) == 1
    assert len(posted_heartbeats[0]["models"]) == 1
    assert posted_heartbeats[0]["models"][0]["id"] == "bee-lean-prover"
    assert posted_heartbeats[0]["models"][0]["local_name"] == "jepa-leanlm:latest"

    # 4. OpenRouter Gateway end-to-end auto-routing + JEPA-LeanLM endpoints
    class _FakeLeanProducer:
        def handle(self, request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            return httpx.Response(
                200,
                json={
                    "id": "cmpl-jepa-test",
                    "object": "chat.completion",
                    "model": body.get("model", "jepa-leanlm:latest"),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "theorem ok : True := trivial"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18},
                },
            )

    store = RouterStore(":memory:", TEST_SECRET)
    engine = _build_fast_test_engine(tmp_path)
    app = create_router_app(
        store,
        http_client=httpx.Client(transport=httpx.MockTransport(_FakeLeanProducer().handle)),
        allow_private_producers=True,
        starter_grant_hmt=50.0,
        jepa_leanlm_engine=engine,
        jepa_leanlm_allow_ollama=False,
    )
    client = TestClient(app)

    prod = client.post("/v1/hivemind/register", json={"handle": "lean-node", "role": "prosumer"}).json()
    hb = client.post(
        "/v1/hivemind/producer/heartbeat",
        headers={"Authorization": f"Bearer {prod['api_key']}"},
        json={
            "endpoint_url": "https://lean-node.test",
            "models": [
                {"id": "hivemind/coder", "local_name": "qwen2.5-coder:7b"},
                {"id": "hivemind/bee-lean-prover", "local_name": "jepa-leanlm:latest"},
            ],
            "cost_per_1k": 0.4,
            "capacity_1k": 100.0,
            "execution_class": "gpu",
        },
    )
    assert hb.status_code == 200

    user = client.post("/v1/hivemind/register", json={"handle": "lean-researcher", "role": "consumer"}).json()
    auto_res = client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {user['api_key']}"},
        json={
            "model": "hivemind/auto",
            "messages": [{"role": "user", "content": "Prove this Lean 4 Mathlib theorem with omega and no sorry."}],
        },
    )
    assert auto_res.status_code == 200
    assert auto_res.json()["model"] == "hivemind/bee-lean-prover"

    desc = client.get("/v1/hivemind/bees/jepa-leanlm").json()
    assert desc["public_id"] == "hivemind/jepa-leanlm"
    assert desc["live_on_swarm"] is True
    assert desc["financial_promise"] == "0.00 EUR / 0.00 USD"
    assert desc["total_indexed_theorems"] == 4

    ret = client.post(
        "/v1/hivemind/bees/jepa-leanlm/retrieve",
        json={"query": "theorem tadpole_conservation", "top_k": 2},
    ).json()
    assert len(ret["hits"]) == 2
    assert ret["hits"][0]["item_id"] == "thm_tadpole"

    prv = client.post(
        "/v1/hivemind/bees/jepa-leanlm/prove",
        json={
            "target_signature": "theorem tadpole_conservation (flux n : Nat) (h : flux + n = 24) : n <= 24",
            "use_ollama": True,  # must fail-closed to False because jepa_leanlm_allow_ollama=False
        },
    ).json()
    assert prv["ollama_used"] is False
    assert prv["triaxial_epistemic_audit"]["passed"] is True

    aud_ok = client.post(
        "/v1/hivemind/bees/jepa-leanlm/audit",
        json={
            "challenge_signature": "theorem a : True",
            "solution_code": "theorem a : True := trivial",
        },
    ).json()
    assert aud_ok["passed"] is True

    aud_bad = client.post(
        "/v1/hivemind/bees/jepa-leanlm/audit",
        json={
            "challenge_signature": "theorem a : True",
            "solution_code": "theorem a : True := by sorry",
        },
    ).json()
    assert aud_bad["passed"] is False

    secret_token = "PRIVATE_USER_LEMMA_DO_NOT_LEAK_7731"
    jepa_route = client.post(
        "/v1/hivemind/jepa/route",
        json={"messages": [{"role": "user", "content": f"Prove Lean 4 theorem with Mathlib omega ({secret_token})"}]},
    )
    assert jepa_route.status_code == 200
    jr_json = jepa_route.json()
    assert jr_json["selected_alveole"] == "formal_lean4"
    assert jr_json["openrouter_tier"] == "bee-lean-prover"
    assert jr_json["tier_live_on_swarm"] is True
    assert jr_json["receipt_verified"] is True
    assert secret_token not in jepa_route.text

    # Validation errors return HTTP 400
    assert client.post("/v1/hivemind/bees/jepa-leanlm/retrieve", json={"query": ""}).status_code == 400
    assert client.post("/v1/hivemind/bees/jepa-leanlm/prove", json={}).status_code == 400
    assert client.post("/v1/hivemind/bees/jepa-leanlm/audit", json={"challenge_signature": ""}).status_code == 400
    assert client.post("/v1/hivemind/jepa/route", json={}).status_code == 400


def test_cli_jepa_leanlm_subcommands(capsys: pytest.CaptureFixture[str]) -> None:
    rc_route = hivemind_cli_main(["jepa-leanlm", "--route", "Prove Lean 4 theorem with omega tactic", "--json"])
    assert rc_route == 0
    route_out = json.loads(capsys.readouterr().out)
    assert route_out["selected_alveole"] == "formal_lean4"
    assert route_out["receipt_verified"] is True

    rc_aud_ok = hivemind_cli_main(
        [
            "jepa-leanlm",
            "--audit",
            "--signature",
            "theorem id_nat (n : Nat) : n = n",
            "--code",
            "theorem id_nat (n : Nat) : n = n := rfl",
            "--json",
        ]
    )
    assert rc_aud_ok == 0
    assert json.loads(capsys.readouterr().out)["passed"] is True

    rc_aud_bad = hivemind_cli_main(
        [
            "jepa-leanlm",
            "--audit",
            "--signature",
            "theorem id_nat (n : Nat) : n = n",
            "--code",
            "theorem id_nat (n : Nat) : n = n := by sorry",
            "--json",
        ]
    )
    assert rc_aud_bad == 1
    assert json.loads(capsys.readouterr().out)["passed"] is False

    rc_missing = hivemind_cli_main(["jepa-leanlm", "--audit"])
    assert rc_missing == 2

    rc_nonlocal = hivemind_cli_main(["jepa-leanlm", "--serve", "--host", "0.0.0.0"])
    assert rc_nonlocal == 2

    desc = jepa_leanlm_bee_descriptor(total_indexed_theorems=10, live_on_swarm=True)
    assert desc["object"] == "hivemind.jepa_leanlm_bee"
    assert desc["live_on_swarm"] is True


def test_integration_edge_cases_receipt_guards_and_ollama_variants(tmp_path: Path) -> None:
    # 1. Missing hostname in URL validation
    with pytest.raises(ValueError, match="hostname"):
        validate_loopback_http_url("http://:8094")

    # 2. Synthetic Lean file with sorry, duplicate signature, empty proof, and missing `:=`
    syn_lean = tmp_path / "EdgeSpec.lean"
    syn_lean.write_text(
        (
            "theorem no_assign (n : Nat) : n = n\n"
            "theorem short_proof (n : Nat) : n = n := a\n"
            "theorem bad_sorry (n : Nat) : n = n := by sorry\n"
            "theorem dup_ok (n : Nat) : n = n := rfl\n"
            "theorem dup_ok (n : Nat) : n = n := rfl\n"
        ),
        encoding="utf-8",
    )
    rows = load_builtin_hivemind_lean4_theorems(spec_path=syn_lean, max_theorems=10)
    assert len(rows) == 1
    assert "dup_ok" in rows[0]["theorem_signature"]

    # 3. Pre-fitted CompactPairedViewJepaRouter passed into JepaAlveoleIntegrationRouter
    base_router = JepaAlveoleIntegrationRouter()
    wrapped = JepaAlveoleIntegrationRouter(router=base_router.router)
    assert wrapped.calibration_report is None
    assert wrapped.route("Prove Lean 4 theorem with omega").selected_alveole == "formal_lean4"

    # 4. Receipt provenance fail-closed rejection branches
    from hivemind.jepa.jepa_leanlm_integration import (
        JEPA_LEANLM_INTEGRATION_SCHEMA,
        JEPA_LEANLM_PROMOTION_RECEIPT_OBJECT,
    )
    from hivemind.jepa.latent_jepa_wsp_critic import compute_payload_sha256

    assert verify_jepa_leanlm_integration_receipt("not-a-mapping") is False  # type: ignore[arg-type]
    assert verify_jepa_leanlm_integration_receipt({"object": "wrong"}) is False
    assert verify_jepa_leanlm_integration_receipt({"object": JEPA_LEANLM_PROMOTION_RECEIPT_OBJECT, "schema": "wrong"}) is False
    assert verify_jepa_leanlm_integration_receipt(
        {"object": JEPA_LEANLM_PROMOTION_RECEIPT_OBJECT, "schema": JEPA_LEANLM_INTEGRATION_SCHEMA, "receipt_sha256": "xyz"}
    ) is False

    def _signed(extra: dict[str, Any]) -> dict[str, Any]:
        core = {
            "object": JEPA_LEANLM_PROMOTION_RECEIPT_OBJECT,
            "schema": JEPA_LEANLM_INTEGRATION_SCHEMA,
            **extra,
        }
        return {**core, "receipt_sha256": compute_payload_sha256(core)}

    assert verify_jepa_leanlm_integration_receipt(_signed({"promoted": True, "selected_arm": None})) is False
    assert verify_jepa_leanlm_integration_receipt(
        _signed({"promoted": True, "selected_arm": "js", "multi_domain_guard_ok": False, "js_within_budget": True})
    ) is False
    assert verify_jepa_leanlm_integration_receipt(
        _signed(
            {
                "promoted": True,
                "selected_arm": "js",
                "multi_domain_guard_ok": True,
                "js_within_budget": True,
                "lean4_domain_nll_delta": 0.01,
            }
        )
    ) is False

    # 5. Option B raw completion proof-prefix variants (`:= ...`, `by ...`, and empty fail-closed response)
    responses = iter([":= rfl", "by rfl", ""])

    def _variant_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"response": next(responses), "done": True})

    client = JepaLeanLMClient(transport=httpx.MockTransport(_variant_handler))
    r1 = client.complete_tactics_ollama_raw("theorem v1 (n : Nat) : n = n := by sorry")
    assert r1["triaxial_epistemic_audit"]["passed"] is True
    r2 = client.complete_tactics_ollama_raw("theorem v2 (n : Nat) : n = n")
    assert r2["triaxial_epistemic_audit"]["passed"] is True
    r3 = client.complete_tactics_ollama_raw("theorem v3 (n : Nat) : n = n")
    assert r3["triaxial_epistemic_audit"]["passed"] is False
    assert "sorry" in r3["triaxial_epistemic_audit"]["forbidden_tokens"]

