# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unit and integration tests for the Lean 4 JEPA-LLM (Anthropic FLT + OpenAI Navier-Stokes/Euler) pipeline."""

from __future__ import annotations

from pathlib import Path

import pytest

from hivemind.jepa.jepa_leanlm_server import (
    JepaLeanLMEngine,
    create_jepa_leanlm_fastapi_app,
    harvest_user_and_frontier_lean4_index,
)
from hivemind.jepa.lean4_corpus_jepa_pipeline import (
    DEFAULT_DISK2_LEAN_SOURCES_ROOT,
    Lean4CorpusSpec,
    assign_deterministic_split,
    build_disk2_lean4_jepa_corpus,
    extract_flt_paired_records_from_disk2,
    extract_openai_pde_paired_records_from_disk2,
    run_lean4_jepa_t4_experiment,
    verify_lean4_jepa_t4_receipt,
)
from hivemind.jepa.lean4_jepa_inference_benchmark import (
    run_lean4_jepa_comprehensive_inference_benchmark,
    verify_lean4_jepa_inference_benchmark_receipt,
)
from hivemind.jepa.lean4_kernel_cache_optimizer import (
    audit_comparator_and_nanoda_safety,
    configure_disk2_cache_offload,
    prepare_symlinked_olean_chunk_overlay,
    split_lean4_header_and_body,
    stage_content_addressed_ltar_cache_entry,
)


def _create_synthetic_lean4_disk2_tree(root: Path) -> Path:
    flt_sol = root / "anthropics-flt" / "P2M" / "Sol"
    ns_dir = root / "openai-navierstokes" / "NavierStokes"
    euler_dir = root / "openai-navierstokes" / "Euler"
    flt_sol.mkdir(parents=True, exist_ok=True)
    ns_dir.mkdir(parents=True, exist_ok=True)
    euler_dir.mkdir(parents=True, exist_ok=True)

    for idx in range(12):
        (flt_sol / f"S_WeierstrassCurve_torsion_{idx:02d}.lean").write_text(
            f"""import Mathlib
namespace P2MW.S_WeierstrassCurve_torsion_{idx:02d}
theorem solution (n : Nat) (h : n = {idx + 3}) : n + {idx} = {2 * idx + 3} := by
  have h_eq : n + {idx} = {2 * idx + 3} := by
    subst h
    omega
  exact h_eq
#print axioms solution
""",
            encoding="utf-8",
        )

    # Also add one file with sorry that must be rejected
    (flt_sol / "S_Bad_Sorry.lean").write_text(
        """import Mathlib
theorem solution (n : Nat) : n = n := by sorry
""",
        encoding="utf-8",
    )

    ns_chunks: list[str] = ["import Mathlib\nnamespace NavierStokes.Synthetic\n"]
    for idx in range(8):
        ns_chunks.append(
            f"""theorem sobolev_cone_bound_{idx:02d} (u v : Int) (h : u = v + {idx + 1}) :
    u - v = {idx + 1} := by
  have h_diff : u - v = {idx + 1} := by linarith
  exact h_diff
"""
        )
    (ns_dir / "ActivationConeSynthetic.lean").write_text("\n".join(ns_chunks), encoding="utf-8")

    euler_chunks: list[str] = ["import Mathlib\nnamespace Euler.Synthetic\n"]
    for idx in range(8):
        euler_chunks.append(
            f"""theorem gevrey_vorticity_budget_{idx:02d} (q : Nat) (hq : {idx + 6} <= q) :
    {idx + 4} <= q := by
  have h_le : {idx + 4} <= q := by omega
  exact h_le
"""
        )
    (euler_dir / "AllOrderBudgetSynthetic.lean").write_text("\n".join(euler_chunks), encoding="utf-8")
    return root


def test_deterministic_split_assignment() -> None:
    s1 = assign_deterministic_split("flt_thm_0001", seed=42)
    s2 = assign_deterministic_split("flt_thm_0001", seed=42)
    assert s1 == s2
    assert s1 in ("train", "eval", "holdout")


def test_extractors_and_end_to_end_pipeline_on_synthetic_corpus(tmp_path: Path) -> None:
    sources_root = _create_synthetic_lean4_disk2_tree(tmp_path / "lean4basesource")
    out_dir = tmp_path / "out_jepa"
    receipt_file = tmp_path / "receipt.json"

    flt_items = extract_flt_paired_records_from_disk2(sources_root / "anthropics-flt", max_pairs=20)
    assert len(flt_items) == 12
    assert all("sorry" not in item["proof_term"] for item in flt_items)

    ns_items = extract_openai_pde_paired_records_from_disk2(
        sources_root / "openai-navierstokes", subdir="NavierStokes", max_pairs=20
    )
    euler_items = extract_openai_pde_paired_records_from_disk2(
        sources_root / "openai-navierstokes", subdir="Euler", source_tag="openai_euler", max_pairs=20
    )
    assert len(ns_items) == 8
    assert len(euler_items) == 8

    spec = Lean4CorpusSpec(
        lean_sources_root=sources_root,
        datalake_root=tmp_path,
        output_dir=out_dir,
        max_flt_pairs=12,
        max_navierstokes_pairs=8,
        max_euler_pairs=8,
    )
    bundle = build_disk2_lean4_jepa_corpus(spec)
    assert bundle["manifest"]["is_disjoint"] is True
    assert bundle["manifest"]["total_records"] == 28

    receipt = run_lean4_jepa_t4_experiment(
        corpus_spec=spec,
        steps=6,
        batch_size=4,
        d_model=64,
        n_heads=4,
        n_layers=2,
        lora_rank=8,
        prefer_cuda=False,
        receipt_path=receipt_file,
    )
    assert verify_lean4_jepa_t4_receipt(receipt) is True
    assert receipt_file.is_file()
    assert receipt["nullspace_rescue"]["annihilation_norm"] < 1e-6
    assert receipt["nullspace_rescue"]["isotropy_passed"] is True


@pytest.mark.skipif(
    not DEFAULT_DISK2_LEAN_SOURCES_ROOT.is_dir(),
    reason="Second-disk Lean 4 sources root not mounted on this host",
)
def test_real_disk2_flt_and_openai_navierstokes_extraction(tmp_path: Path) -> None:
    flt_items = extract_flt_paired_records_from_disk2(
        DEFAULT_DISK2_LEAN_SOURCES_ROOT / "anthropics-flt", max_pairs=10
    )
    ns_items = extract_openai_pde_paired_records_from_disk2(
        DEFAULT_DISK2_LEAN_SOURCES_ROOT / "openai-navierstokes", subdir="NavierStokes", max_pairs=10
    )
    euler_items = extract_openai_pde_paired_records_from_disk2(
        DEFAULT_DISK2_LEAN_SOURCES_ROOT / "openai-navierstokes",
        subdir="Euler",
        source_tag="openai_euler",
        max_pairs=10,
    )
    assert len(flt_items) == 10
    assert len(ns_items) == 10
    assert len(euler_items) == 10


def test_disk2_kernel_cache_optimizer_and_comparator_safety(tmp_path: Path) -> None:
    cfg = configure_disk2_cache_offload(tmp_path / "disk2_cache", apply_to_os_environ=False)
    env_map = cfg.to_env_dict()
    assert env_map["LAKE_CACHE_DIR"].endswith("lake_cache")
    assert cfg.tmpdir.is_dir()

    code = """-- Alpöge & Anthropic RH module style
module

public import New.Main
public import Mathlib.Analysis.SpecialFunctions.Gamma.Basic

@[expose] public section
theorem riemannHypothesis : RiemannHypothesis := New.zeta_zeros_on_line New.grh
"""
    split_res = split_lean4_header_and_body(code)
    assert split_res.uses_module_system is True
    assert "public import New.Main" in split_res.header
    assert split_res.body.startswith("@[expose] public section")

    dep_olean = tmp_path / "DepMod.olean"
    dep_ilean = tmp_path / "DepMod.ilean"
    dep_olean.write_bytes(b"olean-bytes")
    dep_ilean.write_bytes(b"ilean-bytes")
    src_file = tmp_path / "Leaf.lean"
    src_file.write_text("theorem leaf_ok (n : Nat) : n = n := rfl\n", encoding="utf-8")

    overlay = prepare_symlinked_olean_chunk_overlay(
        chunk_id="chunk_001",
        module_name="HiveLean.Leaf",
        source_file=src_file,
        overlay_root=cfg.olean_overlay_root,
        base_olean_Print_paths=[tmp_path / "base_mathlib"],
        dep_olean_files=[dep_olean],
        cpu_core=0,
    )
    assert overlay["linked_deps_count"] == 2
    assert "-DautoImplicit=false" in overlay["command"]

    ltar_entry = stage_content_addressed_ltar_cache_entry(
        module_name="HiveLean.Leaf",
        source_bytes=src_file.read_bytes(),
        dep_hashes=["abc12345"],
        cache_dir=cfg.lake_cache_dir,
    )
    assert ltar_entry["artifact_ltar"].endswith(".ltar")

    safe_report = audit_comparator_and_nanoda_safety(
        challenge_signature="theorem leaf_ok (n : Nat) : n = n",
        solution_code="theorem leaf_ok (n : Nat) : n = n := rfl",
    )
    assert safe_report["passed"] is True

    bad_report = audit_comparator_and_nanoda_safety(
        challenge_signature="theorem leaf_ok (n : Nat) : n = n",
        solution_code="theorem leaf_ok (n : Nat) : n = n := by sorry",
    )
    assert bad_report["passed"] is False
    assert "sorry" in bad_report["forbidden_tokens"]


def test_comprehensive_inference_benchmark_on_synthetic_corpus(tmp_path: Path) -> None:
    sources_root = _create_synthetic_lean4_disk2_tree(tmp_path / "lean4basesource")
    out_dir = tmp_path / "out_infer"
    spec = Lean4CorpusSpec(
        lean_sources_root=sources_root,
        datalake_root=tmp_path,
        output_dir=out_dir,
        max_flt_pairs=12,
        max_navierstokes_pairs=8,
        max_euler_pairs=8,
    )
    receipt = run_lean4_jepa_comprehensive_inference_benchmark(
        corpus_spec=spec,
        train_steps=6,
        batch_size=4,
        d_model=64,
        n_heads=4,
        n_layers=2,
        lora_rank=8,
        per_domain_holdout_cap=4,
        prefer_cuda=False,
        receipt_path=tmp_path / "infer_receipt.json",
    )
    assert verify_lean4_jepa_inference_benchmark_receipt(receipt) is True
    assert receipt["triaxial_epistemic_falsification"]["all_30_traps_rejected"] is True


def test_jepa_leanlm_endpoint_and_use_cases(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    sources_root = _create_synthetic_lean4_disk2_tree(tmp_path / "lean4basesource")
    indexed = harvest_user_and_frontier_lean4_index(
        research_roots={"user_string_vacua": sources_root / "openai-navierstokes" / "NavierStokes"},
        lean_sources_root=sources_root,
        output_dir=tmp_path / "out_idx",
        max_per_user_repo=8,
        max_per_frontier_repo=8,
    )
    assert len(indexed) >= 16
    engine = JepaLeanLMEngine(
        indexed_theorems=indexed,
        checkpoint_path=tmp_path / "nonexistent.pt",
        d_model=64,
        n_heads=4,
        n_layers=2,
        lora_rank=8,
        prefer_cuda=False,
    )
    app = create_jepa_leanlm_fastapi_app(engine)
    client = TestClient(app)

    h = client.get("/health").json()
    assert h["status"] == "ok"
    assert h["total_indexed_theorems"] == len(indexed)

    ret = client.post("/v1/jepa/retrieve", json={"query": "theorem sobolev_cone_bound_00", "top_k": 3}).json()
    assert len(ret["hits"]) == 3

    prv = client.post(
        "/v1/jepa/prove",
        json={"prompt": "theorem sobolev_cone_bound_00 (u v : Int) (h : u = v + 1) : u - v = 1", "top_k": 2},
    ).json()
    assert prv["triaxial_epistemic_audit"]["passed"] is True

    chat = client.post(
        "/v1/chat/completions",
        json={
            "model": "jepa-leanlm:latest",
            "messages": [{"role": "user", "content": "theorem sobolev_cone_bound_00 (u v : Int) (h : u = v + 1) : u - v = 1"}],
        },
    ).json()
    assert "JEPA-LeanLM Verified Proof" in chat["choices"][0]["message"]["content"]

    hz = client.get("/healthz").json()
    assert hz["status"] == "ok" and hz["device"]["estimated_model_vram_mib"] == 0
    models_data = [m["id"] for m in client.get("/v1/models").json()["data"]]
    assert "hivemind-jepa-leanlm" in models_data

    chat_ret = client.post(
        "/v1/chat/completions",
        json={
            "model": "hivemind-jepa-leanlm",
            "messages": [{"role": "user", "content": "sobolev_cone_bound_00"}],
            "options": {"jepa_mode": "retrieve", "top_k": 2},
        },
    ).json()
    assert len(chat_ret["jepa_retrieval"]["hits"]) == 2

    chat_aud = client.post(
        "/v1/chat/completions",
        json={
            "model": "hivemind-jepa-leanlm",
            "messages": [{"role": "user", "content": "theorem sobolev_cone_bound_00 (u v : Int) (h : u = v + 1) : u - v = 1 := by omega"}],
            "options": {
                "jepa_mode": "audit",
                "challenge_signature": "theorem sobolev_cone_bound_00 (u v : Int) (h : u = v + 1) : u - v = 1",
            },
        },
    ).json()
    assert chat_aud["jepa_audit"]["passed"] is True

    sse_resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "hivemind-jepa-leanlm",
            "messages": [{"role": "user", "content": "theorem sobolev_cone_bound_00 (u v : Int) (h : u = v + 1) : u - v = 1"}],
            "stream": True,
        },
    )
    assert sse_resp.status_code == 200
    assert "data: [DONE]" in sse_resp.text




