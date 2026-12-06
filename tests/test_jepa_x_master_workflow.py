"""Unit tests for the JEPA-X Step-by-Step Master Expansion Workflow & Program Spec."""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = REPO_ROOT / "artifacts" / "experiments" / "JEPA_X_MASTER_PROGRAM_SPEC.json"
WF_JSON_PATH = REPO_ROOT / "workflows" / "jepa_x_master_expansion_workflow.json"
WF_PY_PATH = REPO_ROOT / "workflows" / "jepa_x_master_expansion_workflow.py"
HARNESS_PATH = REPO_ROOT / "scripts" / "jepa_x_benchmark_harness.py"
PUBLISHER_PATH = REPO_ROOT / "scripts" / "publish_jepa_x_model_bundle_hf.py"
ROADMAP_PATH = REPO_ROOT / "docs" / "roadmap" / "JEPA_X_MULTI_DOMAIN_ROADMAP_2026.md"
USER_GUIDE_PATH = REPO_ROOT / "docs" / "JEPA_X_USER_GUIDE.md"
MASTER_ROADMAP_PATH = REPO_ROOT / "ROADMAP.md"
AT_SCALE_PLAN_PATH = REPO_ROOT / "JEPAXatacaleplan.md"

# Public scientific repo rusty-SUNDIALS is allowed; private tokens must never appear.
_FORBIDDEN_PARTS = (
    "veri" + "dial",
    r"\bsun" + r"dial\b",
    "optimal_" + "energy",
    "optimal_" + "universality",
)
PRIVATE_TOKEN_PATTERN = re.compile("|".join(_FORBIDDEN_PARTS), re.IGNORECASE)


def _load_harness():
    name = "jepa_x_benchmark_harness"
    spec = importlib.util.spec_from_file_location(name, HARNESS_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_master_program_spec_covers_all_six_phases_and_fusion() -> None:
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    assert spec["schema"] == "hivemind.jepa_x.master_program_spec/1"
    guards = spec["architectural_invariants"]["hardware_and_cost_guards"]
    assert guards["min_free_vram_mib"] == 4300
    assert guards["cpu_embedder_max_vram_mib"] == 0
    assert guards["monthly_gcp_budget_usd"] == 150
    assert "/opt/hivemind/t4/" in guards["protected_readonly_paths"]

    phases = spec["phases"]
    expected_ids = [
        "phase0_jepa_leanlm_v4",
        "phase1_jepa_seclm",
        "phase2_jepa_rustlm_verus",
        "phase3_jepa_biolm",
        "phase4_jepa_physlm_sundials",
        "phase5_jepa_quantumlm",
    ]
    assert [p["id"] for p in phases] == expected_ids
    assert [p["order"] for p in phases] == [0, 1, 2, 3, 4, 5]

    for p in phases:
        assert p["local_projects"], f"{p['id']} must bind local public projects"
        assert p["public_datasets"], f"{p['id']} must bind Hugging Face / public datasets"
        assert p["deterministic_oracle"]["verifier_cmd"]
        assert p["jepa_views"]["symmetry"]

    # Phase 4 explicitly uses rusty-SUNDIALS as deterministic oracle
    p4 = phases[4]
    assert "rusty-SUNDIALS" in p4["deterministic_oracle"]["name"]
    assert any(proj["repo"] == "rusty-SUNDIALS" for proj in p4["local_projects"])

    # Phase 5 explicitly benchmarks JEPA-QuantumLM on QuantumComputing + Cohn-Kumar Lean + Qiskit/PennyLane/Stim
    p5 = phases[5]
    assert any(proj["repo"] == "SocrateAI-Scientific-QuantumComputing" for proj in p5["local_projects"])
    assert any("qiskit" in d["id"].lower() for d in p5["public_datasets"])

    # Phase 6 fuses all 6 domain adapters via Theorem T23
    fusion = spec["phase6_federated_swarm_integration"]
    assert set(fusion["adapters_combined"]) == {p["adapter_tag"] for p in phases}
    assert "T23" in fusion["fusion_formula"]


def test_workflow_json_and_python_script_are_valid() -> None:
    wf_meta = json.loads(WF_JSON_PATH.read_text(encoding="utf-8"))
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    assert wf_meta["entry"] == "jepa_x_master_expansion_workflow.py"
    enum_phases = wf_meta["args"]["properties"]["phases"]["items"]["enum"]
    assert enum_phases == [p["id"] for p in spec["phases"]]
    assert wf_meta["args"]["properties"]["min_free_vram_mib"]["default"] == 4300

    src = WF_PY_PATH.read_text(encoding="utf-8")
    # Dynamic run_workflow scripts allow top-level `await`; wrap in async def to AST-parse cleanly.
    indented = "\n".join("    " + line for line in src.splitlines())
    ast.parse(f"async def _wf():\n{indented}\n")
    for primitive in ("phase(", "pipeline(", "parallel(", "agent(", "log("):
        assert primitive in src, f"Missing run_workflow primitive {primitive}"


def test_benchmark_harness_builds_valid_inventory_receipt() -> None:
    mod = _load_harness()
    receipt = mod.build_inventory(SPEC_PATH)
    assert receipt["schema"] == "hivemind.jepa_x.benchmark_inventory_receipt/1"
    assert receipt["hardware_snapshot"]["cpu_only_harness_vram_mib"] == 0
    assert receipt["summary"]["phases_total"] == 6
    assert receipt["summary"]["total_public_datasets"] >= 25
    assert len(receipt["receipt_sha256"]) == 64


def test_zero_private_tokens_across_jepa_x_artifacts() -> None:
    for path in (SPEC_PATH, WF_JSON_PATH, WF_PY_PATH, HARNESS_PATH, PUBLISHER_PATH, ROADMAP_PATH, USER_GUIDE_PATH, AT_SCALE_PLAN_PATH):
        text = path.read_text(encoding="utf-8")
        hits = PRIVATE_TOKEN_PATTERN.findall(text)
        assert not hits, f"Forbidden private token(s) {hits} found in {path}"


def test_jepa_x_user_guide_and_roadmap_s36_consistency() -> None:
    guide = USER_GUIDE_PATH.read_text(encoding="utf-8")
    roadmap = MASTER_ROADMAP_PATH.read_text(encoding="utf-8")
    jepa_roadmap = ROADMAP_PATH.read_text(encoding="utf-8")

    for tag in (
        "hivemind-jepa-x-swarm:v2",
        "hivemind-jepa-physlm:v2",
        "hivemind-jepa-rustlm:v2",
        "hivemind-jepa-seclm:v2",
        "hivemind-jepa-biolm:v2",
        "hivemind-jepa-quantumlm:v2",
    ):
        assert tag in guide
        assert tag in jepa_roadmap

    for ep in ("/v2/jepa-x/models", "/v2/jepa-x/route", "/v2/jepa-x/repair-prompt", "10.5281/zenodo.24868986"):
        assert ep in guide
        assert ep in jepa_roadmap

    assert "keep_alive" in guide
    assert "build_jepa_x_turn2_repair_messages" in guide
    for task_id in ("HM-S36-01", "HM-S36-02", "HM-S36-03", "HM-S36-04", "HM-S36-05"):
        assert task_id in roadmap
        assert task_id in jepa_roadmap
    assert "0.00 EUR / 0.00 USD" in roadmap
    assert "JEPAXatacaleplan.md" in roadmap
    assert "JEPAXatacaleplan.md" in guide


def test_jepa_x_at_scale_bilingual_plan_structure() -> None:
    plan_txt = AT_SCALE_PLAN_PATH.read_text(encoding="utf-8")
    assert "PART I — ENGLISH EDITION" in plan_txt
    assert "PART II — ÉDITION FRANÇAISE" in plan_txt
    assert "10–100" in plan_txt
    assert "JEPA-ControlLM" in plan_txt
    for impl_id in ("IMPL-01", "IMPL-02", "IMPL-03", "IMPL-04", "IMPL-05", "IMPL-06"):
        assert impl_id in plan_txt
    for token in (
        "SIGReg",
        "DAPO",
        "AlphaEdit",
        "Pantograph",
        "OpenAI-NSE-Epistemic-Audit",
        "SocrateAI-Lean-Lib",
        "xlaya",
        "xensorSharp",
    ):
        assert token in plan_txt
    assert "0.00 EUR / 0.00 USD" in plan_txt
    assert "Yann LeCun" in plan_txt and "Randall Balestriero" in plan_txt
    assert "10.5281/zenodo.24868986" in plan_txt


def test_hf_release_bundle_staging_and_graceful_no_token(tmp_path: Path, monkeypatch) -> None:
    name = "publish_jepa_x_model_bundle_hf"
    spec = importlib.util.spec_from_file_location(name, PUBLISHER_PATH)
    assert spec is not None and spec.loader is not None
    pub = importlib.util.module_from_spec(spec)
    sys.modules[name] = pub
    spec.loader.exec_module(pub)

    ckpt = tmp_path / "dummy_p0.pt"
    ckpt.write_bytes(b"p0-adapter-bytes")
    ds = tmp_path / "benchmark.jsonl"
    ds.write_text('{"view_a": "theorem t : True", "view_b": "trivial"}\n', encoding="utf-8")
    rec = tmp_path / "receipt.json"
    rec.write_text('{"passed": true, "max_p0_annihilation_norm": 4e-8}\n', encoding="utf-8")

    meta = {
        "title": "JEPA-PhysLM v1 (rusty-SUNDIALS)",
        "domain": "physics",
        "adapter_tag": "physlm_sundials_p0",
        "base_model": "Qwen/Qwen2.5-Coder-7B-Instruct",
        "model_repo_id": "xaviercallens/jepa-physlm-sundials-v1",
        "dataset_repo_id": "xaviercallens/jepa-physlm-sundials-benchmark-v1",
        "summary": "Orthogonal null-space JEPA physics specialist verified by rusty-SUNDIALS.",
        "oracle_name": "rusty-SUNDIALS CVODE/IDA + SymPy Conservation",
        "jepa_views": {
            "view_a": "Stiff ODE/DAE physical specification",
            "view_b": "rusty-SUNDIALS solver implementation",
            "symmetry": "Unit & coordinate rescaling invariance",
        },
        "hf_datasets": ["PolymathicAI/the_well", "SciCode1/SciCode"],
        "metrics": {"max_p0_annihilation_norm": "4.0e-8", "wiki_drift": "-0.0021"},
        "real_project_tests": [
            {"repo": "rusty-SUNDIALS", "test_cmd": "cargo test --workspace", "result": "103/103 PASS"}
        ],
    }

    manifest = pub.stage_release_bundle(
        meta,
        model_files=[ckpt],
        dataset_files=[ds],
        receipt_files=[rec],
        staging_root=tmp_path / "staging",
        compile_pdf=False,
    )
    bundle_dir = Path(manifest["bundle_dir"])
    assert manifest["zero_private_tokens"] is True
    assert (bundle_dir / "model" / "README.md").exists()
    assert (bundle_dir / "dataset" / "README.md").exists()
    assert (bundle_dir / "model" / "paper" / "paper.tex").exists()
    assert (bundle_dir / "model" / "real_project_tests" / "receipt.json").exists()
    assert len(manifest["model_files"]) == 1 and len(manifest["model_files"][0]["sha256"]) == 64

    monkeypatch.setattr(pub, "_resolve_hf_token", lambda: None)
    pushed = pub.push_bundle_to_huggingface(bundle_dir)
    assert pushed["hf_upload_status"] == "STAGED_AWAITING_HF_TOKEN"

