# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Deterministic CPU unit tests for JEPA-LeanLM v2 inference (Run 6E Wave 12 + Run 6F 1536d InfoNCE+P0)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi.testclient import TestClient

from hivemind.jepa.jepa_leanlm_server import (
    JEPA_LEANLM_V2_ENDPOINT_SCHEMA,
    IndexedLean4Theorem,
    JepaLeanLMEngine,
    create_jepa_leanlm_fastapi_app,
)
from hivemind.router.catalog import normalize_model_alias


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(rel_path: str, mod_name: str) -> Any:
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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
            ":= by ring",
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
            identifiers=frozenset(
                w.lower()
                for w in f"{sig} {prf} {fpath}".replace("(", " ").replace(")", " ").split()
                if len(w) >= 2
            ),
        )
        for item_id, src, fpath, sig, prf in rows
    ]


def _write_synthetic_v2_bank(path: Path, theorems: list[IndexedLean4Theorem], d_model: int = 16) -> None:
    torch.manual_seed(42)
    n = len(theorems)
    z_ctx = F.normalize(torch.eye(n, d_model, dtype=torch.float32) + 0.05 * torch.randn(n, d_model), p=2.0, dim=-1)
    z_tgt = z_ctx.clone()
    w_pred = torch.eye(d_model, dtype=torch.float32)
    b_pred = torch.zeros(d_model, dtype=torch.float32)
    payload = {
        "meta": {
            "schema": "hivemind.jepa.jepa_leanlm_v2_index_bank/1",
            "d_model": d_model,
            "total_theorems": n,
            "rankme": 3.9,
            "trap_energy_threshold": 0.5,
            "val_swapped_trap_auroc": 0.95,
        },
        "item_ids": [t.item_id for t in theorems],
        "z_ctx_bank": z_ctx,
        "z_tgt_bank": z_tgt,
        "w_pred": w_pred,
        "b_pred": b_pred,
    }
    torch.save(payload, path)


def test_merge_projected_lora_into_qwen25_exact_and_guards() -> None:
    export_mod = _load_script_module("scripts/export_jepa_leanlm_v2_gguf.py", "export_v2_mod")

    class _DummyBlock(nn.Module):
        def __init__(self, d: int = 8, h: int = 12) -> None:
            super().__init__()
            self.self_attn = SimpleNamespace(o_proj=nn.Linear(d, d, bias=False))
            self.mlp = SimpleNamespace(
                gate_proj=nn.Linear(d, h, bias=False),
                up_proj=nn.Linear(d, h, bias=False),
                down_proj=nn.Linear(h, d, bias=False),
            )

    class _DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = SimpleNamespace(layers=nn.ModuleList([_DummyBlock(), _DummyBlock()]))

    m = _DummyModel()
    w0_o = m.model.layers[1].self_attn.o_proj.weight.detach().clone()
    w0_g = m.model.layers[1].mlp.gate_proj.weight.detach().clone()

    torch.manual_seed(7)
    a_o = torch.randn(4, 8)
    b_o = torch.randn(8, 4)
    a_g = torch.randn(4, 8)
    b_g = torch.randn(12, 4)
    ckpt = {
        "lora_rank": 4,
        "lora_alpha": 8.0,
        "lora_state_dict": {
            "layers.1.o_proj": {"lora_A": a_o, "lora_B": b_o},
            "layers.1.gate_proj": {"lora_A": a_g, "lora_B": b_g},
        },
    }
    stats = export_mod.merge_projected_lora_into_qwen25(m, ckpt)
    assert stats["merged_modules"] == 2
    assert stats["lora_scale"] == pytest.approx(2.0)
    assert stats["total_delta_frobenius_norm"] > 0.0
    assert torch.allclose(m.model.layers[1].self_attn.o_proj.weight, w0_o + 2.0 * (b_o @ a_o), atol=1e-5)
    assert torch.allclose(m.model.layers[1].mlp.gate_proj.weight, w0_g + 2.0 * (b_g @ a_g), atol=1e-5)

    # Guard against shape mismatch
    bad_ckpt = {
        "lora_rank": 4,
        "lora_alpha": 8.0,
        "lora_state_dict": {
            "layers.1.o_proj": {"lora_A": torch.randn(4, 5), "lora_B": b_o},
        },
    }
    with pytest.raises(ValueError, match="Shape mismatch"):
        export_mod.merge_projected_lora_into_qwen25(m, bad_ckpt)

    # Guard against non-finite values
    nan_ckpt = {
        "lora_rank": 4,
        "lora_alpha": 8.0,
        "lora_state_dict": {
            "layers.1.o_proj": {"lora_A": torch.full((4, 8), float("nan")), "lora_B": b_o},
        },
    }
    with pytest.raises(ValueError, match="Non-finite"):
        export_mod.merge_projected_lora_into_qwen25(m, nan_ckpt)


def test_jepa_leanlm_v2_server_endpoints_and_ssrf_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    theorems = _synthetic_theorems()
    bank_path = tmp_path / "v2_bank.pt"
    _write_synthetic_v2_bank(bank_path, theorems, d_model=16)

    # Non-loopback v2_embed_url must be rejected (SSRF protection)
    with pytest.raises(ValueError, match="non-loopback"):
        JepaLeanLMEngine(
            indexed_theorems=theorems,
            checkpoint_path=tmp_path / "missing.pt",
            d_model=32,
            n_heads=4,
            n_layers=1,
            lora_rank=4,
            v2_embed_url="http://10.0.0.5:8096",
            v2_bank_path=bank_path,
        )

    engine = JepaLeanLMEngine(
        indexed_theorems=theorems,
        checkpoint_path=tmp_path / "missing.pt",
        d_model=32,
        n_heads=4,
        n_layers=1,
        lora_rank=4,
        v2_embed_url="http://127.0.0.1:8096",
        v2_bank_path=bank_path,
    )
    assert engine.v2_z_ctx_bank is not None

    # Mock loopback HTTP embedding calls so tests run deterministically without a live daemon
    def _fake_embed(texts: list[str], **_kwargs: Any) -> torch.Tensor:
        out = []
        for t in texts:
            low = t.lower()
            if "tadpole" in low or "omega" in low:
                out.append(engine.v2_z_ctx_bank[0])
            elif "dyadic" in low or "ring" in low:
                out.append(engine.v2_z_ctx_bank[2])
            elif "swap_trap" in low:
                out.append(-engine.v2_z_ctx_bank[0])
            else:
                out.append(engine.v2_z_ctx_bank[1])
        return F.normalize(torch.stack(out, dim=0), p=2.0, dim=-1)

    called_models: list[str] = []

    def _fake_ollama(prompt: str, *, model: str, **_kwargs: Any) -> str:
        called_models.append(model)
        return "ring"

    monkeypatch.setattr(engine, "_embed_v2_http", _fake_embed)
    monkeypatch.setattr(engine, "_call_local_ollama_model", _fake_ollama)

    app = create_jepa_leanlm_fastapi_app(engine)
    client = TestClient(app)

    # /v2/health
    h2 = client.get("/v2/health").json()
    assert h2["status"] == "ok"
    assert h2["version"] == "2.0.0"
    assert h2["schema"] == JEPA_LEANLM_V2_ENDPOINT_SCHEMA
    assert h2["v2_bank_loaded"] is True
    assert h2["d_model"] == 16
    assert h2["bank_theorems_aligned"] == 4
    assert h2["v2_ollama_model"] == "jepa-leanlm:v2"

    # Backward compatibility: v1 tag MUST remain at index 0, and v2 tags MUST be present
    tags = client.get("/api/tags").json()["models"]
    assert tags[0]["name"] == "jepa-leanlm:latest"
    tag_names = {m["name"] for m in tags}
    assert {"jepa-leanlm:v2", "jepa-leanlm-v2:latest", "jepa-leanlm-v2-infonce:latest", "hivemind-jepa-leanlm-v2"} <= tag_names

    models = {m["id"] for m in client.get("/v1/models").json()["data"]}
    assert {"jepa-leanlm:v2", "hivemind/jepa-leanlm-v2", "jepa-leanlm-v2-infonce:latest"} <= models

    # /v2/jepa/retrieve
    ret = client.post("/v2/jepa/retrieve", json={"query": "theorem dyadic_shell_flux_telescope", "top_k": 3}).json()
    assert ret["retrieval_backend"] == "jepa_leanlm_v2_run6f_1536d"
    assert ret["hits"][0]["item_id"] == "thm_dyadic"

    # /v2/jepa/score_trap: valid proof passes, orthogonal/negated latent proof is flagged
    good_trap = client.post(
        "/v2/jepa/score_trap",
        json={
            "target_signature": "theorem tadpole_conservation (flux n : Nat) (h : flux + n = 24) : n <= 24",
            "candidate_proof": ":= by omega",
        },
    ).json()
    assert good_trap["scoring_backend"] == "jepa_leanlm_v2_run6f_1536d"
    assert good_trap["latent_trap_flagged"] is False
    assert good_trap["passed"] is True

    bad_trap = client.post(
        "/v2/jepa/score_trap",
        json={
            "target_signature": "theorem tadpole_conservation (flux n : Nat) (h : flux + n = 24) : n <= 24",
            "candidate_proof": ":= by -- swap_trap\n  exact True.intro",
        },
    ).json()
    assert bad_trap["latent_trap_flagged"] is True
    assert bad_trap["passed"] is False

    # /v2/jepa/prove dispatches to jepa-leanlm:v2 by default and supports prover_tier="7b"
    p_v2 = client.post(
        "/v2/jepa/prove",
        json={
            "target_signature": "theorem dyadic_new (a b : Int) : (a - b) + b = a",
            "use_ollama": True,
            "prover_tier": "v2",
        },
    ).json()
    assert p_v2["version"] == "v2"
    assert p_v2["ollama_used"] is True
    assert p_v2["ollama_model"] == "jepa-leanlm:v2"
    assert p_v2["triaxial_epistemic_audit"]["passed"] is True

    p_7b = client.post(
        "/v2/jepa/prove",
        json={
            "target_signature": "theorem dyadic_new_7b (a b : Int) : (a - b) + b = a",
            "use_ollama": True,
            "prover_tier": "7b",
        },
    ).json()
    assert p_7b["ollama_model"] == "jepa-leanlm:latest"
    assert called_models == ["jepa-leanlm:v2", "jepa-leanlm:latest"]

    # OpenAI /v1/chat/completions routes v2 both by model name and by options.version="v2"
    chat_v2 = client.post(
        "/v1/chat/completions",
        json={
            "model": "hivemind/jepa-leanlm",
            "messages": [{"role": "user", "content": "/retrieve dyadic shell flux"}],
            "options": {"version": "v2", "top_k": 2},
        },
    ).json()
    assert chat_v2["jepa_retrieval"]["retrieval_backend"] == "jepa_leanlm_v2_run6f_1536d"

    # /api/generate with model="jepa-leanlm:v2" routes to v2
    gen_v2 = client.post(
        "/api/generate",
        json={"model": "jepa-leanlm:v2", "prompt": "theorem dyadic_shell_flux_telescope (f0 f1 f2 : Int) : (f0 - f1) + (f1 - f2) = f0 - f2"},
    ).json()
    assert gen_v2["jepa_receipt"]["version"] == "v2"


def test_catalog_and_client_v2_aliases() -> None:
    for alias in (
        "jepa-leanlm:v2",
        "jepa-leanlm-v2",
        "jepa-leanlm-v2:latest",
        "jepa-leanlm-v2-infonce:latest",
        "hivemind/jepa-leanlm-v2",
        "hivemind-jepa-leanlm-v2",
    ):
        assert normalize_model_alias(alias) == "bee-lean-prover"

    cli_mod = _load_script_module("scripts/hivemind_jepa_leanlm_client.py", "jepa_cli_v2_mod")
    parser = cli_mod.build_parser()
    args_prove = parser.parse_args(["prove", "theorem t : True", "--v2", "--prover-tier", "v2-infonce"])
    assert args_prove.v2 is True
    assert args_prove.prover_tier == "v2-infonce"
    args_ret = parser.parse_args(["retrieve", "tadpole", "--v2"])
    assert args_ret.v2 is True
    args_aud = parser.parse_args(["audit", "--signature", "theorem t : True", "--code", "theorem t : True := trivial", "--v2"])
    assert args_aud.v2 is True


def test_statement_lock_blocks_embedded_substitution_and_indexes_mathlib(tmp_path: Path) -> None:
    from hivemind.jepa.jepa_leanlm_server import (
        extract_requested_lean_signature,
        harvest_mathlib_lean4_declarations,
        harvest_user_and_frontier_lean4_index,
    )

    # 1. Embedded theorem inside prose + Markdown fence + import Mathlib is extracted verbatim (never overwritten!)
    wrapped_prompt = (
        "Prove this subgoal for Leech M4 in Lean 4:\n"
        "```lean4\n"
        "import Mathlib\n\n"
        "theorem leech_dirichlet_shift_pos (T : Nat) : T <= T + 1 := by\n"
        "  sorry\n"
        "```\n"
    )
    extracted = extract_requested_lean_signature(wrapped_prompt)
    assert extracted == "theorem leech_dirichlet_shift_pos (T : Nat) : T <= T + 1"
    assert extract_requested_lean_signature("pure natural language search query without theorem keyword") is None

    engine = JepaLeanLMEngine(
        indexed_theorems=_synthetic_theorems(),
        checkpoint_path=tmp_path / "missing.pt",
        d_model=32,
        n_heads=4,
        n_layers=1,
        lora_rank=4,
        v2_bank_path=None,
    )
    # Without Ollama on a novel theorem, MUST NOT splice `thm_tadpole` and falsely claim `passed = True`!
    res_novel = engine.prove_and_verify_v2(wrapped_prompt, use_ollama=False)
    assert res_novel["target_signature"] == "theorem leech_dirichlet_shift_pos (T : Nat) : T <= T + 1"
    assert res_novel["statement_substituted"] is False
    assert res_novel["triaxial_epistemic_audit"]["passed"] is False

    # Pure natural-language prompt without theorem signature sets `statement_substituted = True` and `passed = False`
    res_nl = engine.prove_and_verify_v2("find tadpole bound on K3", use_ollama=False)
    assert res_nl["statement_substituted"] is True
    assert res_nl["triaxial_epistemic_audit"]["passed"] is False

    # 2. Mathlib declaration harvester extracts module paths (`Mathlib.Combinatorics.Pigeonhole`)
    fake_mathlib = tmp_path / "Mathlib"
    (fake_mathlib / "Combinatorics").mkdir(parents=True)
    (fake_mathlib / "Combinatorics" / "Pigeonhole.lean").write_text(
        "theorem exists_le_card_fiber_of_mul_le_card (n m : Nat) (h : n <= m) : n <= m := by\n  exact h\n",
        encoding="utf-8",
    )
    ml_rows = harvest_mathlib_lean4_declarations(fake_mathlib, subdirs=("Combinatorics",), max_theorems=10)
    assert len(ml_rows) == 1
    assert ml_rows[0]["source"] == "mathlib4"
    assert "Mathlib.Combinatorics.Pigeonhole" in ml_rows[0]["file_path"]

    merged_idx = harvest_user_and_frontier_lean4_index(
        research_roots={},
        lean_sources_root=tmp_path / "no_disk2",
        output_dir=tmp_path / "idx_out",
        max_per_user_repo=0,
        max_per_frontier_repo=0,
        include_builtin_hivemind_spec=False,
        mathlib_root=fake_mathlib,
        max_mathlib_theorems=10,
    )
    assert len(merged_idx) == 1
    assert merged_idx[0].source == "mathlib4"
