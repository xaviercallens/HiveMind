# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Torch-free tests for LiteJepaLeanLMEngine int8 E8 theorem bank & certified Top-K retrieval."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest

from hivemind.jepa.jepa_leanlm_lite import (
    LiteE8CompressedBank,
    LiteJepaLeanLMEngine,
    _nearest_e8_pure_np,
    compress_embedding_bank_e8_lite,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RECEIPT_PATH = (
    REPO_ROOT / "artifacts" / "experiments" / "E_JEPA_LEANLM_LITE_E8_TOPK_RECEIPT_2026-12-15.json"
)


def test_jepa_leanlm_lite_e8_stays_strictly_torch_free_in_fresh_python() -> None:
    cmd = [
        sys.executable,
        "-c",
        (
            "import sys; "
            "from hivemind.jepa.jepa_leanlm_lite import LiteJepaLeanLMEngine; "
            "eng = LiteJepaLeanLMEngine(latent_dim=64); "
            "res = eng.retrieve_e8_certified('Prove theorem ef21 error feedback', top_k=3, scale=0.05); "
            "assert 'torch' not in sys.modules; "
            "assert res['e8_certification']['exact_topk_certified'] is True"
        ),
    ]
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"


def test_pure_numpy_e8_bank_and_certified_topk_exact_parity() -> None:
    # Verify even-row D8 fast path and odd-row D8 flip path in _nearest_e8_pure_np
    even_rows = np.zeros((2, 8), dtype=np.float64)
    assert np.all(_nearest_e8_pure_np(even_rows) == 0.0)

    rng = np.random.default_rng(1234)
    bank = rng.normal(0.0, 0.25, size=(12, 32))
    comp = compress_embedding_bank_e8_lite(bank, scale=0.05)
    assert isinstance(comp, LiteE8CompressedBank)
    assert comp.all_codewords_valid is True
    assert comp.doubled_codes_int8.dtype == np.int8
    assert comp.compressed_bytes < bank.nbytes / 5

    engine = LiteJepaLeanLMEngine(latent_dim=128)
    stats = engine.build_e8_compressed_index(scale=0.04)
    assert stats["all_e8_codewords_valid"] is True
    assert stats["ram_compression_ratio_vs_float64"] > 7.0

    for query in (
        "Prove theorem ef21_telescoping error feedback conservation in Lean 4",
        "Verify multi_krum byzantine resilience and quorum consensus",
        "Check nullspace orthogonal projection P0 annihilation without sorry",
    ):
        ref = engine.retrieve(query, top_k=5)
        e8 = engine.retrieve_e8_certified(query, top_k=5, scale=0.04)
        assert [h["item_id"] for h in e8["hits"]] == [h["item_id"] for h in ref["hits"]]
        assert e8["e8_certification"]["exact_topk_certified"] is True
        assert e8["e8_certification"]["pruned_theorems"] > 0

    # Domain filter returning 0 eligible theorems exercises empty-eligible branch
    empty_res = engine.retrieve_e8_certified("test", top_k=5, domain_filter="no_such_domain_xyz", scale=0.04)
    assert empty_res["hits"] == []
    assert empty_res["e8_certification"]["eligible_theorems"] == 0

    # Different scale triggers rebuild cleanly
    res_s2 = engine.retrieve_e8_certified("Prove theorem ef21", top_k=3, scale=0.06)
    assert res_s2["e8_certification"]["scale"] == 0.06

    # Error handling
    with pytest.raises(ValueError):
        compress_embedding_bank_e8_lite(bank, scale=-0.1)
    with pytest.raises(ValueError):
        compress_embedding_bank_e8_lite(np.ones((4, 10)), scale=0.1)
    with pytest.raises(ValueError):
        compress_embedding_bank_e8_lite(np.ones((2, 8)) * 50.0, scale=0.01)  # int8 overflow
    with pytest.raises(ValueError):
        engine.build_e8_compressed_index(scale=0.0)
    eng_bad_dim = LiteJepaLeanLMEngine(indexed_theorems=[], latent_dim=10)
    with pytest.raises(ValueError):
        eng_bad_dim.build_e8_compressed_index(scale=0.05)


def test_lite_e8_topk_receipt_integrity_and_zero_private_tokens() -> None:
    assert RECEIPT_PATH.is_file(), f"Missing sealed receipt: {RECEIPT_PATH}"
    data = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    expected_sha = data.pop("receipt_sha256")
    actual_sha = hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert actual_sha == expected_sha

    assert data["torch_free_verified"] is True
    assert data["e8_bank_stats"]["all_e8_codewords_valid"] is True
    assert data["summary"]["exact_topk5_parity_pct"] == 100.0
    assert data["summary"]["mean_pruned_fraction"] > 0.30
    assert data["summary"]["ram_compression_ratio_vs_float64"] > 7.0

    forbidden = re.compile(
        "|".join(
            [
                "veri" + "dial",
                r"\bsun" + r"dial\b",
                "optimal_" + "energy",
                "optimal_" + "universality",
                "SocrateAI-" + "Numerica",
                "numerica" + "_repo",
                "runux-ai" + "-runtime",
            ]
        ),
        re.IGNORECASE,
    )
    for path in (
        REPO_ROOT / "src" / "hivemind" / "jepa" / "jepa_leanlm_lite.py",
        REPO_ROOT / "scripts" / "run_jepa_leanlm_lite_e8_benchmark.py",
        RECEIPT_PATH,
    ):
        assert forbidden.findall(path.read_text(encoding="utf-8")) == [], f"Private token found in {path}"
