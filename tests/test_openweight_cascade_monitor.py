# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unit tests for Sparse Top-k TSV-M Whitening Fusion & Open-Weight Cascade Telemetry."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from hivemind.jepa.openweight_cascade_monitor import (
    OpenWeightSplitTracker,
    cosine_similarity_flat,
    export_cascade_to_dream_jsonl,
    tsv_m_sparse_fuse,
)


def test_tsv_m_sparse_fuse_resists_n24_dilution_vs_uniform_average() -> None:
    rng = np.random.default_rng(20261217)
    n_spec = 24
    deltas = {f"spec_{i:02d}": rng.normal(size=(16, 16)) for i in range(n_spec)}
    scores = {f"spec_{i:02d}": (0.95 if i == 0 else 0.05) for i in range(n_spec)}

    uniform = sum(deltas.values()) / float(n_spec)
    sparse_fused = tsv_m_sparse_fuse(deltas, scores, top_k=2)

    cos_uniform = cosine_similarity_flat(uniform, deltas["spec_00"])
    cos_sparse = cosine_similarity_flat(sparse_fused, deltas["spec_00"])
    assert cos_sparse > 0.90
    assert cos_sparse > cos_uniform + 0.40


def test_tsv_m_pure_python_fallback_and_validation_errors() -> None:
    d1 = [[1.0, 0.0], [0.0, 1.0]]
    d2 = [[1.0, 1.0], [0.0, 1.0]]
    fused_py = tsv_m_sparse_fuse({"a": d1, "b": d2}, {"a": 0.8, "b": 0.2}, top_k=2, use_pure_python=True)
    assert len(fused_py) == 2 and len(fused_py[0]) == 2
    assert cosine_similarity_flat(fused_py, d1) > 0.85

    fused_1d = tsv_m_sparse_fuse({"a": [3.0, 4.0]}, {"a": 1.0}, top_k=1, use_pure_python=True)
    assert math.isclose(cosine_similarity_flat(fused_1d, [3.0, 4.0]), 1.0, rel_tol=1e-5)

    with pytest.raises(ValueError):
        tsv_m_sparse_fuse({"a": d1}, {"a": 1.0}, top_k=0)
    with pytest.raises(ValueError):
        tsv_m_sparse_fuse({"a": d1}, {"a": 1.0}, eps=0.0)
    with pytest.raises(ValueError):
        tsv_m_sparse_fuse({"a": d1}, {"a": 0.0})
    with pytest.raises(ValueError):
        tsv_m_sparse_fuse({"a": [1.0, 2.0], "b": [1.0, 2.0, 3.0]}, {"a": 1.0, "b": 1.0})
    with pytest.raises(ValueError):
        cosine_similarity_flat([1.0, 2.0], [1.0])
    assert cosine_similarity_flat([0.0, 0.0], [1.0, 0.0]) == 0.0


def test_openweight_split_tracker_summary_and_retraining_weights() -> None:
    tr = OpenWeightSplitTracker()
    assert tr.summary()["open_weight_ratio"] == 0.0
    assert tr.retraining_sampling_weights() == {}

    tr.record("t1", "rust", "open_weight_t1", wave=1)
    tr.record("t2", "security", "open_weight_t2", wave=1, turn1_failure_bucket="import_or_api_hallucination")
    tr.record(
        "t3",
        "lean4",
        "frontier",
        wave=3,
        turn1_failure_bucket="lean_tactic_or_type_fail",
        turn2_failure_bucket="lean_tactic_or_type_fail",
    )
    tr.record(
        "t4",
        "physics",
        "frontier",
        wave=2,
        turn1_failure_bucket="math_or_assertion_fail",
        turn2_failure_bucket="math_or_assertion_fail",
    )

    s = tr.summary()
    assert s["total"] == 4
    assert s["open_weight_count"] == 2
    assert s["frontier_count"] == 2
    assert s["open_weight_ratio"] == 0.5
    assert s["turn1_ratio"] == 0.25
    assert s["turn2_repair_ratio"] == 0.25
    assert s["failure_histogram"]["lean_tactic_or_type_fail"] == 2
    weights = tr.retraining_sampling_weights()
    assert math.isclose(sum(weights.values()), 1.0, abs_tol=1e-3)
    assert weights["lean_tactic_or_type_fail"] == 0.4

    with pytest.raises(ValueError):
        tr.record("bad", "rust", "unknown_resolver")
    with pytest.raises(ValueError):
        tr.record("bad2", "rust", "frontier", turn1_failure_bucket="not_a_real_bucket")


def test_export_cascade_to_dream_jsonl_dedup_and_filtering(tmp_path: Path) -> None:
    traces = [
        {
            "task_id": "1",
            "domain": "rust",
            "prompt": "Implement AdaptivePrecisionSchedule",
            "failed_code": "fn bad() {}",
            "verified_code": "pub enum PrecisionTier { Fp8, Fp16, Fp32 }",
            "failure_bucket": "rust_borrow_or_trait_fail",
            "verifier_stderr": "E0308 mismatched types",
        },
        {
            "task_id": "1_dup",
            "domain": "rust",
            "prompt": "Implement AdaptivePrecisionSchedule",
            "failed_code": "fn bad2() {}",
            "verified_code": "pub enum PrecisionTier { Fp8, Fp16, Fp32 }",
            "failure_bucket": "rust_borrow_or_trait_fail",
            "verifier_stderr": "E0308",
        },
        {
            "task_id": "2_same",
            "domain": "lean4",
            "prompt": "Prove thm",
            "failed_code": "same",
            "verified_code": "same",
            "failure_bucket": "lean_tactic_or_type_fail",
        },
    ]
    res = export_cascade_to_dream_jsonl(traces, tmp_path)
    assert res == {"sft_count": 1, "dpo_count": 1, "grpo_count": 1, "skipped_count": 2}
    dpo = json.loads((tmp_path / "dpo.jsonl").read_text(encoding="utf-8").strip())
    assert dpo["chosen"].startswith("pub enum")
    assert dpo["rejected"] == "fn bad() {}"
    grpo = json.loads((tmp_path / "grpo.jsonl").read_text(encoding="utf-8").strip())
    assert len(grpo["rollouts"]) == 2 and grpo["rollouts"][0]["reward"] == 1.0
