# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Tests for order-sensitive pooling, honest AUROC contract, diagnostics, and Run 4 / scorer CLIs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from hivemind.jepa.honest_auroc import (
    bootstrap_auroc_ci,
    exact_auroc,
    filter_near_duplicates,
    hanley_mcneil_ci95,
    jaccard_similarity,
    paired_delta_auroc_ci,
    seal_receipt,
)
from hivemind.jepa.order_sensitive_pooling import (
    ORDER_SENSITIVE_POOL_MODES,
    make_run8_pool_adapter,
    masked_mean_pool_np,
    measure_reversal_sensitivity,
    order_sensitive_pool,
    order_sensitive_pool_np,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_order_sensitive_pooling_breaks_reversal_symmetry_and_preserves_shape() -> None:
    rng = np.random.default_rng(42)
    h = rng.standard_normal((3, 10, 24)).astype(np.float32)
    mask = np.ones((3, 10), dtype=np.float32)
    mask[0, 7:] = 0.0
    mask[1, 5:] = 0.0
    mask[2, 1:] = 0.0  # single-token edge case

    # Reference mean-pool is blind to reversal (within float32 tolerance)
    sens_hybrid = measure_reversal_sensitivity(h[:2], mask[:2], mode="mean_last_hybrid")
    assert sens_hybrid["mean_pool_reversal_l2"] < 1e-5
    assert sens_hybrid["order_sensitive_reversal_l2"] > 0.1

    for mode in ORDER_SENSITIVE_POOL_MODES:
        out = order_sensitive_pool_np(h, mask, mode=mode)
        assert out.shape == (3, 24)
        assert np.all(np.isfinite(out))
        assert np.allclose(out, order_sensitive_pool(h, mask, mode=mode), atol=1e-6)
        assert np.allclose(out, make_run8_pool_adapter(mode)(h, mask), atol=1e-6)
        s = measure_reversal_sensitivity(h[:2], mask[:2], mode=mode)
        if mode != "sinusoidal_pos_mean":
            assert s["order_sensitive_reversal_l2"] > 0.05

    # Masked padding must not affect mean or last_token output
    h_pad_mut = h.copy()
    h_pad_mut[0, 8:, :] = 999.0
    assert np.allclose(masked_mean_pool_np(h, mask), masked_mean_pool_np(h_pad_mut, mask))
    assert np.allclose(
        order_sensitive_pool_np(h, mask, mode="mean_last_hybrid"),
        order_sensitive_pool_np(h_pad_mut, mask, mode="mean_last_hybrid"),
    )

    with pytest.raises(ValueError, match="Unsupported pool mode"):
        order_sensitive_pool_np(h, mask, mode="bogus")
    with pytest.raises(ValueError, match="Unsupported pool mode"):
        make_run8_pool_adapter("bogus")
    with pytest.raises(ValueError, match="Shape mismatch"):
        order_sensitive_pool_np(h[:, :, :], mask[:, :4])


def test_order_sensitive_pooling_torch_parity_and_gradients() -> None:
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(7)
    h_np = rng.standard_normal((2, 6, 16)).astype(np.float32)
    m_np = np.array([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=np.float32)

    for mode in ORDER_SENSITIVE_POOL_MODES:
        h_t = torch.tensor(h_np, requires_grad=True)
        m_t = torch.tensor(m_np)
        out_t = order_sensitive_pool(h_t, m_t, mode=mode)
        out_np = order_sensitive_pool_np(h_np, m_np, mode=mode)
        assert out_t.shape == (2, 16)
        assert np.allclose(out_t.detach().numpy(), out_np, atol=1e-5)
        out_t.pow(2).sum().backward()
        assert h_t.grad is not None and torch.all(torch.isfinite(h_t.grad))

    with pytest.raises(ValueError, match="Unsupported pool mode"):
        order_sensitive_pool(torch.zeros((1, 2, 4)), torch.ones((1, 2)), mode="bogus")


def test_honest_auroc_exact_ties_dedup_and_paired_bootstrap() -> None:
    assert exact_auroc([2.0, 3.0], [0.0, 1.0]) == 1.0
    assert exact_auroc([0.0, 1.0], [2.0, 3.0]) == 0.0
    assert exact_auroc([1.0, 1.0], [1.0, 1.0]) == 0.5
    assert exact_auroc([1.0, 3.0], [1.0, 2.0]) == 0.625

    lo, hi = hanley_mcneil_ci95(0.75, 48, 48)
    assert 0.5 < lo < 0.75 < hi < 1.0
    assert jaccard_similarity(frozenset(), frozenset()) == 0.0

    with pytest.raises(ValueError):
        exact_auroc([], [1.0])
    with pytest.raises(ValueError):
        exact_auroc([float("nan")], [1.0])
    with pytest.raises(ValueError):
        bootstrap_auroc_ci([1.0], [0.0], n_boot=10)

    items = [
        {"id": "1", "prompt": "prove nat add comm", "code": "omega"},
        {"id": "2", "prompt": "completely fresh theorem about primes", "code": "simp"},
        {"id": "3", "prompt": "   ", "code": ""},
    ]
    kept, dropped = filter_near_duplicates(items, ["prove nat add comm"], max_jaccard=0.85)
    assert dropped == 1 and [x["id"] for x in kept] == ["2", "3"]
    kept_all, dropped0 = filter_near_duplicates(items, [], max_jaccard=0.85)
    assert dropped0 == 0 and len(kept_all) == 3

    rng = np.random.default_rng(123)
    bp = rng.normal(0.3, 1.0, size=30)
    bn = rng.normal(0.0, 1.0, size=30)
    tp = bp + 1.8
    tn = bn - 1.2
    boot = bootstrap_auroc_ci(tp, tn, n_boot=500, seed=1)
    assert boot["auroc"] > 0.9 and boot["ci_low"] < boot["auroc"] <= boot["ci_high"]
    paired = paired_delta_auroc_ci(bp, bn, tp, tn, n_boot=500, seed=1)
    assert paired["delta_auroc"] > 0.25 and paired["significant_positive"] is True

    # Large-N branch (> 4096 pairs) for both bootstrap and paired bootstrap
    lp = rng.normal(1.0, 1.0, size=70)
    ln = rng.normal(0.0, 1.0, size=70)
    assert bootstrap_auroc_ci(lp, ln, n_boot=120, seed=2)["auroc"] > 0.65
    assert paired_delta_auroc_ci(lp, ln, lp + 0.5, ln, n_boot=120, seed=2)["delta_auroc"] >= 0.0

    with pytest.raises(ValueError, match="aligned"):
        paired_delta_auroc_ci(bp, bn, tp[:-1], tn, n_boot=100)

    sealed = seal_receipt({"a": 1, "b": "x"})
    assert len(sealed["receipt_sha256"]) == 64


def test_auroc_diagnostics_run4_dry_run_and_scorer_cli(tmp_path: Path) -> None:
    # 1. Diagnostics analyzer matches committed Run 3 receipts
    diag_out = tmp_path / "diag.json"
    r_diag = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "analyze_jepa_x_auroc_diagnostics.py"), "--output", str(diag_out)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_diag.returncode == 0, r_diag.stderr
    diag = json.loads(diag_out.read_text(encoding="utf-8"))
    assert diag["run3_leanlm_trap_v3"]["control"]["final_trap_auroc"] == 0.6375
    assert diag["run3_leanlm_trap_v3"]["treatment"]["final_trap_auroc"] == 0.6367
    assert "7b" in diag["gwaya_lite_e16_t4"]
    raw_no_hash = {k: v for k, v in diag.items() if k != "receipt_sha256"}
    assert hashlib.sha256(json.dumps(raw_no_hash, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == diag["receipt_sha256"]

    # 2. Run 4 order-sensitive driver dry-run & protected path refusal
    r_dry = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_jepa_leanlm_run4_order_sensitive_t4.py"),
            "--arm",
            "treatment",
            "--dry-run",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_dry.returncode == 0, r_dry.stderr
    plan = json.loads(r_dry.stdout)
    assert plan["pool_mode"] == "mean_last_hybrid"
    assert plan["symmetry_probe"]["order_sensitive_reversal_l2"] > 0.1

    r_bad = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_jepa_leanlm_run4_order_sensitive_t4.py"),
            "--arm",
            "control",
            "--out-dir",
            "/opt/hivemind/t4/bad",
            "--dry-run",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_bad.returncode != 0 and "/opt/hivemind/t4/" in r_bad.stderr

    # 3. CPU honest AUROC scorer: baseline + paired treatment + fail-closed on small N
    base_pairs = tmp_path / "base.jsonl"
    treat_pairs = tmp_path / "treat.jsonl"
    train_file = tmp_path / "train.jsonl"
    train_file.write_text(json.dumps({"prompt": "duplicate training prompt xyz"}) + "\n", encoding="utf-8")

    b_lines, t_lines = [], []
    for i in range(25):
        b_lines.append(json.dumps({"id": f"p{i}", "label": 1, "energy": float((i % 5) - 2) * 0.2, "code": f"def f{i}(x): return x+{i}"}))
        t_lines.append(json.dumps({"id": f"p{i}", "label": 1, "energy": -2.5 - 0.01 * i, "code": f"def f{i}(x): return x+{i}"}))
        b_lines.append(json.dumps({"id": f"n{i}", "label": 0, "energy": float(((i + 1) % 5) - 2) * 0.2, "code": f"def f{i}(x): return x-{i}"}))
        t_lines.append(json.dumps({"id": f"n{i}", "label": 0, "energy": 1.5 + 0.01 * i, "code": f"def f{i}(x): return x-{i}"}))
    # Add one near-dup and one placeholder to verify both filters drop them
    b_lines.append(json.dumps({"id": "dup", "label": 1, "energy": -9.0, "prompt": "duplicate training prompt xyz", "code": "def d(x): return x"}))
    t_lines.append(json.dumps({"id": "dup", "label": 1, "energy": -9.0, "prompt": "duplicate training prompt xyz", "code": "def d(x): return x"}))
    b_lines.append(json.dumps({"id": "st", "label": 0, "energy": 9.0, "code": "def s(x):\n    pass\n"}))
    t_lines.append(json.dumps({"id": "st", "label": 0, "energy": 9.0, "code": "def s(x):\n    pass\n"}))
    base_pairs.write_text("\n".join(b_lines) + "\n", encoding="utf-8")
    treat_pairs.write_text("\n".join(t_lines) + "\n", encoding="utf-8")

    base_out = tmp_path / "base_out.json"
    treat_out = tmp_path / "treat_out.json"
    scorer = str(REPO_ROOT / "scripts" / "score_jepa_x2_honest_auroc.py")
    rb = subprocess.run(
        [
            sys.executable, scorer, "--domain", "rust_verus", "--phase", "baseline",
            "--pairs-jsonl", str(base_pairs), "--train-jsonl", str(train_file),
            "--audit-language", "python", "--n-boot", "300", "--output", str(base_out),
        ],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert rb.returncode == 0, rb.stderr
    b_doc = json.loads(base_out.read_text(encoding="utf-8"))
    assert b_doc["dropped_near_duplicates"] == 1
    assert b_doc["dropped_placeholders"] == 1
    assert b_doc["metrics"]["n_pos"] == 25 and b_doc["metrics"]["n_neg"] == 25

    rt = subprocess.run(
        [
            sys.executable, scorer, "--domain", "rust_verus", "--phase", "treatment",
            "--pairs-jsonl", str(treat_pairs), "--train-jsonl", str(train_file),
            "--baseline-json", str(base_out), "--audit-language", "python",
            "--n-boot", "300", "--output", str(treat_out),
        ],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert rt.returncode == 0, rt.stderr
    t_doc = json.loads(treat_out.read_text(encoding="utf-8"))
    assert t_doc["metrics"]["auroc"] == 1.0
    assert t_doc["paired_vs_baseline"]["significant_positive"] is True

    # Negative control: missing file refused fail-closed
    r_miss = subprocess.run(
        [sys.executable, scorer, "--domain", "missing_dom", "--phase", "baseline", "--output", str(tmp_path / "x.json")],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert r_miss.returncode != 0


def test_cluster_bootstrap_exactness_wider_ci_and_cli(tmp_path: Path) -> None:
    # 1. Correlated within-cluster scores: 8 clusters, 6 identical copies per cluster (48 pos, 48 neg).
    #    Cluster-level bootstrap MUST produce a strictly wider CI than item-level bootstrap.
    rng = np.random.default_rng(99)
    base_c_pos = np.array([1.2, 0.9, 0.2, 1.5, -0.4, 0.8, 0.1, 1.1])
    base_c_neg = np.array([0.3, 0.1, 0.7, 0.2, 0.5, -0.1, 0.6, 0.0])
    pos, neg, pc, nc = [], [], [], []
    for cid in range(8):
        for _ in range(6):
            pos.append(float(base_c_pos[cid]))
            neg.append(float(base_c_neg[cid]))
            pc.append(f"task_{cid}")
            nc.append(f"task_{cid}")

    res_item = bootstrap_auroc_ci(pos, neg, n_boot=2000, seed=7)
    res_clust = bootstrap_auroc_ci(pos, neg, pos_clusters=pc, neg_clusters=nc, n_boot=2000, seed=7)
    assert res_item["auroc"] == res_clust["auroc"]
    assert res_item["bootstrap_unit"] == "item" and res_item["power_adequate"] is True
    assert res_clust["bootstrap_unit"] == "cluster" and res_clust["n_clusters"] == 8
    assert res_clust["n_pos_clusters"] == 8 and res_clust["n_neg_clusters"] == 8
    assert res_clust["power_unit"] == "cluster" and res_clust["power_adequate"] is False
    assert (res_clust["ci_high"] - res_clust["ci_low"]) > (res_item["ci_high"] - res_item["ci_low"])

    # 2. Degenerate-draw handling when some clusters contain only positives or only negatives
    #    (plus single-cluster edge case for both bootstrap and paired delta).
    deg = bootstrap_auroc_ci([1.0, 2.0], [0.0, 0.5], pos_clusters=["p1", "p2"], neg_clusters=["n1", "n2"], n_boot=400, seed=3)
    assert deg["skipped_degenerate_draws"] > 0 and deg["valid_boot_draws"] + deg["skipped_degenerate_draws"] == 400
    one = bootstrap_auroc_ci([1.0, 2.0], [0.0, 0.5], pos_clusters=["only", "only"], neg_clusters=["only", "only"], n_boot=200)
    assert one["ci_low"] == one["ci_high"] == one["auroc"]

    # 3. Paired cluster bootstrap
    tp = (np.asarray(pos) + 1.5).tolist()
    tn = (np.asarray(neg) - 1.5).tolist()
    paired_c = paired_delta_auroc_ci(pos, neg, tp, tn, pos_clusters=pc, neg_clusters=nc, n_boot=1000, seed=11)
    assert paired_c["bootstrap_unit"] == "cluster" and paired_c["n_clusters"] == 8
    assert paired_c["delta_auroc"] > 0.2 and paired_c["significant_positive"] is True
    assert paired_c["power_adequate"] is False
    paired_one = paired_delta_auroc_ci([1.0], [0.0], [2.0], [0.0], pos_clusters=["c0"], neg_clusters=["c0"], n_boot=200)
    assert paired_one["ci_low"] == paired_one["ci_high"] == 0.0

    # Validation errors
    with pytest.raises(ValueError, match="both"):
        bootstrap_auroc_ci(pos, neg, pos_clusters=pc, n_boot=100)
    with pytest.raises(ValueError, match="both"):
        paired_delta_auroc_ci(pos, neg, tp, tn, neg_clusters=nc, n_boot=100)
    with pytest.raises(ValueError, match="lengths"):
        bootstrap_auroc_ci(pos, neg, pos_clusters=pc[:-1], neg_clusters=nc, n_boot=100)

    # 4. CLI end-to-end with `cluster` column (8 clusters x 8 items = 64 items) + --min-clusters gate
    scorer = str(REPO_ROOT / "scripts" / "score_jepa_x2_honest_auroc.py")
    p_base = tmp_path / "c_base.jsonl"
    p_treat = tmp_path / "c_treat.jsonl"
    b_rows, t_rows = [], []
    for cid in range(8):
        for k in range(4):
            b_rows.append(json.dumps({"id": f"p_{cid}_{k}", "label": 1, "score": float(rng.normal(0.0, 0.5)), "cluster": f"t{cid}"}))
            t_rows.append(json.dumps({"id": f"p_{cid}_{k}", "label": 1, "score": 2.0 + 0.01 * k, "cluster": f"t{cid}"}))
            b_rows.append(json.dumps({"id": f"n_{cid}_{k}", "label": 0, "score": float(rng.normal(0.0, 0.5)), "cluster": f"t{cid}"}))
            t_rows.append(json.dumps({"id": f"n_{cid}_{k}", "label": 0, "score": -2.0 - 0.01 * k, "cluster": f"t{cid}"}))
    p_base.write_text("\n".join(b_rows) + "\n", encoding="utf-8")
    p_treat.write_text("\n".join(t_rows) + "\n", encoding="utf-8")

    out_b = tmp_path / "cb.json"
    out_t = tmp_path / "ct.json"
    rb = subprocess.run(
        [sys.executable, scorer, "--domain", "rust_verus", "--phase", "baseline", "--pairs-jsonl", str(p_base), "--n-boot", "400", "--output", str(out_b)],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert rb.returncode == 0, rb.stderr
    db = json.loads(out_b.read_text(encoding="utf-8"))
    assert db["bootstrap_unit"] == "cluster" and db["n_clusters"] == 8 and db["metrics"]["power_adequate"] is False
    assert len(db["pos_clusters_by_id"]) == 32

    rt = subprocess.run(
        [sys.executable, scorer, "--domain", "rust_verus", "--phase", "treatment", "--pairs-jsonl", str(p_treat), "--baseline-json", str(out_b), "--n-boot", "400", "--output", str(out_t)],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert rt.returncode == 0, rt.stderr
    dt = json.loads(out_t.read_text(encoding="utf-8"))
    assert dt["paired_vs_baseline"]["bootstrap_unit"] == "cluster" and dt["paired_vs_baseline"]["n_clusters"] == 8

    # Strict --min-clusters 12 refuses 8-cluster file fail-closed
    r_refuse = subprocess.run(
        [sys.executable, scorer, "--domain", "rust_verus", "--phase", "baseline", "--pairs-jsonl", str(p_base), "--min-clusters", "12", "--output", str(tmp_path / "x.json")],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert r_refuse.returncode != 0 and "underpowered_clusters" in r_refuse.stderr
