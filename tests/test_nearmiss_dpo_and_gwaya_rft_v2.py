# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Tests for within-cluster near-miss DPO/SimPO objective and T4 DPO / GWAYA-RFT v2 drivers."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from hivemind.jepa.nearmiss_dpo_objective import (
    DPO_LOSS_MODES,
    build_within_cluster_preference_pairs,
    normalized_dpo_reward,
    split_clusters_disjoint,
    within_cluster_dpo_loss,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_normalized_dpo_reward_and_loss_numpy() -> None:
    # Boilerplate-biased negative has higher raw policy log-prob (-0.2 vs -0.5),
    # yet subtracting frozen reference flips preference cleanly to the verified positive!
    r_pos = normalized_dpo_reward(-0.5, -1.2, beta=2.0)  # +1.4
    r_neg = normalized_dpo_reward(-0.2, -0.1, beta=2.0)  # -0.2
    assert r_pos > r_neg
    assert normalized_dpo_reward(-0.5, None, beta=2.0) == -1.0

    for mode in DPO_LOSS_MODES:
        ref_p = np.array([-1.2, -1.1]) if mode == "norm_dpo" else None
        ref_n = np.array([-0.1, -0.2]) if mode == "norm_dpo" else None
        pi_p = np.array([-0.5, -0.4])
        pi_n = np.array([-0.9, -1.0]) if mode == "simpo" else np.array([-0.2, -0.3])
        loss, metrics = within_cluster_dpo_loss(pi_p, pi_n, ref_p, ref_n, mode=mode, beta=2.0, gamma=0.1, label_smoothing=0.05)
        assert np.isfinite(loss) and loss > 0.0
        assert metrics["pref_acc"] == 1.0 and metrics["mean_margin"] > 0.0

    # Validation checks
    with pytest.raises(ValueError, match="Unsupported mode"):
        within_cluster_dpo_loss([0.0], [0.0], mode="bogus")
    with pytest.raises(ValueError, match="beta"):
        within_cluster_dpo_loss([0.0], [0.0], beta=-1.0, mode="simpo")
    with pytest.raises(ValueError, match="label_smoothing"):
        within_cluster_dpo_loss([0.0], [0.0], label_smoothing=0.5, mode="simpo")
    with pytest.raises(ValueError, match="requires both"):
        within_cluster_dpo_loss([0.0], [0.0], mode="norm_dpo")
    with pytest.raises(ValueError, match="non-empty"):
        within_cluster_dpo_loss([], [], mode="simpo")


def test_within_cluster_dpo_loss_torch_parity_and_gradients() -> None:
    torch = pytest.importorskip("torch")
    for mode in DPO_LOSS_MODES:
        pp_np = np.array([-0.4, -0.6, -0.3], dtype=np.float32)
        pn_np = np.array([-0.8, -0.5, -1.1], dtype=np.float32)
        rp_np = np.array([-1.0, -1.0, -1.0], dtype=np.float32)
        rn_np = np.array([-0.5, -0.5, -0.5], dtype=np.float32)
        pp = torch.tensor(pp_np, requires_grad=True)
        pn = torch.tensor(pn_np, requires_grad=True)
        rp = torch.tensor(rp_np) if mode == "norm_dpo" else None
        rn = torch.tensor(rn_np) if mode == "norm_dpo" else None
        loss_t, m_t = within_cluster_dpo_loss(pp, pn, rp, rn, mode=mode)
        loss_n, m_n = within_cluster_dpo_loss(pp_np, pn_np, rp_np if rp is not None else None, rn_np if rn is not None else None, mode=mode)
        assert abs(float(loss_t.item()) - float(loss_n)) < 1e-5
        assert abs(m_t["mean_margin"] - m_n["mean_margin"]) < 1e-5
        loss_t.backward()
        assert pp.grad is not None and torch.all(pp.grad <= 0.0)
        assert pn.grad is not None and torch.all(pn.grad >= 0.0)


def test_within_cluster_pair_builder_and_disjoint_split() -> None:
    cands = [
        {"id": "c1_p1", "cluster": "t1", "label": 1, "code": "def f(x):\n    return x * 2\n"},
        {"id": "c1_p2", "cluster": "t1", "passed": True, "code": "def f(x):\n    return x + x\n"},
        {"id": "c1_n1", "cluster": "t1", "label": 0, "code": "def f(x):\n    return x + 1\n"},
        {"id": "c1_n2", "cluster": "t1", "passed": False, "code": "def f(x):\n    return x - 1\n"},
        {"id": "c1_dup", "cluster": "t1", "label": 0, "code": "def f(x):\n    return x * 2\n"},
        {"id": "c1_stub", "cluster": "t1", "label": 0, "code": "def f(x):\n    pass\n"},
        {"id": "c2_only_pos", "cluster": "t2", "label": 1, "code": "def g(x):\n    return x\n"},
        {"id": "empty_row", "cluster": "t3", "label": 1, "code": "   "},
        {"id": "no_cluster", "label": 1, "code": "def h(x):\n    return x\n"},
    ]
    pairs, stats = build_within_cluster_preference_pairs(cands, domain="python", max_pairs_per_cluster=3, language="python")
    assert stats["dropped_placeholders"] == 1
    assert stats["dropped_empty"] == 2
    assert stats["skipped_unpaired_clusters"] == 1
    assert stats["pairs_emitted"] == 3
    assert all(p.cluster == "t1" for p in pairs)
    assert all(p.chosen_code != p.rejected_code for p in pairs)
    assert isinstance(pairs[0].to_dict()["pair_sha256"], str)

    with pytest.raises(ValueError, match="max_pairs_per_cluster"):
        build_within_cluster_preference_pairs(cands, max_pairs_per_cluster=0)

    # Disjoint cluster split is invariant to input permutation and has zero cluster overlap
    rows = [{"cluster": f"k{i}", "v": j} for i in range(12) for j in range(3)]
    tr1, va1, meta1 = split_clusters_disjoint(rows, val_fraction=0.25, seed=7)
    tr2, va2, _ = split_clusters_disjoint(list(reversed(rows)), val_fraction=0.25, seed=7)
    assert meta1["val_clusters"] == 3 and meta1["train_clusters"] == 9
    assert {r["cluster"] for r in tr1}.isdisjoint({r["cluster"] for r in va1})
    assert {r["cluster"] for r in va1} == {r["cluster"] for r in va2}

    with pytest.raises(ValueError, match="val_fraction"):
        split_clusters_disjoint(rows, val_fraction=1.0)
    with pytest.raises(ValueError, match="at least 2"):
        split_clusters_disjoint([{"cluster": "only"}])
    with pytest.raises(ValueError, match="Cannot reserve"):
        split_clusters_disjoint([{"cluster": "a"}, {"cluster": "b"}], min_val_clusters=5)


def test_t4_dpo_and_gwaya_rft_v2_cli_dry_runs_and_guards(tmp_path: Path) -> None:
    cand_file = tmp_path / "cands.jsonl"
    lines = []
    for cid in range(6):
        lines.append(json.dumps({"id": f"p{cid}", "cluster": f"t{cid}", "label": 1, "prompt": f"q{cid}", "code": f"def f{cid}(x):\n    return x+{cid}\n"}))
        lines.append(json.dumps({"id": f"n{cid}", "cluster": f"t{cid}", "label": 0, "prompt": f"q{cid}", "code": f"def f{cid}(x):\n    return x-{cid+1}\n"}))
    cand_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    dpo_script = str(REPO_ROOT / "scripts" / "train_jepa_x2_nearmiss_dpo_t4.py")
    r_ok = subprocess.run(
        [sys.executable, dpo_script, "--domain", "quantum", "--candidates", str(cand_file), "--output-dir", str(tmp_path / "dpo_out"), "--mode", "simpo", "--dry-run"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert r_ok.returncode == 0, r_ok.stderr
    plan = json.loads(r_ok.stdout)
    assert plan["pair_stats"]["pairs_emitted"] == 6 and len(plan["receipt_sha256"]) == 64

    assert subprocess.run(
        [sys.executable, dpo_script, "--domain", "quantum", "--candidates", str(cand_file), "--output-dir", "/opt/hivemind/t4/bad", "--dry-run"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    ).returncode != 0
    assert subprocess.run(
        [sys.executable, dpo_script, "--domain", "quantum", "--candidates", str(cand_file), "--output-dir", str(tmp_path / "x"), "--max-gpu-seconds", "99999", "--dry-run"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    ).returncode != 0

    # GWAYA-RFT v2 dry-run: filters out placeholder pair and emits sealed plan
    raw_pairs = tmp_path / "raw_gwaya.jsonl"
    raw_pairs.write_text(
        json.dumps({"prompt": "sq", "accepted": "def sq(x):\n    return x*x\n", "rejected": "def sq(x):\n    return x+x\n", "language": "python"}) + "\n"
        + json.dumps({"prompt": "bad", "accepted": "def sq(x):\n    return x*x\n", "rejected": "def sq(x):\n    pass\n", "language": "python"}) + "\n",
        encoding="utf-8",
    )
    rft_script = str(REPO_ROOT / "scripts" / "train_gwaya_rft_v2_t4.py")
    r_rft = subprocess.run(
        [sys.executable, rft_script, "--tier", "gwaya-lite-7b", "--raw-pairs-jsonl", str(raw_pairs), "--output-dir", str(tmp_path / "rft_out"), "--dry-run"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert r_rft.returncode == 0, r_rft.stderr
    rft_plan = json.loads(r_rft.stdout)
    assert rft_plan["verified_pairs_kept"] == 1 and rft_plan["raw_pairs_rejected_by_gate"] == 1
    assert rft_plan["meets_vram_floor"] is True

    # Exploratory tier refused without opt-in flag; protected dir refused
    assert subprocess.run(
        [sys.executable, rft_script, "--tier", "gwenlaya-v4-9b", "--output-dir", str(tmp_path / "q"), "--dry-run"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    ).returncode != 0
    assert subprocess.run(
        [sys.executable, rft_script, "--tier", "gwaya-lite-3b", "--output-dir", "/opt/hivemind/t4/bad", "--dry-run"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    ).returncode != 0
