# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unit tests for Run 8F/encoder-disjoint Trap v3, QuantumLM real local checks + dedup, and BioLM Amendment B2."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import benchmark_lean_trap_v3 as trap_v3  # noqa: E402
import build_biolm_b2_tasks as b2_build  # noqa: E402
import mine_local_projects_jepa_x_corpus as miner  # noqa: E402
import quantumlm_oracle_verifier as qm  # noqa: E402
import rescore_jepa_x_bio_quantum as rescore  # noqa: E402
import train_jepa_x_biolm_b2 as b2_train  # noqa: E402


@dataclass
class _StubTheorem:
    theorem_signature: str
    proof_term: str = ":= by rfl"


def test_trap_v3_encoder_disjoint_run6f_excludes_train_split() -> None:
    theorems = [_StubTheorem(f"theorem demo_{i} (n : Nat) : n + {i} = {i} + n") for i in range(200)]
    kept, excluded = trap_v3.filter_encoder_disjoint_run6f(theorems, list(range(len(theorems))))
    assert excluded > 150
    assert len(kept) + excluded == 200
    assert len(kept) >= 4
    # Re-filtering kept indices must exclude 0 items (idempotent)
    kept2, excluded2 = trap_v3.filter_encoder_disjoint_run6f(theorems, kept)
    assert kept2 == kept and excluded2 == 0


def test_trap_v3_embed_hf_mean_pool_returns_unit_vectors_on_cpu() -> None:
    class _TinyBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(64, 16)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, use_cache: bool = False):
            return SimpleNamespace(last_hidden_state=self.emb(input_ids))

    class _TinyCausal(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _TinyBackbone()

    def _tiny_tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=32):
        rows = [[(ord(ch) % 60) + 1 for ch in t[:8]] or [1] for t in batch]
        m = max(len(r) for r in rows)
        ids = torch.tensor([r + [0] * (m - len(r)) for r in rows], dtype=torch.long)
        mask = torch.tensor([[1] * len(r) + [0] * (m - len(r)) for r in rows], dtype=torch.long)
        return {"input_ids": ids, "attention_mask": mask}

    z = trap_v3.embed_hf_mean_pool(_TinyCausal(), _tiny_tok, ["theorem a : True", "theorem b (x : Nat) : x = x"], device="cpu")
    assert z.shape == (2, 16)
    norms = torch.linalg.norm(z, dim=-1)
    assert torch.allclose(norms, torch.ones(2), atol=1e-5)


def test_quantumlm_parametric_corpus_removes_rx_decomp_and_decontaminates() -> None:
    pairs = miner.generate_parametric_quantum_pairs(n_pairs=60)
    assert len(pairs) >= 30
    assert all("rx_decomp" not in p["source"] for p in pairs)
    assert any("cz_phase_kickback" in p["source"] for p in pairs)

    # Negative control: injecting a leaking rx_decomp pair or exact test reference must be dropped
    rx_task = next(t for t in qm.QUANTUM_BENCHMARK_TASKS if t.task_id == "q_test_rx_from_h_rz_h")
    dirty = [
        {"domain": "quantum", "source": "parametric_quantum:rx_decomp_0", "view_a": "x", "view_b": "y"},
        {"domain": "quantum", "source": "local_project:leak", "view_a": rx_task.prompt, "view_b": rx_task.reference_code},
        pairs[0],
    ]
    cleaned = miner.decontaminate_quantum_pairs_against_tests(dirty)
    assert len(cleaned) == 1
    assert cleaned[0]["source"] == pairs[0]["source"]


def test_quantumlm_local_checks_require_real_executed_pytest(tmp_path: Path) -> None:
    # 1. Empty repo (files only, no tests) must NOT award local_project_pass_rate=1.0
    empty_repo = tmp_path / "empty_quantum_repo"
    empty_repo.mkdir()
    (empty_repo / "circuit.py").write_text("x = 1\n", encoding="utf-8")
    r_empty = qm.run_local_quantum_project_checks(quantum_repo_dir=empty_repo, python_bin=sys.executable)
    assert r_empty["quantum_computing_repo_present"] is True
    assert r_empty["executed_real_tests"] is False
    assert r_empty["pytest_passed"] is False
    assert r_empty["local_project_pass_rate"] == 0.0
    assert rescore.local_pass_rate(r_empty) == 0.0

    # 2. Failing pytest suite must report executed_real_tests=True, pytest_passed=False, rate=0.0
    fail_repo = tmp_path / "fail_quantum_repo"
    fail_repo.mkdir()
    (fail_repo / "test_fail.py").write_text("def test_bad():\n    assert 1 == 2\n", encoding="utf-8")
    r_fail = qm.run_local_quantum_project_checks(quantum_repo_dir=fail_repo, python_bin=sys.executable)
    assert r_fail["executed_real_tests"] is True
    assert r_fail["pytest_passed"] is False
    assert r_fail["local_project_pass_rate"] == 0.0
    assert rescore.local_pass_rate(r_fail) == 0.0

    # 3. Passing pytest suite must report executed_real_tests=True, pytest_passed=True, rate=1.0
    ok_repo = tmp_path / "ok_quantum_repo"
    ok_repo.mkdir()
    (ok_repo / "test_ok.py").write_text("def test_unitary():\n    assert abs(1.0 - 1.0) < 1e-9\n", encoding="utf-8")
    r_ok = qm.run_local_quantum_project_checks(quantum_repo_dir=ok_repo, python_bin=sys.executable)
    assert r_ok["executed_real_tests"] is True
    assert r_ok["pytest_passed"] is True
    assert r_ok["local_project_pass_rate"] == 1.0
    assert rescore.local_pass_rate(r_ok) == 1.0


def _make_b2_payload(n_val: int, n_ext: int, n_train: int = 20, *, max_sim: float = 0.25) -> dict:
    tasks = []
    for split, count in (("validation", n_val), ("test_ext", n_ext), ("train", n_train)):
        for i in range(count):
            tasks.append(
                {
                    "task_id": f"b2_{split}_{i}",
                    "split": split,
                    "category": "owner_repo_b2",
                    "title": f"t_{split}_{i}",
                    "prompt": f"Write `fn_{i}(x)`. Returns x + {i}.\n```python\ndef fn_{i}(x):\n",
                    "reference_code": f"def fn_{i}(x):\n    return x + {i}\n",
                    "wrong_code": f"def fn_{i}(x):\n    return None\n",
                    "test_harness": f"assert fn_{i}(1) == {1 + i}\n",
                    "max_similarity_to_historical_tests": max_sim,
                    "n_cases": 1,
                }
            )
    sha = hashlib.sha256(json.dumps(tasks, sort_keys=True).encode("utf-8")).hexdigest()
    return {"schema": "hivemind.jepa_x.biolm_b2_tasks.v1", "tasks": tasks, "tasks_sha256": sha}


def test_biolm_b2_enforces_min_12_val_and_8_ext_fail_closed(tmp_path: Path) -> None:
    # Negative control 1: B1-like 3 validation tasks MUST be refused
    bad_val_path = tmp_path / "b2_under_val.json"
    bad_val_path.write_text(json.dumps(_make_b2_payload(n_val=3, n_ext=8)), encoding="utf-8")
    assert b2_train.main(["--tasks-json", str(bad_val_path), "--check-only"]) == 2

    # Negative control 2: trying to lower --min-val-tasks below 12 MUST be refused
    assert b2_train.main(["--tasks-json", str(bad_val_path), "--min-val-tasks", "3", "--check-only"]) == 2

    # Negative control 3: insufficient extended test tasks (< 8) MUST be refused
    bad_ext_path = tmp_path / "b2_under_ext.json"
    bad_ext_path.write_text(json.dumps(_make_b2_payload(n_val=12, n_ext=2)), encoding="utf-8")
    assert b2_train.main(["--tasks-json", str(bad_ext_path), "--check-only"]) == 2

    # Negative control 4: near-duplicate similarity >= 0.85 MUST be refused
    bad_dup_path = tmp_path / "b2_dup.json"
    bad_dup_path.write_text(json.dumps(_make_b2_payload(n_val=12, n_ext=8, max_sim=0.91)), encoding="utf-8")
    assert b2_train.main(["--tasks-json", str(bad_dup_path), "--check-only"]) == 2

    # Positive control: >= 12 validation AND >= 8 extended test tasks passes --check-only cleanly
    good_path = tmp_path / "b2_good.json"
    good_path.write_text(json.dumps(_make_b2_payload(n_val=12, n_ext=8)), encoding="utf-8")
    assert b2_train.main(["--tasks-json", str(good_path), "--check-only"]) == 0


def test_biolm_b2_builder_end_to_end_and_strict_gate(tmp_path: Path) -> None:
    repo = tmp_path / "synth_bio_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "src" / "metrics.py").write_text(
        "import math\n\n"
        "def gc_fraction(seq: str) -> float:\n"
        '    """Compute GC fraction of a DNA string."""\n'
        "    if not seq:\n"
        "        return 0.0\n"
        "    gc = sum(1 for ch in seq.upper() if ch in ('G', 'C'))\n"
        "    return gc / len(seq)\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_metrics.py").write_text(
        "from src.metrics import gc_fraction\n"
        "def test_gc():\n"
        "    assert abs(gc_fraction('GCAT') - 0.5) < 1e-6\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "b2_tasks.json"
    # With only 1 task, strict gate MUST exit 2 (refusal)
    rc_strict = b2_build.main(["--repo", f"synth={repo}", "--python", sys.executable, "--out", str(out_json)])
    assert rc_strict == 2
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["b2_gate_passed"] is False
    assert len(data["tasks"]) == 1
    assert data["tasks"][0]["split"] in ("train", "validation", "test_ext")


def test_release_gcp_gpu_and_cpu_vms_script_finops_guards() -> None:
    import subprocess

    script = SCRIPTS_DIR / "release_gcp_gpu_and_cpu_vms.sh"
    assert script.is_file()
    syn = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
    assert syn.returncode == 0, syn.stderr

    txt = script.read_text(encoding="utf-8")
    assert "socrate-forwarding-rule" in txt and "34.54.227.33" in txt
    assert "socreateai-agora-hermes-node1" in txt
    assert "hm-kafka-" in txt and "scheduler jobs pause" in txt
    assert "refusing to delete persistent GPU VM" in txt

    dry = subprocess.run(
        ["bash", str(script), "--dry-run", "--wait-spot", "--cpu-vm", "my-cpu-vm:us-central1-a"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry.returncode == 0, dry.stderr
    assert "DRY-RUN" in dry.stdout
    assert "socreateai-agora-hermes-node1" in dry.stdout
    assert "my-cpu-vm:us-central1-a" in dry.stdout
    assert "34.54.227.33" in dry.stdout

