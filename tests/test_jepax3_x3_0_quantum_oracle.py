"""X3-0: the QuantumLM oracle instrument. Toolchain tests skip without Qiskit/Stim/QuTiP; fail-closed tests always run."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import quantum_x3_oracle as x3o  # noqa: E402
from quantum_x3_task_bank import QUANTUM_X3_TASKS  # noqa: E402
import quantumlm_oracle_verifier as qm  # noqa: E402


def _have_toolchain() -> bool:
    try:
        x3o.probe_toolchain()
        return True
    except x3o.ToolchainNotRun:
        return False


needs_toolchain = pytest.mark.skipif(not _have_toolchain(), reason="Qiskit/Stim/QuTiP not available: not_run")


def test_bank_shape() -> None:
    assert len(QUANTUM_X3_TASKS) >= x3o.MIN_TASKS
    assert len({t.task_id for t in QUANTUM_X3_TASKS}) == len(QUANTUM_X3_TASKS)
    assert not {t.task_id for t in QUANTUM_X3_TASKS} & {t.task_id for t in qm.QUANTUM_BENCHMARK_TASKS}
    for t in QUANTUM_X3_TASKS:
        assert t.split == "test" and t.reference_code != t.wrong_code
        compile(t.reference_code, t.task_id, "exec")
        compile(t.wrong_code, t.task_id, "exec")


def test_missing_toolchain_is_not_run(tmp_path: Path) -> None:
    missing = str(tmp_path / "no_such_python")
    audit = x3o.audit_bank(QUANTUM_X3_TASKS, python_bin=missing)
    assert audit["status"] == "not_run" and audit["tasks"] == []
    with pytest.raises(x3o.ToolchainNotRun):
        x3o.verify_x3_task(QUANTUM_X3_TASKS[0], QUANTUM_X3_TASKS[0].reference_code, python_bin=missing)
    assert x3o.sample_pass_rate([], 8) is None
    assert x3o.x3_composite(1.0, 1.0, 1.0, None) is None


def test_interpreter_without_libraries_is_not_run(tmp_path: Path) -> None:
    fake = tmp_path / "python_without_qiskit"
    fake.write_text("#!/bin/sh\necho 'ModuleNotFoundError: No module named qiskit' >&2\nexit 1\n")
    fake.chmod(0o755)
    assert x3o.audit_bank(QUANTUM_X3_TASKS, python_bin=str(fake))["status"] == "not_run"


def test_component_and_composite_depend_on_oracle_verdicts() -> None:
    per_task = [{"turn1_n_passed": 8}, {"turn1_n_passed": 0}, {"turn1_n_passed": 2}]
    assert x3o.sample_pass_rate(per_task, 8) == pytest.approx(10 / 24)
    assert x3o.x3_composite(0.0, 0.0, 0.0, 0.0) == 0.0
    assert x3o.x3_composite(0.5, 0.5, 1.0, 0.2) == 53.0


def test_loop_quantum_component_is_not_hard_coded() -> None:
    import jepa_x_v2_autonomous_improvement_loop as loop

    assert loop.local_component("quantum", {"summary": {"sample_pass_rate": 0.25}}) == 0.25
    assert loop.local_component("bio", {"summary": {"sample_pass_rate": 0.25}}) == 1.0


@needs_toolchain
def test_every_positive_passes_and_every_negative_fails_on_an_assertion() -> None:
    audit = x3o.audit_bank(QUANTUM_X3_TASKS)
    assert audit["status"] == "pass", [r for r in audit["tasks"] if r["status"] != "pass"]
    assert audit["positives_passed"] == audit["negatives_failed_on_assertion"] == len(QUANTUM_X3_TASKS)


@needs_toolchain
def test_early_exit_and_crash_are_not_passes() -> None:
    task = QUANTUM_X3_TASKS[0]
    for body in ("import sys\nsys.exit(0)\n", "import os\nos._exit(0)\n"):
        assert not x3o.verify_x3_task(task, "```python\n" + body + task.reference_code + "```")["passed"]
    crash = x3o.verify_x3_task(task, "def psi_plus():\n    raise ValueError('x')\n")
    assert crash["stage"] == "quantum_check_failed" and not crash["passed"]


def test_rescore_x3_bank_wiring_without_a_gpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Drives `rescore --task-bank x3` end to end with the model, backbone and oracle stubbed."""
    import json
    import types
    from unittest.mock import MagicMock

    torch = pytest.importorskip("torch")
    import jepa_x_v2_autonomous_improvement_loop as loop
    import rescore_jepa_x_bio_quantum as rescore

    def _stub(name: str, **attrs: object) -> None:
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(**attrs))

    _stub("run_jepa_leanlm_overnight_run6_t4", load_lambada_prose_eval=lambda **k: ([], None))
    _stub("run_jepa_leanlm_run7_t4", QWEN25_CODER_7B_LOCAL_DIR="x", STAGE7C_LAYERS=(),
          calibrate_thin_v0_on_wikitext_cpu_gram=lambda *a, **k: ({"m": None}, None),
          load_run7_backbone=lambda *a, **k: (MagicMock(), MagicMock()),
          wrap_backbone_thin_projected_lora=lambda *a, **k: {"m": MagicMock(lora_A=torch.zeros(1), lora_B=torch.zeros(1))})
    _stub("run_jepa_leanlm_run8_overnight_limits_t4", load_disjoint_lambada_calibration=lambda **k: ([], None))
    _stub("run_jepa_leanlm_scaleup_run5_t4", check_vram_guard=lambda *a: 0, evict_local_ollama_if_loaded=lambda: None,
          load_wikitext2_disjoint_prose=lambda **k: ([], [], None))
    _stub("run_jepa_x_sci_specialist_p0_t4",
          generate_candidates=lambda model, tok, prompt, num_samples: ["good"] + ["bad"] * (num_samples - 1),
          eval_latent_retrieval_and_rankme=lambda *a, **k: {
              "symmetry_renamed_pure_latent": {"recall_at_5": 0.5}, "rankme": 1.0})
    monkeypatch.setattr(loop, "wait_for_polite_t4_window", lambda **k: None)
    monkeypatch.setattr(loop, "_load_v2_domain_spec", lambda *a, **k: {
        "tasks": [], "verify_fn": None, "symmetry_fn": None, "eval_128": [], "local_checks": {}})
    monkeypatch.setattr(x3o, "probe_toolchain", lambda *a: {})
    monkeypatch.setattr(x3o, "verify_x3_task", lambda task, c: {"passed": c == "good", "dense_reward": 1.0})
    ck = tmp_path / "ck.pt"
    torch.save({"lora_state_dict": {"m": {"lora_A": torch.zeros(1), "lora_B": torch.zeros(1)}}}, ck)
    out = tmp_path / "r.json"
    assert rescore.main(["--domain", "quantum", "--task-bank", "x3", "--checkpoint", str(ck), "--num-samples", "4",
                         "--out", str(out)]) == 0
    r = json.loads(out.read_text())
    assert r["n_test_tasks"] == 48 and r["verdict"] == "BASELINE_RECORDED"
    assert r["composite_published_mean"] is None
    assert r["composite_x3_0_mean"] == 40 + 30 + 7.5 + 3.75
    assert [s["oracle_sample_pass_rate"] for s in r["per_seed"]] == [0.25] * 5


@needs_toolchain
def test_model_shaped_output_is_extracted_and_passes() -> None:
    """The model continues after `def sig:`, so score the body alone, and a fenced full solution."""
    from concurrent.futures import ThreadPoolExecutor

    def _both(t):
        body = t.reference_code.split("def ", 1)[1].split("\n", 1)[1]
        fenced = f"```python\n{t.reference_code}```\n"
        return t.task_id, x3o.verify_x3_task(t, body)["stage"], x3o.verify_x3_task(t, fenced)["stage"]

    with ThreadPoolExecutor(max_workers=2) as pool:
        bad = [r for r in pool.map(_both, QUANTUM_X3_TASKS) if r[1:] != ("quantum_oracle_passed",) * 2]
    assert not bad
