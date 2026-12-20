# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CPU tests for the held-out AUROC gate and adapter registry, with fake scorers (no model, no GPU)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from hivemind.jepa import heldout_adapter_gate as gate  # noqa: E402

TRAIN = [{"cluster": "train_task", "chosen_code": "zzzz qqqq", "rejected_code": "yyyy wwww"}]


def _code(c: int, k: int, label: int, length: int) -> str:
    head = f"{'G' if label else 'B'}|{c}|{k}|"
    return head + chr(0x100 + c * 8 + k * 2 + label) * (length - len(head))


def _rows(n_clusters: int = 14, per_class: int = 3, *, length_signal: bool = False) -> list[dict]:
    rows = []
    for c in range(n_clusters):
        for k in range(per_class):
            for label in (1, 0):
                # length_signal: valid code is mostly longer; otherwise both classes share the same lengths
                length = 40 + 4 * k + (6 * label if length_signal else 0)
                rows.append({"task_id": f"t{c:02d}", "prompt": f"solve t{c}", "body": _code(c, k, label, length),
                             "passed": bool(label)})
    return rows


def _noise(code: str) -> float:
    return (sum(map(ord, code)) * 2654435761 % 1000) / 1000.0


def _skilled(prompt: str, code: str) -> tuple[float, float]:
    return (10.0 if code.startswith("G") else 0.0) + _noise(code), _noise(code)


def _length_only(prompt: str, code: str) -> tuple[float, float]:
    return float(len(code)), _noise(code)


def _adapter_dir(tmp_path: Path, name: str = "adapter") -> Path:
    d = tmp_path / name
    d.mkdir()
    (d / "adapter_model.safetensors").write_bytes(b"weights")
    (d / "adapter_config.json").write_text("{}")
    return d


def _register(tmp_path: Path, rows, scorer):
    adapter = _adapter_dir(tmp_path)
    report = gate.evaluate_heldout(rows, scorer, train_pairs=TRAIN, n_boot=500)
    receipt, registry = tmp_path / "eval.json", tmp_path / "registry.json"
    gate.write_eval_receipt(receipt, report, adapter_dir=adapter, base_model="base", domain="bio")
    gate.register_adapter(registry, adapter_dir=adapter, base_model="base", receipt_path=receipt)
    return report, adapter, receipt, registry


def test_skilled_adapter_is_met_and_loadable(tmp_path: Path) -> None:
    report, adapter, _, registry = _register(tmp_path, _rows(), _skilled)
    assert report["verdict"] == "MET", report["reasons"]
    assert report["delta_vs_base"]["ci_low"] > 0 and report["delta_vs_base"]["bootstrap_unit"] == "cluster"
    assert gate.load_promotable_adapter(registry, adapter)["promotable"] is True


def test_length_only_signal_is_not_promoted(tmp_path: Path) -> None:
    report, adapter, _, registry = _register(tmp_path, _rows(length_signal=True), _length_only)
    assert report["n_clusters"] == 14 and report["n_pos"] >= 24  # large enough: the refusal is not for size
    assert report["delta_vs_base"]["ci_low"] > 0  # it does beat the base model ...
    assert report["verdict"] == "NOT_MET"  # ... but not the length-only control
    with pytest.raises(gate.AdapterNotPromotable):
        gate.load_promotable_adapter(registry, adapter)


@pytest.mark.parametrize("rows", [_rows(n_clusters=3, per_class=12), _rows(n_clusters=14, per_class=1)])
def test_too_few_clusters_or_items_is_inconclusive(tmp_path: Path, rows: list[dict]) -> None:
    report, adapter, _, registry = _register(tmp_path, rows, _skilled)
    assert report["verdict"] == "INCONCLUSIVE" and not report["promotable"]
    with pytest.raises(gate.AdapterNotPromotable):
        gate.load_promotable_adapter(registry, adapter)


def test_loader_refuses_tampering_and_unknown_adapters(tmp_path: Path) -> None:
    _, adapter, receipt, registry = _register(tmp_path, _rows(), _skilled)
    with pytest.raises(gate.AdapterNotPromotable):
        gate.load_promotable_adapter(registry, _adapter_dir(tmp_path, "other"))
    (adapter / "adapter_model.safetensors").write_bytes(b"other weights")
    with pytest.raises(gate.AdapterNotPromotable, match="changed"):
        gate.load_promotable_adapter(registry, adapter)
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    receipt.write_text(receipt.read_text() + " ")
    with pytest.raises(gate.AdapterNotPromotable, match="receipt changed"):
        gate.load_promotable_adapter(registry, adapter)


def test_hand_edited_registry_verdict_is_refused(tmp_path: Path) -> None:
    _, adapter, _, registry = _register(tmp_path, _rows(length_signal=True), _length_only)
    reg = json.loads(registry.read_text())
    for entry in reg["adapters"].values():
        entry.update(verdict="MET", promotable=True)
    registry.write_text(json.dumps(reg))
    with pytest.raises(gate.AdapterNotPromotable):
        gate.load_promotable_adapter(registry, adapter)


def test_pairs_are_deduplicated_and_overlap_refused() -> None:
    pair = {"cluster": "a", "prompt": "p", "chosen_code": "good", "rejected_code": "bad"}
    assert len(gate.heldout_items([pair, pair])) == 2
    with pytest.raises(ValueError, match="overlap"):
        gate.evaluate_heldout([pair], _skilled, train_pairs=[{**pair}])


def test_empty_prompt_is_refused() -> None:
    with pytest.raises(gate.EmptyPromptError):
        gate.fill_prompts([{"task_id": "unknown", "body": "x"}], {})
    with pytest.raises(gate.EmptyPromptError):
        gate.evaluate_heldout([{"task_id": "a", "prompt": " ", "body": "x", "passed": True}], _skilled, train_pairs=[])
    assert gate.fill_prompts([{"task_id": "a"}], {"a": "do a"})[0]["prompt"] == "do a"


def _train_args(tmp_path: Path, rows: list[dict]) -> list[str]:
    path = tmp_path / "candidates.json"
    path.write_text(json.dumps({"rows": rows}))
    return ["--domain", "python", "--candidates", str(path), "--output-dir", str(tmp_path / "out"),
            "--skip-gwaya-filter", "--dry-run"]


def test_trainer_exits_2_on_empty_prompt(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import train_jepa_x2_nearmiss_dpo_t4 as trainer

    rows = _rows(n_clusters=4)
    assert trainer.main(_train_args(tmp_path, rows)) == 0
    rows[0].pop("prompt")
    assert trainer.main(_train_args(tmp_path, rows)) == 2
    assert "empty prompt" in capsys.readouterr().err


@pytest.mark.parametrize("name,domain", [("RUST_CANDIDATES_2026-12-16", "rust_verus"),
                                         ("BIO_B2_ONCOLOGY_CANDIDATES_2026-12-18", "bio"),
                                         ("QUANTUM_B2_CANDIDATES_2026-12-18", "quantum")])
def test_wave2b_candidates_get_their_bank_prompts(name: str, domain: str) -> None:
    path = ROOT / "artifacts" / "experiments" / f"E_JEPAX2_{name}.json"
    rows = json.loads(path.read_text())["rows"]
    try:
        prompts = gate.load_task_prompts(domain)
    except ImportError as exc:
        pytest.skip(f"task bank dependency missing: {exc}")
    assert all(r["prompt"].strip() for r in gate.fill_prompts(rows, prompts))


def test_queue_outputs_match_the_trainer_receipt_names() -> None:
    queue = json.loads((ROOT / "artifacts/experiments/T4_jepa_x2_wave2_run4_b2_dpo_queue.json").read_text())
    jobs = [j for j in queue["jobs"] if j["argv"][0] == "scripts/train_jepa_x2_nearmiss_dpo_t4.py"]
    assert len(jobs) == 3
    for job in jobs:
        opt = {f: job["argv"][job["argv"].index(f) + 1] for f in ("--domain", "--mode", "--output-dir")}
        assert job["output"] == f"{opt['--output-dir']}/{opt['--domain']}_{opt['--mode']}_receipt.json"
