# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CPU tests for the v3 DPO recipe sweep (fake backend, synthetic candidates) and the trainer's new default-off flags."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import dpo_v3_sweep as sw  # noqa: E402
import train_jepa_x2_nearmiss_dpo_t4 as trainer  # noqa: E402

NOW = datetime(2026, 12, 21, 18, 0, tzinfo=timezone.utc)


def _code(c: int, k: int, good: bool) -> str:
    op = ">" if good else "<"  # same length for both classes: no length signal in the synthetic data
    body = f"    y = x * {c + 2} + {k + 1}\n    return y if y {op} {c} else -y\n"
    return f"def f_{c}_{k}(x):\n{body}"


def _write_data(root: Path, n_train: int = 60, n_held: int = 30, domain: str = "quantum") -> tuple[Path, Path]:
    cand, held = root / "cand", root / "held"
    cand.mkdir(parents=True)
    held.mkdir(parents=True)
    rows = []
    for c in range(n_train):
        for k in range(4):
            good = k < 2
            code = _code(c, k, good)
            rows.append({"cluster": f"tr{c:03d}", "id": f"tr{c:03d}::{k}", "code": code, "body": code, "label": int(good),
                         "passed": good, "prompt": f"write f for task {c}", "domain": domain})
    (cand / f"{domain}_train_candidates.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    hrows = []
    for c in range(n_held):
        for k in range(4):
            good = k < 2
            hrows.append({"task_id": f"ho{c:03d}", "prompt": f"held task {c}", "body": _code(c + 500, k, good), "passed": good,
                          "kind": "x", "oracle_stage": "x", "max_train_jaccard": 0.1})
    (held / f"{domain}.json").write_text(json.dumps({"rows": hrows}), encoding="utf-8")
    return cand, held


def _sweep(tmp_path, backend=None, *, stop_at=None, free_fn=None, domain="quantum"):
    cand, held = _write_data(tmp_path / "data", domain=domain) if not (tmp_path / "data").exists() else (tmp_path / "data/cand", tmp_path / "data/held")
    return sw.Sweep(tmp_path / "out", backend or sw.FakeBackend(inner_auroc=_good_auroc), candidates_dir=cand, heldout_dir=held,
                    stop_at=stop_at, free_fn=free_fn, fake=True, now_fn=lambda: NOW, log=lambda m: None)


def _good_auroc(domain: str, cid: str, step: int, seed: int) -> float:
    # c5 is best at step 200; c3 ties c5 at the same margin but is overtaken only by the tie-break rules
    return {"c5": {100: 0.80, 200: 0.90, 400: 0.85}}.get(cid, {}).get(step, 0.70)


@pytest.fixture(autouse=True)
def _patch_domain(monkeypatch):
    # the synthetic domain 'quantum' needs the real task banks only for empty prompts; ours are filled
    yield


# ---------------------------------------------------------------------------------------------- pure rules


def _iv(step: int, auroc: float, length: float = 0.55) -> dict:
    return {"selected_step": step, "selected_auroc": auroc, "length_only": {"auroc": length}, "base_auroc": 0.5}


def test_select_best_margin_and_tiebreaks() -> None:
    res = {"c1": _iv(200, 0.70), "c2": _iv(100, 0.70), "c3": _iv(100, 0.70), "c4": _iv(400, 0.60)}
    sel = sw.select_config(res)
    assert sel["verdict"] == "SELECTED" and sel["config"] == "c2" and sel["selected_step"] == 100  # tie: smaller step, then id
    assert [r["config"] for r in sel["ranking"]][:3] == ["c2", "c3", "c1"]
    assert sw.select_config({"c1": _iv(400, 0.80), "c2": _iv(100, 0.75)})["config"] == "c1"  # larger margin beats smaller step


def test_kill_when_no_margin_over_length_only() -> None:
    sel = sw.select_config({"c1": _iv(100, 0.55), "c2": _iv(200, 0.50)})
    assert sel["verdict"] == "NOT_MET_KILLED" and "no more tuning" in sel["reason"]
    assert sw.select_config({})["verdict"] == "NOT_MET_KILLED"


def _rep(d_base=0.05, lo_base=0.01, d_len=0.04, lo_len=0.01, d_m=0.03, lo_m=0.005, n=32, nm=31, verdict="MET") -> dict:
    return {"verdict": verdict, "reasons": [], "n_clusters": n, "delta_vs_base": {"delta_auroc": d_base, "ci_low": lo_base},
            "delta_vs_length": {"delta_auroc": d_len, "ci_low": lo_len},
            "length_matched": {"clusters": nm, "delta": {"delta_auroc": d_m, "ci_low": lo_m}}}


def test_seed_verdict_each_clause() -> None:
    assert sw.v3_seed_verdict(_rep()) == ("MET", [])
    assert sw.v3_seed_verdict(_rep(lo_base=-0.01))[0] == "NOT_MET"
    assert sw.v3_seed_verdict(_rep(lo_len=0.0))[0] == "NOT_MET"
    v, why = sw.v3_seed_verdict(_rep(lo_m=-0.001, d_m=0.02))  # point positive but CI includes 0: stricter than the gate
    assert v == "NOT_MET" and "length-matched" in why[0]
    assert sw.v3_seed_verdict(_rep(n=22))[0] == "INCONCLUSIVE"
    assert sw.v3_seed_verdict(_rep(nm=22))[0] == "INCONCLUSIVE"


def test_domain_verdict_needs_same_sign_on_all_three() -> None:
    ok = {1: _rep(), 2: _rep(lo_base=-0.1), 3: _rep(d_base=0.01)}
    assert sw.v3_domain_verdict(ok)["verdict"] == "MET"  # seeds 2/3 only need positive points
    bad = {1: _rep(), 2: _rep(d_len=-0.01), 3: _rep()}
    assert sw.v3_domain_verdict(bad)["verdict"] == "NOT_MET"
    assert sw.v3_domain_verdict({1: _rep(lo_base=-1), 2: _rep(), 3: _rep()})["verdict"] == "NOT_MET"


def test_grid_is_the_registered_8_and_estimates() -> None:
    assert len(GRID := sw.GRID) == 8 and GRID["c7"] == {"beta": 2.0, "lr": 5e-5, "label_smoothing": 0.05}  # c7 = v2 recipe
    assert len({tuple(v.items()) for v in GRID.values()}) == 8
    assert 20 * 60 < sw.estimate_seconds("quantum", 400, 210) < 32 * 60
    assert sw.estimate_seconds("bio", 400, 165) < sw.estimate_seconds("quantum", 400, 210)


# ---------------------------------------------------------------------------------------------- plan


def test_plan_proves_disjointness_and_reports_length_only(tmp_path) -> None:
    s = _sweep(tmp_path)
    plan = s.plan("quantum")
    assert plan["status"] == "READY" and plan["split_meta"]["val_clusters"] >= 12
    assert plan["overlap"] == {"train_heldout": 0, "val_heldout": 0, "raw_heldout": 0, "train_val": 0}
    assert plan["heldout"]["mixed_clusters"] == 30 and plan["inner_val"]["items_sha256"]
    for split in ("train", "inner_val", "heldout"):
        assert 0.5 <= plan[split]["length_only"]["auroc"] <= 1.0
    assert s.plan("quantum") == plan  # idempotent; re-read from disk and compared with a fresh computation
    sw.read_sealed(tmp_path / "out/quantum/plan.json")


def test_plan_refuses_overlapping_cluster(tmp_path) -> None:
    cand, held = _write_data(tmp_path / "d")
    rows = json.loads((held / "quantum.json").read_text())
    rows["rows"][0]["task_id"] = "tr000"
    (held / "quantum.json").write_text(json.dumps(rows))
    with pytest.raises(sw.Refused, match="overlap"):
        sw.compute_plan("quantum", candidates_dir=cand, heldout_dir=held)


def test_missing_domain_data_is_skipped_not_invented(tmp_path) -> None:
    cand, held = _write_data(tmp_path / "d")
    plan = sw.compute_plan("rust_verus", candidates_dir=cand, heldout_dir=held)
    assert plan["status"] == "SKIPPED_NO_TRAIN_DATA"


# ---------------------------------------------------------------------------------------------- end to end (fake)


def test_run_all_end_to_end_selects_c5_step200_and_scores_once(tmp_path) -> None:
    s = _sweep(tmp_path)
    out = s.run_all("quantum")
    assert out["status"] == "MET" and out["config"] == "c5"
    sel = sw.read_sealed(tmp_path / "out/quantum/selection.json")
    assert sel["verdict"] == "SELECTED" and sel["selected_step"] == 200
    for cid in sw.GRID:
        rec = sw.read_sealed(tmp_path / f"out/quantum/{cid}/seed1/sweep_receipt.json")
        assert rec["status"] == "DONE" and rec["inner_val"]["items_sha256"] == s.plan("quantum")["inner_val"]["items_sha256"]
    for k in (2, 3):  # replication: selected config only, fixed selected step
        rec = sw.read_sealed(tmp_path / f"out/quantum/c5/seed{k}/sweep_receipt.json")
        assert rec["steps_max"] == 200 and rec["train_seed"] == sw.train_seed(k)
    assert not (tmp_path / "out/quantum/c1/seed2").exists()
    fake = s.backend
    assert [c for c in fake.calls if c[0] == "score"] == [("score", "quantum", 1), ("score", "quantum", 2), ("score", "quantum", 3)]
    final = sw.read_sealed(tmp_path / "out/quantum/heldout/final.json")
    assert final["verdict"] == "MET" and set(final["heldout_receipts"]) == {"seed1", "seed2", "seed3"}
    with pytest.raises(sw.Refused, match="already scored once"):  # a second held-out scoring is refused
        s.heldout("quantum")
    assert len([c for c in fake.calls if c[0] == "score"]) == 3


def test_resume_skips_done_units_and_detects_tampering(tmp_path) -> None:
    s = _sweep(tmp_path)
    s.grid("quantum")
    n = len(s.backend.calls)
    assert n == 8
    s.grid("quantum")
    assert len(s.backend.calls) == n  # resumed: nothing re-trained
    p = tmp_path / "out/quantum/c3/seed1/sweep_receipt.json"
    rec = json.loads(p.read_text())
    rec["inner_val"]["selected_auroc"] = 0.99
    p.write_text(json.dumps(rec))
    with pytest.raises(sw.Refused, match="TAMPERED"):
        s.grid("quantum")


def test_partial_grid_resumes_where_it_stopped(tmp_path) -> None:
    s = _sweep(tmp_path)
    plan = s.plan("quantum")
    for cid in ("c1", "c2", "c3"):
        s._run_unit("quantum", cid, 1, steps=400, eval_steps=sw.EVAL_STEPS, early_stop_drop=0.02, plan=plan)
    s.backend.calls.clear()
    s.grid("quantum")
    assert [c[2] for c in s.backend.calls] == ["c4", "c5", "c6", "c7", "c8"]
    with pytest.raises(sw.Refused, match="needs all"):
        _sweep(tmp_path / "x").select("quantum")  # nothing run yet in a fresh directory


def test_kill_on_inner_validation_blocks_everything_after(tmp_path) -> None:
    s = _sweep(tmp_path, sw.FakeBackend(inner_auroc=lambda *a: 0.40))
    out = s.run_all("quantum")
    assert out["status"] == "NOT_MET_KILLED"
    with pytest.raises(sw.Refused, match="NOT_MET_KILLED"):
        s.replicate("quantum")
    with pytest.raises(sw.Refused, match="NOT_MET_KILLED"):
        s.heldout("quantum")
    assert not [c for c in s.backend.calls if c[0] == "score"] and not (tmp_path / "out/quantum/heldout").exists()


def test_heldout_needs_replication_and_never_for_a_second_claim(tmp_path) -> None:
    s = _sweep(tmp_path)
    s.grid("quantum")
    s.select("quantum")
    with pytest.raises(sw.Refused, match="not trained"):
        s.heldout("quantum")
    s.replicate("quantum")
    ho = tmp_path / "out/quantum/heldout"
    ho.mkdir()
    (ho / "seed2.lock").write_text("x")  # an earlier access to seed 2
    with pytest.raises(sw.Refused, match="already accessed"):
        s.heldout("quantum")
    assert not [c for c in s.backend.calls if c[0] == "score"]
    assert not (ho / "seed1.lock").exists()  # the atomic claim rolled back its own markers


def test_adapter_changed_after_training_is_refused(tmp_path) -> None:
    s = _sweep(tmp_path)
    s.grid("quantum")
    s.select("quantum")
    s.replicate("quantum")
    (tmp_path / "out/quantum/c5/seed2/adapter/adapter_model.safetensors").write_bytes(b"swapped")
    with pytest.raises(sw.Refused, match="changed since training"):
        s.heldout("quantum")


def test_stop_time_and_vram_floor_start_nothing(tmp_path) -> None:
    s = _sweep(tmp_path, stop_at=NOW + timedelta(minutes=5))
    with pytest.raises(sw.Deferred, match="before --stop-at"):
        s.grid("quantum")
    assert not s.backend.calls
    s2 = _sweep(tmp_path / "b", stop_at=NOW + timedelta(hours=12), free_fn=lambda: 4300 + 6999)
    with pytest.raises(sw.Deferred, match="floor"):
        s2.grid("quantum")
    assert not s2.backend.calls
    s3 = _sweep(tmp_path / "c", stop_at=NOW + timedelta(hours=12), free_fn=lambda: None)
    with pytest.raises(sw.Deferred):
        s3.grid("quantum")
    s4 = _sweep(tmp_path / "d", stop_at=NOW + timedelta(hours=12), free_fn=lambda: 4300 + 7000)
    assert s4.grid("quantum")["status"] == "GRID_COMPLETE"


def test_failed_run_is_recorded_and_not_retried_silently(tmp_path) -> None:
    class Boom(sw.FakeBackend):
        def train(self, **kw):
            if kw["cid"] == "c2":
                raise RuntimeError("OOM")
            return super().train(**kw)

    s = _sweep(tmp_path, Boom(inner_auroc=_good_auroc))
    assert s.grid("quantum")["status"] == "GRID_HAS_FAILURES"
    with pytest.raises(sw.Refused, match="FAILED"):
        s.grid("quantum")
    with pytest.raises(sw.Refused, match="needs all configurations DONE"):
        s.select("quantum")


def test_inner_val_mismatch_is_refused(tmp_path) -> None:
    class Wrong(sw.FakeBackend):
        def train(self, **kw):
            r = super().train(**kw)
            r["inner_val"]["items_sha256"] = "0" * 64
            return r

    with pytest.raises(sw.Refused, match="not the pre-registered one"):
        _sweep(tmp_path, Wrong(inner_auroc=_good_auroc)).grid("quantum")


def test_protected_dir_refused(tmp_path) -> None:
    with pytest.raises(sw.Refused, match="protected"):
        sw.guard_path(Path("/opt/hivemind/t4/x"))
    cand, held = _write_data(tmp_path / "d")
    with pytest.raises(sw.Refused):
        sw.Sweep(Path("/opt/hivemind/t4/out"), sw.FakeBackend(), candidates_dir=cand, heldout_dir=held, stop_at=None)


def test_cli_requires_stop_at_for_gpu_actions(tmp_path, capsys) -> None:
    assert sw.main(["grid", "--out-dir", str(tmp_path)]) == 2
    assert "--stop-at" in capsys.readouterr().err


# ---------------------------------------------------------------------------------------------- Ollama / no `.eval()`


def test_ollama_is_only_ever_read(monkeypatch) -> None:
    src = (ROOT / "scripts/dpo_v3_sweep.py").read_text()
    for banned in ("keep_alive", "/api/generate", "/api/delete", "ollama stop", "ollama rm", "pkill", "nvidia-smi --gpu-reset"):
        assert banned not in src
    seen = []

    class Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b'{"models": [{"name": "m", "size_vram": 1048576}]}'

    import urllib.request

    def fake_urlopen(req, timeout=0):
        seen.append((req.get_method(), req.full_url))
        return Resp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert sw.ollama_resident() == {"m": 1}
    assert seen == [("GET", "http://127.0.0.1:11434/api/ps")]


def test_no_chained_eval_in_new_code() -> None:
    for f in ("scripts/dpo_v3_sweep.py", "scripts/train_jepa_x2_nearmiss_dpo_t4.py"):
        assert ".eval()" not in (ROOT / f).read_text()


# ---------------------------------------------------------------------------------------------- trainer flags (CPU)


def _pair(c: str, good: str, bad: str):
    from hivemind.jepa.nearmiss_dpo_objective import WithinClusterDpoPair

    return WithinClusterDpoPair("s", c, "d", "p", "a", "b", good, bad, "f", "g", "h")


def test_trainer_helpers() -> None:
    assert trainer.parse_eval_steps("400, 100,200,100", 400) == [100, 200, 400]
    for bad in ("", "0", "500", "x"):
        with pytest.raises(ValueError):
            trainer.parse_eval_steps(bad, 400)
    pairs = [_pair("a", "x" * 100, "y" * 95), _pair("b", "x" * 100, "y" * 50), _pair("c", "x" * 10, "y" * 11)]
    assert [p.cluster for p in trainer.filter_length_matched_pairs(pairs, 0.10)] == ["a", "c"]
    h = [{"auroc": 0.8}, {"auroc": 0.77}]
    assert not trainer.early_stop_decision(h, 0.05) and trainer.early_stop_decision(h, 0.02)
    assert not trainer.early_stop_decision([{"auroc": 0.1}], 0.0) and not trainer.early_stop_decision(h, None)
    items = [{"cluster": "a", "prompt": "p", "code": "xx", "label": 1}, {"cluster": "a", "prompt": "p", "code": "x", "label": 0}]
    assert trainer.auroc_of(items, [1.0, 0.0]) == 1.0 and trainer.length_only_auroc(items) == {"auroc": 1.0, "direction": "longer_is_valid"}
    rev = [dict(items[0], code="x"), dict(items[1], code="xx")]
    assert trainer.length_only_auroc(rev) == {"auroc": 1.0, "direction": "shorter_is_valid"}


def _dry(tmp_path, *extra):
    cand, _ = _write_data(tmp_path / "d") if not (tmp_path / "d").exists() else (tmp_path / "d/cand", None)
    out = tmp_path / ("o" + str(abs(hash(extra))))
    rc = trainer.main(["--domain", "python", "--candidates", str(cand / "quantum_train_candidates.jsonl"), "--output-dir", str(out),
                       "--mode", "norm_dpo", "--dry-run", "--skip-gwaya-filter", "--val-fraction", "0.25", *extra])
    assert rc == 0
    return json.loads((out / "python_norm_dpo_plan.json").read_text())


def test_trainer_defaults_unchanged_and_split_seed_decoupled(tmp_path) -> None:
    base = _dry(tmp_path, "--seed", "7")
    assert not ({"split_seed", "torch_seed", "pairing", "eval_steps"} & (set(base["hparams"]) | set(base)))  # defaults: plan unchanged
    same_split = _dry(tmp_path, "--seed", "9", "--split-seed", "7")
    other_split = _dry(tmp_path, "--seed", "9")
    assert same_split["split_meta"] == base["split_meta"] and same_split["split_seed"] == 7
    assert other_split["split_meta"]["total_clusters"] == base["split_meta"]["total_clusters"]
    ms = _dry(tmp_path, "--seed", "7", "--pairing", "matched", "--eval-steps", "100,200", "--steps", "200")
    assert ms["split_meta"]["val_clusters"] == base["split_meta"]["val_clusters"]  # filtering is after the split
    assert ms["split_meta"]["val_items"] == base["split_meta"]["val_items"]
    assert ms["pairing"] == "matched" and ms["eval_steps"] == [100, 200]
    assert trainer.main(["--domain", "python", "--candidates", str(tmp_path / "d/cand/quantum_train_candidates.jsonl"),
                         "--output-dir", str(tmp_path / "bad"), "--dry-run", "--eval-steps", "100,900"]) == 2
