# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CPU tests for the JEPA-X^2 DPO v4 runner (no GPU, no model, no lease, no network).

Most tests run on a small synthetic copy of the ``candidates_v3`` layout (own manifest), so they are fast and need no
frozen data; the split-reproduction and frozen-manifest tests use the real files and are skipped when they are absent.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

UTC = timezone.utc  # noqa: UP017 - datetime.UTC needs Python 3.11; the project venv is 3.10

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "scripts"), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dpo_v4_run as v4

NOW = datetime(2026, 12, 23, 6, 0, tzinfo=UTC)
FROZEN_DIR = v4.DATA_DIR
HAVE_FROZEN = all((FROZEN_DIR / n).is_file() for d in v4.DOMAINS for n in
                  (f"{d}_trainval_candidates.jsonl", f"{d}_heldout_candidates.json")) and v4.MANIFEST.is_file()


# ---------------------------------------------------------------------------------------------- synthetic frozen data


def _tok(*parts: object, n: int = 10) -> str:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return "".join("abcdefghijklmnop"[int(c, 16)] for c in h[:n])


def _code(tag: str, k: int, good: bool) -> str:
    # same length for both classes (no length signal); distinct identifiers so nothing is a near duplicate
    a, b, c = _tok(tag, k, "a"), _tok(tag, k, "b"), _tok(tag, k, "c")
    op = ">" if good else "<"
    return f"def {a}(x):\n    {b} = x * 3 + {k}\n    {c} = {b} - 1\n    return {c} if {c} {op} 0 else -{c}\n"


def _rows(prefix: str, n: int, *, key: str) -> list[dict]:
    rows = []
    for c in range(n):
        cl = f"{prefix}{c:03d}"
        for k in range(4):
            good = k < 2
            code = _code(cl, k, good)
            rows.append({key: cl, "id": f"{cl}::{k}", "code": code, "body": code, "label": int(good), "passed": good,
                         "prompt": f"task {cl}: write {_tok(cl, 'p', n=12)}"})
    return rows


def make_frozen(root: Path, domains=v4.DOMAINS, n_held: dict | None = None) -> tuple[Path, Path]:
    """Write a candidates_v3-shaped data dir + manifest whose split satisfies the prereg counts."""
    data, man = root / "data", root / "manifest.json"
    data.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"schema": "test", "manifest_sha256": "synthetic", "domains": {}}
    n_held = n_held or v4.FROZEN_HELDOUT_CLUSTERS
    for d in domains:
        n_tr, n_va = v4.EXPECTED_SPLIT[d]
        tv = _rows(f"{d[0]}tv", n_tr + n_va, key="cluster")
        (data / f"{d}_trainval_candidates.jsonl").write_text("\n".join(json.dumps(r) for r in tv) + "\n", encoding="utf-8")
        held = _rows(f"{d[0]}ho", n_held[d], key="task_id")
        (data / f"{d}_heldout_candidates.json").write_text(json.dumps({"rows": held}), encoding="utf-8")
        sp = v4.load_split(d, data)
        va = {p.cluster for p in sp["val_pairs"]}
        for name, rows in (("train", [r for r in tv if r["cluster"] not in va]), ("val", [r for r in tv if r["cluster"] in va])):
            (data / f"{d}_{name}_candidates.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        files = v4.data_files(d, data)
        manifest["domains"][d] = {"files": {p.name: v4.file_sha256(p) for p in files.values()},
                                  "allocation": {"val_clusters": sorted(va)}}
    man.write_text(json.dumps(manifest), encoding="utf-8")
    return data, man


@pytest.fixture(scope="module")
def synth(tmp_path_factory) -> tuple[Path, Path]:
    return make_frozen(tmp_path_factory.mktemp("v4synth"))


def _copy_data(synth, tmp_path: Path) -> tuple[Path, Path]:
    data, man = tmp_path / "data", tmp_path / "manifest.json"
    shutil.copytree(synth[0], data)
    shutil.copy(synth[1], man)
    return data, man


def _runner(out: Path, data: Path, man: Path, *, signal=0.6, hard_stop=None, now_fn=lambda: NOW, **kw) -> v4.V4Run:
    return v4.V4Run(out, v4.FakeBackend(data_dir=data, signal=signal, n_boot=100), data_dir=data, manifest_path=man,
                    hard_stop=hard_stop, now_fn=now_fn, log=lambda m: None, **kw)


def _tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


# ---------------------------------------------------------------------------------------------- data checks


def test_sha_refusal_on_any_changed_file(synth, tmp_path: Path) -> None:
    data, man = _copy_data(synth, tmp_path)
    manifest = v4.load_manifest(man)
    assert set(v4.verify_data("quantum", data, manifest)) == {p.name for p in v4.data_files("quantum", data).values()}
    for name in ("trainval_candidates.jsonl", "heldout_candidates.json", "val_candidates.jsonl"):
        p = data / f"bio_{name}"
        orig = p.read_bytes()
        p.write_bytes(orig + b"\n")
        with pytest.raises(v4.Refused, match="SHA-256"):
            v4.verify_data("bio", data, manifest)
        with pytest.raises(v4.Refused, match="SHA-256"):
            _runner(tmp_path / f"out_{name}", data, man).plan("bio")
        p.write_bytes(orig)
    (data / "bio_train_candidates.jsonl").unlink()
    with pytest.raises(v4.Refused, match="missing"):
        v4.verify_data("bio", data, manifest)


def test_plan_refuses_split_that_differs_from_manifest(synth, tmp_path: Path) -> None:
    data, man = _copy_data(synth, tmp_path)
    m = json.loads(man.read_text())
    m["domains"]["quantum"]["allocation"]["val_clusters"][0] = "not_a_cluster"
    man.write_text(json.dumps(m))
    with pytest.raises(v4.Refused, match="val_clusters"):
        _runner(tmp_path / "out", data, man).plan("quantum")


@pytest.mark.skipif(not HAVE_FROZEN, reason="frozen candidates_v3 data not on this host")
@pytest.mark.parametrize("domain", v4.DOMAINS)
def test_split_reproduction_on_frozen_data(domain: str) -> None:
    manifest = v4.load_manifest(v4.MANIFEST)
    v4.verify_data(domain, FROZEN_DIR, manifest)  # the real files match the committed manifest
    want_tr, want_va = {"quantum": (23, 16), "bio": (20, 12)}[domain]
    for mvc in (None, 1):  # prereg argument and the trainer's --dry-run path (min_val_clusters forced to 1)
        sp = v4.load_split(domain, FROZEN_DIR, min_val_clusters=mvc)
        tr = {p.cluster for p in sp["train_pairs"]}
        va = {p.cluster for p in sp["val_pairs"]}
        assert (len(tr), len(va)) == (want_tr, want_va)
        assert va == set(manifest["domains"][domain]["allocation"]["val_clusters"])
        assert va == v4._clusters_of_file(FROZEN_DIR / f"{domain}_val_candidates.jsonl")
        assert tr == v4._clusters_of_file(FROZEN_DIR / f"{domain}_train_candidates.jsonl")
    pairs = {"quantum": (368, 249), "bio": (306, 168)}[domain]
    assert (len(sp["train_pairs"]), len(sp["val_pairs"])) == pairs
    plan = v4.compute_plan(domain, data_dir=FROZEN_DIR, manifest=manifest, dry_run=True)
    assert plan["heldout"]["mixed_clusters"] == v4.FROZEN_HELDOUT_CLUSTERS[domain]


def test_trainer_commands_carry_the_prereg_arguments(tmp_path: Path) -> None:
    be = v4.RealBackend(data_dir=tmp_path, need_mib=7000, wait_s=0.0, lock=None, free_fn=lambda: None)
    for d, (vf, mvc) in {"quantum": ("0.41", "16"), "bio": ("0.375", "12")}.items():
        cmd = be.train_cmd(d, 2, tmp_path / "o", 5000)
        arg = {cmd[i]: cmd[i + 1] for i in range(2, len(cmd) - 1) if cmd[i].startswith("--")}
        assert arg["--candidates"].endswith(f"{d}_trainval_candidates.jsonl")
        assert (arg["--val-fraction"], arg["--min-val-clusters"], arg["--split-seed"]) == (vf, mvc, "20261222")
        assert arg["--seed"] == arg["--torch-seed"] == "20261224"
        assert (arg["--mode"], arg["--beta"], arg["--lr"], arg["--label-smoothing"]) == ("norm_dpo", "0.5", "2e-05", "0.05")
        assert arg["--steps"] == arg["--eval-steps"] == "400" and arg["--pairing"] == "all"
        assert "--early-stop-drop" not in cmd and "--checkpoint-every" not in cmd and "--grad-checkpoint" in cmd
        sc = be.score_cmd(d, 1, tmp_path / "a", tmp_path / "h" / "r.json")
        assert sc[sc.index("--heldout-candidates") + 1].endswith(f"{d}_heldout_candidates.json")
        assert sc[sc.index("--seed") + 1] == "20261223" and "--eval-steps" not in sc


# ---------------------------------------------------------------------------------------------- decision table


def _rep(adapter: float, base: float = 0.60, length: float = 0.505, lo_base: float = 0.01, lo_len: float = 0.01,
         n_pos: int = 173, n_neg: int = 173, n_clusters: int = 48) -> dict:
    """A report in the exact shape of ``heldout_adapter_gate.evaluate_heldout`` (6-decimal rounding like the gate)."""
    def d(b: float, lo: float) -> dict:
        return {"baseline_auroc": round(b, 6), "treatment_auroc": round(adapter, 6), "delta_auroc": round(adapter - b, 6),
                "ci_low": lo, "ci_high": 0.2}
    return {"verdict": "NOT_MET", "reasons": [], "n_pos": n_pos, "n_neg": n_neg, "n_clusters": n_clusters,
            "delta_vs_base": d(base, lo_base), "delta_vs_length": d(length, lo_len),
            "length_only": {"auroc": length}, "length_matched": {"n": 300, "clusters": 48, "delta": d(base, -0.5)}}


def _decide(r1, r2=None, r3=None, domain="quantum"):
    return v4.decide({1: r1, 2: r2 if r2 is not None else _rep(0.62), 3: r3 if r3 is not None else _rep(0.62)}, domain)


def test_margin_edge_exactly_plus_001_passes_and_00099_fails() -> None:
    res = _decide(_rep(0.61))  # 0.61 - 0.60 is 0.009999999999999898 in floats; the gate rounds to 6 decimals
    assert res["verdict"] == "MET", res["reasons"]
    assert res["seeds"]["seed1"]["gain_over_best"] == 0.01
    res = _decide(_rep(0.6099))
    assert res["verdict"] == "NOT_MET" and any("< +0.01" in r for r in res["reasons"])
    # the best simple baseline may be length-only
    assert _decide(_rep(0.71, base=0.5, length=0.70))["verdict"] == "MET"
    assert _decide(_rep(0.7099, base=0.5, length=0.70))["verdict"] == "NOT_MET"


def test_ci_lower_bound_zero_fails() -> None:
    res = _decide(_rep(0.65, lo_base=0.0))
    assert res["verdict"] == "NOT_MET" and any("vs base" in r for r in res["reasons"])
    res = _decide(_rep(0.65, lo_len=0.0))
    assert res["verdict"] == "NOT_MET" and any("vs length-only" in r for r in res["reasons"])
    assert _decide(_rep(0.65, lo_base=1e-6, lo_len=1e-6))["verdict"] == "MET"


def test_replication_gain_zero_fails() -> None:
    res = _decide(_rep(0.65), r2=_rep(0.60))  # seed 2: gain exactly 0 over the best simple baseline
    assert res["verdict"] == "NOT_MET" and any("seed 2" in r for r in res["reasons"])
    res = _decide(_rep(0.65), r3=_rep(0.600001))
    assert res["verdict"] == "MET"  # seeds 2-3: point gain > 0, CI not required
    assert _decide(_rep(0.65), r3=_rep(0.62, lo_base=-0.3, lo_len=-0.3))["verdict"] == "MET"


def test_missing_seed_or_size_floor_is_inconclusive() -> None:
    for missing in (1, 2, 3):
        reps = {k: _rep(0.65) for k in v4.SEEDS}
        reps[missing] = None
        res = v4.decide(reps, "quantum")
        assert res["verdict"] == "INCONCLUSIVE" and f"seed {missing} has no held-out receipt" in res["reasons"]
    # a missing seed wins even when seed 1 alone would fail
    assert v4.decide({1: _rep(0.5), 2: None, 3: _rep(0.62)}, "quantum")["verdict"] == "INCONCLUSIVE"
    assert _decide(_rep(0.65, n_clusters=47))["verdict"] == "INCONCLUSIVE"
    assert _decide(_rep(0.65, n_clusters=36), domain="bio")["verdict"] == "MET"  # bio's frozen count is 36
    assert _decide(_rep(0.65, n_clusters=35), domain="bio")["verdict"] == "INCONCLUSIVE"
    assert _decide(_rep(0.65, n_pos=23))["verdict"] == "INCONCLUSIVE"
    assert _decide(_rep(0.65, n_pos=24, n_neg=24))["verdict"] == "MET"
    assert _decide(_rep(0.65), r3=_rep(0.62, n_clusters=40))["verdict"] == "INCONCLUSIVE"


def test_length_matched_and_gate_verdict_do_not_gate() -> None:
    r = _rep(0.65)
    r["length_matched"] = {"n": 0, "clusters": 0}  # gate would say INCONCLUSIVE; v4 does not gate on it
    r["verdict"] = "INCONCLUSIVE"
    res = _decide(r)
    assert res["verdict"] == "MET"
    assert res["seeds"]["seed1"]["gate_verdict_non_gating"] == "INCONCLUSIVE"


# ---------------------------------------------------------------------------------------------- end to end (dry run)


def test_end_to_end_dry_run_writes_receipts(synth, tmp_path: Path) -> None:
    data, man = synth
    run = _runner(tmp_path / "out", data, man)
    res = run.run("quantum")
    assert res["status"] == "MET" and res["dry_run"] is True
    final = v4.read_sealed(tmp_path / "out" / "quantum" / "final.json")
    assert final["heldout_accessed"] is True and set(final["heldout_receipts"]) == {"seed1", "seed2", "seed3"}
    assert final["seeds"]["seed1"]["n_clusters"] == 48 and final["recipe"]["config_id"] == "c1"
    assert [c for c in run.backend.calls] == [("train", "quantum", 1), ("train", "quantum", 2), ("train", "quantum", 3),
                                              ("score", "quantum", 1), ("score", "quantum", 2), ("score", "quantum", 3)]
    for k in v4.SEEDS:
        assert (tmp_path / "out" / "quantum" / "heldout" / f"seed{k}.lock").is_file()
        rec = v4.read_sealed(tmp_path / "out" / "quantum" / f"seed{k}" / "seed_receipt.json")
        assert rec["status"] == "DONE" and rec["train_seed"] == 20261222 + k
    # no skill -> NOT_MET (same pipeline, different fake signal)
    assert _runner(tmp_path / "out0", data, man, signal=0.0).run("bio")["status"] == "NOT_MET"


def test_cli_dry_run(synth, tmp_path: Path, capsys) -> None:
    data, man = synth
    rc = v4.main(["run", "--dry-run", "--dry-n-boot", "100", "--out-dir", str(tmp_path / "o"), "--data-dir", str(data),
                  "--manifest", str(man)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert [(r["domain"], r["status"]) for r in out] == [("quantum", "MET"), ("bio", "MET")]
    assert v4.main(["run", "--out-dir", str(tmp_path / "r"), "--data-dir", str(data), "--manifest", str(man)]) == 2  # real needs a stop time


def test_resume_after_hard_stop_is_identical(synth, tmp_path: Path) -> None:
    data, man = synth
    # reference: one uninterrupted run, then moved aside (receipts seal absolute paths, so both runs use one out dir)
    _runner(tmp_path / "res", data, man).run("bio")
    shutil.move(str(tmp_path / "res"), str(tmp_path / "ref"))
    # interrupted: the clock jumps past the hard stop after seed 1 was admitted
    clock = {"t": NOW}

    def now() -> datetime:
        return clock["t"]

    stop = NOW + timedelta(minutes=10)
    r1 = _runner(tmp_path / "res", data, man, hard_stop=stop, now_fn=now)
    r1.plan("bio")
    r1.train_seed("bio", 1, r1.plan("bio"))
    clock["t"] = stop  # no time left
    with pytest.raises(v4.Deferred):
        r1.run("bio")
    assert not (tmp_path / "res" / "bio" / "final.json").exists()  # no verdict on stop
    assert not (tmp_path / "res" / "bio" / "seed2").exists() and not (tmp_path / "res" / "bio" / "heldout").exists()
    clock["t"] = NOW
    r2 = _runner(tmp_path / "res", data, man, hard_stop=stop, now_fn=now)
    r2.run("bio")
    assert r2.backend.calls[0] == ("train", "bio", 2)  # seed 1 was not re-trained
    assert _tree(tmp_path / "ref") == _tree(tmp_path / "res")


def test_cli_hard_stop_exits_75_without_verdict(synth, tmp_path: Path) -> None:
    data, man = synth
    past = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    rc = v4.main(["run", "--dry-run", "--domains", "bio", "--hard-stop-utc", past, "--out-dir", str(tmp_path / "o"),
                  "--data-dir", str(data), "--manifest", str(man)])
    assert rc == v4.EX_TEMPFAIL and not (tmp_path / "o" / "bio" / "final.json").exists()


def test_refuses_overwrite_and_second_heldout_access(synth, tmp_path: Path) -> None:
    data, man = synth
    _runner(tmp_path / "out", data, man).run("bio")
    final = tmp_path / "out" / "bio" / "final.json"
    before = final.read_bytes()
    with pytest.raises(v4.Refused, match="never overwritten"):
        _runner(tmp_path / "out", data, man).heldout("bio")
    assert v4.main(["heldout", "--dry-run", "--domains", "bio", "--out-dir", str(tmp_path / "out"), "--data-dir", str(data),
                    "--manifest", str(man)]) == 2
    assert final.read_bytes() == before
    # crash after the held-out claim but before the verdict: a second access is refused
    final.unlink()
    with pytest.raises(v4.Refused, match="already accessed"):
        _runner(tmp_path / "out", data, man).heldout("bio")


def test_heldout_needs_all_three_seeds_and_failed_seed_is_not_retried(synth, tmp_path: Path) -> None:
    data, man = synth
    run = _runner(tmp_path / "out", data, man)
    run.train_seed("quantum", 1, run.plan("quantum"))
    with pytest.raises(v4.Refused, match="all three seeds"):
        run.heldout("quantum")

    class Boom(v4.FakeBackend):
        def train(self, **kw):
            if kw["seed_k"] == 2:
                raise RuntimeError("CUDA OOM (simulated)")
            return super().train(**kw)

    run = v4.V4Run(tmp_path / "out", Boom(data_dir=data, n_boot=100), data_dir=data, manifest_path=man, hard_stop=None,
                   now_fn=lambda: NOW, log=lambda m: None)
    assert run.train("quantum")["status"] == "HAS_FAILURES"
    with pytest.raises(v4.Refused, match="the owner decides"):
        run.train("quantum")  # FAILED is not retried silently
    with pytest.raises(v4.Refused, match="FAILED"):
        run.heldout("quantum")
    fin = run.heldout("quantum", conclude_failed=True)
    assert fin["verdict"] == "INCONCLUSIVE" and fin["heldout_accessed"] is False
    assert not (tmp_path / "out" / "quantum" / "heldout").exists()


def test_dry_and_real_receipts_never_mix(synth, tmp_path: Path) -> None:
    data, man = synth
    _runner(tmp_path / "out", data, man).plan("bio")
    real = v4.V4Run(tmp_path / "out", v4.RealBackend(data_dir=data, need_mib=7000, wait_s=0.0, lock=None, free_fn=lambda: None),
                    data_dir=data, manifest_path=man, hard_stop=None, log=lambda m: None)
    with pytest.raises(v4.Refused, match="never share"):
        real.plan("bio")


def test_vram_floor_defers(synth, tmp_path: Path) -> None:
    data, man = synth
    run = _runner(tmp_path / "out", data, man, free_fn=lambda: 7000 + 4299, need_mib=7000)
    with pytest.raises(v4.Deferred, match="floor"):
        run.train("bio")
    assert not (tmp_path / "out" / "bio" / "seed1" / "seed_receipt.json").exists()
    assert _runner(tmp_path / "out", data, man, free_fn=lambda: 7000 + 4300, need_mib=7000).train("bio")["status"] == "TRAINED"


def test_refuses_protected_output_path(synth) -> None:
    with pytest.raises(v4.Refused, match="protected"):
        _runner(Path("/opt/hivemind/t4/v4"), *synth)


def test_v3_sweep_constants_untouched() -> None:
    import dpo_v3_sweep as sw

    assert (sw.SPLIT_SEED, sw.SEED_BASE, sw.MIN_VAL_CLUSTERS, sw.HELDOUT_MIN_CLUSTERS) == (20261221, 20261220, 12, 23)


# ---------------------------------------------------------------------------------------------- real-backend glue (CPU)


class _FakeTrainerProcess:
    """Stands in for the trainer subprocess: writes receipts exactly as the trainer's code writes them."""

    def __init__(self, data: Path, rc: int = 0) -> None:
        self.data, self.rc, self.cmds = data, rc, []

    def __call__(self, cmd: list[str], **kw) -> int:
        import train_jepa_x2_nearmiss_dpo_t4 as trainer

        from hivemind.jepa import heldout_adapter_gate as gate

        self.cmds.append(cmd)
        if self.rc:
            return self.rc
        arg = {cmd[i]: cmd[i + 1] for i in range(2, len(cmd) - 1) if cmd[i].startswith("--")}
        domain, out = arg["--domain"], Path(arg["--output-dir"])
        sp = v4.load_split(domain, self.data)
        if "--score-adapter-dir" in cmd:  # trainer._score_saved_adapter
            items = gate.heldout_items(sp["held_rows"])
            label = {(i["prompt"], i["code"]): i["label"] for i in items}
            report = gate.evaluate_heldout(sp["held_rows"], lambda p, c: (0.3 + 0.5 * label[(p, c)] + 0.001 * len(c) % 7, 0.5),
                                           train_pairs=[p.to_dict() for p in sp["train_pairs"] + sp["val_pairs"]], n_boot=100)
            gate.write_eval_receipt(Path(arg["--eval-receipt"]), report, adapter_dir=Path(arg["--score-adapter-dir"]),
                                    base_model="stub", domain=domain)
            return 0
        adapter = out / f"{domain}_{arg['--mode']}_adapter"
        adapter.mkdir(parents=True, exist_ok=True)
        (adapter / "adapter_model.safetensors").write_bytes(b"stub" + arg["--seed"].encode())
        (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
        items = trainer.inner_val_items(sp["val_pairs"])
        steps = int(arg["--steps"])
        inner = {"n_items": len(items), "n_clusters": len({i["cluster"] for i in items}), "items_sha256": trainer.items_sha256(items),
                 "base_auroc": 0.5, "length_only": trainer.length_only_auroc(items),
                 "history": [{"step": float(steps), "auroc": 0.6, "delta_vs_base": 0.1}], "stopped_early": False,
                 "selected_step": steps, "selected_auroc": 0.6}
        rec = trainer._seal({"schema": "hivemind.jepa_x2.nearmiss_dpo_run_plan/1", "inner_val": inner, "elapsed_s": 1.0,
                             "adapter_dir": str(adapter), "history": [{"step": float(s), "pref_acc": 0.75} for s in range(1, steps + 1)],
                             "heldout_eval": {"verdict": "NOT_RUN"}})
        (out / f"{domain}_{arg['--mode']}_receipt.json").write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return 0


def _real(tmp_path: Path, data: Path, man: Path, proc, monkeypatch, *, held: bool = False) -> v4.V4Run:
    import t4_gpu_lease as lease

    monkeypatch.setattr(v4, "ollama_resident", dict)
    monkeypatch.setattr(v4.RealBackend, "_leased", lambda self, cmd: proc(cmd))
    monkeypatch.setattr(lease, "status", lambda *a, **k: {"held": held, "holder": {"pid": 1} if held else None})
    be = v4.RealBackend(data_dir=data, need_mib=7000, wait_s=0.0, lock=None, free_fn=lambda: 15000)
    return v4.V4Run(tmp_path / "out", be, data_dir=data, manifest_path=man, hard_stop=NOW + timedelta(days=1),
                    free_fn=lambda: 15000, now_fn=lambda: NOW, log=lambda m: None)


def test_real_backend_reads_trainer_and_gate_receipts(synth, tmp_path: Path, monkeypatch) -> None:
    data, man = synth
    proc = _FakeTrainerProcess(data)
    res = _real(tmp_path, data, man, proc, monkeypatch).run("bio")
    assert res["status"] == "MET" and res["dry_run"] is False, res
    assert len(proc.cmds) == 6 and all("--score-adapter-dir" in c for c in proc.cmds[3:])
    rec = v4.read_sealed(tmp_path / "out" / "bio" / "seed2" / "seed_receipt.json")
    assert rec["status"] == "DONE" and rec["pref_acc_last50_non_gating"] == 0.75 and rec["dry_run"] is False
    final = v4.read_sealed(tmp_path / "out" / "bio" / "final.json")
    assert final["seeds"]["seed1"]["n_clusters"] == 36 and final["heldout_accessed"] is True


def test_real_backend_lease_held_defers_before_claim(synth, tmp_path: Path, monkeypatch) -> None:
    data, man = synth
    proc = _FakeTrainerProcess(data)
    run = _real(tmp_path, data, man, proc, monkeypatch, held=True)
    assert run.train("bio")["status"] == "TRAINED"
    with pytest.raises(v4.Deferred, match="not claimed"):
        run.heldout("bio")
    assert not list((tmp_path / "out" / "bio").glob("heldout/*.lock"))  # resumable: nothing claimed
    # lease refused AFTER the claim (exit 75): fail closed, markers stay, no verdict
    run = _real(tmp_path, data, man, _FakeTrainerProcess(data, rc=v4.EX_TEMPFAIL), monkeypatch, held=False)
    with pytest.raises(v4.Refused, match="NOT resumable"):
        run.heldout("bio")
    assert len(list((tmp_path / "out" / "bio").glob("heldout/*.lock"))) == 3
    assert not (tmp_path / "out" / "bio" / "final.json").exists()


def test_real_backend_trainer_crash_is_failed_not_retried(synth, tmp_path: Path, monkeypatch) -> None:
    data, man = synth
    run = _real(tmp_path, data, man, _FakeTrainerProcess(data, rc=1), monkeypatch)
    assert run.train("quantum")["status"] == "HAS_FAILURES"
    rec = v4.read_sealed(tmp_path / "out" / "quantum" / "seed1" / "seed_receipt.json")
    assert rec["status"] == "FAILED" and "exited 1" in rec["error"]
