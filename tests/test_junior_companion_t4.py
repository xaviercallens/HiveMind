# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CPU tests (mocks only) for the junior-companion T4 scheduler and the DPO v4 adapter registration."""

from __future__ import annotations

import json
from pathlib import Path
import random

import pytest

from hivemind.jepa.dpo_v4_adapter_registration import (
    RegistrationRefused,
    choose_serving_seed,
    register_dpo_v4_run,
    verify_seed,
)
from hivemind.jepa.heldout_adapter_gate import load_promotable_adapter
from hivemind.jepa.honest_auroc import seal_receipt
from hivemind.jepa.junior_companion_t4 import (
    FLOOR_MIB,
    FOOTPRINTS,
    T4_FREE_EMPTY_MIB,
    JudgeCalibration,
    JudgeStatus,
    JuniorCompanionT4,
    admit,
    calibrate_threshold,
    can_co_reside,
    judge_decide,
)

GEN = "qwen3.5:9b"  # default generator since the owner decision of 2026-12-23
JUDGE = "judge:jepax2-dpo-v4-quantum+bio"
CAL = JudgeCalibration(threshold=-0.5, target_precision=0.9, achieved_precision=0.92, n_items=126, n_clusters=16,
                       n_accepted=40, items_sha256="x")


class FakeT4:
    """Simulated T4: free VRAM = empty free - actual footprints resident - foreign usage."""

    def __init__(self, *, free_empty=T4_FREE_EMPTY_MIB, actual=None, foreign=(), foreign_mib=0, lease_ok=True,
                 verdicts=None, domains=None, nvidia_ok=True, kv_growth_mib=0):
        self.free_empty = free_empty
        self.actual = {GEN: FOOTPRINTS[GEN].mib, JUDGE: FOOTPRINTS[JUDGE].mib, **(actual or {})}
        self.resident: dict[str, int] = {}
        self.foreign = list(foreign)
        self.foreign_mib = foreign_mib
        self.lease_ok = lease_ok
        self.leased = False
        self.verdicts = verdicts or {}
        self.domains = domains or {}
        self.nvidia_ok = nvidia_ok
        self.kv_growth_mib = kv_growth_mib
        self.true_free_trace: list[int] = []
        self.calls: list[tuple] = []

    def _true_free(self) -> int:
        return self.free_empty - self.foreign_mib - sum(self.resident.values())

    def _record(self):
        self.true_free_trace.append(self._true_free())

    # Backend protocol
    def free_mib(self):
        return self._true_free() if self.nvidia_ok else None

    def lease_acquire(self, holder):
        self.calls.append(("lease_acquire",))
        self.leased = self.lease_ok
        return self.lease_ok

    def lease_release(self):
        self.calls.append(("lease_release",))
        self.leased = False

    def ollama_resident(self):
        return list(self.foreign) + [m for m in self.resident if m != JUDGE]

    def ollama_load(self, model):
        assert self.leased, "GPU load without the lease"
        self.calls.append(("ollama_load", model))
        self.resident[model] = self.actual[model]
        self._record()

    def ollama_unload(self, model):
        assert model not in self.foreign, "evicted a foreign model"
        self.calls.append(("ollama_unload", model))
        self.resident.pop(model, None)
        self._record()

    def generate(self, model, task):
        assert model in self.resident
        self.resident[model] += self.kv_growth_mib
        self._record()
        return [f"code-{task['task_id']}-{k}" for k in range(2)]

    def gwaya_verify(self, task, code):
        return self.verdicts.get(task["task_id"], "VERIFIED")

    def judge_load(self):
        assert self.leased, "judge load without the lease"
        self.calls.append(("judge_load",))
        self.resident[JUDGE] = self.actual[JUDGE]
        self._record()

    def judge_unload(self):
        self.calls.append(("judge_unload",))
        self.resident.pop(JUDGE, None)
        self._record()

    def judge_score(self, prompt, code, domain=None):
        self.calls.append(("judge_score", code))
        return 0.0 if code.endswith("-1") else -1.0

    def route(self, prompt):
        return self.domains.get(prompt, "generic_code")

    def frontier_solve(self, task, reason):
        self.calls.append(("frontier", task["task_id"], reason))
        return {"solved_by": "frontier"}


def tasks(n=4, prefix="t"):
    return [{"task_id": f"{prefix}{i}", "prompt": f"{prefix}{i}-prompt"} for i in range(n)]


def quantum(ts):
    return {t["prompt"]: "quantum" for t in ts}


# --------------------------------------------------------------------------------------------------- VRAM floor


def test_floor_constant_matches_the_bridge_and_the_lease():
    import sys

    from hivemind.jepa.gwaya_jepa_x2_bridge import T4_MIN_FREE_VRAM_MIB

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import t4_gpu_lease

    assert FLOOR_MIB == T4_MIN_FREE_VRAM_MIB == t4_gpu_lease.FLOOR_MIB == 4300


def test_generator_and_judge_cannot_co_reside_under_the_floor():
    assert not can_co_reside([GEN, JUDGE])
    assert not can_co_reside(["qwen3.5:9b", JUDGE])
    assert can_co_reside([GEN])


@pytest.mark.parametrize("free_empty", [9_000, 10_500, 11_000, 12_000, 13_000, T4_FREE_EMPTY_MIB])
@pytest.mark.parametrize("foreign_mib", [0, 1_500, 3_000])
def test_floor_never_breached_when_footprints_hold(free_empty, foreign_mib):
    ts = tasks(5)
    fake = FakeT4(free_empty=free_empty, foreign_mib=foreign_mib, domains=quantum(ts))
    out = JuniorCompanionT4(fake, calibration=CAL).run_batch(ts)
    assert min(fake.true_free_trace, default=free_empty) >= FLOOR_MIB
    assert not fake.resident and not fake.leased
    assert out["n_junior"] + sum(o.handled_by == "frontier" for o in out["outcomes"]) == 5


def test_randomised_actual_footprints_below_declared_never_breach():
    rng = random.Random(20261223)
    for _ in range(200):
        ts = tasks(rng.randint(1, 6))
        fake = FakeT4(free_empty=rng.randint(6_000, 15_000), foreign_mib=0, domains=quantum(ts),
                      actual={GEN: rng.randint(1_000, FOOTPRINTS[GEN].mib), JUDGE: rng.randint(1_000, 8_000)})
        JuniorCompanionT4(fake, calibration=CAL).run_batch(ts)
        assert min(fake.true_free_trace, default=FLOOR_MIB) >= FLOOR_MIB
        assert not fake.resident and not fake.leased


def test_one_gpu_model_at_a_time_and_judge_loaded_once_per_batch():
    ts = tasks(6)
    fake = FakeT4(domains=quantum(ts))
    out = JuniorCompanionT4(fake, calibration=CAL).run_batch(ts)
    kinds = [c[0] for c in fake.calls]
    assert kinds.count("ollama_load") == 1 and kinds.count("judge_load") == 1
    assert kinds.index("ollama_unload") < kinds.index("judge_load")
    assert out["n_junior"] == 6
    assert all(o.code.endswith("-1") for o in out["outcomes"])  # judge ranked the higher-scoring candidate


def test_underdeclared_judge_footprint_is_caught_and_unloaded():
    ts = tasks(3)
    fake = FakeT4(domains=quantum(ts), actual={JUDGE: 11_000})  # real judge far bigger than the 7,000 budget
    out = JuniorCompanionT4(fake, calibration=CAL).run_batch(ts)
    assert out["judge_error"] and "floor" in out["judge_error"]
    assert JUDGE not in fake.resident and not fake.leased
    assert all(o.handled_by == "frontier" for o in out["outcomes"])
    assert not any(c[0] == "judge_score" for c in fake.calls)


def test_kv_growth_during_generation_trips_the_floor_check():
    ts = tasks(5)
    fake = FakeT4(free_empty=11_000, kv_growth_mib=900)
    out = JuniorCompanionT4(fake, calibration=CAL, accept_when_judge_out_of_domain=True).run_batch(ts)
    assert out["gpu_error"] and "floor" in out["gpu_error"]
    assert not fake.resident and not fake.leased


def test_admission_refuses_unknown_free_vram_and_adds_margin_for_unmeasured():
    assert admit(None, FOOTPRINTS[GEN])[0] is False
    judge = FOOTPRINTS[JUDGE]
    assert not judge.measured
    assert admit(FLOOR_MIB + judge.mib, judge)[0] is False  # margin for an unmeasured footprint
    assert admit(FLOOR_MIB + judge.admission_mib(), judge)[0] is True
    fake = FakeT4(nvidia_ok=False)
    out = JuniorCompanionT4(fake).run_batch(tasks(2))
    assert not any(c[0] == "ollama_load" for c in fake.calls)
    assert all(o.handled_by == "frontier" for o in out["outcomes"])


def test_foreign_model_is_never_evicted():
    fake = FakeT4(foreign=["qwen3.5:9b"], foreign_mib=6_000)
    out = JuniorCompanionT4(fake, calibration=CAL).run_batch(tasks(2))
    assert not any(c[0] in ("ollama_load", "ollama_unload") for c in fake.calls)
    assert "foreign" in out["gpu_error"]
    assert all(o.handled_by == "frontier" for o in out["outcomes"])


def test_no_lease_no_gpu():
    fake = FakeT4(lease_ok=False)
    out = JuniorCompanionT4(fake, calibration=CAL).run_batch(tasks(2))
    assert out["gpu_error"] == "lease_unavailable"
    assert not any(c[0] in ("ollama_load", "judge_load") for c in fake.calls)
    assert ("lease_release",) not in fake.calls


def test_lease_released_and_models_unloaded_on_unexpected_error():
    class Boom(FakeT4):
        def generate(self, model, task):
            raise RuntimeError("ollama crashed")

    fake = Boom()
    out = JuniorCompanionT4(fake).run_batch(tasks(2))
    assert "backend error" in out["gpu_error"]
    assert all(o.handled_by == "frontier" for o in out["outcomes"])
    assert not fake.resident and not fake.leased


def test_judge_crash_escalates_judged_tasks():
    class JudgeBoom(FakeT4):
        def judge_score(self, prompt, code, domain=None):
            raise RuntimeError("CUDA error")

    ts = tasks(2)
    fake = JudgeBoom(domains=quantum(ts))
    out = JuniorCompanionT4(fake, calibration=CAL).run_batch(ts)
    assert "backend error" in out["judge_error"]
    assert all(o.handled_by == "frontier" and o.judge == JudgeStatus.ABSTAIN_UNAVAILABLE.value for o in out["outcomes"])
    assert not fake.resident and not fake.leased


def test_backend_missing_a_method_is_refused():
    class Partial:
        def free_mib(self):
            return 14_912

    with pytest.raises(TypeError):
        JuniorCompanionT4(Partial())


def test_breach_by_underdeclared_footprint_is_detected_one_step_late_not_prevented():
    """Documents the limit: with a footprint below the true peak, true free VRAM does dip under the floor."""
    ts = tasks(1)
    fake = FakeT4(domains=quantum(ts), actual={JUDGE: 11_000})
    JuniorCompanionT4(fake, calibration=CAL).run_batch(ts)
    assert min(fake.true_free_trace) < FLOOR_MIB  # this is why peak VRAM must be measured before any go


# --------------------------------------------------------------------------------------------------- judge


def test_judge_abstains_when_uncalibrated():
    ts = tasks(3)
    fake = FakeT4(domains=quantum(ts))
    out = JuniorCompanionT4(fake, calibration=None).run_batch(ts)
    assert all(o.handled_by == "frontier" and o.judge == JudgeStatus.ABSTAIN_UNCALIBRATED.value for o in out["outcomes"])
    assert not any(c[0] in ("judge_load", "judge_score") for c in fake.calls)  # no GPU spent on an unusable judge
    assert judge_decide([1.0, 2.0], None, True).status is JudgeStatus.ABSTAIN_UNCALIBRATED


def test_judge_abstains_out_of_domain_and_owner_flag_controls_acceptance():
    ts = tasks(2)
    assert all(o.handled_by == "frontier" and o.judge == JudgeStatus.ABSTAIN_OUT_OF_DOMAIN.value
               for o in JuniorCompanionT4(FakeT4(), calibration=CAL, accept_when_judge_out_of_domain=False).run_batch(ts)["outcomes"])
    out = JuniorCompanionT4(FakeT4(), calibration=CAL, accept_when_judge_out_of_domain=True).run_batch(ts)
    assert out["n_junior"] == 2 and out["junior_share"] == 1.0


def test_judge_vetoes_below_threshold():
    d = judge_decide([-2.0, -1.0], CAL, True)
    assert d.status is JudgeStatus.VETO and d.chosen is None
    d = judge_decide([-2.0, 0.1], CAL, True)
    assert d.status is JudgeStatus.RANKED and d.chosen == 1


def test_calibration_only_from_inner_validation():
    with pytest.raises(ValueError):
        calibrate_threshold([0.0] * 60, [1] * 60, [str(i % 16) for i in range(60)], source="heldout")


def test_calibration_needs_enough_data_and_reaches_target_precision():
    rng = random.Random(7)
    assert calibrate_threshold([0.1] * 20, [1] * 20, ["a"] * 20, source="inner_val") is None
    labels = [rng.randint(0, 1) for _ in range(126)]
    scores = [y + rng.gauss(0, 0.6) for y in labels]
    clusters = [f"c{i % 16}" for i in range(126)]
    cal = calibrate_threshold(scores, labels, clusters, source="inner_val", target_precision=0.9)
    assert cal is not None and cal.achieved_precision >= 0.9 and cal.n_accepted >= 10
    accepted = [y for s, y in zip(scores, labels) if s >= cal.threshold]
    assert len(accepted) == cal.n_accepted and sum(accepted) / len(accepted) >= 0.9
    # pure noise gives no threshold: the judge stays uncalibrated
    noise = [rng.random() for _ in range(126)]
    assert calibrate_threshold(noise, [i % 2 for i in range(126)], clusters, source="inner_val", target_precision=0.95) is None


# --------------------------------------------------------------------------------------------------- escalation


def test_gwaya_reject_escalates_to_frontier_and_judge_never_sees_it():
    ts = tasks(3)
    fake = FakeT4(domains=quantum(ts), verdicts={"t0": "FAILED", "t1": "AUDITED"})
    out = JuniorCompanionT4(fake, calibration=CAL).run_batch(ts)
    by_id = {o.task_id: o for o in out["outcomes"]}
    assert by_id["t0"].handled_by == "frontier" and by_id["t0"].reason == "gwaya_rejected"
    assert by_id["t1"].handled_by == "frontier" and by_id["t1"].reason == "gwaya_rejected"
    assert by_id["t2"].handled_by == "junior"
    scored = [c[1] for c in fake.calls if c[0] == "judge_score"]
    assert scored and all(code.startswith("code-t2-") for code in scored)
    assert ("frontier", "t0", "gwaya_rejected") in fake.calls


# --------------------------------------------------------------------------------------------------- registry


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")


def _fake_run(tmp_path: Path, seeds=(1, 2, 3)) -> Path:
    from hivemind.jepa.heldout_adapter_gate import adapter_hashes

    run = tmp_path / "run" / "quantum"
    final = {"schema": "hivemind.jepa_x2.dpo_v4_final/1", "domain": "quantum", "dry_run": False, "verdict": "MET",
             "seed_receipts": {}, "heldout_receipts": {}, "inner_val_non_gating": {}}
    for k in seeds:
        adir = run / f"seed{k}" / "adapter"
        adir.mkdir(parents=True)
        (adir / "adapter_model.safetensors").write_bytes(f"weights-{k}".encode())
        (adir / "adapter_config.json").write_text("{}")
        hashes = adapter_hashes(adir)
        delta = {"ci_low": 0.03, "ci_high": 0.15, "delta_auroc": 0.09}
        heldout = seal_receipt({
            "schema": "hivemind.jepa_x2.heldout_adapter_eval/1", "domain": "quantum", "verdict": "MET",
            "base_model": "Qwen/Qwen2.5-Coder-7B-Instruct", "adapter_dir": str(adir), "adapter_sha256": hashes,
            "n_pos": 30, "n_neg": 30, "n_clusters": 14, "delta_vs_base": delta, "delta_vs_length": delta,
            "length_matched": {"delta": delta}, "promotable": True, "reasons": [],
        })
        seed = seal_receipt({"schema": "hivemind.jepa_x2.dpo_v4_seed_receipt/1", "domain": "quantum", "status": "DONE",
                             "dry_run": False, "adapter_dir": str(adir), "adapter_sha256": hashes})
        _write(run / "heldout" / f"seed{k}_heldout_receipt.json", heldout)
        _write(run / f"seed{k}" / "seed_receipt.json", seed)
        final["seed_receipts"][f"seed{k}"] = seed["receipt_sha256"]
        final["heldout_receipts"][f"seed{k}"] = heldout["receipt_sha256"]
        final["inner_val_non_gating"][f"seed{k}"] = {"selected_auroc": {1: 0.68, 2: 0.70, 3: 0.69}[k]}
    _write(run / "final.json", seal_receipt(final))
    return run


def test_registry_accepts_verified_run_into_a_new_file(tmp_path):
    run = _fake_run(tmp_path)
    reg = tmp_path / "new_registry.json"
    out = register_dpo_v4_run(run, reg)
    assert out["serving_seed"] == "seed2"
    for k in (1, 2, 3):
        assert load_promotable_adapter(reg, run / f"seed{k}" / "adapter")["verdict"] == "MET"


def test_registry_refuses_existing_file(tmp_path):
    run = _fake_run(tmp_path)
    reg = tmp_path / "existing.json"
    reg.write_text('{"keep": true}')
    with pytest.raises(RegistrationRefused):
        register_dpo_v4_run(run, reg)
    assert json.loads(reg.read_text()) == {"keep": True}


def test_registry_refuses_tampered_heldout_receipt(tmp_path):
    run = _fake_run(tmp_path)
    p = run / "heldout" / "seed2_heldout_receipt.json"
    r = json.loads(p.read_text())
    r["delta_vs_base"]["ci_low"] = 0.5  # edited after sealing
    p.write_text(json.dumps(r))
    reg = tmp_path / "reg.json"
    with pytest.raises(RegistrationRefused, match="seal"):
        register_dpo_v4_run(run, reg)
    assert not reg.exists()


def test_registry_refuses_resealed_receipt_not_named_by_final(tmp_path):
    run = _fake_run(tmp_path)
    p = run / "heldout" / "seed1_heldout_receipt.json"
    r = json.loads(p.read_text())
    r["n_pos"] = 31
    p.write_text(json.dumps(seal_receipt(r)))  # a forger re-seals; final.json still names the old hash
    with pytest.raises(RegistrationRefused, match="final.json does not name"):
        verify_seed(run, 1)


def test_registry_refuses_not_met_and_changed_adapter(tmp_path):
    run = _fake_run(tmp_path)
    (run / "seed3" / "adapter" / "adapter_model.safetensors").write_bytes(b"swapped")
    with pytest.raises(RegistrationRefused, match="adapter files changed"):
        verify_seed(run, 3)
    f = json.loads((run / "final.json").read_text())
    f["verdict"] = "NOT_MET"
    _write(run / "final.json", seal_receipt(f))
    with pytest.raises(RegistrationRefused, match="NOT_MET"):
        verify_seed(run, 1)


def test_serving_seed_ignores_heldout_numbers():
    final = {"inner_val_non_gating": {"seed1": {"selected_auroc": 0.70}, "seed2": {"selected_auroc": 0.70}},
             "seeds": {"seed2": {"auroc_adapter": 0.99}}}
    assert choose_serving_seed(final) == "seed1"


REAL_RUN = Path("/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/dpo_v4_20261223/quantum")


@pytest.mark.skipif(not (REAL_RUN / "final.json").is_file(), reason="DPO v4 quantum receipts not on this host")
def test_real_dpo_v4_quantum_receipts_verify(tmp_path):
    for k in (1, 2, 3):
        assert verify_seed(REAL_RUN, k)["domain"] == "quantum"
    assert register_dpo_v4_run(REAL_RUN, tmp_path / "reg.json")["serving_seed"] == "seed3"


def test_owner_default_accepts_gwaya_alone_out_of_domain():
    """Owner decision of 2026-12-23: the default delivers GWAYA-VERIFIED answers outside the judge's MET domain."""
    assert JuniorCompanionT4.__dataclass_fields__["accept_when_judge_out_of_domain"].default is True



def test_owner_rule_bio_uncalibrated_accepts_gwaya_alone():
    """Owner decision of 2026-12-23: an uncalibrated bio judge does not escalate; the GWAYA-VERIFIED answer is delivered."""
    ts = tasks(3)
    fake = FakeT4(domains={t["prompt"]: "bio" for t in ts})
    out = JuniorCompanionT4(fake, calibration=None, judge_domains=frozenset({"quantum", "bio"})).run_batch(ts)
    assert all(o.handled_by == "junior" and o.judge == JudgeStatus.ABSTAIN_UNCALIBRATED.value for o in out["outcomes"])
    assert not any(c[0] in ("judge_load", "judge_score") for c in fake.calls)


def test_owner_rule_does_not_apply_to_quantum():
    ts = tasks(3)
    fake = FakeT4(domains=quantum(ts))
    out = JuniorCompanionT4(fake, calibration=None).run_batch(ts)
    assert all(o.handled_by == "frontier" for o in out["outcomes"])
