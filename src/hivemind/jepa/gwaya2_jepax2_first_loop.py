# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unified Stage-0 integration of GWAYA v2, JEPA-X^2 DPO v4 judges, and the first junior loop.

Wires together the verified Dec 21-24, 2026 stabilization artefacts into a single,
fail-closed CPU-testable orchestrator without weakening any hardware, epistemic,
or security invariant:
  - GWAYA v2 deterministic gate (`evaluate_gwaya2_candidate_gate`: untouched vendored
    `third_party/gwaya/ast_audit.py` + read-only HiveMind comment-marker wrapper)
    layered strictly in front of the GWAYA v3b verifier (`qwen3.5:9b`, MET 7.5% <= 10%,
    PR #1265; `qwen2.5-coder:7b-instruct` stays the 5.3% scientific reference).
  - JEPA-X^2 DPO v4 length-neutral MET judges (`quantum` seed 3 p080, `bio` seed 1
    p070, PR #1263) + `lean4` Part B MET (PR #1266, held strictly `UNCALIBRATED`
    and escalating fail-closed until inner-val calibrated below the 20% E1 bar).
  - First loop scheduler (`JuniorCompanionT4`, PR #1262): single resident GPU model,
    shared T4 lease, >= 4,300 MiB VRAM floor (`AGENTS.md`), never evicting foreign
    models, Amendment 4 three-class scoring (`CORRECT` / `CORRECTABLE` / `WRONG`),
    and both Amendment 4 and original-rule verdicts reported side-by-side.
  - Fail-closed Stage-0 interlock (`evaluate_jepax4_convergence_gate`): reads the
    committed `E17 X3-2` (`NOT_MET`, #1253) and `E7b-2` (`NOT_MET`, #1259) receipts
    directly so `STAGE1_FULL_CONVERGENCE` stays locked.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from hivemind.jepa.gwaya2_jepax4_interlock import (
    GWAYA2_VERSION,
    JEPA_X4_VERSION,
    ConvergenceGateDecision,
    ConvergenceGateInput,
    assert_interlock_registry_invariant,
    evaluate_gwaya2_candidate_gate,
    evaluate_jepax4_convergence_gate,
)
from hivemind.jepa.junior_companion_t4 import (
    BACKEND_METHODS,
    FLOOR_MIB,
    JudgeCalibration,
    JuniorCompanionT4,
    TaskOutcome,
)

FIRST_LOOP_INTEGRATION_SCHEMA: str = "hivemind.gwaya2_jepax2_first_loop.v1"
DEFAULT_GENERATOR_MODEL: str = "qwen3.5:9b"
SCIENTIFIC_REFERENCE_MODEL: str = "qwen2.5-coder:7b-instruct"
DEFAULT_JUDGE_NAME: str = "judge:jepax2-dpo-v4-quantum+bio"
DEFAULT_NUM_PREDICT: int = 2048
DEFAULT_BATCH_SIZE: int = 20

_DOMAIN_TO_LANGUAGE: dict[str, str] = {
    "lean4": "lean4",
    "rust": "rust",
    "rust_verus": "rust",
    "cpp": "cpp",
    "security": "cpp",
    "go": "go",
}

#: Sealed inner-validation calibrations from Amendment 4 (23 Dec 2026, run_20261223T161119).
#: ``lean4`` is MET in #1266 (held-out AUROC 0.592-0.595 vs 0.568 base, length-only 0.500),
#: but E1 top-10% false accepts were 31.6% (> 20% bar), so it stays uncalibrated (None).
AMENDMENT4_DEFAULT_CALIBRATIONS: dict[str, JudgeCalibration | None] = {
    "quantum": JudgeCalibration(
        threshold=-3.058,
        target_precision=0.80,
        achieved_precision=0.8214285714285714,
        n_items=126,
        n_clusters=16,
        n_accepted=28,
        items_sha256="96b2b5ad99e7a301b2d2a546e890bea6931bb6170ed74caa40fb5bf48519716d",
        source="inner_val",
    ),
    "bio": JudgeCalibration(
        threshold=-5.620,
        target_precision=0.70,
        achieved_precision=0.7058823529411765,
        n_items=88,
        n_clusters=12,
        n_accepted=34,
        items_sha256="f2dd23bc4e639a1f5a5fe9daf8272a8e95774ac01cbf59322c7f2515a5adce5c",
        source="inner_val",
    ),
    "lean4": None,
}

DEC2026_RECEIPT_FILES: dict[str, str] = {
    "gwaya_v3b_qwen35_9b": "artifacts/experiments/E_GWH12_VERIFIER_V3B_QWEN35_9B_T4_2026-12-23.json",
    "jepax2_dpo_v4_quantum": "artifacts/experiments/E_JEPAX2_DPO_V4_QUANTUM_final_2026-12-23.json",
    "jepax2_dpo_v4_bio": "artifacts/experiments/E_JEPAX2_DPO_V4_BIO_final_2026-12-23.json",
    "jepax2_lean_b": "artifacts/experiments/E_LEAN_RUST_LEAN_B_FINAL_2026-12-23.json",
    "e17_x3_2": "artifacts/experiments/E_JEPAX3_GOODVIEWS_X3_2_2026-12-22.json",
    "e7b_2_stage1": "artifacts/experiments/E_E7B2_ANALYSIS_STAGE1_2026-12-23.json",
    "gwaya_v3_humaneval": "artifacts/experiments/E_GWH12_VERIFIER_CONFIRMATION_V3_T4_HUMANEVAL_2026-12-23.json",
}


def _extract_verdict(payload: Mapping[str, Any]) -> str:
    raw = payload.get("verdict")
    if isinstance(raw, Mapping):
        return str(raw.get("verdict") or "UNKNOWN")
    if raw is not None:
        return str(raw)
    if "decision" in payload:
        return str(payload["decision"])
    return "UNKNOWN"


def load_dec2026_stabilization_ledger(
    repo_root: Path,
    *,
    vram_free_mib: int = 10_500,
) -> dict[str, Any]:
    """Read committed Dec 21-24 receipts and compute the live fail-closed interlock decision."""
    registry_count = assert_interlock_registry_invariant()
    receipts: dict[str, dict[str, Any]] = {}
    for key, rel in DEC2026_RECEIPT_FILES.items():
        path = repo_root / rel
        if not path.is_file():
            receipts[key] = {"path": rel, "present": False, "verdict": "MISSING", "receipt_sha256": None}
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        receipts[key] = {
            "path": rel,
            "present": True,
            "verdict": _extract_verdict(data),
            "receipt_sha256": data.get("receipt_sha256"),
        }

    gate_in = ConvergenceGateInput(
        e17_good_views_status=receipts["e17_x3_2"]["verdict"],
        e7b_looped_kv_status=receipts["e7b_2_stage1"]["verdict"],
        gw_h1_h2_t4_status=receipts["gwaya_v3b_qwen35_9b"]["verdict"],
        jx_h4_cpu_status="MET",
        hostile_ast_block_rate=1.0,
        vram_free_mib=vram_free_mib,
        min_free_vram_mib=FLOOR_MIB,
    )
    decision: ConvergenceGateDecision = evaluate_jepax4_convergence_gate(gate_in)

    return {
        "schema": FIRST_LOOP_INTEGRATION_SCHEMA,
        "gwaya2_version": GWAYA2_VERSION,
        "jepa_x4_version": JEPA_X4_VERSION,
        "specialist_registry_count": registry_count,
        "default_generator": DEFAULT_GENERATOR_MODEL,
        "scientific_reference_generator": SCIENTIFIC_REFERENCE_MODEL,
        "default_num_predict": DEFAULT_NUM_PREDICT,
        "receipts": receipts,
        "honest_caveats": [
            "E17 X3-2 (PR #1253) and E7b-2 Stage 1 (PR #1259) are NOT_MET: STAGE1_FULL_CONVERGENCE stays locked.",
            "Lean 4 Part B (PR #1266) is MET on held-out AUROC (0.592-0.595 vs 0.568) but E1 top-10% false accepts = 31.6% (>20% bar): lean4 judge stays UNCALIBRATED and escalates fail-closed.",
            "Junior first-test Quantum Run 1 (num_predict=512, p060) stays FAIL (13/40 JACS, 2/15=13.3% false-accept); Amendment 4 (num_predict=2048, p080/p070, 3 classes) governs subsequent runs.",
        ],
        "convergence_decision": decision.to_dict(),
    }


def _language_for_task(task: Mapping[str, Any]) -> str:
    explicit = task.get("language")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip().lower()
    domain = str(task.get("domain") or "").strip().lower()
    return _DOMAIN_TO_LANGUAGE.get(domain, "python")


class Gwaya2GuardedBackend:
    """Wraps any JuniorCompanionT4 backend with the GWAYA v2 AST + read-only comment-marker gate."""

    def __init__(self, inner: Any) -> None:
        missing = [m for m in BACKEND_METHODS if not callable(getattr(inner, m, None))]
        if missing:
            raise TypeError(f"wrapped backend lacks {missing}")
        self._inner = inner
        self.wrapper_rejections: list[dict[str, Any]] = []

    def free_mib(self) -> int | None:
        return self._inner.free_mib()

    def lease_acquire(self, holder: Mapping[str, Any]) -> bool:
        return bool(self._inner.lease_acquire(holder))

    def lease_release(self) -> None:
        self._inner.lease_release()

    def ollama_resident(self) -> list[str]:
        return list(self._inner.ollama_resident())

    def ollama_load(self, model: str) -> None:
        self._inner.ollama_load(model)

    def ollama_unload(self, model: str) -> None:
        self._inner.ollama_unload(model)

    def generate(self, model: str, task: Mapping[str, Any]) -> list[str]:
        return list(self._inner.generate(model, task))

    def gwaya_verify(self, task: Mapping[str, Any], code: str) -> str:
        lang = _language_for_task(task)
        gate = evaluate_gwaya2_candidate_gate(code, lang, oracle_passed=True)
        if not gate["accepted"]:
            self.wrapper_rejections.append(
                {
                    "task_id": str(task.get("task_id") or ""),
                    "language": lang,
                    "verdict": gate["verdict"],
                    "violations": list(gate["violations"]),
                }
            )
            return "FAILED"
        return str(self._inner.gwaya_verify(task, code))

    def judge_load(self) -> None:
        self._inner.judge_load()

    def judge_unload(self) -> None:
        self._inner.judge_unload()

    def judge_score(self, prompt: str, code: str, domain: str | None = None) -> float:
        return float(self._inner.judge_score(prompt, code, domain))

    def route(self, prompt: str) -> str:
        return str(self._inner.route(prompt))

    def frontier_solve(self, task: Mapping[str, Any], reason: str) -> Any:
        return self._inner.frontier_solve(task, reason)


def classify_amendment4(hidden_ok: bool | None, per_assert: Mapping[str, Any] | None) -> str:
    """Classify one junior answer as CORRECT, CORRECTABLE, or WRONG (fail-closed)."""
    if hidden_ok is True:
        return "CORRECT"
    if not per_assert or not per_assert.get("visible"):
        return "WRONG"
    hidden_list = list(per_assert.get("hidden") or [])
    if not hidden_list:
        return "WRONG"
    passed = sum(1 for ok in hidden_list if ok is True)
    return "CORRECTABLE" if 2 * passed >= len(hidden_list) else "WRONG"


def score_first_loop_outcomes(
    outcomes: Sequence[TaskOutcome],
    tasks: Sequence[Mapping[str, Any]],
    hidden_verdicts: Mapping[str, bool | None],
    *,
    per_assert_splits: Mapping[str, Mapping[str, Any]] | None = None,
    aborted: bool = False,
) -> dict[str, Any]:
    """Compute exact Amendment 4 (modest 3-class) and original-rule metrics side by side."""
    splits = per_assert_splits or {}
    domain_by_id = {str(t["task_id"]): str(t.get("domain") or "unknown") for t in tasks}
    n_total = len(tasks)
    junior_outcomes = [o for o in outcomes if o.handled_by == "junior"]
    n_junior = len(junior_outcomes)

    classes: dict[str, str] = {}
    n_correct = 0
    n_correctable = 0
    n_wrong = 0
    n_original_wrong = 0
    per_domain: dict[str, dict[str, int]] = {}

    for t in tasks:
        dom = domain_by_id[str(t["task_id"])]
        per_domain.setdefault(dom, {"n": 0, "junior": 0, "correct": 0, "correctable": 0, "wrong": 0, "escalated": 0})
        per_domain[dom]["n"] += 1

    for o in outcomes:
        dom = domain_by_id.get(o.task_id, "unknown")
        per_domain.setdefault(dom, {"n": 0, "junior": 0, "correct": 0, "correctable": 0, "wrong": 0, "escalated": 0})
        if o.handled_by != "junior":
            per_domain[dom]["escalated"] += 1
            continue
        per_domain[dom]["junior"] += 1
        h_ok = hidden_verdicts.get(o.task_id)
        if h_ok is not True:
            n_original_wrong += 1
        cls = classify_amendment4(h_ok, splits.get(o.task_id))
        classes[o.task_id] = cls
        if cls == "CORRECT":
            n_correct += 1
            per_domain[dom]["correct"] += 1
        elif cls == "CORRECTABLE":
            n_correctable += 1
            per_domain[dom]["correctable"] += 1
        else:
            n_wrong += 1
            per_domain[dom]["wrong"] += 1

    useful = n_correct + n_correctable
    if aborted:
        dec_a4 = "ABORTED"
        dec_orig = "ABORTED"
    elif n_junior < 10 or n_total == 0:
        dec_a4 = "INCONCLUSIVE"
        dec_orig = "INCONCLUSIVE"
    else:
        a4_pass = Fraction(useful, n_total) >= Fraction(1, 5) and Fraction(n_wrong, n_junior) <= Fraction(1, 5)
        orig_pass = Fraction(n_correct, n_total) >= Fraction(1, 5) and Fraction(n_original_wrong, n_junior) <= Fraction(1, 10)
        dec_a4 = "PASS" if a4_pass else "FAIL"
        dec_orig = "PASS" if orig_pass else "FAIL"

    return {
        "n_total": n_total,
        "n_junior": n_junior,
        "n_escalated": n_total - n_junior,
        "correct": n_correct,
        "correctable": n_correctable,
        "wrong": n_wrong,
        "useful_rate": round(useful / n_total, 6) if n_total else 0.0,
        "jacs": round(n_correct / n_total, 6) if n_total else 0.0,
        "wrong_rate_a4": round(n_wrong / n_junior, 6) if n_junior else 0.0,
        "false_accept_original": round(n_original_wrong / n_junior, 6) if n_junior else 0.0,
        "decision_amendment4": dec_a4,
        "decision_original_rule": dec_orig,
        "report_only": aborted,
        "per_domain": per_domain,
        "classes": classes,
    }


@dataclass
class Gwaya2JepaX2FirstLoop:
    """Stage-0 integrated first loop: GWAYA v2 wrapper + GWAYA v3b verifier + JEPA-X^2 DPO v4 judges."""

    backend: Any
    repo_root: Path
    generator: str = DEFAULT_GENERATOR_MODEL
    judge_name: str = DEFAULT_JUDGE_NAME
    calibrations: Mapping[str, JudgeCalibration | None] | None = None
    accept_when_judge_out_of_domain: bool = True
    accept_gwaya_alone_when_uncalibrated: frozenset[str] = frozenset({"bio"})
    batch_size: int = DEFAULT_BATCH_SIZE
    floor_mib: int = FLOOR_MIB

    def __post_init__(self) -> None:
        assert_interlock_registry_invariant()
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.floor_mib < FLOOR_MIB:
            raise ValueError(f"floor_mib={self.floor_mib} violates AGENTS.md {FLOOR_MIB} MiB floor")
        self.guarded_backend = Gwaya2GuardedBackend(self.backend)
        cal_map = dict(AMENDMENT4_DEFAULT_CALIBRATIONS if self.calibrations is None else self.calibrations)
        self.calibrations_active = cal_map
        self.companion = JuniorCompanionT4(
            backend=self.guarded_backend,
            generator=self.generator,
            judge_name=self.judge_name,
            judge_domains=frozenset(cal_map.keys()),
            calibrations=cal_map,
            accept_when_judge_out_of_domain=self.accept_when_judge_out_of_domain,
            accept_gwaya_alone_when_uncalibrated=self.accept_gwaya_alone_when_uncalibrated,
            floor_mib=self.floor_mib,
        )

    def run_first_loop(
        self,
        tasks: Sequence[Mapping[str, Any]],
        *,
        hidden_verdict_fn: Callable[[str], bool | None],
        per_assert_split_fn: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Run queued batches through GWAYA v2 -> GWAYA v3b -> JEPA-X^2 DPO v4 -> frontier escalation."""
        free_now = self.guarded_backend.free_mib()
        ledger = load_dec2026_stabilization_ledger(
            self.repo_root,
            vram_free_mib=free_now if free_now is not None else 0,
        )
        all_outcomes: list[TaskOutcome] = []
        batches: list[dict[str, Any]] = []
        aborted = False

        for start in range(0, len(tasks), self.batch_size):
            chunk = list(tasks[start : start + self.batch_size])
            if aborted:
                for t in chunk:
                    all_outcomes.append(
                        TaskOutcome(
                            task_id=str(t["task_id"]),
                            handled_by="frontier",
                            reason="junior_unavailable: prior_batch_aborted",
                        )
                    )
                batches.append({"start": start, "n_tasks": len(chunk), "stopped": "prior_batch_aborted"})
                continue

            rep = self.companion.run_batch(chunk)
            all_outcomes.extend(rep["outcomes"])
            batch_err = rep.get("gpu_error") or rep.get("judge_error")
            if batch_err is not None:
                aborted = True
            batches.append(
                {
                    "start": start,
                    "n_tasks": rep["n_tasks"],
                    "n_junior": rep["n_junior"],
                    "gpu_error": rep["gpu_error"],
                    "judge_error": rep["judge_error"],
                    "min_free_mib_seen": rep["min_free_mib_seen"],
                }
            )

        hidden_map = {str(t["task_id"]): hidden_verdict_fn(str(t["task_id"])) for t in tasks}
        split_map: dict[str, Mapping[str, Any]] = {}
        if per_assert_split_fn is not None:
            task_by_id = {str(t["task_id"]): t for t in tasks}
            for o in all_outcomes:
                if o.handled_by == "junior" and o.task_id in task_by_id:
                    split_map[o.task_id] = per_assert_split_fn(task_by_id[o.task_id])

        metrics = score_first_loop_outcomes(
            all_outcomes,
            tasks,
            hidden_map,
            per_assert_splits=split_map,
            aborted=aborted,
        )
        min_free_vals = [b["min_free_mib_seen"] for b in batches if b.get("min_free_mib_seen") is not None]

        report: dict[str, Any] = {
            "schema": FIRST_LOOP_INTEGRATION_SCHEMA,
            "interlock_mode": ledger["convergence_decision"]["interlock_mode"],
            "full_convergence_unlocked": ledger["convergence_decision"]["full_convergence_unlocked"],
            "blocking_gates": ledger["convergence_decision"]["blocking_gates"],
            "specialist_registry_count": ledger["specialist_registry_count"],
            "generator": self.generator,
            "judge_name": self.judge_name,
            "judge_calibrations": {
                dom: (asdict(cal) if cal is not None else None)
                for dom, cal in sorted(self.calibrations_active.items())
            },
            "floor_mib": self.floor_mib,
            "min_free_mib_seen": min(min_free_vals) if min_free_vals else None,
            "wrapper_rejections_count": len(self.guarded_backend.wrapper_rejections),
            "wrapper_rejections": list(self.guarded_backend.wrapper_rejections),
            "batches": batches,
            "metrics": metrics,
            "stabilization_ledger": ledger,
            "outcomes": [
                {
                    "task_id": o.task_id,
                    "handled_by": o.handled_by,
                    "reason": o.reason,
                    "gwaya": list(o.gwaya),
                    "judge": o.judge,
                    "a4_class": metrics["classes"].get(o.task_id),
                }
                for o in all_outcomes
            ],
        }
        blob = json.dumps(report, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        report["receipt_sha256"] = hashlib.sha256(blob).hexdigest()
        return report
