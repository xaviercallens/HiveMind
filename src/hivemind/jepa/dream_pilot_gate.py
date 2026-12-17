# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Fail-closed policy, trace filter, shuffled-control builder, and ratchet for Dream nocturnal pilots.

Implements the owner-approved two-phase Dream policy (2026-12-17):
  - **Phase A (`self_learn`, authorized now):** trains the local student strictly on its own
    oracle-verified repaired traces (`oracle_verified=True`, `resolved_by` in
    `{"open_weight_t1", "open_weight_t2"}`, rejecting all `frontier` / `teacher` traces), paired
    with a mandatory 50/50 balanced shuffled-label negative control arm.
  - **Phase B (`teacher_student`, deferred pending preregistration):** preserves the 2026-12-04
    freeze on ad-hoc teacher->student distillation while permitting a small, SHA-256-sealed,
    owner-approved pre-registered pilot (`max_pairs <= 250`, `max_teacher_ratio <= 0.50`, all
    teacher traces oracle-verified) after a Phase A baseline receipt exists.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

from hivemind.jepa.openweight_cascade_monitor import VALID_RESOLVERS

DREAM_POLICY_SCHEMA: str = "hivemind.dream.two_phase_policy/1"
DREAM_PREREG_SCHEMA: str = "hivemind.dream.teacher_student_prereg/1"
DREAM_PLAN_SCHEMA: str = "hivemind.dream.nocturnal_pilot_plan/1"
DREAM_RUN_SCHEMA: str = "hivemind.dream.nocturnal_pilot_run/1"

DREAM_PHASES: tuple[str, ...] = ("self_learn", "teacher_student")
STUDENT_RESOLVERS: frozenset[str] = frozenset({"open_weight_t1", "open_weight_t2"})
STUDENT_SOURCES: frozenset[str] = frozenset({"local_student_verified", "local_student", ""})
TEACHER_SOURCES: frozenset[str] = frozenset({"teacher_verified", "frontier_escalation"})

PHASE_B_MAX_PAIRS_CAP: int = 250
PHASE_B_MAX_TEACHER_RATIO: float = 0.50
MIN_FREE_VRAM_MIB: int = 4300
MAX_GPU_SECONDS_CAP: int = 7200
PROTECTED_T4_PREFIX: str = "/opt/hivemind/t4"


def guard_output_path(path: str | Path) -> Path:
    """Resolve `path` and fail closed if it points inside protected `/opt/hivemind/t4/`."""
    resolved = Path(path).expanduser().resolve()
    resolved_str = str(resolved)
    if resolved_str == PROTECTED_T4_PREFIX or resolved_str.startswith(PROTECTED_T4_PREFIX + "/"):
        raise ValueError(f"REFUSED: path '{resolved_str}' touches protected {PROTECTED_T4_PREFIX}/.")
    return resolved


def seal_sha256(payload: Mapping[str, Any], *, key: str = "receipt_sha256") -> dict[str, Any]:
    """Return a copy of `payload` annotated with its canonical sorted-JSON SHA-256 digest."""
    body = {k: v for k, v in payload.items() if k != key}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    body[key] = hashlib.sha256(canonical).hexdigest()
    return body


def verify_sha256(payload: Mapping[str, Any], *, key: str = "receipt_sha256") -> bool:
    """Verify the canonical SHA-256 seal stored under `key`."""
    claimed = str(payload.get(key) or "").strip().lower()
    if len(claimed) != 64:
        return False
    expected = seal_sha256(payload, key=key)[key]
    return claimed == expected


def _classify_provenance(row: Mapping[str, Any]) -> str:
    resolved_by = str(row.get("resolved_by") or "").strip()
    source = str(row.get("source") or "").strip()
    if resolved_by not in VALID_RESOLVERS:
        return "unknown"
    if resolved_by == "frontier" or source in TEACHER_SOURCES:
        return "teacher"
    if resolved_by in STUDENT_RESOLVERS and source in STUDENT_SOURCES:
        return "student"
    return "unknown"


def filter_dream_traces(
    rows: Sequence[Mapping[str, Any]],
    *,
    phase: str,
    domain: str = "all",
    max_pairs: int = PHASE_B_MAX_PAIRS_CAP,
    max_teacher_ratio: float = PHASE_B_MAX_TEACHER_RATIO,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Deterministically filter & deduplicate cascade traces according to Phase A or Phase B rules."""
    if phase not in DREAM_PHASES:
        raise ValueError(f"Unsupported phase {phase!r}; expected one of {DREAM_PHASES}")
    if max_pairs < 1:
        raise ValueError("max_pairs must be >= 1")
    if phase == "teacher_student":
        if max_pairs > PHASE_B_MAX_PAIRS_CAP:
            raise ValueError(f"Phase B max_pairs ({max_pairs}) exceeds hard cap ({PHASE_B_MAX_PAIRS_CAP})")
        if not (0.0 < max_teacher_ratio <= PHASE_B_MAX_TEACHER_RATIO):
            raise ValueError(f"Phase B max_teacher_ratio must be in (0, {PHASE_B_MAX_TEACHER_RATIO}]")

    stats = {
        "input_rows": len(rows),
        "dropped_unverified": 0,
        "dropped_domain_mismatch": 0,
        "dropped_incomplete_or_identical": 0,
        "dropped_unknown_source": 0,
        "dropped_teacher_in_self_learn": 0,
        "dropped_duplicate": 0,
        "dropped_teacher_ratio_cap": 0,
        "student_kept": 0,
        "teacher_kept": 0,
        "total_kept": 0,
    }
    wanted_domain = (domain or "all").strip().lower()
    seen: set[str] = set()
    student_rows: list[dict[str, Any]] = []
    teacher_rows: list[dict[str, Any]] = []

    for row in rows:
        if row.get("oracle_verified") is not True:
            stats["dropped_unverified"] += 1
            continue
        row_domain = str(row.get("domain") or "general").strip().lower()
        if wanted_domain != "all" and row_domain != wanted_domain:
            stats["dropped_domain_mismatch"] += 1
            continue
        prompt = str(row.get("prompt") or "").strip()
        failed = str(row.get("failed_code") or "").strip()
        verified = str(row.get("verified_code") or "").strip()
        if not prompt or not failed or not verified or failed == verified:
            stats["dropped_incomplete_or_identical"] += 1
            continue
        prov = _classify_provenance(row)
        if prov == "unknown":
            stats["dropped_unknown_source"] += 1
            continue
        if prov == "teacher" and phase == "self_learn":
            stats["dropped_teacher_in_self_learn"] += 1
            continue
        fp = hashlib.sha256(f"{prompt}\x00{verified}".encode("utf-8")).hexdigest()
        if fp in seen:
            stats["dropped_duplicate"] += 1
            continue
        seen.add(fp)
        enriched = dict(row)
        enriched["domain"] = row_domain
        enriched["prompt"] = prompt
        enriched["failed_code"] = failed
        enriched["verified_code"] = verified
        enriched["dream_provenance"] = prov
        enriched["trace_sha256"] = fp
        if prov == "student":
            student_rows.append(enriched)
        else:
            teacher_rows.append(enriched)

    if phase == "self_learn":
        selected = student_rows[:max_pairs]
        stats["student_kept"] = len(selected)
        stats["total_kept"] = len(selected)
        return selected, stats

    # Phase B: student anchor is mandatory so teacher fraction never exceeds max_teacher_ratio.
    if not student_rows:
        stats["dropped_teacher_ratio_cap"] = len(teacher_rows)
        return [], stats

    max_teacher_by_ratio = int(math.floor(len(student_rows) * max_teacher_ratio / (1.0 - max_teacher_ratio)))
    max_teacher_by_budget = int(math.floor(max_pairs * max_teacher_ratio))
    allowed_teacher = min(len(teacher_rows), max_teacher_by_ratio, max_teacher_by_budget)
    stats["dropped_teacher_ratio_cap"] = len(teacher_rows) - allowed_teacher
    kept_teacher = teacher_rows[:allowed_teacher]
    kept_student = student_rows[: max_pairs - len(kept_teacher)]
    selected = kept_student + kept_teacher
    stats["student_kept"] = len(kept_student)
    stats["teacher_kept"] = len(kept_teacher)
    stats["total_kept"] = len(selected)
    return selected, stats


def build_treatment_and_control_candidates(
    traces: Sequence[Mapping[str, Any]],
    *,
    seed: int = 20261217,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build paired candidate rows for `train_jepa_x2_nearmiss_dpo_t4.py` (treatment + 50/50 flipped control).

    The shuffled-label control deterministically flips the `(verified, failed)` labels on exactly
    `len(traces) // 2` traces so every cluster stays paired while expected random AUROC stays `0.50`.
    """
    n = len(traces)
    rng = random.Random(int(seed))
    flip_count = n // 2
    flipped_indices = set(rng.sample(range(n), flip_count)) if flip_count > 0 else set()

    treatment: list[dict[str, Any]] = []
    control: list[dict[str, Any]] = []

    for idx, tr in enumerate(traces):
        fp = str(tr.get("trace_sha256") or hashlib.sha256(f"{tr['prompt']}\x00{tr['verified_code']}".encode()).hexdigest())[:12]
        cluster = f"dream_{fp}"
        task_id = str(tr.get("task_id") or cluster)
        domain = str(tr.get("domain") or "python")
        prov = str(tr.get("dream_provenance") or "student")
        prompt = str(tr["prompt"])
        verified = str(tr["verified_code"])
        failed = str(tr["failed_code"])

        treatment.append(
            {
                "id": f"{cluster}_pos",
                "cluster": cluster,
                "task_id": task_id,
                "domain": domain,
                "prompt": prompt,
                "code": verified,
                "label": 1,
                "passed": True,
                "family": f"{prov}_verified",
            }
        )
        treatment.append(
            {
                "id": f"{cluster}_neg",
                "cluster": cluster,
                "task_id": task_id,
                "domain": domain,
                "prompt": prompt,
                "code": failed,
                "label": 0,
                "passed": False,
                "family": str(tr.get("failure_bucket") or "oracle_rejected"),
            }
        )

        is_flipped = idx in flipped_indices
        control.append(
            {
                "id": f"{cluster}_a",
                "cluster": cluster,
                "task_id": task_id,
                "domain": domain,
                "prompt": prompt,
                "code": verified,
                "label": 0 if is_flipped else 1,
                "passed": not is_flipped,
                "family": "ctrl_flipped" if is_flipped else "ctrl_kept",
            }
        )
        control.append(
            {
                "id": f"{cluster}_b",
                "cluster": cluster,
                "task_id": task_id,
                "domain": domain,
                "prompt": prompt,
                "code": failed,
                "label": 1 if is_flipped else 0,
                "passed": is_flipped,
                "family": "ctrl_flipped" if is_flipped else "ctrl_kept",
            }
        )

    meta = {
        "n_clusters": n,
        "treatment_rows": len(treatment),
        "control_rows": len(control),
        "control_flipped_clusters": len(flipped_indices),
        "control_flip_fraction": round(len(flipped_indices) / float(n), 4) if n else 0.0,
        "seed": int(seed),
    }
    return treatment, control, meta


def validate_phase_b_preregistration(prereg: Mapping[str, Any]) -> list[str]:
    """Validate a Phase B `teacher -> student` preregistration document; returns error messages."""
    errors: list[str] = []
    if prereg.get("schema") != DREAM_PREREG_SCHEMA:
        errors.append(f"schema must be {DREAM_PREREG_SCHEMA!r}")
    if prereg.get("owner_approved") is not True:
        errors.append("owner_approved must be explicitly true")
    if not verify_sha256(prereg, key="prereg_sha256"):
        errors.append("prereg_sha256 seal is missing or invalid")
    if not str(prereg.get("phase_a_baseline_receipt") or "").strip():
        errors.append("phase_a_baseline_receipt is required before running Phase B")
    if not str(prereg.get("frozen_after_utc") or "").strip():
        errors.append("frozen_after_utc timestamp is required")
    if not str(prereg.get("domain") or "").strip():
        errors.append("domain is required")
    try:
        mp = int(prereg.get("max_pairs", 0))
        if not (1 <= mp <= PHASE_B_MAX_PAIRS_CAP):
            errors.append(f"max_pairs must be in [1, {PHASE_B_MAX_PAIRS_CAP}], got {mp}")
    except (TypeError, ValueError):
        errors.append("max_pairs must be an integer")
    try:
        mtr = float(prereg.get("max_teacher_ratio", 0.0))
        if not math.isfinite(mtr) or not (0.0 < mtr <= PHASE_B_MAX_TEACHER_RATIO):
            errors.append(f"max_teacher_ratio must be in (0, {PHASE_B_MAX_TEACHER_RATIO}], got {mtr}")
    except (TypeError, ValueError):
        errors.append("max_teacher_ratio must be a finite float")
    kc = prereg.get("kill_criteria")
    if not isinstance(kc, list) or not any(str(item).strip() for item in kc):
        errors.append("kill_criteria must be a non-empty list")
    return errors


def evaluate_dream_ratchet(
    *,
    treatment_auroc: float,
    treatment_ci_low: float,
    base_auroc: float,
    control_auroc: float,
    heldout_regressions: int,
    min_lift_over_control: float = 0.02,
) -> dict[str, Any]:
    """Evaluate the mandatory Dream promotion ratchet (must beat base + shuffled control, 0 regressions)."""
    vals = (treatment_auroc, treatment_ci_low, base_auroc, control_auroc)
    if any(not math.isfinite(float(v)) for v in vals):
        raise ValueError("All AUROC metrics must be finite floats")
    if int(heldout_regressions) < 0:
        raise ValueError("heldout_regressions must be >= 0")

    delta_base = round(float(treatment_auroc) - float(base_auroc), 6)
    delta_ctrl = round(float(treatment_auroc) - float(control_auroc), 6)
    reasons: list[str] = []

    if int(heldout_regressions) > 0:
        reasons.append(f"heldout_regressions={heldout_regressions} > 0")
        verdict = "REJECT_REGRESSION"
    elif float(treatment_ci_low) <= float(base_auroc):
        reasons.append(f"treatment_ci_low ({treatment_ci_low:.4f}) <= base_auroc ({base_auroc:.4f})")
        verdict = "HOLD_NO_GAIN"
    elif delta_ctrl < float(min_lift_over_control):
        reasons.append(f"delta_vs_control ({delta_ctrl:.4f}) < min_lift_over_control ({min_lift_over_control:.4f})")
        verdict = "HOLD_CONTROL_BEAT"
    else:
        reasons.append("beats frozen base (CI95 low) and shuffled control with zero held-out regressions")
        verdict = "PROMOTE"

    return {
        "verdict": verdict,
        "ratchet_passed": verdict == "PROMOTE",
        "treatment_auroc": float(treatment_auroc),
        "treatment_ci_low": float(treatment_ci_low),
        "base_auroc": float(base_auroc),
        "control_auroc": float(control_auroc),
        "delta_vs_base": delta_base,
        "delta_vs_control": delta_ctrl,
        "heldout_regressions": int(heldout_regressions),
        "min_lift_over_control": float(min_lift_over_control),
        "reasons": reasons,
    }
