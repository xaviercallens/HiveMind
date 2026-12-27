# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Junior companion on one Tesla T4: GWAYA verifier + JEPA-X^2 judge, time-shared under the VRAM floor.

Plan: ``docs/JUNIOR_COMPANION_T4_INTEGRATION_PLAN.md``. Status: **CPU-only design, never run on the GPU.**

Decision flow for one batch of tasks::

    generator (Ollama, GPU phase G)  ->  GWAYA verify (CPU)  ->  JEPA-X^2 judge ranks / abstains (GPU phase J)
                                                   |                             |
                                                   +-- rejected -> frontier      +-- abstain / veto -> frontier

Residency policy (why time-sharing): free VRAM with nothing resident was 14,912 MiB (receipts), the floor is
4,300 MiB, so 10,612 MiB may be resident at once. The default generator qwen3.5:9b measured 6,293 MiB (v3b probe; the 7b 5,483 MiB, E16); the NF4
judge is budgeted at 7,000 MiB (unmeasured). Together they exceed the budget, so **at most one GPU model is
resident at a time**: the whole batch is generated, the generator is unloaded, then the judge is loaded once for
all judge-eligible candidates and unloaded. Every load is admitted only if ``free - need >= floor`` (plus a margin
for unmeasured footprints), and free VRAM is re-measured after every load and every GPU call; a reading below the
floor unloads this module's model at once and sends the remaining tasks to the frontier.

Rules this module enforces:

* the shared lease is taken before any GPU step and released in ``finally``;
* a model resident in Ollama that this module did not load is never evicted: the GPU phase is refused instead;
* only models this module loaded are unloaded;
* unknown free VRAM (``None``) refuses;
* the judge can never accept a candidate GWAYA rejected (it only sees VERIFIED candidates);
* an uncalibrated judge, or a task outside the judge's MET domain, abstains; by default an abstention escalates.

No torch, no CUDA, no network at import time. All GPU, Ollama, lease and frontier access goes through injected
callables, so the policy is testable with mocks on CPU.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
from typing import Any, Mapping, Sequence

#: 4,300 MiB, AGENTS.md section 1. Same value as ``gwaya_jepa_x2_bridge.T4_MIN_FREE_VRAM_MIB`` and
#: ``scripts/t4_gpu_lease.FLOOR_MIB`` (a test checks this); not imported from the bridge because it imports torch.
FLOOR_MIB: int = 4_300
#: Free VRAM of the T4 with nothing resident (E_QWEN_T4_CAPACITY_2026-12-22 ``gpu_before``; DPO v4 trainer receipt).
T4_FREE_EMPTY_MIB: int = 14_912
#: Extra headroom required when admitting a model whose footprint has never been measured on this T4.
UNMEASURED_MARGIN_MIB: int = 1_000
SCHEMA = "hivemind.junior_companion_t4.batch/1"


@dataclass(frozen=True)
class Footprint:
    """VRAM a resident model takes, and where the number comes from."""

    mib: int
    measured: bool
    source: str

    def admission_mib(self) -> int:
        return int(self.mib) + (0 if self.measured else UNMEASURED_MARGIN_MIB)


#: Footprints used for planning. ``measured=False`` rows are budgets, not measurements: they must be measured on the
#: T4 (with the same probe as E16 / GWAYA v3b) before any real run, and the admission adds UNMEASURED_MARGIN_MIB.
FOOTPRINTS: dict[str, Footprint] = {
    "qwen2.5-coder:1.5b": Footprint(1_651, True, "E16_gwaya_lite_t4_report.json H16b, ctx 4096"),
    "qwen2.5-coder:3b": Footprint(2_713, True, "E16_gwaya_lite_t4_report.json H16b, ctx 4096"),
    "qwen2.5-coder:7b": Footprint(5_483, True, "E16_gwaya_lite_t4_report.json H16a, ctx 4096"),
    "qwen2.5-coder:14b@40": Footprint(9_459, True, "E_QWEN_T4_CAPACITY_2026-12-22.json, num_gpu 40, ctx 4096"),
    "qwen3.5:9b": Footprint(6_293, True, "E_GWH12_VERIFIER_V3B_QWEN35_9B_T4.json probe: num_gpu 999, ctx 4096, think false, "
                                         "free_min 8,619 from 14,912 MiB (context-filling generation)"),
    "judge:jepax2-dpo-v4-quantum": Footprint(
        7_000, False, "dpo_v3_sweep.py/dpo_v4_run.py --need-mib default (UNMEASURED training peak of a 7B NF4 run)"),
    #: one NF4 base, two LoRA adapters (quantum seed3, bio seed1) in one process, one active at a time
    "judge:jepax2-dpo-v4-quantum+bio": Footprint(
        7_000, False, "same budget as the quantum judge (UNMEASURED); scripts/junior_companion_t4_measure.py measures it"),
}


def admit(free_mib: int | None, footprint: Footprint, floor_mib: int = FLOOR_MIB) -> tuple[bool, str]:
    """May ``footprint`` be loaded now without free VRAM going below the floor?"""
    if free_mib is None:
        return False, "free VRAM unknown: not loading blind"
    need = footprint.admission_mib()
    if int(free_mib) - need < int(floor_mib):
        return False, f"{free_mib} MiB free - {need} MiB needed < {floor_mib} MiB floor"
    return True, f"{free_mib} MiB free - {need} MiB needed >= {floor_mib} MiB floor"


def can_co_reside(names: Sequence[str], free_empty_mib: int = T4_FREE_EMPTY_MIB, floor_mib: int = FLOOR_MIB) -> bool:
    """Would all ``names`` fit together above the floor, from an empty GPU? (Planning only; admission still re-checks.)"""
    unknown_names = [n for n in names if n not in FOOTPRINTS]
    if unknown_names:
        raise ValueError(f"Unknown model name(s) with no entry in FOOTPRINTS: {', '.join(repr(n) for n in unknown_names)}")
    return sum(FOOTPRINTS[n].admission_mib() for n in names) <= free_empty_mib - floor_mib


# --------------------------------------------------------------------------------------------------- judge


class JudgeStatus(str, Enum):
    RANKED = "RANKED"  # calibrated, in domain, best candidate above threshold
    VETO = "VETO"  # calibrated, in domain, no candidate reaches the threshold
    ABSTAIN_UNCALIBRATED = "ABSTAIN_UNCALIBRATED"
    ABSTAIN_OUT_OF_DOMAIN = "ABSTAIN_OUT_OF_DOMAIN"
    ABSTAIN_UNAVAILABLE = "ABSTAIN_UNAVAILABLE"  # judge phase could not run (lease, floor, foreign model)


@dataclass(frozen=True)
class JudgeCalibration:
    """Accept threshold on the judge score, fitted on the adapter's inner-validation split only."""

    threshold: float
    target_precision: float
    achieved_precision: float
    n_items: int
    n_clusters: int
    n_accepted: int
    items_sha256: str
    source: str = "inner_val"


MIN_CAL_ITEMS = 48
MIN_CAL_CLUSTERS = 12
MIN_CAL_ACCEPTED = 10


def calibrate_threshold(scores: Sequence[float], labels: Sequence[int], clusters: Sequence[str], *, source: str,
                        target_precision: float = 0.90) -> JudgeCalibration | None:
    """Smallest threshold whose accepted set (score >= t) reaches ``target_precision``; ``None`` if none does.

    ``source`` must be ``"inner_val"``: a held-out set is spent by the MET gate and may not be used to tune anything.
    Too little data (items, clusters, or accepted items) also gives ``None``, i.e. the judge stays uncalibrated.
    """
    if source != "inner_val":
        raise ValueError(f"calibration source must be 'inner_val', got {source!r} (held-out data is spent)")
    if not (len(scores) == len(labels) == len(clusters)):
        raise ValueError("scores, labels and clusters differ in length")
    if len(scores) < MIN_CAL_ITEMS or len(set(clusters)) < MIN_CAL_CLUSTERS:
        return None
    rows = sorted(zip((float(s) for s in scores), (int(y) for y in labels)), key=lambda r: -r[0])
    best: tuple[float, float, int] | None = None
    tp = 0
    for i, (s, y) in enumerate(rows, start=1):
        tp += y
        if i < len(rows) and rows[i][0] == s:
            continue  # thresholds only between distinct scores
        if i >= MIN_CAL_ACCEPTED and tp / i >= target_precision:
            best = (s, tp / i, i)  # keep lowering the threshold while precision holds
    if best is None:
        return None
    digest = hashlib.sha256(json.dumps([list(map(float, scores)), list(map(int, labels)), list(clusters)]).encode()).hexdigest()
    return JudgeCalibration(threshold=best[0], target_precision=target_precision, achieved_precision=best[1],
                            n_items=len(rows), n_clusters=len(set(clusters)), n_accepted=best[2], items_sha256=digest)


@dataclass
class JudgeDecision:
    status: JudgeStatus
    chosen: int | None = None  # index into the VERIFIED candidates
    scores: list[float] = field(default_factory=list)


def judge_decide(scores: Sequence[float], calibration: JudgeCalibration | None, in_domain: bool) -> JudgeDecision:
    """Rank VERIFIED candidates by judge score; abstain when out of domain or uncalibrated; veto below threshold."""
    if not in_domain:
        return JudgeDecision(JudgeStatus.ABSTAIN_OUT_OF_DOMAIN)
    if calibration is None:
        return JudgeDecision(JudgeStatus.ABSTAIN_UNCALIBRATED)
    scores = [float(s) for s in scores]
    best = max(range(len(scores)), key=lambda k: (scores[k], -k))
    if scores[best] < calibration.threshold:
        return JudgeDecision(JudgeStatus.VETO, None, scores)
    return JudgeDecision(JudgeStatus.RANKED, best, scores)


# --------------------------------------------------------------------------------------------------- backends


#: Methods a backend must provide. Everything with a side effect goes through these; real implementations live
#: in ``junior_companion_backends.RealBackend`` (mocks in the tests). Signatures:
#:   free_mib() -> int | None                        lease_acquire(holder: Mapping) -> bool      lease_release() -> None
#:   ollama_resident() -> list[str]                  ollama_load(model) -> None                  ollama_unload(model) -> None
#:   generate(model, task) -> list[str]              gwaya_verify(task, code) -> "VERIFIED" | "AUDITED" | "FAILED" | ...
#:   judge_load() -> None                            judge_unload() -> None          judge_score(prompt, code, domain) -> float
#:   route(prompt) -> registry domain (e.g. "quantum")                                           frontier_solve(task, reason) -> Any
BACKEND_METHODS: tuple[str, ...] = (
    "free_mib", "lease_acquire", "lease_release", "ollama_resident", "ollama_load", "ollama_unload", "generate",
    "gwaya_verify", "judge_load", "judge_unload", "judge_score", "route", "frontier_solve",
)


class FloorBreached(RuntimeError):
    pass


@dataclass
class TaskOutcome:
    task_id: str
    handled_by: str  # "junior" | "frontier"
    reason: str
    code: str | None = None
    gwaya: list[str] = field(default_factory=list)
    judge: str | None = None
    frontier: Any = None


@dataclass
class JuniorCompanionT4:
    backend: Any  # provides BACKEND_METHODS
    #: Owner decision of 2026-12-23: qwen3.5:9b is the junior's default generator/verifier (GWAYA v3b PASS 8/107 = 7.5 %
    #: under the 10 % guard, fully on the T4, ~25 tok/s, think false). qwen2.5-coder:7b stays the scientific reference.
    generator: str = "qwen3.5:9b"
    judge_name: str = "judge:jepax2-dpo-v4-quantum+bio"
    judge_domains: frozenset[str] = frozenset({"quantum", "bio"})
    #: single-domain calibration (kept for the single-judge case); ``calibrations`` (per domain) takes precedence
    calibration: JudgeCalibration | None = None
    calibrations: Mapping[str, JudgeCalibration | None] | None = None
    #: Owner decision of 2026-12-23 ("oui autorise GWAYA seul hors domaine"): deliver a GWAYA-VERIFIED answer when the
    #: judge abstains *because the task is outside its MET domain* (arm-S behaviour). True by default since that decision;
    #: False = escalate. An uncalibrated in-domain judge always escalates; a GWAYA reject always escalates.
    accept_when_judge_out_of_domain: bool = True
    #: Owner decision of 2026-12-23 ("accepte GWAYA seul pour le bio"): in these domains, when the in-domain judge is
    #: UNCALIBRATED, deliver the GWAYA-VERIFIED answer instead of escalating. A calibrated judge still ranks/vetoes; a GWAYA
    #: reject or an unavailable judge still escalates.
    accept_gwaya_alone_when_uncalibrated: frozenset[str] = frozenset({"bio"})
    floor_mib: int = FLOOR_MIB
    log: list[dict[str, Any]] = field(default_factory=list)
    _ours: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        missing = [m for m in BACKEND_METHODS if not callable(getattr(self.backend, m, None))]
        if missing:
            raise TypeError(f"backend lacks {missing}")
        if self.generator not in FOOTPRINTS or self.judge_name not in FOOTPRINTS:
            raise KeyError("generator and judge need a FOOTPRINTS entry (no footprint, no admission)")

    def calibration_for(self, domain: str) -> JudgeCalibration | None:
        if domain not in self.judge_domains:
            return None
        if self.calibrations is not None:
            return self.calibrations.get(domain)
        return self.calibration

    # ------------------------------------------------------------------ guarded GPU steps

    def _free(self, event: str) -> int | None:
        free = self.backend.free_mib()
        self.log.append({"event": event, "free_mib": free, "resident_ours": sorted(self._ours)})
        return free

    def _check_floor(self, event: str) -> None:
        free = self._free(event)
        if free is None or free < self.floor_mib:
            self._unload_all(f"floor:{event}")
            raise FloorBreached(f"{event}: free VRAM {free} MiB < {self.floor_mib} MiB floor")

    def _load(self, name: str) -> None:
        foreign = [m for m in self.backend.ollama_resident() if m not in self._ours]
        if foreign:
            raise FloorBreached(f"foreign model(s) resident, not evicting: {foreign}")
        if self._ours:
            raise FloorBreached(f"one GPU model at a time: {sorted(self._ours)} still resident")
        ok, why = admit(self._free(f"admit:{name}"), FOOTPRINTS[name], self.floor_mib)
        if not ok:
            raise FloorBreached(f"admission refused for {name}: {why}")
        self._ours.add(name)
        if name == self.judge_name:
            self.backend.judge_load()
        else:
            self.backend.ollama_load(name)
        self._check_floor(f"loaded:{name}")

    def _unload(self, name: str) -> None:
        if name not in self._ours:
            return
        if name == self.judge_name:
            self.backend.judge_unload()
        else:
            self.backend.ollama_unload(name)
        self._ours.discard(name)
        self._free(f"unloaded:{name}")

    def _unload_all(self, why: str) -> None:
        for name in sorted(self._ours):
            self._unload(name)
        self.log.append({"event": "unload_all", "why": why})

    # ------------------------------------------------------------------ batch

    def run_batch(self, tasks: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Serve one batch; every task ends either with a junior answer or with a frontier escalation."""
        verified: dict[str, list[str]] = {}
        gwaya: dict[str, list[str]] = {}
        outcomes: dict[str, TaskOutcome] = {}
        judge_scores: dict[str, list[float]] = {}
        gpu_error: str | None = None
        judge_error: str | None = None
        leased = self.backend.lease_acquire({"who": "junior_companion_t4", "tasks": len(tasks)})
        try:
            if not leased:
                gpu_error = "lease_unavailable"
            else:
                try:  # phase G: generate the whole batch, verify on CPU
                    self._load(self.generator)
                    for task in tasks:
                        cands = self.backend.generate(self.generator, task)
                        self._check_floor(f"generated:{task['task_id']}")
                        verdicts = [self.backend.gwaya_verify(task, c) for c in cands]
                        gwaya[task["task_id"]] = verdicts
                        verified[task["task_id"]] = [c for c, v in zip(cands, verdicts) if v == "VERIFIED"]
                except FloorBreached as exc:
                    gpu_error = f"phase_G: {exc}"
                except Exception as exc:  # backend failure (e.g. Ollama crash): fail closed, tasks escalate
                    gpu_error = f"phase_G: backend error {type(exc).__name__}: {exc}"
                finally:
                    self._unload(self.generator)

                needs_judge = [t for t in tasks if verified.get(t["task_id"])
                               and self.calibration_for(self.backend.route(t["prompt"])) is not None]
                if needs_judge and gpu_error is None:
                    try:  # phase J: one judge load for all eligible tasks
                        self._load(self.judge_name)
                        for task in needs_judge:
                            dom = self.backend.route(task["prompt"])
                            judge_scores[task["task_id"]] = [
                                float(self.backend.judge_score(task["prompt"], c, dom)) for c in verified[task["task_id"]]]
                            self._check_floor(f"judged:{task['task_id']}")
                    except FloorBreached as exc:
                        judge_error = f"phase_J: {exc}"
                    except Exception as exc:  # judge process failure: fail closed, judged tasks escalate
                        judge_error = f"phase_J: backend error {type(exc).__name__}: {exc}"
                    finally:
                        self._unload(self.judge_name)
        finally:
            self._unload_all("end_of_batch")
            if leased:
                self.backend.lease_release()

        for task in tasks:
            tid = task["task_id"]
            outcomes[tid] = self._decide(task, verified.get(tid), gwaya.get(tid, []), judge_scores.get(tid),
                                         gpu_error, judge_error)
        handled = sum(o.handled_by == "junior" for o in outcomes.values())
        return {
            "schema": SCHEMA,
            "n_tasks": len(tasks),
            "n_junior": handled,
            "junior_share": handled / len(tasks) if tasks else 0.0,
            "gpu_error": gpu_error,
            "judge_error": judge_error,
            "outcomes": [outcomes[t["task_id"]] for t in tasks],
            "min_free_mib_seen": min((e["free_mib"] for e in self.log if e.get("free_mib") is not None), default=None),
        }

    def _escalate(self, task: Mapping[str, Any], reason: str, gwaya: list[str], judge: str | None) -> TaskOutcome:
        return TaskOutcome(task["task_id"], "frontier", reason, gwaya=gwaya, judge=judge,
                           frontier=self.backend.frontier_solve(task, reason))

    def _decide(self, task: Mapping[str, Any], verified: list[str] | None, gwaya: list[str],
                scores: list[float] | None, gpu_error: str | None, judge_error: str | None) -> TaskOutcome:
        if verified is None:
            return self._escalate(task, f"junior_unavailable: {gpu_error}", gwaya, None)
        if not verified:
            return self._escalate(task, "gwaya_rejected", gwaya, None)  # the judge never sees rejected code
        domain = self.backend.route(task["prompt"])
        in_domain = domain in self.judge_domains
        calibration = self.calibration_for(domain)
        if in_domain and calibration is not None and scores is None:
            return self._escalate(task, f"judge_unavailable: {judge_error}", gwaya, JudgeStatus.ABSTAIN_UNAVAILABLE.value)
        decision = judge_decide(scores or [0.0] * len(verified), calibration, in_domain)
        if decision.status is JudgeStatus.RANKED:
            return TaskOutcome(task["task_id"], "junior", "gwaya_verified+judge_ranked", verified[decision.chosen],
                               gwaya, decision.status.value)
        if decision.status is JudgeStatus.ABSTAIN_UNCALIBRATED and domain in self.accept_gwaya_alone_when_uncalibrated:
            return TaskOutcome(task["task_id"], "junior", "gwaya_verified (judge uncalibrated, owner: GWAYA alone)", verified[0],
                               gwaya, decision.status.value)
        if decision.status is JudgeStatus.ABSTAIN_OUT_OF_DOMAIN and self.accept_when_judge_out_of_domain:
            return TaskOutcome(task["task_id"], "junior", "gwaya_verified (judge out of domain)", verified[0],
                               gwaya, decision.status.value)
        return self._escalate(task, f"judge_{decision.status.value.lower()}", gwaya, decision.status.value)
