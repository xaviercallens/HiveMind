# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Dynamic Multi-Agent End-of-Year Workflow (`run_workflow`): CHALLENGE-X1..X4."""

import json
from pathlib import Path

GOALS_PATH = Path("artifacts/experiments/CHALLENGE_X_EOY_2026_GOALS.json")
_goals = json.loads(GOALS_PATH.read_text(encoding="utf-8"))
_cfg = args if isinstance(globals().get("args"), dict) else {}

MODE = _cfg.get("mode", "daily_cpu_audit")
UNLOCK_T4 = bool(_cfg.get("unlock_t4", False))
WINDOW_ID = _cfg.get("window_id", "W1")

log(f"CHALLENGE-X EOY Workflow starting | window={WINDOW_ID} | mode={MODE} | unlock_t4={UNLOCK_T4}")

phase("Preflight: Read-Only GPU Embargo & Daily CPU Loop Audit")
preflight = await agent(
    (
        "Run `CUDA_VISIBLE_DEVICES='' python3 scripts/run_challenge_x_daily_loop.py` inside HiveMind "
        "and report GPU embargo state, Lean 4 theorem count, Reachy Mini 12-episode safety, and "
        "Crash Elastoplastic Oracle status without allocating any Tesla T4 VRAM."
    ),
    schema={
        "type": "object",
        "properties": {
            "t4_ready_for_small_case": {"type": "boolean"},
            "lean_theorem_count": {"type": "integer"},
            "reachy_all_safe": {"type": "boolean"},
            "crash_all_verified": {"type": "boolean"},
        },
        "required": [
            "t4_ready_for_small_case",
            "lean_theorem_count",
            "reachy_all_safe",
            "crash_all_verified",
        ],
    },
    role="Challenge-X Daily Preflight Auditor",
)

phase(f"Parallel Challenge Advancement (Window {WINDOW_ID})")
challenge_tracks = [
    (
        "CHALLENGE-X1 Formalizer",
        (
            "Verify Lean 4 proofs (`lake env lean JepaLeanMMLeCunSpec.lean`, 0 sorry) and advance the "
            "next open Grassmannian capacity bound beyond N=24 specialists in ker(V_0)."
        ),
    ),
    (
        "CHALLENGE-X2 ReachyMini Integrator",
        (
            "Validate `src/hivemind/jepa/reachy_mini_jepa.py` against DOP853 twin / MuJoCo `reachy-mini-daemon --sim` "
            "and export verified LeRobotDataset episodes with zero silent clamping."
        ),
    ),
    (
        "CHALLENGE-X3 Crash Physics Auditor",
        (
            "Verify `src/hivemind/jepa/crash_elastoplastic_oracle.py` invariants (momentum, Clausius-Duhem >= 0, "
            "energy balance) and prepare Armadillo-compatible mesh interface for Mistral Crash Dynamics 1.5B."
        ),
    ),
    (
        "CHALLENGE-X4 Federated GPU Coordinator",
        (
            f"Check RTX 2070 (<= 6144 MiB) & T4 (unlock_t4={UNLOCK_T4}) small-case P_0 + pre-norm SIGReg validation "
            "gates via `scripts/validate_challenge_x_t4_and_rtx2070_small_case.py`."
        ),
    ),
]

track_results = await parallel(
    challenge_tracks,
    lambda item: agent(
        item[1],
        schema={
            "type": "object",
            "properties": {
                "track": {"type": "string"},
                "status": {"type": "string"},
                "tests_passed": {"type": "boolean"},
                "next_milestone_id": {"type": "string"},
            },
            "required": ["track", "status", "tests_passed", "next_milestone_id"],
        },
        role=item[0],
    ),
)

log(f"Track results ({len(track_results)} completed): {json.dumps(track_results)}")
{
    "window_id": WINDOW_ID,
    "mode": MODE,
    "preflight": preflight,
    "tracks": track_results,
    "goals_schema": _goals["schema"],
}
