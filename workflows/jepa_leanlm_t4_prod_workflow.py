# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Antigravity Dynamic Multi-Agent Workflow (`run_workflow`): JEPA-LeanLM Daytime T4 Production Readiness.

Orchestrates 4 structured phases using `phase`, `agent`, `parallel`, and `log`:
  Phase 1 — Telemetry & 9-Gate Goal Discovery
  Phase 2 — Parallel Independent Audits (Formal/Security, Statistical Rigor, Live T4 Serving Ops)
  Phase 3 — Monograph v6.0.0 & Zenodo Verification Check
  Phase 4 — Final Production GO / NO-GO Release Decision
"""

WORKTREE = "/mnt/disks/disk-socrateai-local-1/hivemind_work/wt-jepa-run7"
GOAL_STATUS = f"{WORKTREE}/artifacts/experiments/JEPA_LEANLM_PROD_GOAL_STATUS.json"

phase("1. Telemetry & 9-Gate Production Goal Discovery")
snapshot = await agent(
    (
        "Inspect JEPA-LeanLM daytime T4 training & production gate status. "
        f"Run `python3 {WORKTREE}/scripts/jepa_leanlm_daytime_prod_loop.py --eval-only` and check `nvidia-smi`. "
        "Return a structured summary of which of the 9 gates (G1..G9) currently PASS vs FAIL, free T4 VRAM MiB, "
        "and which receipts exist on Disk 2."
    ),
    schema={
        "type": "object",
        "properties": {
            "gates_passed": {"type": "integer"},
            "gates_total": {"type": "integer"},
            "free_vram_mib": {"type": "number"},
            "open_gates": {"type": "array", "items": {"type": "string"}},
            "summary": {"type": "string"},
        },
        "required": ["gates_passed", "gates_total", "free_vram_mib", "open_gates", "summary"],
    },
    role="Goal Telemetry Auditor",
)
log(f"Gates: {snapshot['gates_passed']}/{snapshot['gates_total']} | Free VRAM: {snapshot['free_vram_mib']} MiB")
log(f"Open gates: {snapshot['open_gates']}")

phase("2. Parallel Quality, Formal Verification & Live Serving Audits")
audit_tracks = [
    (
        "Formal & Security Auditor",
        (
            f"In {WORKTREE}: (1) compile `lean lean4/JepaLeanMMLeCunSpec.lean` verifying 25/25 theorems with 0 sorry; "
            "(2) run `pytest -q tests/test_jepa_leanlm_run7.py tests/test_jepa_leanlm_run8.py tests/test_jepa_leanlm_daytime_prod_loop.py`; "
            "(3) run `PRSecurityScanner` and verify zero private-repo or secret tokens across all new scripts, receipts, and tex files. "
            "Report pass/fail and any blockers."
        ),
    ),
    (
        "Scientific Rigor & Receipt Reviewer",
        (
            f"Inspect all completed JSON receipts under {WORKTREE}/artifacts/experiments/ and "
            "/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/ (Run 7, Run 8, MiniF2F/ProofNet RL, Core32 Kernel, v2 vs v1). "
            "Verify exact scaling 1.54B -> 3.09B -> 7.62B NF4, paired 95% CIs, zero prose drift (`||BAV0^T|| < 1e-5`), "
            "and note any honest negative findings that must be reported in Monograph v6.0.0."
        ),
    ),
    (
        "T4 Production Serving & Ops Auditor",
        (
            "Verify production JEPA-LeanLM serving readiness on socreateai-agora-hermes-node1 without restarting services: "
            "(1) curl `http://127.0.0.1:8094/v2/health`, `http://127.0.0.1:8096/health`, and shield `:8790`; "
            "(2) verify `:8096` CPU embedder uses strictly 0 MiB GPU VRAM; "
            "(3) confirm `nvidia-smi` free VRAM >= 4,300 MiB and `/opt/hivemind/t4/` is untouched; "
            "(4) check Ollama tags (`jepa-leanlm:v2`, `jepa-leanlm:v3-canary` if promoted)."
        ),
    ),
]

audit_results = await parallel(
    audit_tracks,
    lambda item: agent(
        item[1],
        schema={
            "type": "object",
            "properties": {
                "passed": {"type": "boolean"},
                "findings": {"type": "array", "items": {"type": "string"}},
                "blockers": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["passed", "findings", "blockers"],
        },
        role=item[0],
    ),
)
for (role_name, _), res in zip(audit_tracks, audit_results):
    log(f"[{role_name}] passed={res['passed']} blockers={len(res['blockers'])}")

phase("3. Final Production GO / NO-GO Synthesis")
decision = await agent(
    (
        "Synthesize the daytime production readiness status for JEPA-LeanLM v3 from these verified reports:\n"
        f"- Goal snapshot: {snapshot}\n"
        f"- Audit reports: {audit_results}\n"
        "Output a concise GO / HOLD_FOR_OPEN_GATES verdict and exact prioritized next action list."
    ),
    schema={
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": ["GO_PRODUCTION", "HOLD_FOR_OPEN_GATES"]},
            "next_actions": {"type": "array", "items": {"type": "string"}},
            "executive_summary": {"type": "string"},
        },
        "required": ["verdict", "next_actions", "executive_summary"],
    },
    role="Production Release Gatekeeper",
)
log(f"FINAL VERDICT: {decision['verdict']}")
for act in decision["next_actions"]:
    log(f"  - {act}")
decision
