# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Single mutable policy file for AutoResearch-Verify campaign GW-H1 + GW-H2.

Edit ONLY ``CANDIDATE_POLICY`` below during Stage-A screening (one atomic change
per commit, max 10 trials). Never modify ``third_party/gwaya/ast_audit.py``.
"""

from __future__ import annotations

from hivemind.jepa.autoresearch_verify import GwayaEscalationPolicy

# Initial candidate grounded in real E16 T4 receipts:
# - Cuts round-1..3 repair loops on 1.5b (0/54 wins in E16) and 7b (0/25 wins) to 0
# - Keeps 1 repair round on 3b (1/36 wins in E16)
# - Reallocates compute on 1.5b from wasted repairs to k=4 diverse samples with AST pre-filter
# - Keeps math input injection OFF (Part I arXiv:2610.23036 math-vs-code guard)
CANDIDATE_POLICY = GwayaEscalationPolicy(
    policy_name="gw_h1_h2_cut_wasted_repairs_v1",
    k_initial_samples_15b=4,
    k_initial_samples_3b=3,
    k_initial_samples_7b=2,
    max_repair_rounds_15b=0,
    max_repair_rounds_3b=1,
    max_repair_rounds_7b=0,
    ast_prefilter_before_exec=True,
    escalate_on_ast_fail=True,
    escalate_on_visible_fail=True,
    uncertainty_escalation_threshold=0.35,
    allow_math_input_injection=False,
    timeout_penalty_seconds=15.0,
    max_false_verified_rate_15b=0.075,
    max_false_verified_rate_3b=0.075,
    max_false_verified_rate_7b=0.055,
)
