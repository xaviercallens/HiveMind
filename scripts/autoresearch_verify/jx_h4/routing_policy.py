# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Single mutable policy file for AutoResearch-Verify campaign JX-H4 (CPU routing head).

Edit ONLY ``CANDIDATE_CONFIG`` below during a Stage-A screening loop (one atomic
hypothesis per commit, capped at 12 trials on dev_slice_1).
"""

from __future__ import annotations

from hivemind.jepa.autoresearch_verify import CompactRoutingHeadConfig

CANDIDATE_CONFIG = CompactRoutingHeadConfig(
    word_weight=1.0,
    char_ngram_weight=0.65,
    char_ngram_min=3,
    char_ngram_max=4,
    keyword_prior_boost=0.55,
    ridge_l2=0.85,
    temperature=0.22,
    ood_min_prob=0.24,
    ood_min_margin=0.05,
    use_keyword_hybrid=True,
)
