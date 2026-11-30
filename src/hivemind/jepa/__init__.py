# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""HiveMind JEPA-LLM: JEPA-style auxiliary objectives for language-model training (opt-in, not wired by default).

- `spec`: versioned, hashable configuration (`JepaSpec`) for signed, replayable workunits.
- `stp`: Semantic Tube Prediction (arXiv 2602.22617), single pass, no paired views; document-aware and deterministic.
- `pairs`: LLM-JEPA on paired views (arXiv 2509.14252), with the anti-collapse defaults measured in HiveMind PR #907.
- `hf`: one-pass next-token + STP loss for Hugging Face / PEFT causal LMs.

Design and pre-registered experiment plan: docs/HIVEMIND_JEPA_LLM_PROPOSAL.md.
"""

from hivemind.jepa.jepa_leanlm_server import (
    IndexedLean4Theorem,
    JepaLeanLMEngine,
    create_jepa_leanlm_fastapi_app,
    harvest_user_and_frontier_lean4_index,
)
from hivemind.jepa.latent_jepa_wsp_critic import (
    FrozenLatentJepaPredictor,
    JepaWspCriticConfig,
    QueenPheromoneDirective,
    evaluate_jepa_wsp_operculation,
    fit_frozen_jepa_predictor_closed_form,
    verify_jepa_wsp_receipt_provenance,
)
from hivemind.jepa.lean4_corpus_jepa_pipeline import (
    ByteLevelLean4CausalLM,
    Lean4CorpusSpec,
    build_disk2_lean4_jepa_corpus,
    run_lean4_jepa_t4_experiment,
    verify_lean4_jepa_t4_receipt,
)
from hivemind.jepa.lean4_jepa_inference_benchmark import (
    run_lean4_jepa_comprehensive_inference_benchmark,
    verify_lean4_jepa_inference_benchmark_receipt,
)
from hivemind.jepa.lean4_kernel_cache_optimizer import (
    Disk2EnvironmentConfig,
    SplitLean4Snippet,
    audit_comparator_and_nanoda_safety,
    configure_disk2_cache_offload,
    prepare_symlinked_olean_chunk_overlay,
    split_lean4_header_and_body,
    stage_content_addressed_ltar_cache_entry,
    summarize_disk2_lean4_kernel_tools,
)
from hivemind.jepa.spec import SPEC_VERSION, JepaSpec, apply_aux, step_uniform

__all__ = [
    "ByteLevelLean4CausalLM",
    "Disk2EnvironmentConfig",
    "FrozenLatentJepaPredictor",
    "IndexedLean4Theorem",
    "JepaLeanLMEngine",
    "JepaSpec",
    "JepaWspCriticConfig",
    "Lean4CorpusSpec",
    "QueenPheromoneDirective",
    "SPEC_VERSION",
    "SplitLean4Snippet",
    "apply_aux",
    "audit_comparator_and_nanoda_safety",
    "build_disk2_lean4_jepa_corpus",
    "configure_disk2_cache_offload",
    "create_jepa_leanlm_fastapi_app",
    "evaluate_jepa_wsp_operculation",
    "fit_frozen_jepa_predictor_closed_form",
    "harvest_user_and_frontier_lean4_index",
    "prepare_symlinked_olean_chunk_overlay",
    "run_lean4_jepa_comprehensive_inference_benchmark",
    "run_lean4_jepa_t4_experiment",
    "split_lean4_header_and_body",
    "stage_content_addressed_ltar_cache_entry",
    "step_uniform",
    "summarize_disk2_lean4_kernel_tools",
    "verify_jepa_wsp_receipt_provenance",
    "verify_lean4_jepa_inference_benchmark_receipt",
    "verify_lean4_jepa_t4_receipt",
]
