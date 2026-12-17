# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""HiveMind JEPA-LLM: JEPA-style auxiliary objectives for language-model training (opt-in, not wired by default).

- `spec`: versioned, hashable configuration (`JepaSpec`) for signed, replayable workunits.
- `stp`: Semantic Tube Prediction (arXiv 2602.22617), single pass, no paired views; document-aware and deterministic.
- `pairs`: LLM-JEPA on paired views (arXiv 2509.14252), with the anti-collapse defaults measured in HiveMind PR #907.
- `hf`: one-pass next-token + STP loss for Hugging Face / PEFT causal LMs.
- `jepa_leanlm_lite`: torch-free pure-NumPy runtime for slim CPU deployments (e.g. Cloud Run OpenRouter).

Design and pre-registered experiment plan: docs/HIVEMIND_JEPA_LLM_PROPOSAL.md.
"""

from __future__ import annotations

import importlib
from typing import Any

# Lazy export table (PEP 562): avoids eagerly importing PyTorch when lightweight CPU services
# (such as the 1 GiB Cloud Run `hivemind-openrouter` gateway) import torch-free submodules
# like `hivemind.jepa.jepa_leanlm_lite` or `hivemind.jepa.lean4_kernel_cache_optimizer`.
_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # jepa_x_project_scanner (torch-free)
    "DEFAULT_PUBLIC_LOCAL_PROJECTS": ("hivemind.jepa.jepa_x_project_scanner", "DEFAULT_PUBLIC_LOCAL_PROJECTS"),
    "JepaXProjectScanReport": ("hivemind.jepa.jepa_x_project_scanner", "JepaXProjectScanReport"),
    "scan_local_project_with_jepa_x": ("hivemind.jepa.jepa_x_project_scanner", "scan_local_project_with_jepa_x"),
    "scan_workspace_projects_with_jepa_x": ("hivemind.jepa.jepa_x_project_scanner", "scan_workspace_projects_with_jepa_x"),
    # gwaya_jepa_x2_bridge (torch-free)
    "GWAYA_MODEL_TIERS": ("hivemind.jepa.gwaya_jepa_x2_bridge", "GWAYA_MODEL_TIERS"),
    "GwayaJepaX2Plan": ("hivemind.jepa.gwaya_jepa_x2_bridge", "GwayaJepaX2Plan"),
    "GwayaModelTierSpec": ("hivemind.jepa.gwaya_jepa_x2_bridge", "GwayaModelTierSpec"),
    "GwayaStage0Verdict": ("hivemind.jepa.gwaya_jepa_x2_bridge", "GwayaStage0Verdict"),
    "build_gwaya_dpo_preference_pair": ("hivemind.jepa.gwaya_jepa_x2_bridge", "build_gwaya_dpo_preference_pair"),
    "compute_laya_calibrated_score": ("hivemind.jepa.gwaya_jepa_x2_bridge", "compute_laya_calibrated_score"),
    "evaluate_gwaya_stage0_gate": ("hivemind.jepa.gwaya_jepa_x2_bridge", "evaluate_gwaya_stage0_gate"),
    "select_gwaya_jepa_x2_plan": ("hivemind.jepa.gwaya_jepa_x2_bridge", "select_gwaya_jepa_x2_plan"),
    "summarize_gwaya_jepa_x2_models": ("hivemind.jepa.gwaya_jepa_x2_bridge", "summarize_gwaya_jepa_x2_models"),
    # jepa_x_specialist_router (torch-free)
    "JEPA_X_SPECIALIST_REGISTRY": ("hivemind.jepa.jepa_x_specialist_router", "JEPA_X_SPECIALIST_REGISTRY"),
    "JepaXSpecialistSpec": ("hivemind.jepa.jepa_x_specialist_router", "JepaXSpecialistSpec"),
    "RoutingDecision": ("hivemind.jepa.jepa_x_specialist_router", "RoutingDecision"),
    "route_jepa_x_prompt": ("hivemind.jepa.jepa_x_specialist_router", "route_jepa_x_prompt"),
    "summarize_registry_scorecard": ("hivemind.jepa.jepa_x_specialist_router", "summarize_registry_scorecard"),
    # jepa_leanlm_integration
    "ALVEOLE_TO_JEPA_DOMAIN_FILTER": ("hivemind.jepa.jepa_leanlm_integration", "ALVEOLE_TO_JEPA_DOMAIN_FILTER"),
    "ALVEOLE_TO_OPENROUTER_TIER": ("hivemind.jepa.jepa_leanlm_integration", "ALVEOLE_TO_OPENROUTER_TIER"),
    "JEPA_LEANLM_INTEGRATION_SCHEMA": ("hivemind.jepa.jepa_leanlm_integration", "JEPA_LEANLM_INTEGRATION_SCHEMA"),
    "JepaAlveoleIntegrationRouter": ("hivemind.jepa.jepa_leanlm_integration", "JepaAlveoleIntegrationRouter"),
    "JepaLeanLMClient": ("hivemind.jepa.jepa_leanlm_integration", "JepaLeanLMClient"),
    "JepaLeanLMClientConfig": ("hivemind.jepa.jepa_leanlm_integration", "JepaLeanLMClientConfig"),
    "JepaTierRoutingDecision": ("hivemind.jepa.jepa_leanlm_integration", "JepaTierRoutingDecision"),
    "evaluate_jepa_leanlm_governor_promotion": (
        "hivemind.jepa.jepa_leanlm_integration",
        "evaluate_jepa_leanlm_governor_promotion",
    ),
    "jepa_leanlm_bee_descriptor": ("hivemind.jepa.jepa_leanlm_integration", "jepa_leanlm_bee_descriptor"),
    "load_builtin_hivemind_lean4_theorems": (
        "hivemind.jepa.jepa_leanlm_integration",
        "load_builtin_hivemind_lean4_theorems",
    ),
    "validate_loopback_http_url": ("hivemind.jepa.jepa_leanlm_integration", "validate_loopback_http_url"),
    "verify_jepa_leanlm_integration_receipt": (
        "hivemind.jepa.jepa_leanlm_integration",
        "verify_jepa_leanlm_integration_receipt",
    ),
    # jepa_leanlm_lite (torch-free)
    "LiteIndexedLean4Theorem": ("hivemind.jepa.jepa_leanlm_lite", "LiteIndexedLean4Theorem"),
    "LiteJepaLeanLMEngine": ("hivemind.jepa.jepa_leanlm_lite", "LiteJepaLeanLMEngine"),
    "LiteJepaSemanticRouter": ("hivemind.jepa.jepa_leanlm_lite", "LiteJepaSemanticRouter"),
    "LiteJepaTierRoutingDecision": ("hivemind.jepa.jepa_leanlm_lite", "LiteJepaTierRoutingDecision"),
    "LiteSemanticRoutingReceipt": ("hivemind.jepa.jepa_leanlm_lite", "LiteSemanticRoutingReceipt"),
    "jepa_leanlm_bee_descriptor_lite": ("hivemind.jepa.jepa_leanlm_lite", "jepa_leanlm_bee_descriptor_lite"),
    "load_builtin_hivemind_lean4_theorems_lite": (
        "hivemind.jepa.jepa_leanlm_lite",
        "load_builtin_hivemind_lean4_theorems_lite",
    ),
    "verify_lite_routing_receipt": ("hivemind.jepa.jepa_leanlm_lite", "verify_lite_routing_receipt"),
    # jepa_leanlm_server
    "IndexedLean4Theorem": ("hivemind.jepa.jepa_leanlm_server", "IndexedLean4Theorem"),
    "JepaLeanLMEngine": ("hivemind.jepa.jepa_leanlm_server", "JepaLeanLMEngine"),
    "create_jepa_leanlm_fastapi_app": ("hivemind.jepa.jepa_leanlm_server", "create_jepa_leanlm_fastapi_app"),
    "harvest_user_and_frontier_lean4_index": (
        "hivemind.jepa.jepa_leanlm_server",
        "harvest_user_and_frontier_lean4_index",
    ),
    # latent_jepa_wsp_critic
    "FrozenLatentJepaPredictor": ("hivemind.jepa.latent_jepa_wsp_critic", "FrozenLatentJepaPredictor"),
    "JepaWspCriticConfig": ("hivemind.jepa.latent_jepa_wsp_critic", "JepaWspCriticConfig"),
    "QueenPheromoneDirective": ("hivemind.jepa.latent_jepa_wsp_critic", "QueenPheromoneDirective"),
    "evaluate_jepa_wsp_operculation": ("hivemind.jepa.latent_jepa_wsp_critic", "evaluate_jepa_wsp_operculation"),
    "fit_frozen_jepa_predictor_closed_form": (
        "hivemind.jepa.latent_jepa_wsp_critic",
        "fit_frozen_jepa_predictor_closed_form",
    ),
    "verify_jepa_wsp_receipt_provenance": (
        "hivemind.jepa.latent_jepa_wsp_critic",
        "verify_jepa_wsp_receipt_provenance",
    ),
    # lean4_corpus_jepa_pipeline
    "ByteLevelLean4CausalLM": ("hivemind.jepa.lean4_corpus_jepa_pipeline", "ByteLevelLean4CausalLM"),
    "Lean4CorpusSpec": ("hivemind.jepa.lean4_corpus_jepa_pipeline", "Lean4CorpusSpec"),
    "build_disk2_lean4_jepa_corpus": ("hivemind.jepa.lean4_corpus_jepa_pipeline", "build_disk2_lean4_jepa_corpus"),
    "run_lean4_jepa_t4_experiment": ("hivemind.jepa.lean4_corpus_jepa_pipeline", "run_lean4_jepa_t4_experiment"),
    "verify_lean4_jepa_t4_receipt": ("hivemind.jepa.lean4_corpus_jepa_pipeline", "verify_lean4_jepa_t4_receipt"),
    # lean4_jepa_inference_benchmark
    "run_lean4_jepa_comprehensive_inference_benchmark": (
        "hivemind.jepa.lean4_jepa_inference_benchmark",
        "run_lean4_jepa_comprehensive_inference_benchmark",
    ),
    "verify_lean4_jepa_inference_benchmark_receipt": (
        "hivemind.jepa.lean4_jepa_inference_benchmark",
        "verify_lean4_jepa_inference_benchmark_receipt",
    ),
    # lean4_kernel_cache_optimizer (torch-free)
    "Disk2EnvironmentConfig": ("hivemind.jepa.lean4_kernel_cache_optimizer", "Disk2EnvironmentConfig"),
    "SplitLean4Snippet": ("hivemind.jepa.lean4_kernel_cache_optimizer", "SplitLean4Snippet"),
    "audit_comparator_and_nanoda_safety": (
        "hivemind.jepa.lean4_kernel_cache_optimizer",
        "audit_comparator_and_nanoda_safety",
    ),
    "configure_disk2_cache_offload": ("hivemind.jepa.lean4_kernel_cache_optimizer", "configure_disk2_cache_offload"),
    "prepare_symlinked_olean_chunk_overlay": (
        "hivemind.jepa.lean4_kernel_cache_optimizer",
        "prepare_symlinked_olean_chunk_overlay",
    ),
    "split_lean4_header_and_body": ("hivemind.jepa.lean4_kernel_cache_optimizer", "split_lean4_header_and_body"),
    "stage_content_addressed_ltar_cache_entry": (
        "hivemind.jepa.lean4_kernel_cache_optimizer",
        "stage_content_addressed_ltar_cache_entry",
    ),
    "summarize_disk2_lean4_kernel_tools": (
        "hivemind.jepa.lean4_kernel_cache_optimizer",
        "summarize_disk2_lean4_kernel_tools",
    ),
    # nullspace_jepa_rescuer
    "NullspaceJepaRescueConfig": ("hivemind.jepa.nullspace_jepa_rescuer", "NullspaceJepaRescueConfig"),
    "measure_rankme_and_cosine_isotropy": (
        "hivemind.jepa.nullspace_jepa_rescuer",
        "measure_rankme_and_cosine_isotropy",
    ),
    # semantic_alveole_router
    "CompactPairedViewJepaRouter": ("hivemind.jepa.semantic_alveole_router", "CompactPairedViewJepaRouter"),
    "SemanticAlveoleRouterConfig": ("hivemind.jepa.semantic_alveole_router", "SemanticAlveoleRouterConfig"),
    "SemanticRoutingReceipt": ("hivemind.jepa.semantic_alveole_router", "SemanticRoutingReceipt"),
    "calibrate_router_temperature_from_prompts": (
        "hivemind.jepa.semantic_alveole_router",
        "calibrate_router_temperature_from_prompts",
    ),
    "fit_paired_view_jepa_router_from_prompts": (
        "hivemind.jepa.semantic_alveole_router",
        "fit_paired_view_jepa_router_from_prompts",
    ),
    "verify_routing_receipt_provenance": (
        "hivemind.jepa.semantic_alveole_router",
        "verify_routing_receipt_provenance",
    ),
    # certified_e8_jepa_pruning
    "BranchPruningAudit": ("hivemind.jepa.certified_e8_jepa_pruning", "BranchPruningAudit"),
    "CachedE8Rollout": ("hivemind.jepa.certified_e8_jepa_pruning", "CachedE8Rollout"),
    "CertifiedJepaBranchPruner": ("hivemind.jepa.certified_e8_jepa_pruning", "CertifiedJepaBranchPruner"),
    "CertifiedRolloutLookup": ("hivemind.jepa.certified_e8_jepa_pruning", "CertifiedRolloutLookup"),
    "E8GroupingAuditResult": ("hivemind.jepa.certified_e8_jepa_pruning", "E8GroupingAuditResult"),
    "E8TrajectoryCellCache": ("hivemind.jepa.certified_e8_jepa_pruning", "E8TrajectoryCellCache"),
    "ExactLawCheckResult": ("hivemind.jepa.certified_e8_jepa_pruning", "ExactLawCheckResult"),
    "ExactPhysicalLawPreFilter": ("hivemind.jepa.certified_e8_jepa_pruning", "ExactPhysicalLawPreFilter"),
    "SurrogateErrorCertificate": ("hivemind.jepa.certified_e8_jepa_pruning", "SurrogateErrorCertificate"),
    "audit_e8_trajectory_grouping": ("hivemind.jepa.certified_e8_jepa_pruning", "audit_e8_trajectory_grouping"),
    "certify_surrogate_error_on_compact_box": (
        "hivemind.jepa.certified_e8_jepa_pruning",
        "certify_surrogate_error_on_compact_box",
    ),
    "compute_linear_spectral_norm_upper": (
        "hivemind.jepa.certified_e8_jepa_pruning",
        "compute_linear_spectral_norm_upper",
    ),
    "compute_mlp_lipschitz_upper_bound": (
        "hivemind.jepa.certified_e8_jepa_pruning",
        "compute_mlp_lipschitz_upper_bound",
    ),
    "margin_enforced_jepa_energy_loss": (
        "hivemind.jepa.certified_e8_jepa_pruning",
        "margin_enforced_jepa_energy_loss",
    ),
    "propagate_mlp_intervals": ("hivemind.jepa.certified_e8_jepa_pruning", "propagate_mlp_intervals"),
    "run_harmonic_rational_pruning_benchmark": (
        "hivemind.jepa.certified_e8_jepa_pruning",
        "run_harmonic_rational_pruning_benchmark",
    ),
    # jepa_x2_router (torch-free)
    "JEPA_X2_MODELS_SCHEMA": ("hivemind.jepa.jepa_x2_router", "JEPA_X2_MODELS_SCHEMA"),
    "JEPA_X2_OLLAMA_TAG": ("hivemind.jepa.jepa_x2_router", "JEPA_X2_OLLAMA_TAG"),
    "JEPA_X2_PUBLIC_MODEL_ID": ("hivemind.jepa.jepa_x2_router", "JEPA_X2_PUBLIC_MODEL_ID"),
    "JEPA_X2_SCHEMA": ("hivemind.jepa.jepa_x2_router", "JEPA_X2_SCHEMA"),
    "JepaX2CertifiedRouter": ("hivemind.jepa.jepa_x2_router", "JepaX2CertifiedRouter"),
    "JepaX2E8CentroidBank": ("hivemind.jepa.jepa_x2_router", "JepaX2E8CentroidBank"),
    "JepaX2RoutingDecision": ("hivemind.jepa.jepa_x2_router", "JepaX2RoutingDecision"),
    "JepaX2TsvmMergeCertificate": ("hivemind.jepa.jepa_x2_router", "JepaX2TsvmMergeCertificate"),
    "build_jepa_x2_e8_centroid_bank": ("hivemind.jepa.jepa_x2_router", "build_jepa_x2_e8_centroid_bank"),
    "extract_jepa_x2_features": ("hivemind.jepa.jepa_x2_router", "extract_jepa_x2_features"),
    "get_default_jepa_x2_router": ("hivemind.jepa.jepa_x2_router", "get_default_jepa_x2_router"),
    "merge_jepa_x2_tsvm_nullspace": ("hivemind.jepa.jepa_x2_router", "merge_jepa_x2_tsvm_nullspace"),
    "route_jepa_x2_prompt": ("hivemind.jepa.jepa_x2_router", "route_jepa_x2_prompt"),
    "summarize_jepa_x2_models": ("hivemind.jepa.jepa_x2_router", "summarize_jepa_x2_models"),
    # spec (torch-free)
    "SPEC_VERSION": ("hivemind.jepa.spec", "SPEC_VERSION"),
    "JepaSpec": ("hivemind.jepa.spec", "JepaSpec"),
    "apply_aux": ("hivemind.jepa.spec", "apply_aux"),
    "step_uniform": ("hivemind.jepa.spec", "step_uniform"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    value = getattr(mod, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


__all__ = [
    "ALVEOLE_TO_JEPA_DOMAIN_FILTER",
    "ALVEOLE_TO_OPENROUTER_TIER",
    "JEPA_LEANLM_INTEGRATION_SCHEMA",
    "JEPA_X2_MODELS_SCHEMA",
    "JEPA_X2_OLLAMA_TAG",
    "JEPA_X2_PUBLIC_MODEL_ID",
    "JEPA_X2_SCHEMA",
    "SPEC_VERSION",
    "BranchPruningAudit",
    "ByteLevelLean4CausalLM",
    "CachedE8Rollout",
    "CertifiedJepaBranchPruner",
    "CertifiedRolloutLookup",
    "CompactPairedViewJepaRouter",
    "DEFAULT_PUBLIC_LOCAL_PROJECTS",
    "Disk2EnvironmentConfig",
    "E8GroupingAuditResult",
    "E8TrajectoryCellCache",
    "ExactLawCheckResult",
    "ExactPhysicalLawPreFilter",
    "FrozenLatentJepaPredictor",
    "GWAYA_MODEL_TIERS",
    "GwayaJepaX2Plan",
    "GwayaModelTierSpec",
    "GwayaStage0Verdict",
    "IndexedLean4Theorem",
    "JEPA_X_SPECIALIST_REGISTRY",
    "JepaAlveoleIntegrationRouter",
    "JepaLeanLMClient",
    "JepaLeanLMClientConfig",
    "JepaLeanLMEngine",
    "JepaSpec",
    "JepaTierRoutingDecision",
    "JepaWspCriticConfig",
    "JepaX2CertifiedRouter",
    "JepaX2E8CentroidBank",
    "JepaX2RoutingDecision",
    "JepaX2TsvmMergeCertificate",
    "JepaXProjectScanReport",
    "JepaXSpecialistSpec",
    "Lean4CorpusSpec",
    "LiteIndexedLean4Theorem",
    "LiteJepaLeanLMEngine",
    "LiteJepaSemanticRouter",
    "LiteJepaTierRoutingDecision",
    "LiteSemanticRoutingReceipt",
    "NullspaceJepaRescueConfig",
    "QueenPheromoneDirective",
    "RoutingDecision",
    "SemanticAlveoleRouterConfig",
    "SemanticRoutingReceipt",
    "SplitLean4Snippet",
    "SurrogateErrorCertificate",
    "apply_aux",
    "audit_comparator_and_nanoda_safety",
    "audit_e8_trajectory_grouping",
    "build_disk2_lean4_jepa_corpus",
    "build_jepa_x2_e8_centroid_bank",
    "calibrate_router_temperature_from_prompts",
    "certify_surrogate_error_on_compact_box",
    "compute_linear_spectral_norm_upper",
    "compute_mlp_lipschitz_upper_bound",
    "configure_disk2_cache_offload",
    "create_jepa_leanlm_fastapi_app",
    "evaluate_jepa_leanlm_governor_promotion",
    "evaluate_jepa_wsp_operculation",
    "extract_jepa_x2_features",
    "fit_frozen_jepa_predictor_closed_form",
    "fit_paired_view_jepa_router_from_prompts",
    "get_default_jepa_x2_router",
    "harvest_user_and_frontier_lean4_index",
    "jepa_leanlm_bee_descriptor",
    "jepa_leanlm_bee_descriptor_lite",
    "load_builtin_hivemind_lean4_theorems",
    "load_builtin_hivemind_lean4_theorems_lite",
    "margin_enforced_jepa_energy_loss",
    "measure_rankme_and_cosine_isotropy",
    "merge_jepa_x2_tsvm_nullspace",
    "prepare_symlinked_olean_chunk_overlay",
    "propagate_mlp_intervals",
    "route_jepa_x2_prompt",
    "route_jepa_x_prompt",
    "run_harmonic_rational_pruning_benchmark",
    "run_lean4_jepa_comprehensive_inference_benchmark",
    "run_lean4_jepa_t4_experiment",
    "scan_local_project_with_jepa_x",
    "scan_workspace_projects_with_jepa_x",
    "split_lean4_header_and_body",
    "stage_content_addressed_ltar_cache_entry",
    "step_uniform",
    "summarize_disk2_lean4_kernel_tools",
    "summarize_jepa_x2_models",
    "summarize_registry_scorecard",
    "validate_loopback_http_url",
    "verify_jepa_leanlm_integration_receipt",
    "verify_jepa_wsp_receipt_provenance",
    "verify_lean4_jepa_inference_benchmark_receipt",
    "verify_lean4_jepa_t4_receipt",
    "verify_lite_routing_receipt",
    "verify_routing_receipt_provenance",
]
