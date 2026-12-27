# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CPU-only (`0 MiB` GPU) executable prototype for JEPA-X^3/X^4 x GWAYA v3/v4:

1. **3-Layer Hybrid Sub-4GB Router (`HybridSub4GBRouter`)**:
   - Layer 1 (`0 MiB` GPU, `< 1 ms` CPU): `JepaX2CertifiedRouter` (`int8` E8 zero-misroute
     intervals) + static complexity & blast-radius estimator.
   - Layer 2 (JSON-strict micro-orchestrator policy): assigns sub-4GB open-weight models
     (`Qwen3-1.7B` tool/routing, `Qwen3-4B /think` default Ollama PR planner,
     `SmolLM3-3B` cross-family 64K-128K Diff-vs-Claim judge, `Phi-4-mini-flash-reasoning`
     strictly gated to `vLLM` English/math/formal routes with SambaY caveat;
     `DeepSeek-R1-Distill-Qwen-1.5B` retained only as historical negative baseline).
   - Layer 3 (Hardware VRAM Co-Residency Guard): verifies `resident_vram_mib <= usable_mib`
     for `t4_15gb_floor4300`, `rtx2070_8gb`, `laptop_4gb_strict`, and `mac_32gb_unified`.

2. **GWAYA v3 Claim Grounding & Non-Vacuous Oracle Gates**:
   - `evaluate_gwaya3_claim_grounding_gate`: deterministically checks backticked file paths,
     `N passed` test counts, 64-hex SHA-256 receipts, and declared symbol names in a PR body
     against actual changed files, test receipts, and diff AST symbols (targeting Loop 1's
     `19/99` false descriptions).
   - `evaluate_gwaya3_non_vacuous_oracle_gate`: fails closed (`VACUOUS_CONTROL`) when a
     new test or negative control already passes on the unpatched base or on a broken mutant
     (eliminating Loop 1's `LM-T01` failure mode).

3. **AST-Grounded Deep-Tree PR Decomposer (`decompose_pr_deep_tree_ast`)**:
   - Parses real Python AST (`ast.parse`) to extract existing functions, classes, and local
     import edges (`0 MiB` GPU).
   - Expands a bounded PUCT/Beam tree (`depth <= 3`, `beam <= 3`) of atomic sub-PR plans
     (`Contract -> Atomic Implementation -> Non-Vacuous Tests -> Grounded Docs`, each leaf
     capped at `<= 80 LOC`), hard-pruning any branch touching forbidden paths (`ROADMAP.md`,
     `.github/workflows/`, `third_party/`), exceeding `100 LOC`, or referencing unanchored files.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from hivemind.jepa.jepa_x2_router import JepaX2CertifiedRouter
from hivemind.jepa.jepa_x_specialist_router import JEPA_X_SPECIALIST_REGISTRY

DEEPTREE_GWAYA3_SCHEMA: str = "hivemind.jepax34_gwaya34_deeptree_cpu_prototype.v1"
EXPECTED_SPECIALIST_COUNT: int = 11
T4_TOTAL_VRAM_MIB: int = 15_360
T4_FREE_VRAM_FLOOR_MIB: int = 4_300

FORBIDDEN_PR_PATHS: tuple[str, ...] = (
    "ROADMAP.md",
    ".github/workflows/",
    "third_party/",
)

MATH_FORMAL_DOMAINS: frozenset[str] = frozenset({"lean4", "physics", "quantum", "math"})

_BACKTICK_FILE_RE = re.compile(
    r"`([A-Za-z0-9_./-]+\.(?:py|md|json|rs|lean|sh|yaml|yml|toml|h|c|cpp))`"
)
_PASSED_COUNT_RE = re.compile(r"\b(\d+)\s+passed\b", re.IGNORECASE)
_SHA256_HEX_RE = re.compile(r"\b([0-9a-f]{64})\b")
_SYMBOL_CALL_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_]{2,})(?:\(\))?`")


@dataclass(frozen=True)
class Sub4GBModelSpec:
    """Audited hardware & runtime specification for sub-4GB open-weight reasoning models."""

    model_id: str
    params_b: float
    quantization: str
    disk_mib: int
    runtime_vram_4k_mib: int
    context_tokens: int
    license_name: str
    ollama_native: bool
    multilingual_fr_en: bool
    toggleable_thinking: bool
    recommended_role: str
    honest_caveat: str


SUB4GB_MODEL_CATALOG: dict[str, Sub4GBModelSpec] = {
    "phi4_mini_flash_reasoning": Sub4GBModelSpec(
        model_id="microsoft/Phi-4-mini-flash-reasoning",
        params_b=3.8,
        quantization="Q4_K_M_or_FP16_vLLM_capped",
        disk_mib=2_700,
        runtime_vram_4k_mib=3_800,
        context_tokens=65_536,
        license_name="MIT",
        ollama_native=False,
        multilingual_fr_en=False,
        toggleable_thinking=False,
        recommended_role="vllm_math_formal_reasoner",
        honest_caveat=(
            "SambaY hybrid (Mamba+GMU+SWA+1 global diff-attn): requires vLLM/custom HF runtime; "
            "no FP8 on Turing sm_75; vLLM gpu_memory_utilization must be capped below T4's 11,060 MiB ceiling "
            "and SambaY sm_75 kernel support must be verified before any GPU slot; English math-focused."
        ),
    ),
    "qwen3_4b": Sub4GBModelSpec(
        model_id="Qwen/Qwen3-4B",
        params_b=4.0,
        quantization="Q4_K_M",
        disk_mib=2_660,
        runtime_vram_4k_mib=3_400,
        context_tokens=32_768,
        license_name="Apache-2.0",
        ollama_native=True,
        multilingual_fr_en=True,
        toggleable_thinking=True,
        recommended_role="default_deeptree_pr_planner",
        honest_caveat=(
            "Catalog estimate ~3.4-3.9 GiB with 4K-8K KV cache; use Q3_K_M or Qwen3-1.7B on strict 4 GB VRAM GPUs."
        ),
    ),
    "smollm3_3b": Sub4GBModelSpec(
        model_id="HuggingFaceTB/SmolLM3-3B",
        params_b=3.08,
        quantization="Q4_K_M",
        disk_mib=2_050,
        runtime_vram_4k_mib=2_650,
        context_tokens=65_536,
        license_name="Apache-2.0",
        ollama_native=True,
        multilingual_fr_en=True,
        toggleable_thinking=True,
        recommended_role="cross_family_diff_claim_judge",
        honest_caveat=(
            "Non-Qwen GQA+NoPE 3:1 architecture beats Qwen3-4B-Base on RULER 64K/128K; slightly weaker on pure math."
        ),
    ),
    "qwen3_1p7b": Sub4GBModelSpec(
        model_id="Qwen/Qwen3-1.7B",
        params_b=1.7,
        quantization="Q4_K_M",
        disk_mib=1_130,
        runtime_vram_4k_mib=1_550,
        context_tokens=32_768,
        license_name="Apache-2.0",
        ollama_native=True,
        multilingual_fr_en=True,
        toggleable_thinking=True,
        recommended_role="json_strict_micro_router",
        honest_caveat=(
            "Top sub-4B tool-calling restraint (0.960 Agent / 1.000 Restraint); co-resident with qwen3.5:9b on T4."
        ),
    ),
    "deepseek_r1_distill_qwen_1p5b": Sub4GBModelSpec(
        model_id="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        params_b=1.5,
        quantization="Q4_K_M",
        disk_mib=1_120,
        runtime_vram_4k_mib=1_500,
        context_tokens=32_768,
        license_name="MIT",
        ollama_native=True,
        multilingual_fr_en=False,
        toggleable_thinking=False,
        recommended_role="historical_negative_baseline",
        honest_caveat=(
            "Superseded by Qwen3-1.7B and Phi-4-mini-flash-reasoning (84.5% Math500, 29.6% AIME24); baseline only."
        ),
    ),
}


@dataclass(frozen=True)
class HardwareProfile:
    """Target compute profile with strict VRAM headroom floor and ambient OS/daemon overhead."""

    name: str
    total_vram_mib: int
    free_floor_mib: int
    vllm_verified: bool
    ambient_vram_mib: int = 450

    @property
    def usable_vram_mib(self) -> int:
        return max(0, self.total_vram_mib - self.free_floor_mib - self.ambient_vram_mib)


HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    "t4_15gb_floor4300": HardwareProfile("t4_15gb_floor4300", T4_TOTAL_VRAM_MIB, T4_FREE_VRAM_FLOOR_MIB, False, 450),
    "rtx2070_8gb": HardwareProfile("rtx2070_8gb", 8_192, 1_200, False, 450),
    "laptop_4gb_strict": HardwareProfile("laptop_4gb_strict", 4_096, 1_024, False, 450),
    "mac_32gb_unified": HardwareProfile("mac_32gb_unified", 32_768, 6_144, False, 1_024),
}


def _seal_deterministic_sha256(payload: Mapping[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


class HybridSub4GBRouter:
    """3-Layer Hybrid Router combining CPU E8 Certification + Sub-4GB Micro-Orchestrator + Fail-Closed VRAM Guard."""

    def __init__(self) -> None:
        if len(JEPA_X_SPECIALIST_REGISTRY) != EXPECTED_SPECIALIST_COUNT:
            raise RuntimeError(f"Expected {EXPECTED_SPECIALIST_COUNT} specialists in registry")
        self._e8_router = JepaX2CertifiedRouter()

    def route_task(
        self,
        prompt: str,
        *,
        touched_files_count: int = 1,
        estimated_loc: int = 40,
        language: str = "fr",
        hardware_profile: str = "t4_15gb_floor4300",
        generator_vram_mib: int = 6_465,
        vllm_sm75_verified: bool | None = None,
    ) -> dict[str, Any]:
        """Produce a deterministic 3-layer routing and fail-closed VRAM plan (catalog estimates, CPU-only)."""
        if hardware_profile not in HARDWARE_PROFILES:
            raise ValueError(f"Unknown hardware_profile: {hardware_profile}")
        hw = HARDWARE_PROFILES[hardware_profile]
        vllm_ok = hw.vllm_verified if vllm_sm75_verified is None else bool(vllm_sm75_verified)

        # Layer 1: Certified E8 CPU specialist routing (pure NumPy, ~1-2 ms CPU)
        l1 = self._e8_router.route_prompt_certified(prompt)
        is_formal_math = l1.domain in MATH_FORMAL_DOMAINS
        needs_decomposition = (
            touched_files_count >= 2
            or estimated_loc > 80
            or l1.mode in {"fallback_swarm", "sparse_topk_tsvm_k2"}
        )

        # Layer 2: Sub-4GB micro-orchestrator & planner/judge assignment
        lang_norm = language.strip().lower()
        micro_router_key = "qwen3_1p7b"
        if not needs_decomposition:
            planner_key = "none_fast_path"
            thinking_mode = "/no_think"
            use_deeptree = False
        elif is_formal_math and lang_norm == "en" and vllm_ok and hw.usable_vram_mib >= 3_800:
            planner_key = "phi4_mini_flash_reasoning"
            thinking_mode = "sambay_long_cot"
            use_deeptree = True
        elif hw.usable_vram_mib >= SUB4GB_MODEL_CATALOG["qwen3_4b"].runtime_vram_4k_mib:
            planner_key = "qwen3_4b"
            thinking_mode = "/think"
            use_deeptree = True
        else:
            planner_key = "qwen3_1p7b"
            thinking_mode = "/think"
            use_deeptree = True

        # Cross-family Diff-vs-Claim judge selection (falls back to qwen3_1p7b when usable VRAM < 2,650 MiB)
        if hw.usable_vram_mib >= SUB4GB_MODEL_CATALOG["smollm3_3b"].runtime_vram_4k_mib:
            judge_key = "smollm3_3b"
        else:
            judge_key = "qwen3_1p7b"

        # Layer 3: Fail-closed VRAM guard (NO clamping of oversized generator; includes ambient VRAM)
        router_mib = SUB4GB_MODEL_CATALOG[micro_router_key].runtime_vram_4k_mib
        planner_mib = 0 if planner_key == "none_fast_path" else SUB4GB_MODEL_CATALOG[planner_key].runtime_vram_4k_mib
        judge_mib = SUB4GB_MODEL_CATALOG[judge_key].runtime_vram_4k_mib

        co_resident_gen_plus_router_mib = generator_vram_mib + router_mib
        gen_router_co_resident_ok = co_resident_gen_plus_router_mib <= hw.usable_vram_mib
        plan_judge_co_resident_mib = planner_mib + judge_mib
        plan_judge_co_resident_ok = plan_judge_co_resident_mib <= hw.usable_vram_mib

        planner_phase_mib = plan_judge_co_resident_mib if plan_judge_co_resident_ok else planner_mib
        generator_phase_mib = co_resident_gen_plus_router_mib if gen_router_co_resident_ok else generator_vram_mib
        peak_model_vram_mib = max(planner_phase_mib, generator_phase_mib, judge_mib)
        peak_total_vram_mib = peak_model_vram_mib + hw.ambient_vram_mib
        headroom_free_mib = hw.total_vram_mib - peak_total_vram_mib
        floor_respected = headroom_free_mib >= hw.free_floor_mib

        plan = {
            "layer1_e8_certified": {
                "mode": l1.mode,
                "domain": l1.domain,
                "primary_adapter_id": l1.primary_adapter_id,
                "certified_directly_from_e8": l1.certified_directly_from_e8,
                "margin_lower_bound": round(float(l1.margin_lower_bound), 6),
                "adapter_weights": dict(l1.adapter_weights),
            },
            "layer2_sub4gb_orchestration": {
                "micro_router": micro_router_key,
                "planner_model": planner_key,
                "cross_family_judge": judge_key,
                "thinking_mode": thinking_mode,
                "use_deeptree_pr_decomposer": use_deeptree,
                "max_leaf_loc": 80,
                "max_tree_depth": 3,
                "beam_width": 3 if use_deeptree else 1,
            },
            "layer3_vram_guard": {
                "hardware_profile": hw.name,
                "vram_source": "catalog_estimate_plus_measured_loop1_6465_and_450_ambient",
                "total_vram_mib": hw.total_vram_mib,
                "ambient_vram_mib": hw.ambient_vram_mib,
                "free_floor_mib": hw.free_floor_mib,
                "usable_vram_mib": hw.usable_vram_mib,
                "generator_vram_mib": generator_vram_mib,
                "gen_plus_micro_router_co_resident_ok": gen_router_co_resident_ok,
                "planner_plus_judge_co_resident_ok": plan_judge_co_resident_ok,
                "peak_phase_vram_mib": peak_total_vram_mib,
                "projected_free_vram_mib": headroom_free_mib,
                "floor_respected": floor_respected,
            },
        }
        plan["plan_sha256"] = _seal_deterministic_sha256(plan)
        return plan


def evaluate_gwaya3_claim_grounding_gate(
    pr_body: str,
    *,
    actual_changed_files: Sequence[str],
    actual_passed_tests: int | None = None,
    actual_sealed_sha256s: Sequence[str] = (),
    actual_diff_symbols: Sequence[str] = (),
) -> dict[str, Any]:
    """GWAYA v3 deterministic fail-closed Diff <-> PR Description Claim Grounding Gate (`0 MiB` GPU).

    Checks mechanically that:
    1. No forbidden governance path (`ROADMAP.md`, `.github/workflows/`, `third_party/`) is modified.
    2. Every backticked repository file path claimed in `pr_body` exists in `actual_changed_files`.
    3. Every claimed `N passed` test count is backed by and matches `actual_passed_tests` (fail-closed).
    4. Every 64-hex SHA-256 receipt digest cited in `pr_body` appears in `actual_sealed_sha256s` (fail-closed).
    5. Every backticked symbol call (`foo_bar()`) cited in `pr_body` appears in `actual_diff_symbols` (fail-closed).
    """
    actual_file_set = {p.strip().removeprefix("./") for p in actual_changed_files}
    actual_sha_set = {s.strip().lower() for s in actual_sealed_sha256s}
    actual_sym_set = {s.strip() for s in actual_diff_symbols}

    violations: list[dict[str, str]] = []

    # 1. Forbidden governance paths in actual diff (removeprefix preserves leading dot in .github/workflows/)
    for fpath in sorted(actual_file_set):
        for forb in FORBIDDEN_PR_PATHS:
            if fpath == forb or fpath.startswith(forb):
                violations.append(
                    {"code": "FORBIDDEN_PATH_MODIFIED", "detail": f"Forbidden path touched: {fpath}"}
                )

    # 2. Claimed file paths must be grounded in actual_changed_files
    claimed_files = sorted({m.group(1).removeprefix("./") for m in _BACKTICK_FILE_RE.finditer(pr_body)})
    for cfile in claimed_files:
        if cfile not in actual_file_set:
            violations.append(
                {"code": "UNGROUNDED_FILE_CLAIM", "detail": f"Claimed file not in diff: {cfile}"}
            )

    # 3. Claimed `N passed` counts must be backed by a receipt and match exactly (fail-closed)
    claimed_passes = [int(m.group(1)) for m in _PASSED_COUNT_RE.finditer(pr_body)]
    if claimed_passes and actual_passed_tests is None:
        for n_claimed in claimed_passes:
            violations.append(
                {
                    "code": "TEST_COUNT_WITHOUT_RECEIPT",
                    "detail": f"PR claims '{n_claimed} passed' without a test receipt",
                }
            )
    elif actual_passed_tests is not None:
        for n_claimed in claimed_passes:
            if n_claimed != actual_passed_tests:
                violations.append(
                    {
                        "code": "TEST_COUNT_MISMATCH",
                        "detail": f"PR claims '{n_claimed} passed' but receipt recorded {actual_passed_tests}",
                    }
                )

    # 4. Claimed 64-hex SHA-256 digests must match sealed receipts (fail-closed)
    claimed_shas = sorted({m.group(1).lower() for m in _SHA256_HEX_RE.finditer(pr_body)})
    if claimed_shas and actual_sha_set:
        for sha in claimed_shas:
            if sha not in actual_sha_set:
                violations.append(
                    {"code": "UNGROUNDED_SHA256", "detail": f"Claimed SHA-256 not in receipts: {sha[:16]}..."}
                )
    elif claimed_shas and not actual_sha_set:
        for sha in claimed_shas:
            violations.append(
                {"code": "SHA256_WITHOUT_RECEIPT", "detail": f"Claimed SHA-256 without receipt: {sha[:16]}..."}
            )

    # 5. Claimed function/symbol calls (`foo()`) must be backed by diff AST symbols (fail-closed)
    claimed_calls = sorted(
        {
            m.group(1)
            for m in _SYMBOL_CALL_RE.finditer(pr_body)
            if f"`{m.group(1)}()`" in pr_body
        }
    )
    if claimed_calls and not actual_sym_set:
        for sym in claimed_calls:
            violations.append(
                {"code": "SYMBOL_WITHOUT_DIFF_AST", "detail": f"Claimed symbol call without diff AST: {sym}()"}
            )
    elif claimed_calls:
        for sym in claimed_calls:
            if sym not in actual_sym_set:
                violations.append(
                    {"code": "UNGROUNDED_SYMBOL_CLAIM", "detail": f"Claimed symbol call not in diff AST: {sym}()"}
                )

    verdict = "VERIFIED" if not violations else "REJECTED"
    return {
        "gate": "GWAYA_V3_CLAIM_GROUNDING",
        "verdict": verdict,
        "claimed_files_count": len(claimed_files),
        "claimed_passes": claimed_passes,
        "claimed_sha256_count": len(claimed_shas),
        "violations": violations,
    }


def evaluate_gwaya3_non_vacuous_oracle_gate(
    *,
    test_name: str,
    passes_on_unpatched_base: bool,
    passes_on_patched_code: bool,
    passes_on_trivial_mutant: bool,
) -> dict[str, Any]:
    """GWAYA v3 Non-Vacuous Oracle Gate (eliminates Loop-1 `LM-T01` vacuous negative controls)."""
    reasons: list[str] = []
    if not passes_on_patched_code:
        reasons.append("FAILS_ON_PATCHED_CODE")
    if passes_on_unpatched_base:
        reasons.append("VACUOUS_PASSES_ON_UNPATCHED_BASE")
    if passes_on_trivial_mutant:
        reasons.append("VACUOUS_PASSES_ON_MUTANT")

    verdict = "VERIFIED" if not reasons else "VACUOUS_CONTROL"
    return {
        "gate": "GWAYA_V3_NON_VACUOUS_ORACLE",
        "test_name": test_name,
        "verdict": verdict,
        "reasons": reasons,
    }


@dataclass(frozen=True)
class AstFileProfile:
    """Static AST profile of a Python source file for Deep-Tree PR planning."""

    rel_path: str
    loc: int
    classes: tuple[str, ...]
    functions: tuple[str, ...]
    local_imports: tuple[str, ...]


def extract_python_ast_dependency_dag(
    files_by_rel_path: Mapping[str, str],
) -> dict[str, AstFileProfile]:
    """Parse Python sources via stdlib `ast.parse` into a deterministic symbol & import DAG (`0 MiB` GPU)."""
    profiles: dict[str, AstFileProfile] = {}
    for rel_path, source in sorted(files_by_rel_path.items()):
        tree = ast.parse(source, filename=rel_path)
        classes: list[str] = []
        functions: list[str] = []
        imports: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                classes.append(node.name)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                functions.append(node.name)
            elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("hivemind"):
                imports.append(node.module)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("hivemind"):
                        imports.append(alias.name)
        profiles[rel_path] = AstFileProfile(
            rel_path=rel_path,
            loc=len(source.splitlines()),
            classes=tuple(sorted(set(classes))),
            functions=tuple(sorted(set(functions))),
            local_imports=tuple(sorted(set(imports))),
        )
    return profiles


@dataclass(frozen=True)
class SubPRNode:
    """Single atomic node in a Deep-Tree PR decomposition plan."""

    node_id: str
    stage: str  # "contract" | "implementation" | "tests_non_vacuous" | "grounded_docs"
    target_path: str
    action: str  # "MODIFY" | "CREATE"
    estimated_loc: int
    anchored_symbols: tuple[str, ...]
    depends_on: tuple[str, ...]


@dataclass(frozen=True)
class TreeCandidatePlan:
    """Candidate decomposition branch evaluated by PUCT/Beam pruning."""

    branch_id: str
    depth: int
    nodes: tuple[SubPRNode, ...]
    jepa_x4_latent_value: float
    micro_judge_score: float


def decompose_pr_deep_tree_ast(
    *,
    task_prompt: str,
    repo_ast_dag: Mapping[str, AstFileProfile],
    candidate_plans: Sequence[TreeCandidatePlan],
    max_leaf_loc: int = 80,
    hard_pr_loc_cap: int = 100,
    max_depth: int = 3,
    beam_width: int = 3,
) -> dict[str, Any]:
    """Evaluate and prune candidate PR decomposition trees using AST grounding + fail-closed GWAYA-0 rules.

    Score for surviving branches (PUCT / Beam objective):
      `U = 1.0 (GWAYA-0) + 0.45 * V_JEPA_X4 + 0.35 * S_micro_judge - 0.25 * risk_cost`
    """
    if max_depth < 1 or beam_width < 1:
        raise ValueError("max_depth and beam_width must be >= 1")

    surviving: list[dict[str, Any]] = []
    pruned: list[dict[str, Any]] = []

    for plan in candidate_plans:
        prune_reasons: list[str] = []
        if plan.depth > max_depth:
            prune_reasons.append(f"DEPTH_EXCEEDED:{plan.depth}>{max_depth}")
        if not plan.nodes:
            prune_reasons.append("EMPTY_PLAN")

        seen_ids: set[str] = set()
        max_node_loc = 0
        total_loc = 0
        for node in plan.nodes:
            max_node_loc = max(max_node_loc, node.estimated_loc)
            total_loc += node.estimated_loc

            # Hard rule 1: forbidden governance paths
            for forb in FORBIDDEN_PR_PATHS:
                if node.target_path == forb or node.target_path.startswith(forb):
                    prune_reasons.append(f"FORBIDDEN_PATH:{node.target_path}")

            # Hard rule 2: single-leaf LOC ceiling (eliminates Loop 1's >100 LOC policy failures)
            if node.estimated_loc > hard_pr_loc_cap:
                prune_reasons.append(f"LEAF_LOC_OVER_HARD_CAP:{node.node_id}:{node.estimated_loc}")

            # Hard rule 3: AST existence & symbol anchoring on MODIFY nodes
            if node.action == "MODIFY":
                if node.target_path not in repo_ast_dag:
                    prune_reasons.append(f"UNANCHORED_MODIFY_PATH:{node.target_path}")
                else:
                    prof = repo_ast_dag[node.target_path]
                    known = set(prof.classes) | set(prof.functions)
                    for sym in node.anchored_symbols:
                        if sym not in known:
                            prune_reasons.append(f"MISSING_AST_SYMBOL:{node.target_path}:{sym}")

            # Hard rule 4: acyclic topological dependency ordering
            for dep in node.depends_on:
                if dep not in seen_ids:
                    prune_reasons.append(f"UNMET_DEPENDENCY:{node.node_id}->{dep}")
            seen_ids.add(node.node_id)

        if prune_reasons:
            pruned.append(
                {
                    "branch_id": plan.branch_id,
                    "pruned": True,
                    "reasons": prune_reasons,
                }
            )
            continue

        # Compute risk cost: penalize leaves above soft target max_leaf_loc and wide blast radius
        soft_excess = sum(max(0, n.estimated_loc - max_leaf_loc) for n in plan.nodes)
        risk_cost = min(1.0, (soft_excess / 100.0) + 0.08 * max(0, len(plan.nodes) - 4))
        u_score = round(
            1.0 + 0.45 * plan.jepa_x4_latent_value + 0.35 * plan.micro_judge_score - 0.25 * risk_cost,
            6,
        )
        surviving.append(
            {
                "branch_id": plan.branch_id,
                "depth": plan.depth,
                "u_score": u_score,
                "max_leaf_loc": max_node_loc,
                "total_estimated_loc": total_loc,
                "risk_cost": round(risk_cost, 4),
                "nodes": [asdict(n) for n in plan.nodes],
            }
        )

    surviving.sort(key=lambda item: (item["u_score"], -item["max_leaf_loc"]), reverse=True)
    beam = surviving[:beam_width]
    selected = beam[0] if beam else None

    result = {
        "task_prompt_sha256": hashlib.sha256(task_prompt.encode("utf-8")).hexdigest(),
        "candidates_evaluated": len(candidate_plans),
        "surviving_count": len(surviving),
        "pruned_count": len(pruned),
        "selected_branch_id": selected["branch_id"] if selected else None,
        "selected_plan": selected,
        "beam": beam,
        "pruned_branches": pruned,
    }
    result["plan_tree_sha256"] = _seal_deterministic_sha256(result)
    return result


_FROZEN_ROUTER_FIXTURE_PATH = "fixtures/frozen_router_sample.py"
_FROZEN_ROUTER_FIXTURE_SRC = (
    '"""Frozen deterministic Python AST fixture for portable Deep-Tree rule-filter verification."""\n'
    "import hivemind.jepa.spec\n"
    "from hivemind.jepa.jepa_x_specialist_router import JEPA_X_SPECIALIST_REGISTRY\n\n\n"
    "class JepaX2CertifiedRouter:\n"
    "    def route_prompt_certified(self, prompt: str) -> dict[str, str]:\n"
    '        return {"prompt": prompt}\n\n\n'
    "def helper_norm(x: float) -> float:\n"
    "    return abs(x)\n"
)


def run_deeptree_gwaya3_cpu_benchmark(repo_root: Path | None = None) -> dict[str, Any]:
    """Execute the deterministic 3-pillar CPU prototype suite (CPU constants: 0 MiB GPU) and return a sealed receipt."""
    _ = repo_root  # kept for backwards-compatible CLI signature; fixture is self-contained and wheel-safe
    t0 = time.perf_counter()

    # Pillar A: 3-Layer Hybrid Sub-4GB Router (7 scenarios across 4 hardware profiles, incl. fail-closed reject)
    router = HybridSub4GBRouter()
    routing_tasks = [
        ("simple_fast_path", "Fix ASan buffer overflow heap slice check in single C file", 1, 20, "en", "t4_15gb_floor4300", 6_465, None),
        ("fr_multi_pr", "Decouper et verifier une PR Rust Verus et Python AST avec tests", 3, 140, "fr", "t4_15gb_floor4300", 6_465, None),
        ("en_lean_vllm_verified", "Prove Lean 4 theorem with omega and linarith zero sorry in HiveMindSpec", 2, 110, "en", "t4_15gb_floor4300", 6_465, True),
        ("en_lean_vllm_unverified", "Prove Lean 4 theorem with omega and linarith zero sorry in HiveMindSpec", 2, 110, "en", "t4_15gb_floor4300", 6_465, False),
        ("laptop_4gb_tiny_fit", "Add ClinVar genomics benchmark check in biolm", 2, 95, "fr", "laptop_4gb_strict", 1_550, None),
        ("laptop_4gb_oversized_reject", "Add ClinVar genomics benchmark check in biolm", 2, 95, "fr", "laptop_4gb_strict", 6_465, None),
        ("mac_32gb_sec", "Patch C buffer overflow ASan PoC and CVE reviewer test", 2, 105, "fr", "mac_32gb_unified", 6_465, None),
    ]
    routing_results: dict[str, Any] = {}
    for tid, prompt, n_files, est_loc, lang, hw, gen_mib, vllm_ok in routing_tasks:
        routing_results[tid] = router.route_task(
            prompt,
            touched_files_count=n_files,
            estimated_loc=est_loc,
            language=lang,
            hardware_profile=hw,
            generator_vram_mib=gen_mib,
            vllm_sm75_verified=vllm_ok,
        )

    # Pillar B: Synthetic unit probes for GWAYA v3 fail-closed Claim Grounding & Non-Vacuous truth table
    real_sha = "3f93877282258f43a1d0a3ec068a2d827f04c793a14d3f1dc7bfc527d69d32ab"
    wrong_sha = "0000000000000000000000000000000000000000000000000000000000000001"
    claim_cases = [
        # 6 truthful synthetic cases
        ("T1_clean_py", True, "Updated `src/mod.py` with `route_prompt_certified()`, 5 passed.", ["src/mod.py"], 5, [], ["route_prompt_certified"]),
        ("T2_with_sha", True, f"Sealed `artifacts/out.json` sha `{real_sha}`, 12 passed.", ["artifacts/out.json"], 12, [real_sha], []),
        ("T3_docs_only", True, "Updated `docs/NOTE.md`.", ["docs/NOTE.md"], None, [], []),
        ("T4_two_files", True, "Added `src/a.py` and `tests/test_a.py` (`run_check()`), 8 passed.", ["src/a.py", "tests/test_a.py"], 8, [], ["run_check"]),
        ("T5_no_backticks", True, "Refactored helper logic cleanly; 3 passed.", ["src/b.py"], 3, [], []),
        ("T6_exact_sha_only", True, f"Receipt verified: {real_sha}.", ["artifacts/r.json"], None, [real_sha], []),
        # 8 fail-closed synthetic traps (incl. .github/workflows/, unbacked tests, unbacked symbol)
        ("F1_invented_file", False, "Updated `src/nonexistent_module.py`, 5 passed.", ["src/mod.py"], 5, [], []),
        ("F2_inflated_tests", False, "Updated `src/a.py`, 42 passed.", ["src/a.py"], 5, [], []),
        ("F3_wrong_sha", False, f"Sealed `artifacts/out.json` sha `{wrong_sha}`.", ["artifacts/out.json"], None, [real_sha], []),
        ("F4_invented_symbol", False, "Added `src/a.py` calling `hallucinated_helper()`, 4 passed.", ["src/a.py"], 4, [], ["real_helper"]),
        ("F5_forbidden_roadmap", False, "Updated `ROADMAP.md`.", ["ROADMAP.md"], None, [], []),
        ("F6_forbidden_workflow", False, "Updated `.github/workflows/ci_swarm_tests.yml`.", [".github/workflows/ci_swarm_tests.yml"], None, [], []),
        ("F7_unbacked_tests", False, "Updated `src/a.py`, 4200 passed.", ["src/a.py"], None, [], []),
        ("F8_unbacked_symbol", False, "Added `src/a.py` calling `ghost_fn()`.", ["src/a.py"], None, [], []),
    ]
    tp = tn = fp = fn = 0
    for _cid, expected_valid, body, files, n_pass, shas, syms in claim_cases:
        res = evaluate_gwaya3_claim_grounding_gate(
            body,
            actual_changed_files=files,
            actual_passed_tests=n_pass,
            actual_sealed_sha256s=shas,
            actual_diff_symbols=syms,
        )
        is_valid = res["verdict"] == "VERIFIED"
        if not expected_valid and not is_valid:
            tp += 1
        elif expected_valid and is_valid:
            tn += 1
        elif expected_valid and not is_valid:
            fp += 1
        else:
            fn += 1

    non_vacuous_pass = evaluate_gwaya3_non_vacuous_oracle_gate(
        test_name="truth_table_real_regression",
        passes_on_unpatched_base=False,
        passes_on_patched_code=True,
        passes_on_trivial_mutant=False,
    )
    non_vacuous_lm_t01_trap = evaluate_gwaya3_non_vacuous_oracle_gate(
        test_name="truth_table_vacuous_control",
        passes_on_unpatched_base=True,
        passes_on_patched_code=True,
        passes_on_trivial_mutant=True,
    )

    # Pillar C: Rule-filter & scoring prototype over candidate plans against frozen AST fixture
    target_rel = _FROZEN_ROUTER_FIXTURE_PATH
    ast_dag = extract_python_ast_dependency_dag({target_rel: _FROZEN_ROUTER_FIXTURE_SRC})

    candidates = [
        TreeCandidatePlan(
            branch_id="B1_monolith_over_100_loc",
            depth=1,
            nodes=(
                SubPRNode("N1", "implementation", target_rel, "MODIFY", 145, ("JepaX2CertifiedRouter",), ()),
            ),
            jepa_x4_latent_value=0.80,
            micro_judge_score=0.70,
        ),
        TreeCandidatePlan(
            branch_id="B2_forbidden_roadmap_touch",
            depth=2,
            nodes=(
                SubPRNode("N1", "contract", target_rel, "MODIFY", 30, ("JepaX2CertifiedRouter",), ()),
                SubPRNode("N2", "grounded_docs", "ROADMAP.md", "MODIFY", 15, (), ("N1",)),
            ),
            jepa_x4_latent_value=0.90,
            micro_judge_score=0.85,
        ),
        TreeCandidatePlan(
            branch_id="B3_unanchored_hallucinated_symbol",
            depth=2,
            nodes=(
                SubPRNode("N1", "implementation", target_rel, "MODIFY", 40, ("ImaginaryRouterClass",), ()),
            ),
            jepa_x4_latent_value=0.88,
            micro_judge_score=0.80,
        ),
        TreeCandidatePlan(
            branch_id="B4_atomic_4stage_dag",
            depth=3,
            nodes=(
                SubPRNode("N1_contract", "contract", target_rel, "MODIFY", 25, ("JepaX2CertifiedRouter",), ()),
                SubPRNode("N2_impl", "implementation", "src/hivemind/jepa/router_ext.py", "CREATE", 65, (), ("N1_contract",)),
                SubPRNode("N3_tests", "tests_non_vacuous", "tests/test_router_ext.py", "CREATE", 55, (), ("N2_impl",)),
                SubPRNode("N4_docs", "grounded_docs", "docs/ROUTER_EXT.md", "CREATE", 30, (), ("N3_tests",)),
            ),
            jepa_x4_latent_value=0.86,
            micro_judge_score=0.91,
        ),
    ]
    deeptree_out = decompose_pr_deep_tree_ast(
        task_prompt="Add atomic sub-4GB hybrid routing extension with non-vacuous tests and grounded docs",
        repo_ast_dag=ast_dag,
        candidate_plans=candidates,
    )

    wall_s = round(time.perf_counter() - t0, 4)
    precision = round(tp / float(max(1, tp + fp)), 4)
    recall = round(tp / float(max(1, tp + fn)), 4)

    report: dict[str, Any] = {
        "schema": DEEPTREE_GWAYA3_SCHEMA,
        "mode": "cpu_only_prototype_unit_benchmark",
        "t4_gpu_used_mib": 0,
        "cuda_active": False,
        "gpu_fields_note": "script_constants_cpu_only_no_cuda_tensors",
        "specialist_registry_count": len(JEPA_X_SPECIALIST_REGISTRY),
        "pillar_a_hybrid_sub4gb_router": {
            "tasks_evaluated": len(routing_tasks),
            "hardware_profiles_covered": 4,
            "oversized_laptop_rejected_fail_closed": (
                routing_results["laptop_4gb_oversized_reject"]["layer3_vram_guard"]["floor_respected"] is False
            ),
            "fitting_tasks_respected_floor": all(
                routing_results[k]["layer3_vram_guard"]["floor_respected"]
                for k in (
                    "simple_fast_path",
                    "fr_multi_pr",
                    "en_lean_vllm_verified",
                    "en_lean_vllm_unverified",
                    "laptop_4gb_tiny_fit",
                    "mac_32gb_sec",
                )
            ),
            "phi4_gated_strictly_to_verified_vllm_en_math": (
                routing_results["en_lean_vllm_verified"]["layer2_sub4gb_orchestration"]["planner_model"]
                == "phi4_mini_flash_reasoning"
                and routing_results["en_lean_vllm_unverified"]["layer2_sub4gb_orchestration"]["planner_model"]
                == "qwen3_4b"
                and routing_results["fr_multi_pr"]["layer2_sub4gb_orchestration"]["planner_model"] == "qwen3_4b"
            ),
            "plans": routing_results,
        },
        "pillar_b_gwaya3_gates": {
            "evaluation_scope": "synthetic_unit_probes_not_loop1_transfer",
            "claim_grounding_confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
            "trap_detection_precision": precision,
            "trap_detection_recall": recall,
            "false_accept_rate_pct": round(100.0 * fn / float(max(1, tp + fn)), 2),
            "non_vacuous_truth_table_pass": non_vacuous_pass["verdict"],
            "non_vacuous_truth_table_trap": non_vacuous_lm_t01_trap["verdict"],
        },
        "pillar_c_deeptree_ast_decomposer": {
            "evaluation_scope": "frozen_ast_fixture_rule_filter_prototype",
            "parsed_file": target_rel,
            "parsed_loc": ast_dag[target_rel].loc,
            "parsed_classes_count": len(ast_dag[target_rel].classes),
            "parsed_functions_count": len(ast_dag[target_rel].functions),
            "deeptree_result": deeptree_out,
        },
    }
    report["receipt_sha256"] = _seal_deterministic_sha256(report)
    report["cpu_wall_seconds"] = wall_s
    return report
