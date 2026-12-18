# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""GWAYA (Gwen-Laya Open Model) x JEPA-X^2 Fail-Closed Gate & Tier-Ladder Bridge.

Integrates the vendored GWAYA-GwenLayaOpenModel AST auditor (`third_party/gwaya/ast_audit.py`),
the HM-S35-02 Python anti-placeholder gate (`hivemind.swarm.s35_02_gwaya_laya_failclosed_gate`),
and the empirically measured GWAYA-Lite Q4_K_M tiers (HiveMind E15/E16) + GwenLaya v4
calibrated logistic scoring (GWAYA rev 3.10.0-3.13.0) into the torch-free JEPA-X^2 runtime
without altering the 11-entry `JEPA_X_SPECIALIST_REGISTRY` contract.

Empirical grounding (all figures read directly from committed receipts):
  - E15 (`E15_gwaya_rft_report.json`, Qwen2.5-Coder-1.5B, MBPP-sanitized n=257):
    C0 raw 65.76% -> C1 +GWAYA loop 72.76% -> C3 +RFT +GWAYA loop 73.93%.
  - E16 (`E16_gwaya_lite_t4_report.json`, Tesla T4 Q4_K_M, MBPP-sanitized n=257, 0 regressions):
    1.5B: 64.59% -> 73.15% (+8.56 pt, 22/0, p=4.77e-7, gate precision 92.61%).
    3B:   72.76% -> 80.16% (+7.39 pt, 19/0, p=3.81e-6, gate precision 92.79%).
    7B:   81.71% -> 85.60% (+3.89 pt, 10/0, p=1.95e-3, gate precision 94.83%).
  - GwenLaya v4 (`GWAYA-GwenLayaOpenModel` rev 3.10.0, exploratory):
    Logistic regression on deterministic verification features matches the frozen Laya
    neural calibrator (AUROC delta -0.004 [-0.015, +0.006]) while avoiding the 1.74x
    cost overhead of a blind 2B-4B-9B gate cascade.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
from typing import Any

from hivemind.jepa.jepa_x2_router import route_jepa_x2_prompt
from hivemind.swarm.s35_02_gwaya_laya_failclosed_gate import (
    MAXIMUM_PAIN_ENERGY,
    inspect_python_ast_anti_stub,
)

GWAYA_JEPA_X2_MODELS_SCHEMA: str = "hivemind.jepa_x2.gwaya_models/1"
GWAYA_JEPA_X2_GATE_SCHEMA: str = "hivemind.jepa_x2.gwaya_gate/1"
GWAYA_JEPA_X2_PLAN_SCHEMA: str = "hivemind.jepa_x2.gwaya_plan/1"
GWAYA_DPO_PAIR_SCHEMA: str = "hivemind.jepa_x2.gwaya_dpo_pair/1"
GWAYA_UPSTREAM_REPO: str = "https://github.com/xaviercallens/GWAYA-GwenLayaOpenModel"
GWAYA_HF_DATASET: str = "callensxavier/gwaya-v3-verified-report"
T4_MIN_FREE_VRAM_MIB: int = 4300
SUPPORTED_GWAYA_LANGUAGES: frozenset[str] = frozenset({"python", "lean4", "rust", "cpp", "go"})

_LEAN_DECL_RE = re.compile(r"\b(?:theorem|lemma|def|example|structure|inductive)\s+([A-Za-z_][A-Za-z0-9_'.]*)")
_PY_DECL_RE = re.compile(r"\b(?:async\s+def|def|class)\s+([A-Za-z_][A-Za-z0-9_]*)")
_RUST_DECL_RE = re.compile(r"\b(?:pub\s+)?(?:async\s+)?(?:proof\s+|spec\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)")
_NON_STD_LEAN_AXIOM_RE = re.compile(r"(?m)^\s*axiom\s+([A-Za-z_][A-Za-z0-9_'.]*)")
_STD_LEAN_AXIOMS: frozenset[str] = frozenset({"propext", "Classical.choice", "Quot.sound"})

# Default calibrated logistic weights (zero-VRAM deterministic proxy motivated by GwenLaya v4 §3.10).
# Higher score -> higher predicted probability that candidate passes hidden verification tests.
_CALIB_INTERCEPT: float = -1.25
_CALIB_W_AST_CLEAN: float = 1.40
_CALIB_W_ORACLE_PASS: float = 2.60
_CALIB_W_STMT_LOCK: float = 0.85
_CALIB_W_NEG_ENERGY: float = 0.90
_CALIB_W_LOG_CONF: float = 0.75


@dataclass(frozen=True)
class GwayaModelTierSpec:
    """Immutable metadata and audited benchmark envelope for one GWAYA serving tier."""

    tier_id: str
    family: str
    ollama_tag: str
    hf_backbone: str
    param_billions: float
    quantization: str
    est_vram_mib_4096: int
    evidence_status: str  # "measured_e16" | "exploratory_gwenlaya_v4"
    mbpp_raw_pct: float | None
    mbpp_loop_pct: float | None
    gate_precision_pct: float | None
    note: str


GWAYA_MODEL_TIERS: dict[str, GwayaModelTierSpec] = {
    "gwaya-lite-1.5b": GwayaModelTierSpec(
        tier_id="gwaya-lite-1.5b",
        family="gwaya-lite-qwen2.5-coder",
        ollama_tag="qwen2.5-coder:1.5b",
        hf_backbone="Qwen/Qwen2.5-Coder-1.5B-Instruct",
        param_billions=1.54,
        quantization="Q4_K_M",
        est_vram_mib_4096=1850,
        evidence_status="measured_e16",
        mbpp_raw_pct=64.59,
        mbpp_loop_pct=73.15,
        gate_precision_pct=92.61,
        note="E16 T4 n=257: +8.56 pt (22 gained / 0 lost, McNemar p=4.77e-7). E15 RFT+loop: 73.93%.",
    ),
    "gwaya-lite-3b": GwayaModelTierSpec(
        tier_id="gwaya-lite-3b",
        family="gwaya-lite-qwen2.5-coder",
        ollama_tag="qwen2.5-coder:3b",
        hf_backbone="Qwen/Qwen2.5-Coder-3B-Instruct",
        param_billions=3.09,
        quantization="Q4_K_M",
        est_vram_mib_4096=3100,
        evidence_status="measured_e16",
        mbpp_raw_pct=72.76,
        mbpp_loop_pct=80.16,
        gate_precision_pct=92.79,
        note="E16 T4 n=257: +7.39 pt (19 gained / 0 lost, McNemar p=3.81e-6). Sweet spot under T4 headroom.",
    ),
    "gwaya-lite-7b": GwayaModelTierSpec(
        tier_id="gwaya-lite-7b",
        family="gwaya-lite-qwen2.5-coder",
        ollama_tag="qwen2.5-coder:7b-instruct",
        hf_backbone="Qwen/Qwen2.5-Coder-7B-Instruct",
        param_billions=7.62,
        quantization="Q4_K_M",
        est_vram_mib_4096=5800,
        evidence_status="measured_e16",
        mbpp_raw_pct=81.71,
        mbpp_loop_pct=85.60,
        gate_precision_pct=94.83,
        note="E16 T4 n=257: +3.89 pt (10 gained / 0 lost, McNemar p=1.95e-3). Fits inside 6656 MiB at ctx 4096.",
    ),
    "gwenlaya-v4-4b": GwayaModelTierSpec(
        tier_id="gwenlaya-v4-4b",
        family="gwenlaya-v4-qwen3.5",
        ollama_tag="qwen3.5:4b",
        hf_backbone="Qwen/Qwen3.5-4B",
        param_billions=4.0,
        quantization="Q4_K_M",
        est_vram_mib_4096=3600,
        evidence_status="exploratory_gwenlaya_v4",
        mbpp_raw_pct=None,
        mbpp_loop_pct=None,
        gate_precision_pct=None,
        note="Opt-in GwenLaya v4 slot; fresh F Python+math 42.7% (bf16 TPU, exploratory, Q4_K_M not yet calibrated).",
    ),
    "gwenlaya-v4-9b": GwayaModelTierSpec(
        tier_id="gwenlaya-v4-9b",
        family="gwenlaya-v4-qwen3.5",
        ollama_tag="qwen3.5:9b",
        hf_backbone="Qwen/Qwen3.5-9B",
        param_billions=9.0,
        quantization="Q4_K_M",
        est_vram_mib_4096=6900,
        evidence_status="exploratory_gwenlaya_v4",
        mbpp_raw_pct=None,
        mbpp_loop_pct=None,
        gate_precision_pct=None,
        note="Opt-in GwenLaya v4 slot; fresh F Python+math 47.2% (bf16 TPU, exploratory); pause governor on T4.",
    ),
}


@dataclass(frozen=True)
class GwayaStage0Verdict:
    """Fail-closed Stage-0 GWAYA verification verdict for a JEPA-X^2 candidate."""

    schema: str
    language: str
    verdict: str  # "VERIFIED" | "REJECTED_PLACEHOLDER" | "REJECTED_STATEMENT_DRIFT" | "REJECTED_AXIOM" | "REJECTED_ORACLE" | "UNVERIFIED_MISSING_ORACLE" | "UNVERIFIED_UNSUPPORTED_LANGUAGE"
    accepted: bool
    is_ast_clean: bool
    statement_locked: bool
    oracle_passed: bool | None
    penalty_energy: float
    calibrated_accept_prob: float
    violations: tuple[str, ...]
    candidate_sha256: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["violations"] = list(self.violations)
        return payload


@dataclass(frozen=True)
class GwayaJepaX2Plan:
    """VRAM-aware execution plan pairing a JEPA-X^2 specialist with a GWAYA tier & A3 loop."""

    schema: str
    primary_adapter_id: str
    domain: str
    routing_mode: str
    certified_directly_from_e8: bool
    selected_tier_id: str
    selected_ollama_tag: str
    selected_hf_backbone: str
    est_vram_mib_4096: int
    vram_headroom_after_load_mib: int
    max_repair_rounds: int
    avoid_blind_cascade: bool
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@lru_cache(maxsize=1)
def _load_vendored_auditor_class() -> Any | None:
    """Load `ZeroStubAudit` from pinned `third_party/gwaya/ast_audit.py` without mutating sys.path."""
    repo_root = Path(__file__).resolve().parents[3]
    audit_path = repo_root / "third_party" / "gwaya" / "ast_audit.py"
    if not audit_path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_hivemind_vendored_gwaya_ast_audit", audit_path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return getattr(module, "ZeroStubAudit", None)


def _normalize_language(language: str) -> str:
    raw = (language or "").strip().lower()
    aliases = {"py": "python", "lean": "lean4", "rs": "rust", "c++": "cpp", "cc": "cpp", "golang": "go"}
    return aliases.get(raw, raw)


def _extract_decl_name(language: str, text: str) -> str | None:
    pattern = {
        "lean4": _LEAN_DECL_RE,
        "python": _PY_DECL_RE,
        "rust": _RUST_DECL_RE,
    }.get(language)
    if pattern is None:
        return None
    match = pattern.search(text or "")
    return match.group(1) if match else None


def _check_statement_lock(language: str, code: str, expected_signature: str | None) -> tuple[bool, str | None]:
    if not expected_signature or not expected_signature.strip():
        return True, None
    expected_name = _extract_decl_name(language, expected_signature)
    if expected_name is not None:
        if language == "lean4":
            found = set(_LEAN_DECL_RE.findall(code))
        elif language == "python":
            found = set(_PY_DECL_RE.findall(code))
        else:
            found = set(_RUST_DECL_RE.findall(code))
        if expected_name not in found:
            return False, f"Statement drift: expected {language} declaration '{expected_name}' not found."
        return True, None
    compact_expected = " ".join(expected_signature.split())
    compact_code = " ".join(code.split())
    if compact_expected not in compact_code:
        return False, "Statement drift: expected signature snippet missing from candidate."
    return True, None


def _sigmoid(x: float) -> float:
    clamped = max(-30.0, min(30.0, float(x)))
    return 1.0 / (1.0 + math.exp(-clamped))


def compute_laya_calibrated_score(
    *,
    is_ast_clean: bool,
    oracle_passed: bool | None,
    statement_locked: bool,
    energy_score: float | None = None,
    confidence: float | None = None,
) -> float:
    """Compute a zero-VRAM logistic acceptance probability (GwenLaya v4 rev 3.10 finding).

    Returns a probability strictly in `[0.0, 1.0]`. Rejects NaN/Inf inputs fail-closed.
    """
    logit = _CALIB_INTERCEPT
    logit += _CALIB_W_AST_CLEAN if is_ast_clean else -4.0
    logit += _CALIB_W_STMT_LOCK if statement_locked else -4.0
    if oracle_passed is True:
        logit += _CALIB_W_ORACLE_PASS
    elif oracle_passed is False:
        logit -= _CALIB_W_ORACLE_PASS
    if energy_score is not None:
        if not math.isfinite(float(energy_score)):
            raise ValueError("energy_score must be finite")
        bounded_e = max(-10.0, min(10.0, float(energy_score)))
        logit += _CALIB_W_NEG_ENERGY * (-bounded_e)
    if confidence is not None:
        c_val = float(confidence)
        if not math.isfinite(c_val) or not (0.0 <= c_val <= 1.0):
            raise ValueError("confidence must be a finite probability in [0, 1]")
        eps = 1e-4
        c_clip = max(eps, min(1.0 - eps, c_val))
        logit += _CALIB_W_LOG_CONF * math.log(c_clip / (1.0 - c_clip))
    return round(_sigmoid(logit), 6)


def run_gwaya_ast_audit(code: str, language: str) -> tuple[bool, list[str]]:
    """Run deterministic multi-language GWAYA AST anti-placeholder inspection."""
    lang = _normalize_language(language)
    if lang not in SUPPORTED_GWAYA_LANGUAGES:
        return False, [f"Unsupported GWAYA audit language: '{language}'."]
    if not (code or "").strip():
        return False, ["Candidate source code is empty."]

    violations: list[str] = []
    auditor_cls = _load_vendored_auditor_class()
    if auditor_cls is None:
        return False, ["Vendored third_party/gwaya/ast_audit.py unavailable (fail-closed)."]

    if lang == "python":
        for msg in inspect_python_ast_anti_stub(code):
            if msg not in violations:
                violations.append(msg)
        vendored = auditor_cls.audit_python_code(code)
        for msg in vendored.violations:
            if msg not in violations:
                violations.append(msg)
    elif lang == "lean4":
        violations.extend(auditor_cls.audit_lean_code(code).violations)
    elif lang == "rust":
        violations.extend(auditor_cls.audit_rust_code(code).violations)
    elif lang == "cpp":
        violations.extend(auditor_cls.audit_cpp_code(code).violations)
    elif lang == "go":
        violations.extend(auditor_cls.audit_go_code(code).violations)

    return len(violations) == 0, violations


def check_lean_standard_axioms(code: str) -> list[str]:
    """Reject inline custom `axiom` declarations in Lean 4 candidates (GWAYA axiom law)."""
    bad: list[str] = []
    for name in _NON_STD_LEAN_AXIOM_RE.findall(code or ""):
        if name not in _STD_LEAN_AXIOMS:
            bad.append(f"Non-standard inline Lean 4 axiom declaration forbidden: '{name}'.")
    return bad


def evaluate_gwaya_stage0_gate(
    code: str,
    language: str,
    *,
    expected_signature: str | None = None,
    oracle_passed: bool | None = None,
    energy_score: float | None = None,
    confidence: float | None = None,
) -> GwayaStage0Verdict:
    """Apply GWAYA fail-closed verification: Avail && ASTAudit && StmtLock && AxiomLaw && Oracle."""
    lang = _normalize_language(language)
    digest = hashlib.sha256((code or "").encode("utf-8")).hexdigest()

    if lang not in SUPPORTED_GWAYA_LANGUAGES:
        return GwayaStage0Verdict(
            schema=GWAYA_JEPA_X2_GATE_SCHEMA,
            language=lang,
            verdict="UNVERIFIED_UNSUPPORTED_LANGUAGE",
            accepted=False,
            is_ast_clean=False,
            statement_locked=False,
            oracle_passed=oracle_passed,
            penalty_energy=float(MAXIMUM_PAIN_ENERGY),
            calibrated_accept_prob=0.0,
            violations=(f"Unsupported language '{language}' (expected one of {sorted(SUPPORTED_GWAYA_LANGUAGES)}).",),
            candidate_sha256=digest,
        )

    is_ast_clean, ast_violations = run_gwaya_ast_audit(code, lang)
    stmt_ok, stmt_err = _check_statement_lock(lang, code, expected_signature)
    axiom_violations = check_lean_standard_axioms(code) if lang == "lean4" else []
    all_violations = list(ast_violations)
    if stmt_err is not None:
        all_violations.append(stmt_err)
    all_violations.extend(axiom_violations)

    prob = compute_laya_calibrated_score(
        is_ast_clean=is_ast_clean and not axiom_violations,
        oracle_passed=oracle_passed,
        statement_locked=stmt_ok,
        energy_score=energy_score,
        confidence=confidence,
    )

    if not is_ast_clean:
        verdict, accepted, energy = "REJECTED_PLACEHOLDER", False, float(MAXIMUM_PAIN_ENERGY)
    elif axiom_violations:
        verdict, accepted, energy = "REJECTED_AXIOM", False, float(MAXIMUM_PAIN_ENERGY)
    elif not stmt_ok:
        verdict, accepted, energy = "REJECTED_STATEMENT_DRIFT", False, float(MAXIMUM_PAIN_ENERGY)
    elif oracle_passed is None:
        verdict, accepted, energy = "UNVERIFIED_MISSING_ORACLE", False, float(MAXIMUM_PAIN_ENERGY)
        all_violations.append("Oracle execution result missing (fail-closed: never accept without executed check).")
    elif oracle_passed is False:
        verdict, accepted, energy = "REJECTED_ORACLE", False, float(MAXIMUM_PAIN_ENERGY) * 0.5
        all_violations.append("Deterministic compiler or test oracle returned failure.")
    else:
        verdict = "VERIFIED"
        accepted = True
        energy = round(max(0.0, 1.0 - prob), 6)

    return GwayaStage0Verdict(
        schema=GWAYA_JEPA_X2_GATE_SCHEMA,
        language=lang,
        verdict=verdict,
        accepted=accepted,
        is_ast_clean=is_ast_clean,
        statement_locked=stmt_ok,
        oracle_passed=oracle_passed,
        penalty_energy=energy,
        calibrated_accept_prob=prob,
        violations=tuple(all_violations),
        candidate_sha256=digest,
    )


def select_gwaya_jepa_x2_plan(
    prompt: str,
    *,
    vram_free_mib: int = 10_500,
    min_reserve_vram_mib: int = T4_MIN_FREE_VRAM_MIB,
    prefer_edge_15b: bool = False,
    allow_exploratory_qwen35: bool = False,
    max_repair_rounds: int = 3,
) -> GwayaJepaX2Plan:
    """Pair the certified JEPA-X^2 specialist route with a VRAM-safe GWAYA tier (no blind cascade)."""
    if vram_free_mib < 0 or min_reserve_vram_mib < 0:
        raise ValueError("VRAM bounds must be non-negative")
    if not (1 <= max_repair_rounds <= 5):
        raise ValueError("max_repair_rounds must be in [1, 5]")

    route = route_jepa_x2_prompt(prompt)
    usable_mib = max(0, int(vram_free_mib) - int(min_reserve_vram_mib))
    domain = str(route.get("domain") or "multi")

    candidates = ["gwaya-lite-7b", "gwaya-lite-3b", "gwaya-lite-1.5b"]
    if allow_exploratory_qwen35:
        candidates = ["gwenlaya-v4-9b", "gwaya-lite-7b", "gwenlaya-v4-4b", "gwaya-lite-3b", "gwaya-lite-1.5b"]
    if prefer_edge_15b:
        candidates = ["gwaya-lite-1.5b"]

    chosen = GWAYA_MODEL_TIERS["gwaya-lite-1.5b"]
    if domain in ("lean4", "rust_verus", "quantum", "bio", "physics", "security") and not prefer_edge_15b:
        for tid in candidates:
            spec = GWAYA_MODEL_TIERS[tid]
            if spec.est_vram_mib_4096 <= usable_mib:
                chosen = spec
                break
    elif not prefer_edge_15b:
        # Standard coding queries prefer the E16 3B sweet spot (80.16% loop, +7.39 pt) when headroom fits.
        for tid in ("gwaya-lite-3b", "gwaya-lite-1.5b"):
            spec = GWAYA_MODEL_TIERS[tid]
            if spec.est_vram_mib_4096 <= usable_mib:
                chosen = spec
                break

    headroom_after = int(vram_free_mib) - chosen.est_vram_mib_4096
    rationale = (
        f"Direct single-tier selection ({chosen.tier_id}, est {chosen.est_vram_mib_4096} MiB <= "
        f"usable {usable_mib} MiB after {min_reserve_vram_mib} MiB AGENTS.md floor) paired with "
        f"Arm A3 ({max_repair_rounds} repair rounds). Avoids blind 2B-4B-9B cascade (1.74x cost in GwenLaya v4)."
    )
    if headroom_after < min_reserve_vram_mib:
        rationale = (
            f"Tight VRAM ({vram_free_mib} MiB free); clamped to smallest tier {chosen.tier_id} "
            f"(run with OLLAMA_NUM_GPU=0 on CPU or pause background governor to preserve {min_reserve_vram_mib} MiB floor)."
        )

    return GwayaJepaX2Plan(
        schema=GWAYA_JEPA_X2_PLAN_SCHEMA,
        primary_adapter_id=str(route["primary_adapter_id"]),
        domain=domain,
        routing_mode=str(route["mode"]),
        certified_directly_from_e8=bool(route.get("certified_directly_from_e8", False)),
        selected_tier_id=chosen.tier_id,
        selected_ollama_tag=chosen.ollama_tag,
        selected_hf_backbone=chosen.hf_backbone,
        est_vram_mib_4096=chosen.est_vram_mib_4096,
        vram_headroom_after_load_mib=headroom_after,
        max_repair_rounds=max_repair_rounds,
        avoid_blind_cascade=True,
        rationale=rationale,
    )


def build_gwaya_dpo_preference_pair(
    prompt: str,
    accepted_code: str,
    rejected_code: str,
    language: str,
    *,
    expected_signature: str | None = None,
    accepted_oracle_passed: bool = True,
    rejected_oracle_passed: bool = False,
) -> dict[str, Any]:
    """Construct a verified fail-closed DPO training pair (chosen=VERIFIED, rejected=non-placeholder near-miss)."""
    chosen_v = evaluate_gwaya_stage0_gate(
        accepted_code,
        language,
        expected_signature=expected_signature,
        oracle_passed=accepted_oracle_passed,
    )
    if not chosen_v.accepted:
        raise ValueError(f"Accepted candidate failed GWAYA Stage-0 gate: {chosen_v.verdict} ({chosen_v.violations})")

    rejected_v = evaluate_gwaya_stage0_gate(
        rejected_code,
        language,
        expected_signature=expected_signature,
        oracle_passed=rejected_oracle_passed,
    )
    if rejected_v.accepted:
        raise ValueError("Rejected candidate passed GWAYA Stage-0 gate; refusing invalid DPO pair.")
    if not rejected_v.is_ast_clean:
        raise ValueError(
            "Rejected candidate is a trivial placeholder/syntax error; use real oracle-rejected near-misses for DPO."
        )
    if chosen_v.candidate_sha256 == rejected_v.candidate_sha256:
        raise ValueError("Accepted and rejected candidates are identical.")

    payload: dict[str, Any] = {
        "schema": GWAYA_DPO_PAIR_SCHEMA,
        "language": _normalize_language(language),
        "prompt": prompt,
        "chosen": accepted_code,
        "rejected": rejected_code,
        "chosen_sha256": chosen_v.candidate_sha256,
        "rejected_sha256": rejected_v.candidate_sha256,
        "rejected_verdict": rejected_v.verdict,
        "source_contract": "gwaya_failclosed_near_miss",
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["pair_sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


def summarize_gwaya_jepa_x2_models() -> dict[str, Any]:
    """Return a JSON-serializable catalog of GWAYA tiers & verified E15/E16 baselines."""
    return {
        "schema": GWAYA_JEPA_X2_MODELS_SCHEMA,
        "upstream_repo": GWAYA_UPSTREAM_REPO,
        "hf_dataset": GWAYA_HF_DATASET,
        "tier_count": len(GWAYA_MODEL_TIERS),
        "supported_languages": sorted(SUPPORTED_GWAYA_LANGUAGES),
        "t4_min_free_vram_mib": T4_MIN_FREE_VRAM_MIB,
        "tiers": [asdict(spec) for spec in GWAYA_MODEL_TIERS.values()],
    }


GWAYA_DOMAIN_VERIFY_SCHEMA: str = "hivemind.jepa_x2.gwaya_domain_verify/1"
GWAYA_SANDBOX_STATUS_SCHEMA: str = "hivemind.jepa_x2.gwaya_sandbox_status/1"


def get_gwaya_sandbox_status(*, run_probes: bool = False, allow_rlimit_fallback: bool = True) -> dict[str, Any]:
    """Return read-only Bubblewrap availability and optional containment probe status."""
    from hivemind.jepa.gwaya_sandbox import (
        PROTECTED_T4_PREFIX,
        find_bwrap_binary,
        is_bwrap_available,
        run_sandbox_containment_probes,
    )

    bwrap_bin = find_bwrap_binary()
    available = is_bwrap_available() if bwrap_bin else False
    payload: dict[str, Any] = {
        "schema": GWAYA_SANDBOX_STATUS_SCHEMA,
        "bwrap_installed": bwrap_bin is not None,
        "bwrap_available": available,
        "protected_t4_prefix": PROTECTED_T4_PREFIX,
        "recommended_isolation_mode": "bwrap" if available else "rlimit_subprocess",
        "probes": run_sandbox_containment_probes(allow_rlimit_fallback=allow_rlimit_fallback) if run_probes else None,
    }
    return payload


def evaluate_gwaya_domain_gate(
    domain: str,
    candidate: str,
    *,
    formal_statement: str = "",
    header: str = "",
    pot_program: str | None = None,
    visible_tests: list[str] | None = None,
    recommended_min_asserts: int = 4,
    expected_signature: str | None = None,
    oracle_passed: bool | None = None,
    timeout_s: float = 30.0,
    require_bwrap: bool = False,
    cascade_log_path: Path | None = None,
    task_id: str | None = None,
    turn: int = 1,
    tier: str | None = None,
) -> dict[str, Any]:
    """Unified fail-closed GWAYA post-processing dispatcher across math, lean4, and code domains.

    Routes:
      - `math` / `math_pot`: GWAYA v3.5/v3.9 Math PoT gate (`evaluate_gwaya_math_pot_gate`).
      - `lean4` / `lean`: GWAYA v3.9/v3.10 hardened Lean 4.33 kernel replay & axiom gate.
      - `python` / `rust` / `cpp` / `go`: GWAYA Stage-0 AST/anti-placeholder gate + optional
        A17 visible test-depth audit (`audit_visible_test_depth`) when `visible_tests` is given.

    When `cascade_log_path` and `task_id` are supplied, appends an auditable event to the
    live OpenWeightSplitTracker JSONL log (`open_weight_t1`/`open_weight_t2` on VERIFIED,
    `frontier` escalation recommendation on FAILED/UNVERIFIED).
    """
    from hivemind.jepa.cascade_telemetry import append_cascade_event, classify_failure_bucket
    from hivemind.jepa.gwaya_lean4_hardened_gate import evaluate_gwaya_lean4_hardened_gate
    from hivemind.jepa.gwaya_math_pot_gate import audit_visible_test_depth, evaluate_gwaya_math_pot_gate

    norm_domain = (domain or "").strip().lower()
    test_depth_report: dict[str, Any] | None = None
    failure_diag = ""

    if norm_domain in {"math", "math_pot"}:
        res = evaluate_gwaya_math_pot_gate(
            candidate,
            pot_program,
            timeout_s=min(float(timeout_s), 15.0),
            require_bwrap=bool(require_bwrap),
        )
        detail = res.to_dict()
        accepted = bool(res.verdict == "VERIFIED")
        gate_kind = "gwaya_v35_math_pot"
        verdict_label = str(res.verdict)
        failure_diag = "" if accepted else f"math {res.reason or 'rejected'}"
    elif norm_domain in {"lean4", "lean"}:
        res_l4 = evaluate_gwaya_lean4_hardened_gate(
            candidate,
            formal_statement,
            header,
            timeout_s=float(timeout_s),
            require_bwrap=bool(require_bwrap),
        )
        detail = res_l4.to_dict()
        accepted = bool(res_l4.passed)
        gate_kind = "gwaya_v39_lean4_kernel_replay"
        verdict_label = str(res_l4.status)
        if not accepted:
            flaws = " ".join(res_l4.forbidden_constructs)
            failure_diag = f"lean {res_l4.reason} {flaws} {res_l4.log}"
    elif norm_domain in SUPPORTED_GWAYA_LANGUAGES or norm_domain in {"py", "rs", "rust_verus"}:
        lang = "python" if norm_domain == "py" else ("rust" if norm_domain in {"rs", "rust_verus"} else norm_domain)
        res_s0 = evaluate_gwaya_stage0_gate(
            candidate,
            lang,
            expected_signature=expected_signature,
            oracle_passed=oracle_passed,
        )
        detail = res_s0.to_dict()
        accepted = bool(res_s0.accepted)
        gate_kind = "gwaya_stage0_ast_and_oracle"
        verdict_label = str(res_s0.verdict)
        if visible_tests is not None and lang == "python":
            td = audit_visible_test_depth(visible_tests, recommended_min_asserts=recommended_min_asserts)
            sufficient = td.nontrivial_asserts >= td.recommended_min_asserts and td.trivial_tautology_count == 0
            test_depth_report = {**td.to_dict(), "sufficient_depth": sufficient}
            if not sufficient:
                accepted = False
                verdict_label = "REJECTED_SHALLOW_TESTS"
        if not accepted:
            failure_diag = f"{lang} {verdict_label} {' '.join(res_s0.violations)}"
    else:
        raise ValueError(
            f"Unsupported GWAYA verify domain '{domain}'. Expected one of: math, lean4, python, rust, cpp, go."
        )

    failure_bucket = None if accepted else classify_failure_bucket(failure_diag)
    cascade_event: dict[str, Any] | None = None
    if cascade_log_path is not None and task_id:
        resolved_by = ("open_weight_t1" if int(turn) <= 1 else "open_weight_t2") if accepted else "frontier"
        cascade_event = append_cascade_event(
            task_id=task_id,
            domain=norm_domain,
            resolved_by=resolved_by,
            log_path=Path(cascade_log_path),
            oracle_verified=accepted,
            source="local_student_verified" if accepted else "frontier_escalation",
            tier=tier,
            turn1_failure_bucket=failure_bucket if int(turn) <= 1 else None,
            turn2_failure_bucket=failure_bucket if int(turn) > 1 else None,
        )

    return {
        "schema": GWAYA_DOMAIN_VERIFY_SCHEMA,
        "domain": norm_domain,
        "gate_kind": gate_kind,
        "accepted": accepted,
        "verdict": verdict_label,
        "escalate_to_frontier": not accepted,
        "detail": detail,
        "test_depth": test_depth_report,
        "cascade_logged": cascade_event is not None,
    }
