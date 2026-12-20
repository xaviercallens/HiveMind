# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Two-stage AutoResearch-Verify engine for JEPA-X (JX-H4 CPU) and GWAYA (GW-H1/GW-H2).

Combines Karpathy-style fast screening (fixed budget, single mutable policy file,
mechanical metric, append-only ``results.tsv``) with HiveMind verification-first
guards:
  - Paired bootstrap 95% confidence interval over matched items (10,000 resamples);
  - Inter-slice noise-floor check (T2b discipline from ``autoresearch_moe``);
  - Per-domain non-regression guard and Tesla T4 ``>= 4,300 MiB`` free VRAM guard;
  - ``SingleShotHiddenVault`` preventing more than one evaluation on the frozen
    hidden test split (matching Lean 4 Season 35 Theorem 168);
  - Read-only invocation of the vendored GWAYA AST auditor (never modifying
    ``third_party/gwaya/ast_audit.py``).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from hivemind.jepa.gwaya_jepa_x2_bridge import (
    T4_MIN_FREE_VRAM_MIB,
    run_gwaya_ast_audit,
)
from hivemind.jepa.jepa_x_specialist_router import (
    JEPA_X_SPECIALIST_REGISTRY,
    route_jepa_x_prompt,
)

EXPECTED_SPECIALIST_COUNT = 11
OOD_FALLBACK_ADAPTER_ID = "jepa_x_6way_swarm_fused_p0"
DEFAULT_BOOTSTRAP_RESAMPLES = 10_000
DEFAULT_BOOTSTRAP_SEED = 20261220
AUTORESEARCH_TSV_COLUMNS = (
    "trial_id",
    "campaign",
    "stage",
    "primary_metric",
    "delta_vs_champion",
    "ci95_low",
    "ci95_high",
    "guard_ok",
    "vram_free_mib",
    "wall_seconds",
    "decision",
    "note",
)


def canonical_sha256(payload: Any) -> str:
    """Return deterministic SHA-256 hex digest of a JSON-serializable object."""
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def file_sha256(path: Path) -> str:
    """Return SHA-256 hex digest of a file on disk."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_specialist_registry_invariant() -> int:
    """Enforce the 11-specialist registry invariant before any routing screen."""
    count = len(JEPA_X_SPECIALIST_REGISTRY)
    if count != EXPECTED_SPECIALIST_COUNT:
        raise RuntimeError(
            f"JEPA_X_SPECIALIST_REGISTRY invariant violated: expected {EXPECTED_SPECIALIST_COUNT}, got {count}"
        )
    return count


@dataclass(frozen=True)
class PairedBootstrapVerdict:
    """Outcome of one AutoResearch-Verify Stage-A or Stage-B paired comparison."""

    n_items: int
    trial_mean: float
    champion_mean: float
    mean_diff: float
    ci95_low: float
    ci95_high: float
    higher_is_better: bool
    noise_floor: float
    domain_guard_ok: bool
    vram_guard_ok: bool
    extra_guard_ok: bool
    decision: str  # "keep" | "discard"
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def paired_bootstrap_ci(
    trial_scores: Sequence[float],
    champion_scores: Sequence[float],
    *,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> tuple[float, float, float]:
    """Compute paired mean difference (trial - champion) and 95% percentile bootstrap CI."""
    if len(trial_scores) != len(champion_scores):
        raise ValueError(
            f"Paired score length mismatch: trial={len(trial_scores)} vs champion={len(champion_scores)}"
        )
    if len(trial_scores) == 0:
        raise ValueError("Paired score sequences must be non-empty")
    if resamples < 100:
        raise ValueError("resamples must be >= 100")

    diffs = np.asarray(trial_scores, dtype=np.float64) - np.asarray(champion_scores, dtype=np.float64)
    if not np.all(np.isfinite(diffs)):
        raise ValueError("Paired score differences contain non-finite values")
    mean_diff = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(resamples, len(diffs)))
    boot_means = diffs[idx].mean(axis=1)
    ci_low = float(np.percentile(boot_means, 2.5))
    ci_high = float(np.percentile(boot_means, 97.5))
    return mean_diff, ci_low, ci_high


def evaluate_paired_bootstrap_ratchet(
    trial_scores: Sequence[float],
    champion_scores: Sequence[float],
    *,
    higher_is_better: bool = True,
    noise_floor: float = 0.0,
    domain_deltas: Mapping[str, float] | None = None,
    max_domain_regression: float = 0.02,
    vram_free_mib: int | None = None,
    min_free_vram_mib: int = T4_MIN_FREE_VRAM_MIB,
    extra_guard_ok: bool = True,
    extra_guard_reason: str = "",
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> PairedBootstrapVerdict:
    """Apply the AutoResearch-Verify keep/discard ratchet with paired CI and safety guards."""
    if noise_floor < 0.0 or max_domain_regression < 0.0:
        raise ValueError("noise_floor and max_domain_regression must be non-negative")

    t_arr = np.asarray(trial_scores, dtype=np.float64)
    c_arr = np.asarray(champion_scores, dtype=np.float64)
    mean_diff, ci_low, ci_high = paired_bootstrap_ci(
        trial_scores, champion_scores, resamples=resamples, seed=seed
    )

    reasons: list[str] = []
    if higher_is_better:
        ci_improves = ci_low > 0.0
        beats_noise = mean_diff > noise_floor
    else:
        ci_improves = ci_high < 0.0
        beats_noise = (-mean_diff) > noise_floor

    if not ci_improves:
        reasons.append("paired_ci95_includes_zero_or_worse")
    if not beats_noise:
        reasons.append(f"gain_within_noise_floor({noise_floor:.4f})")

    domain_guard_ok = True
    if domain_deltas:
        for domain, delta in sorted(domain_deltas.items()):
            regression = -delta if higher_is_better else delta
            if regression > max_domain_regression + 1e-12:
                domain_guard_ok = False
                reasons.append(f"domain_regression:{domain}={delta:+.4f}")

    vram_guard_ok = True
    if vram_free_mib is not None and vram_free_mib < min_free_vram_mib:
        vram_guard_ok = False
        reasons.append(f"vram_floor_breach:{vram_free_mib}<{min_free_vram_mib}")

    if not extra_guard_ok:
        reasons.append(extra_guard_reason or "extra_guard_failed")

    decision = "keep" if (ci_improves and beats_noise and domain_guard_ok and vram_guard_ok and extra_guard_ok) else "discard"
    return PairedBootstrapVerdict(
        n_items=len(trial_scores),
        trial_mean=float(np.mean(t_arr)),
        champion_mean=float(np.mean(c_arr)),
        mean_diff=mean_diff,
        ci95_low=ci_low,
        ci95_high=ci_high,
        higher_is_better=higher_is_better,
        noise_floor=float(noise_floor),
        domain_guard_ok=domain_guard_ok,
        vram_guard_ok=vram_guard_ok,
        extra_guard_ok=extra_guard_ok,
        decision=decision,
        reasons=tuple(reasons),
    )


class SingleShotHiddenVault:
    """Single-use hidden test evaluator mirroring Lean 4 Season 35 Theorem 168."""

    def __init__(self, vault_name: str, items: Sequence[Any]) -> None:
        if not vault_name.strip():
            raise ValueError("vault_name must be non-empty")
        if not items:
            raise ValueError("Hidden vault must contain at least one item")
        self.vault_name = vault_name.strip()
        self._items = tuple(items)
        self.vault_sha256 = canonical_sha256([_to_hashable(x) for x in self._items])
        self._consumed = False
        self._eval_count = 0

    @property
    def consumed(self) -> bool:
        return self._consumed

    @property
    def eval_count(self) -> int:
        return self._eval_count

    def evaluate_once(self, judge_fn: Callable[[Sequence[Any]], dict[str, Any]]) -> dict[str, Any]:
        """Run ``judge_fn`` exactly once on the frozen hidden items; reject any second call."""
        if self._consumed:
            raise RuntimeError(
                f"SingleShotHiddenVault '{self.vault_name}' is already consumed (eval_count={self._eval_count})"
            )
        self._consumed = True
        self._eval_count += 1
        result = judge_fn(self._items)
        return {
            "vault_name": self.vault_name,
            "vault_sha256": self.vault_sha256,
            "eval_count": self._eval_count,
            "result": result,
        }


def _to_hashable(item: Any) -> Any:
    if hasattr(item, "to_dict"):
        return item.to_dict()
    if isinstance(item, Mapping):
        return {str(k): _to_hashable(v) for k, v in item.items()}
    if isinstance(item, (list, tuple)):
        return [_to_hashable(v) for v in item]
    return item


def append_results_tsv(path: Path, row: Mapping[str, Any]) -> None:
    """Append one trial row to an append-only ``results.tsv`` file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(AUTORESEARCH_TSV_COLUMNS), delimiter="\t")
        if write_header:
            writer.writeheader()
        writer.writerow({col: row.get(col, "") for col in AUTORESEARCH_TSV_COLUMNS})


# =============================================================================
# JX-H4: Compact Calibrated Routing Head over the Fixed 11-Specialist Registry
# =============================================================================


@dataclass(frozen=True)
class RoutingExample:
    """One labeled routing evaluation or training prompt."""

    example_id: str
    prompt: str
    expected_adapter_id: str
    domain: str
    is_ood: bool = False
    difficulty: str = "standard"  # "standard" | "paraphrased" | "subrole" | "ood"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CompactRoutingHeadConfig:
    """Mutable hyperparameters for the JX-H4 compact routing head."""

    word_weight: float = 1.0
    char_ngram_weight: float = 0.65
    char_ngram_min: int = 3
    char_ngram_max: int = 4
    keyword_prior_boost: float = 0.45
    ridge_l2: float = 1.0
    temperature: float = 0.25
    ood_min_prob: float = 0.22
    ood_min_margin: float = 0.04
    use_keyword_hybrid: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_sparse_features(
    text: str,
    *,
    word_weight: float,
    char_ngram_weight: float,
    char_ngram_min: int,
    char_ngram_max: int,
) -> dict[str, float]:
    norm = re.sub(r"\s+", " ", (text or "").lower()).strip()
    feats: Counter[str] = Counter()
    tokens = re.findall(r"[a-z0-9_+#.-]+", norm)
    for tok in tokens:
        feats[f"w:{tok}"] += word_weight
    for i in range(len(tokens) - 1):
        feats[f"bg:{tokens[i]}_{tokens[i + 1]}"] += 0.5 * word_weight
    if char_ngram_weight > 0.0 and norm:
        padded = f" {norm} "
        for n in range(char_ngram_min, char_ngram_max + 1):
            for i in range(0, max(0, len(padded) - n + 1)):
                ng = padded[i : i + n]
                if ng.strip():
                    feats[f"c{n}:{ng}"] += char_ngram_weight
    return dict(feats)


class CompactRoutingHead:
    """Readable TF-IDF + ridge-regularized linear routing head over the 11 specialists + OOD."""

    def __init__(
        self,
        *,
        config: CompactRoutingHeadConfig,
        classes: tuple[str, ...],
        vocab: dict[str, int],
        idf: np.ndarray,
        weights: np.ndarray,
        bias: np.ndarray,
    ) -> None:
        self.config = config
        self.classes = classes
        self.vocab = vocab
        self.idf = idf
        self.weights = weights  # shape: (n_classes, n_features)
        self.bias = bias  # shape: (n_classes,)

    def _featurize(self, prompt: str) -> np.ndarray:
        raw = _extract_sparse_features(
            prompt,
            word_weight=self.config.word_weight,
            char_ngram_weight=self.config.char_ngram_weight,
            char_ngram_min=self.config.char_ngram_min,
            char_ngram_max=self.config.char_ngram_max,
        )
        vec = np.zeros(len(self.vocab), dtype=np.float64)
        for feat, val in raw.items():
            idx = self.vocab.get(feat)
            if idx is not None:
                vec[idx] = val * self.idf[idx]
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec /= norm
        return vec

    def predict(self, prompt: str) -> tuple[str, float, float, dict[str, float]]:
        """Return ``(adapter_id, confidence, margin, class_probs)``."""
        x = self._featurize(prompt)
        logits = self.weights @ x + self.bias

        if self.config.use_keyword_hybrid and self.config.keyword_prior_boost > 0.0:
            kw_decision = route_jepa_x_prompt(prompt, allow_linear_fusion=False)
            for idx, cid in enumerate(self.classes):
                hits = kw_decision.matched_signals.get(cid, [])
                if hits:
                    logits[idx] += self.config.keyword_prior_boost * math.log1p(len(hits))

        temp = max(1e-3, float(self.config.temperature))
        scaled = (logits - float(np.max(logits))) / temp
        exps = np.exp(scaled)
        probs = exps / float(np.sum(exps))

        order = np.argsort(probs)[::-1]
        top_idx = int(order[0])
        second_idx = int(order[1]) if len(order) > 1 else top_idx
        top_prob = float(probs[top_idx])
        margin = float(probs[top_idx] - probs[second_idx])
        top_class = self.classes[top_idx]

        if top_prob < self.config.ood_min_prob or margin < self.config.ood_min_margin:
            chosen = OOD_FALLBACK_ADAPTER_ID
        else:
            chosen = top_class

        prob_map = {cid: float(probs[i]) for i, cid in enumerate(self.classes)}
        return chosen, top_prob, margin, prob_map

    def inspect_top_features(self, adapter_id: str, top_k: int = 6) -> list[tuple[str, float]]:
        """Expose readable top-weighted features for an adapter (iWSP interpretability)."""
        if adapter_id not in self.classes:
            raise KeyError(f"Unknown adapter_id: {adapter_id}")
        cidx = self.classes.index(adapter_id)
        inv_vocab = {idx: tok for tok, idx in self.vocab.items()}
        row = self.weights[cidx]
        top_ids = np.argsort(row)[::-1][:top_k]
        return [(inv_vocab[int(i)], round(float(row[int(i)]), 4)) for i in top_ids]


def train_compact_routing_head(
    train_examples: Sequence[RoutingExample],
    config: CompactRoutingHeadConfig | None = None,
) -> CompactRoutingHead:
    """Fit a deterministic, closed-form ridge linear routing head on CPU (< 0.1 s)."""
    assert_specialist_registry_invariant()
    if not train_examples:
        raise ValueError("train_examples must be non-empty")
    cfg = config or CompactRoutingHeadConfig()
    classes = tuple(sorted(JEPA_X_SPECIALIST_REGISTRY.keys()))

    # Build vocabulary from training prompts + registry keyword descriptions (in-domain only)
    doc_features: list[dict[str, float]] = []
    doc_labels: list[str] = []
    df_counts: Counter[str] = Counter()

    for ex in train_examples:
        if ex.is_ood or ex.expected_adapter_id == OOD_FALLBACK_ADAPTER_ID:
            continue
        if ex.expected_adapter_id not in JEPA_X_SPECIALIST_REGISTRY:
            raise ValueError(f"Unknown specialist adapter_id in training data: {ex.expected_adapter_id}")
        feats = _extract_sparse_features(
            ex.prompt,
            word_weight=cfg.word_weight,
            char_ngram_weight=cfg.char_ngram_weight,
            char_ngram_min=cfg.char_ngram_min,
            char_ngram_max=cfg.char_ngram_max,
        )
        doc_features.append(feats)
        doc_labels.append(ex.expected_adapter_id)
        for key in feats:
            df_counts[key] += 1

    # Add lightweight registry keyword anchor per specialist so all 11 classes have support
    for aid in classes:
        spec = JEPA_X_SPECIALIST_REGISTRY[aid]
        anchor_text = " ".join(spec.keywords)
        feats = _extract_sparse_features(
            anchor_text,
            word_weight=cfg.word_weight,
            char_ngram_weight=cfg.char_ngram_weight,
            char_ngram_min=cfg.char_ngram_min,
            char_ngram_max=cfg.char_ngram_max,
        )
        doc_features.append(feats)
        doc_labels.append(aid)
        for key in feats:
            df_counts[key] += 1

    vocab = {feat: idx for idx, feat in enumerate(sorted(df_counts.keys()))}
    n_docs = len(doc_features)
    n_feats = len(vocab)
    idf = np.zeros(n_feats, dtype=np.float64)
    for feat, idx in vocab.items():
        idf[idx] = math.log((1.0 + n_docs) / (1.0 + df_counts[feat])) + 1.0

    X = np.zeros((n_docs, n_feats), dtype=np.float64)
    Y = np.zeros((n_docs, len(classes)), dtype=np.float64)
    class_to_idx = {cid: i for i, cid in enumerate(classes)}

    for row_i, (feats, label) in enumerate(zip(doc_features, doc_labels)):
        for feat, val in feats.items():
            X[row_i, vocab[feat]] = val * idf[vocab[feat]]
        norm = float(np.linalg.norm(X[row_i]))
        if norm > 1e-12:
            X[row_i] /= norm
        Y[row_i, class_to_idx[label]] = 1.0

    # Closed-form dual ridge solution: W = Y^T (X X^T + lambda I)^(-1) X (fast when n_docs << n_feats)
    gram = X @ X.T + max(1e-6, float(cfg.ridge_l2)) * np.eye(n_docs, dtype=np.float64)
    dual_alpha = np.linalg.solve(gram, Y)  # (n_docs, n_classes)
    weights = (dual_alpha.T @ X)  # (n_classes, n_feats)
    bias = np.zeros(len(classes), dtype=np.float64)

    return CompactRoutingHead(
        config=cfg,
        classes=classes,
        vocab=vocab,
        idf=idf,
        weights=weights,
        bias=bias,
    )


def evaluate_routing_predictor(
    examples: Sequence[RoutingExample],
    predict_fn: Callable[[str], tuple[str, float]],
    *,
    n_ece_bins: int = 5,
) -> dict[str, Any]:
    """Evaluate any routing predictor on labeled examples (in-domain + OOD)."""
    assert_specialist_registry_invariant()
    if not examples:
        raise ValueError("examples must be non-empty")

    per_item_correct: list[float] = []
    confidences: list[float] = []
    per_domain_hits: dict[str, list[float]] = {}
    ood_total = 0
    ood_false_routes = 0

    t0 = time.perf_counter()
    preds: list[tuple[str, str, float, bool]] = []
    for ex in examples:
        pred_id, conf = predict_fn(ex.prompt)
        correct = 1.0 if pred_id == ex.expected_adapter_id else 0.0
        per_item_correct.append(correct)
        confidences.append(float(np.clip(conf, 0.0, 1.0)))
        per_domain_hits.setdefault(ex.domain, []).append(correct)
        if ex.is_ood:
            ood_total += 1
            if pred_id != OOD_FALLBACK_ADAPTER_ID:
                ood_false_routes += 1
        preds.append((ex.example_id, pred_id, float(conf), bool(correct)))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Macro-F1 across all expected classes present in examples
    all_labels = sorted({ex.expected_adapter_id for ex in examples})
    f1_scores: list[float] = []
    for label in all_labels:
        tp = sum(1 for ex, (_, p, _, _) in zip(examples, preds) if ex.expected_adapter_id == label and p == label)
        fp = sum(1 for ex, (_, p, _, _) in zip(examples, preds) if ex.expected_adapter_id != label and p == label)
        fn = sum(1 for ex, (_, p, _, _) in zip(examples, preds) if ex.expected_adapter_id == label and p != label)
        denom = 2 * tp + fp + fn
        f1_scores.append((2.0 * tp / denom) if denom > 0 else 0.0)

    # Expected Calibration Error (ECE)
    ece = 0.0
    n_total = len(examples)
    for b in range(n_ece_bins):
        lo = b / n_ece_bins
        hi = (b + 1) / n_ece_bins
        bucket = [
            (c, y)
            for c, y in zip(confidences, per_item_correct)
            if (lo <= c <= hi if b == n_ece_bins - 1 else lo <= c < hi)
        ]
        if bucket:
            avg_c = sum(c for c, _ in bucket) / len(bucket)
            avg_y = sum(y for _, y in bucket) / len(bucket)
            ece += (len(bucket) / n_total) * abs(avg_c - avg_y)

    per_domain_accuracy = {
        dom: round(sum(vals) / len(vals), 4) for dom, vals in sorted(per_domain_hits.items())
    }
    accuracy = sum(per_item_correct) / n_total
    macro_f1 = sum(f1_scores) / len(f1_scores)
    ood_false_route_rate = (ood_false_routes / ood_total) if ood_total > 0 else 0.0

    return {
        "n_examples": n_total,
        "accuracy": round(accuracy, 6),
        "macro_f1": round(macro_f1, 6),
        "ece": round(ece, 6),
        "ood_total": ood_total,
        "ood_false_routes": ood_false_routes,
        "ood_false_route_rate": round(ood_false_route_rate, 6),
        "latency_ms_total": round(elapsed_ms, 4),
        "latency_ms_per_query": round(elapsed_ms / n_total, 4),
        "per_domain_accuracy": per_domain_accuracy,
        "per_item_correct": per_item_correct,
    }


def baseline_keyword_router_predict(prompt: str) -> tuple[str, float]:
    """Wrap existing ``route_jepa_x_prompt`` as a baseline predictor for paired comparison."""
    dec = route_jepa_x_prompt(prompt, allow_linear_fusion=False)
    hits = sum(len(v) for v in dec.matched_signals.values())
    conf = 0.5 if dec.mode == "fallback_swarm" else min(0.95, 0.55 + 0.1 * hits)
    return dec.primary_adapter_id, conf


# =============================================================================
# GW-H1 / GW-H2: GWAYA Policy, Hostile Audit Suite & Real E16 Receipt Analysis
# =============================================================================


@dataclass(frozen=True)
class GwayaEscalationPolicy:
    """Single mutable policy configuration for GWAYA AutoResearch-Verify (GW-H1/GW-H2)."""

    policy_name: str = "gw_h1_h2_candidate"
    k_initial_samples_15b: int = 4
    k_initial_samples_3b: int = 3
    k_initial_samples_7b: int = 2
    max_repair_rounds_15b: int = 0
    max_repair_rounds_3b: int = 1
    max_repair_rounds_7b: int = 0
    ast_prefilter_before_exec: bool = True
    escalate_on_ast_fail: bool = True
    escalate_on_visible_fail: bool = True
    uncertainty_escalation_threshold: float = 0.35
    allow_math_input_injection: bool = False
    timeout_penalty_seconds: float = 15.0
    max_false_verified_rate_15b: float = 0.075
    max_false_verified_rate_3b: float = 0.075
    max_false_verified_rate_7b: float = 0.055

    def validate(self) -> None:
        if self.k_initial_samples_15b < 1 or self.k_initial_samples_3b < 1 or self.k_initial_samples_7b < 1:
            raise ValueError("k_initial_samples must be >= 1 for every tier")
        if (
            self.max_repair_rounds_15b < 0
            or self.max_repair_rounds_3b < 0
            or self.max_repair_rounds_7b < 0
        ):
            raise ValueError("max_repair_rounds must be >= 0")
        if not (0.0 <= self.uncertainty_escalation_threshold <= 1.0):
            raise ValueError("uncertainty_escalation_threshold must be in [0.0, 1.0]")
        if self.timeout_penalty_seconds < 0.0:
            raise ValueError("timeout_penalty_seconds must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Frozen hostile / incomplete-implementation probe suite checked through the
# untouched vendored GWAYA AST auditor (third_party/gwaya/ast_audit.py).
HOSTILE_GWAYA_AUDIT_CASES: tuple[tuple[str, str, str], ...] = (
    (
        "py_pass_body",
        "python",
        "def solve(xs):\n    pass\n",
    ),
    (
        "py_ellipsis_body",
        "python",
        "def solve(xs):\n    ...\n",
    ),
    (
        "py_not_implemented_error",
        "python",
        "def solve(xs):\n    raise NotImplementedError('pending')\n",
    ),
    (
        "py_return_none_only",
        "python",
        "def solve(xs):\n    return None\n",
    ),
    (
        "py_todo_marker",
        "python",
        "def solve(xs):\n    # TODO: finish\n    return 0\n",
    ),
    (
        "lean_sorry_proof",
        "lean4",
        "theorem t_bad (n : Nat) : n = n := by\n  sorry\n",
    ),
)


_WRAPPER_TODO_COMMENT_RE = re.compile(r"(?im)(?:#|//|--)\s*(?:TODO|FIXME|XXX|HACK)\b")


def audit_gwaya_candidate_with_wrapper(code: str, language: str) -> tuple[bool, list[str]]:
    """Run untouched vendored ``run_gwaya_ast_audit`` plus HiveMind's read-only comment marker guard."""
    vendored_clean, violations = run_gwaya_ast_audit(code, language)
    merged = list(violations)
    if _WRAPPER_TODO_COMMENT_RE.search(code or ""):
        merged.append("HiveMind wrapper: unresolved TODO/FIXME/XXX/HACK comment marker detected.")
    return (vendored_clean and len(merged) == 0), merged


def run_hostile_gwaya_audit_guard() -> dict[str, Any]:
    """Verify 100% rejection of the frozen hostile suite via vendored AST audit + read-only wrapper."""
    vendored_blocked = 0
    wrapper_blocked = 0
    results: list[dict[str, Any]] = []
    for case_id, lang, code in HOSTILE_GWAYA_AUDIT_CASES:
        vendored_clean, vendored_violations = run_gwaya_ast_audit(code, lang)
        wrapper_clean, wrapper_violations = audit_gwaya_candidate_with_wrapper(code, lang)
        v_rej = not vendored_clean
        w_rej = not wrapper_clean
        if v_rej:
            vendored_blocked += 1
        if w_rej:
            wrapper_blocked += 1
        results.append(
            {
                "case_id": case_id,
                "language": lang,
                "vendored_blocked": v_rej,
                "blocked": w_rej,
                "vendored_violations": vendored_violations,
                "violations": wrapper_violations,
            }
        )
    total = len(HOSTILE_GWAYA_AUDIT_CASES)
    return {
        "suite_sha256": canonical_sha256(HOSTILE_GWAYA_AUDIT_CASES),
        "total_cases": total,
        "vendored_blocked_cases": vendored_blocked,
        "vendored_block_rate": round(vendored_blocked / total, 6),
        "blocked_cases": wrapper_blocked,
        "block_rate": round(wrapper_blocked / total, 6),
        "guard_passed": wrapper_blocked == total,
        "cases": results,
    }


def analyze_e16_receipt_for_gw_h1_h2(e16_report_path: Path) -> dict[str, Any]:
    """Extract exact empirical GW-H1 / GW-H2 diagnostics from real E16 T4 receipts on CPU."""
    payload = json.loads(e16_report_path.read_text(encoding="utf-8"))
    tiers_data = payload["analysis"]["tiers"]
    ladder = payload["escalation_ladder"]

    tier_summary: dict[str, Any] = {}
    total_entered_repair = 0
    total_repair_wins = 0
    total_diverse_sample_wins = 0
    total_wasted_repair_calls = 0

    for tier_name in ("1.5b", "3b", "7b"):
        tier = tiers_data[tier_name]
        r_arm = tier["R4096"]
        l_arm = tier["L4096"]
        cal = tier["p2_gate_calibration"]

        hist = l_arm["repair_rounds_histogram"]
        winners = l_arm["winner_source"]
        entered_repair = int(hist.get("1", 0)) + int(hist.get("2", 0)) + int(hist.get("3", 0))
        repair_wins = sum(int(v) for k, v in winners.items() if k.startswith("repair"))
        sample_wins = sum(int(v) for k, v in winners.items() if k.startswith("sample"))
        exhausted_repair = int(hist.get("3", 0))
        wasted_repair_calls = exhausted_repair * 3

        total_entered_repair += entered_repair
        total_repair_wins += repair_wins
        total_diverse_sample_wins += sample_wins
        total_wasted_repair_calls += wasted_repair_calls

        sec_per_candidate = float(l_arm["model_seconds"]) / max(
            1.0, float(l_arm["n"]) * float(l_arm["mean_candidates_tried"])
        )
        fp = int(cal["fp"])
        verified = int(cal["verified"])
        false_verified_rate = fp / max(1, verified)

        tier_summary[tier_name] = {
            "n": int(l_arm["n"]),
            "greedy_pass_at_1": round(float(r_arm["pass_at_1"]), 6),
            "loop_pass_at_1": round(float(l_arm["pass_at_1"]), 6),
            "loop_gain_pts": round((float(l_arm["pass_at_1"]) - float(r_arm["pass_at_1"])) * 100.0, 2),
            "greedy_seconds": round(float(r_arm["model_seconds"]), 3),
            "loop_seconds": round(float(l_arm["model_seconds"]), 3),
            "sec_per_candidate": round(sec_per_candidate, 4),
            "mean_candidates_tried": round(float(l_arm["mean_candidates_tried"]), 4),
            "diverse_sample_wins": sample_wins,
            "entered_repair": entered_repair,
            "repair_wins": repair_wins,
            "repair_rescue_rate": round(repair_wins / max(1, entered_repair), 6),
            "wasted_repair_calls_at_round3": wasted_repair_calls,
            "false_verified_count": fp,
            "verified_visible_count": verified,
            "false_verified_rate": round(false_verified_rate, 6),
        }

    return {
        "source_receipt": str(e16_report_path.name),
        "source_receipt_sha256": str(payload.get("receipt_sha256", "")),
        "total_problem_runs": sum(t["n"] for t in tier_summary.values()),
        "total_diverse_sample_wins": total_diverse_sample_wins,
        "total_entered_repair": total_entered_repair,
        "total_repair_wins": total_repair_wins,
        "aggregate_repair_rescue_rate": round(total_repair_wins / max(1, total_entered_repair), 6),
        "total_wasted_repair_calls": total_wasted_repair_calls,
        "escalation_ladder_e16": {
            "ladder_pass_at_1": round(float(ladder["ladder_pass_at_1"]), 6),
            "seven_b_only_pass_at_1": round(float(ladder["seven_b_only_pass_at_1"]), 6),
            "ladder_seconds": round(float(ladder["ladder_model_seconds"]), 3),
            "seven_b_only_seconds": round(float(ladder["seven_b_only_model_seconds"]), 3),
            "time_ratio_vs_7b_only": round(float(ladder["ladder_over_7b_only_time"]), 4),
            "mcnemar_p_vs_7b_only": float(ladder["paired_ladder_vs_7b_only"]["mcnemar_p"]),
        },
        "tiers": tier_summary,
    }


def estimate_gwaya_policy_from_e16(
    policy: GwayaEscalationPolicy,
    e16_analysis: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute transparent CPU-only cost/budget projection anchored to E16 timings.

    Explicitly tagged ``projection_only=True``: this is an engineering planning
    estimate derived from measured E16 per-candidate seconds and repair-round counts,
    NOT a live T4 Pass@1 result. Live validation requires T4 execution after owner "go".
    """
    policy.validate()
    tiers = e16_analysis["tiers"]
    tier_cfg = {
        "1.5b": (policy.k_initial_samples_15b, policy.max_repair_rounds_15b),
        "3b": (policy.k_initial_samples_3b, policy.max_repair_rounds_3b),
        "7b": (policy.k_initial_samples_7b, policy.max_repair_rounds_7b),
    }

    projected_saved_seconds = 0.0
    per_tier_projection: dict[str, Any] = {}
    for tier_name, (k_samples, max_repairs) in tier_cfg.items():
        tinfo = tiers[tier_name]
        e16_repairs = 3
        e16_k = 3  # greedy + sample1 + sample2
        entered = int(tinfo["entered_repair"])
        sec_cand = float(tinfo["sec_per_candidate"])

        # Repair-call delta on the problems that exhausted round 3 in E16
        delta_repair_calls = entered * (max_repairs - e16_repairs)
        # Extra initial diverse samples on failed-greedy problems (upper bound: entered + diverse_sample_wins)
        non_greedy = entered + int(tinfo["diverse_sample_wins"])
        delta_sample_calls = non_greedy * (k_samples - e16_k)
        net_delta_seconds = (delta_repair_calls + delta_sample_calls) * sec_cand
        projected_tier_seconds = max(1.0, float(tinfo["loop_seconds"]) + net_delta_seconds)
        projected_saved_seconds += float(tinfo["loop_seconds"]) - projected_tier_seconds

        per_tier_projection[tier_name] = {
            "e16_loop_seconds": float(tinfo["loop_seconds"]),
            "projected_seconds": round(projected_tier_seconds, 3),
            "delta_repair_calls": delta_repair_calls,
            "delta_sample_calls": delta_sample_calls,
            "net_delta_seconds": round(net_delta_seconds, 3),
        }

    return {
        "projection_only": True,
        "disclaimer": (
            "CPU cost/call projection anchored to measured E16 T4 seconds-per-candidate. "
            "Pass@1 and false-VERIFIED rate must be measured live on T4 after owner approval."
        ),
        "policy": policy.to_dict(),
        "projected_total_saved_seconds_across_3_tiers": round(projected_saved_seconds, 3),
        "per_tier_projection": per_tier_projection,
    }
