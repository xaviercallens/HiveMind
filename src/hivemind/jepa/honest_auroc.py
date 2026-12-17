# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Torch-free Honest AUROC Contract: tie-aware Mann-Whitney U, paired bootstrap CI & dedup.

Implements the HiveMind honest-AUROC measurement standard enforced across all JEPA-X^2
campaigns (`N >= 48` deduplicated held-out pairs: `>= 24` oracle-verified positives and
`>= 24` real oracle-rejected near-misses, char 5-gram Jaccard `< 0.85`, 10,000-resample
95% bootstrap CI, paired warm-start baseline vs treatment `delta_auroc`).

Convention: higher **score** = more likely to be **positive** (valid). When callers hold
JEPA **energy** (lower = valid), pass `negate_scores=True` or `-energy`.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping, Sequence

import numpy as np

HONEST_AUROC_RECEIPT_SCHEMA: str = "hivemind.jepa_x2.honest_auroc_receipt/1"
DEFAULT_MIN_PAIRS: int = 48
DEFAULT_MIN_PER_CLASS: int = 24
DEFAULT_MAX_JACCARD: float = 0.85
DEFAULT_BOOTSTRAP_RESAMPLES: int = 10_000


def char_ngrams(text: str, n: int = 5) -> frozenset[str]:
    """Return canonical whitespace-normalized character n-grams for near-duplicate checks."""
    cleaned = " ".join((text or "").split()).lower()
    if not cleaned:
        return frozenset()
    if len(cleaned) <= n:
        return frozenset({cleaned})
    return frozenset(cleaned[i : i + n] for i in range(len(cleaned) - n + 1))


def jaccard_similarity(a: frozenset[str], b: frozenset[str]) -> float:
    """Compute exact Jaccard similarity in `[0.0, 1.0]` (0.0 when both sets are empty)."""
    if not a and not b:
        return 0.0
    union_len = len(a | b)
    return float(len(a & b)) / float(union_len) if union_len else 0.0


def filter_near_duplicates(
    eval_items: Sequence[Mapping[str, Any]],
    train_texts: Sequence[str],
    *,
    text_keys: Sequence[str] = ("prompt", "code"),
    max_jaccard: float = DEFAULT_MAX_JACCARD,
    ngram_n: int = 5,
) -> tuple[list[dict[str, Any]], int]:
    """Drop held-out items whose char n-gram Jaccard vs any training text is `>= max_jaccard`."""
    train_sets = [char_ngrams(t, n=ngram_n) for t in train_texts if (t or "").strip()]
    if not train_sets:
        return [dict(item) for item in eval_items], 0

    kept: list[dict[str, Any]] = []
    dropped = 0
    for item in eval_items:
        is_dup = False
        for key in text_keys:
            val = str(item.get(key) or "").strip()
            if not val:
                continue
            cand_set = char_ngrams(val, n=ngram_n)
            for tr_set in train_sets:
                if jaccard_similarity(cand_set, tr_set) >= max_jaccard:
                    is_dup = True
                    break
            if is_dup:
                break
        if is_dup:
            dropped += 1
        else:
            kept.append(dict(item))
    return kept, dropped


def exact_auroc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    """Exact tie-aware Mann-Whitney U AUROC (ties contribute 0.5)."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        raise ValueError("Both pos_scores and neg_scores must be non-empty.")
    if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(neg))):
        raise ValueError("Scores must be finite (no NaN or Inf).")

    # Vectorized exact mid-rank formula: O((n+m) log(n+m))
    combined = np.concatenate([pos, neg])
    order = np.argsort(combined, kind="mergesort")
    sorted_vals = combined[order]
    n_total = combined.size
    ranks = np.empty(n_total, dtype=np.float64)
    i = 0
    while i < n_total:
        j = i + 1
        while j < n_total and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    n_pos = pos.size
    n_neg = neg.size
    sum_pos_ranks = float(ranks[:n_pos].sum())
    u_stat = sum_pos_ranks - 0.5 * n_pos * (n_pos + 1)
    return float(u_stat / (n_pos * n_neg))


def hanley_mcneil_ci95(auroc: float, n_pos: int, n_neg: int) -> tuple[float, float]:
    """Hanley-McNeil (1982) closed-form 95% confidence interval clamped to `[0.0, 1.0]`."""
    a = max(0.0, min(1.0, float(auroc)))
    q1 = a / (2.0 - a)
    q2 = (2.0 * a * a) / (1.0 + a)
    var = (a * (1.0 - a) + (n_pos - 1) * (q1 - a * a) + (n_neg - 1) * (q2 - a * a)) / max(n_pos * n_neg, 1)
    se = math.sqrt(max(0.0, var))
    return round(max(0.0, a - 1.959964 * se), 6), round(min(1.0, a + 1.959964 * se), 6)


def bootstrap_auroc_ci(
    pos_scores: Sequence[float],
    neg_scores: Sequence[float],
    *,
    n_boot: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    ci_level: float = 0.95,
    seed: int = 20261217,
) -> dict[str, Any]:
    """Stratified percentile bootstrap CI for tie-aware AUROC."""
    if n_boot < 100:
        raise ValueError("n_boot must be >= 100")
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    point = exact_auroc(pos, neg)

    rng = np.random.default_rng(seed)
    boot_vals = np.empty(n_boot, dtype=np.float64)
    # Chunked broadcast when small enough for fast 10,000-resample execution on CPU
    if pos.size * neg.size <= 4096:
        chunk = 500
        for start in range(0, n_boot, chunk):
            end = min(n_boot, start + chunk)
            k = end - start
            ps = pos[rng.integers(0, pos.size, size=(k, pos.size))][:, :, None]
            ns = neg[rng.integers(0, neg.size, size=(k, neg.size))][:, None, :]
            wins = (ps > ns).sum(axis=(1, 2)) + 0.5 * (ps == ns).sum(axis=(1, 2))
            boot_vals[start:end] = wins / float(pos.size * neg.size)
    else:
        for b in range(n_boot):
            ps = pos[rng.integers(0, pos.size, size=pos.size)]
            ns = neg[rng.integers(0, neg.size, size=neg.size)]
            boot_vals[b] = exact_auroc(ps, ns)

    alpha = 0.5 * (1.0 - ci_level)
    lo, hi = np.quantile(boot_vals, [alpha, 1.0 - alpha])
    hm_lo, hm_hi = hanley_mcneil_ci95(point, int(pos.size), int(neg.size))
    return {
        "auroc": round(point, 6),
        "ci_level": float(ci_level),
        "ci_low": round(float(lo), 6),
        "ci_high": round(float(hi), 6),
        "hanley_mcneil_ci95": [hm_lo, hm_hi],
        "n_pos": int(pos.size),
        "n_neg": int(neg.size),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def paired_delta_auroc_ci(
    base_pos: Sequence[float],
    base_neg: Sequence[float],
    treat_pos: Sequence[float],
    treat_neg: Sequence[float],
    *,
    n_boot: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    ci_level: float = 0.95,
    seed: int = 20261217,
) -> dict[str, Any]:
    """Paired bootstrap CI for `AUROC(treatment) - AUROC(baseline)` sharing resampled indices."""
    bp = np.asarray(base_pos, dtype=np.float64)
    bn = np.asarray(base_neg, dtype=np.float64)
    tp = np.asarray(treat_pos, dtype=np.float64)
    tn = np.asarray(treat_neg, dtype=np.float64)
    if bp.shape != tp.shape or bn.shape != tn.shape:
        raise ValueError("Baseline and treatment must be aligned on identical positive/negative sample sets.")
    base_auc = exact_auroc(bp, bn)
    treat_auc = exact_auroc(tp, tn)
    delta = treat_auc - base_auc

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=np.float64)
    if bp.size * bn.size <= 4096:
        chunk = 500
        for start in range(0, n_boot, chunk):
            end = min(n_boot, start + chunk)
            k = end - start
            pi = rng.integers(0, bp.size, size=(k, bp.size))
            ni = rng.integers(0, bn.size, size=(k, bn.size))
            bps, bns = bp[pi][:, :, None], bn[ni][:, None, :]
            tps, tns = tp[pi][:, :, None], tn[ni][:, None, :]
            b_u = ((bps > bns).sum(axis=(1, 2)) + 0.5 * (bps == bns).sum(axis=(1, 2))) / float(bp.size * bn.size)
            t_u = ((tps > tns).sum(axis=(1, 2)) + 0.5 * (tps == tns).sum(axis=(1, 2))) / float(bp.size * bn.size)
            deltas[start:end] = t_u - b_u
    else:
        for b in range(n_boot):
            pi = rng.integers(0, bp.size, size=bp.size)
            ni = rng.integers(0, bn.size, size=bn.size)
            deltas[b] = exact_auroc(tp[pi], tn[ni]) - exact_auroc(bp[pi], bn[ni])

    alpha = 0.5 * (1.0 - ci_level)
    lo, hi = np.quantile(deltas, [alpha, 1.0 - alpha])
    return {
        "baseline_auroc": round(base_auc, 6),
        "treatment_auroc": round(treat_auc, 6),
        "delta_auroc": round(delta, 6),
        "ci_low": round(float(lo), 6),
        "ci_high": round(float(hi), 6),
        "significant_positive": bool(lo > 0.0),
        "n_pos": int(bp.size),
        "n_neg": int(bn.size),
        "n_boot": int(n_boot),
    }


def seal_receipt(payload: Mapping[str, Any], *, hash_key: str = "receipt_sha256") -> dict[str, Any]:
    """Return a copy of `payload` sealed with canonical SHA-256 digest."""
    out = {k: v for k, v in payload.items() if k != hash_key}
    canonical = json.dumps(out, sort_keys=True, separators=(",", ":")).encode("utf-8")
    out[hash_key] = hashlib.sha256(canonical).hexdigest()
    return out
