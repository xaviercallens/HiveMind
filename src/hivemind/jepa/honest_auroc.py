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
    """Return canonical whitespace-normalized character n-grams for near-duplicate checks.

    Raises `ValueError` when the n-gram size `n` is smaller than 1.
    """
    if n < 1:
        raise ValueError(f"n-gram size n must be >= 1, got {n}")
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


def _build_cluster_win_matrix(
    pos: np.ndarray,
    neg: np.ndarray,
    pos_clusters: Sequence[str],
    neg_clusters: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, int, int, int]:
    """Build exact `(C, C)` win and pair-count matrices indexed by sorted unique cluster IDs.

    For any multinomial cluster multiplicity vector `m in Z_{>=0}^C`, the exact tie-aware
    Mann-Whitney U AUROC on the concatenated resampled clusters equals `(m^T W m) / (m^T P m)`.
    """
    if len(pos_clusters) != pos.size or len(neg_clusters) != neg.size:
        raise ValueError("Cluster sequence lengths must match pos_scores and neg_scores.")
    p_labels = [str(c) for c in pos_clusters]
    n_labels = [str(c) for c in neg_clusters]
    unique_clusters = sorted(set(p_labels) | set(n_labels))
    c_to_idx = {c: i for i, c in enumerate(unique_clusters)}
    n_c = len(unique_clusters)
    pos_by_c: list[list[float]] = [[] for _ in range(n_c)]
    neg_by_c: list[list[float]] = [[] for _ in range(n_c)]
    for val, c in zip(pos.tolist(), p_labels):
        pos_by_c[c_to_idx[c]].append(val)
    for val, c in zip(neg.tolist(), n_labels):
        neg_by_c[c_to_idx[c]].append(val)

    wins = np.zeros((n_c, n_c), dtype=np.float64)
    pairs = np.zeros((n_c, n_c), dtype=np.float64)
    for i in range(n_c):
        if not pos_by_c[i]:
            continue
        pi = np.asarray(pos_by_c[i], dtype=np.float64)[:, None]
        for j in range(n_c):
            if not neg_by_c[j]:
                continue
            nj = np.asarray(neg_by_c[j], dtype=np.float64)[None, :]
            wins[i, j] = float((pi > nj).sum() + 0.5 * (pi == nj).sum())
            pairs[i, j] = float(pi.size * nj.size)
    n_pos_c = sum(1 for arr in pos_by_c if arr)
    n_neg_c = sum(1 for arr in neg_by_c if arr)
    return wins, pairs, n_c, n_pos_c, n_neg_c


def _power_summary(count: int, unit: str, min_required: int) -> dict[str, Any]:
    adequate = bool(count >= min_required)
    if adequate:
        note = f"Power rule met: {count} independent {unit}s >= {min_required}."
    else:
        note = (
            f"Underpowered ({unit}-level): {count} < {min_required}. "
            "CIs may be wide because candidates sharing a task are correlated; add more independent tasks."
        )
    return {
        "power_unit": unit,
        "power_min_required": int(min_required),
        "power_adequate": adequate,
        "power_note": note,
    }


def bootstrap_auroc_ci(
    pos_scores: Sequence[float],
    neg_scores: Sequence[float],
    *,
    pos_clusters: Sequence[str] | None = None,
    neg_clusters: Sequence[str] | None = None,
    n_boot: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    ci_level: float = 0.95,
    seed: int = 20261217,
    min_clusters_power: int = DEFAULT_MIN_PAIRS,
) -> dict[str, Any]:
    """Percentile bootstrap CI for tie-aware AUROC (cluster-level when clusters are supplied)."""
    if n_boot < 100:
        raise ValueError("n_boot must be >= 100")
    if (pos_clusters is None) != (neg_clusters is None):
        raise ValueError("Provide both pos_clusters and neg_clusters, or neither.")
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    point = exact_auroc(pos, neg)
    rng = np.random.default_rng(seed)
    alpha = 0.5 * (1.0 - ci_level)
    hm_lo, hm_hi = hanley_mcneil_ci95(point, int(pos.size), int(neg.size))

    if pos_clusters is not None and neg_clusters is not None:
        wins, pairs, n_c, n_pos_c, n_neg_c = _build_cluster_win_matrix(pos, neg, pos_clusters, neg_clusters)
        if n_c == 1:
            valid_vals = np.asarray([point], dtype=np.float64)
            skipped = 0
        else:
            probs = np.full(n_c, 1.0 / float(n_c), dtype=np.float64)
            mult = rng.multinomial(n_c, probs, size=n_boot).astype(np.float64)
            num = np.einsum("bi,ij,bj->b", mult, wins, mult)
            den = np.einsum("bi,ij,bj->b", mult, pairs, mult)
            keep = den > 0.0
            valid_vals = num[keep] / den[keep]
            skipped = int(n_boot - valid_vals.size)
        if valid_vals.size == 0:
            lo, hi = point, point
        else:
            lo, hi = (float(x) for x in np.quantile(valid_vals, [alpha, 1.0 - alpha]))
        return {
            "auroc": round(point, 6),
            "ci_level": float(ci_level),
            "ci_low": round(lo, 6),
            "ci_high": round(hi, 6),
            "hanley_mcneil_ci95": [hm_lo, hm_hi],
            "bootstrap_unit": "cluster",
            "n_pos": int(pos.size),
            "n_neg": int(neg.size),
            "n_clusters": int(n_c),
            "n_pos_clusters": int(n_pos_c),
            "n_neg_clusters": int(n_neg_c),
            "n_boot": int(n_boot),
            "valid_boot_draws": int(valid_vals.size),
            "skipped_degenerate_draws": int(skipped),
            "seed": int(seed),
            **_power_summary(n_c, "cluster", min_clusters_power),
        }

    boot_vals = np.empty(n_boot, dtype=np.float64)
    if pos.size * neg.size <= 4096:
        chunk = 500
        for start in range(0, n_boot, chunk):
            end = min(n_boot, start + chunk)
            k = end - start
            ps = pos[rng.integers(0, pos.size, size=(k, pos.size))][:, :, None]
            ns = neg[rng.integers(0, neg.size, size=(k, neg.size))][:, None, :]
            wins_arr = (ps > ns).sum(axis=(1, 2)) + 0.5 * (ps == ns).sum(axis=(1, 2))
            boot_vals[start:end] = wins_arr / float(pos.size * neg.size)
    else:
        for b in range(n_boot):
            ps = pos[rng.integers(0, pos.size, size=pos.size)]
            ns = neg[rng.integers(0, neg.size, size=neg.size)]
            boot_vals[b] = exact_auroc(ps, ns)

    lo, hi = (float(x) for x in np.quantile(boot_vals, [alpha, 1.0 - alpha]))
    n_items = int(pos.size + neg.size)
    return {
        "auroc": round(point, 6),
        "ci_level": float(ci_level),
        "ci_low": round(lo, 6),
        "ci_high": round(hi, 6),
        "hanley_mcneil_ci95": [hm_lo, hm_hi],
        "bootstrap_unit": "item",
        "n_pos": int(pos.size),
        "n_neg": int(neg.size),
        "n_clusters": n_items,
        "n_boot": int(n_boot),
        "valid_boot_draws": int(n_boot),
        "skipped_degenerate_draws": 0,
        "seed": int(seed),
        **_power_summary(n_items, "item", min_clusters_power),
    }


def paired_delta_auroc_ci(
    base_pos: Sequence[float],
    base_neg: Sequence[float],
    treat_pos: Sequence[float],
    treat_neg: Sequence[float],
    *,
    pos_clusters: Sequence[str] | None = None,
    neg_clusters: Sequence[str] | None = None,
    n_boot: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    ci_level: float = 0.95,
    seed: int = 20261217,
    min_clusters_power: int = DEFAULT_MIN_PAIRS,
) -> dict[str, Any]:
    """Paired bootstrap CI for `AUROC(treatment) - AUROC(baseline)` (cluster-level when supplied)."""
    if (pos_clusters is None) != (neg_clusters is None):
        raise ValueError("Provide both pos_clusters and neg_clusters, or neither.")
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
    alpha = 0.5 * (1.0 - ci_level)

    if pos_clusters is not None and neg_clusters is not None:
        w_base, pairs, n_c, _, _ = _build_cluster_win_matrix(bp, bn, pos_clusters, neg_clusters)
        w_treat, _, _, _, _ = _build_cluster_win_matrix(tp, tn, pos_clusters, neg_clusters)
        if n_c == 1:
            valid_deltas = np.asarray([delta], dtype=np.float64)
            skipped = 0
        else:
            probs = np.full(n_c, 1.0 / float(n_c), dtype=np.float64)
            mult = rng.multinomial(n_c, probs, size=n_boot).astype(np.float64)
            w_diff = w_treat - w_base
            num = np.einsum("bi,ij,bj->b", mult, w_diff, mult)
            den = np.einsum("bi,ij,bj->b", mult, pairs, mult)
            keep = den > 0.0
            valid_deltas = num[keep] / den[keep]
            skipped = int(n_boot - valid_deltas.size)
        lo, hi = (
            (delta, delta)
            if valid_deltas.size == 0
            else tuple(float(x) for x in np.quantile(valid_deltas, [alpha, 1.0 - alpha]))
        )
        return {
            "baseline_auroc": round(base_auc, 6),
            "treatment_auroc": round(treat_auc, 6),
            "delta_auroc": round(delta, 6),
            "ci_low": round(lo, 6),
            "ci_high": round(hi, 6),
            "significant_positive": bool(lo > 0.0 and valid_deltas.size >= 100),
            "bootstrap_unit": "cluster",
            "n_pos": int(bp.size),
            "n_neg": int(bn.size),
            "n_clusters": int(n_c),
            "n_boot": int(n_boot),
            "valid_boot_draws": int(valid_deltas.size),
            "skipped_degenerate_draws": int(skipped),
            **_power_summary(n_c, "cluster", min_clusters_power),
        }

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

    lo, hi = (float(x) for x in np.quantile(deltas, [alpha, 1.0 - alpha]))
    n_items = int(bp.size + bn.size)
    return {
        "baseline_auroc": round(base_auc, 6),
        "treatment_auroc": round(treat_auc, 6),
        "delta_auroc": round(delta, 6),
        "ci_low": round(lo, 6),
        "ci_high": round(hi, 6),
        "significant_positive": bool(lo > 0.0),
        "bootstrap_unit": "item",
        "n_pos": int(bp.size),
        "n_neg": int(bn.size),
        "n_clusters": n_items,
        "n_boot": int(n_boot),
        "valid_boot_draws": int(n_boot),
        "skipped_degenerate_draws": 0,
        **_power_summary(n_items, "item", min_clusters_power),
    }


def seal_receipt(payload: Mapping[str, Any], *, hash_key: str = "receipt_sha256") -> dict[str, Any]:
    """Return a copy of `payload` sealed with canonical SHA-256 digest."""
    out = {k: v for k, v in payload.items() if k != hash_key}
    canonical = json.dumps(out, sort_keys=True, separators=(",", ":")).encode("utf-8")
    out[hash_key] = hashlib.sha256(canonical).hexdigest()
    return out
