# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Within-cluster length-normalized DPO / SimPO objective for near-miss discrimination.

Motivated by two audited findings:
  1. Run 3 (`E_JEPAX_RUN3_TRAP_V3_CONTROL_2026-12-16.json`): raw mean log-probability achieved
     `0.7343` AUROC on CVE DPO, whereas length-normalized reference-anchored DPO reward achieved
     `0.8746` (`+0.1403` gap) because subtracting the reference removes boilerplate length bias.
  2. Rust R0 (PR #1180, `E_JEPAX2_RUST_R0_HONEST_AUROC_2026-12-17.json`): scoring `jepa_rustlm_7b_nf4_p0.pt`
     with raw mean token log-probability yielded `0.733` vs base `0.754` (`delta = -0.020`),
     showing that a generative SFT/GRPO adapter needs a targeted within-task preference objective
     to separate oracle-verified solutions from single-edit oracle-rejected near-misses.

Supports both NumPy (torch-free CPU) and PyTorch (autograd-safe, lazily imported only when a
PyTorch tensor is passed).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any, Mapping, Sequence

import numpy as np

from hivemind.jepa.gwaya_jepa_x2_bridge import evaluate_gwaya_stage0_gate

DPO_LOSS_MODES: tuple[str, ...] = ("norm_dpo", "simpo")
NEARMISS_PAIR_SCHEMA: str = "hivemind.jepa_x2.nearmiss_dpo_pair/1"


@dataclass(frozen=True)
class WithinClusterDpoPair:
    """One verified same-cluster `(chosen, rejected)` preference pair for DPO/SimPO."""

    schema: str
    cluster: str
    domain: str
    prompt: str
    chosen_id: str
    rejected_id: str
    chosen_code: str
    rejected_code: str
    chosen_family: str
    rejected_family: str
    pair_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_torch_tensor(x: Any) -> bool:
    return type(x).__module__.startswith("torch")


def _validate_loss_hparams(mode: str, beta: float, label_smoothing: float) -> None:
    if mode not in DPO_LOSS_MODES:
        raise ValueError(f"Unsupported mode '{mode}' (expected one of {DPO_LOSS_MODES}).")
    if not math.isfinite(beta) or beta <= 0.0:
        raise ValueError("beta must be finite and > 0.")
    if not math.isfinite(label_smoothing) or not (0.0 <= label_smoothing <= 0.25):
        raise ValueError("label_smoothing must be in [0.0, 0.25].")


def normalized_dpo_reward(
    mean_logp_policy: Any,
    mean_logp_ref: Any | None = None,
    *,
    beta: float = 1.0,
) -> Any:
    """Compute length-normalized implicit reward `beta * (logp_policy - logp_ref)`.

    When `mean_logp_ref is None`, returns the reference-free SimPO reward `beta * logp_policy`.
    Works with Python floats, NumPy arrays, or PyTorch tensors.
    """
    if mean_logp_ref is None:
        return beta * mean_logp_policy
    return beta * (mean_logp_policy - mean_logp_ref)


def _log_sigmoid_np(x: np.ndarray) -> np.ndarray:
    """Numerically stable `log(1 / (1 + exp(-x))) = -logaddexp(0, -x)`."""
    return -np.logaddexp(0.0, -x)


def within_cluster_dpo_loss(
    pi_pos: Any,
    pi_neg: Any,
    ref_pos: Any | None = None,
    ref_neg: Any | None = None,
    *,
    beta: float = 2.0,
    gamma: float = 0.1,
    label_smoothing: float = 0.05,
    mode: str = "norm_dpo",
) -> tuple[Any, dict[str, float]]:
    """Compute conservative length-normalized DPO (`norm_dpo`) or reference-free `simpo` loss.

    Args:
        pi_pos: Mean per-token log-prob of oracle-verified `chosen` under policy `(B,)`.
        pi_neg: Mean per-token log-prob of oracle-rejected `rejected` under policy `(B,)`.
        ref_pos: Mean per-token log-prob of `chosen` under frozen reference (required for `norm_dpo`).
        ref_neg: Mean per-token log-prob of `rejected` under frozen reference (required for `norm_dpo`).
        beta: Temperature scaling on the length-normalized reward margin.
        gamma: Target preference margin subtracted from logits (`SimPO` / margin-DPO).
        label_smoothing: Conservative DPO smoothing in `[0.0, 0.25]` for noisy near-misses.
        mode: `"norm_dpo"` or `"simpo"`.

    Returns:
        `(scalar_loss, metrics_dict)` where `scalar_loss` is autograd-enabled if inputs are torch tensors.
    """
    _validate_loss_hparams(mode, beta, label_smoothing)
    if mode == "norm_dpo" and (ref_pos is None or ref_neg is None):
        raise ValueError("mode='norm_dpo' requires both ref_pos and ref_neg.")

    if _is_torch_tensor(pi_pos):
        import torch.nn.functional as F

        pp = pi_pos.float()
        pn = pi_neg.float()
        if mode == "norm_dpo":
            assert ref_pos is not None and ref_neg is not None
            r_pos = pp - ref_pos.float()
            r_neg = pn - ref_neg.float()
        else:
            r_pos = pp
            r_neg = pn
        margins = r_pos - r_neg
        logits = float(beta) * margins - float(gamma)
        loss_vec = (
            -(1.0 - float(label_smoothing)) * F.logsigmoid(logits)
            - float(label_smoothing) * F.logsigmoid(-logits)
        )
        loss = loss_vec.mean()
        return loss, {
            "loss": float(loss.detach().item()),
            "mean_margin": float(margins.detach().mean().item()),
            "pref_acc": float((margins.detach() > 0.0).float().mean().item()),
            "mean_r_pos": float(r_pos.detach().mean().item()),
            "mean_r_neg": float(r_neg.detach().mean().item()),
        }

    pp_np = np.asarray(pi_pos, dtype=np.float64)
    pn_np = np.asarray(pi_neg, dtype=np.float64)
    if pp_np.shape != pn_np.shape or pp_np.size == 0:
        raise ValueError("pi_pos and pi_neg must be non-empty with identical shapes.")
    if mode == "norm_dpo":
        rp_np = np.asarray(ref_pos, dtype=np.float64)
        rn_np = np.asarray(ref_neg, dtype=np.float64)
        r_pos_np = pp_np - rp_np
        r_neg_np = pn_np - rn_np
    else:
        r_pos_np = pp_np
        r_neg_np = pn_np
    margins_np = r_pos_np - r_neg_np
    logits_np = float(beta) * margins_np - float(gamma)
    loss_vec_np = (
        -(1.0 - float(label_smoothing)) * _log_sigmoid_np(logits_np)
        - float(label_smoothing) * _log_sigmoid_np(-logits_np)
    )
    loss_val = float(loss_vec_np.mean())
    return loss_val, {
        "loss": loss_val,
        "mean_margin": float(margins_np.mean()),
        "pref_acc": float((margins_np > 0.0).mean()),
        "mean_r_pos": float(r_pos_np.mean()),
        "mean_r_neg": float(r_neg_np.mean()),
    }


def _candidate_label(row: Mapping[str, Any]) -> int:
    if "label" in row:
        return 1 if int(row["label"]) == 1 else 0
    return 1 if bool(row.get("passed")) else 0


def build_within_cluster_preference_pairs(
    candidates: Sequence[Mapping[str, Any]],
    *,
    domain: str = "generic",
    max_pairs_per_cluster: int = 16,
    language: str | None = None,
) -> tuple[list[WithinClusterDpoPair], dict[str, int]]:
    """Pair oracle-verified positives with oracle-rejected near-misses STRICTLY inside each cluster.

    Rejects trivial placeholders (via GWAYA Stage-0 AST audit) whenever `language` is provided.
    Never pairs candidates across different tasks so training cannot exploit topic shortcuts.
    """
    if max_pairs_per_cluster < 1:
        raise ValueError("max_pairs_per_cluster must be >= 1")

    by_cluster: dict[str, tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]] = {}
    dropped_placeholders = 0
    dropped_empty = 0

    for idx, row in enumerate(candidates):
        code = str(row.get("code") or row.get("body") or "")
        if not code.strip():
            dropped_empty += 1
            continue
        if language is not None:
            verdict = evaluate_gwaya_stage0_gate(code, language, oracle_passed=bool(_candidate_label(row)))
            if not verdict.is_ast_clean:
                dropped_placeholders += 1
                continue
        cluster = str(row.get("cluster") or row.get("task_id") or "").strip()
        if not cluster:
            dropped_empty += 1
            continue
        pos_list, neg_list = by_cluster.setdefault(cluster, ([], []))
        enriched = dict(row)
        enriched.setdefault("id", f"{cluster}_row_{idx}")
        if _candidate_label(row) == 1:
            pos_list.append(enriched)
        else:
            neg_list.append(enriched)

    pairs: list[WithinClusterDpoPair] = []
    skipped_unpaired_clusters = 0
    for cluster in sorted(by_cluster):
        pos_list, neg_list = by_cluster[cluster]
        if not pos_list or not neg_list:
            skipped_unpaired_clusters += 1
            continue
        pos_sorted = sorted(pos_list, key=lambda r: str(r["id"]))
        neg_sorted = sorted(neg_list, key=lambda r: str(r["id"]))
        emitted = 0
        # Interleave round-robin so every positive & negative gets balanced coverage under the cap
        n_neg = len(neg_sorted)
        for p_idx, p_row in enumerate(pos_sorted):
            for offset in range(n_neg):
                if emitted >= max_pairs_per_cluster:
                    break
                n_row = neg_sorted[(p_idx + offset) % n_neg]
                c_code = str(p_row.get("code") or p_row.get("body") or "")
                r_code = str(n_row.get("code") or n_row.get("body") or "")
                if c_code.strip() == r_code.strip():
                    continue
                core = {
                    "cluster": cluster,
                    "domain": domain,
                    "chosen_id": str(p_row["id"]),
                    "rejected_id": str(n_row["id"]),
                    "chosen_code": c_code,
                    "rejected_code": r_code,
                }
                digest = hashlib.sha256(json.dumps(core, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
                pairs.append(
                    WithinClusterDpoPair(
                        schema=NEARMISS_PAIR_SCHEMA,
                        cluster=cluster,
                        domain=domain,
                        prompt=str(p_row.get("prompt") or n_row.get("prompt") or ""),
                        chosen_id=str(p_row["id"]),
                        rejected_id=str(n_row["id"]),
                        chosen_code=c_code,
                        rejected_code=r_code,
                        chosen_family=str(p_row.get("family") or "pos"),
                        rejected_family=str(n_row.get("family") or "neg"),
                        pair_sha256=digest,
                    )
                )
                emitted += 1
            if emitted >= max_pairs_per_cluster:
                break

    stats = {
        "input_candidates": len(candidates),
        "dropped_empty": dropped_empty,
        "dropped_placeholders": dropped_placeholders,
        "clusters_seen": len(by_cluster),
        "skipped_unpaired_clusters": skipped_unpaired_clusters,
        "pairs_emitted": len(pairs),
    }
    return pairs, stats


def split_clusters_disjoint(
    items: Sequence[Any],
    *,
    val_fraction: float = 0.25,
    min_val_clusters: int = 1,
    seed: int = 20261217,
    cluster_key: str = "cluster",
) -> tuple[list[Any], list[Any], dict[str, int]]:
    """Deterministically split items into train/val with ZERO cluster overlap (order-invariant)."""
    if not (0.0 < val_fraction < 1.0):
        raise ValueError("val_fraction must be strictly in (0, 1).")

    def _get_cluster(obj: Any) -> str:
        if isinstance(obj, Mapping):
            return str(obj[cluster_key])
        return str(getattr(obj, cluster_key))

    clusters = sorted({_get_cluster(it) for it in items})
    if len(clusters) < 2:
        raise ValueError(f"Need at least 2 distinct clusters to split train/val, got {len(clusters)}.")
    ordered = sorted(
        clusters,
        key=lambda c: hashlib.sha256(f"{seed}:{c}".encode("utf-8")).hexdigest(),
    )
    n_val = max(min_val_clusters, int(round(len(clusters) * float(val_fraction))))
    if n_val >= len(clusters):
        raise ValueError(
            f"Cannot reserve {n_val} validation clusters from only {len(clusters)} total clusters."
        )
    val_set = set(ordered[:n_val])
    train_items = [it for it in items if _get_cluster(it) not in val_set]
    val_items = [it for it in items if _get_cluster(it) in val_set]
    meta = {
        "total_clusters": len(clusters),
        "train_clusters": len(clusters) - n_val,
        "val_clusters": n_val,
        "train_items": len(train_items),
        "val_items": len(val_items),
    }
    return train_items, val_items, meta
