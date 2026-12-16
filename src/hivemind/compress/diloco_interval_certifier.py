# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Outward-Rounded Interval Certification for DiLoCo Lattice Wire Codecs & Multi-Krum Stability.

Upgrades `hivemind.compress.diloco_certified_codec` and `hivemind.core.diloco_outer` with
mathematically sound IEEE-754 directed-rounding interval enclosures:

1. **Per-Packet Interval Audit (`certify_diloco_packet_intervals`)**:
   Verifies SHA-256 integrity, algebraic lattice membership (`Z`, `A2`, `E8`), covering-radius
   consistency, and encloses the true uncompressed worker delta norm ||Delta_k||_2 via the
   reverse triangle inequality and Higham's floating-point dot/norm error bound.
2. **EF21 Multi-Round Telescoping Envelope (`certify_ef21_telescoping_envelope`)**:
   Certifies that across T outer rounds of `DiLoCoCertifiedDeltaCodec(error_feedback=True)`,
   the cumulative compression drift ||sum_t Delta_k^(t) - sum_t Delta_hat_k^(t)||_2 equals
   the final carry norm ||e_k^(T)||_2 and does NOT grow with T.
3. **Multi-Krum Zero-Flip Interval Stability (`certify_diloco_multikrum_intervals`)**:
   Propagates every worker's certified L2 quantization radius eps_k through:
     - Pairwise Euclidean distance intervals [d_lo, d_hi] and squared-distance intervals,
     - Pairwise cosine similarity intervals [cos_lo, cos_hi] via inner-product perturbation,
     - Exact Multi-Krum order-statistic score intervals [S_i^lo, S_i^hi] (monotonicity of the
       sum of the m = K - f - 2 smallest squared distances).
   Certifies `multikrum_selection_certified = True` ONLY when max_{i in A} S_i^hi < min_{j in R} S_j^lo,
   guaranteeing ZERO survivor-set flips vs transmitting uncompressed FP32 deltas.
4. **Outer Nesterov Step Parameter-Drift Bound (`certify_diloco_outer_step_drift`)**:
   Encloses the aggregated delta error (supporting both plain mean and coordinate-wise trimmed
   mean via rearrangement inequality + Cauchy-Schwarz) and propagates exact velocity & parameter
   drift upper bounds across DiLoCo Nesterov outer steps.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np
import torch

from hivemind.compress.certified_lattice_bridge import Interval, _rd_down, _rd_up
from hivemind.compress.diloco_certified_codec import (
    CertifiedDiLoCoPacket,
    filter_certified_worker_packets,
    verify_and_decode_diloco_packet,
)

_FLOAT64_GAMMA_UNIT = 2.0 ** -52  # 2 * u_f64 (conservative Higham rounding factor)


def _higham_gamma(n: int) -> float:
    """Conservative Higham error factor gamma_n = (n * 2^-52) / (1 - n * 2^-52)."""
    nu = float(n) * _FLOAT64_GAMMA_UNIT
    if nu >= 0.25:
        raise ValueError(f"vector length {n} too large for float64 Higham bound")
    return _rd_up(nu / (1.0 - nu))


def _vec_dot_interval(a: np.ndarray, b: np.ndarray) -> Interval:
    """Outward-rounded interval enclosure of exact <a, b> using Higham Theorem 3.1."""
    va = np.asarray(a, dtype=np.float64).reshape(-1)
    vb = np.asarray(b, dtype=np.float64).reshape(-1)
    if va.shape != vb.shape or va.size == 0:
        raise ValueError("a and b must be non-empty 1D arrays of matching length")
    n = int(va.size)
    gn = _higham_gamma(n)
    dot_hat = float(np.dot(va, vb))
    abs_hat = float(np.dot(np.abs(va), np.abs(vb)))
    abs_upper = _rd_up(abs_hat / max(1.0 - gn, 1e-12))
    err = _rd_up(gn * abs_upper)
    return Interval(_rd_down(_rd_down(dot_hat - err)), _rd_up(_rd_up(dot_hat + err)))


def _vec_norm_interval(v: np.ndarray) -> Interval:
    """Outward-rounded interval enclosure of exact ||v||_2."""
    va = np.asarray(v, dtype=np.float64).reshape(-1)
    if va.size == 0:
        raise ValueError("v must be non-empty")
    gn = _higham_gamma(int(va.size))
    sq_hat = float(np.dot(va, va))
    if sq_hat == 0.0:
        return Interval(0.0, 0.0)
    sq_lo = max(0.0, _rd_down(_rd_down(sq_hat / (1.0 + gn))))
    sq_hi = _rd_up(_rd_up(sq_hat / max(1.0 - gn, 1e-12)))
    return Interval(sq_lo, sq_hi).sqrt()


def _flatten_delta_f64(delta_dict: Mapping[str, torch.Tensor]) -> np.ndarray:
    parts = [
        delta_dict[k].detach().cpu().to(torch.float64).reshape(-1).numpy()
        for k in sorted(delta_dict.keys())
    ]
    return np.concatenate(parts, axis=0)


@dataclass(frozen=True)
class DiLoCoPacketIntervalCertificate:
    """Outward-rounded interval audit certificate for one DiLoCo wire packet."""

    worker_id: str
    valid: bool
    rejection_reason: str | None
    kind: str
    scale: float
    compression_ratio_vs_fp32: float
    used_error_radius: float
    decoded_norm_interval: Interval | None
    true_norm_interval: Interval | None
    reference_error_actual: float | None
    reference_enclosure_verified: bool | None


def certify_diloco_packet_intervals(
    packet: CertifiedDiLoCoPacket,
    *,
    expected_shapes: Mapping[str, Tuple[int, ...]] | None = None,
    use_theoretical_bound: bool = False,
    reference_delta: Mapping[str, torch.Tensor] | None = None,
) -> Tuple[DiLoCoPacketIntervalCertificate, Dict[str, torch.Tensor] | None]:
    """Verify a DiLoCo wire packet fail-closed and enclose its true uncompressed L2 norm."""
    ok, reason, decoded = verify_and_decode_diloco_packet(packet, expected_shapes=expected_shapes)
    if not ok or decoded is None:
        cert = DiLoCoPacketIntervalCertificate(
            worker_id=str(getattr(packet, "worker_id", "<invalid>")),
            valid=False,
            rejection_reason=reason or "verification_failed",
            kind=str(getattr(packet, "kind", "")),
            scale=float(getattr(packet, "scale", 0.0)),
            compression_ratio_vs_fp32=0.0,
            used_error_radius=0.0,
            decoded_norm_interval=None,
            true_norm_interval=None,
            reference_error_actual=None,
            reference_enclosure_verified=None,
        )
        return cert, None

    eps = float(packet.global_l2_theoretical_bound if use_theoretical_bound else packet.global_l2_error_upper)
    if not math.isfinite(eps) or eps < 0.0 or eps > float(packet.global_l2_theoretical_bound):
        cert = DiLoCoPacketIntervalCertificate(
            worker_id=packet.worker_id,
            valid=False,
            rejection_reason="invalid_global_error_bound",
            kind=packet.kind,
            scale=packet.scale,
            compression_ratio_vs_fp32=packet.compression_ratio_vs_fp32,
            used_error_radius=eps,
            decoded_norm_interval=None,
            true_norm_interval=None,
            reference_error_actual=None,
            reference_enclosure_verified=None,
        )
        return cert, None

    flat_hat = _flatten_delta_f64(decoded)
    hat_norm = _vec_norm_interval(flat_hat)
    # Account for exact IEEE-754 float64 -> float32 cast rounding inside verify_and_decode_diloco_packet
    f32_cast_guard = _rd_up((2.0 ** -23) * hat_norm.hi)
    eff_eps = _rd_up(eps + f32_cast_guard)
    true_lo = max(0.0, _rd_down(hat_norm.lo - eff_eps))
    true_hi = _rd_up(hat_norm.hi + eff_eps)
    true_norm = Interval(true_lo, true_hi)

    ref_err: float | None = None
    ref_ok: bool | None = None
    if reference_delta is not None:
        flat_ref = _flatten_delta_f64(reference_delta)
        if flat_ref.shape != flat_hat.shape:
            raise ValueError("reference_delta flattened length does not match packet")
        ref_err = float(np.linalg.norm(flat_ref - flat_hat))
        ref_norm = float(np.linalg.norm(flat_ref))
        ref_ok = bool(ref_err <= eff_eps and true_norm.contains(ref_norm))

    cert = DiLoCoPacketIntervalCertificate(
        worker_id=packet.worker_id,
        valid=True,
        rejection_reason=None,
        kind=packet.kind,
        scale=packet.scale,
        compression_ratio_vs_fp32=packet.compression_ratio_vs_fp32,
        used_error_radius=eff_eps,
        decoded_norm_interval=hat_norm,
        true_norm_interval=true_norm,
        reference_error_actual=ref_err,
        reference_enclosure_verified=ref_ok,
    )
    return cert, decoded


@dataclass(frozen=True)
class EF21TelescopingCertificate:
    """Certified multi-round EF21 telescoping residual envelope."""

    rounds: int
    worker_id: str
    final_carry_error_upper: float
    final_theoretical_bound: float
    naive_summed_error_upper: float
    telescoping_tightening_factor: float
    actual_cumulative_drift: float | None
    telescoping_enclosure_verified: bool | None


def certify_ef21_telescoping_envelope(
    packets_over_rounds: Sequence[CertifiedDiLoCoPacket],
    *,
    uncompressed_deltas_over_rounds: Sequence[Mapping[str, torch.Tensor]] | None = None,
) -> EF21TelescopingCertificate:
    """Certify that T rounds of EF21 lattice compression obey ||sum Delta - sum Delta_hat||_2 <= eps_T."""
    if not packets_over_rounds:
        raise ValueError("packets_over_rounds must be non-empty")
    worker_id = packets_over_rounds[0].worker_id
    decoded_flats: list[np.ndarray] = []
    naive_sum = Interval(0.0, 0.0)
    f32_cast_total = Interval(0.0, 0.0)
    for pkt in packets_over_rounds:
        if pkt.worker_id != worker_id:
            raise ValueError("All packets in EF21 telescoping envelope must belong to the same worker")
        ok, reason, dec = verify_and_decode_diloco_packet(pkt)
        if not ok or dec is None:
            raise ValueError(f"Invalid packet in EF21 sequence: {reason}")
        flat_d = _flatten_delta_f64(dec)
        decoded_flats.append(flat_d)
        f32_cast_total = f32_cast_total + Interval.point(_rd_up((2.0 ** -23) * _vec_norm_interval(flat_d).hi))
        naive_sum = naive_sum + Interval.point(pkt.global_l2_error_upper)

    last_pkt = packets_over_rounds[-1]
    base_carry = max(last_pkt.global_l2_error_upper, last_pkt.ef21_carry_norm * (1.0 + 1e-12))
    final_upper = _rd_up(base_carry + f32_cast_total.hi)
    final_theo = _rd_up(float(last_pkt.global_l2_theoretical_bound) + f32_cast_total.hi)
    tightening = float(naive_sum.hi / max(final_upper, 1e-12))

    actual_drift: float | None = None
    enclosure_ok: bool | None = None
    if uncompressed_deltas_over_rounds is not None:
        if len(uncompressed_deltas_over_rounds) != len(packets_over_rounds):
            raise ValueError("uncompressed_deltas_over_rounds must match packets_over_rounds length")
        sum_true = sum(_flatten_delta_f64(d) for d in uncompressed_deltas_over_rounds)
        sum_hat = sum(decoded_flats)
        actual_drift = float(np.linalg.norm(sum_true - sum_hat))
        enclosure_ok = bool(actual_drift <= final_upper and actual_drift <= final_theo)

    return EF21TelescopingCertificate(
        rounds=len(packets_over_rounds),
        worker_id=worker_id,
        final_carry_error_upper=final_upper,
        final_theoretical_bound=final_theo,
        naive_summed_error_upper=naive_sum.hi,
        telescoping_tightening_factor=tightening,
        actual_cumulative_drift=actual_drift,
        telescoping_enclosure_verified=enclosure_ok,
    )


@dataclass(frozen=True)
class MultiKrumIntervalCertificate:
    """Interval certificate proving zero-flip Multi-Krum stability under E8/A2/Z compression."""

    total_packets: int
    valid_workers: tuple[str, ...]
    quarantined_workers: Dict[str, str]
    effective_byzantine_f: int
    num_neighbors: int
    accepted_workers: tuple[str, ...]
    rejected_workers: tuple[str, ...]
    worker_error_radii: Dict[str, float]
    krum_score_intervals: Dict[str, Interval]
    pairwise_cosine_intervals: Dict[str, Interval]
    min_accepted_peer_cosine_lower: float
    separation_margin: float
    multikrum_selection_certified: bool
    recommended_action: str


def _pairwise_cosine_interval(
    u_hat: np.ndarray,
    v_hat: np.ndarray,
    nu_hat: Interval,
    nv_hat: Interval,
    eu: float,
    ev: float,
) -> Interval:
    """Outward-rounded enclosure of cos(u, v) given ||u - u_hat|| <= eu, ||v - v_hat|| <= ev."""
    dot_iv = _vec_dot_interval(u_hat, v_hat)
    # |<u,v> - <u_hat,v_hat>| <= eu * ||v_hat|| + ev * ||u_hat|| + eu * ev
    dot_err_iv = (
        Interval.point(eu) * Interval.point(nv_hat.hi)
        + Interval.point(ev) * Interval.point(nu_hat.hi)
        + Interval.point(eu) * Interval.point(ev)
    )
    num_iv = Interval(_rd_down(dot_iv.lo - dot_err_iv.hi), _rd_up(dot_iv.hi + dot_err_iv.hi))

    nu_true = Interval(max(0.0, _rd_down(nu_hat.lo - eu)), _rd_up(nu_hat.hi + eu))
    nv_true = Interval(max(0.0, _rd_down(nv_hat.lo - ev)), _rd_up(nv_hat.hi + ev))
    denom_iv = nu_true * nv_true
    if denom_iv.lo <= 0.0:
        return Interval(-1.0, 1.0)
    raw = num_iv.div_positive(denom_iv)
    return Interval(max(-1.0, raw.lo), min(1.0, raw.hi))


def certify_diloco_multikrum_intervals(
    packets: Sequence[CertifiedDiLoCoPacket],
    *,
    max_byzantine_f: int = 1,
    expected_shapes: Mapping[str, Tuple[int, ...]] | None = None,
    use_theoretical_bound: bool = False,
) -> Tuple[MultiKrumIntervalCertificate, Dict[str, Dict[str, torch.Tensor]]]:
    """Verify packets fail-closed and certify Multi-Krum survivor stability via outward intervals."""
    if not packets:
        raise ValueError("packets must be non-empty")
    if isinstance(max_byzantine_f, bool) or not isinstance(max_byzantine_f, int) or max_byzantine_f < 0:
        raise ValueError("max_byzantine_f must be a non-negative integer")

    pkt_by_id: Dict[str, CertifiedDiLoCoPacket] = {}
    for pkt in packets:
        if pkt.worker_id in pkt_by_id:
            raise ValueError(f"Duplicate worker_id in packets: {pkt.worker_id!r}")
        pkt_by_id[pkt.worker_id] = pkt

    accepted_decoded, quarantined = filter_certified_worker_packets(
        packets, expected_shapes=expected_shapes
    )
    valid_ids = sorted(accepted_decoded.keys())
    k_valid = len(valid_ids)
    if k_valid == 0:
        raise ValueError(f"All {len(packets)} DiLoCo packets were quarantined: {quarantined}")

    flats: Dict[str, np.ndarray] = {wid: _flatten_delta_f64(accepted_decoded[wid]) for wid in valid_ids}
    norms: Dict[str, Interval] = {wid: _vec_norm_interval(flats[wid]) for wid in valid_ids}
    radii: Dict[str, float] = {
        wid: float(
            pkt_by_id[wid].global_l2_theoretical_bound
            if use_theoretical_bound
            else pkt_by_id[wid].global_l2_error_upper
        )
        for wid in valid_ids
    }

    if k_valid <= 2:
        cos_map: Dict[str, Interval] = {}
        min_cos = 1.0
        if k_valid == 2:
            w0, w1 = valid_ids[0], valid_ids[1]
            civ = _pairwise_cosine_interval(flats[w0], flats[w1], norms[w0], norms[w1], radii[w0], radii[w1])
            cos_map[f"{w0}|{w1}"] = civ
            min_cos = civ.lo
        cert = MultiKrumIntervalCertificate(
            total_packets=len(packets),
            valid_workers=tuple(valid_ids),
            quarantined_workers=quarantined,
            effective_byzantine_f=0,
            num_neighbors=max(0, k_valid - 1),
            accepted_workers=tuple(valid_ids),
            rejected_workers=(),
            worker_error_radii=radii,
            krum_score_intervals={wid: Interval(0.0, 0.0) for wid in valid_ids},
            pairwise_cosine_intervals=cos_map,
            min_accepted_peer_cosine_lower=min_cos,
            separation_margin=0.0,
            multikrum_selection_certified=True,
            recommended_action="accept_certified_compressed",
        )
        return cert, accepted_decoded

    eff_f = min(max_byzantine_f, max(0, (k_valid - 3) // 2))
    m_neighbors = max(1, k_valid - eff_f - 2)

    # Exact outward-rounded pairwise squared distances & cosine intervals
    sq_dist_iv: Dict[Tuple[str, str], Interval] = {}
    sq_dist_nom: Dict[Tuple[str, str], float] = {}
    cos_iv_map: Dict[str, Interval] = {}
    cos_by_pair: Dict[Tuple[str, str], Interval] = {}

    for i_idx, wi in enumerate(valid_ids):
        for j_idx in range(i_idx + 1, k_valid):
            wj = valid_ids[j_idx]
            diff_hat = flats[wi] - flats[wj]
            d_hat_iv = _vec_norm_interval(diff_hat)
            eps_sum = _rd_up(radii[wi] + radii[wj])
            d_lo = max(0.0, _rd_down(d_hat_iv.lo - eps_sum))
            d_hi = _rd_up(d_hat_iv.hi + eps_sum)
            sq_iv = Interval(d_lo, d_hi).square()
            sq_nom = float(np.dot(diff_hat, diff_hat))
            sq_dist_iv[(wi, wj)] = sq_iv
            sq_dist_iv[(wj, wi)] = sq_iv
            sq_dist_nom[(wi, wj)] = sq_nom
            sq_dist_nom[(wj, wi)] = sq_nom

            civ = _pairwise_cosine_interval(flats[wi], flats[wj], norms[wi], norms[wj], radii[wi], radii[wj])
            cos_iv_map[f"{wi}|{wj}"] = civ
            cos_by_pair[(wi, wj)] = civ
            cos_by_pair[(wj, wi)] = civ

    # Exact Multi-Krum score intervals via order-statistic monotonicity
    krum_intervals: Dict[str, Interval] = {}
    krum_nominal: Dict[str, float] = {}
    for wi in valid_ids:
        lo_list = sorted(sq_dist_iv[(wi, wj)].lo for wj in valid_ids if wj != wi)
        hi_list = sorted(sq_dist_iv[(wi, wj)].hi for wj in valid_ids if wj != wi)
        nom_list = sorted(sq_dist_nom[(wi, wj)] for wj in valid_ids if wj != wi)
        score_lo_iv = Interval(0.0, 0.0)
        score_hi_iv = Interval(0.0, 0.0)
        for v_lo, v_hi in zip(lo_list[:m_neighbors], hi_list[:m_neighbors]):
            score_lo_iv = score_lo_iv + Interval.point(v_lo)
            score_hi_iv = score_hi_iv + Interval.point(v_hi)
        krum_intervals[wi] = Interval(max(0.0, score_lo_iv.lo), score_hi_iv.hi)
        krum_nominal[wi] = float(sum(nom_list[:m_neighbors]))

    ranked = sorted(valid_ids, key=lambda w: (krum_nominal[w], w))
    n_accept = max(1, k_valid - eff_f)
    accepted_ids = tuple(ranked[:n_accept])
    rejected_ids = tuple(ranked[n_accept:])

    if not rejected_ids:
        sep_margin = 0.0
        certified = True
    else:
        max_acc_hi = max(krum_intervals[w].hi for w in accepted_ids)
        min_rej_lo = min(krum_intervals[w].lo for w in rejected_ids)
        sep_margin = _rd_down(min_rej_lo - max_acc_hi)
        certified = bool(min_rej_lo > max_acc_hi)

    # Worst-case peer median cosine lower bound among accepted workers
    peer_cos_lowers: list[float] = []
    for wi in accepted_ids:
        other_lowers = sorted(cos_by_pair[(wi, wj)].lo for wj in accepted_ids if wj != wi)
        if other_lowers:
            peer_cos_lowers.append(other_lowers[len(other_lowers) // 2])
    min_peer_cos_lo = min(peer_cos_lowers) if peer_cos_lowers else 1.0

    action = "accept_certified_compressed" if certified else "fallback_higher_rate_or_fp32"
    cert = MultiKrumIntervalCertificate(
        total_packets=len(packets),
        valid_workers=tuple(valid_ids),
        quarantined_workers=quarantined,
        effective_byzantine_f=eff_f,
        num_neighbors=m_neighbors,
        accepted_workers=accepted_ids,
        rejected_workers=rejected_ids,
        worker_error_radii=radii,
        krum_score_intervals=krum_intervals,
        pairwise_cosine_intervals=cos_iv_map,
        min_accepted_peer_cosine_lower=min_peer_cos_lo,
        separation_margin=sep_margin,
        multikrum_selection_certified=certified,
        recommended_action=action,
    )
    return cert, accepted_decoded


@dataclass(frozen=True)
class DiLoCoOuterStepDriftCertificate:
    """Outward-rounded upper bound on DiLoCo outer Nesterov velocity and parameter drift."""

    aggregation_mode: str
    accepted_count: int
    trimmed_per_side: int
    aggregated_delta_error_upper: float
    velocity_drift_upper: float
    theta_drift_upper: float
    multikrum_selection_certified: bool


def certify_diloco_outer_step_drift(
    multikrum_cert: MultiKrumIntervalCertificate,
    *,
    outer_lr_eta: float = 0.7,
    outer_momentum_mu: float = 0.9,
    aggregation_mode: str = "trimmed_mean",
    trimmed_mean_beta: float = 0.2,
    prev_theta_drift_upper: float = 0.0,
    prev_velocity_drift_upper: float = 0.0,
) -> DiLoCoOuterStepDriftCertificate:
    """Bound ||theta_exact^(t) - theta_compressed^(t)||_2 for one DiLoCo Nesterov outer step.

    Supports both:
      - `aggregation_mode="mean"`: exact triangle inequality (1/|A|) * sum_{i in A} eps_i.
      - `aggregation_mode="trimmed_mean"`: exact rearrangement inequality + Cauchy-Schwarz
        sqrt((1 / r) * sum_{i in A} eps_i^2) where r = |A| - 2 * trim_k matches
        `FederatedLearningSecurityGuard.clip_and_aggregate_surviving_deltas` (unclipped regime).
    """
    if aggregation_mode not in ("mean", "trimmed_mean"):
        raise ValueError("aggregation_mode must be 'mean' or 'trimmed_mean'")
    if outer_lr_eta <= 0.0 or not math.isfinite(outer_lr_eta):
        raise ValueError("outer_lr_eta must be positive and finite")
    if not (0.0 <= outer_momentum_mu < 1.0) or not math.isfinite(outer_momentum_mu):
        raise ValueError("outer_momentum_mu must be in [0, 1)")
    if prev_theta_drift_upper < 0.0 or prev_velocity_drift_upper < 0.0:
        raise ValueError("previous drift bounds must be non-negative")
    if not (0.0 <= trimmed_mean_beta < 0.5):
        raise ValueError("trimmed_mean_beta must be in [0, 0.5)")

    acc = multikrum_cert.accepted_workers
    k_acc = len(acc)
    if k_acc == 0:
        raise ValueError("multikrum_cert has no accepted workers")
    eps_list = [multikrum_cert.worker_error_radii[w] for w in acc]

    trim_k = int(math.floor(trimmed_mean_beta * k_acc)) if (aggregation_mode == "trimmed_mean" and k_acc >= 4) else 0
    if 2 * trim_k >= k_acc:
        trim_k = 0

    if trim_k == 0:
        sum_iv = Interval(0.0, 0.0)
        for e in eps_list:
            sum_iv = sum_iv + Interval.point(e)
        agg_err_iv = sum_iv.div_positive(Interval.point(float(k_acc)))
    else:
        kept = float(k_acc - 2 * trim_k)
        sq_sum_iv = Interval(0.0, 0.0)
        for e in eps_list:
            sq_sum_iv = sq_sum_iv + Interval.point(e).square()
        agg_err_iv = sq_sum_iv.div_positive(Interval.point(kept)).sqrt()

    mu_iv = Interval.point(float(outer_momentum_mu))
    eta_iv = Interval.point(float(outer_lr_eta))
    v_prev_iv = Interval.point(float(prev_velocity_drift_upper))
    th_prev_iv = Interval.point(float(prev_theta_drift_upper))

    # v_drift <= mu * v_prev + agg_err
    v_drift_iv = mu_iv * v_prev_iv + agg_err_iv
    # theta_drift <= th_prev + eta * (mu * v_drift + agg_err)
    th_drift_iv = th_prev_iv + eta_iv * (mu_iv * v_drift_iv + agg_err_iv)

    return DiLoCoOuterStepDriftCertificate(
        aggregation_mode=aggregation_mode,
        accepted_count=k_acc,
        trimmed_per_side=trim_k,
        aggregated_delta_error_upper=agg_err_iv.hi,
        velocity_drift_upper=v_drift_iv.hi,
        theta_drift_upper=th_drift_iv.hi,
        multikrum_selection_certified=multikrum_cert.multikrum_selection_certified,
    )
