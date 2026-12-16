# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Isometric Null-Space (ker(V_0)) E8 LoRA Compression & Certified E8 JEPA Embedding Trap Gate.

Bridges HiveMind's E8 lattice compression (`hivemind.compress.lattice_quantizer`) with JEPA-X's
algebraic zero-forgetting null-space protection (`hivemind.jepa.nullspace_jepa_rescuer`) and
lightweight CPU/Cloud Run JEPA embedding trap gates (`jepa_leanlm_lite` / Trap v3):

  1. Isometric Null-Space E8 LoRA Codec (`compress_p0_lora_in_nullspace`):
     - Naive E8 quantization of a projected LoRA factor ``A @ P_0`` injects quantization noise
       back into the protected prose subspace ``row(V_0)``, breaking algebraic zero-forgetting.
     - Instead, we extract an exact float64 orthonormal basis ``U_perp`` of ``ker(V_0)``
       (``U_perp^T U_perp = I``, ``V_0 @ U_perp = 0``), project ``C = A @ U_perp`` into the
       strictly smaller ``(d - r_0)``-dimensional null space, quantize ``C`` on ``scale * E8``
       (or ``A2`` / ``Z``), and reconstruct ``A_hat = C_hat @ U_perp^T``.
     - Simultaneous guarantees:
         (a) Exact algebraic annihilation ``||(s * B @ A_hat) @ V_0^T||_F < 1e-12`` (zero leakage).
         (b) Exact isometric error preservation ``||A_hat - A @ P_0||_F == ||C_hat - C||_F <= eps``.
         (c) Extra coordinate reduction ``(d - r_0) / d`` on top of E8's wire compression.

  2. Certified Zero-Flip E8 Embedding Trap Gate (`CertifiedE8EmbeddingTrapGate`):
     - Compresses frozen JEPA-X embeddings ``Z in R^(N x 8k)`` onto ``s * E8^k`` (~10-13x smaller
       than FP32 for slim 1 GiB Cloud Run / CPU serving).
     - Propagates the exact E8 covering-radius bound ``||z - z_hat||_2 <= eps_i <= s * sqrt(k)``
       through a linear trap head ``w^T z + b`` via outward-rounded Cauchy-Schwarz:
           ``|score(z) - score(z_hat)| <= ||w||_2 * eps_i``.
     - Emits ``CERTIFIED_TRAP`` or ``CERTIFIED_CLEAN`` only when the interval strictly clears
       the threshold, and ``ESCALATE_EXACT`` on the narrow boundary band — guaranteeing **0 false
       verdict flips** relative to exact FP32 inference (with negative-control detection when
       ``eps`` is underestimated).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any, Dict, Tuple

import numpy as np
import torch

from hivemind.compress.lattice_quantizer import (
    DECODERS,
    LATTICE_DIM,
    calibrate_scale_for_rate,
    factorised_rate_bits_per_dim,
    is_lattice_point,
    nearest_e8,
)

NULLSPACE_COVERING_RADIUS: Dict[str, float] = {
    "Z": math.sqrt(2.0),
    "A2": 1.0 / math.sqrt(3.0),
    "E8": 1.0,
}


def _rd_up(val: float, steps: int = 4) -> float:
    out = float(val)
    for _ in range(steps):
        out = math.nextafter(out, math.inf)
    return out


def _rd_down(val: float, steps: int = 4) -> float:
    out = float(val)
    for _ in range(steps):
        out = math.nextafter(out, -math.inf)
    return out


def _exact_lattice_member(kind: str, codewords: np.ndarray) -> bool:
    if not bool(np.all(is_lattice_point(kind, codewords, tol=1e-9))):
        return False
    if kind == "Z":
        return bool(np.all(codewords == np.rint(codewords)))
    if kind == "E8":
        doubled = np.rint(2.0 * codewords).astype(np.int64)
        if not bool(np.all(np.abs(2.0 * codewords - doubled) < 1e-9)):
            return False
        parities = np.mod(doubled, 2)
        return bool(np.all(parities == parities[:, :1]) and np.all(np.mod(doubled.sum(axis=1), 4) == 0))
    return True


def _packet_sha256(
    kind: str,
    scale: float,
    lora_b_shape: Tuple[int, int],
    lora_a_shape: Tuple[int, int],
    nullspace_dim: int,
    codewords: np.ndarray,
) -> str:
    h = hashlib.sha256()
    h.update(f"{kind}:{scale:.17g}:{lora_b_shape}:{lora_a_shape}:{nullspace_dim}:".encode("utf-8"))
    h.update(np.ascontiguousarray(codewords, dtype=np.float64).tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Isometric Null-Space Basis & E8 LoRA Compression
# ---------------------------------------------------------------------------


def build_nullspace_isometric_basis(
    v0: torch.Tensor,
    *,
    sv_tol: float = 1e-10,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Construct float64 orthonormal bases `(v0_ortho, u_perp)` for `row(V_0)` and `ker(V_0)`.

    Satisfies:
      - `v0_ortho @ v0_ortho.T == I_{r_eff}`
      - `u_perp.T @ u_perp == I_{d - r_eff}`
      - `v0_ortho @ u_perp == 0` (to float64 machine precision ~1e-15).
    """
    if not isinstance(v0, torch.Tensor) or v0.ndim != 2 or v0.numel() == 0 or not v0.is_floating_point():
        raise ValueError("v0 must be a non-empty 2D floating-point torch.Tensor of shape (r_0, d)")
    v64 = v0.detach().cpu().to(torch.float64)
    if not bool(torch.isfinite(v64).all().item()):
        raise ValueError("v0 must contain only finite values")

    _, svals, vh = torch.linalg.svd(v64, full_matrices=True)
    thresh = max(float(sv_tol), float(svals[0].item()) * 1e-12) if svals.numel() > 0 else float(sv_tol)
    eff_rank = int(torch.sum(svals > thresh).item())
    d = int(v64.shape[1])
    if eff_rank < 1 or eff_rank >= d:
        raise ValueError(f"v0 effective rank {eff_rank} must satisfy 1 <= rank < d={d} to have a nontrivial ker(V_0)")
    v0_ortho = vh[:eff_rank, :].contiguous()
    u_perp = vh[eff_rank:, :].T.contiguous()  # shape (d, d - eff_rank)
    return v0_ortho, u_perp


@dataclass(frozen=True)
class NullSpaceE8AdapterPacket:
    """Tamper-evident isometric ker(V_0) lattice-compressed LoRA factor packet."""

    kind: str
    scale: float
    block: int
    lora_scale: float
    lora_b_shape: Tuple[int, int]
    lora_a_shape: Tuple[int, int]
    nullspace_dim: int
    codewords_a_null: np.ndarray
    rate_bits_per_dim: float
    certified_a_fro_error_upper: float
    theoretical_a_fro_bound: float
    certified_delta_w_fro_error_upper: float
    annihilation_norm_after_decode: float
    payload_sha256: str

    @property
    def compression_ratio_vs_ambient_fp32(self) -> float:
        ambient_bits = 32.0 * self.lora_a_shape[0] * self.lora_a_shape[1]
        null_elems = self.lora_a_shape[0] * self.nullspace_dim
        wire_bits = self.rate_bits_per_dim * null_elems + 64.0
        return float(ambient_bits / max(wire_bits, 1.0))


@torch.no_grad()
def compress_p0_lora_in_nullspace(
    lora_b: torch.Tensor,
    lora_a: torch.Tensor,
    v0: torch.Tensor,
    *,
    lora_scale: float = 1.0,
    kind: str = "E8",
    scale: float | None = None,
    target_bits_per_dim: float = 2.5,
) -> Tuple[NullSpaceE8AdapterPacket, torch.Tensor, Dict[str, float]]:
    """Compress a LoRA adapter factor ``A`` inside ``ker(V_0)`` via isometric E8/A2/Z quantization.

    Returns ``(packet, a_hat_proj_f64, diagnostics)`` where ``a_hat_proj_f64 = C_hat @ U_perp^T``
    has exact zero leakage into ``row(V_0)`` (``||(lora_scale * B @ a_hat_proj) @ V_0^T||_F < 1e-12``)
    and exact isometric error bound ``||a_hat_proj - A @ P_0||_F <= certified_a_fro_error_upper``.
    """
    if kind not in DECODERS:
        raise KeyError(kind)
    if isinstance(lora_scale, bool) or not isinstance(lora_scale, (int, float)) or not math.isfinite(float(lora_scale)):
        raise ValueError("lora_scale must be a finite float")
    for name, t in (("lora_b", lora_b), ("lora_a", lora_a)):
        if not isinstance(t, torch.Tensor) or t.ndim != 2 or t.numel() == 0 or not t.is_floating_point():
            raise ValueError(f"{name} must be a non-empty 2D floating-point torch.Tensor")
        if not bool(torch.isfinite(t).all().item()):
            raise ValueError(f"{name} contains non-finite values")
    if lora_b.shape[1] != lora_a.shape[0]:
        raise ValueError("lora_b.shape[1] must equal lora_a.shape[0] (LoRA rank)")
    if lora_a.shape[1] != v0.shape[1]:
        raise ValueError("lora_a.shape[1] must equal v0.shape[1] (input feature dim)")

    b64 = lora_b.detach().cpu().to(torch.float64)
    a64 = lora_a.detach().cpu().to(torch.float64)
    v0_ortho, u_perp = build_nullspace_isometric_basis(v0)
    d_null = int(u_perp.shape[1])
    rank = int(a64.shape[0])

    # Project A into exact ker(V_0) coordinates C = A @ U_perp (shape: rank x d_null)
    c_coords = a64 @ u_perp
    flat_c = c_coords.reshape(-1)
    n_null = int(flat_c.numel())
    block = LATTICE_DIM[kind]

    if scale is not None:
        if isinstance(scale, bool) or not math.isfinite(float(scale)) or float(scale) <= 0.0:
            raise ValueError("scale must be None or a positive finite float")
        eff_scale = float(scale)
    else:
        try:
            eff_scale, _ = calibrate_scale_for_rate(kind, flat_c.to(torch.float32), target_bits_per_dim, tol=0.03)
        except ValueError:
            eff_scale = max(float(flat_c.std().item()), 1e-4)

    pad = (-n_null) % block
    flat_pad = torch.cat([flat_c, torch.zeros(pad, dtype=torch.float64)]) if pad else flat_c
    rows = flat_pad.numpy().reshape(-1, block) / eff_scale
    cw = DECODERS[kind](rows)
    q_flat = (cw * eff_scale).reshape(-1)[:n_null]
    c_hat = torch.from_numpy(q_flat.copy()).reshape(rank, d_null)
    a_hat_proj = c_hat @ u_perp.T  # exact ker(V_0) reconstruction!

    # Compare against exact unquantized projection A @ P_0 = C @ U_perp^T
    a_exact_proj = c_coords @ u_perp.T
    coord_err = float(torch.linalg.matrix_norm(c_hat - c_coords, ord="fro").item())
    ambient_err = float(torch.linalg.matrix_norm(a_hat_proj - a_exact_proj, ord="fro").item())
    isometry_discrepancy = abs(coord_err - ambient_err)

    n_blocks = int(rows.shape[0])
    a_err_hi = _rd_up(coord_err * (1.0 + 1e-13), steps=4)
    a_bound_hi = _rd_up(eff_scale * NULLSPACE_COVERING_RADIUS[kind] * math.sqrt(float(n_blocks)) * (1.0 + 1e-13), steps=4)

    # Certified Frobenius error on full effective weight delta W = lora_scale * B @ A_proj
    b_spec = float(torch.linalg.svdvals(b64).max().item())
    dw_err_bound_hi = _rd_up(abs(float(lora_scale)) * b_spec * a_err_hi * (1.0 + 1e-12), steps=4)
    dw_exact = float(lora_scale) * (b64 @ a_exact_proj)
    dw_hat = float(lora_scale) * (b64 @ a_hat_proj)
    dw_actual_err = float(torch.linalg.matrix_norm(dw_hat - dw_exact, ord="fro").item())
    annih_isometric = float(torch.linalg.matrix_norm(dw_hat @ v0_ortho.T, ord="fro").item())

    # Baseline comparison: naive ambient quantization of A @ P_0 in R^d (leaks into row(V_0)!)
    flat_amb = a_exact_proj.reshape(-1)
    pad_amb = (-flat_amb.numel()) % block
    amb_pad = torch.cat([flat_amb, torch.zeros(pad_amb, dtype=torch.float64)]) if pad_amb else flat_amb
    cw_amb = DECODERS[kind](amb_pad.numpy().reshape(-1, block) / eff_scale)
    a_naive = torch.from_numpy((cw_amb * eff_scale).reshape(-1)[: flat_amb.numel()].copy()).reshape_as(a64)
    dw_naive = float(lora_scale) * (b64 @ a_naive)
    annih_naive = float(torch.linalg.matrix_norm(dw_naive @ v0_ortho.T, ord="fro").item())

    rate = factorised_rate_bits_per_dim(kind, cw)
    b_shape = (int(b64.shape[0]), int(b64.shape[1]))
    a_shape = (int(a64.shape[0]), int(a64.shape[1]))
    digest = _packet_sha256(kind, eff_scale, b_shape, a_shape, d_null, cw)

    packet = NullSpaceE8AdapterPacket(
        kind=kind,
        scale=eff_scale,
        block=block,
        lora_scale=float(lora_scale),
        lora_b_shape=b_shape,
        lora_a_shape=a_shape,
        nullspace_dim=d_null,
        codewords_a_null=cw,
        rate_bits_per_dim=float(rate),
        certified_a_fro_error_upper=a_err_hi,
        theoretical_a_fro_bound=a_bound_hi,
        certified_delta_w_fro_error_upper=dw_err_bound_hi,
        annihilation_norm_after_decode=annih_isometric,
        payload_sha256=digest,
    )
    diagnostics = {
        "nullspace_dim": float(d_null),
        "ambient_dim": float(a64.shape[1]),
        "dimension_savings_pct": 100.0 * (1.0 - d_null / float(a64.shape[1])),
        "isometry_discrepancy": isometry_discrepancy,
        "delta_w_actual_fro_error": dw_actual_err,
        "delta_w_certified_fro_error_upper": dw_err_bound_hi,
        "annihilation_norm_isometric_e8": annih_isometric,
        "annihilation_norm_naive_ambient_e8": annih_naive,
        "leakage_reduction_factor": annih_naive / max(annih_isometric, 1e-16),
    }
    return packet, a_hat_proj, diagnostics


@torch.no_grad()
def decode_and_verify_p0_adapter_packet(
    packet: NullSpaceE8AdapterPacket,
    u_perp: torch.Tensor,
    v0_ortho: torch.Tensor,
    *,
    annihilation_tol: float = 1e-10,
) -> Tuple[bool, str | None, torch.Tensor | None]:
    """Fail-closed verifier and decoder for a ker(V_0) lattice-compressed LoRA packet."""
    if not isinstance(packet, NullSpaceE8AdapterPacket):
        return False, "invalid_packet_type", None
    if packet.kind not in DECODERS or packet.block != LATTICE_DIM[packet.kind]:
        return False, "invalid_lattice_metadata", None
    if not math.isfinite(packet.scale) or packet.scale <= 0.0:
        return False, "invalid_scale", None
    cw = np.asarray(packet.codewords_a_null, dtype=np.float64)
    if cw.ndim != 2 or cw.shape[1] != packet.block or cw.size == 0 or not bool(np.all(np.isfinite(cw))):
        return False, "invalid_codewords", None

    rank, d_amb = packet.lora_a_shape
    if tuple(u_perp.shape) != (d_amb, packet.nullspace_dim):
        return False, "nullspace_basis_shape_mismatch", None
    if cw.size < rank * packet.nullspace_dim:
        return False, "codeword_count_too_small", None

    recomputed = _packet_sha256(
        packet.kind,
        packet.scale,
        packet.lora_b_shape,
        packet.lora_a_shape,
        packet.nullspace_dim,
        cw,
    )
    if recomputed != packet.payload_sha256:
        return False, "sha256_mismatch", None

    if not _exact_lattice_member(packet.kind, cw):
        return False, "non_lattice_codeword", None

    c_hat = torch.from_numpy((cw * packet.scale).reshape(-1)[: rank * packet.nullspace_dim].copy()).reshape(
        rank, packet.nullspace_dim
    )
    a_hat_proj = c_hat @ u_perp.detach().cpu().to(torch.float64).T
    leak = float(torch.linalg.matrix_norm(a_hat_proj @ v0_ortho.detach().cpu().to(torch.float64).T, ord="fro").item())
    if leak > float(annihilation_tol):
        return False, "nullspace_annihilation_violated", None
    return True, None, a_hat_proj


# ---------------------------------------------------------------------------
# 2. Certified Zero-Flip E8-Compressed JEPA-X Embedding Trap Gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class E8EmbeddingTrapAudit:
    """Audit summary of zero-flip certified classification on E8-compressed JEPA embeddings."""

    n_samples: int
    embedding_dim: int
    scale: float
    rate_bits_per_dim: float
    compression_ratio_vs_fp32: float
    certified_trap_count: int
    certified_clean_count: int
    escalated_exact_count: int
    certified_decision_fraction: float
    false_verdict_flips: int
    zero_flips_verified: bool
    eps_divisor_used: float


class CertifiedE8EmbeddingTrapGate:
    """Compresses R^(8k) JEPA-X embeddings on s * E8^k and classifies traps with 0 certified flips.

    For a linear trap head ``score(z) = w^T z + b`` with threshold ``tau``, Cauchy-Schwarz gives:
        ``|score(z) - score(z_hat)| <= ||w||_2 * ||z - z_hat||_2 <= ||w||_2 * eps_i``.
    A compressed verdict is emitted ONLY when the outward-rounded interval
    ``[score(z_hat) - margin_i, score(z_hat) + margin_i]`` strictly clears ``tau``; otherwise
    the sample escalates to exact FP32 inference, guaranteeing **0 false verdict flips**.
    """

    def __init__(
        self,
        weight: np.ndarray,
        bias: float,
        *,
        threshold: float = 0.0,
        scale: float = 0.15,
    ) -> None:
        w = np.asarray(weight, dtype=np.float64).reshape(-1)
        if w.size == 0 or w.size % 8 != 0 or not bool(np.all(np.isfinite(w))):
            raise ValueError("weight must be a non-empty finite 1D vector with length divisible by 8")
        if isinstance(bias, bool) or not math.isfinite(float(bias)):
            raise ValueError("bias must be a finite float")
        if isinstance(threshold, bool) or not math.isfinite(float(threshold)):
            raise ValueError("threshold must be a finite float")
        if isinstance(scale, bool) or not math.isfinite(float(scale)) or float(scale) <= 0.0:
            raise ValueError("scale must be a positive finite float")
        self.weight = w
        self.dim = int(w.size)
        self.n_e8_blocks = self.dim // 8
        self.bias = float(bias)
        self.threshold = float(threshold)
        self.scale = float(scale)
        # Outward-rounded L2 norm of w for sound Cauchy-Schwarz bound
        self.weight_l2_upper = _rd_up(float(np.linalg.norm(w)) * (1.0 + 1e-13), steps=4)
        # Universal worst-case E8 covering bound s * sqrt(k) (R_cov(E8) = 1.0)
        self.universal_e8_eps_upper = _rd_up(self.scale * math.sqrt(float(self.n_e8_blocks)) * (1.0 + 1e-13), steps=4)

    def compress_embeddings_e8(self, embeddings: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        """Quantize ``embeddings`` (N, 8k) onto ``s * E8^k``; return (codewords, per_vec_eps_ub, rate)."""
        z = np.atleast_2d(np.asarray(embeddings, dtype=np.float64))
        if z.ndim != 2 or z.shape[1] != self.dim or z.shape[0] == 0 or not bool(np.all(np.isfinite(z))):
            raise ValueError(f"embeddings must be a finite 2D array with shape (N, {self.dim})")
        n = z.shape[0]
        rows = z.reshape(n * self.n_e8_blocks, 8) / self.scale
        cw = nearest_e8(rows)
        z_hat = (cw * self.scale).reshape(n, self.dim)
        # Exact per-vector outward-rounded residual L2 bound (tighter than universal s*sqrt(k), still <= s*sqrt(k))
        res_l2 = np.linalg.norm(z - z_hat, axis=1)
        per_vec_eps = np.array([_rd_up(float(r) * (1.0 + 1e-13), steps=4) for r in res_l2], dtype=np.float64)
        rate = factorised_rate_bits_per_dim("E8", cw)
        return cw.reshape(n, self.n_e8_blocks, 8), per_vec_eps, float(rate)

    def audit_compressed_classification(
        self,
        embeddings: np.ndarray,
        *,
        use_universal_covering_bound: bool = False,
        eps_divisor: float = 1.0,
    ) -> E8EmbeddingTrapAudit:
        """Classify E8-compressed embeddings and verify 0 false flips against exact FP32 scores.

        Setting ``eps_divisor > 1.0`` (e.g. ``10.0``) serves as the negative control demonstrating
        that underestimating the E8 quantization error causes false verdict flips.
        """
        if isinstance(eps_divisor, bool) or not math.isfinite(float(eps_divisor)) or float(eps_divisor) <= 0.0:
            raise ValueError("eps_divisor must be a positive finite float")
        z = np.atleast_2d(np.asarray(embeddings, dtype=np.float64))
        cw, per_vec_eps, rate = self.compress_embeddings_e8(z)
        n = z.shape[0]
        z_hat = (cw * self.scale).reshape(n, self.dim)

        exact_scores = z @ self.weight + self.bias
        exact_is_trap = exact_scores > self.threshold
        approx_scores = z_hat @ self.weight + self.bias

        cert_trap = 0
        cert_clean = 0
        escalated = 0
        flips = 0

        for i in range(n):
            raw_eps = self.universal_e8_eps_upper if use_universal_covering_bound else float(per_vec_eps[i])
            eff_eps = raw_eps / float(eps_divisor)
            margin = _rd_up(self.weight_l2_upper * eff_eps * (1.0 + 1e-13), steps=4)
            s_hat = float(approx_scores[i])
            lo = _rd_down(s_hat - margin, steps=2)
            hi = _rd_up(s_hat + margin, steps=2)
            if lo > self.threshold:
                cert_trap += 1
                if not bool(exact_is_trap[i]):
                    flips += 1
            elif hi < self.threshold:
                cert_clean += 1
                if bool(exact_is_trap[i]):
                    flips += 1
            else:
                escalated += 1

        total_bits = rate * n * self.dim + (0.0 if use_universal_covering_bound else 16.0 * n) + 32.0
        fp32_bits = 32.0 * n * self.dim
        return E8EmbeddingTrapAudit(
            n_samples=n,
            embedding_dim=self.dim,
            scale=self.scale,
            rate_bits_per_dim=rate,
            compression_ratio_vs_fp32=float(fp32_bits / max(total_bits, 1.0)),
            certified_trap_count=cert_trap,
            certified_clean_count=cert_clean,
            escalated_exact_count=escalated,
            certified_decision_fraction=float((cert_trap + cert_clean) / n),
            false_verdict_flips=flips,
            zero_flips_verified=(flips == 0),
            eps_divisor_used=float(eps_divisor),
        )
