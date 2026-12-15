# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Certified Adaptive Lattice Wire Codec (E8 / A2 / Z) & Integrity Guard for DiLoCo Outer Deltas.

Connects HiveMind's lattice quantizers (`hivemind.compress.lattice_quantizer`) directly to the
BOINC DiLoCo outer-delta aggregation loop (`hivemind.core.diloco_outer`):
  1. Compresses worker LoRA delta dictionaries (`dict[str, Tensor]`) using rate-matched adaptive
     selection across `{Z, A2, E8}` with optional EF21 error feedback (preserving the telescoping
     residual identity across outer rounds).
  2. Emits a tamper-evident wire packet carrying quantized lattice codewords, SHA-256 commitment
     over the codeword payload, scale, lattice kind, and outward-rounded covering-radius error
     bounds (R_cov(E8) = 1.0, R_cov(A2) = 1/sqrt(3), R_cov(Z^8) = sqrt(2)).
  3. On the aggregator side, `verify_and_decode_diloco_packet` and `filter_certified_worker_packets`
     verify SHA-256 integrity, exact algebraic lattice membership, and finite bounds BEFORE Multi-Krum,
     quarantining tampered/forged quantized worker submissions fail-closed.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np
import torch

from hivemind.compress.lattice_quantizer import (
    DECODERS,
    LATTICE_DIM,
    calibrate_scale_for_rate,
    factorised_rate_bits_per_dim,
    is_lattice_point,
)

DILOCO_COVERING_RADIUS: Dict[str, float] = {
    "Z": math.sqrt(2.0),
    "A2": 1.0 / math.sqrt(3.0),
    "E8": 1.0,
}


def _rd_up(val: float, steps: int = 4) -> float:
    out = float(val)
    for _ in range(steps):
        out = math.nextafter(out, math.inf)
    return out


def _codeword_sha256(kind: str, scale: float, shapes: Tuple[Tuple[str, Tuple[int, ...]], ...], codewords: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(f"{kind}:{scale:.17g}:{shapes!r}:".encode("utf-8"))
    h.update(np.ascontiguousarray(codewords, dtype=np.float64).tobytes())
    return h.hexdigest()


def _exact_membership(kind: str, codewords: np.ndarray) -> bool:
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


@dataclass(frozen=True)
class CertifiedDiLoCoPacket:
    """Tamper-evident lattice-compressed DiLoCo worker outer-delta wire packet."""

    worker_id: str
    kind: str
    scale: float
    block: int
    total_elements: int
    param_shapes: Tuple[Tuple[str, Tuple[int, ...]], ...]
    codewords: np.ndarray
    rate_bits_per_dim: float
    relative_mse: float
    max_block_error_upper: float
    theoretical_block_bound: float
    global_l2_error_upper: float
    global_l2_theoretical_bound: float
    payload_sha256: str
    ef21_carry_norm: float

    @property
    def compression_ratio_vs_fp32(self) -> float:
        total_bits = self.rate_bits_per_dim * self.total_elements + 64.0
        fp32_bits = 32.0 * self.total_elements
        return float(fp32_bits / max(total_bits, 1.0))


class DiLoCoCertifiedDeltaCodec:
    """Stateful per-worker adaptive certified lattice compressor with optional EF21 error feedback."""

    def __init__(
        self,
        *,
        target_bits_per_dim: float = 2.5,
        candidates: Sequence[str] = ("Z", "A2", "E8"),
        error_feedback: bool = True,
        rate_tol: float = 0.03,
    ) -> None:
        if (
            isinstance(target_bits_per_dim, bool)
            or not isinstance(target_bits_per_dim, (int, float))
            or not math.isfinite(float(target_bits_per_dim))
            or float(target_bits_per_dim) <= 0.0
        ):
            raise ValueError("target_bits_per_dim must be positive and finite")
        if not candidates or any(k not in DECODERS for k in candidates):
            raise ValueError(f"candidates must be a non-empty subset of {sorted(DECODERS)}")
        if not isinstance(error_feedback, bool):
            raise ValueError("error_feedback must be a boolean")
        self.target_bits_per_dim = float(target_bits_per_dim)
        self.candidates = tuple(candidates)
        self.error_feedback = error_feedback
        self.rate_tol = float(rate_tol)
        self._carry: torch.Tensor | None = None

    def encode_delta_dict(
        self,
        worker_id: str,
        delta_dict: Mapping[str, torch.Tensor],
    ) -> CertifiedDiLoCoPacket:
        """Flatten, adaptively quantize on {Z, A2, E8}, certify bounds, and seal a DiLoCo wire packet."""
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise ValueError("worker_id must be a non-empty string")
        if not isinstance(delta_dict, Mapping) or not delta_dict:
            raise ValueError("delta_dict must be a non-empty mapping of tensors")

        shapes: list[Tuple[str, Tuple[int, ...]]] = []
        parts: list[torch.Tensor] = []
        for key in sorted(delta_dict.keys()):
            t = delta_dict[key]
            if not isinstance(t, torch.Tensor) or t.numel() == 0 or t.dtype == torch.bool:
                raise ValueError(f"delta_dict[{key!r}] must be a non-empty numeric torch.Tensor")
            t64 = t.detach().cpu().to(torch.float64).reshape(-1)
            if not bool(torch.isfinite(t64).all().item()):
                raise ValueError(f"delta_dict[{key!r}] contains NaN or inf")
            shapes.append((key, tuple(int(d) for d in t.shape)))
            parts.append(t64)

        flat = torch.cat(parts, dim=0)
        if self.error_feedback and self._carry is not None:
            if self._carry.numel() != flat.numel():
                raise ValueError("delta length must match EF21 error-feedback carry length")
            flat = flat + self._carry

        v_f32 = flat.to(torch.float32)
        sd = max(float(flat.std().item()), 1e-4)
        best: dict[str, Any] | None = None

        for kind in self.candidates:
            block = LATTICE_DIM[kind]
            try:
                scale, _ = calibrate_scale_for_rate(kind, v_f32, self.target_bits_per_dim, tol=self.rate_tol)
            except ValueError:
                scale = sd
            n = flat.numel()
            pad = (-n) % block
            v_pad = torch.cat([flat, torch.zeros(pad, dtype=torch.float64)]) if pad else flat
            rows = v_pad.numpy().reshape(-1, block) / float(scale)
            c = DECODERS[kind](rows)
            q_rows = c * float(scale)
            diff_rows = v_pad.numpy().reshape(-1, block) - q_rows
            row_l2 = np.linalg.norm(diff_rows, axis=1)
            max_blk_hi = _rd_up(float(row_l2.max()) * (1.0 + 1e-13), steps=4)
            blk_bound_hi = _rd_up(float(scale) * DILOCO_COVERING_RADIUS[kind] * (1.0 + 1e-13), steps=4)

            deq = q_rows.reshape(-1)[:n]
            res = flat.numpy() - deq
            g_l2_hi = _rd_up(float(np.linalg.norm(res)) * (1.0 + 1e-13), steps=4)
            g_bound_hi = _rd_up(blk_bound_hi * math.sqrt(float(rows.shape[0])), steps=4)
            vn = float(np.dot(flat.numpy(), flat.numpy()))
            rel_mse = float(np.dot(res, res)) / vn if vn > 0.0 else 0.0
            rate = factorised_rate_bits_per_dim(kind, c)

            cand_rec = {
                "kind": kind,
                "scale": float(scale),
                "block": block,
                "codewords": c,
                "deq": deq,
                "res": res,
                "rate": float(rate),
                "rel_mse": rel_mse,
                "max_blk_hi": max_blk_hi,
                "blk_bound_hi": blk_bound_hi,
                "g_l2_hi": g_l2_hi,
                "g_bound_hi": g_bound_hi,
            }
            if best is None or (cand_rec["rel_mse"], cand_rec["g_bound_hi"]) < (best["rel_mse"], best["g_bound_hi"]):
                best = cand_rec

        assert best is not None
        if self.error_feedback:
            self._carry = torch.from_numpy(best["res"].copy())
            carry_norm = float(torch.linalg.vector_norm(self._carry).item())
        else:
            carry_norm = 0.0

        param_shapes = tuple(shapes)
        digest = _codeword_sha256(best["kind"], best["scale"], param_shapes, best["codewords"])
        return CertifiedDiLoCoPacket(
            worker_id=worker_id,
            kind=best["kind"],
            scale=best["scale"],
            block=best["block"],
            total_elements=int(flat.numel()),
            param_shapes=param_shapes,
            codewords=best["codewords"],
            rate_bits_per_dim=best["rate"],
            relative_mse=best["rel_mse"],
            max_block_error_upper=best["max_blk_hi"],
            theoretical_block_bound=best["blk_bound_hi"],
            global_l2_error_upper=best["g_l2_hi"],
            global_l2_theoretical_bound=best["g_bound_hi"],
            payload_sha256=digest,
            ef21_carry_norm=carry_norm,
        )


def verify_and_decode_diloco_packet(
    packet: CertifiedDiLoCoPacket,
    *,
    expected_shapes: Mapping[str, Tuple[int, ...]] | None = None,
) -> Tuple[bool, str | None, Dict[str, torch.Tensor] | None]:
    """Fail-closed verifier and decoder for a lattice-compressed DiLoCo outer-delta packet.

    Rejects:
      - Unknown lattice kind, invalid scale/block, or non-finite codewords.
      - SHA-256 payload tampering.
      - Algebraic lattice non-membership (e.g. forged off-E8 coordinates).
      - Claimed error certificate exceeding the theoretical covering-radius bound.
      - Schema/shape mismatch against `expected_shapes`.
    """
    if not isinstance(packet, CertifiedDiLoCoPacket):
        return False, "invalid_packet_type", None
    if packet.kind not in DECODERS or packet.block != LATTICE_DIM[packet.kind]:
        return False, "invalid_lattice_metadata", None
    if not math.isfinite(packet.scale) or packet.scale <= 0.0:
        return False, "invalid_scale", None
    c = np.asarray(packet.codewords, dtype=np.float64)
    if c.ndim != 2 or c.shape[1] != packet.block or c.size == 0 or not bool(np.all(np.isfinite(c))):
        return False, "invalid_codewords_shape_or_nonfinite", None

    expected_n = sum(math.prod(shp) for _, shp in packet.param_shapes)
    if expected_n != packet.total_elements or c.size < packet.total_elements:
        return False, "element_count_mismatch", None
    if expected_shapes is not None:
        pkt_map = dict(packet.param_shapes)
        if set(pkt_map.keys()) != set(expected_shapes.keys()) or any(
            pkt_map[k] != tuple(expected_shapes[k]) for k in expected_shapes
        ):
            return False, "schema_mismatch", None

    # 1. SHA-256 payload integrity check
    recomputed = _codeword_sha256(packet.kind, packet.scale, packet.param_shapes, c)
    if recomputed != packet.payload_sha256:
        return False, "sha256_mismatch", None

    # 2. Exact algebraic lattice membership check
    if not _exact_membership(packet.kind, c):
        return False, "non_lattice_codeword", None

    # 3. Certified covering-radius bound sanity check
    expected_blk_bound = _rd_up(packet.scale * DILOCO_COVERING_RADIUS[packet.kind] * (1.0 + 1e-13), steps=4)
    if packet.max_block_error_upper > expected_blk_bound:
        return False, "covering_radius_bound_exceeded", None

    # 4. Reconstruct float32 parameter delta dictionary
    flat_deq = (c * packet.scale).reshape(-1)[: packet.total_elements].astype(np.float32)
    out: Dict[str, torch.Tensor] = {}
    offset = 0
    for key, shp in packet.param_shapes:
        count = math.prod(shp)
        out[key] = torch.from_numpy(flat_deq[offset : offset + count].copy()).reshape(shp)
        offset += count
    return True, None, out


def filter_certified_worker_packets(
    packets: Sequence[CertifiedDiLoCoPacket],
    *,
    expected_shapes: Mapping[str, Tuple[int, ...]] | None = None,
) -> Tuple[Dict[str, Dict[str, torch.Tensor]], Dict[str, str]]:
    """Verify a batch of worker DiLoCo packets before Multi-Krum, quarantining invalid submissions."""
    accepted: Dict[str, Dict[str, torch.Tensor]] = {}
    quarantined: Dict[str, str] = {}
    for pkt in packets:
        ok, reason, decoded = verify_and_decode_diloco_packet(pkt, expected_shapes=expected_shapes)
        if ok and decoded is not None:
            accepted[pkt.worker_id] = decoded
        else:
            quarantined[pkt.worker_id] = reason or "verification_failed"
    return accepted, quarantined
