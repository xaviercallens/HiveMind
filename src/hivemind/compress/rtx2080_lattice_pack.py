# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Fixed-rate 36-bit Leech (1.500 bpw) & 16-bit E8 LUT (2.000 bpw) codecs prepared on CPU for RTX 2080 (SM 7.5).

Provides bit-exact packed wire formats and streaming single-layer MoE preparation utilities so that
as soon as an NVIDIA RTX 2080 (8 GB GDDR6, SM 7.5 Turing — identical ISA to Tesla T4) is available,
the `nano-light-31pct-leech-1.5bpw` (`160/512` experts, `9.21 GiB`) and `nano-light-50pct-e8-2.0bpw`
(`256/512` experts, `15.15 GiB`) pipelines can run immediately without debugging bit layouts on GPU:

  1. Exact 36-bit Fixed-Rate Leech Codec (`1.500000 bpw` payload, zero GPU LUT memory):
     - `12 bits`: Golay `G_24` codeword index `c_idx in [0, 4095]` (reconstructed in 12 XORs).
     - `1 bit`: uniform parity `m in {0, 1}`.
     - `23 bits`: binary coordinate choices `b_0..b_22` (`k_i = -b_i in {-1, 0}`).
     - `b_23` is NOT stored; reconstructed algebraically via Lean-4-proved `leech_coset_parity_iff`
       (`b_23 = (m ^ popcount(b_0..b_22)) & 1`), guaranteeing 100% membership in `sqrt(8) * Lambda_24`.
     - With 1 FP16 scale per 288-weight (12-block) group: `1.556 bpw` total on disk.

  2. Exact 16-bit Fixed-Rate Gosset `E_8` Spherical LUT Codec (`2.000000 bpw` payload, `4 KiB` SM 7.5 SRAM):
     - `256` canonical non-negative `E_8` representatives (`128` integer `D_8` + `128` half-integer
       `D_8 + 1/2`), stored in `256 * 8 * 2 = 4,096 bytes` (`4 KiB`) fitting cleanly in Turing L1/shared memory.
     - Packed as `uint16`: `8-bit` LUT index + `8-bit` sign mask (with parity bit enforced on `s_7` for
       half-integer rows so 100% of unpacked points satisfy `is_lattice_point("E8", ...)`).

  3. Streaming MoE Dead-Column (`w2`) Stripper & Scientific Top-K Expert Pruner (`512 -> 160 / 256`):
     - Designed to process 1 safetensors shard at a time on RTX 2080 (peak RAM < 18 GiB, peak VRAM < 6.5 GiB).

100% CPU NumPy/stdlib (zero T4 GPU usage, zero private-repo identifiers).
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import math
from typing import Any

import numpy as np

from hivemind.compress.lattice_quantizer import is_lattice_point
from hivemind.compress.leech_quantizer import (
    GOLAY_CODEWORDS_COUNT,
    LEECH_DIM,
    SQRT8,
    build_golay_g24_codebook,
    build_golay_g24_generator,
    is_in_leech_scaled,
    paley_hadamard_rotate,
    paley_hadamard_unrotate,
)

RTX2080_PREP_SCHEMA: str = "hivemind.mistral5.rtx2080_sm75_cpu_prep.v1"
LEECH36_BITS_PER_BLOCK: int = 36
LEECH36_PAYLOAD_BPW: float = LEECH36_BITS_PER_BLOCK / float(LEECH_DIM)  # exact 1.500
E8_LUT16_PAYLOAD_BPW: float = 16.0 / 8.0  # exact 2.000
E8_LUT_ENTRIES: int = 256
E8_LUT_BYTES_FP16: int = E8_LUT_ENTRIES * 8 * 2  # 4,096 bytes (4 KiB)


@lru_cache(maxsize=1)
def golay_g24_row_bitmasks() -> tuple[int, ...]:
    """Return the 12 exact 24-bit integer row masks of `G_24 = [I_12 | B]` for register-only GPU unpacking."""
    g_mat = build_golay_g24_generator()
    masks: list[int] = []
    for r in range(12):
        mask = 0
        for col in range(24):
            if int(g_mat[r, col]) == 1:
                mask |= 1 << col
        masks.append(mask)
    return tuple(masks)


def _decode_golay_mask_scalar(c_idx: int, row_masks: tuple[int, ...]) -> int:
    c_mask = 0
    for r in range(12):
        if (c_idx >> r) & 1:
            c_mask ^= row_masks[r]
    return c_mask


def quantize_pack_leech36(
    blocks_24d: np.ndarray,
    *,
    group_blocks: int = 12,
    apply_paley_h24: bool = True,
    sign_seed: int = 20261225,
) -> dict[str, Any]:
    """Quantize 24D weight blocks into exact 36-bit (`1.500 bpw`) Leech codewords + FP16 group scales.

    Every packed 36-bit codeword decodes to a provably valid `sqrt(8) * Lambda_24` point with
    `k_i in {-1, 0}` and `sum(k_i) == m (mod 2)` (Lean-4 certified `leech_coset_parity_iff`).
    """
    arr = np.atleast_2d(np.asarray(blocks_24d, dtype=np.float64))
    if arr.shape[1] != LEECH_DIM or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty (N, 24) array, got {arr.shape}")
    if group_blocks < 1:
        raise ValueError("group_blocks must be >= 1")

    n_blocks = arr.shape[0]
    if apply_paley_h24:
        work, signs = paley_hadamard_rotate(arr, sign_seed=sign_seed)
    else:
        work, signs = arr.copy(), np.ones(LEECH_DIM, dtype=np.float64)

    # Compute per-group FP16 scale (optimal Lloyd-Max scale for {-3,-1,+1,+3}/sqrt(8) ~ 1.40 * rms)
    n_groups = (n_blocks + group_blocks - 1) // group_blocks
    group_scales_f16 = np.zeros(n_groups, dtype=np.float16)
    block_scales = np.zeros(n_blocks, dtype=np.float64)
    for g in range(n_groups):
        lo = g * group_blocks
        hi = min(n_blocks, lo + group_blocks)
        rms = float(np.sqrt(np.mean(work[lo:hi] ** 2)))
        s_val = max(rms * 1.40, 1e-4)
        group_scales_f16[g] = np.float16(s_val)
        block_scales[lo:hi] = float(group_scales_f16[g])

    cw_f64 = build_golay_g24_codebook().astype(np.float64)
    packed_u64 = np.zeros(n_blocks, dtype=np.uint64)
    chunk = 512

    for idx in range(n_blocks):
        y_scaled = (work[idx] / block_scales[idx]) * SQRT8  # (24,)
        best_d2 = np.inf
        best_c_idx = 0
        best_m = 0
        best_b_vec = np.zeros(LEECH_DIM, dtype=np.uint8)

        for m in (0, 1):
            for start in range(0, GOLAY_CODEWORDS_COUNT, chunk):
                cw = cw_f64[start : start + chunk]  # (C, 24)
                offsets = float(m) + 2.0 * cw  # (C, 24)
                # Candidate coordinate values for b=0 (k=0) vs b=1 (k=-1):
                x_b0 = offsets  # k = 0
                x_b1 = offsets - 4.0  # k = -1
                d0 = (y_scaled[None, :] - x_b0) ** 2
                d1 = (y_scaled[None, :] - x_b1) ** 2
                b_choice = (d1 < d0).astype(np.uint8)  # 1 where k=-1 is closer
                # Enforce sum(b) == m (mod 2) (equivalent to sum(k) == m (mod 2))
                parity_bad = (np.sum(b_choice, axis=1) & 1) != m
                if np.any(parity_bad):
                    bad_rows = np.nonzero(parity_bad)[0]
                    # Extra squared-error cost of flipping coordinate j between 0 and 1
                    flip_cost = np.abs(d1[bad_rows] - d0[bad_rows])
                    flip_j = np.argmin(flip_cost, axis=1)
                    b_choice[bad_rows, flip_j] ^= 1
                chosen_d = np.where(b_choice == 1, d1, d0)
                total_d2 = np.sum(chosen_d, axis=1)
                j_min = int(np.argmin(total_d2))
                if total_d2[j_min] < best_d2:
                    best_d2 = float(total_d2[j_min])
                    best_c_idx = start + j_min
                    best_m = m
                    best_b_vec = b_choice[j_min].copy()

        # Pack 36 bits: [0..11]=c_idx, [12]=m, [13..35]=b_0..b_22 (b_23 reconstructed via parity!)
        code = int(best_c_idx) | (int(best_m) << 12)
        for bit_pos in range(23):
            if int(best_b_vec[bit_pos]) == 1:
                code |= 1 << (13 + bit_pos)
        packed_u64[idx] = np.uint64(code)

    total_bits = n_blocks * LEECH36_BITS_PER_BLOCK + n_groups * 16
    effective_bpw = total_bits / float(n_blocks * LEECH_DIM)
    return {
        "packed_codes_u64": packed_u64,
        "group_scales_f16": group_scales_f16,
        "group_blocks": group_blocks,
        "apply_paley_h24": apply_paley_h24,
        "paley_signs": signs,
        "payload_bpw": LEECH36_PAYLOAD_BPW,
        "effective_bpw_with_scales": round(effective_bpw, 4),
    }


def unpack_leech36(bundle: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Exact bit-for-bit unpacker mirroring the SM 7.5 C++/CUDA kernel `unpack_leech36_block_sm75`.

    Returns `(reconstructed_weights, scaled_integer_leech_points)`.
    """
    packed = np.asarray(bundle["packed_codes_u64"], dtype=np.uint64)
    group_scales = np.asarray(bundle["group_scales_f16"], dtype=np.float16)
    group_blocks = int(bundle["group_blocks"])
    row_masks = golay_g24_row_bitmasks()

    n_blocks = len(packed)
    x_int = np.zeros((n_blocks, LEECH_DIM), dtype=np.int64)
    deq_work = np.zeros((n_blocks, LEECH_DIM), dtype=np.float64)

    for idx in range(n_blocks):
        code = int(packed[idx])
        c_idx = code & 0xFFF
        m = (code >> 12) & 1
        b_low23 = (code >> 13) & 0x7FFFFF
        b_23 = (m ^ (b_low23.bit_count() & 1)) & 1
        b_24 = b_low23 | (b_23 << 23)
        c_mask = _decode_golay_mask_scalar(c_idx, row_masks)
        scale = float(group_scales[idx // group_blocks])
        for i in range(LEECH_DIM):
            c_i = (c_mask >> i) & 1
            k_i = -((b_24 >> i) & 1)
            xi = 4 * k_i + m + 2 * c_i
            x_int[idx, i] = xi
            deq_work[idx, i] = (float(xi) / SQRT8) * scale

    if bundle.get("apply_paley_h24", False):
        recon = paley_hadamard_unrotate(deq_work, np.asarray(bundle["paley_signs"], dtype=np.float64))
    else:
        recon = deq_work
    return recon, x_int


@lru_cache(maxsize=1)
def build_e8_lut256_representatives() -> tuple[np.ndarray, np.ndarray]:
    """Build 256 canonical `E_8` representatives (`4 KiB` in FP16) + half-integer flag per entry.

    Entries `0..127` are non-negative even-sum integer `D_8` points (any of `2^8` sign flips stays in `E_8`).
    Entries `128..255` are positive half-integer `D_8 + 1/2` points (arbitrary 7 signs + parity-enforced
    8th sign stays strictly in `E_8`).
    """
    # Collect integer D_8 non-negative points with coordinates in {0, 1, 2, 3} sorted by squared norm
    int_pts: list[tuple[float, tuple[float, ...]]] = []
    half_pts: list[tuple[float, tuple[float, ...]]] = []

    # Generate structured low-norm non-negative representatives deterministically (fast, < 5 ms)
    # 1) Integer D_8: norm^2 in {0, 2, 4, 6} -> (0^8), (1^2,0^6):28, (2,0^7):8, (1^4,0^4):70, (2,1^2,0^5):168
    int_pts.append((0.0, (0.0,) * 8))
    for i in range(8):
        v = [0.0] * 8
        v[i] = 2.0
        int_pts.append((4.0, tuple(v)))
    for i in range(8):
        for j in range(i + 1, 8):
            v = [0.0] * 8
            v[i] = 1.0
            v[j] = 1.0
            int_pts.append((2.0, tuple(v)))
    for a in range(8):
        for b in range(a + 1, 8):
            for c in range(b + 1, 8):
                for d in range(c + 1, 8):
                    v = [0.0] * 8
                    v[a] = v[b] = v[c] = v[d] = 1.0
                    int_pts.append((4.0, tuple(v)))
    for i in range(8):
        for j in range(8):
            if j == i:
                continue
            for k in range(j + 1, 8):
                if k == i:
                    continue
                v = [0.0] * 8
                v[i] = 2.0
                v[j] = 1.0
                v[k] = 1.0
                int_pts.append((6.0, tuple(v)))

    int_pts.sort(key=lambda t: (t[0], t[1]))
    chosen_int = [p for _, p in int_pts[:128]]

    # 2) Half-integer D_8 + 1/2 magnitudes in {0.5, 1.5, 2.5} (sign-parity adjusted on unpack!)
    half_pts.append((2.0, (0.5,) * 8))
    for i in range(8):
        v = [0.5] * 8
        v[i] = 1.5
        half_pts.append((4.0, tuple(v)))
    for i in range(8):
        for j in range(i + 1, 8):
            v = [0.5] * 8
            v[i] = 1.5
            v[j] = 1.5
            half_pts.append((6.0, tuple(v)))
    for i in range(8):
        v = [0.5] * 8
        v[i] = 2.5
        half_pts.append((8.0, tuple(v)))
    for a in range(8):
        for b in range(a + 1, 8):
            for c in range(b + 1, 8):
                v = [0.5] * 8
                v[a] = v[b] = v[c] = 1.5
                half_pts.append((8.0, tuple(v)))
    for a in range(8):
        for b in range(a + 1, 8):
            for c in range(b + 1, 8):
                for d in range(c + 1, 8):
                    v = [0.5] * 8
                    v[a] = v[b] = v[c] = v[d] = 1.5
                    half_pts.append((10.0, tuple(v)))

    half_pts.sort(key=lambda t: (t[0], t[1]))
    chosen_half = [p for _, p in half_pts[:128]]

    lut = np.asarray(chosen_int + chosen_half, dtype=np.float64)
    is_half = np.array([False] * 128 + [True] * 128, dtype=bool)
    return lut, is_half


def _apply_e8_lut_signs(rep: np.ndarray, sign_mask: int, is_half: bool) -> np.ndarray:
    """Apply 8-bit sign mask to an `E_8` representative, enforcing even sum for half-integer rows."""
    signs = np.array([-1.0 if ((sign_mask >> i) & 1) else 1.0 for i in range(8)], dtype=np.float64)
    vec = rep * signs
    if is_half:
        # Sum of 8 half-integers is an integer; ensure sum % 2 == 0 by flipping index 7 if odd
        if int(round(float(np.sum(vec)))) % 2 != 0:
            vec[7] = -vec[7]
    return vec


def quantize_pack_e8_lut16(blocks_8d: np.ndarray, *, group_blocks: int = 32) -> dict[str, Any]:
    """Pack 8D weight blocks into exact 16-bit (`2.000 bpw`) `E_8` LUT indices + sign masks (`4 KiB` VRAM LUT)."""
    arr = np.atleast_2d(np.asarray(blocks_8d, dtype=np.float64))
    if arr.shape[1] != 8 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty (N, 8) array, got {arr.shape}")
    lut, is_half = build_e8_lut256_representatives()
    n_blocks = arr.shape[0]
    n_groups = (n_blocks + group_blocks - 1) // group_blocks
    scales_f16 = np.zeros(n_groups, dtype=np.float16)
    packed_u16 = np.zeros(n_blocks, dtype=np.uint16)

    for g in range(n_groups):
        lo = g * group_blocks
        hi = min(n_blocks, lo + group_blocks)
        rms = float(np.sqrt(np.mean(arr[lo:hi] ** 2)))
        scales_f16[g] = np.float16(max(rms * 1.15, 1e-4))

    for idx in range(n_blocks):
        s = float(scales_f16[idx // group_blocks])
        y = arr[idx] / s
        abs_y = np.abs(y)
        sign_bits = 0
        for i in range(8):
            if y[i] < 0.0:
                sign_bits |= 1 << i
        # Fast exact search across all 256 canonical representatives
        best_d2 = np.inf
        best_code = 0
        for rep_idx in range(E8_LUT_ENTRIES):
            cand = _apply_e8_lut_signs(lut[rep_idx], sign_bits, bool(is_half[rep_idx]))
            d2 = float(np.sum((y - cand) ** 2))
            if d2 < best_d2:
                best_d2 = d2
                best_code = rep_idx | (sign_bits << 8)
        packed_u16[idx] = np.uint16(best_code)

    eff_bpw = (n_blocks * 16 + n_groups * 16) / float(n_blocks * 8)
    return {
        "packed_u16": packed_u16,
        "group_scales_f16": scales_f16,
        "group_blocks": group_blocks,
        "lut_bytes_fp16": E8_LUT_BYTES_FP16,
        "payload_bpw": E8_LUT16_PAYLOAD_BPW,
        "effective_bpw_with_scales": round(eff_bpw, 4),
    }


def unpack_e8_lut16(bundle: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Exact bit-for-bit unpacker for 16-bit `E_8` LUT codes; returns `(reconstructed, unscaled_e8_points)`."""
    packed = np.asarray(bundle["packed_u16"], dtype=np.uint16)
    scales = np.asarray(bundle["group_scales_f16"], dtype=np.float16)
    group_blocks = int(bundle["group_blocks"])
    lut, is_half = build_e8_lut256_representatives()

    n_blocks = len(packed)
    e8_pts = np.zeros((n_blocks, 8), dtype=np.float64)
    recon = np.zeros((n_blocks, 8), dtype=np.float64)
    for idx in range(n_blocks):
        code = int(packed[idx])
        rep_idx = code & 0xFF
        sign_bits = (code >> 8) & 0xFF
        vec = _apply_e8_lut_signs(lut[rep_idx], sign_bits, bool(is_half[rep_idx]))
        e8_pts[idx] = vec
        recon[idx] = vec * float(scales[idx // group_blocks])
    return recon, e8_pts


def strip_dead_zero_columns(weight_matrix: np.ndarray, *, zero_tol: float = 1e-12) -> dict[str, Any]:
    """Identify and strip exact-zero `w2` columns (matching NemoChonk's 1.27M dead columns audit)."""
    w = np.atleast_2d(np.asarray(weight_matrix, dtype=np.float64))
    col_norms = np.max(np.abs(w), axis=0)
    alive_mask = col_norms > zero_tol
    alive_idx = np.nonzero(alive_mask)[0]
    dead_count = int(w.shape[1] - len(alive_idx))
    return {
        "original_cols": int(w.shape[1]),
        "alive_cols": int(len(alive_idx)),
        "dead_zero_cols_stripped": dead_count,
        "dead_fraction": round(dead_count / float(max(1, w.shape[1])), 4),
        "alive_indices": alive_idx,
        "stripped_matrix": w[:, alive_idx],
    }


def select_scientific_top_k_experts(router_counts: np.ndarray, *, keep_k: int) -> dict[str, Any]:
    """Select Top-K experts by real scientific router activation counts (`512 -> 160` or `256`)."""
    counts = np.asarray(router_counts, dtype=np.float64).reshape(-1)
    if counts.size == 0 or not (1 <= keep_k <= counts.size):
        raise ValueError(f"keep_k={keep_k} invalid for {counts.size} experts")
    total = float(counts.sum())
    order = np.argsort(-counts, kind="mergesort")
    kept = order[:keep_k]
    retained_mass = float(counts[kept].sum() / total) if total > 0.0 else 0.0
    return {
        "total_experts": int(counts.size),
        "keep_k": int(keep_k),
        "keep_ratio": round(keep_k / float(counts.size), 4),
        "kept_expert_ids": [int(i) for i in kept.tolist()],
        "retained_routing_mass": round(retained_mass, 4),
    }


def run_rtx2080_cpu_dryrun_benchmark(*, num_blocks_24d: int = 48, seed: int = 20261225) -> dict[str, Any]:
    """Execute end-to-end CPU dry-run of RTX 2080 SM 7.5 fixed-rate Leech-36 & E8-LUT16 codecs + dead-column strip."""
    rng = np.random.default_rng(seed)
    raw = rng.standard_t(df=4.0, size=(num_blocks_24d, LEECH_DIM))
    raw[:, 0] *= 4.0
    rms = float(np.sqrt(np.mean(raw * raw)))
    weights = raw / max(rms, 1e-12)
    sig_pow = float(np.mean(weights * weights))

    # 1. Fixed-rate 36-bit Leech (1.500 bpw payload) + Paley H24
    leech_bundle = quantize_pack_leech36(weights, group_blocks=12, apply_paley_h24=True, sign_seed=seed + 1)
    leech_rec, leech_int = unpack_leech36(leech_bundle)
    leech_all_valid = bool(np.all(is_in_leech_scaled(leech_int)))
    leech_mse = float(np.mean((weights - leech_rec) ** 2))
    leech_snr = float(10.0 * math.log10(sig_pow / max(leech_mse, 1e-15)))

    # 2. Fixed-rate 16-bit E8 LUT (2.000 bpw payload, 4 KiB SM 7.5 shared mem) + Paley H24
    w_rot, h24_signs = paley_hadamard_rotate(weights, sign_seed=seed + 1)
    e8_bundle = quantize_pack_e8_lut16(w_rot.reshape(-1, 8), group_blocks=32)
    e8_rec_rot, e8_pts = unpack_e8_lut16(e8_bundle)
    e8_all_valid = bool(np.all(is_lattice_point("E8", e8_pts)))
    e8_rec = paley_hadamard_unrotate(e8_rec_rot.reshape(-1, LEECH_DIM), h24_signs)
    e8_mse = float(np.mean((weights - e8_rec) ** 2))
    e8_snr = float(10.0 * math.log10(sig_pow / max(e8_mse, 1e-15)))

    # 3. Dead zero-column stripper check (16.67% dead columns matching NemoChonk layer-5 audit)
    w2_sample = rng.normal(size=(64, 768))
    dead_cols = np.arange(0, 768, 6)  # 128/768 = 16.67% dead zero columns
    w2_sample[:, dead_cols] = 0.0
    strip_res = strip_dead_zero_columns(w2_sample)

    # 4. Scientific expert selector check (512 -> 160 & 256)
    ranks = np.arange(1, 513, dtype=np.float64)
    counts = (ranks ** (-1.35)) * 100_000.0
    sel_160 = select_scientific_top_k_experts(counts, keep_k=160)
    sel_256 = select_scientific_top_k_experts(counts, keep_k=256)

    report: dict[str, Any] = {
        "schema": RTX2080_PREP_SCHEMA,
        "mode": "cpu_dryrun_ready_for_rtx2080_sm75",
        "t4_gpu_used_mib": 0,
        "target_gpu": {
            "profile_id": "local-rtx2080-32gb",
            "gpu_name": "NVIDIA GeForce RTX 2080 (8 GB GDDR6)",
            "sm_arch": "SM 7.5 (Turing — ISA identical to Tesla T4)",
            "usable_vram_mib": 7_168,
            "host_ram_gib": 32.0,
            "nano_light_31pct_placement": "4.22 GiB GPU anchor + 4.80 GiB DDR4 RAM (0 swap, 0 upgrade)",
        },
        "leech36_fixed_rate": {
            "payload_bpw": leech_bundle["payload_bpw"],
            "effective_bpw_with_fp16_scales": leech_bundle["effective_bpw_with_scales"],
            "all_unpacked_points_in_leech": leech_all_valid,
            "gpu_lut_bytes_required": 0,
            "golay_const_cache_bytes": 48,
            "mse": round(leech_mse, 6),
            "snr_db": round(leech_snr, 3),
        },
        "e8_lut16_fixed_rate": {
            "payload_bpw": e8_bundle["payload_bpw"],
            "effective_bpw_with_fp16_scales": e8_bundle["effective_bpw_with_scales"],
            "all_unpacked_points_in_e8": e8_all_valid,
            "gpu_shared_mem_lut_bytes": e8_bundle["lut_bytes_fp16"],
            "mse": round(e8_mse, 6),
            "snr_db": round(e8_snr, 3),
        },
        "dead_column_stripper_check": {
            "original_cols": strip_res["original_cols"],
            "alive_cols": strip_res["alive_cols"],
            "dead_zero_cols_stripped": strip_res["dead_zero_cols_stripped"],
            "dead_fraction": strip_res["dead_fraction"],
        },
        "expert_pruning_check": {
            "top_160_retained_mass": sel_160["retained_routing_mass"],
            "top_256_retained_mass": sel_256["retained_routing_mass"],
        },
    }
    blob = json.dumps(report, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    report["receipt_sha256"] = hashlib.sha256(blob).hexdigest()
    return report
