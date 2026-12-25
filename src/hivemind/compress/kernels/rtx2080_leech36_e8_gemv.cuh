// Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
// Dual-compilable C++17 (CPU host parity test via g++) & CUDA SM 7.5 (RTX 2080 / Tesla T4 via nvcc -arch=sm_75).
// Implements register-only 36-bit Leech (Lambda_24, 1.500 bpw) and 4-KiB shared-memory 16-bit E8 LUT (2.000 bpw)
// fused dequantization + GEMV dot products.
//
// Compile on RTX 2080 / T4:
//   nvcc -O3 -arch=sm_75 -std=c++17 -DENABLE_CUDA_KERNELS ...
// Compile CPU bit-exact parity self-test (no GPU required):
//   g++ -O3 -std=c++17 ...

#ifndef HIVEMIND_RTX2080_LEECH36_E8_GEMV_CUH
#define HIVEMIND_RTX2080_LEECH36_E8_GEMV_CUH

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define HM_HD __host__ __device__ __forceinline__
#else
#define HM_HD inline
#endif

namespace hivemind {
namespace sm75 {

// Exact 12 generator row bitmasks of [24, 12, 8] extended binary Golay code G_24 = [I_12 | B]
// Matches hivemind.compress.rtx2080_lattice_pack.golay_g24_row_bitmasks() bit-for-bit (48 bytes total!).
static constexpr uint32_t kGolayGenMasks[12] = {
    0x00FFE001u, 0x00477002u, 0x008ED004u, 0x001DB008u,
    0x003B5010u, 0x00769020u, 0x00ED1040u, 0x00DA3080u,
    0x00B47100u, 0x0068F200u, 0x00D1D400u, 0x00A3B800u,
};

// Inverse sqrt(8) = 1 / sqrt(8)
static constexpr float kInvSqrt8 = 0.3535533905932737622f;

HM_HD uint32_t popcount24(uint32_t x) {
#ifdef __CUDA_ARCH__
    return static_cast<uint32_t>(__popc(x));
#else
    return static_cast<uint32_t>(__builtin_popcount(x));
#endif
}

// Reconstruct exact 24-bit Golay codeword c in G_24 from 12-bit index in 12 register XORs.
HM_HD uint32_t reconstruct_golay_g24(uint32_t c_idx, const uint32_t* gen_masks) {
    uint32_t c_mask = 0u;
    for (int r = 0; r < 12; ++r) {
        uint32_t bit = (c_idx >> r) & 1u;
        c_mask ^= (0u - bit) & gen_masks[r];
    }
    return c_mask;
}

// Exact bit-for-bit unpacker for one 36-bit Leech (Lambda_24) codeword -> 24 floats in registers.
// Uses Lean-4-proved leech_coset_parity_iff: b_23 = (m ^ (popcount(b_0..b_22) & 1)) & 1.
HM_HD void unpack_leech36_block_sm75(
    uint64_t code36,
    float scale,
    const uint32_t* gen_masks,
    float out24[24]
) {
    const uint32_t c_idx = static_cast<uint32_t>(code36 & 0xFFFull);
    const uint32_t m = static_cast<uint32_t>((code36 >> 12) & 1ull);
    const uint32_t b_low23 = static_cast<uint32_t>((code36 >> 13) & 0x7FFFFFull);
    const uint32_t b_23 = (m ^ (popcount24(b_low23) & 1u)) & 1u;
    const uint32_t b_24 = b_low23 | (b_23 << 23);
    const uint32_t c_mask = reconstruct_golay_g24(c_idx, gen_masks);
    const float s_div_sqrt8 = scale * kInvSqrt8;

    for (int i = 0; i < 24; ++i) {
        const int c_i = static_cast<int>((c_mask >> i) & 1u);
        const int k_i = -static_cast<int>((b_24 >> i) & 1u);
        const int x_i = 4 * k_i + static_cast<int>(m) + 2 * c_i;
        out24[i] = static_cast<float>(x_i) * s_div_sqrt8;
    }
}

// Fused Leech-36 GEMV dot product for one output row (in rotated Paley-H24 activation space).
// Zero materialized FP16 weight matrix in VRAM: dequantizes 24 weights at a time in registers!
HM_HD float leech36_gemv_row_sm75(
    const uint64_t* row_codes36,
    const float* group_scales,
    const float* x_rot,
    int num_blocks_24,
    int group_blocks,
    const uint32_t* gen_masks
) {
    float acc = 0.0f;
    float w24[24];
    for (int b = 0; b < num_blocks_24; ++b) {
        const float scale = group_scales[b / group_blocks];
        unpack_leech36_block_sm75(row_codes36[b], scale, gen_masks, w24);
        const float* xb = x_rot + b * 24;
        for (int i = 0; i < 24; ++i) {
            acc += w24[i] * xb[i];
        }
    }
    return acc;
}

// Exact bit-for-bit unpacker for one 16-bit E8 LUT codeword (4 KiB LUT fits in SM 7.5 shared memory).
HM_HD void unpack_e8_lut16_block_sm75(
    uint16_t code16,
    float scale,
    const float* lut256x8,
    float out8[8]
) {
    const uint32_t rep_idx = static_cast<uint32_t>(code16 & 0xFFu);
    const uint32_t sign_bits = static_cast<uint32_t>((code16 >> 8) & 0xFFu);
    const bool is_half = (rep_idx >= 128u);
    const float* rep = lut256x8 + rep_idx * 8;

    float sum = 0.0f;
    for (int i = 0; i < 8; ++i) {
        const float sgn = ((sign_bits >> i) & 1u) ? -1.0f : 1.0f;
        out8[i] = rep[i] * sgn;
        sum += out8[i];
    }
    if (is_half) {
        const int sum_int = static_cast<int>(std::llround(static_cast<double>(sum)));
        if ((sum_int & 1) != 0) {
            out8[7] = -out8[7];
        }
    }
    for (int i = 0; i < 8; ++i) {
        out8[i] *= scale;
    }
}

#ifdef __CUDACC__
__global__ void leech36_gemv_kernel_sm75(
    const uint64_t* __restrict__ packed_codes,
    const float* __restrict__ group_scales,
    const float* __restrict__ x_rot,
    float* __restrict__ y_out,
    int out_rows,
    int num_blocks_24,
    int group_blocks,
    const uint32_t* __restrict__ d_gen_masks
) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= out_rows) return;
    const uint64_t* row_codes = packed_codes + static_cast<size_t>(row) * num_blocks_24;
    const int groups_per_row = (num_blocks_24 + group_blocks - 1) / group_blocks;
    const float* row_scales = group_scales + static_cast<size_t>(row) * groups_per_row;
    y_out[row] = leech36_gemv_row_sm75(row_codes, row_scales, x_rot, num_blocks_24, group_blocks, d_gen_masks);
}
#endif

}  // namespace sm75
}  // namespace hivemind

#endif  // HIVEMIND_RTX2080_LEECH36_E8_GEMV_CUH
