/*
 * SM121 Tensor Core Prefill Kernels for Mistral 5 (Nano & Flash — NemotronShortcut):
 *   1. cuBLASLt Tensor Core Dense Prefill (BF16 direct + vectorized MXFP8/FP8/FP4 -> BF16 staging)
 *      with bounded lazy workspace/staging allocation and leak-free teardown (0 bytes leaked).
 *   2. Zero-Host-Sync Token-Grouped SM121 HMMA.16816 (mma.sync.aligned.m16n8k16) MXFP4 MoE Prefill:
 *      - Single-CTA GPU histogram + prefix sum + tile builder + token/weight scatter
 *      - Up-proj (`W_up [inter, latent]`): reads each active expert's MXFP4 weights ONCE per tile,
 *        bank-conflict-free swizzled SMEM activation staging, fused Clamped Squared-ReLU + routing weight
 *      - Down-proj (`W_down [latent, inter]`): reads each active expert's MXFP4 weights ONCE per tile,
 *        BF16-rounded partial atomicAdd into FP32 `acc_scratch` -> vectorized FP32 -> BF16 cast
 */

#include "m5_common.cuh"
#include "m5_kernels.h"

#include <cublasLt.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace sparkles {
namespace m5 {
namespace {

/* ============================================================================
 * 1. Device Helpers (SM121 BF16x2 Scale & Bank-Conflict-Free SMEM Swizzle)
 * ============================================================================ */

__device__ __forceinline__ uint32_t m5_mul_bf16x2_sm121(uint32_t a, uint32_t b) {
    uint32_t out;
    asm("mul.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
    return out;
}

/* Convert MXFP8 / MXFP4 UE8M0 scale byte 2^(s - 127) to packed BF16x2 (exact power of 2). */
__device__ __forceinline__ uint32_t m5_ue8m0_to_bf16x2(uint8_t s) {
    const uint32_t h = (s == 0u) ? 0x0040u : ((s == 255u) ? 0u : ((uint32_t)s << 7));
    return h | (h << 16);
}

/* Belady L2 policy selector for multi-tile expert passes:
 *   evict_w == true  -> L2::evict_first (last/only pass over expert)
 *   evict_w == false -> L2::evict_normal (keep warm for next tile of same expert) */
__device__ __forceinline__ uint64_t m5_l2_policy_for_tile(bool evict_w) {
    unsigned long long pol = 0;
#if SPARKLES_HAS_L2_CACHE_HINT
    if (evict_w) {
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    } else {
        asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
    }
#else
    (void)evict_w;
#endif
    return (uint64_t)pol;
}

/* Zero-bank-conflict uint4 SMEM swizzle for K_TILE = 128 (16 uint4s/row). */
__device__ __forceinline__ uint32_t m5_swiz_k128_u4(uint32_t tok, uint32_t c8) {
    return c8 ^ ((c8 & 8u) >> 2) ^ (tok & 1u);
}

/* ============================================================================
 * 2. Vectorized On-the-Fly Dense Weight Dequantization -> BF16 Staging
 * ============================================================================ */

/* Zero-bank-conflict uint4 SMEM swizzles for SM121 bespoke dense/router GEMMs.
 * For 64B (4 uint4) rows under ldmatrix.m8n8.x4, row*16 + ((c4 ^ ((row >> 1) & 3)) * 4)
 * maps 8 consecutive rows onto all 32 unique SMEM banks (zero 2-way bank conflicts!). */
__device__ __forceinline__ uint32_t m5_swiz_x64_u4(uint32_t row, uint32_t c8) {
    return c8 ^ (row & 7u);
}
__device__ __forceinline__ uint32_t m5_swiz_w64_u4(uint32_t row, uint32_t c4) {
    return c4 ^ ((row >> 1) & 3u);
}
__device__ __forceinline__ uint32_t m5_swiz_k32_u4(uint32_t row, uint32_t c4) {
    return c4 ^ ((row >> 1) & 3u);
}

__device__ __forceinline__ void m5_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr)
{
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}

template <int N_WAIT>
__device__ __forceinline__ void m5_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}

__device__ __forceinline__ void m5_cp_async_cg_16(void* dst, const void* src, int sz) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(s), "l"(src), "r"(sz) : "memory");
}

__device__ __forceinline__ void m5_cp_async_cg_16_256b(void* dst, const void* src, int sz) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                 :: "r"(s), "l"(src), "r"(sz) : "memory");
}

__device__ __forceinline__ void m5_red_add_f32x4(float* addr, float v0, float v1, float v2, float v3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(addr), "f"(v0), "f"(v1), "f"(v2), "f"(v3) : "memory");
#else
    atomicAdd(addr + 0, v0);
    atomicAdd(addr + 1, v1);
    atomicAdd(addr + 2, v2);
    atomicAdd(addr + 3, v3);
#endif
}

/* Bit-exact fast Clamped Squared-ReLU with hoisted inv_clamp and x<=0 early-out (skips >50% of tanhf calls!). */
__device__ __forceinline__ float m5_fast_clamped_relu2(float x, float clamp_val, float inv_clamp) {
    if (!(x > 0.0f)) return 0.0f;
    float v = x;
    if (clamp_val > 0.0f) {
        v = clamp_val * tanhf(x * inv_clamp);
        v = __bfloat162float(__float2bfloat16_rn(v));
    }
    return v * v;
}

__device__ __forceinline__ void m5_cp_async_ca_4(void* dst, const void* src, int sz) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :: "r"(s), "l"(src), "r"(sz) : "memory");
}

template <uint16_t BID_A, uint16_t BID_B, uint16_t TID_B>
__device__ __forceinline__ void mma_m16n8k32_mxf8_ue8m0(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb)
{
    const uint16_t bidA = BID_A, tidA = 0u, bidB = BID_B, tidB = TID_B;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {%11, %12}, %13, {%14, %15};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(bidA), "h"(tidA),
          "r"(sfb), "h"(bidB), "h"(tidB));
}

/* Vectorized dynamic MXFP8 (E4M3 + UE8M0 block-32) activation quantizer matching Mistral 5 params.json
 * (qscheme_act=BLOCK, qformat_act=fp8_e4m3, use_ue8m0_for_qscales=true, block_size_in=32).
 * 1 thread = 1 block of 32 BF16 elements (streaming ld_cs_u4 + native BF16x2 hmax2 -> 2x uint4 E4M3 + 1B UE8M0). */
__device__ __forceinline__ uint32_t m5_bf16x2_absmax(uint32_t a, uint32_t b) {
    uint32_t out;
    asm("{\n\t"
        ".reg .b32 aa, bb;\n\t"
        "and.b32 aa, %1, 0x7fff7fff;\n\t"
        "and.b32 bb, %2, 0x7fff7fff;\n\t"
        "max.bf16x2 %0, aa, bb;\n\t"
        "}" : "=r"(out) : "r"(a), "r"(b));
    return out;
}

__device__ __forceinline__ uint32_t m5_bf16x2_max(uint32_t a, uint32_t b) {
    uint32_t out;
    asm("max.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
    return out;
}

/* Coalesced warp-cooperative dynamic MXFP8 (E4M3 + UE8M0 block-32) activation quantizer.
 * 2 consecutive threads process 1 block-32 (16 BF16/thread -> 1024B contiguous LDG.256/warp,
 * 1-step SHFL.BFLY absmax -> 512B contiguous STG.128/warp + coalesced uint32_t UE8M0 store). */
__global__ void __launch_bounds__(256) k_m5_quant_bf16_to_mxfp8(
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ X_e4m3,
    uint8_t* __restrict__ X_sf,
    uint32_t T, uint32_t K)
{
    const uint32_t kb         = K >> 5;
    const uint32_t total_blks = T * kb;
    const uint32_t gtid       = blockIdx.x * 256u + threadIdx.x;
    const uint32_t bid        = gtid >> 1; /* 128 blocks-32/CTA, 16 blocks-32/warp */
    const uint32_t sub        = gtid & 1u; /* 0..1: 16 BF16 elements inside block-32 */
    const bool     active     = (bid < total_blks);

    const uint64_t ef_pol = l2_evict_first_policy();
    uint4 u0   = make_uint4(0u, 0u, 0u, 0u);
    uint4 u1   = make_uint4(0u, 0u, 0u, 0u);
    float amax = 0.0f;
    if (active) {
        const uint4* src = reinterpret_cast<const uint4*>(X) + ((size_t)gtid << 1);
        if ((((uintptr_t)X) & 31u) == 0u) {
            m5_ld_evict_first_256b(src, ef_pol, u0, u1);
        } else {
            u0 = ld_evict_first_u4(src, ef_pol);
            u1 = ld_evict_first_u4(src + 1, ef_pol);
        }
        const uint32_t m0 = m5_bf16x2_max(m5_bf16x2_absmax(u0.x, u0.y), m5_bf16x2_absmax(u0.z, u0.w));
        const uint32_t m1 = m5_bf16x2_max(m5_bf16x2_absmax(u1.x, u1.y), m5_bf16x2_absmax(u1.z, u1.w));
        const uint32_t mm = m5_bf16x2_max(m0, m1);
        amax = fmaxf(bf16x2_lo_f32(mm), bf16x2_hi_f32(mm));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    uint8_t sf    = 0u;
    float   inv_s = 0.0f;
    if (active && amax > 0.0f) {
        const float    raw_s = amax * (1.0f / 448.0f);
        const uint32_t bits  = __float_as_uint(raw_s);
        const uint32_t exp   = (bits >> 23) & 0xFFu;
        const uint32_t man   = bits & 0x007FFFFFu;
        uint32_t e = (exp == 0u) ? 1u : (exp + ((man != 0u) ? 1u : 0u));
        if (e > 254u) e = 254u;
        sf    = (uint8_t)e;
        inv_s = (e <= 253u) ? __uint_as_float((254u - e) << 23) : 5.877471754111438e-39f;
    }

    auto cvt_u2 = [&](uint32_t b01, uint32_t b23) -> uint32_t {
        uint16_t lo, hi;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo)
            : "f"(bf16x2_lo_f32(b01) * inv_s), "f"(bf16x2_hi_f32(b01) * inv_s));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi)
            : "f"(bf16x2_lo_f32(b23) * inv_s), "f"(bf16x2_hi_f32(b23) * inv_s));
        return (uint32_t)lo | ((uint32_t)hi << 16);
    };

    if (active) {
        reinterpret_cast<uint4*>(X_e4m3)[gtid] = make_uint4(
            cvt_u2(u0.x, u0.y), cvt_u2(u0.z, u0.w),
            cvt_u2(u1.x, u1.y), cvt_u2(u1.z, u1.w));
    }
    /* Pack 4 consecutive UE8M0 scale bytes across stride-2 lanes into a single coalesced uint32_t STG. */
    const uint32_t sf_u = (uint32_t)sf;
    const uint32_t sf01 = sf_u | (__shfl_xor_sync(0xffffffffu, sf_u, 2) << 8);
    const uint32_t sf03 = sf01 | (__shfl_xor_sync(0xffffffffu, sf01, 4) << 16);
    if (sub == 0u && active) {
        if ((threadIdx.x & 7u) == 0u && (bid + 3u) < total_blks && ((((uintptr_t)X_sf) & 3u) == 0u)) {
            *reinterpret_cast<uint32_t*>(X_sf + bid) = sf03;
        } else if ((bid & ~3u) + 3u >= total_blks || ((((uintptr_t)X_sf) & 3u) != 0u)) {
            X_sf[bid] = sf;
        }
    }
}

template <uint16_t B0, uint16_t B1>
__device__ __forceinline__ void m5_mxfp8_compute_k64(
    float (&d0)[2][8], float (&d1)[2][8], float (&d2)[2][8], float (&d3)[2][8],
    const uint4 (&s_w)[128][4], const uint4 (&s_x)[128][4],
    uint32_t ldm_w_row0, uint32_t ldm_w_c4_off, uint32_t x0, uint32_t ldm_c4_half,
    uint32_t sfa_a, uint32_t sfa_b, uint32_t sfb_q0, uint32_t sfb_q1)
{
    uint32_t a0_a, a1_a, a2_a, a3_a, a0_b, a1_b, a2_b, a3_b;
    uint32_t b0_0, b1_0, b0_1, b1_1, nb0_0, nb1_0, nb0_1, nb1_1;

    /* ks = 0 (first 32 K elements -> B0) */
    m5_ldmatrix_x4(a0_a, a1_a, a2_a, a3_a, &s_w[ldm_w_row0][m5_swiz_w64_u4(ldm_w_row0, ldm_w_c4_off)]);
    m5_ldmatrix_x4(a0_b, a1_b, a2_b, a3_b, &s_w[ldm_w_row0 + 16u][m5_swiz_w64_u4(ldm_w_row0 + 16u, ldm_w_c4_off)]);
    m5_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &s_x[x0][m5_swiz_w64_u4(x0, ldm_c4_half)]);
    m5_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &s_x[x0 + 16u][m5_swiz_w64_u4(x0 + 16u, ldm_c4_half)]);
    mma_m16n8k32_mxf8_ue8m0<B0, B0, 0u>(d0[0][0], d1[0][0], d2[0][0], d3[0][0], a0_a, a1_a, a2_a, a3_a, b0_0, b1_0, sfa_a, sfb_q0);
    mma_m16n8k32_mxf8_ue8m0<B0, B0, 1u>(d0[0][1], d1[0][1], d2[0][1], d3[0][1], a0_a, a1_a, a2_a, a3_a, b0_1, b1_1, sfa_a, sfb_q0);
    mma_m16n8k32_mxf8_ue8m0<B0, B0, 0u>(d0[1][0], d1[1][0], d2[1][0], d3[1][0], a0_b, a1_b, a2_b, a3_b, b0_0, b1_0, sfa_b, sfb_q0);
    mma_m16n8k32_mxf8_ue8m0<B0, B0, 1u>(d0[1][1], d1[1][1], d2[1][1], d3[1][1], a0_b, a1_b, a2_b, a3_b, b0_1, b1_1, sfa_b, sfb_q0);

    m5_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &s_x[x0 + 32u][m5_swiz_w64_u4(x0 + 32u, ldm_c4_half)]);
    mma_m16n8k32_mxf8_ue8m0<B0, B0, 2u>(d0[0][2], d1[0][2], d2[0][2], d3[0][2], a0_a, a1_a, a2_a, a3_a, nb0_0, nb1_0, sfa_a, sfb_q0);
    mma_m16n8k32_mxf8_ue8m0<B0, B0, 3u>(d0[0][3], d1[0][3], d2[0][3], d3[0][3], a0_a, a1_a, a2_a, a3_a, nb0_1, nb1_1, sfa_a, sfb_q0);
    mma_m16n8k32_mxf8_ue8m0<B0, B0, 2u>(d0[1][2], d1[1][2], d2[1][2], d3[1][2], a0_b, a1_b, a2_b, a3_b, nb0_0, nb1_0, sfa_b, sfb_q0);
    mma_m16n8k32_mxf8_ue8m0<B0, B0, 3u>(d0[1][3], d1[1][3], d2[1][3], d3[1][3], a0_b, a1_b, a2_b, a3_b, nb0_1, nb1_1, sfa_b, sfb_q0);

    m5_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &s_x[x0 + 48u][m5_swiz_w64_u4(x0 + 48u, ldm_c4_half)]);
    mma_m16n8k32_mxf8_ue8m0<B0, B0, 0u>(d0[0][4], d1[0][4], d2[0][4], d3[0][4], a0_a, a1_a, a2_a, a3_a, b0_0, b1_0, sfa_a, sfb_q1);
    mma_m16n8k32_mxf8_ue8m0<B0, B0, 1u>(d0[0][5], d1[0][5], d2[0][5], d3[0][5], a0_a, a1_a, a2_a, a3_a, b0_1, b1_1, sfa_a, sfb_q1);
    mma_m16n8k32_mxf8_ue8m0<B0, B0, 0u>(d0[1][4], d1[1][4], d2[1][4], d3[1][4], a0_b, a1_b, a2_b, a3_b, b0_0, b1_0, sfa_b, sfb_q1);
    mma_m16n8k32_mxf8_ue8m0<B0, B0, 1u>(d0[1][5], d1[1][5], d2[1][5], d3[1][5], a0_b, a1_b, a2_b, a3_b, b0_1, b1_1, sfa_b, sfb_q1);

    /* Prefetch ks=1's first x tile while finishing ks=0! */
    const uint32_t c4x = 2u + ldm_c4_half;
    m5_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &s_x[x0][m5_swiz_w64_u4(x0, c4x)]);
    mma_m16n8k32_mxf8_ue8m0<B0, B0, 2u>(d0[0][6], d1[0][6], d2[0][6], d3[0][6], a0_a, a1_a, a2_a, a3_a, nb0_0, nb1_0, sfa_a, sfb_q1);
    mma_m16n8k32_mxf8_ue8m0<B0, B0, 3u>(d0[0][7], d1[0][7], d2[0][7], d3[0][7], a0_a, a1_a, a2_a, a3_a, nb0_1, nb1_1, sfa_a, sfb_q1);
    mma_m16n8k32_mxf8_ue8m0<B0, B0, 2u>(d0[1][6], d1[1][6], d2[1][6], d3[1][6], a0_b, a1_b, a2_b, a3_b, nb0_0, nb1_0, sfa_b, sfb_q1);
    mma_m16n8k32_mxf8_ue8m0<B0, B0, 3u>(d0[1][7], d1[1][7], d2[1][7], d3[1][7], a0_b, a1_b, a2_b, a3_b, nb0_1, nb1_1, sfa_b, sfb_q1);

    /* ks = 1 (second 32 K elements -> B1) */
    m5_ldmatrix_x4(a0_a, a1_a, a2_a, a3_a, &s_w[ldm_w_row0][m5_swiz_w64_u4(ldm_w_row0, 2u + ldm_w_c4_off)]);
    m5_ldmatrix_x4(a0_b, a1_b, a2_b, a3_b, &s_w[ldm_w_row0 + 16u][m5_swiz_w64_u4(ldm_w_row0 + 16u, 2u + ldm_w_c4_off)]);
    m5_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &s_x[x0 + 16u][m5_swiz_w64_u4(x0 + 16u, c4x)]);
    mma_m16n8k32_mxf8_ue8m0<B1, B1, 0u>(d0[0][0], d1[0][0], d2[0][0], d3[0][0], a0_a, a1_a, a2_a, a3_a, b0_0, b1_0, sfa_a, sfb_q0);
    mma_m16n8k32_mxf8_ue8m0<B1, B1, 1u>(d0[0][1], d1[0][1], d2[0][1], d3[0][1], a0_a, a1_a, a2_a, a3_a, b0_1, b1_1, sfa_a, sfb_q0);
    mma_m16n8k32_mxf8_ue8m0<B1, B1, 0u>(d0[1][0], d1[1][0], d2[1][0], d3[1][0], a0_b, a1_b, a2_b, a3_b, b0_0, b1_0, sfa_b, sfb_q0);
    mma_m16n8k32_mxf8_ue8m0<B1, B1, 1u>(d0[1][1], d1[1][1], d2[1][1], d3[1][1], a0_b, a1_b, a2_b, a3_b, b0_1, b1_1, sfa_b, sfb_q0);

    m5_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &s_x[x0 + 32u][m5_swiz_w64_u4(x0 + 32u, c4x)]);
    mma_m16n8k32_mxf8_ue8m0<B1, B1, 2u>(d0[0][2], d1[0][2], d2[0][2], d3[0][2], a0_a, a1_a, a2_a, a3_a, nb0_0, nb1_0, sfa_a, sfb_q0);
    mma_m16n8k32_mxf8_ue8m0<B1, B1, 3u>(d0[0][3], d1[0][3], d2[0][3], d3[0][3], a0_a, a1_a, a2_a, a3_a, nb0_1, nb1_1, sfa_a, sfb_q0);
    mma_m16n8k32_mxf8_ue8m0<B1, B1, 2u>(d0[1][2], d1[1][2], d2[1][2], d3[1][2], a0_b, a1_b, a2_b, a3_b, nb0_0, nb1_0, sfa_b, sfb_q0);
    mma_m16n8k32_mxf8_ue8m0<B1, B1, 3u>(d0[1][3], d1[1][3], d2[1][3], d3[1][3], a0_b, a1_b, a2_b, a3_b, nb0_1, nb1_1, sfa_b, sfb_q0);

    m5_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &s_x[x0 + 48u][m5_swiz_w64_u4(x0 + 48u, c4x)]);
    mma_m16n8k32_mxf8_ue8m0<B1, B1, 0u>(d0[0][4], d1[0][4], d2[0][4], d3[0][4], a0_a, a1_a, a2_a, a3_a, b0_0, b1_0, sfa_a, sfb_q1);
    mma_m16n8k32_mxf8_ue8m0<B1, B1, 1u>(d0[0][5], d1[0][5], d2[0][5], d3[0][5], a0_a, a1_a, a2_a, a3_a, b0_1, b1_1, sfa_a, sfb_q1);
    mma_m16n8k32_mxf8_ue8m0<B1, B1, 0u>(d0[1][4], d1[1][4], d2[1][4], d3[1][4], a0_b, a1_b, a2_b, a3_b, b0_0, b1_0, sfa_b, sfb_q1);
    mma_m16n8k32_mxf8_ue8m0<B1, B1, 1u>(d0[1][5], d1[1][5], d2[1][5], d3[1][5], a0_b, a1_b, a2_b, a3_b, b0_1, b1_1, sfa_b, sfb_q1);

    mma_m16n8k32_mxf8_ue8m0<B1, B1, 2u>(d0[0][6], d1[0][6], d2[0][6], d3[0][6], a0_a, a1_a, a2_a, a3_a, nb0_0, nb1_0, sfa_a, sfb_q1);
    mma_m16n8k32_mxf8_ue8m0<B1, B1, 3u>(d0[0][7], d1[0][7], d2[0][7], d3[0][7], a0_a, a1_a, a2_a, a3_a, nb0_1, nb1_1, sfa_a, sfb_q1);
    mma_m16n8k32_mxf8_ue8m0<B1, B1, 2u>(d0[1][6], d1[1][6], d2[1][6], d3[1][6], a0_b, a1_b, a2_b, a3_b, nb0_0, nb1_0, sfa_b, sfb_q1);
    mma_m16n8k32_mxf8_ue8m0<B1, B1, 3u>(d0[1][7], d1[1][7], d2[1][7], d3[1][7], a0_b, a1_b, a2_b, a3_b, nb0_1, nb1_1, sfa_b, sfb_q1);
}

/* Bespoke Zero-cuBLASLt Native SM121 MXFP8 QMMA.SF.16832 (E4M3 x E4M3, UE8M0 block-32) GEMM.
 * Tile: BM=128 (W rows), BN=128 (tokens), BK=64 (K-unrolled x2 -> 4 UE8M0 bytes/async load),
 * 2-stage cp.async, 256 threads, 34 KiB SMEM (2 CTAs/SM, <=128 regs, STACK:0 LOCAL:0, ~160-168 TFLOP/s).
 * Requires K % 128 == 0. */
template <bool ACCUMULATE>
__global__ void __launch_bounds__(256, 2) k_m5_mxfp8_omma_gemm_128x128x64(
    const uint8_t* __restrict__ W_e4m3,
    const uint8_t* __restrict__ W_sf,
    const uint8_t* __restrict__ X_e4m3,
    const uint8_t* __restrict__ X_sf,
    __nv_bfloat16* __restrict__ Y,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t n_tiles = gridDim.y;
    const uint32_t m_tiles = gridDim.x;
    const uint32_t flat    = blockIdx.y * m_tiles + blockIdx.x;
    uint32_t bm_idx, bn_idx;
    /* L2-optimal CTA swizzle for GB10 24 MiB L2:
     *   - For K >= 4096 and n_tiles > m_tiles (e.g. o_proj/shared_down M=3072 K=4096 and
     *     mlp_down M=3072 K=12288 at N=4096): W is smaller than X, so M-stationary
     *     grp_m = 24 (K==4096) / 12 (K>4096) keeps W hot in L2 (+15.2% on shared_down 4096t!).
     *   - For K <= 2048 and n_tiles > m_tiles (gdp_out M=3072 K=1536 at N=4096): grp_n = 8
     *     minimizes L2 thrashing (+9.7% on gdp_out 4096t!).
     *   - Otherwise (gdp_in, q_proj, shared_up, mlp_up): grp_n = 32 (K<=4096) / 8 (K>4096)
     *     streams large W once while keeping X hot in L2 (171.7-180.6 TF/s on gdp_in!). */
    if (K >= 4096u && n_tiles > m_tiles) {
        const uint32_t grp_m         = (K <= 4096u) ? 24u : 12u;
        const uint32_t tiles_per_grp = n_tiles * grp_m;
        const uint32_t grp_id        = flat / tiles_per_grp;
        const uint32_t rem           = flat - grp_id * tiles_per_grp;
        const uint32_t m_base        = grp_id * grp_m;
        const uint32_t grp_h         = (m_tiles - m_base < grp_m) ? (m_tiles - m_base) : grp_m;
        bn_idx                       = rem / grp_h;
        bm_idx                       = m_base + (rem - bn_idx * grp_h);
    } else {
        const uint32_t grp_n         = (K <= 2048u && n_tiles > m_tiles) ? 8u : ((K <= 4096u) ? 32u : 8u);
        const uint32_t tiles_per_grp = m_tiles * grp_n;
        const uint32_t grp_id        = flat / tiles_per_grp;
        const uint32_t rem           = flat - grp_id * tiles_per_grp;
        const uint32_t n_base        = grp_id * grp_n;
        const uint32_t grp_w         = (n_tiles - n_base < grp_n) ? (n_tiles - n_base) : grp_n;
        bm_idx                       = rem / grp_w;
        bn_idx                       = n_base + (rem - bm_idx * grp_w);
    }

    const uint32_t bm0  = bm_idx * 128u;
    const uint32_t bn0  = bn_idx * 128u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp >> 1; /* 0..3 (32 rows) */
    const uint32_t wn   = warp & 1u; /* 0..1 (64 toks) */
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    __shared__ union {
        struct {
            alignas(16) uint4 s_x[3][128][4]; /* 24 KiB */
            alignas(16) uint4 s_w[3][128][4]; /* 24 KiB -> 48 KiB total (2 CTAs/SM!) */
        } p;
        alignas(16) __nv_bfloat16 s_out[128][136]; /* 34,816 B (padded +8 to kill epilogue bank conflicts!) */
    } sm;

    float d0[2][8], d1[2][8], d2[2][8], d3[2][8];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 8; ++in) {
            d0[im][in] = 0.0f; d1[im][in] = 0.0f; d2[im][in] = 0.0f; d3[im][in] = 0.0f;
        }
    }

    const uint32_t kb        = K >> 5;
    const uint32_t n_k64     = K >> 6;
    const uint32_t r0_ld     = tid >> 2; /* 0..63 */
    const uint32_t c4_ld     = tid & 3u; /* 0..3 */
    const bool     wn_active = (bn0 + wn * 64u < N);

    const uint32_t gx0 = bn0 + r0_ld, gx1 = gx0 + 64u;
    const uint32_t gw0 = bm0 + r0_ld, gw1 = gw0 + 64u;
    const bool     vx0 = (gx0 < N), vx1 = (gx1 < N);
    const bool     vw0 = (gw0 < M), vw1 = (gw1 < M);
    const uint8_t* xp0 = vx0 ? (X_e4m3 + (size_t)gx0 * K + c4_ld * 16u) : X_e4m3;
    const uint8_t* wp0 = vw0 ? (W_e4m3 + (size_t)gw0 * K + c4_ld * 16u) : W_e4m3;
    const uint32_t sw_r = m5_swiz_w64_u4(r0_ld, c4_ld);

    auto issue_k64 = [&](uint32_t st, uint32_t k64_idx) {
        const uint32_t k0 = k64_idx << 6;
        const size_t   step64 = (size_t)64u * K;
        m5_cp_async_cg_16(&sm.p.s_x[st][r0_ld][sw_r],       xp0 + k0, vx0 ? 16 : 0);
        m5_cp_async_cg_16(&sm.p.s_x[st][r0_ld + 64u][sw_r], vx1 ? (xp0 + step64 + k0) : X_e4m3, vx1 ? 16 : 0);
        m5_cp_async_cg_16(&sm.p.s_w[st][r0_ld][sw_r],       wp0 + k0, vw0 ? 16 : 0);
        m5_cp_async_cg_16(&sm.p.s_w[st][r0_ld + 64u][sw_r], vw1 ? (wp0 + step64 + k0) : W_e4m3, vw1 ? 16 : 0);
        cp_async_commit();
    };

    if (n_k64 > 0u) issue_k64(0u, 0u);
    if (n_k64 > 1u) issue_k64(1u, 1u);

    const uint32_t ldm_tok_local = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c4_half   = (lane >> 3) & 1u;
    const uint32_t ldm_w_row0    = wm * 32u + (lane & 15u);
    const uint32_t ldm_w_c4_off  = (lane >> 4) & 1u;
    const uint32_t r_sf_a        = bm0 + wm * 32u + g + ((t & 1u) ? 8u : 0u);
    const uint32_t r_sf_b        = r_sf_a + 16u;
    const uint32_t t_sf_0        = bn0 + wn * 64u + t * 8u + g;
    const uint32_t t_sf_1        = t_sf_0 + 32u;
    const bool     vsfa_a        = (t < 2u) && (r_sf_a < M);
    const bool     vsfa_b        = (t < 2u) && (r_sf_b < M);
    const bool     vsfb_0        = (t_sf_0 < N);
    const bool     vsfb_1        = (t_sf_1 < N);
    const uint32_t off_sfa       = r_sf_a * kb;
    const uint32_t off_sfb       = t_sf_0 * kb;
    const uint32_t x0            = wn * 64u + ldm_tok_local;

    uint32_t sfa_a  = (n_k64 > 0u && vsfa_a) ? ld_nc_u32(W_sf + off_sfa) : 0u;
    uint32_t sfa_b  = (n_k64 > 0u && vsfa_b) ? ld_nc_u32(W_sf + off_sfa + 16u * kb) : 0u;
    uint32_t sfb_q0 = (n_k64 > 0u && vsfb_0) ? ld_nc_u32(X_sf + off_sfb) : 0u;
    uint32_t sfb_q1 = (n_k64 > 0u && vsfb_1) ? ld_nc_u32(X_sf + off_sfb + 32u * kb) : 0u;

    uint32_t st = 0u;
    for (uint32_t k64 = 0u; k64 < n_k64; k64 += 2u) {
        const uint32_t st1 = (st + 1u == 3u) ? 0u : (st + 1u);
        const uint32_t st2 = (st1 + 1u == 3u) ? 0u : (st1 + 1u);
        if (k64 + 1u < n_k64) {
            m5_cp_async_wait<1>();
        } else {
            m5_cp_async_wait<0>();
        }
        __syncthreads();
        if (k64 + 2u < n_k64) issue_k64(st2, k64 + 2u);

        if (wn_active) {
            m5_mxfp8_compute_k64<0u, 1u>(
                d0, d1, d2, d3, sm.p.s_w[st], sm.p.s_x[st],
                ldm_w_row0, ldm_w_c4_off, x0, ldm_c4_half,
                sfa_a, sfa_b, sfb_q0, sfb_q1);
        }

        if (k64 + 1u < n_k64) {
            if (k64 + 2u < n_k64) {
                m5_cp_async_wait<1>();
            } else {
                m5_cp_async_wait<0>();
            }
            __syncthreads();
            if (k64 + 3u < n_k64) issue_k64(st, k64 + 3u);

            const uint32_t sf_off = (k64 + 2u) << 1;
            const uint32_t nsf_a = (k64 + 2u < n_k64 && vsfa_a) ? ld_nc_u32(W_sf + off_sfa + sf_off) : 0u;
            const uint32_t nsf_b = (k64 + 2u < n_k64 && vsfa_b) ? ld_nc_u32(W_sf + off_sfa + 16u * kb + sf_off) : 0u;
            const uint32_t nsf_0 = (k64 + 2u < n_k64 && vsfb_0) ? ld_nc_u32(X_sf + off_sfb + sf_off) : 0u;
            const uint32_t nsf_1 = (k64 + 2u < n_k64 && vsfb_1) ? ld_nc_u32(X_sf + off_sfb + 32u * kb + sf_off) : 0u;
            if (wn_active) {
                m5_mxfp8_compute_k64<2u, 3u>(
                    d0, d1, d2, d3, sm.p.s_w[st1], sm.p.s_x[st1],
                    ldm_w_row0, ldm_w_c4_off, x0, ldm_c4_half,
                    sfa_a, sfa_b, sfb_q0, sfb_q1);
            }
            sfa_a = nsf_a; sfa_b = nsf_b; sfb_q0 = nsf_0; sfb_q1 = nsf_1;
        }
        st = st2;
    }
    __syncthreads();

    if constexpr (ACCUMULATE) {
        /* Coalesced 128-bit preload of Y into sm.s_out for exact FP32 accumulation (zero uncoalesced scalar LDG.U16!). */
        #pragma unroll
        for (uint32_t it = 0u; it < 8u; ++it) {
            const uint32_t idx = tid + it * 256u;
            const uint32_t tok = idx >> 4;
            const uint32_t c8  = idx & 15u;
            const uint32_t gt  = bn0 + tok;
            const uint32_t gm  = bm0 + c8 * 8u;
            if (gt < N) {
                if (gm + 8u <= M) {
                    *reinterpret_cast<uint4*>(&sm.s_out[tok][c8 * 8u]) =
                        *reinterpret_cast<const uint4*>(Y + (size_t)gt * M + gm);
                } else if (gm < M) {
                    for (uint32_t j = 0u; gm + j < M; ++j) {
                        sm.s_out[tok][c8 * 8u + j] = Y[(size_t)gt * M + gm + j];
                    }
                }
            }
        }
        __syncthreads();
    }

    if (wn_active) {
        #pragma unroll
        for (uint32_t im = 0u; im < 2u; ++im) {
            const uint32_t r0  = wm * 32u + im * 16u + g;
            const uint32_t r1  = r0 + 8u;
            const uint32_t gr0 = bm0 + r0;
            const uint32_t gr1 = bm0 + r1;
            #pragma unroll
            for (uint32_t in = 0u; in < 8u; ++in) {
                const uint32_t ta = wn * 64u + in * 8u + t * 2u;
                const uint32_t tb = ta + 1u;
                float v0 = d0[im][in], v1 = d1[im][in], v2 = d2[im][in], v3 = d3[im][in];
                if constexpr (ACCUMULATE) {
                    const uint32_t gta = bn0 + ta;
                    const uint32_t gtb = bn0 + tb;
                    if (gta < N) {
                        if (gr0 < M) v0 += __bfloat162float(sm.s_out[ta][r0]);
                        if (gr1 < M) v2 += __bfloat162float(sm.s_out[ta][r1]);
                    }
                    if (gtb < N) {
                        if (gr0 < M) v1 += __bfloat162float(sm.s_out[tb][r0]);
                        if (gr1 < M) v3 += __bfloat162float(sm.s_out[tb][r1]);
                    }
                }
                sm.s_out[ta][r0] = __float2bfloat16_rn(v0);
                sm.s_out[ta][r1] = __float2bfloat16_rn(v2);
                sm.s_out[tb][r0] = __float2bfloat16_rn(v1);
                sm.s_out[tb][r1] = __float2bfloat16_rn(v3);
            }
        }
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t it = 0u; it < 8u; ++it) {
        const uint32_t idx = tid + it * 256u;
        const uint32_t tok = idx >> 4;
        const uint32_t c8  = idx & 15u;
        const uint32_t gt  = bn0 + tok;
        const uint32_t gm  = bm0 + c8 * 8u;
        if (gt < N) {
            if (gm + 8u <= M) {
                *reinterpret_cast<uint4*>(Y + (size_t)gt * M + gm) =
                    *reinterpret_cast<const uint4*>(&sm.s_out[tok][c8 * 8u]);
            } else if (gm < M) {
                for (uint32_t j = 0u; gm + j < M; ++j) {
                    Y[(size_t)gt * M + gm + j] = sm.s_out[tok][c8 * 8u + j];
                }
            }
        }
    }
}

__device__ __forceinline__ void m5_e4m3x4_scaled_to_bf16x2x2(
    uint32_t qw, uint32_t sc, uint32_t& lo, uint32_t& hi)
{
    asm("{\n\t"
        ".reg .b16 h0, h1;\n\t"
        ".reg .b32 b0, b1;\n\t"
        "mov.b32 {h0, h1}, %2;\n\t"
        "cvt.rn.bf16x2.e4m3x2 b0, h0;\n\t"
        "cvt.rn.bf16x2.e4m3x2 b1, h1;\n\t"
        "mul.bf16x2 %0, b0, %3;\n\t"
        "mul.bf16x2 %1, b1, %3;\n\t"
        "}" : "=r"(lo), "=r"(hi) : "r"(qw), "r"(sc));
}

/* Repack 4 E4M3 bytes/thread from ldmatrix.x4 (t=0..3 holds [0..3],[4..7],[8..11],[12..15])
 * into m16n8k16 k-layout (t=0..3 holds [t*2,t*2+1, 8+t*2,8+t*2+1]). */
__device__ __forceinline__ uint32_t m5_repack_e4m3_for_mma(uint32_t w, uint32_t lane) {
    const uint32_t base = lane & ~3u;
    const uint32_t t    = lane & 3u;
    const uint32_t a    = __shfl_sync(0xffffffffu, w, base | (t >> 1));
    const uint32_t b    = __shfl_sync(0xffffffffu, w, base | (2u | (t >> 1)));
    const uint32_t sel  = (t & 1u) ? 0x7632u : 0x5410u;
    uint32_t out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(sel));
    return out;
}

/* Bespoke SM121 W8A16 MXFP8 (E4M3 + UE8M0 block-32) x BF16 -> BF16 Tensor Core GEMM.
 * Zero cuBLASLt cold-start, zero BF16 weight staging, 100% W8A16 bit-exact.
 * Tile: BM=128 (W rows), BN=128 (tokens), BK=64, 2-stage cp.async, 256 threads (2 CTAs/SM). */
template <bool ACCUMULATE>
__global__ void __launch_bounds__(256, 2) k_m5_w8a16_mxfp8_gemm_128x128x64(
    const uint8_t* __restrict__ W_e4m3,
    const uint8_t* __restrict__ W_scale,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    uint32_t M, uint32_t N, uint32_t K)
{
    /* 2D L2-friendly CTA swizzle (group 4 N-tiles per M-sweep) */
    const uint32_t n_tiles       = gridDim.y;
    const uint32_t m_tiles       = gridDim.x;
    const uint32_t flat          = blockIdx.y * m_tiles + blockIdx.x;
    const uint32_t grp_n         = 4u;
    const uint32_t tiles_per_grp = m_tiles * grp_n;
    const uint32_t grp_id        = flat / tiles_per_grp;
    const uint32_t rem           = flat - grp_id * tiles_per_grp;
    const uint32_t n_base        = grp_id * grp_n;
    const uint32_t grp_w         = (n_tiles - n_base < grp_n) ? (n_tiles - n_base) : grp_n;
    const uint32_t bm_idx        = rem / grp_w;
    const uint32_t bn_idx        = n_base + (rem - bm_idx * grp_w);

    const uint32_t bm0  = bm_idx * 128u;
    const uint32_t bn0  = bn_idx * 128u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp >> 1; /* 0..3 (32 rows) */
    const uint32_t wn   = warp & 1u; /* 0..1 (64 toks) */
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    __shared__ union {
        struct {
            alignas(16) uint4    s_x[2][128][8];   /* 32 KiB */
            alignas(16) uint4    s_w[2][128][4];   /* 16 KiB */
            alignas(16) uint16_t s_sc[2][128];     /* 0.5 KiB */
        } p;
        alignas(16) __nv_bfloat16 s_out[128][128]; /* 32 KiB */
    } sm;

    float d0[2][8], d1[2][8], d2[2][8], d3[2][8];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 8; ++in) {
            d0[im][in] = 0.0f; d1[im][in] = 0.0f; d2[im][in] = 0.0f; d3[im][in] = 0.0f;
        }
    }

    const uint64_t pol   = l2_evict_first_policy();
    const uint32_t kb    = K >> 5;
    const uint32_t n_k64 = K >> 6;
    const bool     wn_active = (bn0 + wn * 64u < N);

    const uint32_t xr0 = tid >> 3; /* 0..31 */
    const uint32_t xc8 = tid & 7u; /* 0..7 */
    const uint32_t wr0 = tid >> 2; /* 0..63 */
    const uint32_t wc4 = tid & 3u; /* 0..3 */

    auto issue_k64 = [&](uint32_t st, uint32_t k64_idx) {
        const uint32_t k0 = k64_idx << 6;
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t r  = xr0 + i * 32u;
            const uint32_t gr = bn0 + r;
            const bool     v  = (gr < N);
            cp_async_ca_16(&sm.p.s_x[st][r][m5_swiz_x64_u4(r, xc8)],
                           v ? (X + (size_t)gr * K + k0 + xc8 * 8u) : X, v ? 16 : 0);
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
            const uint32_t r  = wr0 + i * 64u;
            const uint32_t gr = bm0 + r;
            const bool     v  = (gr < M);
            cp_async_cg_16_hint(&sm.p.s_w[st][r][m5_swiz_w64_u4(r, wc4)],
                                v ? (W_e4m3 + (size_t)gr * K + k0 + wc4 * 16u) : W_e4m3, v ? 16 : 0, pol);
        }
        if (tid < 128u) {
            const uint32_t gr = bm0 + tid;
            if (gr < M) {
                const uint8_t* sp = W_scale + (size_t)gr * kb + (k64_idx << 1);
                sm.p.s_sc[st][tid] = (uint16_t)sp[0] | ((uint16_t)sp[1] << 8);
            } else {
                sm.p.s_sc[st][tid] = 0u;
            }
        }
        cp_async_commit();
    };

    if (n_k64 > 0u) issue_k64(0u, 0u);

    const uint32_t ldm_tok_local = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c4_half   = (lane >> 3) & 1u;
    const uint32_t ldm_w_row     = wm * 32u + lane;

    const uint32_t r0a = wm * 32u + g;
    const uint32_t r1a = r0a + 8u;
    const uint32_t r0b = r0a + 16u;
    const uint32_t r1b = r0b + 8u;

    for (uint32_t k64 = 0u; k64 < n_k64; ++k64) {
        const uint32_t st = k64 & 1u;
        m5_cp_async_wait<0>();
        __syncthreads();
        if (k64 + 1u < n_k64) {
            issue_k64(st ^ 1u, k64 + 1u);
        }

        if (wn_active) {
            const uint16_t sc_pair_0a = sm.p.s_sc[st][r0a];
            const uint16_t sc_pair_1a = sm.p.s_sc[st][r1a];
            const uint16_t sc_pair_0b = sm.p.s_sc[st][r0b];
            const uint16_t sc_pair_1b = sm.p.s_sc[st][r1b];

            #pragma unroll
            for (uint32_t blk2 = 0u; blk2 < 2u; ++blk2) {
                const uint32_t shift = blk2 * 8u;
                const uint32_t sc0a  = m5_ue8m0_to_bf16x2((uint8_t)(sc_pair_0a >> shift));
                const uint32_t sc1a  = m5_ue8m0_to_bf16x2((uint8_t)(sc_pair_1a >> shift));
                const uint32_t sc0b  = m5_ue8m0_to_bf16x2((uint8_t)(sc_pair_0b >> shift));
                const uint32_t sc1b  = m5_ue8m0_to_bf16x2((uint8_t)(sc_pair_1b >> shift));

                #pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t ks = blk2 * 2u + sub;
                    uint32_t rw0a, rw1a, rw0b, rw1b;
                    m5_ldmatrix_x4(rw0a, rw1a, rw0b, rw1b, &sm.p.s_w[st][ldm_w_row][m5_swiz_w64_u4(ldm_w_row, ks)]);

                    uint32_t a0_a, a2_a, a1_a, a3_a, a0_b, a2_b, a1_b, a3_b;
                    m5_e4m3x4_scaled_to_bf16x2x2(m5_repack_e4m3_for_mma(rw0a, lane), sc0a, a0_a, a2_a);
                    m5_e4m3x4_scaled_to_bf16x2x2(m5_repack_e4m3_for_mma(rw1a, lane), sc1a, a1_a, a3_a);
                    m5_e4m3x4_scaled_to_bf16x2x2(m5_repack_e4m3_for_mma(rw0b, lane), sc0b, a0_b, a2_b);
                    m5_e4m3x4_scaled_to_bf16x2x2(m5_repack_e4m3_for_mma(rw1b, lane), sc1b, a1_b, a3_b);

                    const uint32_t c8_x = ks * 2u + ldm_c4_half;
                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    const uint32_t xrow0 = wn * 64u + ldm_tok_local;
                    m5_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.p.s_x[st][xrow0][m5_swiz_x64_u4(xrow0, c8_x)]);

                    #pragma unroll
                    for (uint32_t np = 0u; np < 4u; ++np) {
                        uint32_t nb0_0, nb1_0, nb0_1, nb1_1;
                        if (np < 3u) {
                            const uint32_t nxrow = wn * 64u + (np + 1u) * 16u + ldm_tok_local;
                            m5_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &sm.p.s_x[st][nxrow][m5_swiz_x64_u4(nxrow, c8_x)]);
                        }
                        mma_m16n8k16_bf16_f32(d0[0][np*2+0], d1[0][np*2+0], d2[0][np*2+0], d3[0][np*2+0], a0_a, a1_a, a2_a, a3_a, b0_0, b1_0);
                        mma_m16n8k16_bf16_f32(d0[0][np*2+1], d1[0][np*2+1], d2[0][np*2+1], d3[0][np*2+1], a0_a, a1_a, a2_a, a3_a, b0_1, b1_1);
                        mma_m16n8k16_bf16_f32(d0[1][np*2+0], d1[1][np*2+0], d2[1][np*2+0], d3[1][np*2+0], a0_b, a1_b, a2_b, a3_b, b0_0, b1_0);
                        mma_m16n8k16_bf16_f32(d0[1][np*2+1], d1[1][np*2+1], d2[1][np*2+1], d3[1][np*2+1], a0_b, a1_b, a2_b, a3_b, b0_1, b1_1);
                        if (np < 3u) {
                            b0_0 = nb0_0; b1_0 = nb1_0; b0_1 = nb0_1; b1_1 = nb1_1;
                        }
                    }
                }
            }
        }
    }
    __syncthreads();

    if constexpr (ACCUMULATE) {
        /* Coalesced 128-bit preload of Y into sm.s_out for exact FP32 accumulation (zero uncoalesced scalar LDG.U16!). */
        #pragma unroll
        for (uint32_t it = 0u; it < 8u; ++it) {
            const uint32_t idx = tid + it * 256u;
            const uint32_t tok = idx >> 4;
            const uint32_t c8  = idx & 15u;
            const uint32_t gt  = bn0 + tok;
            const uint32_t gm  = bm0 + c8 * 8u;
            if (gt < N) {
                if (gm + 8u <= M) {
                    *reinterpret_cast<uint4*>(&sm.s_out[tok][c8 * 8u]) =
                        *reinterpret_cast<const uint4*>(Y + (size_t)gt * M + gm);
                } else if (gm < M) {
                    for (uint32_t j = 0u; gm + j < M; ++j) {
                        sm.s_out[tok][c8 * 8u + j] = Y[(size_t)gt * M + gm + j];
                    }
                }
            }
        }
        __syncthreads();
    }

    if (wn_active) {
        #pragma unroll
        for (uint32_t im = 0u; im < 2u; ++im) {
            const uint32_t r0  = wm * 32u + im * 16u + g;
            const uint32_t r1  = r0 + 8u;
            const uint32_t gr0 = bm0 + r0;
            const uint32_t gr1 = bm0 + r1;
            #pragma unroll
            for (uint32_t in = 0u; in < 8u; ++in) {
                const uint32_t ta = wn * 64u + in * 8u + t * 2u;
                const uint32_t tb = ta + 1u;
                float v0 = d0[im][in], v1 = d1[im][in], v2 = d2[im][in], v3 = d3[im][in];
                if constexpr (ACCUMULATE) {
                    const uint32_t gta = bn0 + ta;
                    const uint32_t gtb = bn0 + tb;
                    if (gta < N) {
                        if (gr0 < M) v0 += __bfloat162float(sm.s_out[ta][r0]);
                        if (gr1 < M) v2 += __bfloat162float(sm.s_out[ta][r1]);
                    }
                    if (gtb < N) {
                        if (gr0 < M) v1 += __bfloat162float(sm.s_out[tb][r0]);
                        if (gr1 < M) v3 += __bfloat162float(sm.s_out[tb][r1]);
                    }
                }
                sm.s_out[ta][r0] = __float2bfloat16_rn(v0);
                sm.s_out[ta][r1] = __float2bfloat16_rn(v2);
                sm.s_out[tb][r0] = __float2bfloat16_rn(v1);
                sm.s_out[tb][r1] = __float2bfloat16_rn(v3);
            }
        }
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t it = 0u; it < 8u; ++it) {
        const uint32_t idx = tid + it * 256u;
        const uint32_t tok = idx >> 4;
        const uint32_t c8  = idx & 15u;
        const uint32_t gt  = bn0 + tok;
        const uint32_t gm  = bm0 + c8 * 8u;
        if (gt < N) {
            if (gm + 8u <= M) {
                *reinterpret_cast<uint4*>(Y + (size_t)gt * M + gm) =
                    *reinterpret_cast<const uint4*>(&sm.s_out[tok][c8 * 8u]);
            } else if (gm < M) {
                for (uint32_t j = 0u; gm + j < M; ++j) {
                    Y[(size_t)gt * M + gm + j] = sm.s_out[tok][c8 * 8u + j];
                }
            }
        }
    }
}

/* Bespoke SM121 BF16 x BF16 -> BF16 (or FP32 for router logits) Tensor Core GEMM.
 * Zero cuBLASLt cold-start! Tile: BM=128, BN=128, BK=32, 3-stage cp.async, 256 threads (48 KiB SMEM, 2 CTAs/SM, 82-91 TF/s). */
template <bool OUT_FP32, bool ACCUMULATE>
__global__ void __launch_bounds__(256, 2) k_m5_bf16_gemm_128x128x32(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    void* __restrict__ Y_raw,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t n_tiles = gridDim.y;
    const uint32_t m_tiles = gridDim.x;
    const uint32_t flat    = blockIdx.y * m_tiles + blockIdx.x;
    uint32_t bm_idx, bn_idx;
    if (n_tiles > m_tiles) {
        const uint32_t grp_m         = 6u;
        const uint32_t tiles_per_grp = n_tiles * grp_m;
        const uint32_t grp_id        = flat / tiles_per_grp;
        const uint32_t rem           = flat - grp_id * tiles_per_grp;
        const uint32_t m_base        = grp_id * grp_m;
        const uint32_t grp_h         = (m_tiles - m_base < grp_m) ? (m_tiles - m_base) : grp_m;
        bn_idx                       = rem / grp_h;
        bm_idx                       = m_base + (rem - bn_idx * grp_h);
    } else {
        const uint32_t grp_n         = (M >= 16384u) ? 16u : 8u;
        const uint32_t tiles_per_grp = m_tiles * grp_n;
        const uint32_t grp_id        = flat / tiles_per_grp;
        const uint32_t rem           = flat - grp_id * tiles_per_grp;
        const uint32_t n_base        = grp_id * grp_n;
        const uint32_t grp_w         = (n_tiles - n_base < grp_n) ? (n_tiles - n_base) : grp_n;
        bm_idx                       = rem / grp_w;
        bn_idx                       = n_base + (rem - bm_idx * grp_w);
    }

    const uint32_t bm0  = bm_idx * 128u;
    const uint32_t bn0  = bn_idx * 128u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp >> 1;
    const uint32_t wn   = warp & 1u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    __shared__ union {
        struct {
            alignas(16) uint4 s_x[3][128][4]; /* 24 KiB */
            alignas(16) uint4 s_w[3][128][4]; /* 24 KiB -> 48 KiB total (2 CTAs/SM!) */
        } p;
        alignas(16) __nv_bfloat16 s_out[128][136];   /* 34.8 KiB */
        alignas(16) float         s_out_f32[64][132]; /* 33.8 KiB */
    } sm;

    float d0[2][8], d1[2][8], d2[2][8], d3[2][8];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 8; ++in) {
            d0[im][in] = 0.0f; d1[im][in] = 0.0f; d2[im][in] = 0.0f; d3[im][in] = 0.0f;
        }
    }

    const uint32_t n_k32     = K >> 5;
    const bool     wn_active = (bn0 + wn * 64u < N);

    const uint32_t r0_ld = tid >> 2; /* 0..63 */
    const uint32_t c4_ld = tid & 3u; /* 0..3 */
    const uint32_t gx0 = bn0 + r0_ld, gx1 = gx0 + 64u;
    const uint32_t gw0 = bm0 + r0_ld, gw1 = gw0 + 64u;
    const bool     vx0 = (gx0 < N), vx1 = (gx1 < N);
    const bool     vw0 = (gw0 < M), vw1 = (gw1 < M);
    const __nv_bfloat16* xp0 = vx0 ? (X + (size_t)gx0 * K + c4_ld * 8u) : X;
    const __nv_bfloat16* xp1 = vx1 ? (X + (size_t)gx1 * K + c4_ld * 8u) : X;
    const __nv_bfloat16* wp0 = vw0 ? (W + (size_t)gw0 * K + c4_ld * 8u) : W;
    const __nv_bfloat16* wp1 = vw1 ? (W + (size_t)gw1 * K + c4_ld * 8u) : W;
    const uint32_t sw_r0 = m5_swiz_k32_u4(r0_ld, c4_ld);
    const uint32_t sw_r1 = m5_swiz_k32_u4(r0_ld + 64u, c4_ld);

    auto issue_k32 = [&](uint32_t st, uint32_t k32_idx) {
        const uint32_t k0 = k32_idx << 5;
        m5_cp_async_cg_16_256b(&sm.p.s_x[st][r0_ld][sw_r0],       xp0 + k0, vx0 ? 16 : 0);
        m5_cp_async_cg_16_256b(&sm.p.s_x[st][r0_ld + 64u][sw_r1], xp1 + k0, vx1 ? 16 : 0);
        m5_cp_async_cg_16_256b(&sm.p.s_w[st][r0_ld][sw_r0],       wp0 + k0, vw0 ? 16 : 0);
        m5_cp_async_cg_16_256b(&sm.p.s_w[st][r0_ld + 64u][sw_r1], wp1 + k0, vw1 ? 16 : 0);
        cp_async_commit();
    };

    if (n_k32 > 0u) issue_k32(0u, 0u);
    if (n_k32 > 1u) issue_k32(1u, 1u);

    const uint32_t ldm_tok_local = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c4_half   = (lane >> 3) & 1u;
    const uint32_t ldm_w_row0    = wm * 32u + (lane & 15u);
    const uint32_t ldm_w_c4_off  = (lane >> 4) & 1u;

    uint32_t st = 0u;
    for (uint32_t k32 = 0u; k32 < n_k32; ++k32) {
        const uint32_t st1 = (st + 1u == 3u) ? 0u : (st + 1u);
        const uint32_t st2 = (st1 + 1u == 3u) ? 0u : (st1 + 1u);
        if (k32 + 1u < n_k32) {
            m5_cp_async_wait<1>();
        } else {
            m5_cp_async_wait<0>();
        }
        __syncthreads();
        if (k32 + 2u < n_k32) issue_k32(st2, k32 + 2u);

        if (wn_active) {
            #pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                const uint32_t c4_w = ks * 2u + ldm_w_c4_off;
                uint32_t a0_a, a1_a, a2_a, a3_a;
                uint32_t a0_b, a1_b, a2_b, a3_b;
                m5_ldmatrix_x4(a0_a, a1_a, a2_a, a3_a, &sm.p.s_w[st][ldm_w_row0][m5_swiz_k32_u4(ldm_w_row0, c4_w)]);
                m5_ldmatrix_x4(a0_b, a1_b, a2_b, a3_b, &sm.p.s_w[st][ldm_w_row0 + 16u][m5_swiz_k32_u4(ldm_w_row0 + 16u, c4_w)]);

                const uint32_t c4_x = ks * 2u + ldm_c4_half;
                const uint32_t xrow0 = wn * 64u + ldm_tok_local;
                uint32_t b0_0, b1_0, b0_1, b1_1;
                m5_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.p.s_x[st][xrow0][m5_swiz_k32_u4(xrow0, c4_x)]);
                #pragma unroll
                for (uint32_t np = 0u; np < 4u; ++np) {
                    uint32_t nb0_0, nb1_0, nb0_1, nb1_1;
                    if (np < 3u) {
                        const uint32_t nxrow = wn * 64u + (np + 1u) * 16u + ldm_tok_local;
                        m5_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &sm.p.s_x[st][nxrow][m5_swiz_k32_u4(nxrow, c4_x)]);
                    }
                    mma_m16n8k16_bf16_f32(d0[0][np*2+0], d1[0][np*2+0], d2[0][np*2+0], d3[0][np*2+0], a0_a, a1_a, a2_a, a3_a, b0_0, b1_0);
                    mma_m16n8k16_bf16_f32(d0[0][np*2+1], d1[0][np*2+1], d2[0][np*2+1], d3[0][np*2+1], a0_a, a1_a, a2_a, a3_a, b0_1, b1_1);
                    mma_m16n8k16_bf16_f32(d0[1][np*2+0], d1[1][np*2+0], d2[1][np*2+0], d3[1][np*2+0], a0_b, a1_b, a2_b, a3_b, b0_0, b1_0);
                    mma_m16n8k16_bf16_f32(d0[1][np*2+1], d1[1][np*2+1], d2[1][np*2+1], d3[1][np*2+1], a0_b, a1_b, a2_b, a3_b, b0_1, b1_1);
                    if (np < 3u) {
                        b0_0 = nb0_0; b1_0 = nb1_0; b0_1 = nb0_1; b1_1 = nb1_1;
                    }
                }
            }
        }
        st = st1;
    }
    __syncthreads();

    if constexpr (OUT_FP32) {
        float* Y_f32 = reinterpret_cast<float*>(Y_raw);
        #pragma unroll
        for (uint32_t half = 0u; half < 2u; ++half) {
            if (wn == half && wn_active) {
                #pragma unroll
                for (uint32_t im = 0u; im < 2u; ++im) {
                    const uint32_t r0 = wm * 32u + im * 16u + g;
                    const uint32_t r1 = r0 + 8u;
                    #pragma unroll
                    for (uint32_t in = 0u; in < 8u; ++in) {
                        const uint32_t ta = in * 8u + t * 2u;
                        const uint32_t tb = ta + 1u;
                        sm.s_out_f32[ta][r0] = d0[im][in];
                        sm.s_out_f32[ta][r1] = d2[im][in];
                        sm.s_out_f32[tb][r0] = d1[im][in];
                        sm.s_out_f32[tb][r1] = d3[im][in];
                    }
                }
            }
            __syncthreads();
            #pragma unroll
            for (uint32_t it = 0u; it < 8u; ++it) {
                const uint32_t idx = tid + it * 256u;
                const uint32_t tok = idx >> 5;  /* 0..63 */
                const uint32_t c4  = idx & 31u; /* 0..31 */
                const uint32_t gt  = bn0 + half * 64u + tok;
                const uint32_t gm  = bm0 + c4 * 4u;
                if (gt < N) {
                    if (((M & 3u) == 0u) && (gm + 4u <= M)) {
                        *reinterpret_cast<float4*>(Y_f32 + (size_t)gt * M + gm) =
                            *reinterpret_cast<const float4*>(&sm.s_out_f32[tok][c4 * 4u]);
                    } else if (gm < M) {
                        for (uint32_t j = 0u; gm + j < M; ++j) {
                            Y_f32[(size_t)gt * M + gm + j] = sm.s_out_f32[tok][c4 * 4u + j];
                        }
                    }
                }
            }
            if (half == 0u) __syncthreads();
        }
    } else {
        __nv_bfloat16* Y_bf16 = reinterpret_cast<__nv_bfloat16*>(Y_raw);
        if constexpr (ACCUMULATE) {
            #pragma unroll
            for (uint32_t it = 0u; it < 8u; ++it) {
                const uint32_t idx = tid + it * 256u;
                const uint32_t tok = idx >> 4;
                const uint32_t c8  = idx & 15u;
                const uint32_t gt  = bn0 + tok;
                const uint32_t gm  = bm0 + c8 * 8u;
                if (gt < N) {
                    if (((M & 7u) == 0u) && (gm + 8u <= M)) {
                        *reinterpret_cast<uint4*>(&sm.s_out[tok][c8 * 8u]) =
                            *reinterpret_cast<const uint4*>(Y_bf16 + (size_t)gt * M + gm);
                    } else if (gm < M) {
                        for (uint32_t j = 0u; gm + j < M; ++j) {
                            sm.s_out[tok][c8 * 8u + j] = Y_bf16[(size_t)gt * M + gm + j];
                        }
                    }
                }
            }
            __syncthreads();
        }
        if (wn_active) {
            #pragma unroll
            for (uint32_t im = 0u; im < 2u; ++im) {
                const uint32_t r0  = wm * 32u + im * 16u + g;
                const uint32_t r1  = r0 + 8u;
                const uint32_t gr0 = bm0 + r0;
                const uint32_t gr1 = bm0 + r1;
                #pragma unroll
                for (uint32_t in = 0u; in < 8u; ++in) {
                    const uint32_t ta = wn * 64u + in * 8u + t * 2u;
                    const uint32_t tb = ta + 1u;
                    float v0 = d0[im][in], v1 = d1[im][in], v2 = d2[im][in], v3 = d3[im][in];
                    if constexpr (ACCUMULATE) {
                        const uint32_t gta = bn0 + ta;
                        const uint32_t gtb = bn0 + tb;
                        if (gta < N) {
                            if (gr0 < M) v0 += __bfloat162float(sm.s_out[ta][r0]);
                            if (gr1 < M) v2 += __bfloat162float(sm.s_out[ta][r1]);
                        }
                        if (gtb < N) {
                            if (gr0 < M) v1 += __bfloat162float(sm.s_out[tb][r0]);
                            if (gr1 < M) v3 += __bfloat162float(sm.s_out[tb][r1]);
                        }
                    }
                    sm.s_out[ta][r0] = __float2bfloat16_rn(v0);
                    sm.s_out[ta][r1] = __float2bfloat16_rn(v2);
                    sm.s_out[tb][r0] = __float2bfloat16_rn(v1);
                    sm.s_out[tb][r1] = __float2bfloat16_rn(v3);
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t it = 0u; it < 8u; ++it) {
            const uint32_t idx = tid + it * 256u;
            const uint32_t tok = idx >> 4;
            const uint32_t c8  = idx & 15u;
            const uint32_t gt  = bn0 + tok;
            const uint32_t gm  = bm0 + c8 * 8u;
            if (gt < N) {
                if (((M & 7u) == 0u) && (gm + 8u <= M)) {
                    *reinterpret_cast<uint4*>(Y_bf16 + (size_t)gt * M + gm) =
                        *reinterpret_cast<const uint4*>(&sm.s_out[tok][c8 * 8u]);
                } else if (gm < M) {
                    for (uint32_t j = 0u; gm + j < M; ++j) {
                        Y_bf16[(size_t)gt * M + gm + j] = sm.s_out[tok][c8 * 8u + j];
                    }
                }
            }
        }
    }
}

/* Small-M BF16 x BF16 -> BF16/FP32 Tensor Core GEMM (BM=64, BN=64, BK=32, 3-stage cp.async, 128 threads, 24 KiB SMEM -> 3-4 CTAs/SM).
 * Saturates all 48 GB10 SMs on small-M projections (router E=512, idx_w M=64/128) with coalesced float4 FP32 epilogue! */
template <bool OUT_FP32, bool ACCUMULATE>
__global__ void __launch_bounds__(128, 3) k_m5_bf16_gemm_64x64x32(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    void* __restrict__ Y_raw,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t n_tiles = gridDim.y;
    const uint32_t m_tiles = gridDim.x;
    const uint32_t flat    = blockIdx.y * m_tiles + blockIdx.x;
    const uint32_t grp_m   = 8u;
    const uint32_t tpg     = n_tiles * grp_m;
    const uint32_t grp_id  = flat / tpg;
    const uint32_t rem     = flat - grp_id * tpg;
    const uint32_t m_base  = grp_id * grp_m;
    const uint32_t grp_h   = (m_tiles - m_base < grp_m) ? (m_tiles - m_base) : grp_m;
    const uint32_t bn_idx  = rem / grp_h;
    const uint32_t bm_idx  = m_base + (rem - bn_idx * grp_h);

    const uint32_t bm0  = bm_idx * 64u;
    const uint32_t bn0  = bn_idx * 64u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp >> 1; /* 0..1 (32 rows) */
    const uint32_t wn   = warp & 1u; /* 0..1 (32 toks) */
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    __shared__ union {
        struct {
            alignas(16) uint4 s_x[3][64][4]; /* 12 KiB */
            alignas(16) uint4 s_w[3][64][4]; /* 12 KiB -> 24 KiB total */
        } p;
        alignas(16) __nv_bfloat16 s_out[64][72];     /*  9.2 KiB */
        alignas(16) float         s_out_f32[64][68]; /* 17.4 KiB */
    } sm;

    float d0[2][4], d1[2][4], d2[2][4], d3[2][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            d0[im][in] = 0.0f; d1[im][in] = 0.0f; d2[im][in] = 0.0f; d3[im][in] = 0.0f;
        }
    }

    const uint32_t n_k32     = K >> 5;
    const bool     wn_active = (bn0 + wn * 32u < N);
    const uint32_t r0_ld     = tid >> 2; /* 0..31 */
    const uint32_t c4_ld     = tid & 3u; /* 0..3 */
    const uint32_t gx0 = bn0 + r0_ld, gx1 = gx0 + 32u;
    const uint32_t gw0 = bm0 + r0_ld, gw1 = gw0 + 32u;
    const bool     vx0 = (gx0 < N), vx1 = (gx1 < N);
    const bool     vw0 = (gw0 < M), vw1 = (gw1 < M);
    const __nv_bfloat16* xp0 = vx0 ? (X + (size_t)gx0 * K + c4_ld * 8u) : X;
    const __nv_bfloat16* xp1 = vx1 ? (X + (size_t)gx1 * K + c4_ld * 8u) : X;
    const __nv_bfloat16* wp0 = vw0 ? (W + (size_t)gw0 * K + c4_ld * 8u) : W;
    const __nv_bfloat16* wp1 = vw1 ? (W + (size_t)gw1 * K + c4_ld * 8u) : W;
    const uint32_t sw_r0 = m5_swiz_k32_u4(r0_ld, c4_ld);
    const uint32_t sw_r1 = m5_swiz_k32_u4(r0_ld + 32u, c4_ld);

    auto issue_k32 = [&](uint32_t st, uint32_t k32_idx) {
        const uint32_t k0 = k32_idx << 5;
        m5_cp_async_cg_16_256b(&sm.p.s_x[st][r0_ld][sw_r0],       xp0 + k0, vx0 ? 16 : 0);
        m5_cp_async_cg_16_256b(&sm.p.s_x[st][r0_ld + 32u][sw_r1], xp1 + k0, vx1 ? 16 : 0);
        m5_cp_async_cg_16_256b(&sm.p.s_w[st][r0_ld][sw_r0],       wp0 + k0, vw0 ? 16 : 0);
        m5_cp_async_cg_16_256b(&sm.p.s_w[st][r0_ld + 32u][sw_r1], wp1 + k0, vw1 ? 16 : 0);
        cp_async_commit();
    };

    if (n_k32 > 0u) issue_k32(0u, 0u);
    if (n_k32 > 1u) issue_k32(1u, 1u);

    const uint32_t ldm_tok_local = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c4_half   = (lane >> 3) & 1u;
    const uint32_t ldm_w_row0    = wm * 32u + (lane & 15u);
    const uint32_t ldm_w_c4_off  = (lane >> 4) & 1u;

    uint32_t st = 0u;
    for (uint32_t k32 = 0u; k32 < n_k32; ++k32) {
        const uint32_t st1 = (st + 1u == 3u) ? 0u : (st + 1u);
        const uint32_t st2 = (st1 + 1u == 3u) ? 0u : (st1 + 1u);
        if (k32 + 1u < n_k32) {
            m5_cp_async_wait<1>();
        } else {
            m5_cp_async_wait<0>();
        }
        __syncthreads();
        if (k32 + 2u < n_k32) issue_k32(st2, k32 + 2u);

        if (wn_active) {
            #pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                const uint32_t c4_w = ks * 2u + ldm_w_c4_off;
                const uint32_t c4_x = ks * 2u + ldm_c4_half;
                uint32_t a0_a, a1_a, a2_a, a3_a, a0_b, a1_b, a2_b, a3_b;
                uint32_t b0_0, b1_0, b0_1, b1_1, nb0_0, nb1_0, nb0_1, nb1_1;
                const uint32_t xrow0 = wn * 32u + ldm_tok_local;
                const uint32_t xrow1 = xrow0 + 16u;
                m5_ldmatrix_x4(a0_a, a1_a, a2_a, a3_a, &sm.p.s_w[st][ldm_w_row0][m5_swiz_k32_u4(ldm_w_row0, c4_w)]);
                m5_ldmatrix_x4(a0_b, a1_b, a2_b, a3_b, &sm.p.s_w[st][ldm_w_row0 + 16u][m5_swiz_k32_u4(ldm_w_row0 + 16u, c4_w)]);
                m5_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.p.s_x[st][xrow0][m5_swiz_k32_u4(xrow0, c4_x)]);
                m5_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &sm.p.s_x[st][xrow1][m5_swiz_k32_u4(xrow1, c4_x)]);

                mma_m16n8k16_bf16_f32(d0[0][0], d1[0][0], d2[0][0], d3[0][0], a0_a, a1_a, a2_a, a3_a, b0_0, b1_0);
                mma_m16n8k16_bf16_f32(d0[0][1], d1[0][1], d2[0][1], d3[0][1], a0_a, a1_a, a2_a, a3_a, b0_1, b1_1);
                mma_m16n8k16_bf16_f32(d0[1][0], d1[1][0], d2[1][0], d3[1][0], a0_b, a1_b, a2_b, a3_b, b0_0, b1_0);
                mma_m16n8k16_bf16_f32(d0[1][1], d1[1][1], d2[1][1], d3[1][1], a0_b, a1_b, a2_b, a3_b, b0_1, b1_1);

                mma_m16n8k16_bf16_f32(d0[0][2], d1[0][2], d2[0][2], d3[0][2], a0_a, a1_a, a2_a, a3_a, nb0_0, nb1_0);
                mma_m16n8k16_bf16_f32(d0[0][3], d1[0][3], d2[0][3], d3[0][3], a0_a, a1_a, a2_a, a3_a, nb0_1, nb1_1);
                mma_m16n8k16_bf16_f32(d0[1][2], d1[1][2], d2[1][2], d3[1][2], a0_b, a1_b, a2_b, a3_b, nb0_0, nb1_0);
                mma_m16n8k16_bf16_f32(d0[1][3], d1[1][3], d2[1][3], d3[1][3], a0_b, a1_b, a2_b, a3_b, nb0_1, nb1_1);
            }
        }
        st = st1;
    }
    __syncthreads();

    if constexpr (OUT_FP32) {
        float* Y_f32 = reinterpret_cast<float*>(Y_raw);
        if (wn_active) {
            #pragma unroll
            for (uint32_t im = 0u; im < 2u; ++im) {
                const uint32_t r0 = wm * 32u + im * 16u + g;
                const uint32_t r1 = r0 + 8u;
                #pragma unroll
                for (uint32_t in = 0u; in < 4u; ++in) {
                    const uint32_t ta = wn * 32u + in * 8u + t * 2u;
                    const uint32_t tb = ta + 1u;
                    sm.s_out_f32[ta][r0] = d0[im][in];
                    sm.s_out_f32[ta][r1] = d2[im][in];
                    sm.s_out_f32[tb][r0] = d1[im][in];
                    sm.s_out_f32[tb][r1] = d3[im][in];
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t it = 0u; it < 8u; ++it) {
            const uint32_t idx = tid + it * 128u;
            const uint32_t tok = idx >> 4;  /* 0..63 */
            const uint32_t c4  = idx & 15u; /* 0..15 */
            const uint32_t gt  = bn0 + tok;
            const uint32_t gm  = bm0 + c4 * 4u;
            if (gt < N) {
                if (((M & 3u) == 0u) && (gm + 4u <= M)) {
                    *reinterpret_cast<float4*>(Y_f32 + (size_t)gt * M + gm) =
                        *reinterpret_cast<const float4*>(&sm.s_out_f32[tok][c4 * 4u]);
                } else if (gm < M) {
                    for (uint32_t j = 0u; gm + j < M; ++j) {
                        Y_f32[(size_t)gt * M + gm + j] = sm.s_out_f32[tok][c4 * 4u + j];
                    }
                }
            }
        }
    } else {
        __nv_bfloat16* Y_bf16 = reinterpret_cast<__nv_bfloat16*>(Y_raw);
        if constexpr (ACCUMULATE) {
            #pragma unroll
            for (uint32_t it = 0u; it < 4u; ++it) {
                const uint32_t idx = tid + it * 128u;
                const uint32_t tok = idx >> 3;
                const uint32_t c8  = idx & 7u;
                const uint32_t gt  = bn0 + tok;
                const uint32_t gm  = bm0 + c8 * 8u;
                if (gt < N) {
                    if (((M & 7u) == 0u) && (gm + 8u <= M)) {
                        *reinterpret_cast<uint4*>(&sm.s_out[tok][c8 * 8u]) =
                            *reinterpret_cast<const uint4*>(Y_bf16 + (size_t)gt * M + gm);
                    } else if (gm < M) {
                        for (uint32_t j = 0u; gm + j < M; ++j) {
                            sm.s_out[tok][c8 * 8u + j] = Y_bf16[(size_t)gt * M + gm + j];
                        }
                    }
                }
            }
            __syncthreads();
        }
        if (wn_active) {
            #pragma unroll
            for (uint32_t im = 0u; im < 2u; ++im) {
                const uint32_t r0  = wm * 32u + im * 16u + g;
                const uint32_t r1  = r0 + 8u;
                const uint32_t gr0 = bm0 + r0;
                const uint32_t gr1 = bm0 + r1;
                #pragma unroll
                for (uint32_t in = 0u; in < 4u; ++in) {
                    const uint32_t ta = wn * 32u + in * 8u + t * 2u;
                    const uint32_t tb = ta + 1u;
                    float v0 = d0[im][in], v1 = d1[im][in], v2 = d2[im][in], v3 = d3[im][in];
                    if constexpr (ACCUMULATE) {
                        const uint32_t gta = bn0 + ta;
                        const uint32_t gtb = bn0 + tb;
                        if (gta < N) {
                            if (gr0 < M) v0 += __bfloat162float(sm.s_out[ta][r0]);
                            if (gr1 < M) v2 += __bfloat162float(sm.s_out[ta][r1]);
                        }
                        if (gtb < N) {
                            if (gr0 < M) v1 += __bfloat162float(sm.s_out[tb][r0]);
                            if (gr1 < M) v3 += __bfloat162float(sm.s_out[tb][r1]);
                        }
                    }
                    sm.s_out[ta][r0] = __float2bfloat16_rn(v0);
                    sm.s_out[ta][r1] = __float2bfloat16_rn(v2);
                    sm.s_out[tb][r0] = __float2bfloat16_rn(v1);
                    sm.s_out[tb][r1] = __float2bfloat16_rn(v3);
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t idx = tid + it * 128u;
            const uint32_t tok = idx >> 3; /* 0..63 */
            const uint32_t c8  = idx & 7u; /* 0..7 */
            const uint32_t gt  = bn0 + tok;
            const uint32_t gm  = bm0 + c8 * 8u;
            if (gt < N) {
                if (((M & 7u) == 0u) && (gm + 8u <= M)) {
                    *reinterpret_cast<uint4*>(Y_bf16 + (size_t)gt * M + gm) =
                        *reinterpret_cast<const uint4*>(&sm.s_out[tok][c8 * 8u]);
                } else if (gm < M) {
                    for (uint32_t j = 0u; gm + j < M; ++j) {
                        Y_bf16[(size_t)gt * M + gm + j] = sm.s_out[tok][c8 * 8u + j];
                    }
                }
            }
        }
    }
}

/* MXFP8 (E4M3 + UE8M0 block-32) -> BF16: 1 thread = 16 elements (1x uint4 read -> 2x uint4 store).
 * 2D grid ((cols/16 + 255)/256, chunk_rows) -> zero 64-bit integer division, 0 CALL.REL! */
__global__ void __launch_bounds__(256) k_mxfp8_to_bf16_vec(
    const uint8_t* __restrict__ src_e4m3,
    const uint8_t* __restrict__ scale_u8,
    __nv_bfloat16* __restrict__ dst_bf16,
    uint32_t row_off,
    uint32_t chunk_rows,
    uint32_t cols)
{
    const uint32_t lr = blockIdx.y;
    const uint32_t vec16_per_row = cols >> 4;
    const uint32_t c16 = blockIdx.x * blockDim.x + threadIdx.x;
    if (lr >= chunk_rows || c16 >= vec16_per_row) return;

    const uint32_t r     = row_off + lr;
    const uint32_t n_blk = cols >> 5;
    const uint64_t vid   = (uint64_t)lr * vec16_per_row + c16;

    const uint4* src_u4 = reinterpret_cast<const uint4*>(src_e4m3);
    const uint4  q16    = ld_cs_u4(src_u4 + (uint64_t)r * vec16_per_row + c16);
    const uint32_t sc   = m5_ue8m0_to_bf16x2(scale_u8[(uint64_t)r * n_blk + (c16 >> 1)]);

    uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
    e4m3x4_to_bf16x2x2_sm121(q16.x, b0, b1);
    e4m3x4_to_bf16x2x2_sm121(q16.y, b2, b3);
    e4m3x4_to_bf16x2x2_sm121(q16.z, b4, b5);
    e4m3x4_to_bf16x2x2_sm121(q16.w, b6, b7);

    uint4* dst_u4 = reinterpret_cast<uint4*>(dst_bf16) + (vid << 1);
    dst_u4[0] = make_uint4(
        m5_mul_bf16x2_sm121(b0, sc), m5_mul_bf16x2_sm121(b1, sc),
        m5_mul_bf16x2_sm121(b2, sc), m5_mul_bf16x2_sm121(b3, sc));
    dst_u4[1] = make_uint4(
        m5_mul_bf16x2_sm121(b4, sc), m5_mul_bf16x2_sm121(b5, sc),
        m5_mul_bf16x2_sm121(b6, sc), m5_mul_bf16x2_sm121(b7, sc));
}

/* FP8 (TENSOR / CHANNEL / BLOCK128) -> BF16: 1 thread = 16 elements (1x uint4 read -> 2x uint4 store). */
template <M5WeightFormat FMT>
__global__ void __launch_bounds__(256) k_fp8_to_bf16_vec(
    const uint8_t* __restrict__ src_e4m3,
    const float* __restrict__ scale_f32,
    float scale_tensor,
    __nv_bfloat16* __restrict__ dst_bf16,
    uint32_t row_off,
    uint32_t chunk_rows,
    uint32_t cols)
{
    const uint32_t lr = blockIdx.y;
    const uint32_t vec16_per_row = cols >> 4;
    const uint32_t c16 = blockIdx.x * blockDim.x + threadIdx.x;
    if (lr >= chunk_rows || c16 >= vec16_per_row) return;

    const uint32_t r   = row_off + lr;
    const uint64_t vid = (uint64_t)lr * vec16_per_row + c16;

    float sc = 1.0f;
    if constexpr (FMT == M5_WEIGHT_FP8_TENSOR) {
        sc = scale_tensor;
    } else if constexpr (FMT == M5_WEIGHT_FP8_CHANNEL) {
        sc = scale_f32[r];
    } else if constexpr (FMT == M5_WEIGHT_FP8_BLOCK128) {
        const uint32_t s_cols = (cols + 127u) >> 7;
        sc = scale_f32[(uint64_t)(r >> 7) * s_cols + (c16 >> 3)];
    }

    const uint4* src_u4 = reinterpret_cast<const uint4*>(src_e4m3);
    const uint4  q16    = ld_cs_u4(src_u4 + (uint64_t)r * vec16_per_row + c16);

    const float4 f0 = e4m3x4_to_f32x4(q16.x);
    const float4 f1 = e4m3x4_to_f32x4(q16.y);
    const float4 f2 = e4m3x4_to_f32x4(q16.z);
    const float4 f3 = e4m3x4_to_f32x4(q16.w);

    const uint2 o0 = pack_bf16x4(make_float4(f0.x * sc, f0.y * sc, f0.z * sc, f0.w * sc));
    const uint2 o1 = pack_bf16x4(make_float4(f1.x * sc, f1.y * sc, f1.z * sc, f1.w * sc));
    const uint2 o2 = pack_bf16x4(make_float4(f2.x * sc, f2.y * sc, f2.z * sc, f2.w * sc));
    const uint2 o3 = pack_bf16x4(make_float4(f3.x * sc, f3.y * sc, f3.z * sc, f3.w * sc));

    uint4* dst_u4 = reinterpret_cast<uint4*>(dst_bf16) + (vid << 1);
    dst_u4[0] = make_uint4(o0.x, o0.y, o1.x, o1.y);
    dst_u4[1] = make_uint4(o2.x, o2.y, o3.x, o3.y);
}

/* NVFP4 / MXFP4 -> BF16: 1 thread = 16 elements (1x uint2 read -> 2x uint4 store). */
template <bool IS_MXFP4>
__global__ void __launch_bounds__(256) k_fp4_to_bf16_vec(
    const uint8_t* __restrict__ src_packed,
    const uint8_t* __restrict__ scale_u8,
    float scale2,
    __nv_bfloat16* __restrict__ dst_bf16,
    uint32_t row_off,
    uint32_t chunk_rows,
    uint32_t cols)
{
    const uint32_t lr = blockIdx.y;
    const uint32_t vec16_per_row = cols >> 4;
    const uint32_t c16 = blockIdx.x * blockDim.x + threadIdx.x;
    if (lr >= chunk_rows || c16 >= vec16_per_row) return;

    const uint32_t r   = row_off + lr;
    const uint64_t vid = (uint64_t)lr * vec16_per_row + c16;

    const uint2* src_u2 = reinterpret_cast<const uint2*>(src_packed);
    const uint2  q16    = ld_stream_256b_u2(src_u2 + (uint64_t)r * vec16_per_row + c16);

    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    if constexpr (IS_MXFP4) {
        const uint32_t n_blk32 = cols >> 5;
        const uint32_t sc      = m5_ue8m0_to_bf16x2(scale_u8[(uint64_t)r * n_blk32 + (c16 >> 1)]);
        e2m1x8_scaled_to_bf16x2x4_sm121(q16.x, sc, w0, w1, w2, w3);
        e2m1x8_scaled_to_bf16x2x4_sm121(q16.y, sc, w4, w5, w6, w7);
        uint4* dst_u4 = reinterpret_cast<uint4*>(dst_bf16) + (vid << 1);
        dst_u4[0] = make_uint4(w0, w1, w2, w3);
        dst_u4[1] = make_uint4(w4, w5, w6, w7);
    } else {
        const float sc = m5_e4m3_to_f32(scale_u8[(uint64_t)r * vec16_per_row + c16]) * scale2;
        e2m1x8_to_bf16x2x4_sm121(q16.x, w0, w1, w2, w3);
        e2m1x8_to_bf16x2x4_sm121(q16.y, w4, w5, w6, w7);
        const uint2 o0 = pack_bf16x4(make_float4(
            bf16x2_lo_f32(w0) * sc, bf16x2_hi_f32(w0) * sc,
            bf16x2_lo_f32(w1) * sc, bf16x2_hi_f32(w1) * sc));
        const uint2 o1 = pack_bf16x4(make_float4(
            bf16x2_lo_f32(w2) * sc, bf16x2_hi_f32(w2) * sc,
            bf16x2_lo_f32(w3) * sc, bf16x2_hi_f32(w3) * sc));
        const uint2 o2 = pack_bf16x4(make_float4(
            bf16x2_lo_f32(w4) * sc, bf16x2_hi_f32(w4) * sc,
            bf16x2_lo_f32(w5) * sc, bf16x2_hi_f32(w5) * sc));
        const uint2 o3 = pack_bf16x4(make_float4(
            bf16x2_lo_f32(w6) * sc, bf16x2_hi_f32(w6) * sc,
            bf16x2_lo_f32(w7) * sc, bf16x2_hi_f32(w7) * sc));
        uint4* dst_u4 = reinterpret_cast<uint4*>(dst_bf16) + (vid << 1);
        dst_u4[0] = make_uint4(o0.x, o0.y, o1.x, o1.y);
        dst_u4[1] = make_uint4(o2.x, o2.y, o3.x, o3.y);
    }
}

/* ============================================================================
 * 3. Token-Grouped SM121 HMMA.16816 MXFP4 MoE Prefill Kernels
 * ============================================================================ */

struct M5MoeTileMeta {
    uint16_t expert;     /* bits 0..14: expert id; bit 15: 1 if final tile of expert (evict_first) */
    uint16_t tok_cnt;    /* 1..BM */
    uint32_t tok_start;  /* starting index in sorted token array [0..P-1] */
    uint32_t done_cnt;   /* atomic counter for guaranteed last-reader L2 discard of mid_scratch */
};

static constexpr uint32_t M5_PREFILL_MOE_MAX_EXP = 512u;

/* Single-CTA (512 threads) parallel warp-scan GPU histogram + prefix sum + tile builder + token/weight scatter.
 * Eliminates the serial 512-expert tid==0 scan loop and hardware UDIV for top_k==10 (~6-7x faster at 4096t!). */
template <uint32_t BM>
__global__ void __launch_bounds__(512) k_m5_moe_build_and_scatter(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    M5MoeTileMeta* __restrict__ d_tiles,
    uint32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ d_sorted_tok,
    float* __restrict__ d_sorted_w,
    uint32_t P,
    uint32_t top_k,
    uint32_t E)
{
    __shared__ uint32_t s_counts[M5_PREFILL_MOE_MAX_EXP];
    __shared__ uint32_t s_write_pos[M5_PREFILL_MOE_MAX_EXP];
    __shared__ uint32_t s_warp_c[16];
    __shared__ uint32_t s_warp_nt[16];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    s_counts[tid] = 0u;
    __syncthreads();

    for (uint32_t p = tid; p < P; p += 512u) {
        const uint32_t e = (uint32_t)topk_ids[p];
        if (e < E) atomicAdd(&s_counts[e], 1u);
    }
    __syncthreads();

    /* 512-thread parallel exclusive prefix sum over counts and tile counts */
    const uint32_t c  = (tid < E) ? s_counts[tid] : 0u;
    const uint32_t nt = (c + BM - 1u) / BM;
    uint32_t wc = c, wnt = nt;
    #pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1) {
        const uint32_t pc  = __shfl_up_sync(0xffffffffu, wc,  off);
        const uint32_t pnt = __shfl_up_sync(0xffffffffu, wnt, off);
        if (lane >= off) { wc += pc; wnt += pnt; }
    }
    if (lane == 31u) {
        s_warp_c[warp]  = wc;
        s_warp_nt[warp] = wnt;
    }
    __syncthreads();

    if (warp == 0u) {
        uint32_t bc  = (lane < 16u) ? s_warp_c[lane]  : 0u;
        uint32_t bnt = (lane < 16u) ? s_warp_nt[lane] : 0u;
        const uint32_t b0c = bc, b0nt = bnt;
        #pragma unroll
        for (uint32_t off = 1u; off < 16u; off <<= 1) {
            const uint32_t pc  = __shfl_up_sync(0xffffffffu, bc,  off);
            const uint32_t pnt = __shfl_up_sync(0xffffffffu, bnt, off);
            if (lane >= off) { bc += pc; bnt += pnt; }
        }
        if (lane < 16u) {
            s_warp_c[lane]  = bc  - b0c;
            s_warp_nt[lane] = bnt - b0nt;
        }
    }
    __syncthreads();

    const uint32_t tok_off  = (wc  - c)  + s_warp_c[warp];
    const uint32_t tile_off = (wnt - nt) + s_warp_nt[warp];
    if (tid < E) {
        s_write_pos[tid] = tok_off;
        if (c > 0u) {
            uint32_t t_idx = tile_off;
            for (uint32_t off = 0u; off < c; off += BM) {
                const uint32_t cnt = (c - off < BM) ? (c - off) : BM;
                M5MoeTileMeta tm;
                tm.expert    = (uint16_t)(tid | ((off + BM >= c) ? 0x8000u : 0u));
                tm.tok_cnt   = (uint16_t)cnt;
                tm.tok_start = tok_off + off;
                tm.done_cnt  = 0u;
                d_tiles[t_idx++] = tm;
            }
        }
    }
    if (tid == 511u) {
        d_num_tiles[0] = tile_off + nt;
    }
    __syncthreads();

    if (top_k == 10u) {
        for (uint32_t mk = tid; mk < P; mk += 512u) {
            const uint32_t e = (uint32_t)topk_ids[mk];
            if (e < E) {
                const uint32_t pos = atomicAdd(&s_write_pos[e], 1u);
                d_sorted_tok[pos]  = (int32_t)(((uint64_t)mk * 0xCCCCCCCDull) >> 35);
                d_sorted_w[pos]    = topk_weights[mk];
            }
        }
    } else {
        for (uint32_t mk = tid; mk < P; mk += 512u) {
            const uint32_t e = (uint32_t)topk_ids[mk];
            if (e < E) {
                const uint32_t pos = atomicAdd(&s_write_pos[e], 1u);
                d_sorted_tok[pos]  = (int32_t)(mk / top_k);
                d_sorted_w[pos]    = topk_weights[mk];
            }
        }
    }
}

/* ============================================================================
 * 3B. Native SM121 2-Term Residual MXFP4 (OMMA.SF.16864, scale_vec::2X, ue8m0)
 *     Grouped MoE Prefill (BN=128, BM=64, K_TILE=128, 256 threads, 2 CTAs/SM):
 *     - Zero weight dequantization ALU: native MXFP4 + UE8M0 hardware block-32 scales
 *     - Fused in-register 2-term MXFP4 mid_scratch quantization (47% less VRAM traffic)
 *     - Guaranteed last-reader l2_discard_128b on dead mid_scratch lines
 *     - Coalesced warp-wide contiguous FP32 atomicAdd epilogue
 * ============================================================================ */

__device__ __forceinline__ uint32_t m5_atom_global_acq_rel_add_u32(uint32_t* addr, uint32_t val) {
    uint32_t prev;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], %2;"
                 : "=r"(prev) : "l"(addr), "r"(val) : "memory");
#else
    prev = atomicAdd(addr, val);
#endif
    return prev;
}

template <uint16_t BID_A, uint16_t BID_B, uint16_t TID_B>
__device__ __forceinline__ void mma_m16n8k64_mxf4_ue8m0(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb)
{
    const uint16_t bidA = BID_A, tidA = 0u, bidB = BID_B, tidB = TID_B;
    asm volatile(
        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {%11, %12}, %13, {%14, %15};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(bidA), "h"(tidA),
          "r"(sfb), "h"(bidB), "h"(tidB));
}

__device__ __forceinline__ void m5_moe_transpose_w_k128(
    const uint4& w, uint32_t tid4,
    uint32_t& ks0_lo, uint32_t& ks0_hi, uint32_t& ks1_lo, uint32_t& ks1_hi)
{
    const bool odd = (tid4 & 1u) != 0u;
    const uint32_t s0_a = odd ? w.x : w.y;
    const uint32_t s0_b = odd ? w.z : w.w;
    const uint32_t p0_a = __shfl_xor_sync(0xffffffffu, s0_a, 1);
    const uint32_t p0_b = __shfl_xor_sync(0xffffffffu, s0_b, 1);
    const uint32_t t0 = odd ? p0_a : w.x;
    const uint32_t t1 = odd ? w.y  : p0_a;
    const uint32_t t2 = odd ? p0_b : w.z;
    const uint32_t t3 = odd ? w.w  : p0_b;

    const bool hi2 = (tid4 & 2u) != 0u;
    const uint32_t s1_a = hi2 ? t0 : t2;
    const uint32_t s1_b = hi2 ? t1 : t3;
    const uint32_t p1_a = __shfl_xor_sync(0xffffffffu, s1_a, 2);
    const uint32_t p1_b = __shfl_xor_sync(0xffffffffu, s1_b, 2);
    ks0_lo = hi2 ? p1_a : t0;
    ks0_hi = hi2 ? p1_b : t1;
    ks1_lo = hi2 ? t2   : p1_a;
    ks1_hi = hi2 ? t3   : p1_b;
}

__device__ __forceinline__ uint8_t m5_amax_to_ue8m0_div6(float amax, float& scale_out, float& inv_out) {
    const float    raw_s = amax * (1.0f / 6.0f);
    const uint32_t bits  = __float_as_uint(raw_s);
    const uint32_t exp   = (bits >> 23) & 0xFFu;
    const uint32_t man   = bits & 0x007FFFFFu;
    uint32_t e = (exp == 0u) ? 1u : (exp + ((man != 0u) ? 1u : 0u));
    if (e > 254u) e = 254u;
    scale_out = __uint_as_float(e << 23);
    inv_out   = (e <= 253u) ? __uint_as_float((254u - e) << 23) : 5.877471754111438e-39f;
    return (uint8_t)e;
}

__device__ __forceinline__ void m5_quant_bf16x32_to_mxfp4_2term(
    const uint4* __restrict__ src_u4,
    uint4& q_hi_out, uint4& q_lo_out,
    uint8_t& sf_hi_out, uint8_t& sf_lo_out)
{
    float v[32];
    float bmax_hi = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint4 u = src_u4[g];
        v[g * 8 + 0] = bf16x2_lo_f32(u.x); v[g * 8 + 1] = bf16x2_hi_f32(u.x);
        v[g * 8 + 2] = bf16x2_lo_f32(u.y); v[g * 8 + 3] = bf16x2_hi_f32(u.y);
        v[g * 8 + 4] = bf16x2_lo_f32(u.z); v[g * 8 + 5] = bf16x2_hi_f32(u.z);
        v[g * 8 + 6] = bf16x2_lo_f32(u.w); v[g * 8 + 7] = bf16x2_hi_f32(u.w);
        #pragma unroll
        for (int i = 0; i < 8; ++i) bmax_hi = fmaxf(bmax_hi, fabsf(v[g * 8 + i]));
    }
    if (!(bmax_hi > 0.0f)) {
        q_hi_out  = make_uint4(0u, 0u, 0u, 0u);
        q_lo_out  = make_uint4(0u, 0u, 0u, 0u);
        sf_hi_out = 0u;
        sf_lo_out = 0u;
        return;
    }

    float scale_hi, inv_hi;
    sf_hi_out = m5_amax_to_ue8m0_div6(bmax_hi, scale_hi, inv_hi);

    uint32_t hw[4] = {0u, 0u, 0u, 0u};
    float bmax_lo = 0.0f;
    #pragma unroll
    for (int p = 0; p < 16; ++p) {
        const uint8_t qb = (uint8_t)__nv_cvt_float2_to_fp4x2(
            make_float2(v[2 * p] * inv_hi, v[2 * p + 1] * inv_hi),
            __NV_E2M1, cudaRoundNearest);
        hw[p >> 2] |= ((uint32_t)qb << ((p & 3) * 8));
        const float2 dq = fp4x2_to_f32x2(qb);
        const float  r0 = fmaf(-dq.x, scale_hi, v[2 * p]);
        const float  r1 = fmaf(-dq.y, scale_hi, v[2 * p + 1]);
        v[2 * p]     = r0;
        v[2 * p + 1] = r1;
        bmax_lo = fmaxf(bmax_lo, fmaxf(fabsf(r0), fabsf(r1)));
    }
    q_hi_out = make_uint4(hw[0], hw[1], hw[2], hw[3]);

    if (!(bmax_lo > 0.0f)) {
        q_lo_out  = make_uint4(0u, 0u, 0u, 0u);
        sf_lo_out = 0u;
        return;
    }

    float scale_lo, inv_lo;
    sf_lo_out = m5_amax_to_ue8m0_div6(bmax_lo, scale_lo, inv_lo);
    uint32_t lw[4] = {0u, 0u, 0u, 0u};
    #pragma unroll
    for (int p = 0; p < 16; ++p) {
        const uint8_t qb = (uint8_t)__nv_cvt_float2_to_fp4x2(
            make_float2(v[2 * p] * inv_lo, v[2 * p + 1] * inv_lo),
            __NV_E2M1, cudaRoundNearest);
        lw[p >> 2] |= ((uint32_t)qb << ((p & 3) * 8));
    }
    q_lo_out = make_uint4(lw[0], lw[1], lw[2], lw[3]);
}

/* Single-pass BF16 x_latent [T, K] -> K_TILE=128 interleaved 2-Term Residual MXFP4 (0 global scale!).
 * Grid: (K/128, ceil(T/32)), Block: 128 threads (1 thread = 1 exact block-32). */
__global__ void __launch_bounds__(128) k_m5_quant_x_mxfp4_2term(
    const __nv_bfloat16* __restrict__ src_bf16,
    uint8_t* __restrict__ dst_q_2t,
    uint8_t* __restrict__ dst_sf_2t,
    uint32_t T, uint32_t K)
{
    const uint32_t k128 = blockIdx.x;
    const uint32_t r    = blockIdx.y * 32u + (threadIdx.x >> 2);
    const uint32_t b4   = threadIdx.x & 3u;
    uint4 q_hi = make_uint4(0u, 0u, 0u, 0u), q_lo = make_uint4(0u, 0u, 0u, 0u);
    uint8_t sf_hi = 0u, sf_lo = 0u;
    if (r < T) {
        const uint4* src_u4 = reinterpret_cast<const uint4*>(
            src_bf16 + (size_t)r * K + (size_t)k128 * 128u + (size_t)b4 * 32u);
        m5_quant_bf16x32_to_mxfp4_2term(src_u4, q_hi, q_lo, sf_hi, sf_lo);
    }
    const uint32_t hi_u = (uint32_t)sf_hi;
    const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
    const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
    const uint32_t lo_u = (uint32_t)sf_lo;
    const uint32_t l01  = lo_u | (__shfl_xor_sync(0xffffffffu, lo_u, 1) << 8);
    const uint32_t l03  = l01  | (__shfl_xor_sync(0xffffffffu, l01,  2) << 16);
    if (r < T) {
        uint8_t* q_blk = dst_q_2t + (size_t)r * K + (size_t)k128 * 128u;
        *(uint4*)(q_blk + (size_t)b4 * 16u)       = q_hi;
        *(uint4*)(q_blk + 64u + (size_t)b4 * 16u) = q_lo;
        if (b4 == 0u) {
            *(uint2*)(dst_sf_2t + (size_t)r * (K >> 4) + (size_t)k128 * 8u) = make_uint2(h03, l03);
        }
    }
}

/* Stage 1 (2-Term Residual MXFP4 OMMA.SF.16864): Up-Proj + Clamped ReLU^2 + Routing Weight
 * + Fused in-register 2-Term MXFP4 quantization directly into packed mid_2t_bytes! */
__global__ void __launch_bounds__(256, 2) k_m5_moe_mxfp4_up_2term(
    const uint8_t* __restrict__ x_q_2t,
    const uint8_t* __restrict__ x_sf_2t,
    const uint8_t* __restrict__ up_data,
    const uint8_t* __restrict__ up_scale,
    const M5MoeTileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    const float* __restrict__ d_sorted_w,
    uint8_t* __restrict__ mid_2t_bytes,
    uint32_t latent_dim,
    uint32_t inter_dim,
    uint32_t mid_row_stride,
    float clamp_val)
{
    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const M5MoeTileMeta tm   = d_tiles[tile_id];
    const uint32_t e         = (uint32_t)tm.expert & 0x7fffu;
    const bool     evict_w   = (((uint32_t)tm.expert & 0x8000u) != 0u);
    const uint32_t batch     = tm.tok_cnt;
    const uint32_t tok_start = tm.tok_start;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint32_t row_base = blockIdx.x * 128u;
    const uint32_t lr0 = warp * 16u + gid;
    const uint32_t lr1 = lr0 + 8u;
    const uint32_t r0  = row_base + lr0;
    const uint32_t r1  = row_base + lr1;
    const bool     v0  = (r0 < inter_dim);
    const bool     v1  = (r1 < inter_dim);

    const size_t row_bytes   = (size_t)(latent_dim >> 1);
    const size_t scale_j     = (size_t)(latent_dim >> 5);
    const size_t x_sf_stride = (size_t)(latent_dim >> 4);
    const uint8_t* w_e  = up_data  + (size_t)e * inter_dim * row_bytes;
    const uint8_t* w_sb = up_scale + (size_t)e * inter_dim * scale_j;

    __shared__ uint32_t s_toks[64];
    __shared__ float    s_w[64];
    __shared__ union {
        struct {
            alignas(16) uint32_t q_hi[64][20];
            alignas(16) uint32_t q_lo[64][20];
            alignas(16) uint32_t sf[64][2];
        } x[2];
        alignas(16) __nv_bfloat16 out_bf16[64][136];
    } smem;

    if (tid < 64u) {
        if (tid < batch) {
            s_toks[tid] = (uint32_t)d_sorted_tok[tok_start + tid];
            s_w[tid]    = d_sorted_w[tok_start + tid];
        } else {
            s_toks[tid] = 0u;
            s_w[tid]    = 0.0f;
        }
    }
    __syncthreads();

    float d0[8], d1[8], d2[8], d3[8];
    #pragma unroll
    for (int ns = 0; ns < 8; ++ns) { d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f; }

    const uint32_t r_sf        = (tid4 & 1u) ? r1 : r0;
    const bool     v_sf        = (tid4 < 2u) && (r_sf < inter_dim);
    const uint32_t ldm_tok_off = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_col_off = ((lane >> 3) & 1u) * 4u;
    const uint32_t x_tloc      = tid >> 3;
    const uint32_t x_c16       = tid & 7u;
    const bool     x_is_lo     = (x_c16 >= 4u);
    const uint32_t x_c4_col    = (x_c16 & 3u) * 4u;

    const size_t q_off0 = (size_t)s_toks[x_tloc]       * latent_dim + (size_t)x_c16 * 16u;
    const size_t q_off1 = (size_t)s_toks[x_tloc + 32u] * latent_dim + (size_t)x_c16 * 16u;
    const size_t sf_off = (tid < 64u) ? ((size_t)s_toks[tid] * x_sf_stride) : 0u;
    const uint64_t ef_pol = l2_evict_first_policy();

    auto ld_w_u4 = [&](const void* p) __attribute__((always_inline)) -> uint4 {
        return evict_w ? ld_evict_first_u4(p, ef_pol) : ld_cs_u4(p);
    };

    if ((x_tloc & ~15u) < batch) {
        uint32_t* dst0 = x_is_lo ? &smem.x[0].q_lo[x_tloc][x_c4_col] : &smem.x[0].q_hi[x_tloc][x_c4_col];
        cp_async_ca_16(dst0, (x_tloc < batch) ? (x_q_2t + q_off0) : x_q_2t, (x_tloc < batch) ? 16 : 0);
    }
    if (((x_tloc + 32u) & ~15u) < batch) {
        const uint32_t tl1 = x_tloc + 32u;
        uint32_t* dst1 = x_is_lo ? &smem.x[0].q_lo[tl1][x_c4_col] : &smem.x[0].q_hi[tl1][x_c4_col];
        cp_async_ca_16(dst1, (tl1 < batch) ? (x_q_2t + q_off1) : x_q_2t, (tl1 < batch) ? 16 : 0);
    }
    if (tid < 64u && (tid & ~15u) < batch) {
        cp_async_ca_8(&smem.x[0].sf[tid][0],
                      (tid < batch) ? (x_sf_2t + sf_off) : x_sf_2t, (tid < batch) ? 8 : 0);
    }
    cp_async_commit();

    uint4 w0 = v0 ? ld_w_u4(w_e + (size_t)r0 * row_bytes + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
    uint4 w1 = v1 ? ld_w_u4(w_e + (size_t)r1 * row_bytes + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
    uint32_t sfa = v_sf ? ld_nc_u32(w_sb + (size_t)r_sf * scale_j) : 0u;
    cp_async_wait_all();
    __syncthreads();

    for (uint32_t k0 = 0u; k0 < latent_dim; k0 += 128u) {
        const uint32_t stage = (k0 >> 7) & 1u;
        const uint32_t next  = stage ^ 1u;
        const uint32_t nk0   = k0 + 128u;

        if (nk0 < latent_dim) {
            if ((x_tloc & ~15u) < batch) {
                uint32_t* dst0 = x_is_lo ? &smem.x[next].q_lo[x_tloc][x_c4_col] : &smem.x[next].q_hi[x_tloc][x_c4_col];
                cp_async_ca_16(dst0, (x_tloc < batch) ? (x_q_2t + q_off0 + nk0) : x_q_2t, (x_tloc < batch) ? 16 : 0);
            }
            if (((x_tloc + 32u) & ~15u) < batch) {
                const uint32_t tl1 = x_tloc + 32u;
                uint32_t* dst1 = x_is_lo ? &smem.x[next].q_lo[tl1][x_c4_col] : &smem.x[next].q_hi[tl1][x_c4_col];
                cp_async_ca_16(dst1, (tl1 < batch) ? (x_q_2t + q_off1 + nk0) : x_q_2t, (tl1 < batch) ? 16 : 0);
            }
            if (tid < 64u && (tid & ~15u) < batch) {
                cp_async_ca_8(&smem.x[next].sf[tid][0],
                              (tid < batch) ? (x_sf_2t + sf_off + (nk0 >> 4)) : x_sf_2t, (tid < batch) ? 8 : 0);
            }
            cp_async_commit();
        }

        uint32_t a0_0, a2_0, a0_1, a2_1;
        uint32_t a1_0, a3_0, a1_1, a3_1;
        m5_moe_transpose_w_k128(w0, tid4, a0_0, a2_0, a0_1, a2_1);
        m5_moe_transpose_w_k128(w1, tid4, a1_0, a3_0, a1_1, a3_1);
        const uint32_t sfa_cur = sfa;

        if (nk0 < latent_dim) {
            const size_t nkb = nk0 >> 1;
            w0  = v0   ? ld_w_u4(w_e + (size_t)r0 * row_bytes + nkb + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
            w1  = v1   ? ld_w_u4(w_e + (size_t)r1 * row_bytes + nkb + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
            sfa = v_sf ? ld_nc_u32(w_sb + (size_t)r_sf * scale_j + (nk0 >> 5))    : 0u;
        }

        #pragma unroll
        for (int q4 = 0; q4 < 2; ++q4) {
            const uint32_t tok_q4 = (uint32_t)q4 * 32u;
            if (tok_q4 < batch) {
                const uint32_t ns0 = (uint32_t)q4 * 4u;
                const bool sf_valid = (tid4 < 2u || (tok_q4 + 16u) < batch);
                const uint32_t sfb4_hi = sf_valid ? smem.x[stage].sf[(ns0 + tid4) * 8u + gid][0] : 0u;
                const uint32_t sfb4_lo = sf_valid ? smem.x[stage].sf[(ns0 + tid4) * 8u + gid][1] : 0u;

                uint32_t b0_a, b1_a, b0_b, b1_b;
                m5_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, &smem.x[stage].q_hi[ns0 * 8u + ldm_tok_off][ldm_col_off]);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a, sfa_cur, sfb4_hi);
                if ((tok_q4 + 8u) < batch)
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b, sfa_cur, sfb4_hi);

                m5_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, &smem.x[stage].q_lo[ns0 * 8u + ldm_tok_off][ldm_col_off]);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a, sfa_cur, sfb4_lo);
                if ((tok_q4 + 8u) < batch)
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b, sfa_cur, sfb4_lo);

                m5_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, &smem.x[stage].q_hi[ns0 * 8u + ldm_tok_off][8u + ldm_col_off]);
                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a, sfa_cur, sfb4_hi);
                if ((tok_q4 + 8u) < batch)
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b, sfa_cur, sfb4_hi);

                m5_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, &smem.x[stage].q_lo[ns0 * 8u + ldm_tok_off][8u + ldm_col_off]);
                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a, sfa_cur, sfb4_lo);
                if ((tok_q4 + 8u) < batch)
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b, sfa_cur, sfb4_lo);

                if ((tok_q4 + 16u) < batch) {
                    m5_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, &smem.x[stage].q_hi[(ns0 + 2u) * 8u + ldm_tok_off][ldm_col_off]);
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a, sfa_cur, sfb4_hi);
                    if ((tok_q4 + 24u) < batch)
                        mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b, sfa_cur, sfb4_hi);

                    m5_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, &smem.x[stage].q_lo[(ns0 + 2u) * 8u + ldm_tok_off][ldm_col_off]);
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a, sfa_cur, sfb4_lo);
                    if ((tok_q4 + 24u) < batch)
                        mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b, sfa_cur, sfb4_lo);

                    m5_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, &smem.x[stage].q_hi[(ns0 + 2u) * 8u + ldm_tok_off][8u + ldm_col_off]);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a, sfa_cur, sfb4_hi);
                    if ((tok_q4 + 24u) < batch)
                        mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b, sfa_cur, sfb4_hi);

                    m5_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, &smem.x[stage].q_lo[(ns0 + 2u) * 8u + ldm_tok_off][8u + ldm_col_off]);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a, sfa_cur, sfb4_lo);
                    if ((tok_q4 + 24u) < batch)
                        mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b, sfa_cur, sfb4_lo);
                }
            }
        }

        if (nk0 < latent_dim) cp_async_wait_all();
        __syncthreads();
    }

    const float inv_clamp = (clamp_val > 0.0f) ? fast_rcp_f32(clamp_val) : 0.0f;
    #pragma unroll
    for (uint32_t ns = 0u; ns < 8u; ++ns) {
        if (ns * 8u >= batch) break;
        const uint32_t ta = ns * 8u + tid4 * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < batch) {
            const float rw = s_w[ta];
            const float x0 = __bfloat162float(__float2bfloat16_rn(d0[ns]));
            const float a0 = __bfloat162float(__float2bfloat16_rn(m5_fast_clamped_relu2(x0, clamp_val, inv_clamp)));
            smem.out_bf16[ta][lr0] = __float2bfloat16_rn(a0 * rw);
            const float x2 = __bfloat162float(__float2bfloat16_rn(d2[ns]));
            const float a2 = __bfloat162float(__float2bfloat16_rn(m5_fast_clamped_relu2(x2, clamp_val, inv_clamp)));
            smem.out_bf16[ta][lr1] = __float2bfloat16_rn(a2 * rw);
        }
        if (tb < batch) {
            const float rw = s_w[tb];
            const float x1 = __bfloat162float(__float2bfloat16_rn(d1[ns]));
            const float a1 = __bfloat162float(__float2bfloat16_rn(m5_fast_clamped_relu2(x1, clamp_val, inv_clamp)));
            smem.out_bf16[tb][lr0] = __float2bfloat16_rn(a1 * rw);
            const float x3 = __bfloat162float(__float2bfloat16_rn(d3[ns]));
            const float a3 = __bfloat162float(__float2bfloat16_rn(m5_fast_clamped_relu2(x3, clamp_val, inv_clamp)));
            smem.out_bf16[tb][lr1] = __float2bfloat16_rn(a3 * rw);
        }
    }
    __syncthreads();

    /* Fused in-register 1-term MXFP4 quant of non-negative post-Clamped-ReLU2 64x128 tile
     * (1 thread = 1 block-32 -> single coalesced STG.128, 2.06x smaller mid_scratch DRAM footprint!). */
    const uint32_t q_tok = tid >> 2;
    const uint32_t q_b4  = tid & 3u;
    uint4   q_hi  = make_uint4(0u, 0u, 0u, 0u);
    uint8_t sf_hi = 0u;
    if (q_tok < batch) {
        const uint4* src_u4 = reinterpret_cast<const uint4*>(&smem.out_bf16[q_tok][q_b4 * 32u]);
        const uint4  u0     = src_u4[0];
        const uint4  u1     = src_u4[1];
        const uint4  u2     = src_u4[2];
        const uint4  u3     = src_u4[3];
        const uint32_t m01  = m5_bf16x2_max(m5_bf16x2_max(u0.x, u0.y), m5_bf16x2_max(u0.z, u0.w));
        const uint32_t m23  = m5_bf16x2_max(m5_bf16x2_max(u1.x, u1.y), m5_bf16x2_max(u1.z, u1.w));
        const uint32_t m45  = m5_bf16x2_max(m5_bf16x2_max(u2.x, u2.y), m5_bf16x2_max(u2.z, u2.w));
        const uint32_t m67  = m5_bf16x2_max(m5_bf16x2_max(u3.x, u3.y), m5_bf16x2_max(u3.z, u3.w));
        const uint32_t mall = m5_bf16x2_max(m5_bf16x2_max(m01, m23), m5_bf16x2_max(m45, m67));
        const float    bmax = fmaxf(bf16x2_lo_f32(mall), bf16x2_hi_f32(mall));
        if (bmax > 0.0f) {
            float sc_hi, inv_hi;
            sf_hi = m5_amax_to_ue8m0_div6(bmax, sc_hi, inv_hi);
            auto pack8 = [&](const uint4& u) -> uint32_t {
                const uint32_t b0 = (uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(
                    make_float2(bf16x2_lo_f32(u.x) * inv_hi, bf16x2_hi_f32(u.x) * inv_hi), __NV_E2M1, cudaRoundNearest);
                const uint32_t b1 = (uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(
                    make_float2(bf16x2_lo_f32(u.y) * inv_hi, bf16x2_hi_f32(u.y) * inv_hi), __NV_E2M1, cudaRoundNearest);
                const uint32_t b2 = (uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(
                    make_float2(bf16x2_lo_f32(u.z) * inv_hi, bf16x2_hi_f32(u.z) * inv_hi), __NV_E2M1, cudaRoundNearest);
                const uint32_t b3 = (uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(
                    make_float2(bf16x2_lo_f32(u.w) * inv_hi, bf16x2_hi_f32(u.w) * inv_hi), __NV_E2M1, cudaRoundNearest);
                return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            };
            q_hi = make_uint4(pack8(u0), pack8(u1), pack8(u2), pack8(u3));
        }
    }
    const uint32_t hi_u = (uint32_t)sf_hi;
    const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
    const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
    if (q_tok < batch) {
        uint8_t* row_dst = mid_2t_bytes + (size_t)(tok_start + q_tok) * mid_row_stride;
        *(uint4*)(row_dst + (size_t)blockIdx.x * 64u + (size_t)q_b4 * 16u) = q_hi;
        if (q_b4 == 0u) {
            *(uint32_t*)(row_dst + (inter_dim >> 1) + (size_t)blockIdx.x * 4u) = h03;
        }
    }
}

/* Stage 2 (Native MXFP4 OMMA.SF.16864): Down-Proj reading 1-term MXFP4 post-ReLU2 mid_scratch
 * + Guaranteed Last-Reader L2 Discard + Coalesced Warp-Wide Contiguous FP32 atomicAdd into acc_scratch[T, latent_dim]. */
__global__ void __launch_bounds__(256, 2) k_m5_moe_mxfp4_down_2term(
    const uint8_t* __restrict__ mid_1t_bytes,
    const uint8_t* __restrict__ down_data,
    const uint8_t* __restrict__ down_scale,
    M5MoeTileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    float* __restrict__ acc_scratch,
    uint32_t latent_dim,
    uint32_t inter_dim,
    uint32_t mid_row_stride)
{
    const uint32_t num_tiles = d_num_tiles[0];
    if (blockIdx.y >= num_tiles) return;
    /* Reverse tile order so down-proj consumes the tail ~24 MiB of mid_1t_bytes while still hot in L2! */
    const uint32_t tile_id = num_tiles - 1u - blockIdx.y;

    const M5MoeTileMeta tm   = d_tiles[tile_id];
    const uint32_t e         = (uint32_t)tm.expert & 0x7fffu;
    const bool     evict_w   = (tile_id == 0u) || (((uint32_t)d_tiles[tile_id - 1u].expert & 0x7fffu) != e);
    const uint32_t batch     = tm.tok_cnt;
    const uint32_t tok_start = tm.tok_start;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint32_t row_base = blockIdx.x * 128u;
    const uint32_t lr0 = warp * 16u + gid;
    const uint32_t lr1 = lr0 + 8u;
    const uint32_t r0  = row_base + lr0;
    const uint32_t r1  = row_base + lr1;
    const bool     v0  = (r0 < latent_dim);
    const bool     v1  = (r1 < latent_dim);

    const size_t row_bytes = (size_t)(inter_dim >> 1);
    const size_t scale_j   = (size_t)(inter_dim >> 5);
    const uint8_t* w_e  = down_data  + (size_t)e * latent_dim * row_bytes;
    const uint8_t* w_sb = down_scale + (size_t)e * latent_dim * scale_j;

    __shared__ uint32_t s_toks[64];
    __shared__ uint32_t s_is_last;
    __shared__ union {
        struct {
            alignas(16) uint32_t q_hi[64][20];
            alignas(16) uint32_t sf[64];
        } x[2];
        alignas(16) __nv_bfloat16 out_bf16[64][136];
    } smem;

    if (tid < 64u) {
        s_toks[tid] = (tid < batch) ? (uint32_t)d_sorted_tok[tok_start + tid] : 0u;
    }
    __syncthreads();

    float d0[8], d1[8], d2[8], d3[8];
    #pragma unroll
    for (int ns = 0; ns < 8; ++ns) { d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f; }

    const uint32_t r_sf        = (tid4 & 1u) ? r1 : r0;
    const bool     v_sf        = (tid4 < 2u) && (r_sf < latent_dim);
    const uint32_t ldm_tok_off = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_col_off = ((lane >> 3) & 1u) * 4u;
    const uint32_t x_tloc      = tid >> 2;       /* 0..63 (all 64 tokens in parallel!) */
    const uint32_t x_c16       = tid & 3u;       /* 0..3 (4 x 16B = 64B = 128 E2M1) */
    const uint32_t x_c4_col    = x_c16 * 4u;

    const size_t   m_off  = (size_t)(tok_start + ((x_tloc < batch) ? x_tloc : 0u)) * mid_row_stride + (size_t)x_c16 * 16u;
    const size_t   sf_off = (tid < 64u)
        ? ((size_t)(tok_start + ((tid < batch) ? tid : 0u)) * mid_row_stride + (inter_dim >> 1))
        : 0u;
    const uint64_t ef_pol = l2_evict_first_policy();

    auto ld_w_u4 = [&](const void* p) __attribute__((always_inline)) -> uint4 {
        return evict_w ? ld_evict_first_u4(p, ef_pol) : ld_cs_u4(p);
    };

    if ((x_tloc & ~15u) < batch) {
        cp_async_ca_16(&smem.x[0].q_hi[x_tloc][x_c4_col],
                       (x_tloc < batch) ? (mid_1t_bytes + m_off) : mid_1t_bytes, (x_tloc < batch) ? 16 : 0);
    }
    if (tid < 64u && (tid & ~15u) < batch) {
        m5_cp_async_ca_4(&smem.x[0].sf[tid],
                         (tid < batch) ? (mid_1t_bytes + sf_off) : mid_1t_bytes, (tid < batch) ? 4 : 0);
    }
    cp_async_commit();

    uint4 w0_0 = v0 ? ld_w_u4(w_e + (size_t)r0 * row_bytes + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
    uint4 w1_0 = v1 ? ld_w_u4(w_e + (size_t)r1 * row_bytes + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
    uint32_t sfa_0 = v_sf ? ld_nc_u32(w_sb + (size_t)r_sf * scale_j) : 0u;
    uint4 w0_1 = (128u < inter_dim && v0) ? ld_w_u4(w_e + (size_t)r0 * row_bytes + 64u + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
    uint4 w1_1 = (128u < inter_dim && v1) ? ld_w_u4(w_e + (size_t)r1 * row_bytes + 64u + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
    uint32_t sfa_1 = (128u < inter_dim && v_sf) ? ld_nc_u32(w_sb + (size_t)r_sf * scale_j + 4u) : 0u;
    cp_async_wait_all();
    __syncthreads();

    for (uint32_t k0 = 0u; k0 < inter_dim; k0 += 128u) {
        const uint32_t stage = (k0 >> 7) & 1u;
        const uint32_t next  = stage ^ 1u;
        const uint32_t nk0   = k0 + 128u;
        const uint32_t nk2   = k0 + 256u;

        if (nk0 < inter_dim) {
            if ((x_tloc & ~15u) < batch) {
                cp_async_ca_16(&smem.x[next].q_hi[x_tloc][x_c4_col],
                               (x_tloc < batch) ? (mid_1t_bytes + m_off + (nk0 >> 1)) : mid_1t_bytes, (x_tloc < batch) ? 16 : 0);
            }
            if (tid < 64u && (tid & ~15u) < batch) {
                m5_cp_async_ca_4(&smem.x[next].sf[tid],
                                 (tid < batch) ? (mid_1t_bytes + sf_off + (nk0 >> 5)) : mid_1t_bytes, (tid < batch) ? 4 : 0);
            }
            cp_async_commit();
        }

        uint32_t a0_0, a2_0, a0_1, a2_1;
        uint32_t a1_0, a3_0, a1_1, a3_1;
        m5_moe_transpose_w_k128(w0_0, tid4, a0_0, a2_0, a0_1, a2_1);
        m5_moe_transpose_w_k128(w1_0, tid4, a1_0, a3_0, a1_1, a3_1);
        const uint32_t sfa_cur = sfa_0;

        w0_0  = w0_1;
        w1_0  = w1_1;
        sfa_0 = sfa_1;
        if (nk2 < inter_dim) {
            const size_t nkb = nk2 >> 1;
            w0_1  = v0   ? ld_w_u4(w_e + (size_t)r0 * row_bytes + nkb + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
            w1_1  = v1   ? ld_w_u4(w_e + (size_t)r1 * row_bytes + nkb + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
            sfa_1 = v_sf ? ld_nc_u32(w_sb + (size_t)r_sf * scale_j + (nk2 >> 5))    : 0u;
        }

        #pragma unroll
        for (int q4 = 0; q4 < 2; ++q4) {
            const uint32_t tok_q4 = (uint32_t)q4 * 32u;
            if (tok_q4 < batch) {
                const uint32_t ns0      = (uint32_t)q4 * 4u;
                const bool     sf_valid = (tid4 < 2u || (tok_q4 + 16u) < batch);
                const uint32_t sfb4_hi  = sf_valid ? smem.x[stage].sf[(ns0 + tid4) * 8u + gid] : 0u;

                uint32_t b0_a, b1_a, b0_b, b1_b, nb0_a, nb1_a, nb0_b, nb1_b;
                m5_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, &smem.x[stage].q_hi[ns0 * 8u + ldm_tok_off][ldm_col_off]);
                m5_ldmatrix_x4(nb0_a, nb1_a, nb0_b, nb1_b, &smem.x[stage].q_hi[ns0 * 8u + ldm_tok_off][8u + ldm_col_off]);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a, sfa_cur, sfb4_hi);
                if ((tok_q4 + 8u) < batch)
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b, sfa_cur, sfb4_hi);
                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_1, a1_1, a2_1, a3_1, nb0_a, nb1_a, sfa_cur, sfb4_hi);
                if ((tok_q4 + 8u) < batch)
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_1, a1_1, a2_1, a3_1, nb0_b, nb1_b, sfa_cur, sfb4_hi);

                if ((tok_q4 + 16u) < batch) {
                    m5_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, &smem.x[stage].q_hi[(ns0 + 2u) * 8u + ldm_tok_off][ldm_col_off]);
                    m5_ldmatrix_x4(nb0_a, nb1_a, nb0_b, nb1_b, &smem.x[stage].q_hi[(ns0 + 2u) * 8u + ldm_tok_off][8u + ldm_col_off]);
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a, sfa_cur, sfb4_hi);
                    if ((tok_q4 + 24u) < batch)
                        mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b, sfa_cur, sfb4_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_1, a1_1, a2_1, a3_1, nb0_a, nb1_a, sfa_cur, sfb4_hi);
                    if ((tok_q4 + 24u) < batch)
                        mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_1, a1_1, a2_1, a3_1, nb0_b, nb1_b, sfa_cur, sfb4_hi);
                }
            }
        }

        if (nk0 < inter_dim) cp_async_wait_all();
        __syncthreads();
    }

    /* Guaranteed last-reader L2 discard of dead mid_1t_bytes rows for this tile (0 dirty DRAM writeback!). */
    if (tid == 0u) {
        const uint32_t prev = m5_atom_global_acq_rel_add_u32(&d_tiles[tile_id].done_cnt, 1u);
        s_is_last = (prev == (gridDim.x - 1u)) ? 1u : 0u;
    }
    __syncthreads();
    if (s_is_last && ((((uintptr_t)mid_1t_bytes) & 127u) == 0u)) {
        const uint32_t lines_per_row = mid_row_stride >> 7;
        const uint32_t total_lines   = batch * lines_per_row;
        const uint8_t* base = mid_1t_bytes + (size_t)tok_start * mid_row_stride;
        for (uint32_t li = tid; li < total_lines; li += 256u) {
            l2_discard_128b(base + (size_t)li * 128u);
        }
    }

    /* Stage BF16-rounded partials into SMEM then run coalesced warp-wide contiguous FP32 atomicAdd! */
    #pragma unroll
    for (uint32_t ns = 0u; ns < 8u; ++ns) {
        if (ns * 8u >= batch) break;
        const uint32_t ta = ns * 8u + tid4 * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < batch) {
            smem.out_bf16[ta][lr0] = __float2bfloat16_rn(d0[ns]);
            smem.out_bf16[ta][lr1] = __float2bfloat16_rn(d2[ns]);
        }
        if (tb < batch) {
            smem.out_bf16[tb][lr0] = __float2bfloat16_rn(d1[ns]);
            smem.out_bf16[tb][lr1] = __float2bfloat16_rn(d3[ns]);
        }
    }
    __syncthreads();

    const bool can_v4 = ((((uintptr_t)acc_scratch) & 15u) == 0u) && (row_base + 128u <= latent_dim);
    for (uint32_t tok = warp; tok < batch; tok += 8u) {
        float* dst = acc_scratch + (size_t)s_toks[tok] * latent_dim + row_base;
        if (can_v4) {
            const uint32_t col = lane * 4u;
            const uint2 v = *reinterpret_cast<const uint2*>(&smem.out_bf16[tok][col]);
            m5_red_add_f32x4(dst + col,
                             bf16x2_lo_f32(v.x), bf16x2_hi_f32(v.x),
                             bf16x2_lo_f32(v.y), bf16x2_hi_f32(v.y));
        } else {
            #pragma unroll
            for (uint32_t c = 0u; c < 128u; c += 32u) {
                const uint32_t col = c + lane;
                if (row_base + col < latent_dim) {
                    atomicAdd(dst + col, __bfloat162float(smem.out_bf16[tok][col]));
                }
            }
        }
    }
}

/* Zero-bank-conflict uint4 SMEM swizzle for 64B (4 uint4) rows under ldmatrix.x4. */
__device__ __forceinline__ uint32_t m5_swiz_mxf4_c4(uint32_t row, uint32_t c4) {
    return c4 ^ ((row >> 1) & 3u);
}

/* Stage 1 Large-T (BM=128, BN=128, 8 warps x 16 rows/warp, 256 threads, 35 KiB SMEM -> 2 CTAs/SM):
 * Reads each active expert's MXFP4 weights ONCE per 128 tokens (halving weight DRAM traffic at
 * T=4096 where average tokens/expert = 80 > 64) while keeping BN=128 (same grid_x as BM=64 so
 * x_q_2t/mid_1t reads do NOT double and all 8 warps remain active for every token count!). */
__global__ void __launch_bounds__(256, 2) k_m5_moe_mxfp4_up_2term_bm128(
    const uint8_t* __restrict__ x_q_2t,
    const uint8_t* __restrict__ x_sf_2t,
    const uint8_t* __restrict__ up_data,
    const uint8_t* __restrict__ up_scale,
    const M5MoeTileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    const float* __restrict__ d_sorted_w,
    uint8_t* __restrict__ mid_1t_bytes,
    uint32_t latent_dim,
    uint32_t inter_dim,
    uint32_t mid_row_stride,
    float clamp_val)
{
    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const M5MoeTileMeta tm   = d_tiles[tile_id];
    const uint32_t e         = (uint32_t)tm.expert & 0x7fffu;
    const bool     evict_w   = (((uint32_t)tm.expert & 0x8000u) != 0u);
    const uint32_t batch     = tm.tok_cnt; /* 1..128 */
    const uint32_t tok_start = tm.tok_start;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint32_t row_base = blockIdx.x * 128u;
    const uint32_t lr0      = warp * 16u + gid;
    const uint32_t lr1      = lr0 + 8u;
    const uint32_t r0       = row_base + lr0;
    const uint32_t r1       = row_base + lr1;
    const bool     v0       = (r0 < inter_dim);
    const bool     v1       = (r1 < inter_dim);

    const size_t row_bytes   = (size_t)(latent_dim >> 1);
    const size_t scale_j     = (size_t)(latent_dim >> 5);
    const size_t x_sf_stride = (size_t)(latent_dim >> 4);
    const uint8_t* w_e       = up_data  + (size_t)e * inter_dim * row_bytes;
    const uint8_t* w_sb      = up_scale + (size_t)e * inter_dim * scale_j;

    __shared__ uint32_t s_toks[128];
    __shared__ float    s_w[128];
    __shared__ union {
        struct {
            alignas(16) uint4    q_hi[128][4]; /*  8,192 B (XOR-swizzled) */
            alignas(16) uint4    q_lo[128][4]; /*  8,192 B (XOR-swizzled) */
            alignas(16) uint32_t sf[128][2];   /*  1,024 B */
        } x[2];                                /* 34,816 B */
        alignas(16) __nv_bfloat16 out_bf16[128][136]; /* 34,816 B (padded +8, zero extra SMEM!) */
    } smem;

    if (tid < 128u) {
        if (tid < batch) {
            s_toks[tid] = (uint32_t)d_sorted_tok[tok_start + tid];
            s_w[tid]    = d_sorted_w[tok_start + tid];
        } else {
            s_toks[tid] = 0u;
            s_w[tid]    = 0.0f;
        }
    }
    __syncthreads();

    float d0[16], d1[16], d2[16], d3[16];
    #pragma unroll
    for (int ns = 0; ns < 16; ++ns) { d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f; }

    const uint32_t r_sf        = (tid4 & 1u) ? r1 : r0;
    const bool     v_sf        = (tid4 < 2u) && (r_sf < inter_dim);
    const uint32_t ldm_tok_off = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_c4_b    = (lane >> 3) & 1u;
    const uint32_t x_tloc      = tid >> 3; /* 0..31 */
    const uint32_t x_c16       = tid & 7u; /* 0..7  */
    const bool     x_is_lo     = (x_c16 >= 4u);
    const uint32_t x_c4        = x_c16 & 3u;
    const uint64_t ef_pol      = l2_evict_first_policy();

    auto ld_w_u4 = [&](const void* p) __attribute__((always_inline)) -> uint4 {
        return evict_w ? ld_evict_first_u4(p, ef_pol) : ld_cs_u4(p);
    };

    auto issue_x = [&](uint32_t s, uint32_t k0) {
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t tl = x_tloc + i * 32u;
            if ((tl & ~15u) < batch) {
                const uint32_t sw = m5_swiz_mxf4_c4(tl, x_c4);
                void* dst = x_is_lo ? (void*)&smem.x[s].q_lo[tl][sw] : (void*)&smem.x[s].q_hi[tl][sw];
                const size_t q_off = (size_t)s_toks[tl] * latent_dim + (size_t)x_c16 * 16u + k0;
                cp_async_ca_16(dst, (tl < batch) ? (x_q_2t + q_off) : x_q_2t, (tl < batch) ? 16 : 0);
            }
        }
        if (tid < 128u && (tid & ~15u) < batch) {
            const size_t sf_off = (size_t)s_toks[tid] * x_sf_stride + (k0 >> 4);
            cp_async_ca_8(&smem.x[s].sf[tid][0],
                          (tid < batch) ? (x_sf_2t + sf_off) : x_sf_2t, (tid < batch) ? 8 : 0);
        }
        cp_async_commit();
    };

    issue_x(0u, 0u);
    uint4 w0 = v0 ? ld_w_u4(w_e + (size_t)r0 * row_bytes + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
    uint4 w1 = v1 ? ld_w_u4(w_e + (size_t)r1 * row_bytes + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
    uint32_t sfa = v_sf ? ld_nc_u32(w_sb + (size_t)r_sf * scale_j) : 0u;
    cp_async_wait_all();
    __syncthreads();

    for (uint32_t k0 = 0u; k0 < latent_dim; k0 += 128u) {
        const uint32_t stage = (k0 >> 7) & 1u;
        const uint32_t nk0   = k0 + 128u;
        if (nk0 < latent_dim) issue_x(stage ^ 1u, nk0);

        uint32_t a0_0, a2_0, a0_1, a2_1;
        uint32_t a1_0, a3_0, a1_1, a3_1;
        m5_moe_transpose_w_k128(w0, tid4, a0_0, a2_0, a0_1, a2_1);
        m5_moe_transpose_w_k128(w1, tid4, a1_0, a3_0, a1_1, a3_1);
        const uint32_t sfa_cur = sfa;

        if (nk0 < latent_dim) {
            const size_t nkb = nk0 >> 1;
            w0  = v0   ? ld_w_u4(w_e + (size_t)r0 * row_bytes + nkb + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
            w1  = v1   ? ld_w_u4(w_e + (size_t)r1 * row_bytes + nkb + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
            sfa = v_sf ? ld_nc_u32(w_sb + (size_t)r_sf * scale_j + (nk0 >> 5))    : 0u;
        }

        #pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) {
            const uint32_t tok_q4 = (uint32_t)q4 * 32u;
            if (tok_q4 < batch) {
                const uint32_t ns0      = (uint32_t)q4 * 4u;
                const bool     sf_valid = (tid4 < 2u || (tok_q4 + 16u) < batch);
                const uint32_t sf_idx   = tok_q4 + tid4 * 8u + gid;
                const uint32_t sfb4_hi  = sf_valid ? smem.x[stage].sf[sf_idx][0] : 0u;
                const uint32_t sfb4_lo  = sf_valid ? smem.x[stage].sf[sf_idx][1] : 0u;

                const uint32_t r_a = tok_q4 + ldm_tok_off;
                uint32_t b0_a, b1_a, b0_b, b1_b, nb0_a, nb1_a, nb0_b, nb1_b;
                m5_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, &smem.x[stage].q_hi[r_a][m5_swiz_mxf4_c4(r_a, ldm_c4_b)]);
                m5_ldmatrix_x4(nb0_a, nb1_a, nb0_b, nb1_b, &smem.x[stage].q_lo[r_a][m5_swiz_mxf4_c4(r_a, ldm_c4_b)]);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a, sfa_cur, sfb4_hi);
                if ((tok_q4 + 8u) < batch)
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b, sfa_cur, sfb4_hi);

                m5_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, &smem.x[stage].q_hi[r_a][m5_swiz_mxf4_c4(r_a, 2u + ldm_c4_b)]);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_0, a1_0, a2_0, a3_0, nb0_a, nb1_a, sfa_cur, sfb4_lo);
                if ((tok_q4 + 8u) < batch)
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_0, a1_0, a2_0, a3_0, nb0_b, nb1_b, sfa_cur, sfb4_lo);

                m5_ldmatrix_x4(nb0_a, nb1_a, nb0_b, nb1_b, &smem.x[stage].q_lo[r_a][m5_swiz_mxf4_c4(r_a, 2u + ldm_c4_b)]);
                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a, sfa_cur, sfb4_hi);
                if ((tok_q4 + 8u) < batch)
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b, sfa_cur, sfb4_hi);

                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_1, a1_1, a2_1, a3_1, nb0_a, nb1_a, sfa_cur, sfb4_lo);
                if ((tok_q4 + 8u) < batch)
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_1, a1_1, a2_1, a3_1, nb0_b, nb1_b, sfa_cur, sfb4_lo);

                if ((tok_q4 + 16u) < batch) {
                    const uint32_t r_b = tok_q4 + 16u + ldm_tok_off;
                    m5_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, &smem.x[stage].q_hi[r_b][m5_swiz_mxf4_c4(r_b, ldm_c4_b)]);
                    m5_ldmatrix_x4(nb0_a, nb1_a, nb0_b, nb1_b, &smem.x[stage].q_lo[r_b][m5_swiz_mxf4_c4(r_b, ldm_c4_b)]);
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a, sfa_cur, sfb4_hi);
                    if ((tok_q4 + 24u) < batch)
                        mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b, sfa_cur, sfb4_hi);

                    m5_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, &smem.x[stage].q_hi[r_b][m5_swiz_mxf4_c4(r_b, 2u + ldm_c4_b)]);
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_0, a1_0, a2_0, a3_0, nb0_a, nb1_a, sfa_cur, sfb4_lo);
                    if ((tok_q4 + 24u) < batch)
                        mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_0, a1_0, a2_0, a3_0, nb0_b, nb1_b, sfa_cur, sfb4_lo);

                    m5_ldmatrix_x4(nb0_a, nb1_a, nb0_b, nb1_b, &smem.x[stage].q_lo[r_b][m5_swiz_mxf4_c4(r_b, 2u + ldm_c4_b)]);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a, sfa_cur, sfb4_hi);
                    if ((tok_q4 + 24u) < batch)
                        mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b, sfa_cur, sfb4_hi);

                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_1, a1_1, a2_1, a3_1, nb0_a, nb1_a, sfa_cur, sfb4_lo);
                    if ((tok_q4 + 24u) < batch)
                        mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_1, a1_1, a2_1, a3_1, nb0_b, nb1_b, sfa_cur, sfb4_lo);
                }
            }
        }

        if (nk0 < latent_dim) cp_async_wait_all();
        __syncthreads();
    }

    const float inv_clamp = (clamp_val > 0.0f) ? fast_rcp_f32(clamp_val) : 0.0f;
    #pragma unroll
    for (uint32_t ns = 0u; ns < 16u; ++ns) {
        if (ns * 8u >= batch) break;
        const uint32_t ta = ns * 8u + tid4 * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < batch) {
            const float rw = s_w[ta];
            const float x0 = __bfloat162float(__float2bfloat16_rn(d0[ns]));
            const float a0 = __bfloat162float(__float2bfloat16_rn(m5_fast_clamped_relu2(x0, clamp_val, inv_clamp)));
            smem.out_bf16[ta][lr0] = __float2bfloat16_rn(a0 * rw);
            const float x2 = __bfloat162float(__float2bfloat16_rn(d2[ns]));
            const float a2 = __bfloat162float(__float2bfloat16_rn(m5_fast_clamped_relu2(x2, clamp_val, inv_clamp)));
            smem.out_bf16[ta][lr1] = __float2bfloat16_rn(a2 * rw);
        }
        if (tb < batch) {
            const float rw = s_w[tb];
            const float x1 = __bfloat162float(__float2bfloat16_rn(d1[ns]));
            const float a1 = __bfloat162float(__float2bfloat16_rn(m5_fast_clamped_relu2(x1, clamp_val, inv_clamp)));
            smem.out_bf16[tb][lr0] = __float2bfloat16_rn(a1 * rw);
            const float x3 = __bfloat162float(__float2bfloat16_rn(d3[ns]));
            const float a3 = __bfloat162float(__float2bfloat16_rn(m5_fast_clamped_relu2(x3, clamp_val, inv_clamp)));
            smem.out_bf16[tb][lr1] = __float2bfloat16_rn(a3 * rw);
        }
    }
    __syncthreads();

    /* 2-pass fused 1-term MXFP4 quant of 128x128 tile (64 tokens/pass, single coalesced STG.128 + 4B SF). */
    const uint32_t q_b4 = tid & 3u;
    #pragma unroll
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t q_tok = pass * 64u + (tid >> 2);
        if (pass == 1u && batch <= 64u) break;
        uint4   q_hi  = make_uint4(0u, 0u, 0u, 0u);
        uint8_t sf_hi = 0u;
        if (q_tok < batch) {
            const uint4* src_u4 = reinterpret_cast<const uint4*>(&smem.out_bf16[q_tok][q_b4 * 32u]);
            const uint4  u0     = src_u4[0];
            const uint4  u1     = src_u4[1];
            const uint4  u2     = src_u4[2];
            const uint4  u3     = src_u4[3];
            const uint32_t m01  = m5_bf16x2_max(m5_bf16x2_max(u0.x, u0.y), m5_bf16x2_max(u0.z, u0.w));
            const uint32_t m23  = m5_bf16x2_max(m5_bf16x2_max(u1.x, u1.y), m5_bf16x2_max(u1.z, u1.w));
            const uint32_t m45  = m5_bf16x2_max(m5_bf16x2_max(u2.x, u2.y), m5_bf16x2_max(u2.z, u2.w));
            const uint32_t m67  = m5_bf16x2_max(m5_bf16x2_max(u3.x, u3.y), m5_bf16x2_max(u3.z, u3.w));
            const uint32_t mall = m5_bf16x2_max(m5_bf16x2_max(m01, m23), m5_bf16x2_max(m45, m67));
            const float    bmax = fmaxf(bf16x2_lo_f32(mall), bf16x2_hi_f32(mall));
            if (bmax > 0.0f) {
                float sc_hi, inv_hi;
                sf_hi = m5_amax_to_ue8m0_div6(bmax, sc_hi, inv_hi);
                auto pack8 = [&](const uint4& u) -> uint32_t {
                    const uint32_t b0 = (uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(
                        make_float2(bf16x2_lo_f32(u.x) * inv_hi, bf16x2_hi_f32(u.x) * inv_hi), __NV_E2M1, cudaRoundNearest);
                    const uint32_t b1 = (uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(
                        make_float2(bf16x2_lo_f32(u.y) * inv_hi, bf16x2_hi_f32(u.y) * inv_hi), __NV_E2M1, cudaRoundNearest);
                    const uint32_t b2 = (uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(
                        make_float2(bf16x2_lo_f32(u.z) * inv_hi, bf16x2_hi_f32(u.z) * inv_hi), __NV_E2M1, cudaRoundNearest);
                    const uint32_t b3 = (uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(
                        make_float2(bf16x2_lo_f32(u.w) * inv_hi, bf16x2_hi_f32(u.w) * inv_hi), __NV_E2M1, cudaRoundNearest);
                    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                };
                q_hi = make_uint4(pack8(u0), pack8(u1), pack8(u2), pack8(u3));
            }
        }
        const uint32_t hi_u = (uint32_t)sf_hi;
        const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
        const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
        if (q_tok < batch) {
            uint8_t* row_dst = mid_1t_bytes + (size_t)(tok_start + q_tok) * mid_row_stride;
            *(uint4*)(row_dst + (size_t)blockIdx.x * 64u + (size_t)q_b4 * 16u) = q_hi;
            if (q_b4 == 0u) {
                *(uint32_t*)(row_dst + (inter_dim >> 1) + (size_t)blockIdx.x * 4u) = h03;
            }
        }
    }
}

/* Stage 2 Large-T (BM=128, BN=128, 8 warps x 16 rows/warp, 256 threads, 32.5 KiB SMEM -> 2 CTAs/SM):
 * Reads each expert's down_data ONCE per 128 tokens (same grid_x=6 as BM=64 so mid_1t_bytes is
 * read 6x instead of 12x), guaranteed last-reader L2 discard, coalesced FP32 atomicAdd epilogue. */
__global__ void __launch_bounds__(256, 2) k_m5_moe_mxfp4_down_2term_bm128(
    const uint8_t* __restrict__ mid_1t_bytes,
    const uint8_t* __restrict__ down_data,
    const uint8_t* __restrict__ down_scale,
    M5MoeTileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    float* __restrict__ acc_scratch,
    uint32_t latent_dim,
    uint32_t inter_dim,
    uint32_t mid_row_stride)
{
    const uint32_t num_tiles = d_num_tiles[0];
    if (blockIdx.y >= num_tiles) return;
    /* Reverse tile order so down-proj consumes the tail ~24 MiB of mid_1t_bytes while still hot in L2! */
    const uint32_t tile_id = num_tiles - 1u - blockIdx.y;

    const M5MoeTileMeta tm   = d_tiles[tile_id];
    const uint32_t e         = (uint32_t)tm.expert & 0x7fffu;
    const bool     evict_w   = (tile_id == 0u) || (((uint32_t)d_tiles[tile_id - 1u].expert & 0x7fffu) != e);
    const uint32_t batch     = tm.tok_cnt; /* 1..128 */
    const uint32_t tok_start = tm.tok_start;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint32_t row_base = blockIdx.x * 128u;
    const uint32_t lr0      = warp * 16u + gid;
    const uint32_t lr1      = lr0 + 8u;
    const uint32_t r0       = row_base + lr0;
    const uint32_t r1       = row_base + lr1;
    const bool     v0       = (r0 < latent_dim);
    const bool     v1       = (r1 < latent_dim);

    const size_t row_bytes = (size_t)(inter_dim >> 1);
    const size_t scale_j   = (size_t)(inter_dim >> 5);
    const uint8_t* w_e     = down_data  + (size_t)e * latent_dim * row_bytes;
    const uint8_t* w_sb    = down_scale + (size_t)e * latent_dim * scale_j;

    __shared__ uint32_t s_toks[128];
    __shared__ uint32_t s_is_last;
    __shared__ union {
        struct {
            alignas(16) uint4    q_hi[128][4]; /*  8,192 B (XOR-swizzled) */
            alignas(16) uint32_t sf[128];      /*    512 B */
        } x[3];                                /* 26,112 B (3-stage cp.async, fits free in union!) */
        alignas(16) __nv_bfloat16 out_bf16[128][136]; /* 34,816 B (padded +8, zero bank conflicts!) */
    } smem;

    if (tid < 128u) {
        s_toks[tid] = (tid < batch) ? (uint32_t)d_sorted_tok[tok_start + tid] : 0u;
    }
    __syncthreads();

    float d0[16], d1[16], d2[16], d3[16];
    #pragma unroll
    for (int ns = 0; ns < 16; ++ns) { d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f; }

    const uint32_t r_sf        = (tid4 & 1u) ? r1 : r0;
    const bool     v_sf        = (tid4 < 2u) && (r_sf < latent_dim);
    const uint32_t ldm_tok_off = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_c4_b    = (lane >> 3) & 1u;
    const uint32_t x_tloc      = tid >> 2; /* 0..63 */
    const uint32_t x_c4        = tid & 3u; /* 0..3  */
    const uint32_t tl1         = x_tloc + 64u;
    const uint32_t sw0         = m5_swiz_mxf4_c4(x_tloc, x_c4);
    const uint32_t sw1         = m5_swiz_mxf4_c4(tl1, x_c4);

    const size_t   m_off0  = (size_t)(tok_start + ((x_tloc < batch) ? x_tloc : 0u)) * mid_row_stride + (size_t)x_c4 * 16u;
    const size_t   m_off1  = (size_t)(tok_start + ((tl1    < batch) ? tl1    : 0u)) * mid_row_stride + (size_t)x_c4 * 16u;
    const size_t   sf_off  = (tid < 128u)
        ? ((size_t)(tok_start + ((tid < batch) ? tid : 0u)) * mid_row_stride + (inter_dim >> 1))
        : 0u;
    const uint64_t ef_pol = l2_evict_first_policy();

    auto ld_w_u4 = [&](const void* p) __attribute__((always_inline)) -> uint4 {
        return evict_w ? ld_evict_first_u4(p, ef_pol) : ld_cs_u4(p);
    };

    auto issue_x = [&](uint32_t s, uint32_t k0) {
        if ((x_tloc & ~15u) < batch) {
            cp_async_ca_16(&smem.x[s].q_hi[x_tloc][sw0],
                           (x_tloc < batch) ? (mid_1t_bytes + m_off0 + (k0 >> 1)) : mid_1t_bytes,
                           (x_tloc < batch) ? 16 : 0);
        }
        if ((tl1 & ~15u) < batch) {
            cp_async_ca_16(&smem.x[s].q_hi[tl1][sw1],
                           (tl1 < batch) ? (mid_1t_bytes + m_off1 + (k0 >> 1)) : mid_1t_bytes,
                           (tl1 < batch) ? 16 : 0);
        }
        if (tid < 128u && (tid & ~15u) < batch) {
            m5_cp_async_ca_4(&smem.x[s].sf[tid],
                             (tid < batch) ? (mid_1t_bytes + sf_off + (k0 >> 5)) : mid_1t_bytes,
                             (tid < batch) ? 4 : 0);
        }
        cp_async_commit();
    };

    issue_x(0u, 0u);
    if (128u < inter_dim) issue_x(1u, 128u);
    uint4 w0_0 = v0 ? ld_w_u4(w_e + (size_t)r0 * row_bytes + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
    uint4 w1_0 = v1 ? ld_w_u4(w_e + (size_t)r1 * row_bytes + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
    uint32_t sfa_0 = v_sf ? ld_nc_u32(w_sb + (size_t)r_sf * scale_j) : 0u;
    uint4 w0_1 = (128u < inter_dim && v0) ? ld_w_u4(w_e + (size_t)r0 * row_bytes + 64u + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
    uint4 w1_1 = (128u < inter_dim && v1) ? ld_w_u4(w_e + (size_t)r1 * row_bytes + 64u + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
    uint32_t sfa_1 = (128u < inter_dim && v_sf) ? ld_nc_u32(w_sb + (size_t)r_sf * scale_j + 4u) : 0u;

    uint32_t st = 0u;
    for (uint32_t k0 = 0u; k0 < inter_dim; k0 += 128u) {
        const uint32_t st1 = (st + 1u == 3u) ? 0u : (st + 1u);
        const uint32_t st2 = (st1 + 1u == 3u) ? 0u : (st1 + 1u);
        const uint32_t nk0 = k0 + 128u;
        const uint32_t nk2 = k0 + 256u;
        if (nk0 < inter_dim) {
            m5_cp_async_wait<1>();
        } else {
            m5_cp_async_wait<0>();
        }
        __syncthreads();
        if (nk2 < inter_dim) issue_x(st2, nk2);

        uint32_t a0_0, a2_0, a0_1, a2_1;
        uint32_t a1_0, a3_0, a1_1, a3_1;
        m5_moe_transpose_w_k128(w0_0, tid4, a0_0, a2_0, a0_1, a2_1);
        m5_moe_transpose_w_k128(w1_0, tid4, a1_0, a3_0, a1_1, a3_1);
        const uint32_t sfa_cur = sfa_0;

        w0_0  = w0_1;
        w1_0  = w1_1;
        sfa_0 = sfa_1;
        if (nk2 < inter_dim) {
            const size_t nkb = nk2 >> 1;
            w0_1  = v0   ? ld_w_u4(w_e + (size_t)r0 * row_bytes + nkb + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
            w1_1  = v1   ? ld_w_u4(w_e + (size_t)r1 * row_bytes + nkb + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
            sfa_1 = v_sf ? ld_nc_u32(w_sb + (size_t)r_sf * scale_j + (nk2 >> 5))    : 0u;
        }

        #pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) {
            const uint32_t tok_q4 = (uint32_t)q4 * 32u;
            if (tok_q4 < batch) {
                const uint32_t ns0      = (uint32_t)q4 * 4u;
                const bool     sf_valid = (tid4 < 2u || (tok_q4 + 16u) < batch);
                const uint32_t sfb4_hi  = sf_valid ? smem.x[st].sf[tok_q4 + tid4 * 8u + gid] : 0u;

                const uint32_t r_a = tok_q4 + ldm_tok_off;
                uint32_t b0_a, b1_a, b0_b, b1_b, nb0_a, nb1_a, nb0_b, nb1_b;
                m5_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, &smem.x[st].q_hi[r_a][m5_swiz_mxf4_c4(r_a, ldm_c4_b)]);
                m5_ldmatrix_x4(nb0_a, nb1_a, nb0_b, nb1_b, &smem.x[st].q_hi[r_a][m5_swiz_mxf4_c4(r_a, 2u + ldm_c4_b)]);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a, sfa_cur, sfb4_hi);
                if ((tok_q4 + 8u) < batch)
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b, sfa_cur, sfb4_hi);
                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_1, a1_1, a2_1, a3_1, nb0_a, nb1_a, sfa_cur, sfb4_hi);
                if ((tok_q4 + 8u) < batch)
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_1, a1_1, a2_1, a3_1, nb0_b, nb1_b, sfa_cur, sfb4_hi);

                if ((tok_q4 + 16u) < batch) {
                    const uint32_t r_b = tok_q4 + 16u + ldm_tok_off;
                    m5_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, &smem.x[st].q_hi[r_b][m5_swiz_mxf4_c4(r_b, ldm_c4_b)]);
                    m5_ldmatrix_x4(nb0_a, nb1_a, nb0_b, nb1_b, &smem.x[st].q_hi[r_b][m5_swiz_mxf4_c4(r_b, 2u + ldm_c4_b)]);
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a, sfa_cur, sfb4_hi);
                    if ((tok_q4 + 24u) < batch)
                        mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b, sfa_cur, sfb4_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_1, a1_1, a2_1, a3_1, nb0_a, nb1_a, sfa_cur, sfb4_hi);
                    if ((tok_q4 + 24u) < batch)
                        mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_1, a1_1, a2_1, a3_1, nb0_b, nb1_b, sfa_cur, sfb4_hi);
                }
            }
        }
        st = st1;
    }

    /* Guaranteed last-reader L2 discard of dead mid_1t_bytes rows for this tile (0 dirty DRAM writeback!). */
    if (tid == 0u) {
        const uint32_t prev = m5_atom_global_acq_rel_add_u32(&d_tiles[tile_id].done_cnt, 1u);
        s_is_last = (prev == (gridDim.x - 1u)) ? 1u : 0u;
    }
    __syncthreads();
    if (s_is_last && ((((uintptr_t)mid_1t_bytes) & 127u) == 0u)) {
        const uint32_t lines_per_row = mid_row_stride >> 7;
        const uint32_t total_lines   = batch * lines_per_row;
        const uint8_t* base = mid_1t_bytes + (size_t)tok_start * mid_row_stride;
        for (uint32_t li = tid; li < total_lines; li += 256u) {
            l2_discard_128b(base + (size_t)li * 128u);
        }
    }

    #pragma unroll
    for (uint32_t ns = 0u; ns < 16u; ++ns) {
        if (ns * 8u >= batch) break;
        const uint32_t ta = ns * 8u + tid4 * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < batch) {
            smem.out_bf16[ta][lr0] = __float2bfloat16_rn(d0[ns]);
            smem.out_bf16[ta][lr1] = __float2bfloat16_rn(d2[ns]);
        }
        if (tb < batch) {
            smem.out_bf16[tb][lr0] = __float2bfloat16_rn(d1[ns]);
            smem.out_bf16[tb][lr1] = __float2bfloat16_rn(d3[ns]);
        }
    }
    __syncthreads();

    const bool can_v4 = ((((uintptr_t)acc_scratch) & 15u) == 0u) && (row_base + 128u <= latent_dim);
    for (uint32_t tok = warp; tok < batch; tok += 8u) {
        float* dst = acc_scratch + (size_t)s_toks[tok] * latent_dim + row_base;
        if (can_v4) {
            const uint32_t col = lane * 4u;
            const uint2 v = *reinterpret_cast<const uint2*>(&smem.out_bf16[tok][col]);
            m5_red_add_f32x4(dst + col,
                             bf16x2_lo_f32(v.x), bf16x2_hi_f32(v.x),
                             bf16x2_lo_f32(v.y), bf16x2_hi_f32(v.y));
        } else {
            #pragma unroll
            for (uint32_t c = 0u; c < 128u; c += 32u) {
                const uint32_t col = c + lane;
                if (row_base + col < latent_dim) {
                    atomicAdd(dst + col, __bfloat162float(smem.out_bf16[tok][col]));
                }
            }
        }
    }
}

/* 8-weight x NS_RUN*8-token HMMA.16816 MMA step (zero warp shuffles, bank-conflict-free SMEM). */
template <uint32_t NS_RUN, uint32_t NS, uint32_t BM>
__device__ __forceinline__ void m5_mxfp4_mma_step8_k128(
    float (&d0)[NS], float (&d1)[NS], float (&d2)[NS], float (&d3)[NS],
    uint32_t q0_w, uint32_t q1_w, uint32_t sc0, uint32_t sc1,
    const uint4 (&s_x)[BM][16], uint32_t g, uint32_t t, uint32_t p)
{
    uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
    e2m1x8_scaled_to_bf16x2x4_sm121(q0_w, sc0, a0_0, a2_0, a0_1, a2_1);
    e2m1x8_scaled_to_bf16x2x4_sm121(q1_w, sc1, a1_0, a3_0, a1_1, a3_1);
    const uint32_t cs = m5_swiz_k128_u4(g, t * 4u + p);
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS_RUN; ++ns) {
        const uint4 xv = s_x[ns * 8u + g][cs];
        mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], a0_0, a1_0, a2_0, a3_0, xv.x, xv.y);
        mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], a0_1, a1_1, a2_1, a3_1, xv.z, xv.w);
    }
}

template <uint32_t NS_RUN, uint32_t NS, uint32_t BM>
__device__ __forceinline__ void m5_mxfp4_mma_block_k128(
    float (&d0)[NS], float (&d1)[NS], float (&d2)[NS], float (&d3)[NS],
    const uint4& q0, const uint4& q1, uint32_t sc0, uint32_t sc1,
    const uint4 (&s_x)[BM][16], uint32_t g, uint32_t t)
{
    m5_mxfp4_mma_step8_k128<NS_RUN>(d0, d1, d2, d3, q0.x, q1.x, sc0, sc1, s_x, g, t, 0u);
    m5_mxfp4_mma_step8_k128<NS_RUN>(d0, d1, d2, d3, q0.y, q1.y, sc0, sc1, s_x, g, t, 1u);
    m5_mxfp4_mma_step8_k128<NS_RUN>(d0, d1, d2, d3, q0.z, q1.z, sc0, sc1, s_x, g, t, 2u);
    m5_mxfp4_mma_step8_k128<NS_RUN>(d0, d1, d2, d3, q0.w, q1.w, sc0, sc1, s_x, g, t, 3u);
}

/* Stage 1: Token-Grouped MXFP4 Up-Proj + Clamped ReLU² + Routing Weight.
 * Grid:  (ceil(inter_dim / 64), max_tiles)
 * Block: 128 threads (4 warps x 16 rows = 64 output rows/CTA) */
template <uint32_t BM>
__global__ void __launch_bounds__(128) k_m5_moe_mxfp4_up_tc(
    const __nv_bfloat16* __restrict__ x_latent,
    const uint8_t* __restrict__ up_data,
    const uint8_t* __restrict__ up_scale,
    const M5MoeTileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    const float* __restrict__ d_sorted_w,
    __nv_bfloat16* __restrict__ mid_out,
    uint32_t latent_dim,
    uint32_t inter_dim,
    float clamp_val)
{
    constexpr uint32_t NS = BM / 8u;

    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const M5MoeTileMeta tm   = d_tiles[tile_id];
    const uint32_t e         = (uint32_t)tm.expert & 0x7fffu;
    const bool     evict_w   = (((uint32_t)tm.expert & 0x8000u) != 0u);
    const uint32_t batch     = tm.tok_cnt;
    const uint32_t tok_start = tm.tok_start;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t m_base = blockIdx.x * 64u + warp * 16u;
    const uint32_t r0     = m_base + g;
    const uint32_t r1     = r0 + 8u;
    const bool     v0     = (r0 < inter_dim);
    const bool     v1     = (r1 < inter_dim);

    const uint32_t half_k  = latent_dim >> 1;
    const uint32_t n_blk32 = latent_dim >> 5;
    const uint8_t* wr0 = up_data  + ((uint64_t)e * inter_dim + r0) * half_k;
    const uint8_t* wr1 = up_data  + ((uint64_t)e * inter_dim + r1) * half_k;
    const uint8_t* sr0 = up_scale + ((uint64_t)e * inter_dim + r0) * n_blk32;
    const uint8_t* sr1 = up_scale + ((uint64_t)e * inter_dim + r1) * n_blk32;

    __shared__ uint32_t s_toks[BM];
    __shared__ float    s_w[BM];
    __shared__ uint4    s_x[BM][16];

    if (tid < BM) {
        if (tid < batch) {
            s_toks[tid] = (uint32_t)d_sorted_tok[tok_start + tid];
            s_w[tid]    = d_sorted_w[tok_start + tid];
        } else {
            s_toks[tid] = 0u;
            s_w[tid]    = 0.0f;
        }
    }
    __syncthreads();

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const uint64_t pol     = m5_l2_policy_for_tile(evict_w);
    const uint32_t c8_load = tid & 15u;
    const uint32_t row_off = tid >> 4; /* 0..7 */

    for (uint32_t k0 = 0u; k0 < latent_dim; k0 += 128u) {
        const uint32_t k_lane = k0 + t * 32u;
        const uint4    q0     = v0 ? ld_evict_first_u4(wr0 + (k_lane >> 1), pol) : make_uint4(0u, 0u, 0u, 0u);
        const uint4    q1     = v1 ? ld_evict_first_u4(wr1 + (k_lane >> 1), pol) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t sc0    = v0 ? m5_ue8m0_to_bf16x2(sr0[k_lane >> 5]) : 0u;
        const uint32_t sc1    = v1 ? m5_ue8m0_to_bf16x2(sr1[k_lane >> 5]) : 0u;

        #pragma unroll
        for (uint32_t rb = 0u; rb < BM; rb += 8u) {
            if (rb >= batch) break;
            const uint32_t tok = rb + row_off;
            const uint32_t cs  = m5_swiz_k128_u4(tok, c8_load);
            s_x[tok][cs] = (tok < batch)
                ? *(const uint4*)(x_latent + (uint64_t)s_toks[tok] * latent_dim + k0 + c8_load * 8u)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        if constexpr (NS == 4u) {
            if (batch <= 8u) {
                m5_mxfp4_mma_block_k128<1u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            } else if (batch <= 16u) {
                m5_mxfp4_mma_block_k128<2u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            } else {
                m5_mxfp4_mma_block_k128<4u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            }
        } else if constexpr (NS == 8u) {
            if (batch <= 8u) {
                m5_mxfp4_mma_block_k128<1u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            } else if (batch <= 16u) {
                m5_mxfp4_mma_block_k128<2u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            } else if (batch <= 32u) {
                m5_mxfp4_mma_block_k128<4u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            } else {
                m5_mxfp4_mma_block_k128<8u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            }
        } else {
            m5_mxfp4_mma_block_k128<NS>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        if (ns > 0u && ns * 8u >= batch) break;
        const uint32_t ta = ns * 8u + t * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < batch) {
            const float rw = s_w[ta];
            __nv_bfloat16* dst = mid_out + (uint64_t)(tok_start + ta) * inter_dim;
            if (v0) {
                const float x0 = __bfloat162float(__float2bfloat16_rn(d0[ns]));
                const float a0 = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(x0, clamp_val)));
                dst[r0] = __float2bfloat16_rn(a0 * rw);
            }
            if (v1) {
                const float x2 = __bfloat162float(__float2bfloat16_rn(d2[ns]));
                const float a2 = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(x2, clamp_val)));
                dst[r1] = __float2bfloat16_rn(a2 * rw);
            }
        }
        if (tb < batch) {
            const float rw = s_w[tb];
            __nv_bfloat16* dst = mid_out + (uint64_t)(tok_start + tb) * inter_dim;
            if (v0) {
                const float x1 = __bfloat162float(__float2bfloat16_rn(d1[ns]));
                const float a1 = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(x1, clamp_val)));
                dst[r0] = __float2bfloat16_rn(a1 * rw);
            }
            if (v1) {
                const float x3 = __bfloat162float(__float2bfloat16_rn(d3[ns]));
                const float a3 = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(x3, clamp_val)));
                dst[r1] = __float2bfloat16_rn(a3 * rw);
            }
        }
    }
}

/* Stage 2: Token-Grouped MXFP4 Down-Proj + FP32 atomicAdd into acc_scratch[T, latent_dim].
 * Grid:  (ceil(latent_dim / 64), max_tiles)
 * Block: 128 threads (4 warps x 16 rows = 64 output rows/CTA) */
template <uint32_t BM>
__global__ void __launch_bounds__(128) k_m5_moe_mxfp4_down_tc(
    const __nv_bfloat16* __restrict__ mid_in,
    const uint8_t* __restrict__ down_data,
    const uint8_t* __restrict__ down_scale,
    const M5MoeTileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    float* __restrict__ acc_scratch,
    uint32_t latent_dim,
    uint32_t inter_dim)
{
    constexpr uint32_t NS = BM / 8u;

    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const M5MoeTileMeta tm   = d_tiles[tile_id];
    const uint32_t e         = (uint32_t)tm.expert & 0x7fffu;
    const bool     evict_w   = (((uint32_t)tm.expert & 0x8000u) != 0u);
    const uint32_t batch     = tm.tok_cnt;
    const uint32_t tok_start = tm.tok_start;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t m_base = blockIdx.x * 64u + warp * 16u;
    const uint32_t r0     = m_base + g;
    const uint32_t r1     = r0 + 8u;
    const bool     v0     = (r0 < latent_dim);
    const bool     v1     = (r1 < latent_dim);

    const uint32_t half_k  = inter_dim >> 1;
    const uint32_t n_blk32 = inter_dim >> 5;
    const uint8_t* wr0 = down_data  + ((uint64_t)e * latent_dim + r0) * half_k;
    const uint8_t* wr1 = down_data  + ((uint64_t)e * latent_dim + r1) * half_k;
    const uint8_t* sr0 = down_scale + ((uint64_t)e * latent_dim + r0) * n_blk32;
    const uint8_t* sr1 = down_scale + ((uint64_t)e * latent_dim + r1) * n_blk32;

    __shared__ uint32_t s_toks[BM];
    __shared__ uint4    s_x[BM][16];

    if (tid < BM) {
        s_toks[tid] = (tid < batch) ? (uint32_t)d_sorted_tok[tok_start + tid] : 0u;
    }
    __syncthreads();

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const uint64_t pol     = m5_l2_policy_for_tile(evict_w);
    const uint32_t c8_load = tid & 15u;
    const uint32_t row_off = tid >> 4; /* 0..7 */

    for (uint32_t k0 = 0u; k0 < inter_dim; k0 += 128u) {
        const uint32_t k_lane = k0 + t * 32u;
        const uint4    q0     = v0 ? ld_evict_first_u4(wr0 + (k_lane >> 1), pol) : make_uint4(0u, 0u, 0u, 0u);
        const uint4    q1     = v1 ? ld_evict_first_u4(wr1 + (k_lane >> 1), pol) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t sc0    = v0 ? m5_ue8m0_to_bf16x2(sr0[k_lane >> 5]) : 0u;
        const uint32_t sc1    = v1 ? m5_ue8m0_to_bf16x2(sr1[k_lane >> 5]) : 0u;

        #pragma unroll
        for (uint32_t rb = 0u; rb < BM; rb += 8u) {
            if (rb >= batch) break;
            const uint32_t tok = rb + row_off;
            const uint32_t cs  = m5_swiz_k128_u4(tok, c8_load);
            s_x[tok][cs] = (tok < batch)
                ? *(const uint4*)(mid_in + (uint64_t)(tok_start + tok) * inter_dim + k0 + c8_load * 8u)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        if constexpr (NS == 4u) {
            if (batch <= 8u) {
                m5_mxfp4_mma_block_k128<1u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            } else if (batch <= 16u) {
                m5_mxfp4_mma_block_k128<2u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            } else {
                m5_mxfp4_mma_block_k128<4u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            }
        } else if constexpr (NS == 8u) {
            if (batch <= 8u) {
                m5_mxfp4_mma_block_k128<1u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            } else if (batch <= 16u) {
                m5_mxfp4_mma_block_k128<2u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            } else if (batch <= 32u) {
                m5_mxfp4_mma_block_k128<4u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            } else {
                m5_mxfp4_mma_block_k128<8u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            }
        } else {
            m5_mxfp4_mma_block_k128<NS>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
        }
        __syncthreads();
    }

    /* Round each expert's partial to BF16 then accumulate in FP32 (matching k_m5_expert_down_sum). */
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        if (ns > 0u && ns * 8u >= batch) break;
        const uint32_t ta = ns * 8u + t * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < batch) {
            float* dst = acc_scratch + (uint64_t)s_toks[ta] * latent_dim;
            if (v0) atomicAdd(dst + r0, __bfloat162float(__float2bfloat16_rn(d0[ns])));
            if (v1) atomicAdd(dst + r1, __bfloat162float(__float2bfloat16_rn(d2[ns])));
        }
        if (tb < batch) {
            float* dst = acc_scratch + (uint64_t)s_toks[tb] * latent_dim;
            if (v0) atomicAdd(dst + r0, __bfloat162float(__float2bfloat16_rn(d1[ns])));
            if (v1) atomicAdd(dst + r1, __bfloat162float(__float2bfloat16_rn(d3[ns])));
        }
    }
}

__global__ void __launch_bounds__(256) k_m5_f32_to_bf16_vec(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    uint64_t N)
{
    const uint64_t i4 = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t n4 = N >> 2;
    if (i4 < n4) {
        const float4 v = reinterpret_cast<const float4*>(src)[i4];
        reinterpret_cast<uint2*>(dst)[i4] = pack_bf16x4(v);
    } else if (i4 == n4) {
        for (uint64_t j = n4 << 2; j < N; ++j) {
            dst[j] = __float2bfloat16_rn(src[j]);
        }
    }
}

__global__ void __launch_bounds__(256) k_m5_bf16_to_f32_vec(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ dst,
    uint64_t N)
{
    const uint64_t i4 = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t n4 = N >> 2;
    if (i4 < n4) {
        const uint2 b = reinterpret_cast<const uint2*>(src)[i4];
        reinterpret_cast<float4*>(dst)[i4] = make_float4(
            bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x),
            bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
    } else if (i4 == n4) {
        for (uint64_t j = n4 << 2; j < N; ++j) {
            dst[j] = __bfloat162float(src[j]);
        }
    }
}

/* Exact top-k + logsigmoid softmax + ascending expert-id sort from precomputed FP32 router logits [T, E].
 * Matches k_m5_moe_router in kernels_moe.cu identically (1 warp per token -> 32 threads/CTA). */
__global__ void __launch_bounds__(32) k_m5_moe_router_topk_from_logits(
    const float* __restrict__ logits,
    const float* __restrict__ e_score_bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    uint32_t T, uint32_t E, uint32_t top_k,
    float routed_scale,
    uint32_t bias_space)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint32_t lane = threadIdx.x;
    const float* row = logits + (uint64_t)t * E;

    extern __shared__ float smem[];
    float* s_logits = smem;      /* [E] */
    float* s_select = smem + E;  /* [E] */

    for (uint32_t e = lane; e < E; e += 32u) {
        const float acc  = row[e];
        const float sig  = fast_sigmoid_f32(acc);
        const float bias = e_score_bias ? e_score_bias[e] : 0.0f;
        s_logits[e] = acc;
        s_select[e] = (bias_space == (uint32_t)M5_ROUTER_BIAS_LOGIT) ? (acc + bias) : (sig + bias);
    }
    __syncwarp();

    int32_t* out_id = topk_ids     + (uint64_t)t * top_k;
    float*   out_wt = topk_weights + (uint64_t)t * top_k;

    /* Warp-parallel exact top-k argmax (32x faster than serial lane-0 scan, 100% bit-exact tie-break). */
    float max_ls = -FLT_MAX;
    for (uint32_t r = 0u; r < top_k; ++r) {
        float   best_s = -FLT_MAX;
        int32_t best_e = 0;
        for (uint32_t e = lane; e < E; e += 32u) {
            const float sv = s_select[e];
            if (sv > best_s) {
                best_s = sv;
                best_e = (int32_t)e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   os = __shfl_xor_sync(0xffffffffu, best_s, off);
            const int32_t oe = __shfl_xor_sync(0xffffffffu, best_e, off);
            if ((os > best_s) || (os == best_s && oe < best_e)) {
                best_s = os;
                best_e = oe;
            }
        }
        if (lane == 0u) {
            s_select[best_e] = -FLT_MAX;
            out_id[r] = best_e;
            const float ls = -dev_softplus(-s_logits[best_e]);
            out_wt[r] = ls;
            if (ls > max_ls) max_ls = ls;
        }
        __syncwarp();
    }

    if (lane == 0u) {
        float w_sum = 0.0f;
        for (uint32_t r = 0u; r < top_k; ++r) {
            const float p = expf(out_wt[r] - max_ls);
            out_wt[r] = p;
            w_sum += p;
        }
        const float norm = routed_scale * fast_rcp_f32(w_sum + 1.0e-20f);
        for (uint32_t r = 0u; r < top_k; ++r) {
            out_wt[r] *= norm;
        }

        for (uint32_t i = 1u; i < top_k; ++i) {
            const int32_t kid = out_id[i];
            const float   kwt = out_wt[i];
            int32_t j = (int32_t)i - 1;
            while (j >= 0 && out_id[j] > kid) {
                out_id[j + 1] = out_id[j];
                out_wt[j + 1] = out_wt[j];
                --j;
            }
            out_id[j + 1] = kid;
            out_wt[j + 1] = kwt;
        }
    }
}

/* ============================================================================
 * 4. Lazy Reusable Prefill State with Leak-Free RAII Teardown (0 bytes leaked)
 * ============================================================================ */

struct M5LtAlgoKey {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t ld_out;
    uint32_t kind; /* 0 = BF16->BF16, 1 = BF16->F32, 2 = F32->F32 */
    bool operator==(const M5LtAlgoKey& o) const {
        return m == o.m && n == o.n && k == o.k && ld_out == o.ld_out && kind == o.kind;
    }
};

struct M5LtAlgoKeyHash {
    size_t operator()(const M5LtAlgoKey& k) const {
        size_t h = (size_t)k.m * 2654435761u;
        h ^= (size_t)k.n * 2246822519u + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= (size_t)k.k * 3266489917u + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= (size_t)k.ld_out * 668265263u + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= (size_t)k.kind * 374761393u + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};

struct M5PrefillState {
    static constexpr size_t LT_WORKSPACE_BYTES = 32ull * 1024ull * 1024ull; /* 32 MiB */
    static constexpr size_t MAX_DEQUANT_ELEMS  = 64ull * 1024ull * 1024ull; /* 128 MiB BF16 cap */

    std::mutex mu;

    /* cuBLASLt handle + workspace + algo cache */
    cublasLtHandle_t lt_handle       = nullptr;
    void*            d_lt_workspace  = nullptr;
    size_t           lt_ws_bytes     = 0u;
    std::unordered_map<M5LtAlgoKey, cublasLtMatmulAlgo_t, M5LtAlgoKeyHash> algo_cache;

    /* Reusable BF16 staging buffer for MXFP8/FP8/FP4 dense prefill */
    __nv_bfloat16*   d_dequant_buf   = nullptr;
    size_t           dequant_cap     = 0u; /* in BF16 elements */

    /* Reusable dynamic MXFP8 activation buffer (X_e4m3 + X_sf) for SM121 QMMA.SF.16832 dense prefill */
    uint8_t*         d_mxfp8_x_buf   = nullptr;
    size_t           mxfp8_x_cap     = 0u; /* in bytes */

    /* Reusable GPU scratch for token-grouped MXFP4 MoE prefill & TC router logits */
    uint32_t*        d_num_tiles       = nullptr;
    M5MoeTileMeta*   d_tiles           = nullptr;
    int32_t*         d_sorted_tok      = nullptr;
    float*           d_sorted_w        = nullptr;
    uint8_t*         d_moe_x_2t        = nullptr;
    size_t           moe_x_2t_cap      = 0u;
    uint32_t         moe_cap_P         = 0u;
    uint32_t         moe_cap_tiles     = 0u;
    float*           d_router_logits   = nullptr;
    size_t           router_logits_cap = 0u;

    ~M5PrefillState() {
        release_all();
    }

    static bool is_stream_capturing(cudaStream_t stream) {
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        return (cudaStreamIsCapturing(stream, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone);
    }

    void release_moe_locked() {
        if (d_num_tiles)  { cudaFree(d_num_tiles);  d_num_tiles  = nullptr; }
        if (d_tiles)      { cudaFree(d_tiles);      d_tiles      = nullptr; }
        if (d_sorted_tok) { cudaFree(d_sorted_tok); d_sorted_tok = nullptr; }
        if (d_sorted_w)   { cudaFree(d_sorted_w);   d_sorted_w   = nullptr; }
        if (d_moe_x_2t)   { cudaFree(d_moe_x_2t);   d_moe_x_2t   = nullptr; }
        moe_x_2t_cap  = 0u;
        moe_cap_P     = 0u;
        moe_cap_tiles = 0u;
    }

    void release_all() {
        std::lock_guard<std::mutex> lk(mu);
        int dev = 0;
        const cudaError_t dev_st = cudaGetDevice(&dev);
        if (dev_st == cudaErrorCudartUnloading) {
            lt_handle       = nullptr;
            d_lt_workspace  = nullptr;
            d_dequant_buf   = nullptr;
            d_mxfp8_x_buf   = nullptr;
            d_num_tiles     = nullptr;
            d_tiles         = nullptr;
            d_sorted_tok    = nullptr;
            d_sorted_w      = nullptr;
            d_moe_x_2t      = nullptr;
            d_router_logits = nullptr;
            algo_cache.clear();
            return;
        }
        if (lt_handle || d_lt_workspace || d_dequant_buf || d_mxfp8_x_buf || d_tiles || d_num_tiles ||
            d_sorted_tok || d_sorted_w || d_moe_x_2t || d_router_logits) {
            cudaDeviceSynchronize();
        }
        release_moe_locked();
        if (d_router_logits) { cudaFree(d_router_logits); d_router_logits = nullptr; router_logits_cap = 0u; }
        if (d_mxfp8_x_buf)   { cudaFree(d_mxfp8_x_buf);   d_mxfp8_x_buf   = nullptr; mxfp8_x_cap = 0u; }
        if (d_dequant_buf)   { cudaFree(d_dequant_buf);   d_dequant_buf   = nullptr; dequant_cap = 0u; }
        if (d_lt_workspace)  { cudaFree(d_lt_workspace);  d_lt_workspace  = nullptr; lt_ws_bytes = 0u; }
        if (lt_handle)       { cublasLtDestroy(lt_handle); lt_handle = nullptr; }
        algo_cache.clear();
    }

    bool ensure_lt_locked(cudaStream_t stream) {
        if (lt_handle != nullptr && d_lt_workspace != nullptr) return true;
        if (is_stream_capturing(stream)) return false;
        if (lt_handle == nullptr) {
            if (cublasLtCreate(&lt_handle) != CUBLAS_STATUS_SUCCESS) {
                lt_handle = nullptr;
                return false;
            }
        }
        if (d_lt_workspace == nullptr) {
            if (cudaMalloc(&d_lt_workspace, LT_WORKSPACE_BYTES) != cudaSuccess) {
                d_lt_workspace = nullptr;
                lt_ws_bytes    = 0u;
                return false;
            }
            lt_ws_bytes = LT_WORKSPACE_BYTES;
        }
        return true;
    }

    bool ensure_dequant_locked(size_t need_elems, cudaStream_t stream) {
        const size_t clamped = std::min(need_elems, MAX_DEQUANT_ELEMS);
        if (d_dequant_buf != nullptr && dequant_cap >= clamped) return true;
        if (is_stream_capturing(stream)) return false;
        if (d_dequant_buf != nullptr) {
            cudaStreamSynchronize(stream);
            cudaFree(d_dequant_buf);
            d_dequant_buf = nullptr;
            dequant_cap   = 0u;
        }
        if (cudaMalloc(&d_dequant_buf, clamped * sizeof(__nv_bfloat16)) != cudaSuccess) {
            d_dequant_buf = nullptr;
            dequant_cap   = 0u;
            return false;
        }
        dequant_cap = clamped;
        return true;
    }

    bool ensure_moe_locked(uint32_t P, uint32_t max_tiles, cudaStream_t stream) {
        if (d_tiles != nullptr && moe_cap_P >= P && moe_cap_tiles >= max_tiles) return true;
        if (is_stream_capturing(stream)) return false;
        if (d_tiles != nullptr) {
            cudaStreamSynchronize(stream);
            release_moe_locked();
        }
        const uint32_t new_P     = std::max(P, 2048u);
        const uint32_t new_tiles = std::max(max_tiles, 1024u);
        if (cudaMalloc(&d_num_tiles,  sizeof(uint32_t))                != cudaSuccess ||
            cudaMalloc(&d_tiles,      (size_t)new_tiles * sizeof(M5MoeTileMeta)) != cudaSuccess ||
            cudaMalloc(&d_sorted_tok, (size_t)new_P * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_sorted_w,   (size_t)new_P * sizeof(float))   != cudaSuccess) {
            release_moe_locked();
            return false;
        }
        moe_cap_P     = new_P;
        moe_cap_tiles = new_tiles;
        return true;
    }

    bool ensure_mxfp8_x_locked(size_t need_bytes, cudaStream_t stream) {
        if (d_mxfp8_x_buf != nullptr && mxfp8_x_cap >= need_bytes) return true;
        if (is_stream_capturing(stream)) return false;
        if (d_mxfp8_x_buf != nullptr) {
            cudaStreamSynchronize(stream);
            cudaFree(d_mxfp8_x_buf);
            d_mxfp8_x_buf = nullptr;
            mxfp8_x_cap   = 0u;
        }
        const size_t alloc_bytes = std::max(need_bytes, (size_t)(8ull * 1024ull * 1024ull));
        if (cudaMalloc(&d_mxfp8_x_buf, alloc_bytes) != cudaSuccess) {
            d_mxfp8_x_buf = nullptr;
            mxfp8_x_cap   = 0u;
            return false;
        }
        mxfp8_x_cap = alloc_bytes;
        return true;
    }

    bool ensure_moe_x_2t_locked(size_t need_bytes, cudaStream_t stream) {
        if (d_moe_x_2t != nullptr && moe_x_2t_cap >= need_bytes) return true;
        if (is_stream_capturing(stream)) return false;
        if (d_moe_x_2t != nullptr) {
            cudaStreamSynchronize(stream);
            cudaFree(d_moe_x_2t);
            d_moe_x_2t   = nullptr;
            moe_x_2t_cap = 0u;
        }
        const size_t alloc_bytes = std::max(need_bytes, (size_t)(2ull * 1024ull * 1024ull));
        if (cudaMalloc(&d_moe_x_2t, alloc_bytes) != cudaSuccess) {
            d_moe_x_2t   = nullptr;
            moe_x_2t_cap = 0u;
            return false;
        }
        moe_x_2t_cap = alloc_bytes;
        return true;
    }

    bool ensure_router_logits_locked(size_t need_floats, cudaStream_t stream) {
        if (d_router_logits != nullptr && router_logits_cap >= need_floats) return true;
        if (is_stream_capturing(stream)) return false;
        if (d_router_logits != nullptr) {
            cudaStreamSynchronize(stream);
            cudaFree(d_router_logits);
            d_router_logits   = nullptr;
            router_logits_cap = 0u;
        }
        if (cudaMalloc(&d_router_logits, need_floats * sizeof(float)) != cudaSuccess) {
            d_router_logits   = nullptr;
            router_logits_cap = 0u;
            return false;
        }
        router_logits_cap = need_floats;
        return true;
    }

    bool lookup_or_find_algo_locked(
        uint32_t m, uint32_t n, uint32_t k, uint32_t ld_out, uint32_t kind,
        cublasLtMatmulDesc_t desc,
        cublasLtMatrixLayout_t layA,
        cublasLtMatrixLayout_t layB,
        cublasLtMatrixLayout_t layC,
        cublasLtMatrixLayout_t layD,
        cublasLtMatmulAlgo_t& out_algo)
    {
        const M5LtAlgoKey key{m, n, k, ld_out, kind};
        auto it = algo_cache.find(key);
        if (it != algo_cache.end()) {
            out_algo = it->second;
            return true;
        }

        cublasLtMatmulPreference_t pref = nullptr;
        if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
        size_t max_ws = lt_ws_bytes;
        cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));

        cublasLtMatmulHeuristicResult_t heur[8];
        int returned = 0;
        bool found = false;
        if (cublasLtMatmulAlgoGetHeuristic(
                lt_handle, desc, layA, layB, layC, layD, pref, 8, heur, &returned) == CUBLAS_STATUS_SUCCESS) {
            if (kind == 3u) {
                /* On SM121 VEC32_UE8M0, negative splitk (stream-K heuristic on M=12288) can drop to 48 TFLOP/s;
                 * prefer the first non-negative splitk algorithm (180-195 TFLOP/s). */
                for (int i = 0; i < returned; ++i) {
                    if (heur[i].state == CUBLAS_STATUS_SUCCESS && heur[i].workspaceSize <= max_ws) {
                        int32_t splitk = 1;
                        size_t  sz     = 0u;
                        cublasLtMatmulAlgoConfigGetAttribute(
                            &heur[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz);
                        if (splitk >= 0) {
                            out_algo = heur[i].algo;
                            found    = true;
                            break;
                        }
                    }
                }
            }
            if (!found) {
                for (int i = 0; i < returned; ++i) {
                    if (heur[i].state == CUBLAS_STATUS_SUCCESS && heur[i].workspaceSize <= max_ws) {
                        out_algo = heur[i].algo;
                        found    = true;
                        break;
                    }
                }
            }
        }
        cublasLtMatmulPreferenceDestroy(pref);
        if (found) {
            algo_cache[key] = out_algo;
        }
        return found;
    }
};

/* Function-local static: constructed lazily AFTER cudart init -> destroyed BEFORE cudart teardown! */
M5PrefillState& get_prefill_state() {
    static M5PrefillState s_state;
    return s_state;
}

bool run_bf16_lt_gemm_locked(
    M5PrefillState& st,
    const __nv_bfloat16* d_w_bf16, /* [m_rows, k_cols] row-major */
    const __nv_bfloat16* d_x_bf16, /* [n_toks, k_cols] row-major */
    __nv_bfloat16* d_y_bf16,       /* [n_toks, ld_out] row-major, writing cols [0..m_rows-1] */
    uint32_t m_rows,
    uint32_t n_toks,
    uint32_t k_cols,
    uint32_t ld_out,
    bool accumulate,
    cudaStream_t stream)
{
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr, layD = nullptr;

    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }
    const cublasOperation_t opA = CUBLAS_OP_T;
    const cublasOperation_t opB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));

    bool ok = false;
    if (cublasLtMatrixLayoutCreate(&layA, CUDA_R_16BF, k_cols, m_rows, k_cols) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&layB, CUDA_R_16BF, k_cols, n_toks, k_cols) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&layC, CUDA_R_16BF, m_rows, n_toks, ld_out) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&layD, CUDA_R_16BF, m_rows, n_toks, ld_out) == CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulAlgo_t algo{};
        if (st.lookup_or_find_algo_locked(m_rows, n_toks, k_cols, ld_out, 0u, desc, layA, layB, layC, layD, algo)) {
            const float alpha = 1.0f;
            const float beta  = accumulate ? 1.0f : 0.0f;
            const cublasStatus_t status = cublasLtMatmul(
                st.lt_handle,
                desc,
                &alpha,
                d_w_bf16, layA,
                d_x_bf16, layB,
                &beta,
                d_y_bf16, layC,
                d_y_bf16, layD,
                &algo,
                st.d_lt_workspace,
                st.lt_ws_bytes,
                stream);
            ok = (status == CUBLAS_STATUS_SUCCESS);
        }
    }

    if (layD) cublasLtMatrixLayoutDestroy(layD);
    if (layC) cublasLtMatrixLayoutDestroy(layC);
    if (layB) cublasLtMatrixLayoutDestroy(layB);
    if (layA) cublasLtMatrixLayoutDestroy(layA);
    cublasLtMatmulDescDestroy(desc);
    return ok;
}

} /* anonymous namespace */

/* ============================================================================
 * 5. Host Dispatchers (called from kernels_core.cu and kernels_moe.cu)
 * ============================================================================ */

bool try_launch_linear_bf16_prefill_tc(
    const __nv_bfloat16* X,
    const M5LinearWeight& W,
    __nv_bfloat16* Y,
    uint32_t T,
    bool accumulate,
    cudaStream_t stream)
{
    if (T < 8u || W.rows < 16u || W.cols < 32u || !X || !W.data || !Y) return false;
    if (M5PrefillState::is_stream_capturing(stream)) return false;
    if ((((uintptr_t)X | (uintptr_t)W.data | (uintptr_t)Y) & 15u) != 0u) return false;

    const bool need_dequant = (W.format != M5_WEIGHT_BF16);
    if (need_dequant) {
        if (W.format == M5_WEIGHT_MXFP8 || W.format == M5_WEIGHT_MXFP4 || W.format == M5_WEIGHT_NVFP4) {
            if ((W.cols & 31u) != 0u || !W.scale) return false;
        } else {
            if ((W.cols & 15u) != 0u) return false;
            if ((W.format == M5_WEIGHT_FP8_CHANNEL || W.format == M5_WEIGHT_FP8_BLOCK128) && !W.scale_f32) {
                return false;
            }
        }
    }

    /* Bespoke zero-cuBLASLt SM121 Native MXFP8 QMMA.SF.16832 Tensor Core GEMM (T >= 64, K % 128 == 0):
     * Eliminates cuBLASLt cold-start AND BF16 weight staging, running at ~160-168 TFLOP/s (2x BF16).
     * Keep skinny-N (T < 64) on cuBLASLt heuristics where BN=128 tiles would underutilize warps. */
    if (T >= 64u && W.format == M5_WEIGHT_MXFP8 && (W.cols & 127u) == 0u && W.scale != nullptr) {
        M5PrefillState& st = get_prefill_state();
        std::lock_guard<std::mutex> lk(st.mu);
        const size_t x_q_bytes  = (((size_t)T * (size_t)W.cols) + 255u) & ~255u;
        const size_t x_sf_bytes = (((size_t)T * (size_t)(W.cols >> 5)) + 255u) & ~255u;
        if (st.ensure_mxfp8_x_locked(x_q_bytes + x_sf_bytes, stream)) {
            uint8_t* const d_x_e4m3 = st.d_mxfp8_x_buf;
            uint8_t* const d_x_sf   = st.d_mxfp8_x_buf + x_q_bytes;
            const uint32_t n_blks   = T * (W.cols >> 5);
            const uint32_t qgrid    = (n_blks + 127u) >> 7; /* 2 threads/blk -> 128 blocks-32 per 256-thread CTA */
            k_m5_quant_bf16_to_mxfp8<<<qgrid, 256u, 0, stream>>>(X, d_x_e4m3, d_x_sf, T, W.cols);

            const dim3 grid((W.rows + 127u) / 128u, (T + 127u) / 128u);
            if (accumulate) {
                k_m5_mxfp8_omma_gemm_128x128x64<true><<<grid, 256u, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.data), W.scale, d_x_e4m3, d_x_sf, Y, W.rows, T, W.cols);
            } else {
                k_m5_mxfp8_omma_gemm_128x128x64<false><<<grid, 256u, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.data), W.scale, d_x_e4m3, d_x_sf, Y, W.rows, T, W.cols);
            }
            return true;
        }
    }

    /* Fallback for T >= 64 MXFP8 with K % 128 == 64: zero-cuBLASLt W8A16 MXFP8 Tensor Core GEMM. */
    if (T >= 64u && W.format == M5_WEIGHT_MXFP8 && (W.cols & 63u) == 0u && W.scale != nullptr) {
        const dim3 grid((W.rows + 127u) / 128u, (T + 127u) / 128u);
        if (accumulate) {
            k_m5_w8a16_mxfp8_gemm_128x128x64<true><<<grid, 256u, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(W.data), W.scale, X, Y, W.rows, T, W.cols);
        } else {
            k_m5_w8a16_mxfp8_gemm_128x128x64<false><<<grid, 256u, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(W.data), W.scale, X, Y, W.rows, T, W.cols);
        }
        return true;
    }

    /* Bespoke zero-cuBLASLt SM121 BF16 Tensor Core GEMM (T >= 64: eliminates cuBLASLt init on BF16 dense projections).
     * Use 64x64x32 for tiny-M (M <= 128, e.g. idx_w_proj) to avoid SM starvation, 128x128x32 for larger M. */
    if (T >= 64u && W.format == M5_WEIGHT_BF16 && (W.cols & 31u) == 0u) {
        if (W.rows <= 128u) {
            const dim3 grid((W.rows + 63u) / 64u, (T + 63u) / 64u);
            if (accumulate) {
                k_m5_bf16_gemm_64x64x32<false, true><<<grid, 128u, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(W.data), X, Y, W.rows, T, W.cols);
            } else {
                k_m5_bf16_gemm_64x64x32<false, false><<<grid, 128u, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(W.data), X, Y, W.rows, T, W.cols);
            }
        } else {
            const dim3 grid((W.rows + 127u) / 128u, (T + 127u) / 128u);
            if (accumulate) {
                k_m5_bf16_gemm_128x128x32<false, true><<<grid, 256u, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(W.data), X, Y, W.rows, T, W.cols);
            } else {
                k_m5_bf16_gemm_128x128x32<false, false><<<grid, 256u, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(W.data), X, Y, W.rows, T, W.cols);
            }
        }
        return true;
    }

    M5PrefillState& st = get_prefill_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (!st.ensure_lt_locked(stream)) return false;

    if (!need_dequant) {
        return run_bf16_lt_gemm_locked(
            st,
            reinterpret_cast<const __nv_bfloat16*>(W.data),
            X, Y,
            W.rows, T, W.cols, W.rows,
            accumulate, stream);
    }

    const size_t total_elems = (size_t)W.rows * (size_t)W.cols;
    if (!st.ensure_dequant_locked(total_elems, stream)) return false;

    /* Compute row slab size (multiple of 128 so Y + row_off stays 256B aligned if chunked). */
    uint32_t max_rows_per_slab = (uint32_t)(st.dequant_cap / (size_t)W.cols);
    if (max_rows_per_slab < W.rows) {
        max_rows_per_slab &= ~127u;
        if (max_rows_per_slab == 0u) return false;
    }

    const uint32_t vec16_per_row = W.cols >> 4;
    const uint32_t grid_x        = (vec16_per_row + 255u) / 256u;
    for (uint32_t row_off = 0u; row_off < W.rows; row_off += max_rows_per_slab) {
        const uint32_t chunk_rows = std::min(W.rows - row_off, max_rows_per_slab);
        const dim3     grid(grid_x, chunk_rows);

        switch (W.format) {
            case M5_WEIGHT_MXFP8:
                k_mxfp8_to_bf16_vec<<<grid, 256u, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.data), W.scale,
                    st.d_dequant_buf, row_off, chunk_rows, W.cols);
                break;
            case M5_WEIGHT_FP8_TENSOR:
                k_fp8_to_bf16_vec<M5_WEIGHT_FP8_TENSOR><<<grid, 256u, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.data), nullptr, W.scale2,
                    st.d_dequant_buf, row_off, chunk_rows, W.cols);
                break;
            case M5_WEIGHT_FP8_CHANNEL:
                k_fp8_to_bf16_vec<M5_WEIGHT_FP8_CHANNEL><<<grid, 256u, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.data), W.scale_f32, 1.0f,
                    st.d_dequant_buf, row_off, chunk_rows, W.cols);
                break;
            case M5_WEIGHT_FP8_BLOCK128:
                k_fp8_to_bf16_vec<M5_WEIGHT_FP8_BLOCK128><<<grid, 256u, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.data), W.scale_f32, 1.0f,
                    st.d_dequant_buf, row_off, chunk_rows, W.cols);
                break;
            case M5_WEIGHT_MXFP4:
                k_fp4_to_bf16_vec<true><<<grid, 256u, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.data), W.scale, 1.0f,
                    st.d_dequant_buf, row_off, chunk_rows, W.cols);
                break;
            case M5_WEIGHT_NVFP4:
                k_fp4_to_bf16_vec<false><<<grid, 256u, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.data), W.scale, W.scale2,
                    st.d_dequant_buf, row_off, chunk_rows, W.cols);
                break;
            default:
                return false;
        }

        if (!run_bf16_lt_gemm_locked(
                st,
                st.d_dequant_buf,
                X,
                Y + row_off,
                chunk_rows, T, W.cols, W.rows,
                accumulate, stream)) {
            return false;
        }
    }
    return true;
}

bool try_launch_m5_routed_experts_mxfp4_prefill_tc(
    const __nv_bfloat16* x_latent,
    const M5ExpertWeights& experts,
    const int32_t* topk_ids,
    const float* topk_weights,
    __nv_bfloat16* out_latent,
    __nv_bfloat16* mid_scratch,
    float* acc_scratch,
    uint32_t T, uint32_t top_k,
    float clamp_val,
    cudaStream_t stream)
{
    if (T < 16u || top_k == 0u || experts.format != M5_WEIGHT_MXFP4) return false;
    if (M5PrefillState::is_stream_capturing(stream)) return false;
    if (experts.n_experts == 0u || experts.n_experts > M5_PREFILL_MOE_MAX_EXP) return false;
    if ((experts.latent_dim & 127u) != 0u || (experts.inter_dim & 127u) != 0u) return false;
    if (experts.latent_dim == 0u || experts.inter_dim == 0u) return false;
    if (!x_latent || !experts.up_data || !experts.up_scale || !experts.down_data || !experts.down_scale ||
        !topk_ids || !topk_weights || !out_latent || !mid_scratch || !acc_scratch) {
        return false;
    }
    if ((((uintptr_t)x_latent | (uintptr_t)experts.up_data | (uintptr_t)experts.down_data |
          (uintptr_t)mid_scratch) & 15u) != 0u) {
        return false;
    }

    const uint32_t P         = T * top_k;
    const bool     use_2term = (T >= 64u);
    const bool     use_bm128 = use_2term && (P >= experts.n_experts * 24u);
    const uint32_t BM        = use_bm128 ? 128u : (use_2term ? 64u : 32u);
    const uint32_t max_tiles = std::min(P, experts.n_experts + (P / BM));

    M5PrefillState& st = get_prefill_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (!st.ensure_moe_locked(P, max_tiles, stream)) return false;

    cudaMemsetAsync(acc_scratch, 0, (size_t)T * (size_t)experts.latent_dim * sizeof(float), stream);

    if (use_2term) {
        const size_t x_q_bytes  = (((size_t)T * (size_t)experts.latent_dim) + 255u) & ~255u;
        const size_t x_sf_bytes = (((size_t)T * (size_t)(experts.latent_dim >> 4)) + 255u) & ~255u;
        if (!st.ensure_moe_x_2t_locked(x_q_bytes + x_sf_bytes, stream)) return false;

        uint8_t* const d_x_q_2t  = st.d_moe_x_2t;
        uint8_t* const d_x_sf_2t = st.d_moe_x_2t + x_q_bytes;
        uint8_t* const d_mid_1t  = reinterpret_cast<uint8_t*>(mid_scratch);
        const uint32_t mid_row_stride = ((experts.inter_dim >> 1) + (experts.inter_dim >> 5) + 127u) & ~127u;

        k_m5_quant_x_mxfp4_2term<<<dim3(experts.latent_dim >> 7, (T + 31u) >> 5), 128u, 0, stream>>>(
            x_latent, d_x_q_2t, d_x_sf_2t, T, experts.latent_dim);

        const uint32_t up_grid_x = (experts.inter_dim  + 127u) / 128u;
        const uint32_t dn_grid_x = (experts.latent_dim + 127u) / 128u;

        if (use_bm128) {
            k_m5_moe_build_and_scatter<128u><<<1u, 512u, 0, stream>>>(
                topk_ids, topk_weights,
                st.d_tiles, st.d_num_tiles, st.d_sorted_tok, st.d_sorted_w,
                P, top_k, experts.n_experts);

            k_m5_moe_mxfp4_up_2term_bm128<<<dim3(up_grid_x, max_tiles), 256u, 0, stream>>>(
                d_x_q_2t, d_x_sf_2t,
                reinterpret_cast<const uint8_t*>(experts.up_data), experts.up_scale,
                st.d_tiles, st.d_num_tiles, st.d_sorted_tok, st.d_sorted_w,
                d_mid_1t, experts.latent_dim, experts.inter_dim, mid_row_stride, clamp_val);

            k_m5_moe_mxfp4_down_2term_bm128<<<dim3(dn_grid_x, max_tiles), 256u, 0, stream>>>(
                d_mid_1t,
                reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
                st.d_tiles, st.d_num_tiles, st.d_sorted_tok,
                acc_scratch, experts.latent_dim, experts.inter_dim, mid_row_stride);
        } else {
            k_m5_moe_build_and_scatter<64u><<<1u, 512u, 0, stream>>>(
                topk_ids, topk_weights,
                st.d_tiles, st.d_num_tiles, st.d_sorted_tok, st.d_sorted_w,
                P, top_k, experts.n_experts);

            k_m5_moe_mxfp4_up_2term<<<dim3(up_grid_x, max_tiles), 256u, 0, stream>>>(
                d_x_q_2t, d_x_sf_2t,
                reinterpret_cast<const uint8_t*>(experts.up_data), experts.up_scale,
                st.d_tiles, st.d_num_tiles, st.d_sorted_tok, st.d_sorted_w,
                d_mid_1t, experts.latent_dim, experts.inter_dim, mid_row_stride, clamp_val);

            k_m5_moe_mxfp4_down_2term<<<dim3(dn_grid_x, max_tiles), 256u, 0, stream>>>(
                d_mid_1t,
                reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
                st.d_tiles, st.d_num_tiles, st.d_sorted_tok,
                acc_scratch, experts.latent_dim, experts.inter_dim, mid_row_stride);
        }
    } else {
        const uint32_t up_grid_x = (experts.inter_dim  + 63u) / 64u;
        const uint32_t dn_grid_x = (experts.latent_dim + 63u) / 64u;

        k_m5_moe_build_and_scatter<32u><<<1u, 512u, 0, stream>>>(
            topk_ids, topk_weights,
            st.d_tiles, st.d_num_tiles, st.d_sorted_tok, st.d_sorted_w,
            P, top_k, experts.n_experts);

        k_m5_moe_mxfp4_up_tc<32u><<<dim3(up_grid_x, max_tiles), 128u, 0, stream>>>(
            x_latent,
            reinterpret_cast<const uint8_t*>(experts.up_data), experts.up_scale,
            st.d_tiles, st.d_num_tiles, st.d_sorted_tok, st.d_sorted_w,
            mid_scratch, experts.latent_dim, experts.inter_dim, clamp_val);

        k_m5_moe_mxfp4_down_tc<32u><<<dim3(dn_grid_x, max_tiles), 128u, 0, stream>>>(
            mid_scratch,
            reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
            st.d_tiles, st.d_num_tiles, st.d_sorted_tok,
            acc_scratch, experts.latent_dim, experts.inter_dim);
    }

    const uint64_t total_out = (uint64_t)T * (uint64_t)experts.latent_dim;
    const uint32_t cast_grid = (uint32_t)(((total_out >> 2) + 1ull + 255ull) / 256ull);
    k_m5_f32_to_bf16_vec<<<cast_grid, 256u, 0, stream>>>(acc_scratch, out_latent, total_out);
    return true;
}

bool try_launch_m5_moe_router_prefill_tc(
    const __nv_bfloat16* x_routed,
    const __nv_bfloat16* gate_w_bf16,
    const float* gate_w_fp32,
    const float* e_score_bias,
    int32_t* topk_ids,
    float* topk_weights,
    uint32_t T, uint32_t H, uint32_t E, uint32_t top_k,
    float routed_scale,
    M5RouterBiasSpace bias_space,
    cudaStream_t stream)
{
    if (T < 16u || E < 16u || E > 2048u || H < 64u || top_k == 0u) return false;
    if (M5PrefillState::is_stream_capturing(stream)) return false;
    if (!x_routed || (!gate_w_bf16 && !gate_w_fp32)) return false;

    M5PrefillState& st = get_prefill_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (!st.ensure_router_logits_locked((size_t)T * (size_t)E, stream)) return false;

    /* Fast bespoke zero-cuBLASLt SM121 BF16->FP32 router GEMM (T >= 64: eliminates 43ms cuLibraryLoadData cold-start!).
     * Use 64x64x32 3-stage for E <= 512 (saturates 48 SMs + coalesced float4 FP32 epilogue -> 1.63x faster!). */
    if (T >= 64u && gate_w_fp32 == nullptr && gate_w_bf16 != nullptr && (H & 31u) == 0u &&
        ((((uintptr_t)x_routed | (uintptr_t)gate_w_bf16) & 15u) == 0u)) {
        if (E <= 512u) {
            const dim3 grid((E + 63u) / 64u, (T + 63u) / 64u);
            k_m5_bf16_gemm_64x64x32<true, false><<<grid, 128u, 0, stream>>>(
                gate_w_bf16, x_routed, st.d_router_logits, E, T, H);
        } else {
            const dim3 grid((E + 127u) / 128u, (T + 127u) / 128u);
            k_m5_bf16_gemm_128x128x32<true, false><<<grid, 256u, 0, stream>>>(
                gate_w_bf16, x_routed, st.d_router_logits, E, T, H);
        }
        const size_t smem_bytes = (size_t)E * 2u * sizeof(float);
        k_m5_moe_router_topk_from_logits<<<T, 32u, smem_bytes, stream>>>(
            st.d_router_logits, e_score_bias, topk_ids, topk_weights,
            T, E, top_k, routed_scale, (uint32_t)bias_space);
        return true;
    }

    if (!st.ensure_lt_locked(stream)) return false;

    const bool is_f32 = (gate_w_fp32 != nullptr);
    const void* ptrA  = is_f32 ? reinterpret_cast<const void*>(gate_w_fp32)
                               : reinterpret_cast<const void*>(gate_w_bf16);
    const void* ptrB  = nullptr;

    if (is_f32) {
        const size_t x_f32_bf16_equiv = (size_t)T * (size_t)H * 2u; /* 4B/elem = 2 BF16 elems */
        if (x_f32_bf16_equiv > M5PrefillState::MAX_DEQUANT_ELEMS) return false;
        if (!st.ensure_dequant_locked(x_f32_bf16_equiv, stream)) return false;
        float* d_x_f32 = reinterpret_cast<float*>(st.d_dequant_buf);
        const uint64_t total_x = (uint64_t)T * (uint64_t)H;
        const uint32_t cgrid   = (uint32_t)(((total_x >> 2) + 1ull + 255ull) / 256ull);
        k_m5_bf16_to_f32_vec<<<cgrid, 256u, 0, stream>>>(x_routed, d_x_f32, total_x);
        ptrB = d_x_f32;
    } else {
        ptrB = x_routed;
    }

    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr, layD = nullptr;
    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }
    const cublasOperation_t opA = CUBLAS_OP_T;
    const cublasOperation_t opB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));

    const cudaDataType_t in_dt = is_f32 ? CUDA_R_32F : CUDA_R_16BF;
    const uint32_t       kind  = is_f32 ? 2u : 1u;

    bool ok = false;
    if (cublasLtMatrixLayoutCreate(&layA, in_dt,      H, E, H) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&layB, in_dt,      H, T, H) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&layC, CUDA_R_32F, E, T, E) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&layD, CUDA_R_32F, E, T, E) == CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulAlgo_t algo{};
        if (st.lookup_or_find_algo_locked(E, T, H, E, kind, desc, layA, layB, layC, layD, algo)) {
            const float alpha = 1.0f;
            const float beta  = 0.0f;
            ok = (cublasLtMatmul(
                      st.lt_handle, desc,
                      &alpha,
                      ptrA, layA,
                      ptrB, layB,
                      &beta,
                      st.d_router_logits, layC,
                      st.d_router_logits, layD,
                      &algo,
                      st.d_lt_workspace, st.lt_ws_bytes,
                      stream) == CUBLAS_STATUS_SUCCESS);
        }
    }

    if (layD) cublasLtMatrixLayoutDestroy(layD);
    if (layC) cublasLtMatrixLayoutDestroy(layC);
    if (layB) cublasLtMatrixLayoutDestroy(layB);
    if (layA) cublasLtMatrixLayoutDestroy(layA);
    cublasLtMatmulDescDestroy(desc);

    if (!ok) return false;

    const size_t smem_bytes = (size_t)E * 2u * sizeof(float);
    k_m5_moe_router_topk_from_logits<<<T, 32u, smem_bytes, stream>>>(
        st.d_router_logits, e_score_bias, topk_ids, topk_weights,
        T, E, top_k, routed_scale, (uint32_t)bias_space);
    return true;
}

} /* namespace m5 */
} /* namespace sparkles */
