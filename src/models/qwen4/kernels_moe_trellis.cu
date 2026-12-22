/*
 * Clean-Room MIT Zero-Spill SM121 CUDA Kernels for 16x16 Pair-State Trellis MoE
 * Decode ("MOETRL1") in Qwen4-35B-A3B on NVIDIA DGX Spark GB10 (sm_121a, CUDA 13.5).
 *
 * Key architectural features:
 *   - Shared per-layer hidden-side 128-point Sylvester Hadamard rotation (H128):
 *       * Input activation rotated ONCE per layer (reused across all active experts).
 *       * Output inverse H128 applied ONCE per token after routed reduction.
 *   - 12-bit pair-state trellis decode (k2 in {4,5,6} -> K in {2.0, 2.5, 3.0} bpw):
 *       * Every lane's 4 pair-states (8 weights = 4 half2 MMA fragments) are extracted
 *         via ONE SINGLE 32-bit __funnelshift_l across 2 words (zero w2, zero branches!).
 *       * Exact mma.m16n8k16 register fragment placement -> ZERO weight SMEM transpose
 *         and ZERO warp shuffles!
 *       * Supports PMCGX (E4M3 & FP16) and PMUL1X (E4M3 & FP16) pair codebooks.
 *   - 100% coalesced 128-bit / 256-bit L2::evict_first K128 super-tile streaming
 *     (512B / 640B / 768B per 8-tile block) with register prefetch pipelining.
 *   - Direct SIMT FP32-accumulated path for T=1 & cnt<=2, and SM121 FP16->FP32
 *     Tensor Core (mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32) for cnt>=3.
 *   - 100% STACK:0 LOCAL:0, CALL.REL == 0, ZERO warnings, ZERO libcuda.so.
 */

#include "kernels_moe_trellis.h"

#include <cuda_fp8.h>

#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4))
#define MOE_TRELLIS_HAS_L2_CACHE_HINT 1
#else
#define MOE_TRELLIS_HAS_L2_CACHE_HINT 0
#endif

namespace qwen4 {
namespace {

constexpr uint32_t kFixedH       = 2048u;
constexpr uint32_t kFixedI       = 512u;
constexpr uint32_t kHBlocks128   = kFixedH / 128u; /* 16 */
constexpr uint32_t kIBlocks128   = kFixedI / 128u; /* 4 */
constexpr float    kInvSqrt128   = 0.08838834764831845f; /* 1 / sqrt(128) */
constexpr float    kCMul1        = 0.00676727294921875f; /* fp16 0x1EEE */
constexpr uint32_t kPmcgxMul1    = 0xCBAC1FEDu;
constexpr uint32_t kPmcgxMul2    = 0xBCA14C51u;
constexpr uint32_t kPmul1xMul1   = 0x13755EC1u;
constexpr uint32_t kPmul1xMul2   = 0xF8D9B559u;

/* Padded SMEM row strides (in uint4 = 8 halfs) for zero bank conflicts on LDS.128 / LDS.32 */
constexpr uint32_t kSmXStride128H2 = 68u;  /* 64 half2s (128 halfs) + 4 pad -> 272 B/row */
constexpr uint32_t kSmXStride512H2 = 260u; /* 256 half2s (512 halfs) + 4 pad -> 1040 B/row */

/* ============================================================================
 * Low-Level PTX / SM121 Primitives
 * ============================================================================ */

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
    unsigned long long pol = 0;
#if MOE_TRELLIS_HAS_L2_CACHE_HINT
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
    return static_cast<uint64_t>(pol);
}

__device__ __forceinline__ uint4 ld_evict_first_u4(const void* ptr, uint64_t pol) {
    uint4 v;
#if MOE_TRELLIS_HAS_L2_CACHE_HINT
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ void ld_evict_first_256b_u8(const void* ptr, uint64_t pol, uint4& lo, uint4& hi) {
#if MOE_TRELLIS_HAS_L2_CACHE_HINT
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8], %9;"
                 : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
                   "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
                 : "l"(ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
                   "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
                 : "l"(ptr));
#endif
}

__device__ __forceinline__ void mma_m16n8k16_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t lop3_and_xor(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0x6A;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ uint32_t dp4a_u32(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ __half2 u32_as_h2(uint32_t u) {
    return *reinterpret_cast<const __half2*>(&u);
}

__device__ __forceinline__ uint32_t h2_as_u32(__half2 h) {
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ __half2 round_h2_to_e4m3_h2(__half2 h) {
    uint16_t fp8x2;
    const uint32_t hu = h2_as_u32(h);
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(fp8x2) : "r"(hu));
    uint32_t out_u;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out_u) : "h"(fp8x2));
    return u32_as_h2(out_u);
}

__device__ __forceinline__ float fast_rcp_f32(float x) {
    float r;
    asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    r = fmaf(fmaf(-x, r, 1.0f), r, r);
    return r;
}

__device__ __forceinline__ float trellis_fast_sigmoid(float x) {
    const float e = __expf(-fabsf(x));
    const float r = fast_rcp_f32(1.0f + e);
    return (x >= 0.0f) ? r : (e * r);
}

__device__ __forceinline__ float trellis_fast_silu(float x) {
    return x * trellis_fast_sigmoid(x);
}

/* In-register 128-point normalized Sylvester FWHT across 1 warp (lane holds 4 contiguous elems). */
__device__ __forceinline__ void warp_had128(float (&v)[4], uint32_t lane) {
    const float a0 = v[0] + v[1];
    const float a1 = v[0] - v[1];
    const float a2 = v[2] + v[3];
    const float a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
#pragma unroll
    for (uint32_t h = 1u; h < 32u; h <<= 1) {
        const bool hi = (lane & h) != 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float p = __shfl_xor_sync(0xffffffffu, v[i], static_cast<int>(h));
            v[i] = hi ? (p - v[i]) : (v[i] + p);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] *= kInvSqrt128;
    }
}

/* ============================================================================
 * 12-Bit Pair-State Trellis Codebook Decoders -> Packed half2 MMA Registers
 * ============================================================================ */

template <uint32_t CB>
__device__ __forceinline__ uint32_t decode_pair_state_u32(uint32_t state) {
    if constexpr (CB == MOE_TRELLIS_CB_PMCGX_F16 || CB == MOE_TRELLIS_CB_PMCGX_E4M3) {
        const uint32_t x1 = lop3_and_xor(state * kPmcgxMul1, 0x8FFF8FFFu, 0x3B603B60u);
        const uint32_t x2 = lop3_and_xor(state * kPmcgxMul2, 0x8FFF8FFFu, 0x3B603B60u);
        const uint32_t x2_sw = __byte_perm(x2, x2, 0x1032u);
        __half2 h = __hadd2(u32_as_h2(x1), u32_as_h2(x2_sw));
        if constexpr (CB == MOE_TRELLIS_CB_PMCGX_E4M3) {
            h = round_h2_to_e4m3_h2(h);
        }
        return h2_as_u32(h);
    } else if constexpr (CB == MOE_TRELLIS_CB_PMUL1X_F16) {
        /* Exact integer (S - 510) in FP16; C_MUL1 is folded once into block scale! */
        const uint32_t x1 = state * kPmul1xMul1;
        const uint32_t x2 = state * kPmul1xMul2;
        const uint32_t p0 = __byte_perm(x1, x2, 0x7610u);
        const uint32_t p1 = __byte_perm(x1, x2, 0x5432u);
        const uint32_t h0 = dp4a_u32(p0, 0x01010101u, 0x6400u);
        const uint32_t h1 = dp4a_u32(p1, 0x01010101u, 0x6400u);
        const uint32_t h2_u = __byte_perm(h0, h1, 0x5410u);
        const __half2 h = __hsub2(u32_as_h2(h2_u), __float2half2_rn(1534.0f));
        return h2_as_u32(h);
    } else {
        static_assert(CB == MOE_TRELLIS_CB_PMUL1X_E4M3, "Invalid codebook id");
        const uint32_t x1 = state * kPmul1xMul1;
        const uint32_t x2 = state * kPmul1xMul2;
        const uint32_t p0 = __byte_perm(x1, x2, 0x7610u);
        const uint32_t p1 = __byte_perm(x1, x2, 0x5432u);
        const uint32_t h0 = dp4a_u32(p0, 0x01010101u, 0x6400u);
        const uint32_t h1 = dp4a_u32(p1, 0x01010101u, 0x6400u);
        const uint32_t h2_u = __byte_perm(h0, h1, 0x5410u);
        const __half2 c_h2 = u32_as_h2(0x1EEE1EEEu);
        const __half2 d_h2 = u32_as_h2(0xC931C931u);
        const __half2 h = round_h2_to_e4m3_h2(__hfma2(u32_as_h2(h2_u), c_h2, d_h2));
        return h2_as_u32(h);
    }
}

template <uint32_t CB>
__device__ __forceinline__ float codebook_post_scale() {
    if constexpr (CB == MOE_TRELLIS_CB_PMUL1X_F16) {
        return kCMul1;
    } else {
        return 1.0f;
    }
}

/* Decode lane's 4 pair-states (8 weights = 4 half2 MMA fragments b0..b3) from SMEM tile. */
template <uint32_t K2, uint32_t CB>
__device__ __forceinline__ void decode_tile_lane_h2(
    const uint32_t* __restrict__ sm_tile_base,
    uint32_t a,
    uint32_t a1,
    uint32_t b0_shift,
    uint32_t& b0,
    uint32_t& b1,
    uint32_t& b2,
    uint32_t& b3)
{
    const uint32_t w0 = sm_tile_base[a];
    const uint32_t w1 = sm_tile_base[a1];
    const uint32_t win = __funnelshift_l(w1, w0, b0_shift);
    const uint32_t s0 = win >> 20;
    const uint32_t s1 = (win >> (20u - K2)) & 0xFFFu;
    const uint32_t s2 = (win >> (20u - 2u * K2)) & 0xFFFu;
    const uint32_t s3 = (win >> (20u - 3u * K2)) & 0xFFFu;
    b0 = decode_pair_state_u32<CB>(s0);
    b1 = decode_pair_state_u32<CB>(s1);
    b2 = decode_pair_state_u32<CB>(s2);
    b3 = decode_pair_state_u32<CB>(s3);
}

/* Precompute per-lane ring word offsets (a, a1, b0_shift) ONCE outside the K-loop. */
template <uint32_t K2>
__device__ __forceinline__ void lane_ring_offsets(uint32_t lane, uint32_t& a, uint32_t& a1, uint32_t& b0_shift) {
    constexpr uint32_t kNW    = 4u * K2;      /* 16, 20, or 24 uint32s/tile */
    constexpr uint32_t kTotal = 32u * kNW;    /* 512, 640, or 768 bits/tile */
    int first = static_cast<int>(K2 * (4u * lane + 1u)) - 12;
    if (first < 0) first += static_cast<int>(kTotal);
    const uint32_t f_u = static_cast<uint32_t>(first);
    a        = f_u >> 5;
    a1       = (a + 1u == kNW) ? 0u : (a + 1u);
    b0_shift = f_u & 31u;
}

/* Coalesced 128-bit / 256-bit L2::evict_first prefetch of ONE K128 super-tile (8 tiles) into regs. */
template <uint32_t K2>
__device__ __forceinline__ void prefetch_k128_supertile_regs(
    const uint32_t* __restrict__ src_u32,
    uint32_t lane,
    uint64_t pol,
    uint4& r_lo,
    uint4& r_hi)
{
    const uint4* src_u4 = reinterpret_cast<const uint4*>(src_u32);
    if constexpr (K2 == 4u) {
        /* 8 tiles x 64B = 512B = 32 uint4 -> 1 x 128b load per lane */
        r_lo = ld_evict_first_u4(src_u4 + lane, pol);
    } else if constexpr (K2 == 5u) {
        /* 8 tiles x 80B = 640B = 40 uint4 = 20 x 256b -> 1 x 256b load on lanes 0..19 */
        if (lane < 20u) {
            ld_evict_first_256b_u8(src_u4 + (lane << 1), pol, r_lo, r_hi);
        }
    } else {
        static_assert(K2 == 6u, "K2 must be 4, 5, or 6");
        /* 8 tiles x 96B = 768B = 48 uint4 = 24 x 256b -> 1 x 256b load on lanes 0..23 */
        if (lane < 24u) {
            ld_evict_first_256b_u8(src_u4 + (lane << 1), pol, r_lo, r_hi);
        }
    }
}

template <uint32_t K2>
__device__ __forceinline__ void commit_k128_supertile_smem(
    uint32_t* __restrict__ sm_u32,
    uint32_t lane,
    const uint4& r_lo,
    const uint4& r_hi)
{
    __syncwarp();
    uint4* sm_u4 = reinterpret_cast<uint4*>(sm_u32);
    if constexpr (K2 == 4u) {
        sm_u4[lane] = r_lo;
    } else if constexpr (K2 == 5u) {
        if (lane < 20u) {
            sm_u4[(lane << 1) + 0u] = r_lo;
            sm_u4[(lane << 1) + 1u] = r_hi;
        }
    } else {
        if (lane < 24u) {
            sm_u4[(lane << 1) + 0u] = r_lo;
            sm_u4[(lane << 1) + 1u] = r_hi;
        }
    }
    __syncwarp();
}

__device__ __forceinline__ float h2_dot_f32(uint32_t w_u32, float2 xf, float acc) {
    const float2 wf = __half22float2(u32_as_h2(w_u32));
    acc = fmaf(wf.x, xf.x, acc);
    acc = fmaf(wf.y, xf.y, acc);
    return acc;
}

__device__ __forceinline__ float warp4_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

/* ============================================================================
 * Kernel 1: Shared Per-Layer Hidden-Side H128 Rotation (F32 -> FP16)
 * ============================================================================ */

__global__ void __launch_bounds__(128) had128_sign_f32_to_f16_kernel(
    __half* __restrict__ x_rot_f16,
    const float* __restrict__ x_f32,
    uint32_t total_blocks,
    uint32_t H,
    uint32_t sign_seed)
{
    const uint32_t warp_id = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (warp_id >= total_blocks) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb   = H >> 7;
    const uint32_t tok  = warp_id / nb;
    const uint32_t blk  = warp_id - tok * nb;
    const uint32_t h0   = blk * 128u + lane * 4u;
    const uint64_t off  = static_cast<uint64_t>(tok) * H + h0;

    const float4 xv = reinterpret_cast<const float4*>(x_f32 + off)[0];
    float v[4];
    v[0] = xv.x * trellis_rht_sign(h0 + 0u, sign_seed);
    v[1] = xv.y * trellis_rht_sign(h0 + 1u, sign_seed);
    v[2] = xv.z * trellis_rht_sign(h0 + 2u, sign_seed);
    v[3] = xv.w * trellis_rht_sign(h0 + 3u, sign_seed);

    warp_had128(v, lane);

    uint2 out_h2;
    out_h2.x = h2_as_u32(__floats2half2_rn(v[0], v[1]));
    out_h2.y = h2_as_u32(__floats2half2_rn(v[2], v[3]));
    reinterpret_cast<uint2*>(x_rot_f16 + off)[0] = out_h2;
}

/* ============================================================================
 * Kernel 2: Active-Expert CSR Packing (Single-CTA, T*NS <= 1024, NE <= 256)
 * ============================================================================ */

__global__ void __launch_bounds__(256) moe_trellis_pack_active_experts_kernel(
    int32_t* __restrict__ active_exp,
    uint32_t* __restrict__ active_off,
    uint32_t* __restrict__ active_flats,
    uint32_t* __restrict__ n_active_out,
    const int32_t* __restrict__ selected,
    uint32_t total_slots,
    uint32_t NE)
{
    __shared__ uint32_t s_cnt[256];
    __shared__ uint32_t s_off[256];
    __shared__ uint32_t s_cur[256];
    __shared__ uint32_t s_wcnt[8];
    __shared__ uint32_t s_wnz[8];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    s_cnt[tid] = 0u;
    s_cur[tid] = 0u;
    __syncthreads();

    for (uint32_t idx = tid; idx < total_slots; idx += 256u) {
        const uint32_t e = static_cast<uint32_t>(selected[idx]);
        if (e < NE) atomicAdd(&s_cnt[e], 1u);
    }
    __syncthreads();

    const uint32_t c0  = (tid < NE) ? s_cnt[tid] : 0u;
    const uint32_t nz0 = (c0 > 0u) ? 1u : 0u;
    uint32_t sc  = c0;
    uint32_t snz = nz0;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t pc  = __shfl_up_sync(0xffffffffu, sc,  off);
        const uint32_t pnz = __shfl_up_sync(0xffffffffu, snz, off);
        if (lane >= static_cast<uint32_t>(off)) { sc += pc; snz += pnz; }
    }
    if (lane == 31u) {
        s_wcnt[warp] = sc;
        s_wnz[warp]  = snz;
    }
    __syncthreads();

    if (warp == 0u) {
        uint32_t wc  = (lane < 8u) ? s_wcnt[lane] : 0u;
        uint32_t wnz = (lane < 8u) ? s_wnz[lane]  : 0u;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const uint32_t pwc  = __shfl_up_sync(0xffffffffu, wc,  off);
            const uint32_t pwnz = __shfl_up_sync(0xffffffffu, wnz, off);
            if (lane >= static_cast<uint32_t>(off)) { wc += pwc; wnz += pwnz; }
        }
        if (lane < 8u) {
            s_wcnt[lane] = wc;
            s_wnz[lane]  = wnz;
        }
    }
    __syncthreads();

    const uint32_t base_c  = (warp > 0u) ? s_wcnt[warp - 1u] : 0u;
    const uint32_t base_nz = (warp > 0u) ? s_wnz[warp - 1u]  : 0u;
    const uint32_t incl_c  = base_c  + sc;
    const uint32_t incl_nz = base_nz + snz;
    const uint32_t excl_c  = incl_c  - c0;
    const uint32_t excl_nz = incl_nz - nz0;

    if (c0 > 0u) {
        active_exp[excl_nz] = static_cast<int32_t>(tid);
        active_off[excl_nz] = excl_c;
        s_off[tid]          = excl_c;
    }
    if (tid == 255u) {
        active_off[incl_nz] = incl_c;
        n_active_out[0]     = incl_nz;
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < total_slots; idx += 256u) {
        const uint32_t e = static_cast<uint32_t>(selected[idx]);
        if (e < NE) {
            const uint32_t pos = s_off[e] + atomicAdd(&s_cur[e], 1u);
            active_flats[pos] = idx;
        }
    }
}

/* ============================================================================
 * Kernel 3: Direct T=1 16x16 Trellis Gate/Up -> d_gu_rot [NS, 2, I]
 * ============================================================================
 * Grid = (I / 16 = 32, NS), Block = 128 (4 warps split K=2048 into 4x4 K128 blocks).
 * 256 CTAs for NS=8 (5.33 CTAs/SM on GB10) with software-pipelined Gate/Up
 * 256-bit L2::evict_first K128 super-tile streaming!
 */
template <uint32_t K2, uint32_t CB>
__global__ void __launch_bounds__(128, 6) moe_trellis_gate_up_t1_kernel(
    float* __restrict__ gu_rot,
    const __half* __restrict__ x_rot_f16,
    const int32_t* __restrict__ selected,
    const uint32_t* __restrict__ g_tiles,
    const __half* __restrict__ g_su_block,
    const uint32_t* __restrict__ u_tiles,
    const __half* __restrict__ u_su_block,
    uint32_t NS,
    uint32_t I)
{
    constexpr uint32_t kNW        = 4u * K2;      /* uint32s per tile */
    constexpr uint32_t kK128Words = 8u * kNW;     /* uint32s per K128 super-tile */
    constexpr uint32_t kRowWords  = 16u * kK128Words; /* uint32s per n16 row (K=2048) */

    const uint32_t slot = blockIdx.y;
    if (slot >= NS) return;
    const int32_t e_s = selected[slot];
    if (e_s < 0) return;
    const uint32_t e   = static_cast<uint32_t>(e_s);
    const uint32_t n16 = blockIdx.x;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint64_t row_off = (static_cast<uint64_t>(e) * (I >> 4) + n16) * kRowWords;
    const uint32_t* g_row  = g_tiles + row_off;
    const uint32_t* u_row  = u_tiles + row_off;
    const __half*   g_su   = g_su_block + static_cast<uint64_t>(e) * kHBlocks128;
    const __half*   u_su   = u_su_block + static_cast<uint64_t>(e) * kHBlocks128;
    const uint64_t  pol    = l2_evict_first_policy();

    __shared__ uint32_t sm_x_h2[1024];              /* 2048 FP16s = 4096 B */
    __shared__ uint32_t sm_tile[4][kK128Words];     /* 2048..3072 B */
    __shared__ float    sm_red[4][32];              /* 512 B */

    /* Prefetch first Gate K128 super-tile BEFORE SMEM activation load */
    uint4 p_lo{}, p_hi{};
    prefetch_k128_supertile_regs<K2>(g_row + static_cast<uint64_t>(warp) * kK128Words, lane, pol, p_lo, p_hi);

    {
        const uint4* src = reinterpret_cast<const uint4*>(x_rot_f16);
        uint4* dst = reinterpret_cast<uint4*>(sm_x_h2);
        dst[tid]        = src[tid];
        dst[tid + 128u] = src[tid + 128u];
    }
    __syncthreads();

    uint32_t a, a1, b0_shift;
    lane_ring_offsets<K2>(lane, a, a1, b0_shift);

    float g_tot0 = 0.0f, g_tot1 = 0.0f;
    float u_tot0 = 0.0f, u_tot1 = 0.0f;
    const float cb_sc = codebook_post_scale<CB>();
    uint32_t* sm_w = sm_tile[warp];

#pragma unroll 1
    for (uint32_t step = 0u; step < 4u; ++step) {
        const uint32_t blk = warp + step * 4u;
        const uint32_t* sm_x_blk = sm_x_h2 + blk * 64u;

        /* Commit Gate K128 super-tile & immediately prefetch Up K128 super-tile! */
        commit_k128_supertile_smem<K2>(sm_w, lane, p_lo, p_hi);
        prefetch_k128_supertile_regs<K2>(u_row + static_cast<uint64_t>(blk) * kK128Words, lane, pol, p_lo, p_hi);

        float ga0 = 0.0f, ga1 = 0.0f;
#pragma unroll
        for (uint32_t ti = 0u; ti < 8u; ++ti) {
            uint32_t b0, b1, b2, b3;
            decode_tile_lane_h2<K2, CB>(sm_w + ti * kNW, a, a1, b0_shift, b0, b1, b2, b3);
            const float2 x_lo = __half22float2(u32_as_h2(sm_x_blk[ti * 8u + tid4]));
            const float2 x_hi = __half22float2(u32_as_h2(sm_x_blk[ti * 8u + 4u + tid4]));
            ga0 = h2_dot_f32(b0, x_lo, ga0);
            ga0 = h2_dot_f32(b1, x_hi, ga0);
            ga1 = h2_dot_f32(b2, x_lo, ga1);
            ga1 = h2_dot_f32(b3, x_hi, ga1);
        }
        const float gs = __half2float(g_su[blk]) * cb_sc;
        g_tot0 = fmaf(ga0, gs, g_tot0);
        g_tot1 = fmaf(ga1, gs, g_tot1);

        /* Commit Up K128 super-tile & prefetch next Gate K128 super-tile! */
        commit_k128_supertile_smem<K2>(sm_w, lane, p_lo, p_hi);
        if (step + 1u < 4u) {
            prefetch_k128_supertile_regs<K2>(g_row + static_cast<uint64_t>(blk + 4u) * kK128Words, lane, pol, p_lo, p_hi);
        }

        float ua0 = 0.0f, ua1 = 0.0f;
#pragma unroll
        for (uint32_t ti = 0u; ti < 8u; ++ti) {
            uint32_t b0, b1, b2, b3;
            decode_tile_lane_h2<K2, CB>(sm_w + ti * kNW, a, a1, b0_shift, b0, b1, b2, b3);
            const float2 x_lo = __half22float2(u32_as_h2(sm_x_blk[ti * 8u + tid4]));
            const float2 x_hi = __half22float2(u32_as_h2(sm_x_blk[ti * 8u + 4u + tid4]));
            ua0 = h2_dot_f32(b0, x_lo, ua0);
            ua0 = h2_dot_f32(b1, x_hi, ua0);
            ua1 = h2_dot_f32(b2, x_lo, ua1);
            ua1 = h2_dot_f32(b3, x_hi, ua1);
        }
        const float us = __half2float(u_su[blk]) * cb_sc;
        u_tot0 = fmaf(ua0, us, u_tot0);
        u_tot1 = fmaf(ua1, us, u_tot1);
    }

    g_tot0 = warp4_sum(g_tot0);
    g_tot1 = warp4_sum(g_tot1);
    u_tot0 = warp4_sum(u_tot0);
    u_tot1 = warp4_sum(u_tot1);

    if (tid4 == 0u) {
        sm_red[warp][grp]        = g_tot0;
        sm_red[warp][grp + 8u]   = g_tot1;
        sm_red[warp][grp + 16u]  = u_tot0;
        sm_red[warp][grp + 24u]  = u_tot1;
    }
    __syncthreads();

    if (tid < 32u) {
        const float sum = sm_red[0][tid] + sm_red[1][tid] + sm_red[2][tid] + sm_red[3][tid];
        const uint32_t is_up = tid >> 4;
        const uint32_t r     = n16 * 16u + (tid & 15u);
        gu_rot[(static_cast<uint64_t>(slot) * 2u + is_up) * I + r] = sum;
    }
}

/* ============================================================================
 * Kernel 4: Batched T=1..64 16x16 Trellis Gate/Up -> d_gu_rot [T*NS, 2, I]
 * ============================================================================
 * Grid = (I / 64 = 8, max_active) (or I / 32 = 16 for small T), Block = 128 (4 warps).
 *   - N_PER_CTA = 64 (4 warps x 1 n16/warp) when SMALL_T=false (T >= 3):
 *       All 4 warps share ONE 4.35 KB K128 activation staging tile across 64 Gate + 64 Up rows!
 *   - N_PER_CTA = 32 (2 warp pairs x 1 n16/pair) when SMALL_T=true (T <= 2):
 *       2x more CTAs (16 x U) for 100% SM saturation at small T!
 *   - cnt == 1 / cnt == 2: SIMT FP32 FMA path.
 *   - cnt >= 3: SM121 mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 Tensor Core
 *               in M_CHUNK = 16 batches (zero weight reloads for cnt <= 16!).
 */
template <uint32_t K2, uint32_t CB, uint32_t WARPS_PER_CTA>
__global__ void __launch_bounds__(WARPS_PER_CTA * 32u, WARPS_PER_CTA == 2u ? 8 : 5) moe_trellis_gate_up_batch_kernel(
    float* __restrict__ gu_rot,
    const __half* __restrict__ x_rot_f16,
    const int32_t* __restrict__ active_exp,
    const uint32_t* __restrict__ active_off,
    const uint32_t* __restrict__ active_flats,
    const uint32_t* __restrict__ n_active,
    const uint32_t* __restrict__ g_tiles,
    const __half* __restrict__ g_su_block,
    const uint32_t* __restrict__ u_tiles,
    const __half* __restrict__ u_su_block,
    uint32_t NS,
    uint32_t I)
{
    constexpr uint32_t kThreads   = WARPS_PER_CTA * 32u;
    constexpr uint32_t kNW        = 4u * K2;
    constexpr uint32_t kK128Words = 8u * kNW;
    constexpr uint32_t kRowWords  = 16u * kK128Words;

    const uint32_t u = blockIdx.y;
    if (u >= n_active[0]) return;
    const uint32_t beg = active_off[u];
    const uint32_t end = active_off[u + 1u];
    const uint32_t cnt = end - beg;
    if (cnt == 0u) return;

    const int32_t e_s = active_exp[u];
    if (e_s < 0) return;
    const uint32_t e = static_cast<uint32_t>(e_s);

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint32_t n16 = blockIdx.x * WARPS_PER_CTA + warp;
    if (n16 * 16u >= I) return;

    const uint64_t row_off = (static_cast<uint64_t>(e) * (I >> 4) + n16) * kRowWords;
    const uint32_t* g_row  = g_tiles + row_off;
    const uint32_t* u_row  = u_tiles + row_off;
    const __half*   g_su   = g_su_block + static_cast<uint64_t>(e) * kHBlocks128;
    const __half*   u_su   = u_su_block + static_cast<uint64_t>(e) * kHBlocks128;
    const uint64_t  pol    = l2_evict_first_policy();
    const float     cb_sc  = codebook_post_scale<CB>();

    __shared__ uint32_t sm_x[16][kSmXStride128H2];
    __shared__ uint32_t sm_tile[WARPS_PER_CTA][kK128Words];
    __shared__ uint32_t sm_flat[16];
    __shared__ uint32_t sm_tok[16];

    uint32_t a, a1, b0_shift;
    lane_ring_offsets<K2>(lane, a, a1, b0_shift);
    uint32_t* sm_w = sm_tile[warp];

    if (cnt == 1u) {
        if (tid == 0u) {
            const uint32_t flat = active_flats[beg];
            sm_flat[0] = flat;
            sm_tok[0]  = (NS == 8u) ? (flat >> 3) : ((NS == 12u) ? (flat / 12u) : (flat / NS));
        }
        __syncthreads();

        uint4 p_lo{}, p_hi{};
        prefetch_k128_supertile_regs<K2>(g_row, lane, pol, p_lo, p_hi);
        {
            const uint4* src = reinterpret_cast<const uint4*>(
                x_rot_f16 + static_cast<uint64_t>(sm_tok[0]) * kFixedH);
            uint4* dst = reinterpret_cast<uint4*>(&sm_x[0][0]);
            for (uint32_t i = tid; i < 256u; i += kThreads) {
                dst[i] = src[i];
            }
        }
        __syncthreads();

        const uint32_t* sm_x_flat = &sm_x[0][0];
        float g0_0 = 0.0f, g0_1 = 0.0f, u0_0 = 0.0f, u0_1 = 0.0f;

#pragma unroll 1
        for (uint32_t blk = 0u; blk < kHBlocks128; ++blk) {
            const uint32_t* xb = sm_x_flat + blk * 64u;
            commit_k128_supertile_smem<K2>(sm_w, lane, p_lo, p_hi);
            prefetch_k128_supertile_regs<K2>(u_row + static_cast<uint64_t>(blk) * kK128Words, lane, pol, p_lo, p_hi);

            float ga0 = 0.0f, ga1 = 0.0f;
#pragma unroll
            for (uint32_t ti = 0u; ti < 8u; ++ti) {
                uint32_t b0, b1, b2, b3;
                decode_tile_lane_h2<K2, CB>(sm_w + ti * kNW, a, a1, b0_shift, b0, b1, b2, b3);
                const float2 x_lo = __half22float2(u32_as_h2(xb[ti * 8u + tid4]));
                const float2 x_hi = __half22float2(u32_as_h2(xb[ti * 8u + 4u + tid4]));
                ga0 = h2_dot_f32(b0, x_lo, ga0);
                ga0 = h2_dot_f32(b1, x_hi, ga0);
                ga1 = h2_dot_f32(b2, x_lo, ga1);
                ga1 = h2_dot_f32(b3, x_hi, ga1);
            }
            const float gs = __half2float(g_su[blk]) * cb_sc;
            g0_0 = fmaf(ga0, gs, g0_0);
            g0_1 = fmaf(ga1, gs, g0_1);

            commit_k128_supertile_smem<K2>(sm_w, lane, p_lo, p_hi);
            if (blk + 1u < kHBlocks128) {
                prefetch_k128_supertile_regs<K2>(g_row + static_cast<uint64_t>(blk + 1u) * kK128Words, lane, pol, p_lo, p_hi);
            }

            float ua0 = 0.0f, ua1 = 0.0f;
#pragma unroll
            for (uint32_t ti = 0u; ti < 8u; ++ti) {
                uint32_t b0, b1, b2, b3;
                decode_tile_lane_h2<K2, CB>(sm_w + ti * kNW, a, a1, b0_shift, b0, b1, b2, b3);
                const float2 x_lo = __half22float2(u32_as_h2(xb[ti * 8u + tid4]));
                const float2 x_hi = __half22float2(u32_as_h2(xb[ti * 8u + 4u + tid4]));
                ua0 = h2_dot_f32(b0, x_lo, ua0);
                ua0 = h2_dot_f32(b1, x_hi, ua0);
                ua1 = h2_dot_f32(b2, x_lo, ua1);
                ua1 = h2_dot_f32(b3, x_hi, ua1);
            }
            const float us = __half2float(u_su[blk]) * cb_sc;
            u0_0 = fmaf(ua0, us, u0_0);
            u0_1 = fmaf(ua1, us, u0_1);
        }

        g0_0 = warp4_sum(g0_0); g0_1 = warp4_sum(g0_1);
        u0_0 = warp4_sum(u0_0); u0_1 = warp4_sum(u0_1);
        if (tid4 == 0u) {
            const uint64_t f0 = sm_flat[0];
            gu_rot[(f0 * 2u + 0u) * I + n16 * 16u + grp]      = g0_0;
            gu_rot[(f0 * 2u + 0u) * I + n16 * 16u + grp + 8u] = g0_1;
            gu_rot[(f0 * 2u + 1u) * I + n16 * 16u + grp]      = u0_0;
            gu_rot[(f0 * 2u + 1u) * I + n16 * 16u + grp + 8u] = u0_1;
        }
        return;
    }

    if (cnt == 2u) {
        if (tid < 2u) {
            const uint32_t flat = active_flats[beg + tid];
            sm_flat[tid] = flat;
            sm_tok[tid]  = (NS == 8u) ? (flat >> 3) : ((NS == 12u) ? (flat / 12u) : (flat / NS));
        }
        __syncthreads();

        float g0_0 = 0.0f, g0_1 = 0.0f, u0_0 = 0.0f, u0_1 = 0.0f;
        float g1_0 = 0.0f, g1_1 = 0.0f, u1_0 = 0.0f, u1_1 = 0.0f;

        uint4 p_lo{}, p_hi{};
        prefetch_k128_supertile_regs<K2>(g_row, lane, pol, p_lo, p_hi);

        /* Stage 8 K128 blocks (1024 FP16s x 2 tokens = 4096 B) per half -> only 2 barriers total! */
#pragma unroll 1
        for (uint32_t half_k = 0u; half_k < 2u; ++half_k) {
            const uint32_t blk_base = half_k * 8u;
            {
                const uint4* src0 = reinterpret_cast<const uint4*>(
                    x_rot_f16 + static_cast<uint64_t>(sm_tok[0]) * kFixedH + blk_base * 128u);
                const uint4* src1 = reinterpret_cast<const uint4*>(
                    x_rot_f16 + static_cast<uint64_t>(sm_tok[1]) * kFixedH + blk_base * 128u);
                uint4* dst = reinterpret_cast<uint4*>(&sm_x[0][0]);
                for (uint32_t i = tid; i < 128u; i += kThreads) {
                    dst[i]        = src0[i];
                    dst[i + 128u] = src1[i];
                }
            }
            __syncthreads();

            const uint32_t* sm_x0 = &sm_x[0][0];
            const uint32_t* sm_x1 = sm_x0 + 512u;

#pragma unroll 1
            for (uint32_t lb = 0u; lb < 8u; ++lb) {
                const uint32_t blk = blk_base + lb;
                const uint32_t* xb0 = sm_x0 + lb * 64u;
                const uint32_t* xb1 = sm_x1 + lb * 64u;

                commit_k128_supertile_smem<K2>(sm_w, lane, p_lo, p_hi);
                prefetch_k128_supertile_regs<K2>(u_row + static_cast<uint64_t>(blk) * kK128Words, lane, pol, p_lo, p_hi);

                float ga0_0 = 0.0f, ga0_1 = 0.0f, ga1_0 = 0.0f, ga1_1 = 0.0f;
#pragma unroll
                for (uint32_t ti = 0u; ti < 8u; ++ti) {
                    uint32_t b0, b1, b2, b3;
                    decode_tile_lane_h2<K2, CB>(sm_w + ti * kNW, a, a1, b0_shift, b0, b1, b2, b3);
                    const float2 x0_lo = __half22float2(u32_as_h2(xb0[ti * 8u + tid4]));
                    const float2 x0_hi = __half22float2(u32_as_h2(xb0[ti * 8u + 4u + tid4]));
                    const float2 x1_lo = __half22float2(u32_as_h2(xb1[ti * 8u + tid4]));
                    const float2 x1_hi = __half22float2(u32_as_h2(xb1[ti * 8u + 4u + tid4]));
                    ga0_0 = h2_dot_f32(b0, x0_lo, ga0_0); ga0_0 = h2_dot_f32(b1, x0_hi, ga0_0);
                    ga0_1 = h2_dot_f32(b2, x0_lo, ga0_1); ga0_1 = h2_dot_f32(b3, x0_hi, ga0_1);
                    ga1_0 = h2_dot_f32(b0, x1_lo, ga1_0); ga1_0 = h2_dot_f32(b1, x1_hi, ga1_0);
                    ga1_1 = h2_dot_f32(b2, x1_lo, ga1_1); ga1_1 = h2_dot_f32(b3, x1_hi, ga1_1);
                }
                const float gs = __half2float(g_su[blk]) * cb_sc;
                g0_0 = fmaf(ga0_0, gs, g0_0); g0_1 = fmaf(ga0_1, gs, g0_1);
                g1_0 = fmaf(ga1_0, gs, g1_0); g1_1 = fmaf(ga1_1, gs, g1_1);

                commit_k128_supertile_smem<K2>(sm_w, lane, p_lo, p_hi);
                if (blk + 1u < kHBlocks128) {
                    prefetch_k128_supertile_regs<K2>(g_row + static_cast<uint64_t>(blk + 1u) * kK128Words, lane, pol, p_lo, p_hi);
                }

                float ua0_0 = 0.0f, ua0_1 = 0.0f, ua1_0 = 0.0f, ua1_1 = 0.0f;
#pragma unroll
                for (uint32_t ti = 0u; ti < 8u; ++ti) {
                    uint32_t b0, b1, b2, b3;
                    decode_tile_lane_h2<K2, CB>(sm_w + ti * kNW, a, a1, b0_shift, b0, b1, b2, b3);
                    const float2 x0_lo = __half22float2(u32_as_h2(xb0[ti * 8u + tid4]));
                    const float2 x0_hi = __half22float2(u32_as_h2(xb0[ti * 8u + 4u + tid4]));
                    const float2 x1_lo = __half22float2(u32_as_h2(xb1[ti * 8u + tid4]));
                    const float2 x1_hi = __half22float2(u32_as_h2(xb1[ti * 8u + 4u + tid4]));
                    ua0_0 = h2_dot_f32(b0, x0_lo, ua0_0); ua0_0 = h2_dot_f32(b1, x0_hi, ua0_0);
                    ua0_1 = h2_dot_f32(b2, x0_lo, ua0_1); ua0_1 = h2_dot_f32(b3, x0_hi, ua0_1);
                    ua1_0 = h2_dot_f32(b0, x1_lo, ua1_0); ua1_0 = h2_dot_f32(b1, x1_hi, ua1_0);
                    ua1_1 = h2_dot_f32(b2, x1_lo, ua1_1); ua1_1 = h2_dot_f32(b3, x1_hi, ua1_1);
                }
                const float us = __half2float(u_su[blk]) * cb_sc;
                u0_0 = fmaf(ua0_0, us, u0_0); u0_1 = fmaf(ua0_1, us, u0_1);
                u1_0 = fmaf(ua1_0, us, u1_0); u1_1 = fmaf(ua1_1, us, u1_1);
            }
            if (half_k == 0u) __syncthreads();
        }

        g0_0 = warp4_sum(g0_0); g0_1 = warp4_sum(g0_1);
        u0_0 = warp4_sum(u0_0); u0_1 = warp4_sum(u0_1);
        g1_0 = warp4_sum(g1_0); g1_1 = warp4_sum(g1_1);
        u1_0 = warp4_sum(u1_0); u1_1 = warp4_sum(u1_1);
        if (tid4 == 0u) {
            const uint64_t f0 = sm_flat[0];
            const uint64_t f1 = sm_flat[1];
            gu_rot[(f0 * 2u + 0u) * I + n16 * 16u + grp]      = g0_0;
            gu_rot[(f0 * 2u + 0u) * I + n16 * 16u + grp + 8u] = g0_1;
            gu_rot[(f0 * 2u + 1u) * I + n16 * 16u + grp]      = u0_0;
            gu_rot[(f0 * 2u + 1u) * I + n16 * 16u + grp + 8u] = u0_1;
            gu_rot[(f1 * 2u + 0u) * I + n16 * 16u + grp]      = g1_0;
            gu_rot[(f1 * 2u + 0u) * I + n16 * 16u + grp + 8u] = g1_1;
            gu_rot[(f1 * 2u + 1u) * I + n16 * 16u + grp]      = u1_0;
            gu_rot[(f1 * 2u + 1u) * I + n16 * 16u + grp + 8u] = u1_1;
        }
        return;
    }

    /* cnt >= 3: SM121 FP16->FP32 Tensor Core (mma.m16n8k16) in M_CHUNK = 16 chunks */
#pragma unroll 1
    for (uint32_t base = 0u; base < cnt; base += 16u) {
        const uint32_t m_cur = ((cnt - base) < 16u) ? (cnt - base) : 16u;
        if (tid < m_cur) {
            const uint32_t flat = active_flats[beg + base + tid];
            sm_flat[tid] = flat;
            sm_tok[tid]  = (NS == 8u) ? (flat >> 3) : ((NS == 12u) ? (flat / 12u) : (flat / NS));
        }
        __syncthreads();

        float gt0 = 0.0f, gt1 = 0.0f, gt2 = 0.0f, gt3 = 0.0f;
        float gt4 = 0.0f, gt5 = 0.0f, gt6 = 0.0f, gt7 = 0.0f;
        float ut0 = 0.0f, ut1 = 0.0f, ut2 = 0.0f, ut3 = 0.0f;
        float ut4 = 0.0f, ut5 = 0.0f, ut6 = 0.0f, ut7 = 0.0f;

        uint4 p_lo{}, p_hi{};
        prefetch_k128_supertile_regs<K2>(g_row, lane, pol, p_lo, p_hi);

        /* Zero unused rows [m_cur..15] ONCE before the K128 loop! */
        for (uint32_t idx = tid; idx < 16u * 16u; idx += kThreads) {
            const uint32_t m = idx >> 4;
            if (m >= m_cur) {
                reinterpret_cast<uint4*>(sm_x[m])[idx & 15u] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

#pragma unroll 1
        for (uint32_t blk = 0u; blk < kHBlocks128; ++blk) {
            /* Cooperatively load ONLY active m_cur x 128 FP16s into sm_x[0..m_cur-1] */
            for (uint32_t idx = tid; idx < m_cur * 16u; idx += kThreads) {
                const uint32_t m = idx >> 4;
                const uint32_t c = idx & 15u;
                const uint4* src = reinterpret_cast<const uint4*>(
                    x_rot_f16 + static_cast<uint64_t>(sm_tok[m]) * kFixedH + blk * 128u);
                reinterpret_cast<uint4*>(sm_x[m])[c] = src[c];
            }
            __syncthreads();

            /* Gate K128 block */
            commit_k128_supertile_smem<K2>(sm_w, lane, p_lo, p_hi);
            prefetch_k128_supertile_regs<K2>(u_row + static_cast<uint64_t>(blk) * kK128Words, lane, pol, p_lo, p_hi);

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
#pragma unroll
            for (uint32_t ti = 0u; ti < 8u; ++ti) {
                uint32_t b0, b1, b2, b3;
                decode_tile_lane_h2<K2, CB>(sm_w + ti * kNW, a, a1, b0_shift, b0, b1, b2, b3);
                const uint32_t k_off = ti * 8u + tid4;
                const uint32_t a0 = sm_x[grp][k_off];
                const uint32_t a1_r = sm_x[grp + 8u][k_off];
                const uint32_t a2 = sm_x[grp][k_off + 4u];
                const uint32_t a3 = sm_x[grp + 8u][k_off + 4u];
                mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1_r, a2, a3, b0, b1);
                mma_m16n8k16_f16_f32(d4, d5, d6, d7, a0, a1_r, a2, a3, b2, b3);
            }
            const float gs = __half2float(g_su[blk]) * cb_sc;
            gt0 = fmaf(d0, gs, gt0); gt1 = fmaf(d1, gs, gt1); gt2 = fmaf(d2, gs, gt2); gt3 = fmaf(d3, gs, gt3);
            gt4 = fmaf(d4, gs, gt4); gt5 = fmaf(d5, gs, gt5); gt6 = fmaf(d6, gs, gt6); gt7 = fmaf(d7, gs, gt7);

            /* Up K128 block */
            commit_k128_supertile_smem<K2>(sm_w, lane, p_lo, p_hi);
            if (blk + 1u < kHBlocks128) {
                prefetch_k128_supertile_regs<K2>(g_row + static_cast<uint64_t>(blk + 1u) * kK128Words, lane, pol, p_lo, p_hi);
            }

            d0 = 0.0f; d1 = 0.0f; d2 = 0.0f; d3 = 0.0f;
            d4 = 0.0f; d5 = 0.0f; d6 = 0.0f; d7 = 0.0f;
#pragma unroll
            for (uint32_t ti = 0u; ti < 8u; ++ti) {
                uint32_t b0, b1, b2, b3;
                decode_tile_lane_h2<K2, CB>(sm_w + ti * kNW, a, a1, b0_shift, b0, b1, b2, b3);
                const uint32_t k_off = ti * 8u + tid4;
                const uint32_t a0 = sm_x[grp][k_off];
                const uint32_t a1_r = sm_x[grp + 8u][k_off];
                const uint32_t a2 = sm_x[grp][k_off + 4u];
                const uint32_t a3 = sm_x[grp + 8u][k_off + 4u];
                mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1_r, a2, a3, b0, b1);
                mma_m16n8k16_f16_f32(d4, d5, d6, d7, a0, a1_r, a2, a3, b2, b3);
            }
            const float us = __half2float(u_su[blk]) * cb_sc;
            ut0 = fmaf(d0, us, ut0); ut1 = fmaf(d1, us, ut1); ut2 = fmaf(d2, us, ut2); ut3 = fmaf(d3, us, ut3);
            ut4 = fmaf(d4, us, ut4); ut5 = fmaf(d5, us, ut5); ut6 = fmaf(d6, us, ut6); ut7 = fmaf(d7, us, ut7);
            __syncthreads();
        }

        const uint32_t r_base = n16 * 16u + tid4 * 2u;
        if (grp < m_cur) {
            const uint64_t f0 = sm_flat[grp];
            gu_rot[(f0 * 2u + 0u) * I + r_base + 0u] = gt0;
            gu_rot[(f0 * 2u + 0u) * I + r_base + 1u] = gt1;
            gu_rot[(f0 * 2u + 0u) * I + r_base + 8u] = gt4;
            gu_rot[(f0 * 2u + 0u) * I + r_base + 9u] = gt5;
            gu_rot[(f0 * 2u + 1u) * I + r_base + 0u] = ut0;
            gu_rot[(f0 * 2u + 1u) * I + r_base + 1u] = ut1;
            gu_rot[(f0 * 2u + 1u) * I + r_base + 8u] = ut4;
            gu_rot[(f0 * 2u + 1u) * I + r_base + 9u] = ut5;
        }
        if (grp + 8u < m_cur) {
            const uint64_t f1 = sm_flat[grp + 8u];
            gu_rot[(f1 * 2u + 0u) * I + r_base + 0u] = gt2;
            gu_rot[(f1 * 2u + 0u) * I + r_base + 1u] = gt3;
            gu_rot[(f1 * 2u + 0u) * I + r_base + 8u] = gt6;
            gu_rot[(f1 * 2u + 0u) * I + r_base + 9u] = gt7;
            gu_rot[(f1 * 2u + 1u) * I + r_base + 0u] = ut2;
            gu_rot[(f1 * 2u + 1u) * I + r_base + 1u] = ut3;
            gu_rot[(f1 * 2u + 1u) * I + r_base + 8u] = ut6;
            gu_rot[(f1 * 2u + 1u) * I + r_base + 9u] = ut7;
        }
        __syncthreads();
    }
}

/* ============================================================================
 * Kernel 5: Fused Intermediate H128 + svh + SwiGLU (+ Forward H128 * suh_down)
 * ============================================================================ */

__global__ void __launch_bounds__(128) moe_trellis_swiglu_had128_kernel(
    float* __restrict__ mid_out,
    __half* __restrict__ mid_rot_f16,
    const float* __restrict__ gu_rot,
    const int32_t* __restrict__ selected,
    const __half* __restrict__ g_svh,
    const __half* __restrict__ u_svh,
    const __half* __restrict__ down_suh,
    uint32_t total_slots,
    uint32_t I)
{
    const uint32_t nb      = I >> 7;
    const uint32_t warp_id = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t total_w = total_slots * nb;
    if (warp_id >= total_w) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t slot = warp_id / nb;
    const uint32_t blk  = warp_id - slot * nb;
    const int32_t  e_s  = selected[slot];
    if (e_s < 0) return;
    const uint32_t e    = static_cast<uint32_t>(e_s);
    const uint32_t i0   = blk * 128u + lane * 4u;

    const uint64_t g_off = (static_cast<uint64_t>(slot) * 2u + 0u) * I + i0;
    const uint64_t u_off = (static_cast<uint64_t>(slot) * 2u + 1u) * I + i0;
    const float4 gv4 = reinterpret_cast<const float4*>(gu_rot + g_off)[0];
    const float4 uv4 = reinterpret_cast<const float4*>(gu_rot + u_off)[0];

    float g[4] = {gv4.x, gv4.y, gv4.z, gv4.w};
    float u[4] = {uv4.x, uv4.y, uv4.z, uv4.w};
    warp_had128(g, lane);
    warp_had128(u, lane);

    const uint64_t sv_off = static_cast<uint64_t>(e) * I + i0;
    const uint2 gsv_u = reinterpret_cast<const uint2*>(g_svh + sv_off)[0];
    const uint2 usv_u = reinterpret_cast<const uint2*>(u_svh + sv_off)[0];
    const float2 gs01 = __half22float2(u32_as_h2(gsv_u.x));
    const float2 gs23 = __half22float2(u32_as_h2(gsv_u.y));
    const float2 us01 = __half22float2(u32_as_h2(usv_u.x));
    const float2 us23 = __half22float2(u32_as_h2(usv_u.y));

    float m[4];
    m[0] = trellis_fast_silu(g[0] * gs01.x) * (u[0] * us01.x);
    m[1] = trellis_fast_silu(g[1] * gs01.y) * (u[1] * us01.y);
    m[2] = trellis_fast_silu(g[2] * gs23.x) * (u[2] * us23.x);
    m[3] = trellis_fast_silu(g[3] * gs23.y) * (u[3] * us23.y);

    const uint64_t m_off = static_cast<uint64_t>(slot) * I + i0;
    if (mid_out != nullptr) {
        reinterpret_cast<float4*>(mid_out + m_off)[0] = make_float4(m[0], m[1], m[2], m[3]);
    }
    if (mid_rot_f16 != nullptr && down_suh != nullptr) {
        const uint2 dsu_u = reinterpret_cast<const uint2*>(down_suh + sv_off)[0];
        const float2 ds01 = __half22float2(u32_as_h2(dsu_u.x));
        const float2 ds23 = __half22float2(u32_as_h2(dsu_u.y));
        m[0] *= ds01.x;
        m[1] *= ds01.y;
        m[2] *= ds23.x;
        m[3] *= ds23.y;
        warp_had128(m, lane);
        uint2 out_h2;
        out_h2.x = h2_as_u32(__floats2half2_rn(m[0], m[1]));
        out_h2.y = h2_as_u32(__floats2half2_rn(m[2], m[3]));
        reinterpret_cast<uint2*>(mid_rot_f16 + m_off)[0] = out_h2;
    }
}

/* ============================================================================
 * Kernel 6: Direct T=1 16x16 Trellis Down + Fused NS Reduction -> d_y_rot [H]
 * ============================================================================
 * Grid = (H / 16 = 128), Block = 128 (4 warps = 4 K128 blocks of I = 512).
 * 128 CTAs saturate all 48 SMs on GB10 with software-pipelined expert prefetch!
 */
template <uint32_t K2, uint32_t CB>
__global__ void __launch_bounds__(128, 6) moe_trellis_down_t1_kernel(
    float* __restrict__ y_rot,
    const __half* __restrict__ mid_rot_f16,
    const int32_t* __restrict__ selected,
    const float* __restrict__ router_w,
    const uint32_t* __restrict__ d_tiles,
    const __half* __restrict__ d_sv_block,
    uint32_t NS,
    uint32_t H)
{
    constexpr uint32_t kNW        = 4u * K2;
    constexpr uint32_t kK128Words = 8u * kNW;
    constexpr uint32_t kRowWords  = 4u * kK128Words; /* I = 512 = 4 K128 blocks */

    const uint32_t n16 = blockIdx.x;
    if (n16 * 16u >= H) return;
    const uint32_t n_blk = n16 >> 3; /* H / 128 block index */

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint64_t pol   = l2_evict_first_policy();
    const float    cb_sc = codebook_post_scale<CB>();
    const uint64_t exp_stride = static_cast<uint64_t>(H >> 4) * kRowWords;

    __shared__ uint32_t sm_tile[4][kK128Words];
    __shared__ uint32_t sm_m[4][64]; /* 4 warps x 128 FP16s = 1024 B */
    __shared__ float    sm_red[4][16];

    uint32_t a, a1, b0_shift;
    lane_ring_offsets<K2>(lane, a, a1, b0_shift);
    uint32_t* sm_w = sm_tile[warp];

    float tot0 = 0.0f, tot1 = 0.0f;

    /* Find first valid slot & prefetch its K128 super-tile */
    uint4 p_lo{}, p_hi{};
    int32_t e_cur = (NS > 0u) ? selected[0] : -1;
    if (e_cur >= 0) {
        const uint64_t off0 = static_cast<uint64_t>(e_cur) * exp_stride +
                              static_cast<uint64_t>(n16) * kRowWords +
                              static_cast<uint64_t>(warp) * kK128Words;
        prefetch_k128_supertile_regs<K2>(d_tiles + off0, lane, pol, p_lo, p_hi);
    }

#pragma unroll 1
    for (uint32_t s = 0u; s < NS; ++s) {
        const int32_t e_next = (s + 1u < NS) ? selected[s + 1u] : -1;
        if (e_cur >= 0) {
            const uint32_t e = static_cast<uint32_t>(e_cur);
            /* Load warp's 128 FP16s of mid_rot_f16[s, warp*128..] (2 uint32s/lane) */
            __syncwarp();
            const uint32_t* m_src = reinterpret_cast<const uint32_t*>(
                mid_rot_f16 + static_cast<uint64_t>(s) * kFixedI + warp * 128u);
            sm_m[warp][lane]       = m_src[lane];
            sm_m[warp][lane + 32u] = m_src[lane + 32u];

            commit_k128_supertile_smem<K2>(sm_w, lane, p_lo, p_hi);
            if (e_next >= 0) {
                const uint64_t off_n = static_cast<uint64_t>(e_next) * exp_stride +
                                       static_cast<uint64_t>(n16) * kRowWords +
                                       static_cast<uint64_t>(warp) * kK128Words;
                prefetch_k128_supertile_regs<K2>(d_tiles + off_n, lane, pol, p_lo, p_hi);
            }

            float a0 = 0.0f, a1_v = 0.0f;
#pragma unroll
            for (uint32_t ti = 0u; ti < 8u; ++ti) {
                uint32_t b0, b1, b2, b3;
                decode_tile_lane_h2<K2, CB>(sm_w + ti * kNW, a, a1, b0_shift, b0, b1, b2, b3);
                const float2 x_lo = __half22float2(u32_as_h2(sm_m[warp][ti * 8u + tid4]));
                const float2 x_hi = __half22float2(u32_as_h2(sm_m[warp][ti * 8u + 4u + tid4]));
                a0   = h2_dot_f32(b0, x_lo, a0);
                a0   = h2_dot_f32(b1, x_hi, a0);
                a1_v = h2_dot_f32(b2, x_lo, a1_v);
                a1_v = h2_dot_f32(b3, x_hi, a1_v);
            }
            const float rw = (router_w != nullptr) ? router_w[s] : 1.0f;
            const float sv = __half2float(d_sv_block[static_cast<uint64_t>(e) * (H >> 7) + n_blk]) * rw * cb_sc;
            tot0 = fmaf(a0, sv, tot0);
            tot1 = fmaf(a1_v, sv, tot1);
        } else if (e_next >= 0) {
            const uint64_t off_n = static_cast<uint64_t>(e_next) * exp_stride +
                                   static_cast<uint64_t>(n16) * kRowWords +
                                   static_cast<uint64_t>(warp) * kK128Words;
            prefetch_k128_supertile_regs<K2>(d_tiles + off_n, lane, pol, p_lo, p_hi);
        }
        e_cur = e_next;
    }

    tot0 = warp4_sum(tot0);
    tot1 = warp4_sum(tot1);
    if (tid4 == 0u) {
        sm_red[warp][grp]      = tot0;
        sm_red[warp][grp + 8u] = tot1;
    }
    __syncthreads();

    if (tid < 16u) {
        y_rot[n16 * 16u + tid] = sm_red[0][tid] + sm_red[1][tid] + sm_red[2][tid] + sm_red[3][tid];
    }
}

/* ============================================================================
 * Kernel 7: Batched T=1..64 16x16 Trellis Down -> d_part [T*NS, H]
 * ============================================================================
 * Template TILES_PER_WARP = 1 (64 rows/CTA, T<=4) or 2 (128 rows/CTA, T>4).
 * Stages ALL K=512 of mid_rot_f16 for up to M_CHUNK=16 tokens ONCE in SMEM
 * (16 x 260 uint32 = 16,640 B) and runs SM121 mma.m16n8k16 for cnt >= 3!
 */
template <uint32_t K2, uint32_t CB, uint32_t TILES_PER_WARP>
__global__ void __launch_bounds__(128, 3) moe_trellis_down_batch_kernel(
    float* __restrict__ part,
    const __half* __restrict__ mid_rot_f16,
    const int32_t* __restrict__ active_exp,
    const uint32_t* __restrict__ active_off,
    const uint32_t* __restrict__ active_flats,
    const uint32_t* __restrict__ n_active,
    const float* __restrict__ router_w,
    const uint32_t* __restrict__ d_tiles,
    const __half* __restrict__ d_sv_block,
    uint32_t H)
{
    constexpr uint32_t kNW        = 4u * K2;
    constexpr uint32_t kK128Words = 8u * kNW;
    constexpr uint32_t kRowWords  = 4u * kK128Words; /* I = 512 = 4 K128 blocks */

    const uint32_t u = blockIdx.y;
    if (u >= n_active[0]) return;
    const uint32_t beg = active_off[u];
    const uint32_t end = active_off[u + 1u];
    const uint32_t cnt = end - beg;
    if (cnt == 0u) return;

    const int32_t e_s = active_exp[u];
    if (e_s < 0) return;
    const uint32_t e = static_cast<uint32_t>(e_s);

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint32_t n16_base = blockIdx.x * (4u * TILES_PER_WARP) + warp * TILES_PER_WARP;
    if (n16_base * 16u >= H) return;

    const uint64_t pol        = l2_evict_first_policy();
    const float    cb_sc      = codebook_post_scale<CB>();
    const uint64_t exp_stride = static_cast<uint64_t>(H >> 4) * kRowWords;

    __shared__ uint32_t sm_x[16][kSmXStride512H2]; /* 16,640 B: ALL K=512 for up to 16 tokens */
    __shared__ uint32_t sm_tile[4][kK128Words];    /* 2048..3072 B */
    __shared__ uint32_t sm_flat[16];
    __shared__ float    sm_rw[16];

    uint32_t a, a1, b0_shift;
    lane_ring_offsets<K2>(lane, a, a1, b0_shift);
    uint32_t* sm_w = sm_tile[warp];

    if (cnt <= 2u) {
        if (tid < cnt) {
            const uint32_t flat = active_flats[beg + tid];
            sm_flat[tid] = flat;
            sm_rw[tid]   = (router_w != nullptr) ? router_w[flat] : 1.0f;
        }
        __syncthreads();

        /* Load cnt x 512 FP16s = cnt x 64 uint4s into sm_x[0..cnt-1] */
        for (uint32_t idx = tid; idx < cnt * 64u; idx += 128u) {
            const uint32_t m = idx >> 6;
            const uint32_t c = idx & 63u;
            const uint4* src = reinterpret_cast<const uint4*>(
                mid_rot_f16 + static_cast<uint64_t>(sm_flat[m]) * kFixedI);
            reinterpret_cast<uint4*>(sm_x[m])[c] = src[c];
        }
        __syncthreads();

#pragma unroll
        for (uint32_t nt = 0u; nt < TILES_PER_WARP; ++nt) {
            const uint32_t n16 = n16_base + nt;
            if (n16 * 16u >= H) break;
            const uint32_t n_blk = n16 >> 3;
            const uint32_t* row_ptr = d_tiles + static_cast<uint64_t>(e) * exp_stride +
                                      static_cast<uint64_t>(n16) * kRowWords;
            const float sv = __half2float(d_sv_block[static_cast<uint64_t>(e) * (H >> 7) + n_blk]) * cb_sc;

            float t0_0 = 0.0f, t0_1 = 0.0f, t1_0 = 0.0f, t1_1 = 0.0f;
            uint4 p_lo{}, p_hi{};
            prefetch_k128_supertile_regs<K2>(row_ptr, lane, pol, p_lo, p_hi);

#pragma unroll 1
            for (uint32_t blk = 0u; blk < kIBlocks128; ++blk) {
                commit_k128_supertile_smem<K2>(sm_w, lane, p_lo, p_hi);
                if (blk + 1u < kIBlocks128) {
                    prefetch_k128_supertile_regs<K2>(row_ptr + static_cast<uint64_t>(blk + 1u) * kK128Words, lane, pol, p_lo, p_hi);
                }
                const uint32_t x_blk = blk * 64u;
                if (cnt == 1u) {
#pragma unroll
                    for (uint32_t ti = 0u; ti < 8u; ++ti) {
                        uint32_t b0, b1, b2, b3;
                        decode_tile_lane_h2<K2, CB>(sm_w + ti * kNW, a, a1, b0_shift, b0, b1, b2, b3);
                        const float2 x_lo = __half22float2(u32_as_h2(sm_x[0][x_blk + ti * 8u + tid4]));
                        const float2 x_hi = __half22float2(u32_as_h2(sm_x[0][x_blk + ti * 8u + 4u + tid4]));
                        t0_0 = h2_dot_f32(b0, x_lo, t0_0); t0_0 = h2_dot_f32(b1, x_hi, t0_0);
                        t0_1 = h2_dot_f32(b2, x_lo, t0_1); t0_1 = h2_dot_f32(b3, x_hi, t0_1);
                    }
                } else {
#pragma unroll
                    for (uint32_t ti = 0u; ti < 8u; ++ti) {
                        uint32_t b0, b1, b2, b3;
                        decode_tile_lane_h2<K2, CB>(sm_w + ti * kNW, a, a1, b0_shift, b0, b1, b2, b3);
                        const float2 x0_lo = __half22float2(u32_as_h2(sm_x[0][x_blk + ti * 8u + tid4]));
                        const float2 x0_hi = __half22float2(u32_as_h2(sm_x[0][x_blk + ti * 8u + 4u + tid4]));
                        const float2 x1_lo = __half22float2(u32_as_h2(sm_x[1][x_blk + ti * 8u + tid4]));
                        const float2 x1_hi = __half22float2(u32_as_h2(sm_x[1][x_blk + ti * 8u + 4u + tid4]));
                        t0_0 = h2_dot_f32(b0, x0_lo, t0_0); t0_0 = h2_dot_f32(b1, x0_hi, t0_0);
                        t0_1 = h2_dot_f32(b2, x0_lo, t0_1); t0_1 = h2_dot_f32(b3, x0_hi, t0_1);
                        t1_0 = h2_dot_f32(b0, x1_lo, t1_0); t1_0 = h2_dot_f32(b1, x1_hi, t1_0);
                        t1_1 = h2_dot_f32(b2, x1_lo, t1_1); t1_1 = h2_dot_f32(b3, x1_hi, t1_1);
                    }
                }
            }

            t0_0 = warp4_sum(t0_0) * sv * sm_rw[0];
            t0_1 = warp4_sum(t0_1) * sv * sm_rw[0];
            if (tid4 == 0u) {
                const uint64_t f0 = sm_flat[0];
                part[f0 * H + n16 * 16u + grp]      = t0_0;
                part[f0 * H + n16 * 16u + grp + 8u] = t0_1;
            }
            if (cnt == 2u) {
                t1_0 = warp4_sum(t1_0) * sv * sm_rw[1];
                t1_1 = warp4_sum(t1_1) * sv * sm_rw[1];
                if (tid4 == 0u) {
                    const uint64_t f1 = sm_flat[1];
                    part[f1 * H + n16 * 16u + grp]      = t1_0;
                    part[f1 * H + n16 * 16u + grp + 8u] = t1_1;
                }
            }
        }
        return;
    }

    /* cnt >= 3: SM121 mma.m16n8k16 over ALL K=512 staged in SMEM */
#pragma unroll 1
    for (uint32_t base = 0u; base < cnt; base += 16u) {
        const uint32_t m_cur = ((cnt - base) < 16u) ? (cnt - base) : 16u;
        if (tid < m_cur) {
            const uint32_t flat = active_flats[beg + base + tid];
            sm_flat[tid] = flat;
            sm_rw[tid]   = (router_w != nullptr) ? router_w[flat] : 1.0f;
        }
        __syncthreads();

        for (uint32_t idx = tid; idx < 16u * 64u; idx += 128u) {
            const uint32_t m = idx >> 6;
            const uint32_t c = idx & 63u;
            if (m < m_cur) {
                const uint4* src = reinterpret_cast<const uint4*>(
                    mid_rot_f16 + static_cast<uint64_t>(sm_flat[m]) * kFixedI);
                reinterpret_cast<uint4*>(sm_x[m])[c] = src[c];
            } else {
                reinterpret_cast<uint4*>(sm_x[m])[c] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

#pragma unroll
        for (uint32_t nt = 0u; nt < TILES_PER_WARP; ++nt) {
            const uint32_t n16 = n16_base + nt;
            if (n16 * 16u >= H) break;
            const uint32_t n_blk = n16 >> 3;
            const uint32_t* row_ptr = d_tiles + static_cast<uint64_t>(e) * exp_stride +
                                      static_cast<uint64_t>(n16) * kRowWords;
            const float sv = __half2float(d_sv_block[static_cast<uint64_t>(e) * (H >> 7) + n_blk]) * cb_sc;

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;

            uint4 p_lo{}, p_hi{};
            prefetch_k128_supertile_regs<K2>(row_ptr, lane, pol, p_lo, p_hi);

#pragma unroll 1
            for (uint32_t blk = 0u; blk < kIBlocks128; ++blk) {
                commit_k128_supertile_smem<K2>(sm_w, lane, p_lo, p_hi);
                if (blk + 1u < kIBlocks128) {
                    prefetch_k128_supertile_regs<K2>(row_ptr + static_cast<uint64_t>(blk + 1u) * kK128Words, lane, pol, p_lo, p_hi);
                }
                const uint32_t x_blk = blk * 64u;
#pragma unroll
                for (uint32_t ti = 0u; ti < 8u; ++ti) {
                    uint32_t b0, b1, b2, b3;
                    decode_tile_lane_h2<K2, CB>(sm_w + ti * kNW, a, a1, b0_shift, b0, b1, b2, b3);
                    const uint32_t k_off = x_blk + ti * 8u + tid4;
                    const uint32_t a0 = sm_x[grp][k_off];
                    const uint32_t a1_r = sm_x[grp + 8u][k_off];
                    const uint32_t a2 = sm_x[grp][k_off + 4u];
                    const uint32_t a3 = sm_x[grp + 8u][k_off + 4u];
                    mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1_r, a2, a3, b0, b1);
                    mma_m16n8k16_f16_f32(d4, d5, d6, d7, a0, a1_r, a2, a3, b2, b3);
                }
            }

            const uint32_t r_base = n16 * 16u + tid4 * 2u;
            if (grp < m_cur) {
                const uint64_t f0 = sm_flat[grp];
                const float s0 = sv * sm_rw[grp];
                part[f0 * H + r_base + 0u] = d0 * s0;
                part[f0 * H + r_base + 1u] = d1 * s0;
                part[f0 * H + r_base + 8u] = d4 * s0;
                part[f0 * H + r_base + 9u] = d5 * s0;
            }
            if (grp + 8u < m_cur) {
                const uint64_t f1 = sm_flat[grp + 8u];
                const float s1 = sv * sm_rw[grp + 8u];
                part[f1 * H + r_base + 0u] = d2 * s1;
                part[f1 * H + r_base + 1u] = d3 * s1;
                part[f1 * H + r_base + 8u] = d6 * s1;
                part[f1 * H + r_base + 9u] = d7 * s1;
            }
        }
        __syncthreads();
    }
}

/* ============================================================================
 * Kernel 8: Fused Reduction + ONCE-Per-Token Inverse H128 * signs_out + SH + HC
 * ============================================================================
 * Grid = (H / 512 = 4, T), Block = 128 (4 warps x 128 channels = 512 channels/CTA).
 */
__global__ void __launch_bounds__(128) moe_trellis_reduce_had128_hc_kernel(
    float* __restrict__ out,
    const float* __restrict__ part,
    const float* __restrict__ router_w,
    const float* __restrict__ sh_out,
    const float* __restrict__ sh_gate_logit,
    const float* __restrict__ inj_logits,
    uint32_t T,
    uint32_t NS_reduce,
    uint32_t H,
    uint32_t hc,
    uint32_t sign_seed_out)
{
    const uint32_t tok  = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk  = blockIdx.x * 4u + warp;
    const uint32_t h0   = blk * 128u + lane * 4u;
    if (tok >= T || h0 >= H) return;

    const uint32_t H4 = H >> 2;
    const uint32_t h4 = h0 >> 2;
    const float4* part4 = reinterpret_cast<const float4*>(part);

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const uint64_t flat_base = static_cast<uint64_t>(tok) * NS_reduce;
    if (router_w != nullptr && NS_reduce > 1u) {
        for (uint32_t s = 0u; s < NS_reduce; ++s) {
            const float rw = router_w[flat_base + s];
            const float4 pv = part4[(flat_base + s) * H4 + h4];
            acc.x = fmaf(rw, pv.x, acc.x);
            acc.y = fmaf(rw, pv.y, acc.y);
            acc.z = fmaf(rw, pv.z, acc.z);
            acc.w = fmaf(rw, pv.w, acc.w);
        }
    } else {
        for (uint32_t s = 0u; s < NS_reduce; ++s) {
            const float4 pv = part4[(flat_base + s) * H4 + h4];
            acc.x += pv.x;
            acc.y += pv.y;
            acc.z += pv.z;
            acc.w += pv.w;
        }
    }

    float v[4] = {acc.x, acc.y, acc.z, acc.w};
    warp_had128(v, lane);
    acc.x = v[0] * trellis_rht_sign(h0 + 0u, sign_seed_out);
    acc.y = v[1] * trellis_rht_sign(h0 + 1u, sign_seed_out);
    acc.z = v[2] * trellis_rht_sign(h0 + 2u, sign_seed_out);
    acc.w = v[3] * trellis_rht_sign(h0 + 3u, sign_seed_out);

    if (sh_out != nullptr) {
        const float sh_g = (sh_gate_logit != nullptr) ? trellis_fast_sigmoid(sh_gate_logit[tok]) : 1.0f;
        const float4 sv = reinterpret_cast<const float4*>(sh_out)[static_cast<uint64_t>(tok) * H4 + h4];
        acc.x = fmaf(sh_g, sv.x, acc.x);
        acc.y = fmaf(sh_g, sv.y, acc.y);
        acc.z = fmaf(sh_g, sv.z, acc.z);
        acc.w = fmaf(sh_g, sv.w, acc.w);
    }

    float4* out4 = reinterpret_cast<float4*>(out);
    if (inj_logits != nullptr && hc > 0u) {
        const float inv_hc = fast_rcp_f32(static_cast<float>(hc));
        for (uint32_t c = 0u; c < hc; ++c) {
            const float w_inj = 2.0f * trellis_fast_sigmoid(inj_logits[static_cast<uint64_t>(tok) * hc + c] * inv_hc);
            const uint64_t idx = (static_cast<uint64_t>(tok) * hc + c) * H4 + h4;
            float4 ov = out4[idx];
            ov.x = fmaf(w_inj, acc.x, ov.x);
            ov.y = fmaf(w_inj, acc.y, ov.y);
            ov.z = fmaf(w_inj, acc.z, ov.z);
            ov.w = fmaf(w_inj, acc.w, ov.w);
            out4[idx] = ov;
        }
    } else {
        out4[static_cast<uint64_t>(tok) * H4 + h4] = acc;
    }
}

/* ============================================================================
 * Template Dispatch Helper (k2 in {4,5,6} x cb in {0,1,2,3})
 * ============================================================================ */

template <uint32_t K2, typename Fn>
static inline bool dispatch_cb(uint32_t cb, Fn&& fn) {
    switch (cb) {
        case MOE_TRELLIS_CB_PMCGX_E4M3:  fn.template operator()<K2, MOE_TRELLIS_CB_PMCGX_E4M3>();  return true;
        case MOE_TRELLIS_CB_PMCGX_F16:   fn.template operator()<K2, MOE_TRELLIS_CB_PMCGX_F16>();   return true;
        case MOE_TRELLIS_CB_PMUL1X_E4M3: fn.template operator()<K2, MOE_TRELLIS_CB_PMUL1X_E4M3>(); return true;
        case MOE_TRELLIS_CB_PMUL1X_F16:  fn.template operator()<K2, MOE_TRELLIS_CB_PMUL1X_F16>();  return true;
        default: return false;
    }
}

template <typename Fn>
static inline bool dispatch_k2_cb(uint32_t k2, uint32_t cb, Fn&& fn) {
    switch (k2) {
        case 4u: return dispatch_cb<4u>(cb, fn);
        case 5u: return dispatch_cb<5u>(cb, fn);
        case 6u: return dispatch_cb<6u>(cb, fn);
        default: return false;
    }
}

} /* anonymous namespace */

/* ============================================================================
 * Host C++ Launchers
 * ============================================================================ */

bool launch_had128_sign_f32_to_f16(
    __half* d_x_rot_f16,
    const float* d_x_f32,
    uint32_t T,
    uint32_t H,
    uint32_t sign_seed,
    cudaStream_t stream)
{
    if (!d_x_rot_f16 || !d_x_f32 || T == 0u || H == 0u || (H & 127u) != 0u) return false;
    const uint32_t total_blocks = T * (H >> 7);
    const uint32_t grid = (total_blocks + 3u) >> 2;
    had128_sign_f32_to_f16_kernel<<<grid, 128u, 0, stream>>>(
        d_x_rot_f16, d_x_f32, total_blocks, H, sign_seed);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_moe_trellis_pack_active_experts(
    int32_t* d_active_exp,
    uint32_t* d_active_off,
    uint32_t* d_active_flats,
    uint32_t* d_n_active,
    const int32_t* d_selected,
    uint32_t T,
    uint32_t NE,
    uint32_t NS,
    cudaStream_t stream)
{
    if (!d_active_exp || !d_active_off || !d_active_flats || !d_n_active || !d_selected) return false;
    if (T == 0u || NE == 0u || NE > 256u || NS == 0u || NS > 16u) return false;
    moe_trellis_pack_active_experts_kernel<<<1u, 256u, 0, stream>>>(
        d_active_exp, d_active_off, d_active_flats, d_n_active, d_selected, T * NS, NE);
    return cudaGetLastError() == cudaSuccess;
}

namespace {

struct GuT1Launcher {
    float* d_gu_rot;
    const __half* d_x_rot_f16;
    const int32_t* d_selected;
    const MoeTrellisGuLayerPtrs* w;
    uint32_t NS, I;
    cudaStream_t stream;

    template <uint32_t K2, uint32_t CB>
    void operator()() const {
        const dim3 grid(I >> 4, NS, 1u);
        moe_trellis_gate_up_t1_kernel<K2, CB><<<grid, 128u, 0, stream>>>(
            d_gu_rot, d_x_rot_f16, d_selected,
            w->g_tiles, w->g_su_block, w->u_tiles, w->u_su_block, NS, I);
    }
};

struct GuBatchLauncher {
    float* d_gu_rot;
    const __half* d_x_rot_f16;
    const int32_t* d_active_exp;
    const uint32_t* d_active_off;
    const uint32_t* d_active_flats;
    const uint32_t* d_n_active;
    const MoeTrellisGuLayerPtrs* w;
    uint32_t T, max_active, NS, I;
    cudaStream_t stream;

    template <uint32_t K2, uint32_t CB>
    void operator()() const {
        if (T <= 12u) {
            const dim3 grid((I + 31u) >> 5, max_active, 1u);
            moe_trellis_gate_up_batch_kernel<K2, CB, 2u><<<grid, 64u, 0, stream>>>(
                d_gu_rot, d_x_rot_f16, d_active_exp, d_active_off, d_active_flats, d_n_active,
                w->g_tiles, w->g_su_block, w->u_tiles, w->u_su_block, NS, I);
        } else {
            const dim3 grid((I + 63u) >> 6, max_active, 1u);
            moe_trellis_gate_up_batch_kernel<K2, CB, 4u><<<grid, 128u, 0, stream>>>(
                d_gu_rot, d_x_rot_f16, d_active_exp, d_active_off, d_active_flats, d_n_active,
                w->g_tiles, w->g_su_block, w->u_tiles, w->u_su_block, NS, I);
        }
    }
};

struct DownT1Launcher {
    float* d_y_rot;
    const __half* d_mid_rot_f16;
    const int32_t* d_selected;
    const float* d_router_w;
    const MoeTrellisDownLayerPtrs* w;
    uint32_t NS, H;
    cudaStream_t stream;

    template <uint32_t K2, uint32_t CB>
    void operator()() const {
        const dim3 grid(H >> 4, 1u, 1u);
        moe_trellis_down_t1_kernel<K2, CB><<<grid, 128u, 0, stream>>>(
            d_y_rot, d_mid_rot_f16, d_selected, d_router_w,
            w->d_tiles, w->d_sv_block, NS, H);
    }
};

struct DownBatchLauncher {
    float* d_part;
    const __half* d_mid_rot_f16;
    const int32_t* d_active_exp;
    const uint32_t* d_active_off;
    const uint32_t* d_active_flats;
    const uint32_t* d_n_active;
    const float* d_router_w;
    const MoeTrellisDownLayerPtrs* w;
    uint32_t T, max_active, H;
    cudaStream_t stream;

    template <uint32_t K2, uint32_t CB>
    void operator()() const {
        if (T <= 4u) {
            const dim3 grid((H + 63u) >> 6, max_active, 1u);
            moe_trellis_down_batch_kernel<K2, CB, 1u><<<grid, 128u, 0, stream>>>(
                d_part, d_mid_rot_f16, d_active_exp, d_active_off, d_active_flats, d_n_active,
                d_router_w, w->d_tiles, w->d_sv_block, H);
        } else {
            const dim3 grid((H + 127u) >> 7, max_active, 1u);
            moe_trellis_down_batch_kernel<K2, CB, 2u><<<grid, 128u, 0, stream>>>(
                d_part, d_mid_rot_f16, d_active_exp, d_active_off, d_active_flats, d_n_active,
                d_router_w, w->d_tiles, w->d_sv_block, H);
        }
    }
};

} /* anonymous namespace */

bool launch_moe_trellis_gate_up_t1(
    float* d_gu_rot,
    const __half* d_x_rot_f16,
    const int32_t* d_selected,
    const MoeTrellisGuLayerPtrs& weights,
    uint32_t NS,
    uint32_t I,
    uint32_t H,
    cudaStream_t stream)
{
    if (!weights.ready || !d_gu_rot || !d_x_rot_f16 || !d_selected) return false;
    if (H != kFixedH || I == 0u || (I & 127u) != 0u || NS == 0u || NS > 16u) return false;
    const GuT1Launcher fn{d_gu_rot, d_x_rot_f16, d_selected, &weights, NS, I, stream};
    if (!dispatch_k2_cb(weights.k2, weights.codebook_id, fn)) return false;
    return cudaGetLastError() == cudaSuccess;
}

bool launch_moe_trellis_gate_up_batch(
    float* d_gu_rot,
    const __half* d_x_rot_f16,
    const int32_t* d_active_exp,
    const uint32_t* d_active_off,
    const uint32_t* d_active_flats,
    const uint32_t* d_n_active,
    const MoeTrellisGuLayerPtrs& weights,
    uint32_t T,
    uint32_t NE,
    uint32_t NS,
    uint32_t I,
    uint32_t H,
    cudaStream_t stream)
{
    if (!weights.ready || !d_gu_rot || !d_x_rot_f16) return false;
    if (!d_active_exp || !d_active_off || !d_active_flats || !d_n_active) return false;
    if (H != kFixedH || I == 0u || (I & 127u) != 0u || T == 0u || T > 64u || NS == 0u || NS > 16u || NE == 0u) {
        return false;
    }
    const uint32_t max_active = (NE < T * NS) ? NE : (T * NS);
    const GuBatchLauncher fn{
        d_gu_rot, d_x_rot_f16, d_active_exp, d_active_off, d_active_flats, d_n_active,
        &weights, T, max_active, NS, I, stream};
    if (!dispatch_k2_cb(weights.k2, weights.codebook_id, fn)) return false;
    return cudaGetLastError() == cudaSuccess;
}

bool launch_moe_trellis_swiglu_had128(
    float* d_mid,
    __half* d_mid_rot_f16,
    const float* d_gu_rot,
    const int32_t* d_selected,
    const __half* d_g_svh,
    const __half* d_u_svh,
    const __half* d_down_suh,
    uint32_t total_slots,
    uint32_t I,
    cudaStream_t stream)
{
    if (!d_gu_rot || !d_selected || !d_g_svh || !d_u_svh || total_slots == 0u || I == 0u || (I & 127u) != 0u) {
        return false;
    }
    const uint32_t total_warps = total_slots * (I >> 7);
    const uint32_t grid = (total_warps + 3u) >> 2;
    moe_trellis_swiglu_had128_kernel<<<grid, 128u, 0, stream>>>(
        d_mid, d_mid_rot_f16, d_gu_rot, d_selected, d_g_svh, d_u_svh, d_down_suh, total_slots, I);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_moe_trellis_down_t1(
    float* d_y_rot,
    const __half* d_mid_rot_f16,
    const int32_t* d_selected,
    const float* d_router_w,
    const MoeTrellisDownLayerPtrs& weights,
    uint32_t NS,
    uint32_t H,
    uint32_t I,
    cudaStream_t stream)
{
    if (!weights.ready || !d_y_rot || !d_mid_rot_f16 || !d_selected) return false;
    if (I != kFixedI || H == 0u || (H & 127u) != 0u || NS == 0u || NS > 16u) return false;
    const DownT1Launcher fn{d_y_rot, d_mid_rot_f16, d_selected, d_router_w, &weights, NS, H, stream};
    if (!dispatch_k2_cb(weights.k2, weights.codebook_id, fn)) return false;
    return cudaGetLastError() == cudaSuccess;
}

bool launch_moe_trellis_down_batch(
    float* d_part,
    const __half* d_mid_rot_f16,
    const int32_t* d_active_exp,
    const uint32_t* d_active_off,
    const uint32_t* d_active_flats,
    const uint32_t* d_n_active,
    const float* d_router_w,
    const MoeTrellisDownLayerPtrs& weights,
    uint32_t T,
    uint32_t NE,
    uint32_t NS,
    uint32_t H,
    uint32_t I,
    cudaStream_t stream)
{
    if (!weights.ready || !d_part || !d_mid_rot_f16) return false;
    if (!d_active_exp || !d_active_off || !d_active_flats || !d_n_active) return false;
    if (I != kFixedI || H == 0u || (H & 127u) != 0u || T == 0u || T > 64u || NS == 0u || NS > 16u || NE == 0u) {
        return false;
    }
    const uint32_t max_active = (NE < T * NS) ? NE : (T * NS);
    const DownBatchLauncher fn{
        d_part, d_mid_rot_f16, d_active_exp, d_active_off, d_active_flats, d_n_active,
        d_router_w, &weights, T, max_active, H, stream};
    if (!dispatch_k2_cb(weights.k2, weights.codebook_id, fn)) return false;
    return cudaGetLastError() == cudaSuccess;
}

bool launch_moe_trellis_reduce_had128_hc(
    float* d_out,
    const float* d_part_or_yrot,
    const float* d_router_w,
    const float* d_sh_out,
    const float* d_sh_gate_logit,
    const float* d_inj_logits,
    uint32_t T,
    uint32_t NS_reduce,
    uint32_t H,
    uint32_t hc,
    uint32_t sign_seed_out,
    cudaStream_t stream)
{
    if (!d_out || !d_part_or_yrot || T == 0u || NS_reduce == 0u || NS_reduce > 16u || H == 0u || (H & 127u) != 0u) {
        return false;
    }
    const uint32_t n_blocks128 = H >> 7;
    const dim3 grid((n_blocks128 + 3u) >> 2, T, 1u);
    moe_trellis_reduce_had128_hc_kernel<<<grid, 128u, 0, stream>>>(
        d_out, d_part_or_yrot, d_router_w, d_sh_out, d_sh_gate_logit, d_inj_logits,
        T, NS_reduce, H, hc, sign_seed_out);
    return cudaGetLastError() == cudaSuccess;
}

} /* namespace qwen4 */
