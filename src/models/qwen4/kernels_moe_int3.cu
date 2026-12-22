/*
 * Dual-Resident INT3-G128 Routed MoE Gate/Up Kernels (MOEI3GU1) for Qwen4-35B-A3B
 * on NVIDIA DGX Spark GB10 (sm_121a, CUDA 13.5).
 *
 * Clean-room MIT production implementation using:
 *   - Exact B16-RHT sign flip (rht_seed=0xCAFEBABEu) + 16-point normalized FWHT
 *     with fused Group-128 activation sums for zero-point folding.
 *   - Hash-free LOP3 (0xEA) + {0x6400, 0x5800, 0x4C00} FP16 bit-trick unpackers.
 *   - Bank-conflict-free SMEM activation cache (kSmStrideG128 = 17 uint4s/group).
 *   - L2::evict_first streaming loads on all weight/scale planes.
 *   - Dedicated direct T=1 kernel (zero active-expert pack overhead, overlapped
 *     Gate+Up DRAM prefetch for high MLP) and CUDA-Graph-safe batched kernel
 *     supporting dynamic NS in 1..16 (NS=8, NS=12, ...).
 */

#include "sidecar_format.h"

#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4))
#define MOE_INT3_HAS_L2_CACHE_HINT 1
#else
#define MOE_INT3_HAS_L2_CACHE_HINT 0
#endif

namespace qwen4 {
namespace {

constexpr uint32_t kChunkM           = 4u;
constexpr uint32_t kSmStrideG128     = 17u; /* 16 uint4s/group padded to 17 -> 0 bank conflicts on LDS.128 */
constexpr uint32_t kFixedH           = 2048u;
constexpr uint32_t kGroupsPerRow     = kFixedH / 128u; /* 16 */
constexpr uint32_t kFixedDownI       = 512u;
constexpr uint32_t kDownGroupsPerRow = kFixedDownI / 128u; /* 4 */

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
    unsigned long long pol = 0;
#if MOE_INT3_HAS_L2_CACHE_HINT
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
    return static_cast<uint64_t>(pol);
}

__device__ __forceinline__ uint4 ld_evict_first_u4(const void* ptr, uint64_t pol) {
    uint4 v;
#if MOE_INT3_HAS_L2_CACHE_HINT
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

__device__ __forceinline__ uint32_t ld_evict_first_u32(const void* ptr, uint64_t pol) {
    uint32_t v;
#if MOE_INT3_HAS_L2_CACHE_HINT
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.u32 %0, [%1], %2;"
                 : "=r"(v)
                 : "l"(ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];"
                 : "=r"(v)
                 : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp16_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float warp4_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float fast_rcp_f32(float x) {
    float r;
    asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    r = fmaf(fmaf(-x, r, 1.0f), r, r);
    return r;
}

__device__ __forceinline__ float int3_fast_sigmoid(float x) {
    const float e = __expf(-fabsf(x));
    const float r = fast_rcp_f32(1.0f + e);
    return (x >= 0.0f) ? r : (e * r);
}

__device__ __forceinline__ float int3_fast_silu(float x) {
    return x * int3_fast_sigmoid(x);
}

__device__ __forceinline__ uint32_t lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ __half2 u32_as_h2(uint32_t u) {
    return *reinterpret_cast<const __half2*>(&u);
}

/* ============================================================================
 * Hash-Free INT3 LOP3 + {0x6400, 0x5800, 0x4C00} FP16 Bit-Trick Unpackers
 * ============================================================================ */

__device__ __forceinline__ void unpack10_int3_h2(
    uint32_t w,
    __half2& p0, __half2& p1, __half2& p2, __half2& p3, __half2& p4,
    uint32_t& ws_out)
{
    const __half2 b1028 = __float2half2_rn(1028.0f);
    const __half2 b132  = __float2half2_rn(132.0f);
    const __half2 b20   = __float2half2_rn(20.0f);

    p0 = __hsub2(u32_as_h2(lop3_and_or(w, 0x00070007u, 0x64006400u)), b1028);
    p1 = __hsub2(u32_as_h2(lop3_and_or(w, 0x00380038u, 0x58005800u)), b132);
    p2 = __hsub2(u32_as_h2(lop3_and_or(w, 0x01C001C0u, 0x4C004C00u)), b20);
    const uint32_t ws = w >> 9;
    ws_out = ws;
    p3 = __hsub2(u32_as_h2(lop3_and_or(ws, 0x00070007u, 0x64006400u)), b1028);
    p4 = __hsub2(u32_as_h2(lop3_and_or(ws, 0x00380038u, 0x58005800u)), b132);
}

__device__ __forceinline__ __half2 unpack_sideband_h2(uint32_t ws0, uint32_t ws1, uint32_t ws2) {
    uint32_t t = lop3_and_or(ws0, 0x00400040u, 0x4C004C00u);
    t = lop3_and_or(ws1 << 1, 0x00800080u, t);
    t = lop3_and_or(ws2 << 2, 0x01000100u, t);
    return __hsub2(u32_as_h2(t), __float2half2_rn(20.0f));
}

/* 100% Vectorized uint4 (LDS.128) 32-weight chunk dot helpers (FP32 accumulation:
 * eliminates FP16 accumulator rounding on large RMSNorm/RHT16 activations and
 * guarantees bit-exact invariance across t1/t2/t4 batch paths). */

__device__ __forceinline__ float h2_dot_f32(__half2 w, uint32_t xv_u32, float acc) {
    const float2 wf = __half22float2(w);
    const float2 xf = __half22float2(u32_as_h2(xv_u32));
    acc = fmaf(wf.x, xf.x, acc);
    acc = fmaf(wf.y, xf.y, acc);
    return acc;
}

__device__ __forceinline__ float int3_chunk32_dot_u4_t1(
    uint32_t w0, uint32_t w1, uint32_t w2, const uint4* __restrict__ xp)
{
    float a0 = 0.0f;
    __half2 p0, p1, p2, p3, p4;
    uint32_t ws0, ws1, ws2;

    unpack10_int3_h2(w0, p0, p1, p2, p3, p4, ws0);
    const uint4 xv0 = xp[0];
    a0 = h2_dot_f32(p0, xv0.x, a0);
    a0 = h2_dot_f32(p1, xv0.y, a0);
    a0 = h2_dot_f32(p2, xv0.z, a0);
    a0 = h2_dot_f32(p3, xv0.w, a0);

    const uint4 xv1 = xp[1];
    a0 = h2_dot_f32(p4, xv1.x, a0);

    unpack10_int3_h2(w1, p0, p1, p2, p3, p4, ws1);
    a0 = h2_dot_f32(p0, xv1.y, a0);
    a0 = h2_dot_f32(p1, xv1.z, a0);
    a0 = h2_dot_f32(p2, xv1.w, a0);

    const uint4 xv2 = xp[2];
    a0 = h2_dot_f32(p3, xv2.x, a0);
    a0 = h2_dot_f32(p4, xv2.y, a0);

    unpack10_int3_h2(w2, p0, p1, p2, p3, p4, ws2);
    a0 = h2_dot_f32(p0, xv2.z, a0);
    a0 = h2_dot_f32(p1, xv2.w, a0);

    const uint4 xv3 = xp[3];
    a0 = h2_dot_f32(p2, xv3.x, a0);
    a0 = h2_dot_f32(p3, xv3.y, a0);
    a0 = h2_dot_f32(p4, xv3.z, a0);

    a0 = h2_dot_f32(unpack_sideband_h2(ws0, ws1, ws2), xv3.w, a0);
    return a0;
}

__device__ __forceinline__ void int3_chunk32_dot_u4_t2(
    uint32_t w0, uint32_t w1, uint32_t w2,
    const uint4* __restrict__ xp0, const uint4* __restrict__ xp1,
    float& out0, float& out1)
{
    float a0 = 0.0f, a1 = 0.0f;
    __half2 p0, p1, p2, p3, p4;
    uint32_t ws0, ws1, ws2;

    auto mac2 = [&](__half2 w, uint32_t v0, uint32_t v1) {
        const float2 wf = __half22float2(w);
        const float2 x0 = __half22float2(u32_as_h2(v0));
        const float2 x1 = __half22float2(u32_as_h2(v1));
        a0 = fmaf(wf.x, x0.x, a0); a0 = fmaf(wf.y, x0.y, a0);
        a1 = fmaf(wf.x, x1.x, a1); a1 = fmaf(wf.y, x1.y, a1);
    };

    unpack10_int3_h2(w0, p0, p1, p2, p3, p4, ws0);
    {
        const uint4 x0 = xp0[0], x1 = xp1[0];
        mac2(p0, x0.x, x1.x);
        mac2(p1, x0.y, x1.y);
        mac2(p2, x0.z, x1.z);
        mac2(p3, x0.w, x1.w);
    }
    const uint4 y0 = xp0[1], y1 = xp1[1];
    mac2(p4, y0.x, y1.x);

    unpack10_int3_h2(w1, p0, p1, p2, p3, p4, ws1);
    mac2(p0, y0.y, y1.y);
    mac2(p1, y0.z, y1.z);
    mac2(p2, y0.w, y1.w);

    const uint4 z0 = xp0[2], z1 = xp1[2];
    mac2(p3, z0.x, z1.x);
    mac2(p4, z0.y, z1.y);

    unpack10_int3_h2(w2, p0, p1, p2, p3, p4, ws2);
    mac2(p0, z0.z, z1.z);
    mac2(p1, z0.w, z1.w);

    const uint4 q0 = xp0[3], q1 = xp1[3];
    mac2(p2, q0.x, q1.x);
    mac2(p3, q0.y, q1.y);
    mac2(p4, q0.z, q1.z);
    mac2(unpack_sideband_h2(ws0, ws1, ws2), q0.w, q1.w);

    out0 += a0;
    out1 += a1;
}

__device__ __forceinline__ void int3_chunk32_dot_u4_t4(
    uint32_t w0, uint32_t w1, uint32_t w2,
    const uint4* __restrict__ xp0, const uint4* __restrict__ xp1,
    const uint4* __restrict__ xp2, const uint4* __restrict__ xp3,
    float& out0, float& out1, float& out2, float& out3)
{
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    __half2 p0, p1, p2, p3, p4;
    uint32_t ws0, ws1, ws2;

    auto mac4 = [&](__half2 w, uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) {
        const float2 wf = __half22float2(w);
        const float2 x0 = __half22float2(u32_as_h2(v0));
        const float2 x1 = __half22float2(u32_as_h2(v1));
        const float2 x2 = __half22float2(u32_as_h2(v2));
        const float2 x3 = __half22float2(u32_as_h2(v3));
        a0 = fmaf(wf.x, x0.x, a0); a0 = fmaf(wf.y, x0.y, a0);
        a1 = fmaf(wf.x, x1.x, a1); a1 = fmaf(wf.y, x1.y, a1);
        a2 = fmaf(wf.x, x2.x, a2); a2 = fmaf(wf.y, x2.y, a2);
        a3 = fmaf(wf.x, x3.x, a3); a3 = fmaf(wf.y, x3.y, a3);
    };

    unpack10_int3_h2(w0, p0, p1, p2, p3, p4, ws0);
    {
        const uint4 x0 = xp0[0], x1 = xp1[0], x2 = xp2[0], x3 = xp3[0];
        mac4(p0, x0.x, x1.x, x2.x, x3.x);
        mac4(p1, x0.y, x1.y, x2.y, x3.y);
        mac4(p2, x0.z, x1.z, x2.z, x3.z);
        mac4(p3, x0.w, x1.w, x2.w, x3.w);
    }
    {
        const uint4 y0 = xp0[1], y1 = xp1[1], y2 = xp2[1], y3 = xp3[1];
        mac4(p4, y0.x, y1.x, y2.x, y3.x);
        unpack10_int3_h2(w1, p0, p1, p2, p3, p4, ws1);
        mac4(p0, y0.y, y1.y, y2.y, y3.y);
        mac4(p1, y0.z, y1.z, y2.z, y3.z);
        mac4(p2, y0.w, y1.w, y2.w, y3.w);
    }
    {
        const uint4 z0 = xp0[2], z1 = xp1[2], z2 = xp2[2], z3 = xp3[2];
        mac4(p3, z0.x, z1.x, z2.x, z3.x);
        mac4(p4, z0.y, z1.y, z2.y, z3.y);
        unpack10_int3_h2(w2, p0, p1, p2, p3, p4, ws2);
        mac4(p0, z0.z, z1.z, z2.z, z3.z);
        mac4(p1, z0.w, z1.w, z2.w, z3.w);
    }
    {
        const uint4 q0 = xp0[3], q1 = xp1[3], q2 = xp2[3], q3 = xp3[3];
        mac4(p2, q0.x, q1.x, q2.x, q3.x);
        mac4(p3, q0.y, q1.y, q2.y, q3.y);
        mac4(p4, q0.z, q1.z, q2.z, q3.z);
        mac4(unpack_sideband_h2(ws0, ws1, ws2), q0.w, q1.w, q2.w, q3.w);
    }

    out0 += a0;
    out1 += a1;
    out2 += a2;
    out3 += a3;
}

/* Early-start Group-128 dot helpers:
 *   Chunk 0 (0..31):   (w0.x, w0.y, w0.z) -> depends ONLY on w0
 *   Chunk 1 (32..63):  (w0.w, w1.x, w1.y) -> depends on w0, w1
 *   Chunk 2 (64..95):  (w1.z, w1.w, w2.x) -> depends on w1, w2
 *   Chunk 3 (96..127): (w2.y, w2.z, w2.w) -> depends on w2 */

__device__ __forceinline__ float int3_g128_dot_u4_t1(
    uint4 w0, uint4 w1, uint4 w2, const uint4* __restrict__ xp)
{
    float s = 0.0f;
#pragma unroll 1
    for (uint32_t c = 0u; c < 4u; ++c) {
        const uint32_t a = (c == 0u) ? w0.x : ((c == 1u) ? w0.w : ((c == 2u) ? w1.z : w2.y));
        const uint32_t b = (c == 0u) ? w0.y : ((c == 1u) ? w1.x : ((c == 2u) ? w1.w : w2.z));
        const uint32_t d = (c == 0u) ? w0.z : ((c == 1u) ? w1.y : ((c == 2u) ? w2.x : w2.w));
        s += int3_chunk32_dot_u4_t1(a, b, d, xp + c * 4u);
    }
    return s;
}

__device__ __forceinline__ void int3_g128_dot_u4_t2(
    uint4 w0, uint4 w1, uint4 w2,
    const uint4* __restrict__ xp0, const uint4* __restrict__ xp1,
    float& out0, float& out1)
{
#pragma unroll 1
    for (uint32_t c = 0u; c < 4u; ++c) {
        const uint32_t a = (c == 0u) ? w0.x : ((c == 1u) ? w0.w : ((c == 2u) ? w1.z : w2.y));
        const uint32_t b = (c == 0u) ? w0.y : ((c == 1u) ? w1.x : ((c == 2u) ? w1.w : w2.z));
        const uint32_t d = (c == 0u) ? w0.z : ((c == 1u) ? w1.y : ((c == 2u) ? w2.x : w2.w));
        int3_chunk32_dot_u4_t2(a, b, d, xp0 + c * 4u, xp1 + c * 4u, out0, out1);
    }
}

__device__ __forceinline__ void int3_g128_dot_u4_t4(
    uint4 w0, uint4 w1, uint4 w2,
    const uint4* __restrict__ xp0, const uint4* __restrict__ xp1,
    const uint4* __restrict__ xp2, const uint4* __restrict__ xp3,
    float& out0, float& out1, float& out2, float& out3)
{
#pragma unroll 1
    for (uint32_t c = 0u; c < 4u; ++c) {
        const uint32_t a = (c == 0u) ? w0.x : ((c == 1u) ? w0.w : ((c == 2u) ? w1.z : w2.y));
        const uint32_t b = (c == 0u) ? w0.y : ((c == 1u) ? w1.x : ((c == 2u) ? w1.w : w2.z));
        const uint32_t d = (c == 0u) ? w0.z : ((c == 1u) ? w1.y : ((c == 2u) ? w2.x : w2.w));
        const uint32_t o = c * 4u;
        int3_chunk32_dot_u4_t4(a, b, d, xp0 + o, xp1 + o, xp2 + o, xp3 + o, out0, out1, out2, out3);
    }
}

/* ============================================================================
 * Kernel 1: B16-RHT Sign Flip + 16-Point Normalized FWHT + Group-128 Sums
 * ============================================================================ */

__global__ void __launch_bounds__(256) rht16_sign_f32_to_f16_gsum128_kernel(
    __half* __restrict__ out_f16,
    float* __restrict__ out_gsum128,
    const float* __restrict__ in_f32,
    uint32_t T,
    uint32_t H,
    uint32_t seed)
{
    const uint32_t tid   = blockIdx.x * 256u + threadIdx.x;
    const uint32_t total = T * H;
    const bool     valid = (tid < total);
    const uint32_t col   = ((H & (H - 1u)) == 0u) ? (tid & (H - 1u)) : (tid % H);

    float v = valid ? (in_f32[tid] * moe_int3_rht_sign(col, seed)) : 0.0f;

    const uint32_t lane16 = threadIdx.x & 15u;
    float o;
    o = __shfl_xor_sync(0xffffffffu, v, 1); v = (lane16 & 1u) ? (o - v) : (v + o);
    o = __shfl_xor_sync(0xffffffffu, v, 2); v = (lane16 & 2u) ? (o - v) : (v + o);
    o = __shfl_xor_sync(0xffffffffu, v, 4); v = (lane16 & 4u) ? (o - v) : (v + o);
    o = __shfl_xor_sync(0xffffffffu, v, 8); v = (lane16 & 8u) ? (o - v) : (v + o);

    const __half hval = __float2half(v * 0.25f);
    if (valid) out_f16[tid] = hval;

    const float wsum = warp_sum(valid ? __half2float(hval) : 0.0f);
    __shared__ float sm_w[8];
    if ((threadIdx.x & 31u) == 0u) sm_w[threadIdx.x >> 5] = wsum;
    __syncthreads();

    if (threadIdx.x < 2u && out_gsum128 != nullptr) {
        const uint32_t g_idx = blockIdx.x * 2u + threadIdx.x;
        if (g_idx < (total >> 7)) {
            const uint32_t b = threadIdx.x * 4u;
            out_gsum128[g_idx] = (sm_w[b] + sm_w[b + 1u]) + (sm_w[b + 2u] + sm_w[b + 3u]);
        }
    }
}

/* ============================================================================
 * Kernel 2: Single-CTA Warp-Scan Active-Expert Packer (matches kernels_moe.cu)
 * ============================================================================ */

__global__ void __launch_bounds__(256) moe_int3_pack_active_experts_kernel(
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
    s_off[tid] = 0u;
    s_cur[tid] = 0u;
    __syncthreads();

    for (uint32_t idx = tid; idx < total_slots; idx += 256u) {
        const uint32_t e = static_cast<uint32_t>(selected[idx]);
        if (e < NE) atomicAdd(&s_cnt[e], 1u);
    }
    __syncthreads();

    const uint32_t c0  = (tid < NE) ? s_cnt[tid] : 0u;
    const uint32_t nz0 = (c0 > 0u) ? 1u : 0u;
    uint32_t sc = c0, snz = nz0;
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
 * Kernel 3: Direct T=1 INT3-G128 Gate/Up + SwiGLU (ZERO active-expert pack!)
 * ============================================================================
 * Grid = (I / 16, NS), Block = 128 (4 warps x 2 half-warps x 2 rows = 16 rows/CTA).
 * Double-buffered 4-stage DRAM pipeline (Gate0+Up0 -> Gate1 -> Up1) overlaps
 * every DRAM streaming load behind SMEM load or prior unpack/dot with <= 64 regs!
 */
__global__ void __launch_bounds__(128, 8) int3_g128_moe_gate_up_t1_kernel(
    float* __restrict__ mid,
    const __half* __restrict__ x_rot_f16,
    const float* __restrict__ x_gsum128,
    const int32_t* __restrict__ selected,
    const uint4* __restrict__ g_w0, const uint4* __restrict__ g_w1,
    const uint4* __restrict__ g_w2, const uint32_t* __restrict__ g_sz,
    const uint4* __restrict__ u_w0, const uint4* __restrict__ u_w1,
    const uint4* __restrict__ u_w2, const uint32_t* __restrict__ u_sz,
    uint32_t NS,
    uint32_t I)
{
    const uint32_t slot = blockIdx.y;
    if (slot >= NS) return;
    const int32_t e_s = selected[slot];
    if (e_s < 0) return;
    const uint32_t e = static_cast<uint32_t>(e_s);

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t sub_r = lane >> 4;
    const uint32_t sub_g = lane & 15u;
    const uint32_t r0    = blockIdx.x * 16u + warp * 4u + sub_r;
    const uint32_t r1    = r0 + 2u;

    const uint64_t exp_groups = static_cast<uint64_t>(I) * kGroupsPerRow;
    const uint64_t g_idx0     = static_cast<uint64_t>(e) * exp_groups +
                                static_cast<uint64_t>(r0) * kGroupsPerRow + sub_g;
    const uint64_t g_idx1     = g_idx0 + 2ull * kGroupsPerRow;
    const uint64_t pol        = l2_evict_first_policy();

    /* Stage 0: Issue row r0 Gate + Up DRAM loads BEFORE SMEM activation load */
    uint4 gw0 = ld_evict_first_u4(g_w0 + g_idx0, pol);
    uint4 gw1 = ld_evict_first_u4(g_w1 + g_idx0, pol);
    uint4 gw2 = ld_evict_first_u4(g_w2 + g_idx0, pol);
    uint32_t gszu = ld_evict_first_u32(g_sz + g_idx0, pol);
    uint4 uw0 = ld_evict_first_u4(u_w0 + g_idx0, pol);
    uint4 uw1 = ld_evict_first_u4(u_w1 + g_idx0, pol);
    uint4 uw2 = ld_evict_first_u4(u_w2 + g_idx0, pol);
    uint32_t uszu = ld_evict_first_u32(u_sz + g_idx0, pol);

    __shared__ uint4 sm_x[16 * kSmStrideG128]; /* 4,352 B */
    __shared__ float sm_gs[16];                /*    64 B */

    /* Cooperative zero-conflict SMEM load of single token x_rot_f16[0..2047] */
    {
        const uint4* src = reinterpret_cast<const uint4*>(x_rot_f16);
        const uint32_t g0 = tid >> 4, c0 = tid & 15u;
        const uint32_t g1 = (tid + 128u) >> 4, c1 = (tid + 128u) & 15u;
        sm_x[g0 * kSmStrideG128 + c0] = src[tid];
        sm_x[g1 * kSmStrideG128 + c1] = src[tid + 128u];
        if (tid < 16u) sm_gs[tid] = x_gsum128[tid];
    }
    __syncthreads();

    const uint4* xp = &sm_x[sub_g * kSmStrideG128];
    const float  xs = sm_gs[sub_g];

    /* Compute r0 Gate, then immediately prefetch r1 Gate behind r0 Up */
    const float2 gsz0 = __half22float2(u32_as_h2(gszu));
    const float  gv0  = warp16_sum(fmaf(int3_g128_dot_u4_t1(gw0, gw1, gw2, xp), gsz0.x, xs * gsz0.y));
    gw0  = ld_evict_first_u4(g_w0 + g_idx1, pol);
    gw1  = ld_evict_first_u4(g_w1 + g_idx1, pol);
    gw2  = ld_evict_first_u4(g_w2 + g_idx1, pol);
    gszu = ld_evict_first_u32(g_sz + g_idx1, pol);

    /* Compute r0 Up, then immediately prefetch r1 Up behind r1 Gate */
    const float2 usz0 = __half22float2(u32_as_h2(uszu));
    const float  uv0  = warp16_sum(fmaf(int3_g128_dot_u4_t1(uw0, uw1, uw2, xp), usz0.x, xs * usz0.y));
    uw0  = ld_evict_first_u4(u_w0 + g_idx1, pol);
    uw1  = ld_evict_first_u4(u_w1 + g_idx1, pol);
    uw2  = ld_evict_first_u4(u_w2 + g_idx1, pol);
    uszu = ld_evict_first_u32(u_sz + g_idx1, pol);

    if (sub_g == 0u) {
        mid[static_cast<uint64_t>(slot) * I + r0] = int3_fast_silu(gv0) * uv0;
    }

    /* Compute r1 Gate & Up (already in flight from DRAM) */
    const float2 gsz1 = __half22float2(u32_as_h2(gszu));
    const float  gv1  = warp16_sum(fmaf(int3_g128_dot_u4_t1(gw0, gw1, gw2, xp), gsz1.x, xs * gsz1.y));
    const float2 usz1 = __half22float2(u32_as_h2(uszu));
    const float  uv1  = warp16_sum(fmaf(int3_g128_dot_u4_t1(uw0, uw1, uw2, xp), usz1.x, xs * usz1.y));

    if (sub_g == 0u) {
        mid[static_cast<uint64_t>(slot) * I + r1] = int3_fast_silu(gv1) * uv1;
    }
}

/* ============================================================================
 * Cooperative Zero-Conflict SMEM Loader for Batched Kernel (Dynamic NS)
 * ============================================================================ */

__device__ __forceinline__ void load_smem_x_g128_batch(
    uint4 sm_x[kChunkM][16 * kSmStrideG128],
    float sm_gs[kChunkM][16],
    const __half* __restrict__ x_rot_f16,
    const float* __restrict__ x_gsum128,
    const uint32_t* __restrict__ active_flats,
    uint32_t beg, uint32_t base, uint32_t m, uint32_t NS)
{
    const uint32_t t  = threadIdx.x;
    const uint32_t g0 = t >> 4, c0 = t & 15u;
    const uint32_t g1 = (t + 128u) >> 4, c1 = (t + 128u) & 15u;
#pragma unroll 1
    for (uint32_t ti = 0u; ti < m; ++ti) {
        const uint32_t flat = active_flats[beg + base + ti];
        const uint32_t tok  = (NS == 8u) ? (flat >> 3) : ((NS == 12u) ? (flat / 12u) : (flat / NS));
        const uint4* src = reinterpret_cast<const uint4*>(x_rot_f16 + static_cast<uint64_t>(tok) * kFixedH);
        sm_x[ti][g0 * kSmStrideG128 + c0] = src[t];
        sm_x[ti][g1 * kSmStrideG128 + c1] = src[t + 128u];
        if (t < 16u) sm_gs[ti][t] = x_gsum128[static_cast<uint64_t>(tok) * 16u + t];
    }
    __syncthreads();
}

/* ============================================================================
 * Kernel 4: Batched INT3-G128 Gate/Up + SwiGLU (T in 1..32, NS in 1..16)
 * ============================================================================
 * Consumes exact active-expert metadata from moe_pack_active_experts_kernel
 * (d_active_exp, d_active_off, d_active_flats, d_n_active).
 * CUDA-Graph safe (reads n_active[0] on device, ZERO host sync).
 * Zero weight reloads even for hot experts with cnt > 4!
 */
__global__ void __launch_bounds__(128, 6) int3_g128_moe_gate_up_batch_kernel(
    float* __restrict__ mid,
    const __half* __restrict__ x_rot_f16,
    const float* __restrict__ x_gsum128,
    const int32_t* __restrict__ active_exp,
    const uint32_t* __restrict__ active_off,
    const uint32_t* __restrict__ active_flats,
    const uint32_t* __restrict__ n_active,
    const uint4* __restrict__ g_w0, const uint4* __restrict__ g_w1,
    const uint4* __restrict__ g_w2, const uint32_t* __restrict__ g_sz,
    const uint4* __restrict__ u_w0, const uint4* __restrict__ u_w1,
    const uint4* __restrict__ u_w2, const uint32_t* __restrict__ u_sz,
    uint32_t NS,
    uint32_t I)
{
    const uint32_t u = blockIdx.y;
    if (u >= n_active[0]) return;

    const uint32_t beg = active_off[u];
    const uint32_t end = active_off[u + 1u];
    const uint32_t cnt = end - beg;
    if (cnt == 0u) return;

    const int32_t e_s = active_exp[u];
    if (e_s < 0) return;
    const uint32_t e = static_cast<uint32_t>(e_s);

    const uint32_t warp   = threadIdx.x >> 5;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t sub_r  = lane >> 4;
    const uint32_t sub_g  = lane & 15u;
    const uint32_t r_base = blockIdx.x * 16u + warp * 4u + sub_r;

    __shared__ uint4 sm_x[kChunkM][16 * kSmStrideG128]; /* 17,408 B */
    __shared__ float sm_gs[kChunkM][16];                /*    256 B */

    const uint64_t exp_groups = static_cast<uint64_t>(I) * kGroupsPerRow;
    const uint64_t pol        = l2_evict_first_policy();
    const uint32_t s_off      = sub_g * kSmStrideG128;

    uint64_t g_idx = static_cast<uint64_t>(e) * exp_groups +
                     static_cast<uint64_t>(r_base) * kGroupsPerRow + sub_g;

    if (cnt <= kChunkM) {
        load_smem_x_g128_batch(sm_x, sm_gs, x_rot_f16, x_gsum128, active_flats, beg, 0u, cnt, NS);
        const uint4* xp0 = &sm_x[0][s_off];
        const uint4* xp1 = &sm_x[1][s_off];
        const uint4* xp2 = &sm_x[2][s_off];
        const uint4* xp3 = &sm_x[(cnt > 3u) ? 3u : 2u][s_off];

#pragma unroll 1
        for (uint32_t step = 0u; step < 2u; ++step, g_idx += 2ull * kGroupsPerRow) {
            const uint32_t r = r_base + step * 2u;
            if (cnt == 1u) {
                const float xs0 = sm_gs[0][sub_g];
                float gv, uv;
                {
                    const uint4  w0 = ld_evict_first_u4(g_w0 + g_idx, pol);
                    const uint4  w1 = ld_evict_first_u4(g_w1 + g_idx, pol);
                    const uint4  w2 = ld_evict_first_u4(g_w2 + g_idx, pol);
                    const float2 sz = __half22float2(u32_as_h2(ld_evict_first_u32(g_sz + g_idx, pol)));
                    gv = warp16_sum(fmaf(int3_g128_dot_u4_t1(w0, w1, w2, xp0), sz.x, xs0 * sz.y));
                }
                {
                    const uint4  w0 = ld_evict_first_u4(u_w0 + g_idx, pol);
                    const uint4  w1 = ld_evict_first_u4(u_w1 + g_idx, pol);
                    const uint4  w2 = ld_evict_first_u4(u_w2 + g_idx, pol);
                    const float2 sz = __half22float2(u32_as_h2(ld_evict_first_u32(u_sz + g_idx, pol)));
                    uv = warp16_sum(fmaf(int3_g128_dot_u4_t1(w0, w1, w2, xp0), sz.x, xs0 * sz.y));
                }
                if (sub_g == 0u) {
                    mid[static_cast<uint64_t>(active_flats[beg]) * I + r] = int3_fast_silu(gv) * uv;
                }
            } else if (cnt == 2u) {
                const float xs0 = sm_gs[0][sub_g], xs1 = sm_gs[1][sub_g];
                float gv0, gv1, uv0, uv1;
                {
                    const uint4  w0 = ld_evict_first_u4(g_w0 + g_idx, pol);
                    const uint4  w1 = ld_evict_first_u4(g_w1 + g_idx, pol);
                    const uint4  w2 = ld_evict_first_u4(g_w2 + g_idx, pol);
                    const float2 sz = __half22float2(u32_as_h2(ld_evict_first_u32(g_sz + g_idx, pol)));
                    float a0 = 0.0f, a1 = 0.0f;
                    int3_g128_dot_u4_t2(w0, w1, w2, xp0, xp1, a0, a1);
                    gv0 = warp16_sum(fmaf(a0, sz.x, xs0 * sz.y));
                    gv1 = warp16_sum(fmaf(a1, sz.x, xs1 * sz.y));
                }
                {
                    const uint4  w0 = ld_evict_first_u4(u_w0 + g_idx, pol);
                    const uint4  w1 = ld_evict_first_u4(u_w1 + g_idx, pol);
                    const uint4  w2 = ld_evict_first_u4(u_w2 + g_idx, pol);
                    const float2 sz = __half22float2(u32_as_h2(ld_evict_first_u32(u_sz + g_idx, pol)));
                    float a0 = 0.0f, a1 = 0.0f;
                    int3_g128_dot_u4_t2(w0, w1, w2, xp0, xp1, a0, a1);
                    uv0 = warp16_sum(fmaf(a0, sz.x, xs0 * sz.y));
                    uv1 = warp16_sum(fmaf(a1, sz.x, xs1 * sz.y));
                }
                if (sub_g == 0u) {
                    mid[static_cast<uint64_t>(active_flats[beg + 0u]) * I + r] = int3_fast_silu(gv0) * uv0;
                    mid[static_cast<uint64_t>(active_flats[beg + 1u]) * I + r] = int3_fast_silu(gv1) * uv1;
                }
            } else {
                float gv0, gv1, gv2, gv3, uv0, uv1, uv2, uv3;
                {
                    const uint4  w0 = ld_evict_first_u4(g_w0 + g_idx, pol);
                    const uint4  w1 = ld_evict_first_u4(g_w1 + g_idx, pol);
                    const uint4  w2 = ld_evict_first_u4(g_w2 + g_idx, pol);
                    const float2 sz = __half22float2(u32_as_h2(ld_evict_first_u32(g_sz + g_idx, pol)));
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    int3_g128_dot_u4_t4(w0, w1, w2, xp0, xp1, xp2, xp3, a0, a1, a2, a3);
                    gv0 = warp16_sum(fmaf(a0, sz.x, sm_gs[0][sub_g] * sz.y));
                    gv1 = warp16_sum(fmaf(a1, sz.x, sm_gs[1][sub_g] * sz.y));
                    gv2 = warp16_sum(fmaf(a2, sz.x, sm_gs[2][sub_g] * sz.y));
                    gv3 = (cnt > 3u) ? warp16_sum(fmaf(a3, sz.x, sm_gs[3][sub_g] * sz.y)) : 0.0f;
                }
                {
                    const uint4  w0 = ld_evict_first_u4(u_w0 + g_idx, pol);
                    const uint4  w1 = ld_evict_first_u4(u_w1 + g_idx, pol);
                    const uint4  w2 = ld_evict_first_u4(u_w2 + g_idx, pol);
                    const float2 sz = __half22float2(u32_as_h2(ld_evict_first_u32(u_sz + g_idx, pol)));
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    int3_g128_dot_u4_t4(w0, w1, w2, xp0, xp1, xp2, xp3, a0, a1, a2, a3);
                    uv0 = warp16_sum(fmaf(a0, sz.x, sm_gs[0][sub_g] * sz.y));
                    uv1 = warp16_sum(fmaf(a1, sz.x, sm_gs[1][sub_g] * sz.y));
                    uv2 = warp16_sum(fmaf(a2, sz.x, sm_gs[2][sub_g] * sz.y));
                    uv3 = (cnt > 3u) ? warp16_sum(fmaf(a3, sz.x, sm_gs[3][sub_g] * sz.y)) : 0.0f;
                }
                if (sub_g == 0u) {
                    mid[static_cast<uint64_t>(active_flats[beg + 0u]) * I + r] = int3_fast_silu(gv0) * uv0;
                    mid[static_cast<uint64_t>(active_flats[beg + 1u]) * I + r] = int3_fast_silu(gv1) * uv1;
                    mid[static_cast<uint64_t>(active_flats[beg + 2u]) * I + r] = int3_fast_silu(gv2) * uv2;
                    if (cnt > 3u) {
                        mid[static_cast<uint64_t>(active_flats[beg + 3u]) * I + r] = int3_fast_silu(gv3) * uv3;
                    }
                }
            }
        }
    } else {
        /* Hot experts (cnt > 4): hoist Gate weights ONCE across all tokens, then Up weights ONCE! */
#pragma unroll 1
        for (uint32_t step = 0u; step < 2u; ++step, g_idx += 2ull * kGroupsPerRow) {
            const uint32_t r = r_base + step * 2u;
            {
                const uint4  w0 = ld_evict_first_u4(g_w0 + g_idx, pol);
                const uint4  w1 = ld_evict_first_u4(g_w1 + g_idx, pol);
                const uint4  w2 = ld_evict_first_u4(g_w2 + g_idx, pol);
                const float2 sz = __half22float2(u32_as_h2(ld_evict_first_u32(g_sz + g_idx, pol)));
#pragma unroll 1
                for (uint32_t base = 0u; base < cnt; base += kChunkM) {
                    const uint32_t m = (cnt - base < kChunkM) ? (cnt - base) : kChunkM;
                    __syncthreads();
                    load_smem_x_g128_batch(sm_x, sm_gs, x_rot_f16, x_gsum128, active_flats, beg, base, m, NS);
                    const uint4* xp0 = &sm_x[0][s_off];
                    const uint4* xp1 = &sm_x[(m > 1u) ? 1u : 0u][s_off];
                    const uint4* xp2 = &sm_x[(m > 2u) ? 2u : 0u][s_off];
                    const uint4* xp3 = &sm_x[(m > 3u) ? 3u : 0u][s_off];
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    int3_g128_dot_u4_t4(w0, w1, w2, xp0, xp1, xp2, xp3, a0, a1, a2, a3);
                    const float gv0 = warp16_sum(fmaf(a0, sz.x, sm_gs[0][sub_g] * sz.y));
                    const float gv1 = (m > 1u) ? warp16_sum(fmaf(a1, sz.x, sm_gs[1][sub_g] * sz.y)) : 0.0f;
                    const float gv2 = (m > 2u) ? warp16_sum(fmaf(a2, sz.x, sm_gs[2][sub_g] * sz.y)) : 0.0f;
                    const float gv3 = (m > 3u) ? warp16_sum(fmaf(a3, sz.x, sm_gs[3][sub_g] * sz.y)) : 0.0f;
                    if (sub_g == 0u) {
                        mid[static_cast<uint64_t>(active_flats[beg + base + 0u]) * I + r] = int3_fast_silu(gv0);
                        if (m > 1u) mid[static_cast<uint64_t>(active_flats[beg + base + 1u]) * I + r] = int3_fast_silu(gv1);
                        if (m > 2u) mid[static_cast<uint64_t>(active_flats[beg + base + 2u]) * I + r] = int3_fast_silu(gv2);
                        if (m > 3u) mid[static_cast<uint64_t>(active_flats[beg + base + 3u]) * I + r] = int3_fast_silu(gv3);
                    }
                }
            }
            {
                const uint4  w0 = ld_evict_first_u4(u_w0 + g_idx, pol);
                const uint4  w1 = ld_evict_first_u4(u_w1 + g_idx, pol);
                const uint4  w2 = ld_evict_first_u4(u_w2 + g_idx, pol);
                const float2 sz = __half22float2(u32_as_h2(ld_evict_first_u32(u_sz + g_idx, pol)));
#pragma unroll 1
                for (uint32_t base = 0u; base < cnt; base += kChunkM) {
                    const uint32_t m = (cnt - base < kChunkM) ? (cnt - base) : kChunkM;
                    __syncthreads();
                    load_smem_x_g128_batch(sm_x, sm_gs, x_rot_f16, x_gsum128, active_flats, beg, base, m, NS);
                    const uint4* xp0 = &sm_x[0][s_off];
                    const uint4* xp1 = &sm_x[(m > 1u) ? 1u : 0u][s_off];
                    const uint4* xp2 = &sm_x[(m > 2u) ? 2u : 0u][s_off];
                    const uint4* xp3 = &sm_x[(m > 3u) ? 3u : 0u][s_off];
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    int3_g128_dot_u4_t4(w0, w1, w2, xp0, xp1, xp2, xp3, a0, a1, a2, a3);
                    const float uv0 = warp16_sum(fmaf(a0, sz.x, sm_gs[0][sub_g] * sz.y));
                    const float uv1 = (m > 1u) ? warp16_sum(fmaf(a1, sz.x, sm_gs[1][sub_g] * sz.y)) : 0.0f;
                    const float uv2 = (m > 2u) ? warp16_sum(fmaf(a2, sz.x, sm_gs[2][sub_g] * sz.y)) : 0.0f;
                    const float uv3 = (m > 3u) ? warp16_sum(fmaf(a3, sz.x, sm_gs[3][sub_g] * sz.y)) : 0.0f;
                    if (sub_g == 0u) {
                        mid[static_cast<uint64_t>(active_flats[beg + base + 0u]) * I + r] *= uv0;
                        if (m > 1u) mid[static_cast<uint64_t>(active_flats[beg + base + 1u]) * I + r] *= uv1;
                        if (m > 2u) mid[static_cast<uint64_t>(active_flats[beg + base + 2u]) * I + r] *= uv2;
                        if (m > 3u) mid[static_cast<uint64_t>(active_flats[beg + base + 3u]) * I + r] *= uv3;
                    }
                }
            }
        }
    }
}

/* ============================================================================
 * Kernel 5: Direct T=1 INT3-G128 MoE Down + Weighted Reduce + Shared + HC Inject
 * ============================================================================
 * Warp-parallel expert-split single-wave architecture:
 *   - Block = 256 (8 warps), Grid = H / 16 (128 CTAs for H=2048 -> fits 100% in
 *     1 wave across GB10's 48 SMs at 4 CTAs/SM = 192 CTA slots, ZERO tail wave!).
 *   - Warp w (0..7) owns expert slot s = w (plus s = w + 8 when NS > 8), so all
 *     8 active experts stream from DRAM IN PARALLEL from cycle 0!
 *   - Each warp caches ONLY its own 1 KiB activation slice (2 uint4 loads/thread)
 *     in private sm_x[w] once for 16 output rows (total SMEM = 9.3 KiB).
 *   - 8 consecutive output rows x 4 groups = 32 lanes/warp -> 100% coalesced
 *     512B uint4 weight loads and 128B scale/zp loads.
 *   - Single __syncthreads() + deterministic FP32 reduction in warp 0 (16 lanes).
 */
__global__ void __launch_bounds__(256, 4) int3_g128_moe_down_reduce_hc_t1_kernel(
    float* __restrict__ out,
    const __half* __restrict__ mid_rot_f16,
    const float* __restrict__ mid_gsum128,
    const int32_t* __restrict__ selected,
    const float* __restrict__ router_w,
    const float* __restrict__ sh_out,
    const float* __restrict__ sh_gate_logit,
    const float* __restrict__ inj_logits,
    const uint4* __restrict__ d_w0,
    const uint4* __restrict__ d_w1,
    const uint4* __restrict__ d_w2,
    const uint32_t* __restrict__ d_sz,
    uint32_t NS,
    uint32_t H,
    uint32_t hc)
{
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;   /* 0..7 -> expert slot */
    const uint32_t lane   = tid & 31u;
    const uint32_t sub_r  = lane >> 2;  /* 0..7 */
    const uint32_t sub_g  = lane & 3u;  /* 0..3 */
    const uint32_t h_base = blockIdx.x * 16u;
    const uint32_t h_r0   = h_base + sub_r;
    const uint32_t h_r1   = h_r0 + 8u;
    const bool     v0     = (h_r0 < H);
    const bool     v1     = (h_r1 < H);

    const uint64_t exp_groups = static_cast<uint64_t>(H) * kDownGroupsPerRow;
    const uint64_t off0       = static_cast<uint64_t>(v0 ? h_r0 : 0u) * kDownGroupsPerRow + sub_g;
    const uint64_t off1       = static_cast<uint64_t>(v1 ? h_r1 : 0u) * kDownGroupsPerRow + sub_g;
    const uint64_t pol        = l2_evict_first_policy();

    __shared__ uint4 sm_x[8][kDownGroupsPerRow * kSmStrideG128]; /* 8,704 B */
    __shared__ float sm_gs[8][kDownGroupsPerRow];                /*   128 B */
    __shared__ float sm_red[8][16];                              /*   512 B */

    const uint32_t s_off = sub_g * kSmStrideG128;
    float acc0 = 0.0f, acc1 = 0.0f;

    if (warp < NS) {
        const int32_t e0_s = selected[warp];
        uint4    w0 = make_uint4(0u, 0u, 0u, 0u);
        uint4    w1 = make_uint4(0u, 0u, 0u, 0u);
        uint4    w2 = make_uint4(0u, 0u, 0u, 0u);
        uint32_t sz = 0u;
        if (v0 && e0_s >= 0) {
            const uint64_t g0 = static_cast<uint64_t>(e0_s) * exp_groups + off0;
            w0 = ld_evict_first_u4(d_w0 + g0, pol);
            w1 = ld_evict_first_u4(d_w1 + g0, pol);
            w2 = ld_evict_first_u4(d_w2 + g0, pol);
            sz = ld_evict_first_u32(d_sz + g0, pol);
        }

        const uint4* src0 = reinterpret_cast<const uint4*>(
            mid_rot_f16 + static_cast<uint64_t>(warp) * kFixedDownI);
        {
            const uint32_t i0 = lane;
            const uint32_t i1 = lane + 32u;
            sm_x[warp][(i0 >> 4) * kSmStrideG128 + (i0 & 15u)] = src0[i0];
            sm_x[warp][(i1 >> 4) * kSmStrideG128 + (i1 & 15u)] = src0[i1];
            if (lane < kDownGroupsPerRow) {
                sm_gs[warp][lane] = mid_gsum128[static_cast<uint64_t>(warp) * kDownGroupsPerRow + lane];
            }
        }
        __syncwarp();

        if (e0_s >= 0) {
            const float rw0 = (router_w != nullptr) ? router_w[warp] : 1.0f;
            const float gs0 = sm_gs[warp][sub_g];
            uint4 nw0 = make_uint4(0u, 0u, 0u, 0u), nw1 = make_uint4(0u, 0u, 0u, 0u), nw2 = make_uint4(0u, 0u, 0u, 0u);
            uint32_t nsz = 0u;
            if (v1) {
                const uint64_t g1 = static_cast<uint64_t>(e0_s) * exp_groups + off1;
                nw0 = ld_evict_first_u4(d_w0 + g1, pol);
                nw1 = ld_evict_first_u4(d_w1 + g1, pol);
                nw2 = ld_evict_first_u4(d_w2 + g1, pol);
                nsz = ld_evict_first_u32(d_sz + g1, pol);
            }
            if (v0) {
                const float2 szf = __half22float2(u32_as_h2(sz));
                const float  dot = int3_g128_dot_u4_t1(w0, w1, w2, &sm_x[warp][s_off]);
                acc0 = fmaf(rw0, fmaf(dot, szf.x, gs0 * szf.y), acc0);
            }
            if (v1) {
                const float2 szf = __half22float2(u32_as_h2(nsz));
                const float  dot = int3_g128_dot_u4_t1(nw0, nw1, nw2, &sm_x[warp][s_off]);
                acc1 = fmaf(rw0, fmaf(dot, szf.x, gs0 * szf.y), acc1);
            }
        }

        /* Optional second slot (s = warp + 8) when NS in 9..16 (reuses warp-private sm_x[warp]) */
        const uint32_t s2 = warp + 8u;
        if (s2 < NS) {
            const int32_t e1_s = selected[s2];
            if (v0 && e1_s >= 0) {
                const uint64_t g0 = static_cast<uint64_t>(e1_s) * exp_groups + off0;
                w0 = ld_evict_first_u4(d_w0 + g0, pol);
                w1 = ld_evict_first_u4(d_w1 + g0, pol);
                w2 = ld_evict_first_u4(d_w2 + g0, pol);
                sz = ld_evict_first_u32(d_sz + g0, pol);
            }
            __syncwarp();
            const uint4* src1 = reinterpret_cast<const uint4*>(
                mid_rot_f16 + static_cast<uint64_t>(s2) * kFixedDownI);
            {
                const uint32_t i0 = lane;
                const uint32_t i1 = lane + 32u;
                sm_x[warp][(i0 >> 4) * kSmStrideG128 + (i0 & 15u)] = src1[i0];
                sm_x[warp][(i1 >> 4) * kSmStrideG128 + (i1 & 15u)] = src1[i1];
                if (lane < kDownGroupsPerRow) {
                    sm_gs[warp][lane] = mid_gsum128[static_cast<uint64_t>(s2) * kDownGroupsPerRow + lane];
                }
            }
            __syncwarp();

            if (e1_s >= 0) {
                const float rw1 = (router_w != nullptr) ? router_w[s2] : 1.0f;
                const float gs1 = sm_gs[warp][sub_g];
                if (v0) {
                    const float2 szf = __half22float2(u32_as_h2(sz));
                    const float  dot = int3_g128_dot_u4_t1(w0, w1, w2, &sm_x[warp][s_off]);
                    acc0 = fmaf(rw1, fmaf(dot, szf.x, gs1 * szf.y), acc0);
                }
                if (v1) {
                    const uint64_t g1 = static_cast<uint64_t>(e1_s) * exp_groups + off1;
                    w0 = ld_evict_first_u4(d_w0 + g1, pol);
                    w1 = ld_evict_first_u4(d_w1 + g1, pol);
                    w2 = ld_evict_first_u4(d_w2 + g1, pol);
                    sz = ld_evict_first_u32(d_sz + g1, pol);
                    const float2 szf = __half22float2(u32_as_h2(sz));
                    const float  dot = int3_g128_dot_u4_t1(w0, w1, w2, &sm_x[warp][s_off]);
                    acc1 = fmaf(rw1, fmaf(dot, szf.x, gs1 * szf.y), acc1);
                }
            }
        }
    }

    const float wtot0 = warp4_sum(acc0);
    const float wtot1 = warp4_sum(acc1);
    if (sub_g == 0u) {
        sm_red[warp][sub_r]      = wtot0;
        sm_red[warp][sub_r + 8u] = wtot1;
    }
    __syncthreads();

    if (tid < 16u) {
        const uint32_t out_row = h_base + tid;
        if (out_row < H) {
            const uint32_t active_w = (NS < 8u) ? NS : 8u;
            float total = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                if (w < active_w) total += sm_red[w][tid];
            }
            if (sh_out != nullptr) {
                const float sh_g = (sh_gate_logit != nullptr) ? int3_fast_sigmoid(sh_gate_logit[0]) : 1.0f;
                total = fmaf(sh_g, sh_out[out_row], total);
            }
            if (inj_logits != nullptr && hc > 0u) {
                const float inv_hc = fast_rcp_f32(static_cast<float>(hc));
                for (uint32_t c = 0u; c < hc; ++c) {
                    const float w_inj = 2.0f * int3_fast_sigmoid(inj_logits[c] * inv_hc);
                    out[static_cast<uint64_t>(c) * H + out_row] += w_inj * total;
                }
            } else {
                out[out_row] = total;
            }
        }
    }
}

/* ============================================================================
 * Cooperative Zero-Conflict SMEM Loader for Batched MoE Down (I = 512)
 * ============================================================================ */

__device__ __forceinline__ void load_smem_mid_g128_batch(
    uint4 sm_x[kChunkM][kDownGroupsPerRow * kSmStrideG128],
    float sm_gs[kChunkM][kDownGroupsPerRow],
    uint32_t sm_flat[kChunkM],
    float sm_rw[kChunkM],
    const __half* __restrict__ mid_rot_f16,
    const float* __restrict__ mid_gsum128,
    const uint32_t* __restrict__ active_flats,
    const float* __restrict__ router_w,
    uint32_t beg, uint32_t base, uint32_t m)
{
    const uint32_t t = threadIdx.x;
    const uint32_t total_u4 = m * 64u;
    for (uint32_t idx = t; idx < total_u4; idx += 128u) {
        const uint32_t ti   = idx >> 6;
        const uint32_t rem  = idx & 63u;
        const uint32_t g    = rem >> 4;
        const uint32_t c    = rem & 15u;
        const uint32_t flat = active_flats[beg + base + ti];
        const uint4*   src  = reinterpret_cast<const uint4*>(
            mid_rot_f16 + static_cast<uint64_t>(flat) * kFixedDownI);
        sm_x[ti][g * kSmStrideG128 + c] = src[rem];
    }
    if (t < m * kDownGroupsPerRow) {
        const uint32_t ti   = t >> 2;
        const uint32_t g    = t & 3u;
        const uint32_t flat = active_flats[beg + base + ti];
        sm_gs[ti][g] = mid_gsum128[static_cast<uint64_t>(flat) * kDownGroupsPerRow + g];
    }
    if (t < m) {
        const uint32_t flat = active_flats[beg + base + t];
        sm_flat[t] = flat;
        sm_rw[t]   = (router_w != nullptr) ? router_w[flat] : 1.0f;
    }
    __syncthreads();
}

/* ============================================================================
 * Kernel 6: Batched INT3-G128 MoE Down (T in 1..32, NS in 1..16)
 * ============================================================================
 * Consumes the exact active-expert metadata already packed for Gate/Up
 * (d_active_exp, d_active_off, d_active_flats, d_n_active) with ZERO host sync!
 * 100% CUDA-Graph safe, 100% coalesced 512B uint4 weight loads, double-buffered
 * across STEPS_PER_WARP row-blocks, and zero weight reloads for hot experts (cnt > 4).
 */
template <uint32_t STEPS_PER_WARP>
__global__ void __launch_bounds__(128, 8) int3_g128_moe_down_batch_kernel(
    float* __restrict__ part,
    const __half* __restrict__ mid_rot_f16,
    const float* __restrict__ mid_gsum128,
    const int32_t* __restrict__ active_exp,
    const uint32_t* __restrict__ active_off,
    const uint32_t* __restrict__ active_flats,
    const uint32_t* __restrict__ n_active,
    const float* __restrict__ router_w,
    const uint4* __restrict__ d_w0,
    const uint4* __restrict__ d_w1,
    const uint4* __restrict__ d_w2,
    const uint32_t* __restrict__ d_sz,
    uint32_t H)
{
    const uint32_t u = blockIdx.y;
    if (u >= n_active[0]) return;

    const uint32_t beg = active_off[u];
    const uint32_t end = active_off[u + 1u];
    const uint32_t cnt = end - beg;
    if (cnt == 0u) return;

    const int32_t e_s = active_exp[u];
    if (e_s < 0) return;
    const uint32_t e = static_cast<uint32_t>(e_s);

    const uint32_t warp   = threadIdx.x >> 5;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t sub_r  = lane >> 2;  /* 0..7 */
    const uint32_t sub_g  = lane & 3u;  /* 0..3 */
    const uint32_t r_base = blockIdx.x * (32u * STEPS_PER_WARP) + warp * (8u * STEPS_PER_WARP) + sub_r;

    __shared__ uint4    sm_x[kChunkM][kDownGroupsPerRow * kSmStrideG128]; /* 4,352 B */
    __shared__ float    sm_gs[kChunkM][kDownGroupsPerRow];                /*    64 B */
    __shared__ uint32_t sm_flat[kChunkM];                                 /*    16 B */
    __shared__ float    sm_rw[kChunkM];                                   /*    16 B */

    const uint64_t exp_groups = static_cast<uint64_t>(H) * kDownGroupsPerRow;
    const uint64_t pol        = l2_evict_first_policy();
    const uint32_t s_off      = sub_g * kSmStrideG128;

    uint64_t g_idx = static_cast<uint64_t>(e) * exp_groups +
                     static_cast<uint64_t>(r_base) * kDownGroupsPerRow + sub_g;

    if (cnt <= kChunkM) {
        load_smem_mid_g128_batch(
            sm_x, sm_gs, sm_flat, sm_rw,
            mid_rot_f16, mid_gsum128, active_flats, router_w, beg, 0u, cnt);

        const uint4* xp0 = &sm_x[0][s_off];
        const uint4* xp1 = &sm_x[(cnt > 1u) ? 1u : 0u][s_off];
        const uint4* xp2 = &sm_x[(cnt > 2u) ? 2u : 0u][s_off];
        const uint4* xp3 = &sm_x[(cnt > 3u) ? 3u : 0u][s_off];

#pragma unroll 1
        for (uint32_t step = 0u; step < STEPS_PER_WARP; ++step, g_idx += 8ull * kDownGroupsPerRow) {
            const uint32_t r = r_base + step * 8u;
            if (r >= H) break;
            const uint4  w0  = ld_evict_first_u4(d_w0 + g_idx, pol);
            const uint4  w1  = ld_evict_first_u4(d_w1 + g_idx, pol);
            const uint4  w2  = ld_evict_first_u4(d_w2 + g_idx, pol);
            const float2 szf = __half22float2(u32_as_h2(ld_evict_first_u32(d_sz + g_idx, pol)));
            if (cnt == 1u) {
                const float dot = int3_g128_dot_u4_t1(w0, w1, w2, xp0);
                const float v0  = warp4_sum(fmaf(dot, szf.x, sm_gs[0][sub_g] * szf.y));
                if (sub_g == 0u) {
                    part[static_cast<uint64_t>(sm_flat[0]) * H + r] = v0 * sm_rw[0];
                }
            } else if (cnt == 2u) {
                float a0 = 0.0f, a1 = 0.0f;
                int3_g128_dot_u4_t2(w0, w1, w2, xp0, xp1, a0, a1);
                const float v0 = warp4_sum(fmaf(a0, szf.x, sm_gs[0][sub_g] * szf.y));
                const float v1 = warp4_sum(fmaf(a1, szf.x, sm_gs[1][sub_g] * szf.y));
                if (sub_g == 0u) {
                    part[static_cast<uint64_t>(sm_flat[0]) * H + r] = v0 * sm_rw[0];
                    part[static_cast<uint64_t>(sm_flat[1]) * H + r] = v1 * sm_rw[1];
                }
            } else {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                int3_g128_dot_u4_t4(w0, w1, w2, xp0, xp1, xp2, xp3, a0, a1, a2, a3);
                const float v0 = warp4_sum(fmaf(a0, szf.x, sm_gs[0][sub_g] * szf.y));
                const float v1 = warp4_sum(fmaf(a1, szf.x, sm_gs[1][sub_g] * szf.y));
                const float v2 = warp4_sum(fmaf(a2, szf.x, sm_gs[2][sub_g] * szf.y));
                const float v3 = (cnt > 3u) ? warp4_sum(fmaf(a3, szf.x, sm_gs[3][sub_g] * szf.y)) : 0.0f;
                if (sub_g == 0u) {
                    part[static_cast<uint64_t>(sm_flat[0]) * H + r] = v0 * sm_rw[0];
                    part[static_cast<uint64_t>(sm_flat[1]) * H + r] = v1 * sm_rw[1];
                    part[static_cast<uint64_t>(sm_flat[2]) * H + r] = v2 * sm_rw[2];
                    if (cnt > 3u) {
                        part[static_cast<uint64_t>(sm_flat[3]) * H + r] = v3 * sm_rw[3];
                    }
                }
            }
        }
    } else {
        /* Hot experts (cnt > 4): hoist weights ONCE in registers across all flat chunks! */
#pragma unroll 1
        for (uint32_t step = 0u; step < STEPS_PER_WARP; ++step, g_idx += 8ull * kDownGroupsPerRow) {
            const uint32_t r = r_base + step * 8u;
            uint4  w0 = make_uint4(0u, 0u, 0u, 0u);
            uint4  w1 = make_uint4(0u, 0u, 0u, 0u);
            uint4  w2 = make_uint4(0u, 0u, 0u, 0u);
            float2 szf = make_float2(0.0f, 0.0f);
            if (r < H) {
                w0  = ld_evict_first_u4(d_w0 + g_idx, pol);
                w1  = ld_evict_first_u4(d_w1 + g_idx, pol);
                w2  = ld_evict_first_u4(d_w2 + g_idx, pol);
                szf = __half22float2(u32_as_h2(ld_evict_first_u32(d_sz + g_idx, pol)));
            }

#pragma unroll 1
            for (uint32_t base = 0u; base < cnt; base += kChunkM) {
                const uint32_t m = (cnt - base < kChunkM) ? (cnt - base) : kChunkM;
                __syncthreads();
                load_smem_mid_g128_batch(
                    sm_x, sm_gs, sm_flat, sm_rw,
                    mid_rot_f16, mid_gsum128, active_flats, router_w, beg, base, m);

                if (r < H) {
                    const uint4* xp0 = &sm_x[0][s_off];
                    const uint4* xp1 = &sm_x[(m > 1u) ? 1u : 0u][s_off];
                    const uint4* xp2 = &sm_x[(m > 2u) ? 2u : 0u][s_off];
                    const uint4* xp3 = &sm_x[(m > 3u) ? 3u : 0u][s_off];
                    if (m == 1u) {
                        const float dot = int3_g128_dot_u4_t1(w0, w1, w2, xp0);
                        const float v0  = warp4_sum(fmaf(dot, szf.x, sm_gs[0][sub_g] * szf.y));
                        if (sub_g == 0u) {
                            part[static_cast<uint64_t>(sm_flat[0]) * H + r] = v0 * sm_rw[0];
                        }
                    } else if (m == 2u) {
                        float a0 = 0.0f, a1 = 0.0f;
                        int3_g128_dot_u4_t2(w0, w1, w2, xp0, xp1, a0, a1);
                        const float v0 = warp4_sum(fmaf(a0, szf.x, sm_gs[0][sub_g] * szf.y));
                        const float v1 = warp4_sum(fmaf(a1, szf.x, sm_gs[1][sub_g] * szf.y));
                        if (sub_g == 0u) {
                            part[static_cast<uint64_t>(sm_flat[0]) * H + r] = v0 * sm_rw[0];
                            part[static_cast<uint64_t>(sm_flat[1]) * H + r] = v1 * sm_rw[1];
                        }
                    } else {
                        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                        int3_g128_dot_u4_t4(w0, w1, w2, xp0, xp1, xp2, xp3, a0, a1, a2, a3);
                        const float v0 = warp4_sum(fmaf(a0, szf.x, sm_gs[0][sub_g] * szf.y));
                        const float v1 = warp4_sum(fmaf(a1, szf.x, sm_gs[1][sub_g] * szf.y));
                        const float v2 = warp4_sum(fmaf(a2, szf.x, sm_gs[2][sub_g] * szf.y));
                        const float v3 = (m > 3u) ? warp4_sum(fmaf(a3, szf.x, sm_gs[3][sub_g] * szf.y)) : 0.0f;
                        if (sub_g == 0u) {
                            part[static_cast<uint64_t>(sm_flat[0]) * H + r] = v0 * sm_rw[0];
                            part[static_cast<uint64_t>(sm_flat[1]) * H + r] = v1 * sm_rw[1];
                            part[static_cast<uint64_t>(sm_flat[2]) * H + r] = v2 * sm_rw[2];
                            if (m > 3u) {
                                part[static_cast<uint64_t>(sm_flat[3]) * H + r] = v3 * sm_rw[3];
                            }
                        }
                    }
                }
            }
        }
    }
}

/* ============================================================================
 * Kernel 7: Lightweight Batched Routed Part Reduce + Optional Shared + HC Inject
 * ============================================================================ */
__global__ void __launch_bounds__(128) moe_int3_reduce_hc_batch_kernel(
    float* __restrict__ out,
    const float* __restrict__ part,
    const float* __restrict__ router_w,
    const float* __restrict__ sh_out,
    const float* __restrict__ sh_gate_logit,
    const float* __restrict__ inj_logits,
    uint32_t T,
    uint32_t NS,
    uint32_t H,
    uint32_t hc)
{
    const uint32_t h   = blockIdx.x * 128u + threadIdx.x;
    const uint32_t tok = blockIdx.y;
    if (h >= H || tok >= T) return;

    float acc = 0.0f;
    const uint64_t flat_base = static_cast<uint64_t>(tok) * NS;
    for (uint32_t s = 0u; s < NS; ++s) {
        const float pv = part[(flat_base + s) * H + h];
        if (router_w != nullptr) {
            acc = fmaf(router_w[flat_base + s], pv, acc);
        } else {
            acc += pv;
        }
    }
    if (sh_out != nullptr) {
        const float sh_g = (sh_gate_logit != nullptr) ? int3_fast_sigmoid(sh_gate_logit[tok]) : 1.0f;
        acc = fmaf(sh_g, sh_out[static_cast<uint64_t>(tok) * H + h], acc);
    }
    if (inj_logits != nullptr && hc > 0u) {
        const float inv_hc = fast_rcp_f32(static_cast<float>(hc));
        for (uint32_t c = 0u; c < hc; ++c) {
            const float w_inj = 2.0f * int3_fast_sigmoid(inj_logits[static_cast<uint64_t>(tok) * hc + c] * inv_hc);
            out[(static_cast<uint64_t>(tok) * hc + c) * H + h] += w_inj * acc;
        }
    } else {
        out[static_cast<uint64_t>(tok) * H + h] = acc;
    }
}

} /* anonymous namespace */

/* ============================================================================
 * Host C++ Launchers
 * ============================================================================ */

bool launch_rht16_sign_f32_to_f16_gsum128(
    __half* d_x_rot_f16,
    float* d_x_gsum128,
    const float* d_x_f32,
    uint32_t T,
    uint32_t H,
    uint32_t rht_seed,
    cudaStream_t stream)
{
    if (!d_x_rot_f16 || !d_x_f32 || T == 0u || H == 0u || (H & 127u) != 0u) return false;
    const uint32_t total  = T * H;
    const uint32_t blocks = (total + 255u) / 256u;
    rht16_sign_f32_to_f16_gsum128_kernel<<<blocks, 256u, 0, stream>>>(
        d_x_rot_f16, d_x_gsum128, d_x_f32, T, H, rht_seed);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_moe_int3_pack_active_experts(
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
    moe_int3_pack_active_experts_kernel<<<1u, 256u, 0, stream>>>(
        d_active_exp, d_active_off, d_active_flats, d_n_active, d_selected, T * NS, NE);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_moe_int3_g128_gate_up_t1(
    float* d_mid,
    const __half* d_x_rot_f16,
    const float* d_x_gsum128,
    const int32_t* d_selected,
    const MoeInt3GuLayerPtrs& weights,
    uint32_t NS,
    uint32_t I,
    uint32_t H,
    cudaStream_t stream)
{
    if (!weights.ready || !d_mid || !d_x_rot_f16 || !d_x_gsum128 || !d_selected) return false;
    if (H != kFixedH || I == 0u || (I & 15u) != 0u || NS == 0u || NS > 16u) return false;
    const dim3 grid(I / 16u, NS, 1u);
    int3_g128_moe_gate_up_t1_kernel<<<grid, 128u, 0, stream>>>(
        d_mid, d_x_rot_f16, d_x_gsum128, d_selected,
        weights.g_w0, weights.g_w1, weights.g_w2, weights.g_sz,
        weights.u_w0, weights.u_w1, weights.u_w2, weights.u_sz,
        NS, I);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_moe_int3_g128_gate_up_batch(
    float* d_mid,
    const __half* d_x_rot_f16,
    const float* d_x_gsum128,
    const int32_t* d_active_exp,
    const uint32_t* d_active_off,
    const uint32_t* d_active_flats,
    const uint32_t* d_n_active,
    const MoeInt3GuLayerPtrs& weights,
    uint32_t T,
    uint32_t NE,
    uint32_t NS,
    uint32_t I,
    uint32_t H,
    cudaStream_t stream)
{
    if (!weights.ready || !d_mid || !d_x_rot_f16 || !d_x_gsum128) return false;
    if (!d_active_exp || !d_active_off || !d_active_flats || !d_n_active) return false;
    if (H != kFixedH || I == 0u || (I & 15u) != 0u || T == 0u || T > 64u || NS == 0u || NS > 16u || NE == 0u) {
        return false;
    }
    const uint32_t max_active = (NE < T * NS) ? NE : (T * NS);
    const dim3 grid(I / 16u, max_active, 1u);
    int3_g128_moe_gate_up_batch_kernel<<<grid, 128u, 0, stream>>>(
        d_mid, d_x_rot_f16, d_x_gsum128,
        d_active_exp, d_active_off, d_active_flats, d_n_active,
        weights.g_w0, weights.g_w1, weights.g_w2, weights.g_sz,
        weights.u_w0, weights.u_w1, weights.u_w2, weights.u_sz,
        NS, I);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_rht16_sign_f32_to_f16_gsum128_rows(
    __half* d_out_rot_f16,
    float* d_out_gsum128,
    const float* d_in_f32,
    uint32_t rows,
    uint32_t K,
    uint32_t rht_seed,
    cudaStream_t stream)
{
    return launch_rht16_sign_f32_to_f16_gsum128(
        d_out_rot_f16, d_out_gsum128, d_in_f32, rows, K, rht_seed, stream);
}

bool launch_moe_int3_g128_down_reduce_hc_t1(
    float* d_out,
    const __half* d_mid_rot_f16,
    const float* d_mid_gsum128,
    const int32_t* d_selected,
    const float* d_weights,
    const float* d_sh_out,
    const float* d_sh_gate_logit,
    const float* d_inj,
    const MoeInt3DownLayerPtrs& weights,
    uint32_t NS,
    uint32_t H,
    uint32_t I,
    uint32_t hc,
    cudaStream_t stream)
{
    if (!weights.ready || !d_out || !d_mid_rot_f16 || !d_mid_gsum128 || !d_selected) return false;
    if (I != kFixedDownI || H == 0u || (H & 7u) != 0u || NS == 0u || NS > 16u) return false;
    const uint32_t grid = (H + 15u) / 16u;
    int3_g128_moe_down_reduce_hc_t1_kernel<<<grid, 256u, 0, stream>>>(
        d_out, d_mid_rot_f16, d_mid_gsum128, d_selected, d_weights,
        d_sh_out, d_sh_gate_logit, d_inj,
        weights.d_w0, weights.d_w1, weights.d_w2, weights.d_sz,
        NS, H, hc);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_moe_int3_g128_down_batch(
    float* d_part,
    const __half* d_mid_rot_f16,
    const float* d_mid_gsum128,
    const int32_t* d_active_exp,
    const uint32_t* d_active_off,
    const uint32_t* d_active_flats,
    const uint32_t* d_n_active,
    const float* d_weights,
    const MoeInt3DownLayerPtrs& weights,
    uint32_t T,
    uint32_t NE,
    uint32_t NS,
    uint32_t H,
    uint32_t I,
    cudaStream_t stream)
{
    if (!weights.ready || !d_part || !d_mid_rot_f16 || !d_mid_gsum128) return false;
    if (!d_active_exp || !d_active_off || !d_active_flats || !d_n_active) return false;
    if (I != kFixedDownI || H == 0u || (H & 7u) != 0u || T == 0u || T > 64u || NS == 0u || NS > 16u || NE == 0u) {
        return false;
    }
    const uint32_t max_active = (NE < T * NS) ? NE : (T * NS);
    if (T <= 4u) {
        const dim3 grid((H + 63u) / 64u, max_active, 1u);
        int3_g128_moe_down_batch_kernel<2u><<<grid, 128u, 0, stream>>>(
            d_part, d_mid_rot_f16, d_mid_gsum128,
            d_active_exp, d_active_off, d_active_flats, d_n_active, d_weights,
            weights.d_w0, weights.d_w1, weights.d_w2, weights.d_sz,
            H);
    } else {
        const dim3 grid((H + 127u) / 128u, max_active, 1u);
        int3_g128_moe_down_batch_kernel<4u><<<grid, 128u, 0, stream>>>(
            d_part, d_mid_rot_f16, d_mid_gsum128,
            d_active_exp, d_active_off, d_active_flats, d_n_active, d_weights,
            weights.d_w0, weights.d_w1, weights.d_w2, weights.d_sz,
            H);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_moe_int3_reduce_hc_batch(
    float* d_out,
    const float* d_part,
    const float* d_weights,
    const float* d_sh_out,
    const float* d_sh_gate_logit,
    const float* d_inj,
    uint32_t T,
    uint32_t NS,
    uint32_t H,
    uint32_t hc,
    cudaStream_t stream)
{
    if (!d_out || !d_part || T == 0u || NS == 0u || NS > 16u || H == 0u) return false;
    const dim3 grid((H + 127u) / 128u, T, 1u);
    moe_int3_reduce_hc_batch_kernel<<<grid, 128u, 0, stream>>>(
        d_out, d_part, d_weights, d_sh_out, d_sh_gate_logit, d_inj,
        T, NS, H, hc);
    return cudaGetLastError() == cudaSuccess;
}

} /* namespace qwen4 */
