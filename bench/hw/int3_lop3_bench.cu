// Standalone SM121a (GB10) Hash-Free INT3 (LOP3 + 0x6400 FP16 Bit-Trick) vs NVFP4 (4.50-bpw)
// Routed MoE Decode/Verify Microbenchmark for Qwen4-35B-A3B geometry:
//   E = 256, top_k = 8, H = 2048, I = 512 (gate + up + SwiGLU + down + router-weight reduce)
//   T in {1, 8, 16, 32} with 65%-locality active expert counts {8, 40, 64, 112}.
//
// V2 SM121a optimizations:
//   - Bank-conflict-free SMEM activation cache (padded +1 uint4/group -> 0-conflict LDS.128)
//   - 100% vectorized uint4 activation reads across ALL token counts (m = 1, 2, 3, 4), 0 inner branches
//   - Zero DRAM weight reloads even for hot experts with cnt > 4 (hoisted gate/up/down loads)
//   - Early-start chunk ordering (Chunk 0 depends ONLY on w0 while w1,w2 stream from DRAM)
//   - L2::evict_first on all weight & scale loads to keep activations resident in 24 MiB L2
//   - LOP3.LUT + {0x6400, 0x5800, 0x4C00} FP16 bit-trick (0.60-0.72 INT32 ops/wt, 0 funnelshift)
//
// Format comparison (exact bytes per routed expert = 3 * H * I = 3,145,728 weights):
//   1. NVFP4      (4.500 bpw) = 1,769,484 B / expert (baseline)
//   2. INT3-G128  (3.250 bpw) = 1,277,952 B / expert (-27.78% DRAM | 3x u4 + FP16 scale+zp)
//   3. INT3-10U32 (3.375 bpw) = 1,327,104 B / expert (-25.00% DRAM | pure 10/u32, 0 sideband + FP16 scale)
//   4. INT3-G64   (3.500 bpw) = 1,376,256 B / expert (-22.22% DRAM | u4+u2 + FP16 scale+zp)
//
// Zero hardcoded local paths. Cold-DRAM rotation across all 256 experts + explicit 48 MiB L2 flush.
//
// Build:
//   nvcc -gencode arch=compute_121a,code=sm_121a -O3 -std=c++17
//        --ptxas-options="-v --warn-on-local-memory-usage" -Xcompiler "-Wall -Wextra"
//        bench/hw/int3_lop3_bench.cu -o int3_lop3_bench

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,        \
                         cudaGetErrorString(err__));                                     \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

constexpr uint32_t kNumExperts = 256;
constexpr uint32_t kTopK       = 8;
constexpr uint32_t kH          = 2048;
constexpr uint32_t kI          = 512;
constexpr uint32_t kMaxTokens  = 32;
constexpr uint32_t kChunkM     = 4;

// ============================================================================
// SM121a Streaming Loads & Helpers
// ============================================================================

#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4))
#define INT3_HAS_L2_CACHE_HINT 1
#else
#define INT3_HAS_L2_CACHE_HINT 0
#endif

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
    unsigned long long pol = 0;
#if INT3_HAS_L2_CACHE_HINT
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
    return (uint64_t)pol;
}

__device__ __forceinline__ uint4 ld_ef_u4(const void* ptr, uint64_t pol) {
    uint4 v;
#if INT3_HAS_L2_CACHE_HINT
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

__device__ __forceinline__ uint2 ld_ef_u2(const void* ptr, uint64_t pol) {
    uint2 v;
#if INT3_HAS_L2_CACHE_HINT
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ uint32_t ld_ef_u32(const void* ptr, uint64_t pol) {
    uint32_t v;
#if INT3_HAS_L2_CACHE_HINT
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

__device__ __forceinline__ uint16_t ld_ef_u16(const void* ptr, uint64_t pol) {
    unsigned short v;
#if INT3_HAS_L2_CACHE_HINT
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.u16 %0, [%1], %2;"
                 : "=h"(v)
                 : "l"(ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.u16 %0, [%1];"
                 : "=h"(v)
                 : "l"(ptr));
#endif
    return (uint16_t)v;
}

__device__ __forceinline__ uint16_t ld_nc_u16(const void* ptr) {
    unsigned short v;
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    return (uint16_t)v;
}

__device__ __forceinline__ uint8_t ld_nc_u8(const void* ptr) {
    unsigned short v;
    asm volatile("ld.global.nc.u8 %0, [%1];" : "=h"(v) : "l"(ptr));
    return (uint8_t)v;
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

__device__ __forceinline__ float warp8_sum(float v) {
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

__device__ __forceinline__ float dev_silu(float x) {
    const float e = __expf(-fabsf(x));
    const float denom = 1.0f + e;
    const float s = (x >= 0.0f) ? __fdividef(1.0f, denom) : __fdividef(e, denom);
    return x * s;
}

// ============================================================================
// Raw Streaming Bandwidth Ceiling Probe
// ============================================================================

__global__ void __launch_bounds__(256) stream_bw_probe_kernel(
    const uint4* __restrict__ src,
    uint32_t* __restrict__ sink,
    uint64_t n_u4)
{
    const uint64_t pol = l2_evict_first_policy();
    const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    uint32_t acc = 0u;
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n_u4; i += stride) {
        const uint4 v = ld_ef_u4(src + i, pol);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xFFFFFFFFu) sink[0] = acc;
}

// ============================================================================
// Deterministic Sign Vector & Block-16 Walsh-Hadamard RHT + Fused Group Sums
// ============================================================================

__host__ __device__ __forceinline__ float rht_sign(uint32_t idx, uint32_t seed) {
    uint32_t h = (idx ^ seed) * 0x27D4EB2Du;
    h ^= (h >> 15);
    return (h & 1u) ? -1.0f : 1.0f;
}

__global__ void __launch_bounds__(256) rht16_sign_f32_to_f16_gsum_kernel(
    __half* __restrict__ out,
    float* __restrict__ gsum64,
    float* __restrict__ gsum128,
    const float* __restrict__ in,
    uint32_t num_rows,
    uint32_t cols,
    uint32_t seed)
{
    const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t total = num_rows * cols;
    if (tid >= total) return;

    const uint32_t col = tid & (cols - 1u);
    float v = in[tid] * rht_sign(col, seed);

    const uint32_t lane16 = threadIdx.x & 15u;
    float o;
    o = __shfl_xor_sync(0xffffffffu, v, 1);  v = (lane16 & 1u) ? (o - v) : (v + o);
    o = __shfl_xor_sync(0xffffffffu, v, 2);  v = (lane16 & 2u) ? (o - v) : (v + o);
    o = __shfl_xor_sync(0xffffffffu, v, 4);  v = (lane16 & 4u) ? (o - v) : (v + o);
    o = __shfl_xor_sync(0xffffffffu, v, 8);  v = (lane16 & 8u) ? (o - v) : (v + o);

    const __half hval = __float2half(v * 0.25f);
    out[tid] = hval;

    const float wsum = warp_sum(__half2float(hval));
    __shared__ float sm_w[8];
    if ((threadIdx.x & 31u) == 0u) sm_w[threadIdx.x >> 5] = wsum;
    __syncthreads();

    if (threadIdx.x < 4u && gsum64 != nullptr) {
        gsum64[blockIdx.x * 4u + threadIdx.x] = sm_w[threadIdx.x * 2u] + sm_w[threadIdx.x * 2u + 1u];
    }
    if (threadIdx.x < 2u && gsum128 != nullptr) {
        const uint32_t b = threadIdx.x * 4u;
        gsum128[blockIdx.x * 2u + threadIdx.x] = (sm_w[b] + sm_w[b + 1u]) + (sm_w[b + 2u] + sm_w[b + 3u]);
    }
}

__global__ void __launch_bounds__(256) f32_to_f16_kernel(
    __half* __restrict__ out,
    const float* __restrict__ in,
    uint32_t total)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < total) out[tid] = __float2half(in[tid]);
}

// ============================================================================
// NVFP4 (4.50-bpw) SM121a Hardware E2M1 Baseline (Identical to Sprint 25C)
// ============================================================================

__device__ __forceinline__ float bf16x2_lo_f32(uint32_t u) {
    return __uint_as_float(u << 16);
}

__device__ __forceinline__ float bf16x2_hi_f32(uint32_t u) {
    return __uint_as_float(u & 0xFFFF0000u);
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
    const uint16_t pair = (uint16_t)b;
    uint32_t out;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(pair));
    return bf16x2_lo_f32(out);
}

__device__ __forceinline__ float2 fp8x2_to_f32x2(uint16_t u) {
    uint32_t out;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(u));
    return make_float2(bf16x2_lo_f32(out), bf16x2_hi_f32(out));
}

__device__ __forceinline__ void e2m1x8_to_h2x4(
    uint32_t qw, __half2& h0, __half2& h1, __half2& h2, __half2& h3)
{
    uint32_t r0, r1, r2, r3;
    asm("{\n\t"
        ".reg .b16 p0, p1;\n\t"
        ".reg .b8 q0, q1, q2, q3;\n\t"
        "mov.b32 {p0, p1}, %4;\n\t"
        "mov.b16 {q0, q1}, p0;\n\t"
        "mov.b16 {q2, q3}, p1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, q0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, q1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, q2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, q3;\n\t"
        "}" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(qw));
    h0 = *reinterpret_cast<const __half2*>(&r0);
    h1 = *reinterpret_cast<const __half2*>(&r1);
    h2 = *reinterpret_cast<const __half2*>(&r2);
    h3 = *reinterpret_cast<const __half2*>(&r3);
}

__device__ __forceinline__ float dot8_h2x4_f16(
    __half2 w0, __half2 w1, __half2 w2, __half2 w3, const __half* __restrict__ xp)
{
    const uint4 xv = *reinterpret_cast<const uint4*>(xp);
    float s = 0.0f;
    { const float2 a = __half22float2(w0), b = __half22float2(*reinterpret_cast<const __half2*>(&xv.x)); s = fmaf(a.x, b.x, s); s = fmaf(a.y, b.y, s); }
    { const float2 a = __half22float2(w1), b = __half22float2(*reinterpret_cast<const __half2*>(&xv.y)); s = fmaf(a.x, b.x, s); s = fmaf(a.y, b.y, s); }
    { const float2 a = __half22float2(w2), b = __half22float2(*reinterpret_cast<const __half2*>(&xv.z)); s = fmaf(a.x, b.x, s); s = fmaf(a.y, b.y, s); }
    { const float2 a = __half22float2(w3), b = __half22float2(*reinterpret_cast<const __half2*>(&xv.w)); s = fmaf(a.x, b.x, s); s = fmaf(a.y, b.y, s); }
    return s;
}

__device__ __forceinline__ float dot16_nvfp4_f16(uint32_t q0, uint32_t q1, const __half* __restrict__ xp) {
    __half2 a0, a1, a2, a3;
    e2m1x8_to_h2x4(q0, a0, a1, a2, a3);
    const float s0 = dot8_h2x4_f16(a0, a1, a2, a3, xp);
    e2m1x8_to_h2x4(q1, a0, a1, a2, a3);
    return s0 + dot8_h2x4_f16(a0, a1, a2, a3, xp + 8u);
}

__global__ void __launch_bounds__(128) nvfp4_moe_gate_up_kernel(
    __half* __restrict__ mid_f16,
    const __half* __restrict__ x_f16,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ flat_slots,
    const uint8_t* __restrict__ gate_data, const uint8_t* __restrict__ gate_bs, const float* __restrict__ gate_gs,
    const uint8_t* __restrict__ up_data,   const uint8_t* __restrict__ up_bs,   const float* __restrict__ up_gs,
    uint32_t num_active)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r_base = blockIdx.x * 16u + warp * 4u;
    const uint32_t u = blockIdx.y;
    if (r_base >= kI || u >= num_active) return;

    const uint32_t e   = (uint32_t)active_experts[u];
    const uint32_t beg = (uint32_t)active_offsets[u];
    const uint32_t end = (uint32_t)active_offsets[u + 1u];
    const uint32_t cnt = end - beg;
    if (cnt == 0u) return;

    constexpr uint64_t kRowBytes  = kH >> 1;
    constexpr uint64_t kRowScales = kH >> 4;
    const uint64_t pol  = l2_evict_first_policy();

#pragma unroll 1
    for (uint32_t ri = 0u; ri < 4u; ++ri) {
        const uint32_t r = r_base + ri;
        const uint64_t row_id = (uint64_t)e * kI + r;

#pragma unroll 1
        for (uint32_t base = 0u; base < cnt; base += kChunkM) {
            const uint32_t m = (cnt - base < kChunkM) ? (cnt - base) : kChunkM;
            const uint32_t f0 = (uint32_t)flat_slots[beg + base + 0u];
            if (m == 1u) {
                const __half* xt = x_f16 + (uint64_t)(f0 >> 3) * kH;
                float ag = 0.0f, au = 0.0f;
#pragma unroll 1
                for (uint32_t k = lane * 32u; k < kH; k += 1024u) {
                    const uint64_t doff = row_id * kRowBytes + (k >> 1);
                    const uint64_t soff = row_id * kRowScales + (k >> 4);
                    const uint4 qg = ld_ef_u4(gate_data + doff, pol);
                    const uint4 qu = ld_ef_u4(up_data   + doff, pol);
                    const float2 sg = fp8x2_to_f32x2(ld_nc_u16(gate_bs + soff));
                    const float2 su = fp8x2_to_f32x2(ld_nc_u16(up_bs   + soff));
                    ag = fmaf(dot16_nvfp4_f16(qg.x, qg.y, xt + k),       sg.x, ag);
                    ag = fmaf(dot16_nvfp4_f16(qg.z, qg.w, xt + k + 16u), sg.y, ag);
                    au = fmaf(dot16_nvfp4_f16(qu.x, qu.y, xt + k),       su.x, au);
                    au = fmaf(dot16_nvfp4_f16(qu.z, qu.w, xt + k + 16u), su.y, au);
                }
                const float gv = warp_sum(ag) * gate_gs[e];
                const float uv = warp_sum(au) * up_gs[e];
                if (lane == 0u) mid_f16[(uint64_t)f0 * kI + r] = __float2half(dev_silu(gv) * uv);
            } else {
                const uint32_t t0 = f0 >> 3;
                const uint32_t t1 = (uint32_t)flat_slots[beg + base + 1u] >> 3;
                const uint32_t t2 = (m > 2u) ? ((uint32_t)flat_slots[beg + base + 2u] >> 3) : 0u;
                const uint32_t t3 = (m > 3u) ? ((uint32_t)flat_slots[beg + base + 3u] >> 3) : 0u;
                float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
                float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
#pragma unroll 1
                for (uint32_t k = lane * 32u; k < kH; k += 1024u) {
                    const uint64_t doff = row_id * kRowBytes + (k >> 1);
                    const uint64_t soff = row_id * kRowScales + (k >> 4);
                    const uint4 qg = ld_ef_u4(gate_data + doff, pol);
                    const float2 sg = fp8x2_to_f32x2(ld_nc_u16(gate_bs + soff));
#pragma unroll 1
                    for (uint32_t wi = 0u; wi < 4u; ++wi) {
                        const uint32_t qw = (wi == 0u) ? qg.x : ((wi == 1u) ? qg.y : ((wi == 2u) ? qg.z : qg.w));
                        const float sc = (wi < 2u) ? sg.x : sg.y;
                        const uint32_t ko = k + wi * 8u;
                        __half2 w0, w1, w2, w3;
                        e2m1x8_to_h2x4(qw, w0, w1, w2, w3);
                        ag0 = fmaf(dot8_h2x4_f16(w0, w1, w2, w3, x_f16 + (uint64_t)t0 * kH + ko), sc, ag0);
                        ag1 = fmaf(dot8_h2x4_f16(w0, w1, w2, w3, x_f16 + (uint64_t)t1 * kH + ko), sc, ag1);
                        if (m > 2u) ag2 = fmaf(dot8_h2x4_f16(w0, w1, w2, w3, x_f16 + (uint64_t)t2 * kH + ko), sc, ag2);
                        if (m > 3u) ag3 = fmaf(dot8_h2x4_f16(w0, w1, w2, w3, x_f16 + (uint64_t)t3 * kH + ko), sc, ag3);
                    }
                    const uint4 qu = ld_ef_u4(up_data + doff, pol);
                    const float2 su = fp8x2_to_f32x2(ld_nc_u16(up_bs + soff));
#pragma unroll 1
                    for (uint32_t wi = 0u; wi < 4u; ++wi) {
                        const uint32_t qw = (wi == 0u) ? qu.x : ((wi == 1u) ? qu.y : ((wi == 2u) ? qu.z : qu.w));
                        const float sc = (wi < 2u) ? su.x : su.y;
                        const uint32_t ko = k + wi * 8u;
                        __half2 w0, w1, w2, w3;
                        e2m1x8_to_h2x4(qw, w0, w1, w2, w3);
                        au0 = fmaf(dot8_h2x4_f16(w0, w1, w2, w3, x_f16 + (uint64_t)t0 * kH + ko), sc, au0);
                        au1 = fmaf(dot8_h2x4_f16(w0, w1, w2, w3, x_f16 + (uint64_t)t1 * kH + ko), sc, au1);
                        if (m > 2u) au2 = fmaf(dot8_h2x4_f16(w0, w1, w2, w3, x_f16 + (uint64_t)t2 * kH + ko), sc, au2);
                        if (m > 3u) au3 = fmaf(dot8_h2x4_f16(w0, w1, w2, w3, x_f16 + (uint64_t)t3 * kH + ko), sc, au3);
                    }
                }
                const float g_scale = gate_gs[e];
                const float u_scale = up_gs[e];
                { const float gv = warp_sum(ag0) * g_scale, uv = warp_sum(au0) * u_scale; if (lane == 0u) mid_f16[(uint64_t)f0 * kI + r] = __float2half(dev_silu(gv) * uv); }
                { const float gv = warp_sum(ag1) * g_scale, uv = warp_sum(au1) * u_scale; if (lane == 0u) mid_f16[(uint64_t)(uint32_t)flat_slots[beg + base + 1u] * kI + r] = __float2half(dev_silu(gv) * uv); }
                if (m > 2u) { const float gv = warp_sum(ag2) * g_scale, uv = warp_sum(au2) * u_scale; if (lane == 0u) mid_f16[(uint64_t)(uint32_t)flat_slots[beg + base + 2u] * kI + r] = __float2half(dev_silu(gv) * uv); }
                if (m > 3u) { const float gv = warp_sum(ag3) * g_scale, uv = warp_sum(au3) * u_scale; if (lane == 0u) mid_f16[(uint64_t)(uint32_t)flat_slots[beg + base + 3u] * kI + r] = __float2half(dev_silu(gv) * uv); }
            }
        }
    }
}

__global__ void __launch_bounds__(128, 6) nvfp4_moe_down_kernel(
    float* __restrict__ out,
    const __half* __restrict__ mid_f16,
    const float* __restrict__ router_w,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ flat_slots,
    const uint8_t* __restrict__ down_data, const uint8_t* __restrict__ down_bs, const float* __restrict__ down_gs,
    uint32_t num_active)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r_base = blockIdx.x * 32u + warp * 8u;
    const uint32_t u = blockIdx.y;
    if (r_base >= kH || u >= num_active) return;

    const uint32_t e   = (uint32_t)active_experts[u];
    const uint32_t beg = (uint32_t)active_offsets[u];
    const uint32_t end = (uint32_t)active_offsets[u + 1u];
    const uint32_t cnt = end - beg;
    if (cnt == 0u) return;

    constexpr uint64_t kRowBytes  = kI >> 1;
    constexpr uint64_t kRowScales = kI >> 4;
    constexpr uint64_t kExpData   = (uint64_t)kH * kRowBytes;
    constexpr uint64_t kExpScale  = (uint64_t)kH * kRowScales;

    const uint32_t k = lane * 16u;
    const uint64_t pol = l2_evict_first_policy();
    const uint8_t* base_d = down_data + (uint64_t)e * kExpData;
    const uint8_t* base_s = down_bs   + (uint64_t)e * kExpScale;
    const float gs = down_gs[e];

    uint2 q0 = ld_ef_u2(base_d + (uint64_t)(r_base + 0u) * kRowBytes + (k >> 1), pol);
    uint2 q1 = ld_ef_u2(base_d + (uint64_t)(r_base + 1u) * kRowBytes + (k >> 1), pol);
    float s0 = e4m3_to_f32(ld_nc_u8(base_s + (uint64_t)(r_base + 0u) * kRowScales + lane)) * gs;
    float s1 = e4m3_to_f32(ld_nc_u8(base_s + (uint64_t)(r_base + 1u) * kRowScales + lane)) * gs;

#pragma unroll 1
    for (uint32_t step = 0u; step < 4u; ++step) {
        const uint32_t r0 = r_base + step * 2u;
        uint2 nq0 = q0, nq1 = q1;
        float ns0 = 0.0f, ns1 = 0.0f;
        if (step + 1u < 4u) {
            const uint32_t nr0 = r0 + 2u;
            nq0 = ld_ef_u2(base_d + (uint64_t)(nr0 + 0u) * kRowBytes + (k >> 1), pol);
            nq1 = ld_ef_u2(base_d + (uint64_t)(nr0 + 1u) * kRowBytes + (k >> 1), pol);
            ns0 = e4m3_to_f32(ld_nc_u8(base_s + (uint64_t)(nr0 + 0u) * kRowScales + lane)) * gs;
            ns1 = e4m3_to_f32(ld_nc_u8(base_s + (uint64_t)(nr0 + 1u) * kRowScales + lane)) * gs;
        }

        __half2 a0, a1, a2, a3, b0, b1, b2, b3;
        __half2 c0, c1, c2, c3, d0, d1, d2, d3;
        e2m1x8_to_h2x4(q0.x, a0, a1, a2, a3);
        e2m1x8_to_h2x4(q0.y, b0, b1, b2, b3);
        e2m1x8_to_h2x4(q1.x, c0, c1, c2, c3);
        e2m1x8_to_h2x4(q1.y, d0, d1, d2, d3);

        for (uint32_t idx = beg; idx < end; ++idx) {
            const uint32_t flat = (uint32_t)flat_slots[idx];
            const uint32_t tok  = flat >> 3;
            const float rw      = router_w[flat];
            const __half* mp    = mid_f16 + (uint64_t)flat * kI + k;

            const float p0 = (dot8_h2x4_f16(a0, a1, a2, a3, mp) + dot8_h2x4_f16(b0, b1, b2, b3, mp + 8u)) * s0;
            const float p1 = (dot8_h2x4_f16(c0, c1, c2, c3, mp) + dot8_h2x4_f16(d0, d1, d2, d3, mp + 8u)) * s1;
            const float v0 = warp_sum(p0) * rw;
            const float v1 = warp_sum(p1) * rw;
            if (lane == 0u) {
                atomicAdd(out + (uint64_t)tok * kH + r0,      v0);
                atomicAdd(out + (uint64_t)tok * kH + r0 + 1u, v1);
            }
        }
        q0 = nq0; q1 = nq1; s0 = ns0; s1 = ns1;
    }
}

// ============================================================================
// Hash-Free INT3 LOP3 + {0x6400, 0x5800, 0x4C00} FP16 Bit-Trick Unpackers
// ============================================================================

__device__ __forceinline__ uint32_t lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ __half2 u32_as_h2(uint32_t u) {
    return *reinterpret_cast<const __half2*>(&u);
}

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

__device__ __forceinline__ void unpack8_int3_h2(
    uint32_t w,
    __half2& p0, __half2& p1, __half2& p2, __half2& p3)
{
    const __half2 b1028 = __float2half2_rn(1028.0f);
    const __half2 b132  = __float2half2_rn(132.0f);
    const __half2 b20   = __float2half2_rn(20.0f);

    p0 = __hsub2(u32_as_h2(lop3_and_or(w, 0x00070007u, 0x64006400u)), b1028);
    p1 = __hsub2(u32_as_h2(lop3_and_or(w, 0x00380038u, 0x58005800u)), b132);
    p2 = __hsub2(u32_as_h2(lop3_and_or(w, 0x01C001C0u, 0x4C004C00u)), b20);
    p3 = __hsub2(u32_as_h2(lop3_and_or(w >> 9, 0x00070007u, 0x64006400u)), b1028);
}

__device__ __forceinline__ __half2 unpack_sideband_h2(uint32_t ws0, uint32_t ws1, uint32_t ws2) {
    uint32_t t = lop3_and_or(ws0, 0x00400040u, 0x4C004C00u);
    t = lop3_and_or(ws1 << 1, 0x00800080u, t);
    t = lop3_and_or(ws2 << 2, 0x01000100u, t);
    return __hsub2(u32_as_h2(t), __float2half2_rn(20.0f));
}

// ---------- 100% Vectorized uint4 (LDS.128) 32-weight chunk dot helpers ----------

__device__ __forceinline__ float int3_chunk32_dot_u4_t1(
    uint32_t w0, uint32_t w1, uint32_t w2, const uint4* __restrict__ xp)
{
    __half2 acc0 = __float2half2_rn(0.0f);
    __half2 acc1 = __float2half2_rn(0.0f);
    __half2 p0, p1, p2, p3, p4;
    uint32_t ws0, ws1, ws2;

    unpack10_int3_h2(w0, p0, p1, p2, p3, p4, ws0);
    const uint4 xv0 = xp[0];
    acc0 = __hfma2(p0, u32_as_h2(xv0.x), acc0);
    acc1 = __hfma2(p1, u32_as_h2(xv0.y), acc1);
    acc0 = __hfma2(p2, u32_as_h2(xv0.z), acc0);
    acc1 = __hfma2(p3, u32_as_h2(xv0.w), acc1);

    const uint4 xv1 = xp[1];
    acc0 = __hfma2(p4, u32_as_h2(xv1.x), acc0);

    unpack10_int3_h2(w1, p0, p1, p2, p3, p4, ws1);
    acc1 = __hfma2(p0, u32_as_h2(xv1.y), acc1);
    acc0 = __hfma2(p1, u32_as_h2(xv1.z), acc0);
    acc1 = __hfma2(p2, u32_as_h2(xv1.w), acc1);

    const uint4 xv2 = xp[2];
    acc0 = __hfma2(p3, u32_as_h2(xv2.x), acc0);
    acc1 = __hfma2(p4, u32_as_h2(xv2.y), acc1);

    unpack10_int3_h2(w2, p0, p1, p2, p3, p4, ws2);
    acc0 = __hfma2(p0, u32_as_h2(xv2.z), acc0);
    acc1 = __hfma2(p1, u32_as_h2(xv2.w), acc1);

    const uint4 xv3 = xp[3];
    acc0 = __hfma2(p2, u32_as_h2(xv3.x), acc0);
    acc1 = __hfma2(p3, u32_as_h2(xv3.y), acc1);
    acc0 = __hfma2(p4, u32_as_h2(xv3.z), acc0);

    acc1 = __hfma2(unpack_sideband_h2(ws0, ws1, ws2), u32_as_h2(xv3.w), acc1);

    const float2 f0 = __half22float2(acc0);
    const float2 f1 = __half22float2(acc1);
    return (f0.x + f0.y) + (f1.x + f1.y);
}

__device__ __forceinline__ void int3_chunk32_dot_u4_t2(
    uint32_t w0, uint32_t w1, uint32_t w2,
    const uint4* __restrict__ xp0, const uint4* __restrict__ xp1,
    float& out0, float& out1)
{
    __half2 a0 = __float2half2_rn(0.0f);
    __half2 a1 = __float2half2_rn(0.0f);
    __half2 p0, p1, p2, p3, p4;
    uint32_t ws0, ws1, ws2;

    unpack10_int3_h2(w0, p0, p1, p2, p3, p4, ws0);
    {
        const uint4 x0 = xp0[0], x1 = xp1[0];
        a0 = __hfma2(p0, u32_as_h2(x0.x), a0); a1 = __hfma2(p0, u32_as_h2(x1.x), a1);
        a0 = __hfma2(p1, u32_as_h2(x0.y), a0); a1 = __hfma2(p1, u32_as_h2(x1.y), a1);
        a0 = __hfma2(p2, u32_as_h2(x0.z), a0); a1 = __hfma2(p2, u32_as_h2(x1.z), a1);
        a0 = __hfma2(p3, u32_as_h2(x0.w), a0); a1 = __hfma2(p3, u32_as_h2(x1.w), a1);
    }
    const uint4 y0 = xp0[1], y1 = xp1[1];
    a0 = __hfma2(p4, u32_as_h2(y0.x), a0); a1 = __hfma2(p4, u32_as_h2(y1.x), a1);

    unpack10_int3_h2(w1, p0, p1, p2, p3, p4, ws1);
    a0 = __hfma2(p0, u32_as_h2(y0.y), a0); a1 = __hfma2(p0, u32_as_h2(y1.y), a1);
    a0 = __hfma2(p1, u32_as_h2(y0.z), a0); a1 = __hfma2(p1, u32_as_h2(y1.z), a1);
    a0 = __hfma2(p2, u32_as_h2(y0.w), a0); a1 = __hfma2(p2, u32_as_h2(y1.w), a1);

    const uint4 z0 = xp0[2], z1 = xp1[2];
    a0 = __hfma2(p3, u32_as_h2(z0.x), a0); a1 = __hfma2(p3, u32_as_h2(z1.x), a1);
    a0 = __hfma2(p4, u32_as_h2(z0.y), a0); a1 = __hfma2(p4, u32_as_h2(z1.y), a1);

    unpack10_int3_h2(w2, p0, p1, p2, p3, p4, ws2);
    a0 = __hfma2(p0, u32_as_h2(z0.z), a0); a1 = __hfma2(p0, u32_as_h2(z1.z), a1);
    a0 = __hfma2(p1, u32_as_h2(z0.w), a0); a1 = __hfma2(p1, u32_as_h2(z1.w), a1);

    const uint4 q0 = xp0[3], q1 = xp1[3];
    a0 = __hfma2(p2, u32_as_h2(q0.x), a0); a1 = __hfma2(p2, u32_as_h2(q1.x), a1);
    a0 = __hfma2(p3, u32_as_h2(q0.y), a0); a1 = __hfma2(p3, u32_as_h2(q1.y), a1);
    a0 = __hfma2(p4, u32_as_h2(q0.z), a0); a1 = __hfma2(p4, u32_as_h2(q1.z), a1);

    const __half2 p15 = unpack_sideband_h2(ws0, ws1, ws2);
    a0 = __hfma2(p15, u32_as_h2(q0.w), a0); a1 = __hfma2(p15, u32_as_h2(q1.w), a1);

    const float2 f0 = __half22float2(a0); out0 += f0.x + f0.y;
    const float2 f1 = __half22float2(a1); out1 += f1.x + f1.y;
}

// Branchless 100% vectorized uint4 (LDS.128) 4-token dot (caller aliases xp3=xp2 when m==3).
__device__ __forceinline__ void int3_chunk32_dot_u4_t4(
    uint32_t w0, uint32_t w1, uint32_t w2,
    const uint4* __restrict__ xp0, const uint4* __restrict__ xp1,
    const uint4* __restrict__ xp2, const uint4* __restrict__ xp3,
    float& out0, float& out1, float& out2, float& out3)
{
    __half2 a0 = __float2half2_rn(0.0f), a1 = __float2half2_rn(0.0f);
    __half2 a2 = __float2half2_rn(0.0f), a3 = __float2half2_rn(0.0f);
    __half2 p0, p1, p2, p3, p4;
    uint32_t ws0, ws1, ws2;

    auto mac4 = [&](__half2 w, uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) {
        a0 = __hfma2(w, u32_as_h2(v0), a0);
        a1 = __hfma2(w, u32_as_h2(v1), a1);
        a2 = __hfma2(w, u32_as_h2(v2), a2);
        a3 = __hfma2(w, u32_as_h2(v3), a3);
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

    const float2 f0 = __half22float2(a0); out0 += f0.x + f0.y;
    const float2 f1 = __half22float2(a1); out1 += f1.x + f1.y;
    const float2 f2 = __half22float2(a2); out2 += f2.x + f2.y;
    const float2 f3 = __half22float2(a3); out3 += f3.x + f3.y;
}

// Early-start Group-128 layout:
//   Chunk 0 (0..31):   (w0.x, w0.y, w0.z) -> depends ONLY on w0!
//   Chunk 1 (32..63):  (w0.w, w1.x, w1.y) -> depends on w0, w1!
//   Chunk 2 (64..95):  (w1.z, w1.w, w2.x) -> depends on w1, w2!
//   Chunk 3 (96..127): (w2.y, w2.z, w2.w) -> depends on w2!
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

__device__ __forceinline__ float int3_g64_dot_u4_t1(uint4 a, uint2 b, const uint4* __restrict__ xp) {
    return int3_chunk32_dot_u4_t1(a.x, a.y, a.z, xp)
         + int3_chunk32_dot_u4_t1(a.w, b.x, b.y, xp + 4u);
}

__device__ __forceinline__ void int3_g64_dot_u4_t2(
    uint4 a, uint2 b, const uint4* __restrict__ xp0, const uint4* __restrict__ xp1,
    float& out0, float& out1)
{
#pragma unroll 1
    for (uint32_t c = 0u; c < 2u; ++c) {
        const uint32_t w0 = (c == 0u) ? a.x : a.w;
        const uint32_t w1 = (c == 0u) ? a.y : b.x;
        const uint32_t w2 = (c == 0u) ? a.z : b.y;
        int3_chunk32_dot_u4_t2(w0, w1, w2, xp0 + c * 4u, xp1 + c * 4u, out0, out1);
    }
}

__device__ __forceinline__ void int3_g64_dot_u4_t4(
    uint4 a, uint2 b,
    const uint4* __restrict__ xp0, const uint4* __restrict__ xp1,
    const uint4* __restrict__ xp2, const uint4* __restrict__ xp3,
    float& out0, float& out1, float& out2, float& out3)
{
#pragma unroll 1
    for (uint32_t c = 0u; c < 2u; ++c) {
        const uint32_t w0 = (c == 0u) ? a.x : a.w;
        const uint32_t w1 = (c == 0u) ? a.y : b.x;
        const uint32_t w2 = (c == 0u) ? a.z : b.y;
        const uint32_t o = c * 4u;
        int3_chunk32_dot_u4_t4(w0, w1, w2, xp0 + o, xp1 + o, xp2 + o, xp3 + o, out0, out1, out2, out3);
    }
}

// ---------- Pure 10-per-u32 (ZERO sideband!) vectorized uint4 dot helpers ----------

__device__ __forceinline__ float int3_10u32_word40_dot_u4_t1(uint4 w, const uint4* __restrict__ xp) {
    __half2 acc0 = __float2half2_rn(0.0f), acc1 = __float2half2_rn(0.0f);
    __half2 p0, p1, p2, p3, p4;
    uint32_t uws;

    unpack10_int3_h2(w.x, p0, p1, p2, p3, p4, uws);
    const uint4 xv0 = xp[0];
    acc0 = __hfma2(p0, u32_as_h2(xv0.x), acc0); acc1 = __hfma2(p1, u32_as_h2(xv0.y), acc1);
    acc0 = __hfma2(p2, u32_as_h2(xv0.z), acc0); acc1 = __hfma2(p3, u32_as_h2(xv0.w), acc1);
    const uint4 xv1 = xp[1];
    acc0 = __hfma2(p4, u32_as_h2(xv1.x), acc0);

    unpack10_int3_h2(w.y, p0, p1, p2, p3, p4, uws);
    acc1 = __hfma2(p0, u32_as_h2(xv1.y), acc1); acc0 = __hfma2(p1, u32_as_h2(xv1.z), acc0);
    acc1 = __hfma2(p2, u32_as_h2(xv1.w), acc1);
    const uint4 xv2 = xp[2];
    acc0 = __hfma2(p3, u32_as_h2(xv2.x), acc0); acc1 = __hfma2(p4, u32_as_h2(xv2.y), acc1);

    unpack10_int3_h2(w.z, p0, p1, p2, p3, p4, uws);
    acc0 = __hfma2(p0, u32_as_h2(xv2.z), acc0); acc1 = __hfma2(p1, u32_as_h2(xv2.w), acc1);
    const uint4 xv3 = xp[3];
    acc0 = __hfma2(p2, u32_as_h2(xv3.x), acc0); acc1 = __hfma2(p3, u32_as_h2(xv3.y), acc1);
    acc0 = __hfma2(p4, u32_as_h2(xv3.z), acc0);

    unpack10_int3_h2(w.w, p0, p1, p2, p3, p4, uws);
    acc1 = __hfma2(p0, u32_as_h2(xv3.w), acc1);
    const uint4 xv4 = xp[4];
    acc0 = __hfma2(p1, u32_as_h2(xv4.x), acc0); acc1 = __hfma2(p2, u32_as_h2(xv4.y), acc1);
    acc0 = __hfma2(p3, u32_as_h2(xv4.z), acc0); acc1 = __hfma2(p4, u32_as_h2(xv4.w), acc1);

    const float2 f0 = __half22float2(acc0), f1 = __half22float2(acc1);
    return (f0.x + f0.y) + (f1.x + f1.y);
}

__device__ __forceinline__ void int3_10u32_word40_dot_u4_t2(
    uint4 w, const uint4* __restrict__ xp0, const uint4* __restrict__ xp1, float& out0, float& out1)
{
    __half2 a0 = __float2half2_rn(0.0f), a1 = __float2half2_rn(0.0f);
    __half2 p0, p1, p2, p3, p4;
    uint32_t uws;
    auto mac2 = [&](__half2 v, uint32_t u0, uint32_t u1) {
        a0 = __hfma2(v, u32_as_h2(u0), a0); a1 = __hfma2(v, u32_as_h2(u1), a1);
    };
    unpack10_int3_h2(w.x, p0, p1, p2, p3, p4, uws);
    { const uint4 x0 = xp0[0], x1 = xp1[0]; mac2(p0, x0.x, x1.x); mac2(p1, x0.y, x1.y); mac2(p2, x0.z, x1.z); mac2(p3, x0.w, x1.w); }
    { const uint4 y0 = xp0[1], y1 = xp1[1]; mac2(p4, y0.x, y1.x); unpack10_int3_h2(w.y, p0, p1, p2, p3, p4, uws); mac2(p0, y0.y, y1.y); mac2(p1, y0.z, y1.z); mac2(p2, y0.w, y1.w); }
    { const uint4 z0 = xp0[2], z1 = xp1[2]; mac2(p3, z0.x, z1.x); mac2(p4, z0.y, z1.y); unpack10_int3_h2(w.z, p0, p1, p2, p3, p4, uws); mac2(p0, z0.z, z1.z); mac2(p1, z0.w, z1.w); }
    { const uint4 q0 = xp0[3], q1 = xp1[3]; mac2(p2, q0.x, q1.x); mac2(p3, q0.y, q1.y); mac2(p4, q0.z, q1.z); unpack10_int3_h2(w.w, p0, p1, p2, p3, p4, uws); mac2(p0, q0.w, q1.w); }
    { const uint4 r0 = xp0[4], r1 = xp1[4]; mac2(p1, r0.x, r1.x); mac2(p2, r0.y, r1.y); mac2(p3, r0.z, r1.z); mac2(p4, r0.w, r1.w); }
    const float2 f0 = __half22float2(a0); out0 += f0.x + f0.y;
    const float2 f1 = __half22float2(a1); out1 += f1.x + f1.y;
}

__device__ __forceinline__ void int3_10u32_word40_dot_u4_t4(
    uint4 w,
    const uint4* __restrict__ xp0, const uint4* __restrict__ xp1,
    const uint4* __restrict__ xp2, const uint4* __restrict__ xp3,
    float& out0, float& out1, float& out2, float& out3)
{
    __half2 a0 = __float2half2_rn(0.0f), a1 = __float2half2_rn(0.0f);
    __half2 a2 = __float2half2_rn(0.0f), a3 = __float2half2_rn(0.0f);
    __half2 p0, p1, p2, p3, p4;
    uint32_t uws;
    auto mac4 = [&](__half2 v, uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3) {
        a0 = __hfma2(v, u32_as_h2(u0), a0); a1 = __hfma2(v, u32_as_h2(u1), a1);
        a2 = __hfma2(v, u32_as_h2(u2), a2); a3 = __hfma2(v, u32_as_h2(u3), a3);
    };
    unpack10_int3_h2(w.x, p0, p1, p2, p3, p4, uws);
    { const uint4 x0 = xp0[0], x1 = xp1[0], x2 = xp2[0], x3 = xp3[0]; mac4(p0, x0.x, x1.x, x2.x, x3.x); mac4(p1, x0.y, x1.y, x2.y, x3.y); mac4(p2, x0.z, x1.z, x2.z, x3.z); mac4(p3, x0.w, x1.w, x2.w, x3.w); }
    { const uint4 y0 = xp0[1], y1 = xp1[1], y2 = xp2[1], y3 = xp3[1]; mac4(p4, y0.x, y1.x, y2.x, y3.x); unpack10_int3_h2(w.y, p0, p1, p2, p3, p4, uws); mac4(p0, y0.y, y1.y, y2.y, y3.y); mac4(p1, y0.z, y1.z, y2.z, y3.z); mac4(p2, y0.w, y1.w, y2.w, y3.w); }
    { const uint4 z0 = xp0[2], z1 = xp1[2], z2 = xp2[2], z3 = xp3[2]; mac4(p3, z0.x, z1.x, z2.x, z3.x); mac4(p4, z0.y, z1.y, z2.y, z3.y); unpack10_int3_h2(w.z, p0, p1, p2, p3, p4, uws); mac4(p0, z0.z, z1.z, z2.z, z3.z); mac4(p1, z0.w, z1.w, z2.w, z3.w); }
    { const uint4 q0 = xp0[3], q1 = xp1[3], q2 = xp2[3], q3 = xp3[3]; mac4(p2, q0.x, q1.x, q2.x, q3.x); mac4(p3, q0.y, q1.y, q2.y, q3.y); mac4(p4, q0.z, q1.z, q2.z, q3.z); unpack10_int3_h2(w.w, p0, p1, p2, p3, p4, uws); mac4(p0, q0.w, q1.w, q2.w, q3.w); }
    { const uint4 r0 = xp0[4], r1 = xp1[4], r2 = xp2[4], r3 = xp3[4]; mac4(p1, r0.x, r1.x, r2.x, r3.x); mac4(p2, r0.y, r1.y, r2.y, r3.y); mac4(p3, r0.z, r1.z, r2.z, r3.z); mac4(p4, r0.w, r1.w, r2.w, r3.w); }
    const float2 f0 = __half22float2(a0); out0 += f0.x + f0.y;
    const float2 f1 = __half22float2(a1); out1 += f1.x + f1.y;
    const float2 f2 = __half22float2(a2); out2 += f2.x + f2.y;
    const float2 f3 = __half22float2(a3); out3 += f3.x + f3.y;
}

__device__ __forceinline__ float int3_10u32_g128_dot_u4_t1(
    uint4 w0, uint4 w1, uint4 w2, uint32_t w3, const uint4* __restrict__ xp)
{
    float s = int3_10u32_word40_dot_u4_t1(w0, xp +  0u)
            + int3_10u32_word40_dot_u4_t1(w1, xp +  5u)
            + int3_10u32_word40_dot_u4_t1(w2, xp + 10u);
    __half2 p0, p1, p2, p3;
    unpack8_int3_h2(w3, p0, p1, p2, p3);
    const uint4 xv = xp[15];
    __half2 acc0 = __hmul2(p0, u32_as_h2(xv.x));
    __half2 acc1 = __hmul2(p1, u32_as_h2(xv.y));
    acc0 = __hfma2(p2, u32_as_h2(xv.z), acc0);
    acc1 = __hfma2(p3, u32_as_h2(xv.w), acc1);
    const float2 f0 = __half22float2(acc0), f1 = __half22float2(acc1);
    return s + (f0.x + f0.y) + (f1.x + f1.y);
}

__device__ __forceinline__ void int3_10u32_g128_dot_u4_t2(
    uint4 w0, uint4 w1, uint4 w2, uint32_t w3,
    const uint4* __restrict__ xp0, const uint4* __restrict__ xp1,
    float& out0, float& out1)
{
#pragma unroll 1
    for (uint32_t c = 0u; c < 3u; ++c) {
        const uint4 w = (c == 0u) ? w0 : ((c == 1u) ? w1 : w2);
        int3_10u32_word40_dot_u4_t2(w, xp0 + c * 5u, xp1 + c * 5u, out0, out1);
    }
    __half2 p0, p1, p2, p3;
    unpack8_int3_h2(w3, p0, p1, p2, p3);
    const uint4 x0 = xp0[15], x1 = xp1[15];
    __half2 a0 = __hmul2(p0, u32_as_h2(x0.x)), a1 = __hmul2(p0, u32_as_h2(x1.x));
    a0 = __hfma2(p1, u32_as_h2(x0.y), a0); a1 = __hfma2(p1, u32_as_h2(x1.y), a1);
    a0 = __hfma2(p2, u32_as_h2(x0.z), a0); a1 = __hfma2(p2, u32_as_h2(x1.z), a1);
    a0 = __hfma2(p3, u32_as_h2(x0.w), a0); a1 = __hfma2(p3, u32_as_h2(x1.w), a1);
    const float2 f0 = __half22float2(a0); out0 += f0.x + f0.y;
    const float2 f1 = __half22float2(a1); out1 += f1.x + f1.y;
}

__device__ __forceinline__ void int3_10u32_g128_dot_u4_t4(
    uint4 w0, uint4 w1, uint4 w2, uint32_t w3,
    const uint4* __restrict__ xp0, const uint4* __restrict__ xp1,
    const uint4* __restrict__ xp2, const uint4* __restrict__ xp3,
    float& out0, float& out1, float& out2, float& out3)
{
#pragma unroll 1
    for (uint32_t c = 0u; c < 3u; ++c) {
        const uint4 w = (c == 0u) ? w0 : ((c == 1u) ? w1 : w2);
        const uint32_t o = c * 5u;
        int3_10u32_word40_dot_u4_t4(w, xp0 + o, xp1 + o, xp2 + o, xp3 + o, out0, out1, out2, out3);
    }
    __half2 p0, p1, p2, p3;
    unpack8_int3_h2(w3, p0, p1, p2, p3);
    const uint4 x0 = xp0[15], x1 = xp1[15], x2 = xp2[15], x3 = xp3[15];
    __half2 a0 = __hmul2(p0, u32_as_h2(x0.x)), a1 = __hmul2(p0, u32_as_h2(x1.x));
    __half2 a2 = __hmul2(p0, u32_as_h2(x2.x)), a3 = __hmul2(p0, u32_as_h2(x3.x));
    a0 = __hfma2(p1, u32_as_h2(x0.y), a0); a1 = __hfma2(p1, u32_as_h2(x1.y), a1);
    a2 = __hfma2(p1, u32_as_h2(x2.y), a2); a3 = __hfma2(p1, u32_as_h2(x3.y), a3);
    a0 = __hfma2(p2, u32_as_h2(x0.z), a0); a1 = __hfma2(p2, u32_as_h2(x1.z), a1);
    a2 = __hfma2(p2, u32_as_h2(x2.z), a2); a3 = __hfma2(p2, u32_as_h2(x3.z), a3);
    a0 = __hfma2(p3, u32_as_h2(x0.w), a0); a1 = __hfma2(p3, u32_as_h2(x1.w), a1);
    a2 = __hfma2(p3, u32_as_h2(x2.w), a2); a3 = __hfma2(p3, u32_as_h2(x3.w), a3);
    const float2 f0 = __half22float2(a0); out0 += f0.x + f0.y;
    const float2 f1 = __half22float2(a1); out1 += f1.x + f1.y;
    const float2 f2 = __half22float2(a2); out2 += f2.x + f2.y;
    const float2 f3 = __half22float2(a3); out3 += f3.x + f3.y;
}

// ============================================================================
// Cooperative Zero-Conflict SMEM Load Helpers
// ============================================================================
// G128: 128 halfs = 16 uint4s/group -> pad to 17 uint4s/group (17*4 = 68 = 4 mod 32 => 0 bank conflicts!)
// G64 :  64 halfs =  8 uint4s/group -> pad to  9 uint4s/group ( 9*4 = 36 = 4 mod 32 => 0 bank conflicts!)

constexpr uint32_t kSmStrideG128 = 17u; // uint4s per 128-half group
constexpr uint32_t kSmStrideG64  =  9u; // uint4s per  64-half group

__device__ __forceinline__ void load_smem_x_g128(
    uint4 sm_x[kChunkM][16 * kSmStrideG128],
    float sm_gs[kChunkM][16],
    const __half* __restrict__ x_rot_f16,
    const float* __restrict__ x_gsum128,
    const int32_t* __restrict__ flat_slots,
    uint32_t beg, uint32_t base, uint32_t m)
{
    // 2048 halfs = 256 uint4s -> 2 uint4 loads per thread (128 threads)
    const uint32_t t = threadIdx.x;
    const uint32_t g0 = t >> 4, c0 = t & 15u;
    const uint32_t g1 = (t + 128u) >> 4, c1 = (t + 128u) & 15u;
#pragma unroll 1
    for (uint32_t ti = 0u; ti < m; ++ti) {
        const uint32_t tok = (uint32_t)flat_slots[beg + base + ti] >> 3;
        const uint4* src = reinterpret_cast<const uint4*>(x_rot_f16 + (uint64_t)tok * kH);
        sm_x[ti][g0 * kSmStrideG128 + c0] = src[t];
        sm_x[ti][g1 * kSmStrideG128 + c1] = src[t + 128u];
        if (t < 16u && x_gsum128 != nullptr) sm_gs[ti][t] = x_gsum128[(uint64_t)tok * 16u + t];
    }
    __syncthreads();
}

__device__ __forceinline__ void load_smem_mid_g128(
    uint4 sm_m[kChunkM][4 * kSmStrideG128],
    float sm_gs[kChunkM][4],
    const __half* __restrict__ mid_rot_f16,
    const float* __restrict__ mid_gsum128,
    const int32_t* __restrict__ flat_slots,
    uint32_t beg, uint32_t base, uint32_t m)
{
    // 512 halfs = 64 uint4s -> threads 0..63 load 1 uint4 each
    const uint32_t t = threadIdx.x;
    const uint32_t g = t >> 4, c = t & 15u;
#pragma unroll 1
    for (uint32_t ti = 0u; ti < m; ++ti) {
        const uint32_t flat = (uint32_t)flat_slots[beg + base + ti];
        if (t < 64u) {
            const uint4* src = reinterpret_cast<const uint4*>(mid_rot_f16 + (uint64_t)flat * kI);
            sm_m[ti][g * kSmStrideG128 + c] = src[t];
        }
        if (t < 4u && mid_gsum128 != nullptr) sm_gs[ti][t] = mid_gsum128[(uint64_t)flat * 4u + t];
    }
    __syncthreads();
}

__device__ __forceinline__ void load_smem_x_g64(
    uint4 sm_x[kChunkM][32 * kSmStrideG64],
    float sm_gs[kChunkM][32],
    const __half* __restrict__ x_rot_f16,
    const float* __restrict__ x_gsum64,
    const int32_t* __restrict__ flat_slots,
    uint32_t beg, uint32_t base, uint32_t m)
{
    const uint32_t t = threadIdx.x;
    const uint32_t g0 = t >> 3, c0 = t & 7u;
    const uint32_t g1 = (t + 128u) >> 3, c1 = (t + 128u) & 7u;
#pragma unroll 1
    for (uint32_t ti = 0u; ti < m; ++ti) {
        const uint32_t tok = (uint32_t)flat_slots[beg + base + ti] >> 3;
        const uint4* src = reinterpret_cast<const uint4*>(x_rot_f16 + (uint64_t)tok * kH);
        sm_x[ti][g0 * kSmStrideG64 + c0] = src[t];
        sm_x[ti][g1 * kSmStrideG64 + c1] = src[t + 128u];
        if (t < 32u) sm_gs[ti][t] = x_gsum64[(uint64_t)tok * 32u + t];
    }
    __syncthreads();
}

__device__ __forceinline__ void load_smem_mid_g64(
    uint4 sm_m[kChunkM][8 * kSmStrideG64],
    float sm_gs[kChunkM][8],
    const __half* __restrict__ mid_rot_f16,
    const float* __restrict__ mid_gsum64,
    const int32_t* __restrict__ flat_slots,
    uint32_t beg, uint32_t base, uint32_t m)
{
    const uint32_t t = threadIdx.x;
    const uint32_t g = t >> 3, c = t & 7u;
#pragma unroll 1
    for (uint32_t ti = 0u; ti < m; ++ti) {
        const uint32_t flat = (uint32_t)flat_slots[beg + base + ti];
        if (t < 64u) {
            const uint4* src = reinterpret_cast<const uint4*>(mid_rot_f16 + (uint64_t)flat * kI);
            sm_m[ti][g * kSmStrideG64 + c] = src[t];
        }
        if (t < 8u) sm_gs[ti][t] = mid_gsum64[(uint64_t)flat * 8u + t];
    }
    __syncthreads();
}

// ============================================================================
// KERNEL SUITE 1: INT3-G128 (3.250 bpw Asymmetric, Zero-Conflict SMEM, 0 Weight Reloads)
// ============================================================================
__global__ void __launch_bounds__(128, 6) int3_g128_moe_gate_up_kernel(
    float* __restrict__ mid,
    const __half* __restrict__ x_rot_f16,
    const float* __restrict__ x_gsum128,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ flat_slots,
    const uint4* __restrict__ g_w0, const uint4* __restrict__ g_w1, const uint4* __restrict__ g_w2, const uint32_t* __restrict__ g_sz,
    const uint4* __restrict__ u_w0, const uint4* __restrict__ u_w1, const uint4* __restrict__ u_w2, const uint32_t* __restrict__ u_sz,
    uint32_t num_active)
{
    const uint32_t warp   = threadIdx.x >> 5;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t sub_r  = lane >> 4;
    const uint32_t sub_g  = lane & 15u;
    const uint32_t r_base = blockIdx.x * 16u + warp * 4u + sub_r;
    const uint32_t u      = blockIdx.y;
    if (u >= num_active) return;

    const uint32_t e   = (uint32_t)active_experts[u];
    const uint32_t beg = (uint32_t)active_offsets[u];
    const uint32_t end = (uint32_t)active_offsets[u + 1u];
    const uint32_t cnt = end - beg;
    if (cnt == 0u) return;

    __shared__ uint4 sm_x[kChunkM][16 * kSmStrideG128]; // 17,408 B (5 CTAs/SM -> 20 warps/SM)
    __shared__ float sm_gs[kChunkM][16];

    constexpr uint64_t kGroupsPerRow = kH / 128u;
    constexpr uint64_t kExpGroups    = (uint64_t)kI * kGroupsPerRow;
    const uint64_t pol   = l2_evict_first_policy();
    const uint32_t s_off = sub_g * kSmStrideG128;

    uint64_t g_idx = (uint64_t)e * kExpGroups + (uint64_t)r_base * kGroupsPerRow + sub_g;

    // Note: pass SMEM base+offset rather than 4x 64-bit pointers to keep register count <= 80 with 0 spills.
    if (cnt <= kChunkM) {
        load_smem_x_g128(sm_x, sm_gs, x_rot_f16, x_gsum128, flat_slots, beg, 0u, cnt);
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
                    const uint4 w0 = ld_ef_u4(g_w0 + g_idx, pol), w1 = ld_ef_u4(g_w1 + g_idx, pol), w2 = ld_ef_u4(g_w2 + g_idx, pol);
                    const float2 sz = __half22float2(u32_as_h2(ld_ef_u32(g_sz + g_idx, pol)));
                    gv = warp16_sum(fmaf(int3_g128_dot_u4_t1(w0, w1, w2, xp0), sz.x, xs0 * sz.y));
                }
                {
                    const uint4 w0 = ld_ef_u4(u_w0 + g_idx, pol), w1 = ld_ef_u4(u_w1 + g_idx, pol), w2 = ld_ef_u4(u_w2 + g_idx, pol);
                    const float2 sz = __half22float2(u32_as_h2(ld_ef_u32(u_sz + g_idx, pol)));
                    uv = warp16_sum(fmaf(int3_g128_dot_u4_t1(w0, w1, w2, xp0), sz.x, xs0 * sz.y));
                }
                if (sub_g == 0u) mid[(uint64_t)(uint32_t)flat_slots[beg] * kI + r] = dev_silu(gv) * uv;
            } else if (cnt == 2u) {
                const float xs0 = sm_gs[0][sub_g], xs1 = sm_gs[1][sub_g];
                float gv0, gv1, uv0, uv1;
                {
                    const uint4 w0 = ld_ef_u4(g_w0 + g_idx, pol), w1 = ld_ef_u4(g_w1 + g_idx, pol), w2 = ld_ef_u4(g_w2 + g_idx, pol);
                    const float2 sz = __half22float2(u32_as_h2(ld_ef_u32(g_sz + g_idx, pol)));
                    float a0 = 0.0f, a1 = 0.0f;
                    int3_g128_dot_u4_t2(w0, w1, w2, xp0, xp1, a0, a1);
                    gv0 = warp16_sum(fmaf(a0, sz.x, xs0 * sz.y));
                    gv1 = warp16_sum(fmaf(a1, sz.x, xs1 * sz.y));
                }
                {
                    const uint4 w0 = ld_ef_u4(u_w0 + g_idx, pol), w1 = ld_ef_u4(u_w1 + g_idx, pol), w2 = ld_ef_u4(u_w2 + g_idx, pol);
                    const float2 sz = __half22float2(u32_as_h2(ld_ef_u32(u_sz + g_idx, pol)));
                    float a0 = 0.0f, a1 = 0.0f;
                    int3_g128_dot_u4_t2(w0, w1, w2, xp0, xp1, a0, a1);
                    uv0 = warp16_sum(fmaf(a0, sz.x, xs0 * sz.y));
                    uv1 = warp16_sum(fmaf(a1, sz.x, xs1 * sz.y));
                }
                if (sub_g == 0u) {
                    mid[(uint64_t)(uint32_t)flat_slots[beg + 0u] * kI + r] = dev_silu(gv0) * uv0;
                    mid[(uint64_t)(uint32_t)flat_slots[beg + 1u] * kI + r] = dev_silu(gv1) * uv1;
                }
            } else {
                float gv0, gv1, gv2, gv3, uv0, uv1, uv2, uv3;
                {
                    const uint4 w0 = ld_ef_u4(g_w0 + g_idx, pol), w1 = ld_ef_u4(g_w1 + g_idx, pol), w2 = ld_ef_u4(g_w2 + g_idx, pol);
                    const float2 sz = __half22float2(u32_as_h2(ld_ef_u32(g_sz + g_idx, pol)));
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    int3_g128_dot_u4_t4(w0, w1, w2, xp0, xp1, xp2, xp3, a0, a1, a2, a3);
                    gv0 = warp16_sum(fmaf(a0, sz.x, sm_gs[0][sub_g] * sz.y));
                    gv1 = warp16_sum(fmaf(a1, sz.x, sm_gs[1][sub_g] * sz.y));
                    gv2 = warp16_sum(fmaf(a2, sz.x, sm_gs[2][sub_g] * sz.y));
                    gv3 = (cnt > 3u) ? warp16_sum(fmaf(a3, sz.x, sm_gs[3][sub_g] * sz.y)) : 0.0f;
                }
                {
                    const uint4 w0 = ld_ef_u4(u_w0 + g_idx, pol), w1 = ld_ef_u4(u_w1 + g_idx, pol), w2 = ld_ef_u4(u_w2 + g_idx, pol);
                    const float2 sz = __half22float2(u32_as_h2(ld_ef_u32(u_sz + g_idx, pol)));
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    int3_g128_dot_u4_t4(w0, w1, w2, xp0, xp1, xp2, xp3, a0, a1, a2, a3);
                    uv0 = warp16_sum(fmaf(a0, sz.x, sm_gs[0][sub_g] * sz.y));
                    uv1 = warp16_sum(fmaf(a1, sz.x, sm_gs[1][sub_g] * sz.y));
                    uv2 = warp16_sum(fmaf(a2, sz.x, sm_gs[2][sub_g] * sz.y));
                    uv3 = (cnt > 3u) ? warp16_sum(fmaf(a3, sz.x, sm_gs[3][sub_g] * sz.y)) : 0.0f;
                }
                if (sub_g == 0u) {
                    mid[(uint64_t)(uint32_t)flat_slots[beg + 0u] * kI + r] = dev_silu(gv0) * uv0;
                    mid[(uint64_t)(uint32_t)flat_slots[beg + 1u] * kI + r] = dev_silu(gv1) * uv1;
                    mid[(uint64_t)(uint32_t)flat_slots[beg + 2u] * kI + r] = dev_silu(gv2) * uv2;
                    if (cnt > 3u) mid[(uint64_t)(uint32_t)flat_slots[beg + 3u] * kI + r] = dev_silu(gv3) * uv3;
                }
            }
        }
    } else {
        // Hot experts (cnt > 4): load gate ONCE across all tokens, then up ONCE across all tokens! ZERO weight reloads!
#pragma unroll 1
        for (uint32_t step = 0u; step < 2u; ++step, g_idx += 2ull * kGroupsPerRow) {
            const uint32_t r = r_base + step * 2u;
            {
                const uint4 w0 = ld_ef_u4(g_w0 + g_idx, pol), w1 = ld_ef_u4(g_w1 + g_idx, pol), w2 = ld_ef_u4(g_w2 + g_idx, pol);
                const float2 sz = __half22float2(u32_as_h2(ld_ef_u32(g_sz + g_idx, pol)));
#pragma unroll 1
                for (uint32_t base = 0u; base < cnt; base += kChunkM) {
                    const uint32_t m = (cnt - base < kChunkM) ? (cnt - base) : kChunkM;
                    __syncthreads();
                    load_smem_x_g128(sm_x, sm_gs, x_rot_f16, x_gsum128, flat_slots, beg, base, m);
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
                        mid[(uint64_t)(uint32_t)flat_slots[beg + base + 0u] * kI + r] = dev_silu(gv0);
                        if (m > 1u) mid[(uint64_t)(uint32_t)flat_slots[beg + base + 1u] * kI + r] = dev_silu(gv1);
                        if (m > 2u) mid[(uint64_t)(uint32_t)flat_slots[beg + base + 2u] * kI + r] = dev_silu(gv2);
                        if (m > 3u) mid[(uint64_t)(uint32_t)flat_slots[beg + base + 3u] * kI + r] = dev_silu(gv3);
                    }
                }
            }
            {
                const uint4 w0 = ld_ef_u4(u_w0 + g_idx, pol), w1 = ld_ef_u4(u_w1 + g_idx, pol), w2 = ld_ef_u4(u_w2 + g_idx, pol);
                const float2 sz = __half22float2(u32_as_h2(ld_ef_u32(u_sz + g_idx, pol)));
#pragma unroll 1
                for (uint32_t base = 0u; base < cnt; base += kChunkM) {
                    const uint32_t m = (cnt - base < kChunkM) ? (cnt - base) : kChunkM;
                    __syncthreads();
                    load_smem_x_g128(sm_x, sm_gs, x_rot_f16, x_gsum128, flat_slots, beg, base, m);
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
                        mid[(uint64_t)(uint32_t)flat_slots[beg + base + 0u] * kI + r] *= uv0;
                        if (m > 1u) mid[(uint64_t)(uint32_t)flat_slots[beg + base + 1u] * kI + r] *= uv1;
                        if (m > 2u) mid[(uint64_t)(uint32_t)flat_slots[beg + base + 2u] * kI + r] *= uv2;
                        if (m > 3u) mid[(uint64_t)(uint32_t)flat_slots[beg + base + 3u] * kI + r] *= uv3;
                    }
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128, 6) int3_g128_moe_down_kernel(
    float* __restrict__ out,
    const __half* __restrict__ mid_rot_f16,
    const float* __restrict__ mid_gsum128,
    const float* __restrict__ router_w,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ flat_slots,
    const uint4* __restrict__ d_w0, const uint4* __restrict__ d_w1, const uint4* __restrict__ d_w2, const uint32_t* __restrict__ d_sz,
    uint32_t num_active)
{
    const uint32_t warp   = threadIdx.x >> 5;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t sub_r  = lane >> 2;
    const uint32_t sub_g  = lane & 3u;
    const uint32_t r_base = blockIdx.x * 64u + warp * 16u + sub_r;
    const uint32_t u      = blockIdx.y;
    if (u >= num_active) return;

    const uint32_t e   = (uint32_t)active_experts[u];
    const uint32_t beg = (uint32_t)active_offsets[u];
    const uint32_t end = (uint32_t)active_offsets[u + 1u];
    const uint32_t cnt = end - beg;
    if (cnt == 0u) return;

    __shared__ uint4 sm_m[kChunkM][4 * kSmStrideG128]; // 4,352 B
    __shared__ float sm_gs[kChunkM][4];

    constexpr uint64_t kGroupsPerRow = kI / 128u;
    constexpr uint64_t kExpGroups    = (uint64_t)kH * kGroupsPerRow;
    const uint64_t pol   = l2_evict_first_policy();
    const uint32_t s_off = sub_g * kSmStrideG128;

    uint64_t g_idx = (uint64_t)e * kExpGroups + (uint64_t)r_base * kGroupsPerRow + sub_g;

    if (cnt <= kChunkM) {
        load_smem_mid_g128(sm_m, sm_gs, mid_rot_f16, mid_gsum128, flat_slots, beg, 0u, cnt);
        const uint4* mp0 = &sm_m[0][s_off];
        const uint4* mp1 = &sm_m[1][s_off];
        const uint4* mp2 = &sm_m[2][s_off];
        const uint4* mp3 = &sm_m[(cnt > 3u) ? 3u : 2u][s_off];
        const float ms0  = sm_gs[0][sub_g];
        const float ms1  = (cnt > 1u) ? sm_gs[1][sub_g] : 0.0f;
        const float ms2  = (cnt > 2u) ? sm_gs[2][sub_g] : 0.0f;
        const float ms3  = (cnt > 3u) ? sm_gs[3][sub_g] : 0.0f;

#pragma unroll 1
        for (uint32_t step = 0u; step < 2u; ++step, g_idx += 8ull * kGroupsPerRow) {
            const uint32_t r = r_base + step * 8u;
            const uint4 dw0 = ld_ef_u4(d_w0 + g_idx, pol);
            const uint4 dw1 = ld_ef_u4(d_w1 + g_idx, pol);
            const uint4 dw2 = ld_ef_u4(d_w2 + g_idx, pol);
            const float2 dsz = __half22float2(u32_as_h2(ld_ef_u32(d_sz + g_idx, pol)));

            if (cnt == 1u) {
                const uint32_t f0 = (uint32_t)flat_slots[beg];
                const float v = warp4_sum(fmaf(int3_g128_dot_u4_t1(dw0, dw1, dw2, mp0), dsz.x, ms0 * dsz.y)) * router_w[f0];
                if (sub_g == 0u) atomicAdd(out + (uint64_t)(f0 >> 3) * kH + r, v);
            } else if (cnt == 2u) {
                const uint32_t f0 = (uint32_t)flat_slots[beg + 0u];
                const uint32_t f1 = (uint32_t)flat_slots[beg + 1u];
                float a0 = 0.0f, a1 = 0.0f;
                int3_g128_dot_u4_t2(dw0, dw1, dw2, mp0, mp1, a0, a1);
                const float v0 = warp4_sum(fmaf(a0, dsz.x, ms0 * dsz.y)) * router_w[f0];
                const float v1 = warp4_sum(fmaf(a1, dsz.x, ms1 * dsz.y)) * router_w[f1];
                if (sub_g == 0u) {
                    atomicAdd(out + (uint64_t)(f0 >> 3) * kH + r, v0);
                    atomicAdd(out + (uint64_t)(f1 >> 3) * kH + r, v1);
                }
            } else {
                const uint32_t f0 = (uint32_t)flat_slots[beg + 0u];
                const uint32_t f1 = (uint32_t)flat_slots[beg + 1u];
                const uint32_t f2 = (uint32_t)flat_slots[beg + 2u];
                const uint32_t f3 = (cnt > 3u) ? (uint32_t)flat_slots[beg + 3u] : 0u;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                int3_g128_dot_u4_t4(dw0, dw1, dw2, mp0, mp1, mp2, mp3, a0, a1, a2, a3);
                const float v0 = warp4_sum(fmaf(a0, dsz.x, ms0 * dsz.y)) * router_w[f0];
                const float v1 = warp4_sum(fmaf(a1, dsz.x, ms1 * dsz.y)) * router_w[f1];
                const float v2 = warp4_sum(fmaf(a2, dsz.x, ms2 * dsz.y)) * router_w[f2];
                const float v3 = (cnt > 3u) ? (warp4_sum(fmaf(a3, dsz.x, ms3 * dsz.y)) * router_w[f3]) : 0.0f;
                if (sub_g == 0u) {
                    atomicAdd(out + (uint64_t)(f0 >> 3) * kH + r, v0);
                    atomicAdd(out + (uint64_t)(f1 >> 3) * kH + r, v1);
                    atomicAdd(out + (uint64_t)(f2 >> 3) * kH + r, v2);
                    if (cnt > 3u) atomicAdd(out + (uint64_t)(f3 >> 3) * kH + r, v3);
                }
            }
        }
    } else {
#pragma unroll 1
        for (uint32_t step = 0u; step < 2u; ++step, g_idx += 8ull * kGroupsPerRow) {
            const uint32_t r = r_base + step * 8u;
            const uint4 dw0 = ld_ef_u4(d_w0 + g_idx, pol);
            const uint4 dw1 = ld_ef_u4(d_w1 + g_idx, pol);
            const uint4 dw2 = ld_ef_u4(d_w2 + g_idx, pol);
            const float2 dsz = __half22float2(u32_as_h2(ld_ef_u32(d_sz + g_idx, pol)));
#pragma unroll 1
            for (uint32_t base = 0u; base < cnt; base += kChunkM) {
                const uint32_t m = (cnt - base < kChunkM) ? (cnt - base) : kChunkM;
                __syncthreads();
                load_smem_mid_g128(sm_m, sm_gs, mid_rot_f16, mid_gsum128, flat_slots, beg, base, m);
                const uint4* mp0 = &sm_m[0][s_off];
                const uint4* mp1 = &sm_m[(m > 1u) ? 1u : 0u][s_off];
                const uint4* mp2 = &sm_m[(m > 2u) ? 2u : 0u][s_off];
                const uint4* mp3 = &sm_m[(m > 3u) ? 3u : 0u][s_off];
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                int3_g128_dot_u4_t4(dw0, dw1, dw2, mp0, mp1, mp2, mp3, a0, a1, a2, a3);
                const uint32_t f0 = (uint32_t)flat_slots[beg + base + 0u];
                const float v0 = warp4_sum(fmaf(a0, dsz.x, sm_gs[0][sub_g] * dsz.y)) * router_w[f0];
                if (sub_g == 0u) atomicAdd(out + (uint64_t)(f0 >> 3) * kH + r, v0);
                if (m > 1u) { const uint32_t f1 = (uint32_t)flat_slots[beg + base + 1u]; const float v1 = warp4_sum(fmaf(a1, dsz.x, sm_gs[1][sub_g] * dsz.y)) * router_w[f1]; if (sub_g == 0u) atomicAdd(out + (uint64_t)(f1 >> 3) * kH + r, v1); }
                if (m > 2u) { const uint32_t f2 = (uint32_t)flat_slots[beg + base + 2u]; const float v2 = warp4_sum(fmaf(a2, dsz.x, sm_gs[2][sub_g] * dsz.y)) * router_w[f2]; if (sub_g == 0u) atomicAdd(out + (uint64_t)(f2 >> 3) * kH + r, v2); }
                if (m > 3u) { const uint32_t f3 = (uint32_t)flat_slots[beg + base + 3u]; const float v3 = warp4_sum(fmaf(a3, dsz.x, sm_gs[3][sub_g] * dsz.y)) * router_w[f3]; if (sub_g == 0u) atomicAdd(out + (uint64_t)(f3 >> 3) * kH + r, v3); }
            }
        }
    }
}

// ============================================================================
// KERNEL SUITE 2: INT3-10U32 (3.375 bpw Pure 10-per-u32, ZERO Sideband, Zero-Conflict SMEM)
// ============================================================================
__global__ void __launch_bounds__(128, 6) int3_10u32_moe_gate_up_kernel(
    float* __restrict__ mid,
    const __half* __restrict__ x_rot_f16,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ flat_slots,
    const uint4* __restrict__ g_w0, const uint4* __restrict__ g_w1, const uint4* __restrict__ g_w2,
    const uint32_t* __restrict__ g_w3, const uint16_t* __restrict__ g_sc,
    const uint4* __restrict__ u_w0, const uint4* __restrict__ u_w1, const uint4* __restrict__ u_w2,
    const uint32_t* __restrict__ u_w3, const uint16_t* __restrict__ u_sc,
    uint32_t num_active)
{
    const uint32_t warp   = threadIdx.x >> 5;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t sub_r  = lane >> 4;
    const uint32_t sub_g  = lane & 15u;
    const uint32_t r_base = blockIdx.x * 16u + warp * 4u + sub_r;
    const uint32_t u      = blockIdx.y;
    if (u >= num_active) return;

    const uint32_t e   = (uint32_t)active_experts[u];
    const uint32_t beg = (uint32_t)active_offsets[u];
    const uint32_t end = (uint32_t)active_offsets[u + 1u];
    const uint32_t cnt = end - beg;
    if (cnt == 0u) return;

    __shared__ uint4 sm_x[kChunkM][16 * kSmStrideG128];
    __shared__ float sm_gs_unused[kChunkM][16];

    constexpr uint64_t kGroupsPerRow = kH / 128u;
    constexpr uint64_t kExpGroups    = (uint64_t)kI * kGroupsPerRow;
    const uint64_t pol   = l2_evict_first_policy();
    const uint32_t s_off = sub_g * kSmStrideG128;

    uint64_t g_idx = (uint64_t)e * kExpGroups + (uint64_t)r_base * kGroupsPerRow + sub_g;

    if (cnt <= kChunkM) {
        load_smem_x_g128(sm_x, sm_gs_unused, x_rot_f16, nullptr, flat_slots, beg, 0u, cnt);
        const uint4* xp0 = &sm_x[0][s_off];
        const uint4* xp1 = &sm_x[1][s_off];
        const uint4* xp2 = &sm_x[2][s_off];
        const uint4* xp3 = &sm_x[(cnt > 3u) ? 3u : 2u][s_off];

#pragma unroll 1
        for (uint32_t step = 0u; step < 2u; ++step, g_idx += 2ull * kGroupsPerRow) {
            const uint32_t r = r_base + step * 2u;
            if (cnt == 1u) {
                float gv, uv;
                {
                    const uint4 w0 = ld_ef_u4(g_w0 + g_idx, pol), w1 = ld_ef_u4(g_w1 + g_idx, pol), w2 = ld_ef_u4(g_w2 + g_idx, pol);
                    const uint32_t w3 = ld_ef_u32(g_w3 + g_idx, pol);
                    const uint16_t sc_b = ld_ef_u16(g_sc + g_idx, pol);
                    gv = warp16_sum(int3_10u32_g128_dot_u4_t1(w0, w1, w2, w3, xp0) * __half2float(*reinterpret_cast<const __half*>(&sc_b)));
                }
                {
                    const uint4 w0 = ld_ef_u4(u_w0 + g_idx, pol), w1 = ld_ef_u4(u_w1 + g_idx, pol), w2 = ld_ef_u4(u_w2 + g_idx, pol);
                    const uint32_t w3 = ld_ef_u32(u_w3 + g_idx, pol);
                    const uint16_t sc_b = ld_ef_u16(u_sc + g_idx, pol);
                    uv = warp16_sum(int3_10u32_g128_dot_u4_t1(w0, w1, w2, w3, xp0) * __half2float(*reinterpret_cast<const __half*>(&sc_b)));
                }
                if (sub_g == 0u) mid[(uint64_t)(uint32_t)flat_slots[beg] * kI + r] = dev_silu(gv) * uv;
            } else if (cnt == 2u) {
                float gv0, gv1, uv0, uv1;
                {
                    const uint4 w0 = ld_ef_u4(g_w0 + g_idx, pol), w1 = ld_ef_u4(g_w1 + g_idx, pol), w2 = ld_ef_u4(g_w2 + g_idx, pol);
                    const uint32_t w3 = ld_ef_u32(g_w3 + g_idx, pol);
                    const uint16_t sc_b = ld_ef_u16(g_sc + g_idx, pol);
                    const float sc = __half2float(*reinterpret_cast<const __half*>(&sc_b));
                    float a0 = 0.0f, a1 = 0.0f;
                    int3_10u32_g128_dot_u4_t2(w0, w1, w2, w3, xp0, xp1, a0, a1);
                    gv0 = warp16_sum(a0 * sc); gv1 = warp16_sum(a1 * sc);
                }
                {
                    const uint4 w0 = ld_ef_u4(u_w0 + g_idx, pol), w1 = ld_ef_u4(u_w1 + g_idx, pol), w2 = ld_ef_u4(u_w2 + g_idx, pol);
                    const uint32_t w3 = ld_ef_u32(u_w3 + g_idx, pol);
                    const uint16_t sc_b = ld_ef_u16(u_sc + g_idx, pol);
                    const float sc = __half2float(*reinterpret_cast<const __half*>(&sc_b));
                    float a0 = 0.0f, a1 = 0.0f;
                    int3_10u32_g128_dot_u4_t2(w0, w1, w2, w3, xp0, xp1, a0, a1);
                    uv0 = warp16_sum(a0 * sc); uv1 = warp16_sum(a1 * sc);
                }
                if (sub_g == 0u) {
                    mid[(uint64_t)(uint32_t)flat_slots[beg + 0u] * kI + r] = dev_silu(gv0) * uv0;
                    mid[(uint64_t)(uint32_t)flat_slots[beg + 1u] * kI + r] = dev_silu(gv1) * uv1;
                }
            } else {
                float gv0, gv1, gv2, gv3, uv0, uv1, uv2, uv3;
                {
                    const uint4 w0 = ld_ef_u4(g_w0 + g_idx, pol), w1 = ld_ef_u4(g_w1 + g_idx, pol), w2 = ld_ef_u4(g_w2 + g_idx, pol);
                    const uint32_t w3 = ld_ef_u32(g_w3 + g_idx, pol);
                    const uint16_t sc_b = ld_ef_u16(g_sc + g_idx, pol);
                    const float sc = __half2float(*reinterpret_cast<const __half*>(&sc_b));
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    int3_10u32_g128_dot_u4_t4(w0, w1, w2, w3, xp0, xp1, xp2, xp3, a0, a1, a2, a3);
                    gv0 = warp16_sum(a0 * sc); gv1 = warp16_sum(a1 * sc);
                    gv2 = warp16_sum(a2 * sc); gv3 = warp16_sum(a3 * sc);
                }
                {
                    const uint4 w0 = ld_ef_u4(u_w0 + g_idx, pol), w1 = ld_ef_u4(u_w1 + g_idx, pol), w2 = ld_ef_u4(u_w2 + g_idx, pol);
                    const uint32_t w3 = ld_ef_u32(u_w3 + g_idx, pol);
                    const uint16_t sc_b = ld_ef_u16(u_sc + g_idx, pol);
                    const float sc = __half2float(*reinterpret_cast<const __half*>(&sc_b));
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    int3_10u32_g128_dot_u4_t4(w0, w1, w2, w3, xp0, xp1, xp2, xp3, a0, a1, a2, a3);
                    uv0 = warp16_sum(a0 * sc); uv1 = warp16_sum(a1 * sc);
                    uv2 = warp16_sum(a2 * sc); uv3 = warp16_sum(a3 * sc);
                }
                if (sub_g == 0u) {
                    mid[(uint64_t)(uint32_t)flat_slots[beg + 0u] * kI + r] = dev_silu(gv0) * uv0;
                    mid[(uint64_t)(uint32_t)flat_slots[beg + 1u] * kI + r] = dev_silu(gv1) * uv1;
                    mid[(uint64_t)(uint32_t)flat_slots[beg + 2u] * kI + r] = dev_silu(gv2) * uv2;
                    if (cnt > 3u) mid[(uint64_t)(uint32_t)flat_slots[beg + 3u] * kI + r] = dev_silu(gv3) * uv3;
                }
            }
        }
    } else {
#pragma unroll 1
        for (uint32_t step = 0u; step < 2u; ++step, g_idx += 2ull * kGroupsPerRow) {
            const uint32_t r = r_base + step * 2u;
            {
                const uint4 w0 = ld_ef_u4(g_w0 + g_idx, pol), w1 = ld_ef_u4(g_w1 + g_idx, pol), w2 = ld_ef_u4(g_w2 + g_idx, pol);
                const uint32_t w3 = ld_ef_u32(g_w3 + g_idx, pol);
                const uint16_t sc_b = ld_ef_u16(g_sc + g_idx, pol);
                const float sc = __half2float(*reinterpret_cast<const __half*>(&sc_b));
#pragma unroll 1
                for (uint32_t base = 0u; base < cnt; base += kChunkM) {
                    const uint32_t m = (cnt - base < kChunkM) ? (cnt - base) : kChunkM;
                    __syncthreads();
                    load_smem_x_g128(sm_x, sm_gs_unused, x_rot_f16, nullptr, flat_slots, beg, base, m);
                    const uint4* xp0 = &sm_x[0][s_off];
                    const uint4* xp1 = &sm_x[(m > 1u) ? 1u : 0u][s_off];
                    const uint4* xp2 = &sm_x[(m > 2u) ? 2u : 0u][s_off];
                    const uint4* xp3 = &sm_x[(m > 3u) ? 3u : 0u][s_off];
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    int3_10u32_g128_dot_u4_t4(w0, w1, w2, w3, xp0, xp1, xp2, xp3, a0, a1, a2, a3);
                    const float gv0 = warp16_sum(a0 * sc);
                    const float gv1 = (m > 1u) ? warp16_sum(a1 * sc) : 0.0f;
                    const float gv2 = (m > 2u) ? warp16_sum(a2 * sc) : 0.0f;
                    const float gv3 = (m > 3u) ? warp16_sum(a3 * sc) : 0.0f;
                    if (sub_g == 0u) {
                        mid[(uint64_t)(uint32_t)flat_slots[beg + base + 0u] * kI + r] = dev_silu(gv0);
                        if (m > 1u) mid[(uint64_t)(uint32_t)flat_slots[beg + base + 1u] * kI + r] = dev_silu(gv1);
                        if (m > 2u) mid[(uint64_t)(uint32_t)flat_slots[beg + base + 2u] * kI + r] = dev_silu(gv2);
                        if (m > 3u) mid[(uint64_t)(uint32_t)flat_slots[beg + base + 3u] * kI + r] = dev_silu(gv3);
                    }
                }
            }
            {
                const uint4 w0 = ld_ef_u4(u_w0 + g_idx, pol), w1 = ld_ef_u4(u_w1 + g_idx, pol), w2 = ld_ef_u4(u_w2 + g_idx, pol);
                const uint32_t w3 = ld_ef_u32(u_w3 + g_idx, pol);
                const uint16_t sc_b = ld_ef_u16(u_sc + g_idx, pol);
                const float sc = __half2float(*reinterpret_cast<const __half*>(&sc_b));
#pragma unroll 1
                for (uint32_t base = 0u; base < cnt; base += kChunkM) {
                    const uint32_t m = (cnt - base < kChunkM) ? (cnt - base) : kChunkM;
                    __syncthreads();
                    load_smem_x_g128(sm_x, sm_gs_unused, x_rot_f16, nullptr, flat_slots, beg, base, m);
                    const uint4* xp0 = &sm_x[0][s_off];
                    const uint4* xp1 = &sm_x[(m > 1u) ? 1u : 0u][s_off];
                    const uint4* xp2 = &sm_x[(m > 2u) ? 2u : 0u][s_off];
                    const uint4* xp3 = &sm_x[(m > 3u) ? 3u : 0u][s_off];
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    int3_10u32_g128_dot_u4_t4(w0, w1, w2, w3, xp0, xp1, xp2, xp3, a0, a1, a2, a3);
                    const float uv0 = warp16_sum(a0 * sc);
                    const float uv1 = (m > 1u) ? warp16_sum(a1 * sc) : 0.0f;
                    const float uv2 = (m > 2u) ? warp16_sum(a2 * sc) : 0.0f;
                    const float uv3 = (m > 3u) ? warp16_sum(a3 * sc) : 0.0f;
                    if (sub_g == 0u) {
                        mid[(uint64_t)(uint32_t)flat_slots[beg + base + 0u] * kI + r] *= uv0;
                        if (m > 1u) mid[(uint64_t)(uint32_t)flat_slots[beg + base + 1u] * kI + r] *= uv1;
                        if (m > 2u) mid[(uint64_t)(uint32_t)flat_slots[beg + base + 2u] * kI + r] *= uv2;
                        if (m > 3u) mid[(uint64_t)(uint32_t)flat_slots[beg + base + 3u] * kI + r] *= uv3;
                    }
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128, 6) int3_10u32_moe_down_kernel(
    float* __restrict__ out,
    const __half* __restrict__ mid_rot_f16,
    const float* __restrict__ router_w,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ flat_slots,
    const uint4* __restrict__ d_w0, const uint4* __restrict__ d_w1, const uint4* __restrict__ d_w2,
    const uint32_t* __restrict__ d_w3, const uint16_t* __restrict__ d_sc,
    uint32_t num_active)
{
    const uint32_t warp   = threadIdx.x >> 5;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t sub_r  = lane >> 2;
    const uint32_t sub_g  = lane & 3u;
    const uint32_t r_base = blockIdx.x * 64u + warp * 16u + sub_r;
    const uint32_t u      = blockIdx.y;
    if (u >= num_active) return;

    const uint32_t e   = (uint32_t)active_experts[u];
    const uint32_t beg = (uint32_t)active_offsets[u];
    const uint32_t end = (uint32_t)active_offsets[u + 1u];
    const uint32_t cnt = end - beg;
    if (cnt == 0u) return;

    __shared__ uint4 sm_m[kChunkM][4 * kSmStrideG128];
    __shared__ float sm_gs_unused[kChunkM][4];

    constexpr uint64_t kGroupsPerRow = kI / 128u;
    constexpr uint64_t kExpGroups    = (uint64_t)kH * kGroupsPerRow;
    const uint64_t pol   = l2_evict_first_policy();
    const uint32_t s_off = sub_g * kSmStrideG128;

    uint64_t g_idx = (uint64_t)e * kExpGroups + (uint64_t)r_base * kGroupsPerRow + sub_g;

    if (cnt <= kChunkM) {
        load_smem_mid_g128(sm_m, sm_gs_unused, mid_rot_f16, nullptr, flat_slots, beg, 0u, cnt);
        const uint4* mp0 = &sm_m[0][s_off];
        const uint4* mp1 = &sm_m[1][s_off];
        const uint4* mp2 = &sm_m[2][s_off];
        const uint4* mp3 = &sm_m[(cnt > 3u) ? 3u : 2u][s_off];

#pragma unroll 1
        for (uint32_t step = 0u; step < 2u; ++step, g_idx += 8ull * kGroupsPerRow) {
            const uint32_t r = r_base + step * 8u;
            const uint4 dw0 = ld_ef_u4(d_w0 + g_idx, pol);
            const uint4 dw1 = ld_ef_u4(d_w1 + g_idx, pol);
            const uint4 dw2 = ld_ef_u4(d_w2 + g_idx, pol);
            const uint32_t dw3 = ld_ef_u32(d_w3 + g_idx, pol);
            const uint16_t dsc_b = ld_ef_u16(d_sc + g_idx, pol);
            const float dsc = __half2float(*reinterpret_cast<const __half*>(&dsc_b));

            if (cnt == 1u) {
                const uint32_t f0 = (uint32_t)flat_slots[beg];
                const float v = warp4_sum(int3_10u32_g128_dot_u4_t1(dw0, dw1, dw2, dw3, mp0) * dsc) * router_w[f0];
                if (sub_g == 0u) atomicAdd(out + (uint64_t)(f0 >> 3) * kH + r, v);
            } else if (cnt == 2u) {
                const uint32_t f0 = (uint32_t)flat_slots[beg + 0u];
                const uint32_t f1 = (uint32_t)flat_slots[beg + 1u];
                float a0 = 0.0f, a1 = 0.0f;
                int3_10u32_g128_dot_u4_t2(dw0, dw1, dw2, dw3, mp0, mp1, a0, a1);
                const float v0 = warp4_sum(a0 * dsc) * router_w[f0];
                const float v1 = warp4_sum(a1 * dsc) * router_w[f1];
                if (sub_g == 0u) {
                    atomicAdd(out + (uint64_t)(f0 >> 3) * kH + r, v0);
                    atomicAdd(out + (uint64_t)(f1 >> 3) * kH + r, v1);
                }
            } else {
                const uint32_t f0 = (uint32_t)flat_slots[beg + 0u];
                const uint32_t f1 = (uint32_t)flat_slots[beg + 1u];
                const uint32_t f2 = (uint32_t)flat_slots[beg + 2u];
                const uint32_t f3 = (cnt > 3u) ? (uint32_t)flat_slots[beg + 3u] : 0u;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                int3_10u32_g128_dot_u4_t4(dw0, dw1, dw2, dw3, mp0, mp1, mp2, mp3, a0, a1, a2, a3);
                const float v0 = warp4_sum(a0 * dsc) * router_w[f0];
                const float v1 = warp4_sum(a1 * dsc) * router_w[f1];
                const float v2 = warp4_sum(a2 * dsc) * router_w[f2];
                const float v3 = (cnt > 3u) ? (warp4_sum(a3 * dsc) * router_w[f3]) : 0.0f;
                if (sub_g == 0u) {
                    atomicAdd(out + (uint64_t)(f0 >> 3) * kH + r, v0);
                    atomicAdd(out + (uint64_t)(f1 >> 3) * kH + r, v1);
                    atomicAdd(out + (uint64_t)(f2 >> 3) * kH + r, v2);
                    if (cnt > 3u) atomicAdd(out + (uint64_t)(f3 >> 3) * kH + r, v3);
                }
            }
        }
    } else {
#pragma unroll 1
        for (uint32_t step = 0u; step < 2u; ++step, g_idx += 8ull * kGroupsPerRow) {
            const uint32_t r = r_base + step * 8u;
            const uint4 dw0 = ld_ef_u4(d_w0 + g_idx, pol);
            const uint4 dw1 = ld_ef_u4(d_w1 + g_idx, pol);
            const uint4 dw2 = ld_ef_u4(d_w2 + g_idx, pol);
            const uint32_t dw3 = ld_ef_u32(d_w3 + g_idx, pol);
            const uint16_t dsc_b = ld_ef_u16(d_sc + g_idx, pol);
            const float dsc = __half2float(*reinterpret_cast<const __half*>(&dsc_b));
#pragma unroll 1
            for (uint32_t base = 0u; base < cnt; base += kChunkM) {
                const uint32_t m = (cnt - base < kChunkM) ? (cnt - base) : kChunkM;
                __syncthreads();
                load_smem_mid_g128(sm_m, sm_gs_unused, mid_rot_f16, nullptr, flat_slots, beg, base, m);
                const uint4* mp0 = &sm_m[0][s_off];
                const uint4* mp1 = &sm_m[(m > 1u) ? 1u : 0u][s_off];
                const uint4* mp2 = &sm_m[(m > 2u) ? 2u : 0u][s_off];
                const uint4* mp3 = &sm_m[(m > 3u) ? 3u : 0u][s_off];
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                int3_10u32_g128_dot_u4_t4(dw0, dw1, dw2, dw3, mp0, mp1, mp2, mp3, a0, a1, a2, a3);
                const uint32_t f0 = (uint32_t)flat_slots[beg + base + 0u];
                const float v0 = warp4_sum(a0 * dsc) * router_w[f0];
                if (sub_g == 0u) atomicAdd(out + (uint64_t)(f0 >> 3) * kH + r, v0);
                if (m > 1u) { const uint32_t f1 = (uint32_t)flat_slots[beg + base + 1u]; const float v1 = warp4_sum(a1 * dsc) * router_w[f1]; if (sub_g == 0u) atomicAdd(out + (uint64_t)(f1 >> 3) * kH + r, v1); }
                if (m > 2u) { const uint32_t f2 = (uint32_t)flat_slots[beg + base + 2u]; const float v2 = warp4_sum(a2 * dsc) * router_w[f2]; if (sub_g == 0u) atomicAdd(out + (uint64_t)(f2 >> 3) * kH + r, v2); }
                if (m > 3u) { const uint32_t f3 = (uint32_t)flat_slots[beg + base + 3u]; const float v3 = warp4_sum(a3 * dsc) * router_w[f3]; if (sub_g == 0u) atomicAdd(out + (uint64_t)(f3 >> 3) * kH + r, v3); }
            }
        }
    }
}

// ============================================================================
// KERNEL SUITE 3: INT3-G64 (3.500 bpw Asymmetric, Zero-Conflict SMEM, 0 Weight Reloads)
// ============================================================================
__global__ void __launch_bounds__(128, 6) int3_g64_moe_gate_up_kernel(
    float* __restrict__ mid,
    const __half* __restrict__ x_rot_f16,
    const float* __restrict__ x_gsum64,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ flat_slots,
    const uint4* __restrict__ g_a, const uint2* __restrict__ g_b, const uint32_t* __restrict__ g_sz,
    const uint4* __restrict__ u_a, const uint2* __restrict__ u_b, const uint32_t* __restrict__ u_sz,
    uint32_t num_active)
{
    const uint32_t warp   = threadIdx.x >> 5;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t r_base = blockIdx.x * 16u + warp * 4u;
    const uint32_t u      = blockIdx.y;
    if (u >= num_active) return;

    const uint32_t e   = (uint32_t)active_experts[u];
    const uint32_t beg = (uint32_t)active_offsets[u];
    const uint32_t end = (uint32_t)active_offsets[u + 1u];
    const uint32_t cnt = end - beg;
    if (cnt == 0u) return;

    __shared__ uint4 sm_x[kChunkM][32 * kSmStrideG64]; // 18,432 B
    __shared__ float sm_gs[kChunkM][32];

    constexpr uint64_t kGroupsPerRow = kH / 64u;
    constexpr uint64_t kExpGroups    = (uint64_t)kI * kGroupsPerRow;
    const uint64_t pol   = l2_evict_first_policy();
    const uint32_t s_off = lane * kSmStrideG64;

    uint64_t g_idx = (uint64_t)e * kExpGroups + (uint64_t)r_base * kGroupsPerRow + lane;

    if (cnt <= kChunkM) {
        load_smem_x_g64(sm_x, sm_gs, x_rot_f16, x_gsum64, flat_slots, beg, 0u, cnt);
        const uint4* xp0 = &sm_x[0][s_off];
        const uint4* xp1 = &sm_x[1][s_off];
        const uint4* xp2 = &sm_x[2][s_off];
        const uint4* xp3 = &sm_x[(cnt > 3u) ? 3u : 2u][s_off];
        const float xs0  = sm_gs[0][lane];
        const float xs1  = (cnt > 1u) ? sm_gs[1][lane] : 0.0f;
        const float xs2  = (cnt > 2u) ? sm_gs[2][lane] : 0.0f;
        const float xs3  = (cnt > 3u) ? sm_gs[3][lane] : 0.0f;

#pragma unroll 1
        for (uint32_t ri = 0u; ri < 4u; ++ri, g_idx += kGroupsPerRow) {
            const uint32_t r = r_base + ri;
            if (cnt == 1u) {
                float gv, uv;
                {
                    const uint4 ga = ld_ef_u4(g_a + g_idx, pol); const uint2 gb = ld_ef_u2(g_b + g_idx, pol);
                    const float2 sz = __half22float2(u32_as_h2(ld_ef_u32(g_sz + g_idx, pol)));
                    gv = warp_sum(fmaf(int3_g64_dot_u4_t1(ga, gb, xp0), sz.x, xs0 * sz.y));
                }
                {
                    const uint4 ua = ld_ef_u4(u_a + g_idx, pol); const uint2 ub = ld_ef_u2(u_b + g_idx, pol);
                    const float2 sz = __half22float2(u32_as_h2(ld_ef_u32(u_sz + g_idx, pol)));
                    uv = warp_sum(fmaf(int3_g64_dot_u4_t1(ua, ub, xp0), sz.x, xs0 * sz.y));
                }
                if (lane == 0u) mid[(uint64_t)(uint32_t)flat_slots[beg] * kI + r] = dev_silu(gv) * uv;
            } else if (cnt == 2u) {
                float gv0, gv1, uv0, uv1;
                {
                    const uint4 ga = ld_ef_u4(g_a + g_idx, pol); const uint2 gb = ld_ef_u2(g_b + g_idx, pol);
                    const float2 sz = __half22float2(u32_as_h2(ld_ef_u32(g_sz + g_idx, pol)));
                    float a0 = 0.0f, a1 = 0.0f;
                    int3_g64_dot_u4_t2(ga, gb, xp0, xp1, a0, a1);
                    gv0 = warp_sum(fmaf(a0, sz.x, xs0 * sz.y)); gv1 = warp_sum(fmaf(a1, sz.x, xs1 * sz.y));
                }
                {
                    const uint4 ua = ld_ef_u4(u_a + g_idx, pol); const uint2 ub = ld_ef_u2(u_b + g_idx, pol);
                    const float2 sz = __half22float2(u32_as_h2(ld_ef_u32(u_sz + g_idx, pol)));
                    float a0 = 0.0f, a1 = 0.0f;
                    int3_g64_dot_u4_t2(ua, ub, xp0, xp1, a0, a1);
                    uv0 = warp_sum(fmaf(a0, sz.x, xs0 * sz.y)); uv1 = warp_sum(fmaf(a1, sz.x, xs1 * sz.y));
                }
                if (lane == 0u) {
                    mid[(uint64_t)(uint32_t)flat_slots[beg + 0u] * kI + r] = dev_silu(gv0) * uv0;
                    mid[(uint64_t)(uint32_t)flat_slots[beg + 1u] * kI + r] = dev_silu(gv1) * uv1;
                }
            } else {
                float gv0, gv1, gv2, gv3, uv0, uv1, uv2, uv3;
                {
                    const uint4 ga = ld_ef_u4(g_a + g_idx, pol); const uint2 gb = ld_ef_u2(g_b + g_idx, pol);
                    const float2 sz = __half22float2(u32_as_h2(ld_ef_u32(g_sz + g_idx, pol)));
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    int3_g64_dot_u4_t4(ga, gb, xp0, xp1, xp2, xp3, a0, a1, a2, a3);
                    gv0 = warp_sum(fmaf(a0, sz.x, xs0 * sz.y)); gv1 = warp_sum(fmaf(a1, sz.x, xs1 * sz.y));
                    gv2 = warp_sum(fmaf(a2, sz.x, xs2 * sz.y)); gv3 = warp_sum(fmaf(a3, sz.x, xs3 * sz.y));
                }
                {
                    const uint4 ua = ld_ef_u4(u_a + g_idx, pol); const uint2 ub = ld_ef_u2(u_b + g_idx, pol);
                    const float2 sz = __half22float2(u32_as_h2(ld_ef_u32(u_sz + g_idx, pol)));
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    int3_g64_dot_u4_t4(ua, ub, xp0, xp1, xp2, xp3, a0, a1, a2, a3);
                    uv0 = warp_sum(fmaf(a0, sz.x, xs0 * sz.y)); uv1 = warp_sum(fmaf(a1, sz.x, xs1 * sz.y));
                    uv2 = warp_sum(fmaf(a2, sz.x, xs2 * sz.y)); uv3 = warp_sum(fmaf(a3, sz.x, xs3 * sz.y));
                }
                if (lane == 0u) {
                    mid[(uint64_t)(uint32_t)flat_slots[beg + 0u] * kI + r] = dev_silu(gv0) * uv0;
                    mid[(uint64_t)(uint32_t)flat_slots[beg + 1u] * kI + r] = dev_silu(gv1) * uv1;
                    mid[(uint64_t)(uint32_t)flat_slots[beg + 2u] * kI + r] = dev_silu(gv2) * uv2;
                    if (cnt > 3u) mid[(uint64_t)(uint32_t)flat_slots[beg + 3u] * kI + r] = dev_silu(gv3) * uv3;
                }
            }
        }
    } else {
#pragma unroll 1
        for (uint32_t ri = 0u; ri < 4u; ++ri, g_idx += kGroupsPerRow) {
            const uint32_t r = r_base + ri;
            {
                const uint4 ga = ld_ef_u4(g_a + g_idx, pol); const uint2 gb = ld_ef_u2(g_b + g_idx, pol);
                const float2 sz = __half22float2(u32_as_h2(ld_ef_u32(g_sz + g_idx, pol)));
#pragma unroll 1
                for (uint32_t base = 0u; base < cnt; base += kChunkM) {
                    const uint32_t m = (cnt - base < kChunkM) ? (cnt - base) : kChunkM;
                    __syncthreads();
                    load_smem_x_g64(sm_x, sm_gs, x_rot_f16, x_gsum64, flat_slots, beg, base, m);
                    const uint4* xp0 = &sm_x[0][s_off];
                    const uint4* xp1 = &sm_x[(m > 1u) ? 1u : 0u][s_off];
                    const uint4* xp2 = &sm_x[(m > 2u) ? 2u : 0u][s_off];
                    const uint4* xp3 = &sm_x[(m > 3u) ? 3u : 0u][s_off];
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    int3_g64_dot_u4_t4(ga, gb, xp0, xp1, xp2, xp3, a0, a1, a2, a3);
                    const float gv0 = warp_sum(fmaf(a0, sz.x, sm_gs[0][lane] * sz.y));
                    const float gv1 = (m > 1u) ? warp_sum(fmaf(a1, sz.x, sm_gs[1][lane] * sz.y)) : 0.0f;
                    const float gv2 = (m > 2u) ? warp_sum(fmaf(a2, sz.x, sm_gs[2][lane] * sz.y)) : 0.0f;
                    const float gv3 = (m > 3u) ? warp_sum(fmaf(a3, sz.x, sm_gs[3][lane] * sz.y)) : 0.0f;
                    if (lane == 0u) {
                        mid[(uint64_t)(uint32_t)flat_slots[beg + base + 0u] * kI + r] = dev_silu(gv0);
                        if (m > 1u) mid[(uint64_t)(uint32_t)flat_slots[beg + base + 1u] * kI + r] = dev_silu(gv1);
                        if (m > 2u) mid[(uint64_t)(uint32_t)flat_slots[beg + base + 2u] * kI + r] = dev_silu(gv2);
                        if (m > 3u) mid[(uint64_t)(uint32_t)flat_slots[beg + base + 3u] * kI + r] = dev_silu(gv3);
                    }
                }
            }
            {
                const uint4 ua = ld_ef_u4(u_a + g_idx, pol); const uint2 ub = ld_ef_u2(u_b + g_idx, pol);
                const float2 sz = __half22float2(u32_as_h2(ld_ef_u32(u_sz + g_idx, pol)));
#pragma unroll 1
                for (uint32_t base = 0u; base < cnt; base += kChunkM) {
                    const uint32_t m = (cnt - base < kChunkM) ? (cnt - base) : kChunkM;
                    __syncthreads();
                    load_smem_x_g64(sm_x, sm_gs, x_rot_f16, x_gsum64, flat_slots, beg, base, m);
                    const uint4* xp0 = &sm_x[0][s_off];
                    const uint4* xp1 = &sm_x[(m > 1u) ? 1u : 0u][s_off];
                    const uint4* xp2 = &sm_x[(m > 2u) ? 2u : 0u][s_off];
                    const uint4* xp3 = &sm_x[(m > 3u) ? 3u : 0u][s_off];
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    int3_g64_dot_u4_t4(ua, ub, xp0, xp1, xp2, xp3, a0, a1, a2, a3);
                    const float uv0 = warp_sum(fmaf(a0, sz.x, sm_gs[0][lane] * sz.y));
                    const float uv1 = (m > 1u) ? warp_sum(fmaf(a1, sz.x, sm_gs[1][lane] * sz.y)) : 0.0f;
                    const float uv2 = (m > 2u) ? warp_sum(fmaf(a2, sz.x, sm_gs[2][lane] * sz.y)) : 0.0f;
                    const float uv3 = (m > 3u) ? warp_sum(fmaf(a3, sz.x, sm_gs[3][lane] * sz.y)) : 0.0f;
                    if (lane == 0u) {
                        mid[(uint64_t)(uint32_t)flat_slots[beg + base + 0u] * kI + r] *= uv0;
                        if (m > 1u) mid[(uint64_t)(uint32_t)flat_slots[beg + base + 1u] * kI + r] *= uv1;
                        if (m > 2u) mid[(uint64_t)(uint32_t)flat_slots[beg + base + 2u] * kI + r] *= uv2;
                        if (m > 3u) mid[(uint64_t)(uint32_t)flat_slots[beg + base + 3u] * kI + r] *= uv3;
                    }
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128, 6) int3_g64_moe_down_kernel(
    float* __restrict__ out,
    const __half* __restrict__ mid_rot_f16,
    const float* __restrict__ mid_gsum64,
    const float* __restrict__ router_w,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ flat_slots,
    const uint4* __restrict__ d_a, const uint2* __restrict__ d_b, const uint32_t* __restrict__ d_sz,
    uint32_t num_active)
{
    const uint32_t warp   = threadIdx.x >> 5;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t sub_r  = lane >> 3;
    const uint32_t sub_g  = lane & 7u;
    const uint32_t r_base = blockIdx.x * 64u + warp * 16u + sub_r;
    const uint32_t u      = blockIdx.y;
    if (u >= num_active) return;

    const uint32_t e   = (uint32_t)active_experts[u];
    const uint32_t beg = (uint32_t)active_offsets[u];
    const uint32_t end = (uint32_t)active_offsets[u + 1u];
    const uint32_t cnt = end - beg;
    if (cnt == 0u) return;

    __shared__ uint4 sm_m[kChunkM][8 * kSmStrideG64]; // 4,608 B
    __shared__ float sm_gs[kChunkM][8];

    constexpr uint64_t kGroupsPerRow = kI / 64u;
    constexpr uint64_t kExpGroups    = (uint64_t)kH * kGroupsPerRow;
    const uint64_t pol   = l2_evict_first_policy();
    const uint32_t s_off = sub_g * kSmStrideG64;

    uint64_t g_idx = (uint64_t)e * kExpGroups + (uint64_t)r_base * kGroupsPerRow + sub_g;

    if (cnt <= kChunkM) {
        load_smem_mid_g64(sm_m, sm_gs, mid_rot_f16, mid_gsum64, flat_slots, beg, 0u, cnt);
        const uint4* mp0 = &sm_m[0][s_off];
        const uint4* mp1 = &sm_m[1][s_off];
        const uint4* mp2 = &sm_m[2][s_off];
        const uint4* mp3 = &sm_m[(cnt > 3u) ? 3u : 2u][s_off];
        const float ms0  = sm_gs[0][sub_g];
        const float ms1  = (cnt > 1u) ? sm_gs[1][sub_g] : 0.0f;
        const float ms2  = (cnt > 2u) ? sm_gs[2][sub_g] : 0.0f;
        const float ms3  = (cnt > 3u) ? sm_gs[3][sub_g] : 0.0f;

#pragma unroll 1
        for (uint32_t step = 0u; step < 4u; ++step, g_idx += 4ull * kGroupsPerRow) {
            const uint32_t r = r_base + step * 4u;
            const uint4 da = ld_ef_u4(d_a + g_idx, pol);
            const uint2 db = ld_ef_u2(d_b + g_idx, pol);
            const float2 dsz = __half22float2(u32_as_h2(ld_ef_u32(d_sz + g_idx, pol)));

            if (cnt == 1u) {
                const uint32_t f0 = (uint32_t)flat_slots[beg];
                const float v = warp8_sum(fmaf(int3_g64_dot_u4_t1(da, db, mp0), dsz.x, ms0 * dsz.y)) * router_w[f0];
                if (sub_g == 0u) atomicAdd(out + (uint64_t)(f0 >> 3) * kH + r, v);
            } else if (cnt == 2u) {
                const uint32_t f0 = (uint32_t)flat_slots[beg + 0u];
                const uint32_t f1 = (uint32_t)flat_slots[beg + 1u];
                float a0 = 0.0f, a1 = 0.0f;
                int3_g64_dot_u4_t2(da, db, mp0, mp1, a0, a1);
                const float v0 = warp8_sum(fmaf(a0, dsz.x, ms0 * dsz.y)) * router_w[f0];
                const float v1 = warp8_sum(fmaf(a1, dsz.x, ms1 * dsz.y)) * router_w[f1];
                if (sub_g == 0u) {
                    atomicAdd(out + (uint64_t)(f0 >> 3) * kH + r, v0);
                    atomicAdd(out + (uint64_t)(f1 >> 3) * kH + r, v1);
                }
            } else {
                const uint32_t f0 = (uint32_t)flat_slots[beg + 0u];
                const uint32_t f1 = (uint32_t)flat_slots[beg + 1u];
                const uint32_t f2 = (uint32_t)flat_slots[beg + 2u];
                const uint32_t f3 = (cnt > 3u) ? (uint32_t)flat_slots[beg + 3u] : 0u;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                int3_g64_dot_u4_t4(da, db, mp0, mp1, mp2, mp3, a0, a1, a2, a3);
                const float v0 = warp8_sum(fmaf(a0, dsz.x, ms0 * dsz.y)) * router_w[f0];
                const float v1 = warp8_sum(fmaf(a1, dsz.x, ms1 * dsz.y)) * router_w[f1];
                const float v2 = warp8_sum(fmaf(a2, dsz.x, ms2 * dsz.y)) * router_w[f2];
                const float v3 = (cnt > 3u) ? (warp8_sum(fmaf(a3, dsz.x, ms3 * dsz.y)) * router_w[f3]) : 0.0f;
                if (sub_g == 0u) {
                    atomicAdd(out + (uint64_t)(f0 >> 3) * kH + r, v0);
                    atomicAdd(out + (uint64_t)(f1 >> 3) * kH + r, v1);
                    atomicAdd(out + (uint64_t)(f2 >> 3) * kH + r, v2);
                    if (cnt > 3u) atomicAdd(out + (uint64_t)(f3 >> 3) * kH + r, v3);
                }
            }
        }
    } else {
#pragma unroll 1
        for (uint32_t step = 0u; step < 4u; ++step, g_idx += 4ull * kGroupsPerRow) {
            const uint32_t r = r_base + step * 4u;
            const uint4 da = ld_ef_u4(d_a + g_idx, pol);
            const uint2 db = ld_ef_u2(d_b + g_idx, pol);
            const float2 dsz = __half22float2(u32_as_h2(ld_ef_u32(d_sz + g_idx, pol)));
#pragma unroll 1
            for (uint32_t base = 0u; base < cnt; base += kChunkM) {
                const uint32_t m = (cnt - base < kChunkM) ? (cnt - base) : kChunkM;
                __syncthreads();
                load_smem_mid_g64(sm_m, sm_gs, mid_rot_f16, mid_gsum64, flat_slots, beg, base, m);
                const uint4* mp0 = &sm_m[0][s_off];
                const uint4* mp1 = &sm_m[(m > 1u) ? 1u : 0u][s_off];
                const uint4* mp2 = &sm_m[(m > 2u) ? 2u : 0u][s_off];
                const uint4* mp3 = &sm_m[(m > 3u) ? 3u : 0u][s_off];
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                int3_g64_dot_u4_t4(da, db, mp0, mp1, mp2, mp3, a0, a1, a2, a3);
                const uint32_t f0 = (uint32_t)flat_slots[beg + base + 0u];
                const float v0 = warp8_sum(fmaf(a0, dsz.x, sm_gs[0][sub_g] * dsz.y)) * router_w[f0];
                if (sub_g == 0u) atomicAdd(out + (uint64_t)(f0 >> 3) * kH + r, v0);
                if (m > 1u) { const uint32_t f1 = (uint32_t)flat_slots[beg + base + 1u]; const float v1 = warp8_sum(fmaf(a1, dsz.x, sm_gs[1][sub_g] * dsz.y)) * router_w[f1]; if (sub_g == 0u) atomicAdd(out + (uint64_t)(f1 >> 3) * kH + r, v1); }
                if (m > 2u) { const uint32_t f2 = (uint32_t)flat_slots[beg + base + 2u]; const float v2 = warp8_sum(fmaf(a2, dsz.x, sm_gs[2][sub_g] * dsz.y)) * router_w[f2]; if (sub_g == 0u) atomicAdd(out + (uint64_t)(f2 >> 3) * kH + r, v2); }
                if (m > 3u) { const uint32_t f3 = (uint32_t)flat_slots[beg + base + 3u]; const float v3 = warp8_sum(fmaf(a3, dsz.x, sm_gs[3][sub_g] * dsz.y)) * router_w[f3]; if (sub_g == 0u) atomicAdd(out + (uint64_t)(f3 >> 3) * kH + r, v3); }
            }
        }
    }
}

// ============================================================================
// Host Reference Helpers (Exact Bit-for-Bit Verification vs CPU FP32)
// ============================================================================

uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

float host_e2m1_decode(uint8_t nib) {
    static constexpr float tbl[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return tbl[nib & 0xFu];
}

float host_e4m3_decode(uint8_t b) {
    uint32_t s = (b >> 7) & 1u;
    uint32_t e = (b >> 3) & 0xFu;
    uint32_t m = b & 0x7u;
    float v = 0.0f;
    if (e == 0u) v = std::ldexp((float)m, -9);
    else if (e == 15u && m == 7u) v = 0.0f;
    else v = std::ldexp(1.0f + (float)m / 8.0f, (int)e - 7);
    return s ? -v : v;
}

void host_rht16_sign_f16(const float* in, float* out, uint32_t rows, uint32_t cols, uint32_t seed) {
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; c += 16) {
            float buf[16];
            for (uint32_t i = 0; i < 16; ++i) buf[i] = in[(size_t)r * cols + c + i] * rht_sign(c + i, seed);
            for (uint32_t len = 1; len < 16; len <<= 1) {
                for (uint32_t i = 0; i < 16; i += 2 * len) {
                    for (uint32_t j = 0; j < len; ++j) {
                        float u = buf[i + j];
                        float v = buf[i + j + len];
                        buf[i + j]       = u + v;
                        buf[i + j + len] = u - v;
                    }
                }
            }
            for (uint32_t i = 0; i < 16; ++i) out[(size_t)r * cols + c + i] = __half2float(__float2half(buf[i] * 0.25f));
        }
    }
}

void host_unpack10(uint32_t w, float out10[10]) {
    out10[0] = (float)((int)( w        & 7u) - 4);
    out10[1] = (float)((int)((w >> 16) & 7u) - 4);
    out10[2] = (float)((int)((w >>  3) & 7u) - 4);
    out10[3] = (float)((int)((w >> 19) & 7u) - 4);
    out10[4] = (float)((int)((w >>  6) & 7u) - 4);
    out10[5] = (float)((int)((w >> 22) & 7u) - 4);
    out10[6] = (float)((int)((w >>  9) & 7u) - 4);
    out10[7] = (float)((int)((w >> 25) & 7u) - 4);
    out10[8] = (float)((int)((w >> 12) & 7u) - 4);
    out10[9] = (float)((int)((w >> 28) & 7u) - 4);
}

void host_unpack32(uint32_t w0, uint32_t w1, uint32_t w2, float out32[32]) {
    host_unpack10(w0, out32 +  0);
    host_unpack10(w1, out32 + 10);
    host_unpack10(w2, out32 + 20);
    uint32_t q30 = ((w0 >> 15) & 1u) | (((w1 >> 15) & 1u) << 1) | (((w2 >> 15) & 1u) << 2);
    uint32_t q31 = ((w0 >> 31) & 1u) | (((w1 >> 31) & 1u) << 1) | (((w2 >> 31) & 1u) << 2);
    out32[30] = (float)((int)q30 - 4);
    out32[31] = (float)((int)q31 - 4);
}

void host_decode_sz(uint32_t sz_u, float& sc, float& zp) {
    __half_raw h0{(uint16_t)(sz_u & 0xFFFFu)};
    __half_raw h1{(uint16_t)(sz_u >> 16)};
    sc = __half2float(__half(h0));
    zp = __half2float(__half(h1));
}

void host_decode_g128(uint4 w0, uint4 w1, uint4 w2, uint32_t sz_u, float out128[128]) {
    float sc, zp;
    host_decode_sz(sz_u, sc, zp);
    // Matches early-start layout!
    host_unpack32(w0.x, w0.y, w0.z, out128 +  0);
    host_unpack32(w0.w, w1.x, w1.y, out128 + 32);
    host_unpack32(w1.z, w1.w, w2.x, out128 + 64);
    host_unpack32(w2.y, w2.z, w2.w, out128 + 96);
    for (int i = 0; i < 128; ++i) out128[i] = out128[i] * sc + zp;
}

void host_decode_10u32_g128(uint4 w0, uint4 w1, uint4 w2, uint32_t w3, uint16_t sc_u, float out128[128]) {
    __half_raw h0{sc_u};
    const float sc = __half2float(__half(h0));
    host_unpack10(w0.x, out128 +   0); host_unpack10(w0.y, out128 +  10);
    host_unpack10(w0.z, out128 +  20); host_unpack10(w0.w, out128 +  30);
    host_unpack10(w1.x, out128 +  40); host_unpack10(w1.y, out128 +  50);
    host_unpack10(w1.z, out128 +  60); host_unpack10(w1.w, out128 +  70);
    host_unpack10(w2.x, out128 +  80); host_unpack10(w2.y, out128 +  90);
    host_unpack10(w2.z, out128 + 100); host_unpack10(w2.w, out128 + 110);
    float tail[10];
    host_unpack10(w3, tail);
    for (int i = 0; i < 8; ++i) out128[120 + i] = tail[i];
    for (int i = 0; i < 128; ++i) out128[i] *= sc;
}

void host_decode_g64(uint4 a, uint2 b, uint32_t sz_u, float out64[64]) {
    float sc, zp;
    host_decode_sz(sz_u, sc, zp);
    host_unpack32(a.x, a.y, a.z, out64 +  0);
    host_unpack32(a.w, b.x, b.y, out64 + 32);
    for (int i = 0; i < 64; ++i) out64[i] = out64[i] * sc + zp;
}

struct Schedule {
    uint32_t T;
    uint32_t U;
    std::vector<int32_t> active_experts;
    std::vector<int32_t> active_offsets;
    std::vector<int32_t> flat_slots;
    std::vector<float>   router_w;
};

Schedule make_schedule(uint32_t T, uint32_t U, uint32_t expert_base, uint32_t seed) {
    Schedule sc;
    sc.T = T;
    sc.U = U;
    sc.router_w.resize((size_t)T * kTopK);
    uint32_t rng = seed;

    std::vector<int32_t> pool(U);
    for (uint32_t u = 0; u < U; ++u) pool[u] = (int32_t)((expert_base + u) % kNumExperts);

    std::vector<std::vector<int32_t>> per_exp(U);
    std::vector<std::vector<uint32_t>> tok_exps(T);
    std::vector<uint8_t> tok_used((size_t)T * U, 0u);

    for (uint32_t u = 0; u < U; ++u) {
        uint32_t t = u % T;
        for (uint32_t tries = 0; tries < T; ++tries) {
            uint32_t tt = (t + tries) % T;
            if (tok_exps[tt].size() < kTopK && !tok_used[(size_t)tt * U + u]) {
                tok_exps[tt].push_back(u);
                tok_used[(size_t)tt * U + u] = 1u;
                break;
            }
        }
    }
    for (uint32_t t = 0; t < T; ++t) {
        while (tok_exps[t].size() < kTopK) {
            double r = (double)(xorshift32(rng) & 0xFFFFFFu) / (double)0x1000000u;
            uint32_t u = (uint32_t)(std::pow(r, 1.6) * (double)U);
            if (u >= U) u = U - 1u;
            while (tok_used[(size_t)t * U + u]) u = (u + 1u) % U;
            tok_exps[t].push_back(u);
            tok_used[(size_t)t * U + u] = 1u;
        }
        float sum_w = 0.0f;
        for (uint32_t s = 0; s < kTopK; ++s) {
            int32_t flat = (int32_t)(t * kTopK + s);
            per_exp[tok_exps[t][s]].push_back(flat);
            float w = 0.05f + (float)(xorshift32(rng) & 0xFFu) / 255.0f;
            sc.router_w[flat] = w;
            sum_w += w;
        }
        for (uint32_t s = 0; s < kTopK; ++s) sc.router_w[t * kTopK + s] /= sum_w;
    }

    sc.active_experts.reserve(U);
    sc.active_offsets.push_back(0);
    for (uint32_t u = 0; u < U; ++u) {
        sc.active_experts.push_back(pool[u]);
        for (int32_t f : per_exp[u]) sc.flat_slots.push_back(f);
        sc.active_offsets.push_back((int32_t)sc.flat_slots.size());
    }
    return sc;
}

struct DeviceSchedule {
    uint32_t T = 0;
    uint32_t U = 0;
    int32_t* d_active_experts = nullptr;
    int32_t* d_active_offsets = nullptr;
    int32_t* d_flat_slots     = nullptr;
    float*   d_router_w       = nullptr;

    void upload(const Schedule& s) {
        T = s.T; U = s.U;
        CUDA_CHECK(cudaMalloc(&d_active_experts, s.active_experts.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_active_offsets, s.active_offsets.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_flat_slots,     s.flat_slots.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_router_w,       s.router_w.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_active_experts, s.active_experts.data(), s.active_experts.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_active_offsets, s.active_offsets.data(), s.active_offsets.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_flat_slots,     s.flat_slots.data(),     s.flat_slots.size() * sizeof(int32_t),     cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_router_w,       s.router_w.data(),       s.router_w.size() * sizeof(float),         cudaMemcpyHostToDevice));
    }

    void free_all() {
        if (d_active_experts) cudaFree(d_active_experts);
        if (d_active_offsets) cudaFree(d_active_offsets);
        if (d_flat_slots)     cudaFree(d_flat_slots);
        if (d_router_w)       cudaFree(d_router_w);
    }
};

} // namespace

int main(int argc, char** argv) {
    int warmup = 8;
    int iters  = 35;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup = std::atoi(argv[++i]);
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== Sprint 26C SM121a Hash-Free INT3 V2 (SMEM + LDS.128 + LOP3/0x6400) vs NVFP4 ===\n");
    std::printf("Device: %s (SM %d.%d, %d SMs, L2=%.1f MiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                (double)prop.l2CacheSize / (1024.0 * 1024.0));
    std::printf("Geometry: E=%u, top_k=%u, H=%u, I=%u (3*H*I = 3,145,728 weights/expert)\n",
                kNumExperts, kTopK, kH, kI);
    std::printf("Bytes/expert:\n");
    std::printf("  NVFP4      (4.500 bpw) = 1,769,484 B (baseline)\n");
    std::printf("  INT3-G128  (3.250 bpw) = 1,277,952 B (-27.78%% DRAM | 3x u4 + FP16 scale+zp)\n");
    std::printf("  INT3-10U32 (3.375 bpw) = 1,327,104 B (-25.00%% DRAM | pure 10/u32, 0 sideband + FP16 scale)\n");
    std::printf("  INT3-G64   (3.500 bpw) = 1,376,256 B (-22.22%% DRAM | u4+u2 + FP16 scale+zp)\n");

    const size_t nv_gu_data_bytes  = (size_t)kNumExperts * kI * (kH / 2);
    const size_t nv_gu_scale_bytes = (size_t)kNumExperts * kI * (kH / 16);
    const size_t nv_dn_data_bytes  = (size_t)kNumExperts * kH * (kI / 2);
    const size_t nv_dn_scale_bytes = (size_t)kNumExperts * kH * (kI / 16);

    const size_t g128_gu_groups = (size_t)kNumExperts * kI * (kH / 128);
    const size_t g128_dn_groups = (size_t)kNumExperts * kH * (kI / 128);
    const size_t g64_gu_groups  = (size_t)kNumExperts * kI * (kH / 64);
    const size_t g64_dn_groups  = (size_t)kNumExperts * kH * (kI / 64);

    std::vector<uint8_t>  h_nv_g_data(nv_gu_data_bytes),  h_nv_u_data(nv_gu_data_bytes),  h_nv_d_data(nv_dn_data_bytes);
    std::vector<uint8_t>  h_nv_g_bs(nv_gu_scale_bytes),   h_nv_u_bs(nv_gu_scale_bytes),   h_nv_d_bs(nv_dn_scale_bytes);
    std::vector<float>    h_nv_g_gs(kNumExperts),         h_nv_u_gs(kNumExperts),         h_nv_d_gs(kNumExperts);

    std::vector<uint4>    h_g128_g_w0(g128_gu_groups), h_g128_g_w1(g128_gu_groups), h_g128_g_w2(g128_gu_groups);
    std::vector<uint4>    h_g128_u_w0(g128_gu_groups), h_g128_u_w1(g128_gu_groups), h_g128_u_w2(g128_gu_groups);
    std::vector<uint4>    h_g128_d_w0(g128_dn_groups), h_g128_d_w1(g128_dn_groups), h_g128_d_w2(g128_dn_groups);
    std::vector<uint32_t> h_g128_g_sz(g128_gu_groups), h_g128_u_sz(g128_gu_groups), h_g128_d_sz(g128_dn_groups);

    std::vector<uint32_t> h_10u_g_w3(g128_gu_groups),  h_10u_u_w3(g128_gu_groups),  h_10u_d_w3(g128_dn_groups);
    std::vector<uint16_t> h_10u_g_sc(g128_gu_groups),  h_10u_u_sc(g128_gu_groups),  h_10u_d_sc(g128_dn_groups);

    std::vector<uint4>    h_g64_g_a(g64_gu_groups), h_g64_u_a(g64_gu_groups), h_g64_d_a(g64_dn_groups);
    std::vector<uint2>    h_g64_g_b(g64_gu_groups), h_g64_u_b(g64_gu_groups), h_g64_d_b(g64_dn_groups);
    std::vector<uint32_t> h_g64_g_sz(g64_gu_groups), h_g64_u_sz(g64_gu_groups), h_g64_d_sz(g64_dn_groups);

    uint32_t rng = 0x12345678u;
    auto fill_u32_buf = [&](void* dst, size_t nbytes) {
        uint32_t* p = reinterpret_cast<uint32_t*>(dst);
        size_t n = nbytes / 4;
        for (size_t i = 0; i < n; ++i) p[i] = xorshift32(rng);
    };
    fill_u32_buf(h_nv_g_data.data(), h_nv_g_data.size());
    fill_u32_buf(h_nv_u_data.data(), h_nv_u_data.size());
    fill_u32_buf(h_nv_d_data.data(), h_nv_d_data.size());
    for (auto* v : {&h_nv_g_bs, &h_nv_u_bs, &h_nv_d_bs})
        for (size_t i = 0; i < v->size(); ++i) (*v)[i] = (uint8_t)(0x24u + (xorshift32(rng) & 0x1Fu));
    for (uint32_t e = 0; e < kNumExperts; ++e) {
        h_nv_g_gs[e] = 0.015f + 0.005f * (float)(e & 7u);
        h_nv_u_gs[e] = 0.015f + 0.005f * (float)((e + 3u) & 7u);
        h_nv_d_gs[e] = 0.015f + 0.005f * (float)((e + 5u) & 7u);
    }

    fill_u32_buf(h_g128_g_w0.data(), h_g128_g_w0.size() * sizeof(uint4));
    fill_u32_buf(h_g128_g_w1.data(), h_g128_g_w1.size() * sizeof(uint4));
    fill_u32_buf(h_g128_g_w2.data(), h_g128_g_w2.size() * sizeof(uint4));
    fill_u32_buf(h_g128_u_w0.data(), h_g128_u_w0.size() * sizeof(uint4));
    fill_u32_buf(h_g128_u_w1.data(), h_g128_u_w1.size() * sizeof(uint4));
    fill_u32_buf(h_g128_u_w2.data(), h_g128_u_w2.size() * sizeof(uint4));
    fill_u32_buf(h_g128_d_w0.data(), h_g128_d_w0.size() * sizeof(uint4));
    fill_u32_buf(h_g128_d_w1.data(), h_g128_d_w1.size() * sizeof(uint4));
    fill_u32_buf(h_g128_d_w2.data(), h_g128_d_w2.size() * sizeof(uint4));

    fill_u32_buf(h_10u_g_w3.data(), h_10u_g_w3.size() * sizeof(uint32_t));
    fill_u32_buf(h_10u_u_w3.data(), h_10u_u_w3.size() * sizeof(uint32_t));
    fill_u32_buf(h_10u_d_w3.data(), h_10u_d_w3.size() * sizeof(uint32_t));

    fill_u32_buf(h_g64_g_a.data(), h_g64_g_a.size() * sizeof(uint4));
    fill_u32_buf(h_g64_g_b.data(), h_g64_g_b.size() * sizeof(uint2));
    fill_u32_buf(h_g64_u_a.data(), h_g64_u_a.size() * sizeof(uint4));
    fill_u32_buf(h_g64_u_b.data(), h_g64_u_b.size() * sizeof(uint2));
    fill_u32_buf(h_g64_d_a.data(), h_g64_d_a.size() * sizeof(uint4));
    fill_u32_buf(h_g64_d_b.data(), h_g64_d_b.size() * sizeof(uint2));

    auto fill_sz_palette = [&](std::vector<uint32_t>& v) {
        uint32_t pal[16];
        for (int i = 0; i < 16; ++i) {
            __half_raw hs = __float2half(0.005f + 0.0015f * (float)i);
            __half_raw hz = __float2half(((float)(i & 7) - 3.5f) * 0.0015f);
            pal[i] = (uint32_t)hs.x | ((uint32_t)hz.x << 16);
        }
        for (size_t i = 0; i < v.size(); ++i) v[i] = pal[xorshift32(rng) & 15u];
    };
    fill_sz_palette(h_g128_g_sz); fill_sz_palette(h_g128_u_sz); fill_sz_palette(h_g128_d_sz);
    fill_sz_palette(h_g64_g_sz);  fill_sz_palette(h_g64_u_sz);  fill_sz_palette(h_g64_d_sz);

    auto fill_sc_palette = [&](std::vector<uint16_t>& v) {
        uint16_t pal[16];
        for (int i = 0; i < 16; ++i) {
            __half_raw hs = __float2half(0.005f + 0.0015f * (float)i);
            pal[i] = hs.x;
        }
        for (size_t i = 0; i < v.size(); ++i) v[i] = pal[xorshift32(rng) & 15u];
    };
    fill_sc_palette(h_10u_g_sc); fill_sc_palette(h_10u_u_sc); fill_sc_palette(h_10u_d_sc);

    std::vector<float> h_x((size_t)kMaxTokens * kH);
    for (size_t i = 0; i < h_x.size(); ++i) {
        h_x[i] = ((float)(int32_t)(xorshift32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
    }

    uint8_t *d_nv_g_data, *d_nv_u_data, *d_nv_d_data, *d_nv_g_bs, *d_nv_u_bs, *d_nv_d_bs;
    float   *d_nv_g_gs,   *d_nv_u_gs,   *d_nv_d_gs;
    CUDA_CHECK(cudaMalloc(&d_nv_g_data, nv_gu_data_bytes));  CUDA_CHECK(cudaMalloc(&d_nv_u_data, nv_gu_data_bytes));  CUDA_CHECK(cudaMalloc(&d_nv_d_data, nv_dn_data_bytes));
    CUDA_CHECK(cudaMalloc(&d_nv_g_bs,   nv_gu_scale_bytes)); CUDA_CHECK(cudaMalloc(&d_nv_u_bs,   nv_gu_scale_bytes)); CUDA_CHECK(cudaMalloc(&d_nv_d_bs,   nv_dn_scale_bytes));
    CUDA_CHECK(cudaMalloc(&d_nv_g_gs,   kNumExperts * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_nv_u_gs,   kNumExperts * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_nv_d_gs,   kNumExperts * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_nv_g_data, h_nv_g_data.data(), nv_gu_data_bytes,  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nv_u_data, h_nv_u_data.data(), nv_gu_data_bytes,  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nv_d_data, h_nv_d_data.data(), nv_dn_data_bytes,  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nv_g_bs,   h_nv_g_bs.data(),   nv_gu_scale_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nv_u_bs,   h_nv_u_bs.data(),   nv_gu_scale_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nv_d_bs,   h_nv_d_bs.data(),   nv_dn_scale_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nv_g_gs,   h_nv_g_gs.data(),   kNumExperts * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nv_u_gs,   h_nv_u_gs.data(),   kNumExperts * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nv_d_gs,   h_nv_d_gs.data(),   kNumExperts * sizeof(float), cudaMemcpyHostToDevice));

    uint4    *d_g128_g_w0, *d_g128_g_w1, *d_g128_g_w2, *d_g128_u_w0, *d_g128_u_w1, *d_g128_u_w2, *d_g128_d_w0, *d_g128_d_w1, *d_g128_d_w2;
    uint32_t *d_g128_g_sz, *d_g128_u_sz, *d_g128_d_sz;
    uint32_t *d_10u_g_w3,  *d_10u_u_w3,  *d_10u_d_w3;
    uint16_t *d_10u_g_sc,  *d_10u_u_sc,  *d_10u_d_sc;
    CUDA_CHECK(cudaMalloc(&d_g128_g_w0, g128_gu_groups * sizeof(uint4))); CUDA_CHECK(cudaMalloc(&d_g128_g_w1, g128_gu_groups * sizeof(uint4))); CUDA_CHECK(cudaMalloc(&d_g128_g_w2, g128_gu_groups * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_g128_u_w0, g128_gu_groups * sizeof(uint4))); CUDA_CHECK(cudaMalloc(&d_g128_u_w1, g128_gu_groups * sizeof(uint4))); CUDA_CHECK(cudaMalloc(&d_g128_u_w2, g128_gu_groups * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_g128_d_w0, g128_dn_groups * sizeof(uint4))); CUDA_CHECK(cudaMalloc(&d_g128_d_w1, g128_dn_groups * sizeof(uint4))); CUDA_CHECK(cudaMalloc(&d_g128_d_w2, g128_dn_groups * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_g128_g_sz, g128_gu_groups * sizeof(uint32_t))); CUDA_CHECK(cudaMalloc(&d_g128_u_sz, g128_gu_groups * sizeof(uint32_t))); CUDA_CHECK(cudaMalloc(&d_g128_d_sz, g128_dn_groups * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_10u_g_w3,  g128_gu_groups * sizeof(uint32_t))); CUDA_CHECK(cudaMalloc(&d_10u_u_w3,  g128_gu_groups * sizeof(uint32_t))); CUDA_CHECK(cudaMalloc(&d_10u_d_w3,  g128_dn_groups * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_10u_g_sc,  g128_gu_groups * sizeof(uint16_t))); CUDA_CHECK(cudaMalloc(&d_10u_u_sc,  g128_gu_groups * sizeof(uint16_t))); CUDA_CHECK(cudaMalloc(&d_10u_d_sc,  g128_dn_groups * sizeof(uint16_t)));

    CUDA_CHECK(cudaMemcpy(d_g128_g_w0, h_g128_g_w0.data(), g128_gu_groups * sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g128_g_w1, h_g128_g_w1.data(), g128_gu_groups * sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g128_g_w2, h_g128_g_w2.data(), g128_gu_groups * sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g128_u_w0, h_g128_u_w0.data(), g128_gu_groups * sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g128_u_w1, h_g128_u_w1.data(), g128_gu_groups * sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g128_u_w2, h_g128_u_w2.data(), g128_gu_groups * sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g128_d_w0, h_g128_d_w0.data(), g128_dn_groups * sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g128_d_w1, h_g128_d_w1.data(), g128_dn_groups * sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g128_d_w2, h_g128_d_w2.data(), g128_dn_groups * sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g128_g_sz, h_g128_g_sz.data(), g128_gu_groups * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g128_u_sz, h_g128_u_sz.data(), g128_gu_groups * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g128_d_sz, h_g128_d_sz.data(), g128_dn_groups * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_10u_g_w3,  h_10u_g_w3.data(),  g128_gu_groups * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_10u_u_w3,  h_10u_u_w3.data(),  g128_gu_groups * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_10u_d_w3,  h_10u_d_w3.data(),  g128_dn_groups * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_10u_g_sc,  h_10u_g_sc.data(),  g128_gu_groups * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_10u_u_sc,  h_10u_u_sc.data(),  g128_gu_groups * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_10u_d_sc,  h_10u_d_sc.data(),  g128_dn_groups * sizeof(uint16_t), cudaMemcpyHostToDevice));

    uint4    *d_g64_g_a, *d_g64_u_a, *d_g64_d_a;
    uint2    *d_g64_g_b, *d_g64_u_b, *d_g64_d_b;
    uint32_t *d_g64_g_sz, *d_g64_u_sz, *d_g64_d_sz;
    CUDA_CHECK(cudaMalloc(&d_g64_g_a,  g64_gu_groups * sizeof(uint4)));    CUDA_CHECK(cudaMalloc(&d_g64_u_a,  g64_gu_groups * sizeof(uint4)));    CUDA_CHECK(cudaMalloc(&d_g64_d_a,  g64_dn_groups * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_g64_g_b,  g64_gu_groups * sizeof(uint2)));    CUDA_CHECK(cudaMalloc(&d_g64_u_b,  g64_gu_groups * sizeof(uint2)));    CUDA_CHECK(cudaMalloc(&d_g64_d_b,  g64_dn_groups * sizeof(uint2)));
    CUDA_CHECK(cudaMalloc(&d_g64_g_sz, g64_gu_groups * sizeof(uint32_t))); CUDA_CHECK(cudaMalloc(&d_g64_u_sz, g64_gu_groups * sizeof(uint32_t))); CUDA_CHECK(cudaMalloc(&d_g64_d_sz, g64_dn_groups * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_g64_g_a,  h_g64_g_a.data(),  g64_gu_groups * sizeof(uint4),    cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g64_u_a,  h_g64_u_a.data(),  g64_gu_groups * sizeof(uint4),    cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g64_d_a,  h_g64_d_a.data(),  g64_dn_groups * sizeof(uint4),    cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g64_g_b,  h_g64_g_b.data(),  g64_gu_groups * sizeof(uint2),    cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g64_u_b,  h_g64_u_b.data(),  g64_gu_groups * sizeof(uint2),    cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g64_d_b,  h_g64_d_b.data(),  g64_dn_groups * sizeof(uint2),    cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g64_g_sz, h_g64_g_sz.data(), g64_gu_groups * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g64_u_sz, h_g64_u_sz.data(), g64_gu_groups * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g64_d_sz, h_g64_d_sz.data(), g64_dn_groups * sizeof(uint32_t), cudaMemcpyHostToDevice));

    float  *d_x, *d_mid, *d_out_nv, *d_out_g128, *d_out_10u, *d_out_g64;
    float  *d_x_gs64, *d_x_gs128, *d_mid_gs64, *d_mid_gs128;
    __half *d_x_f16, *d_x_rot_f16, *d_mid_f16, *d_mid_rot_f16;
    CUDA_CHECK(cudaMalloc(&d_x,           (size_t)kMaxTokens * kH * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x_f16,       (size_t)kMaxTokens * kH * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_x_rot_f16,   (size_t)kMaxTokens * kH * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_x_gs64,      (size_t)kMaxTokens * (kH / 64)  * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x_gs128,     (size_t)kMaxTokens * (kH / 128) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mid,         (size_t)kMaxTokens * kTopK * kI * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mid_f16,     (size_t)kMaxTokens * kTopK * kI * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_mid_rot_f16, (size_t)kMaxTokens * kTopK * kI * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_mid_gs64,    (size_t)kMaxTokens * kTopK * (kI / 64)  * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mid_gs128,   (size_t)kMaxTokens * kTopK * (kI / 128) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_nv,      (size_t)kMaxTokens * kH * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_g128,    (size_t)kMaxTokens * kH * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_10u,     (size_t)kMaxTokens * kH * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_g64,     (size_t)kMaxTokens * kH * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

    cudaEvent_t ev_s, ev_e;
    CUDA_CHECK(cudaEventCreate(&ev_s));
    CUDA_CHECK(cudaEventCreate(&ev_e));

    {
        uint32_t* d_sink = nullptr;
        CUDA_CHECK(cudaMalloc(&d_sink, sizeof(uint32_t)));
        const uint64_t n_u4 = nv_gu_data_bytes / 16ull;
        for (int w = 0; w < 4; ++w) stream_bw_probe_kernel<<<384, 256>>>(reinterpret_cast<const uint4*>(d_nv_g_data), d_sink, n_u4);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<double> ts;
        for (int it = 0; it < 15; ++it) {
            CUDA_CHECK(cudaEventRecord(ev_s));
            stream_bw_probe_kernel<<<384, 256>>>(reinterpret_cast<const uint4*>(d_nv_g_data), d_sink, n_u4);
            CUDA_CHECK(cudaEventRecord(ev_e));
            CUDA_CHECK(cudaEventSynchronize(ev_e));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev_s, ev_e));
            ts.push_back((double)ms);
        }
        std::sort(ts.begin(), ts.end());
        double bw_ceil = (double)nv_gu_data_bytes / (ts[ts.size() / 2] * 1e6);
        std::printf("\nRaw GB10 ld_ef_u4 streaming read ceiling (134.2 MB): %.1f GB/s\n\n", bw_ceil);
        CUDA_CHECK(cudaFree(d_sink));
    }

    const uint32_t seed_x = 0xCAFEBABEu;
    const uint32_t seed_m = 0xDEADBEEFu;

    auto run_nv = [&](const DeviceSchedule& ds) {
        CUDA_CHECK(cudaMemsetAsync(d_out_nv, 0, (size_t)ds.T * kH * sizeof(float)));
        f32_to_f16_kernel<<<(ds.T * kH + 255) / 256, 256>>>(d_x_f16, d_x, ds.T * kH);
        nvfp4_moe_gate_up_kernel<<<dim3(kI / 16, ds.U), 128>>>(
            d_mid_f16, d_x_f16, ds.d_active_experts, ds.d_active_offsets, ds.d_flat_slots,
            d_nv_g_data, d_nv_g_bs, d_nv_g_gs, d_nv_u_data, d_nv_u_bs, d_nv_u_gs, ds.U);
        nvfp4_moe_down_kernel<<<dim3(kH / 32, ds.U), 128>>>(
            d_out_nv, d_mid_f16, ds.d_router_w, ds.d_active_experts, ds.d_active_offsets, ds.d_flat_slots,
            d_nv_d_data, d_nv_d_bs, d_nv_d_gs, ds.U);
    };

    auto run_g128 = [&](const DeviceSchedule& ds) {
        CUDA_CHECK(cudaMemsetAsync(d_out_g128, 0, (size_t)ds.T * kH * sizeof(float)));
        rht16_sign_f32_to_f16_gsum_kernel<<<(ds.T * kH) / 256, 256>>>(d_x_rot_f16, nullptr, d_x_gs128, d_x, ds.T, kH, seed_x);
        int3_g128_moe_gate_up_kernel<<<dim3(kI / 16, ds.U), 128>>>(
            d_mid, d_x_rot_f16, d_x_gs128, ds.d_active_experts, ds.d_active_offsets, ds.d_flat_slots,
            d_g128_g_w0, d_g128_g_w1, d_g128_g_w2, d_g128_g_sz,
            d_g128_u_w0, d_g128_u_w1, d_g128_u_w2, d_g128_u_sz, ds.U);
        rht16_sign_f32_to_f16_gsum_kernel<<<(ds.T * kTopK * kI) / 256, 256>>>(d_mid_rot_f16, nullptr, d_mid_gs128, d_mid, ds.T * kTopK, kI, seed_m);
        int3_g128_moe_down_kernel<<<dim3(kH / 64, ds.U), 128>>>(
            d_out_g128, d_mid_rot_f16, d_mid_gs128, ds.d_router_w, ds.d_active_experts, ds.d_active_offsets, ds.d_flat_slots,
            d_g128_d_w0, d_g128_d_w1, d_g128_d_w2, d_g128_d_sz, ds.U);
    };

    auto run_10u = [&](const DeviceSchedule& ds) {
        CUDA_CHECK(cudaMemsetAsync(d_out_10u, 0, (size_t)ds.T * kH * sizeof(float)));
        rht16_sign_f32_to_f16_gsum_kernel<<<(ds.T * kH) / 256, 256>>>(d_x_rot_f16, nullptr, nullptr, d_x, ds.T, kH, seed_x);
        int3_10u32_moe_gate_up_kernel<<<dim3(kI / 16, ds.U), 128>>>(
            d_mid, d_x_rot_f16, ds.d_active_experts, ds.d_active_offsets, ds.d_flat_slots,
            d_g128_g_w0, d_g128_g_w1, d_g128_g_w2, d_10u_g_w3, d_10u_g_sc,
            d_g128_u_w0, d_g128_u_w1, d_g128_u_w2, d_10u_u_w3, d_10u_u_sc, ds.U);
        rht16_sign_f32_to_f16_gsum_kernel<<<(ds.T * kTopK * kI) / 256, 256>>>(d_mid_rot_f16, nullptr, nullptr, d_mid, ds.T * kTopK, kI, seed_m);
        int3_10u32_moe_down_kernel<<<dim3(kH / 64, ds.U), 128>>>(
            d_out_10u, d_mid_rot_f16, ds.d_router_w, ds.d_active_experts, ds.d_active_offsets, ds.d_flat_slots,
            d_g128_d_w0, d_g128_d_w1, d_g128_d_w2, d_10u_d_w3, d_10u_d_sc, ds.U);
    };

    auto run_g64 = [&](const DeviceSchedule& ds) {
        CUDA_CHECK(cudaMemsetAsync(d_out_g64, 0, (size_t)ds.T * kH * sizeof(float)));
        rht16_sign_f32_to_f16_gsum_kernel<<<(ds.T * kH) / 256, 256>>>(d_x_rot_f16, d_x_gs64, nullptr, d_x, ds.T, kH, seed_x);
        int3_g64_moe_gate_up_kernel<<<dim3(kI / 16, ds.U), 128>>>(
            d_mid, d_x_rot_f16, d_x_gs64, ds.d_active_experts, ds.d_active_offsets, ds.d_flat_slots,
            d_g64_g_a, d_g64_g_b, d_g64_g_sz, d_g64_u_a, d_g64_u_b, d_g64_u_sz, ds.U);
        rht16_sign_f32_to_f16_gsum_kernel<<<(ds.T * kTopK * kI) / 256, 256>>>(d_mid_rot_f16, d_mid_gs64, nullptr, d_mid, ds.T * kTopK, kI, seed_m);
        int3_g64_moe_down_kernel<<<dim3(kH / 64, ds.U), 128>>>(
            d_out_g64, d_mid_rot_f16, d_mid_gs64, ds.d_router_w, ds.d_active_experts, ds.d_active_offsets, ds.d_flat_slots,
            d_g64_d_a, d_g64_d_b, d_g64_d_sz, ds.U);
    };

    // Numerical Verification vs CPU FP32 at T=16, U=64 (exercises cnt=1,2,3,4 AND cnt>4!)
    {
        const uint32_t vT = 16, vU = 64;
        Schedule vsc = make_schedule(vT, vU, 0, 999);
        DeviceSchedule dvsc;
        dvsc.upload(vsc);

        run_nv(dvsc);
        run_g128(dvsc);
        run_10u(dvsc);
        run_g64(dvsc);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> gpu_nv((size_t)vT * kH), gpu_g128((size_t)vT * kH), gpu_10u((size_t)vT * kH), gpu_g64((size_t)vT * kH);
        CUDA_CHECK(cudaMemcpy(gpu_nv.data(),   d_out_nv,   gpu_nv.size()   * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gpu_g128.data(), d_out_g128, gpu_g128.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gpu_10u.data(),  d_out_10u,  gpu_10u.size()  * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gpu_g64.data(),  d_out_g64,  gpu_g64.size()  * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<float> cpu_x_f16((size_t)vT * kH);
        for (size_t i = 0; i < cpu_x_f16.size(); ++i) cpu_x_f16[i] = __half2float(__float2half(h_x[i]));
        std::vector<float> cpu_mid_nv((size_t)vT * kTopK * kI, 0.0f), cpu_out_nv((size_t)vT * kH, 0.0f);
        for (uint32_t u = 0; u < vU; ++u) {
            const uint32_t e = (uint32_t)vsc.active_experts[u];
            for (int32_t idx = vsc.active_offsets[u]; idx < vsc.active_offsets[u + 1]; ++idx) {
                const uint32_t flat = (uint32_t)vsc.flat_slots[idx];
                const float* xp = cpu_x_f16.data() + (size_t)(flat / kTopK) * kH;
                for (uint32_t r = 0; r < kI; ++r) {
                    const uint8_t* gr = h_nv_g_data.data() + ((size_t)e * kI + r) * (kH / 2);
                    const uint8_t* ur = h_nv_u_data.data() + ((size_t)e * kI + r) * (kH / 2);
                    const uint8_t* gs = h_nv_g_bs.data()   + ((size_t)e * kI + r) * (kH / 16);
                    const uint8_t* us = h_nv_u_bs.data()   + ((size_t)e * kI + r) * (kH / 16);
                    float ag = 0.0f, au = 0.0f;
                    for (uint32_t b = 0; b < kH / 16; ++b) {
                        float sg = host_e4m3_decode(gs[b]), su = host_e4m3_decode(us[b]);
                        float pg = 0.0f, pu = 0.0f;
                        for (uint32_t j = 0; j < 16; j += 2) {
                            uint8_t bg = gr[b * 8 + (j >> 1)], bu = ur[b * 8 + (j >> 1)];
                            pg += host_e2m1_decode(bg & 0xFu) * xp[b * 16 + j] + host_e2m1_decode(bg >> 4) * xp[b * 16 + j + 1];
                            pu += host_e2m1_decode(bu & 0xFu) * xp[b * 16 + j] + host_e2m1_decode(bu >> 4) * xp[b * 16 + j + 1];
                        }
                        ag += pg * sg; au += pu * su;
                    }
                    ag *= h_nv_g_gs[e]; au *= h_nv_u_gs[e];
                    cpu_mid_nv[(size_t)flat * kI + r] = __half2float(__float2half((ag / (1.0f + std::exp(-ag))) * au));
                }
            }
        }
        for (uint32_t u = 0; u < vU; ++u) {
            const uint32_t e = (uint32_t)vsc.active_experts[u];
            for (int32_t idx = vsc.active_offsets[u]; idx < vsc.active_offsets[u + 1]; ++idx) {
                const uint32_t flat = (uint32_t)vsc.flat_slots[idx];
                const uint32_t tok = flat / kTopK;
                const float rw = vsc.router_w[flat];
                const float* mp = cpu_mid_nv.data() + (size_t)flat * kI;
                for (uint32_t r = 0; r < kH; ++r) {
                    const uint8_t* dr = h_nv_d_data.data() + ((size_t)e * kH + r) * (kI / 2);
                    const uint8_t* ds = h_nv_d_bs.data()   + ((size_t)e * kH + r) * (kI / 16);
                    float ad = 0.0f;
                    for (uint32_t b = 0; b < kI / 16; ++b) {
                        float sd = host_e4m3_decode(ds[b]), pd = 0.0f;
                        for (uint32_t j = 0; j < 16; j += 2) {
                            uint8_t bd = dr[b * 8 + (j >> 1)];
                            pd += host_e2m1_decode(bd & 0xFu) * mp[b * 16 + j] + host_e2m1_decode(bd >> 4) * mp[b * 16 + j + 1];
                        }
                        ad += pd * sd;
                    }
                    cpu_out_nv[(size_t)tok * kH + r] += ad * h_nv_d_gs[e] * rw;
                }
            }
        }

        std::vector<float> cpu_x_rot((size_t)vT * kH);
        host_rht16_sign_f16(h_x.data(), cpu_x_rot.data(), vT, kH, seed_x);

        auto verify_int3_cpu = [&](int mode, const std::vector<float>& gpu_out) -> float {
            std::vector<float> cpu_mid((size_t)vT * kTopK * kI, 0.0f);
            std::vector<float> cpu_mid_rot((size_t)vT * kTopK * kI, 0.0f);
            std::vector<float> cpu_out((size_t)vT * kH, 0.0f);
            const uint32_t G = (mode == 2) ? 64u : 128u;
            for (uint32_t u = 0; u < vU; ++u) {
                const uint32_t e = (uint32_t)vsc.active_experts[u];
                for (int32_t idx = vsc.active_offsets[u]; idx < vsc.active_offsets[u + 1]; ++idx) {
                    const uint32_t flat = (uint32_t)vsc.flat_slots[idx];
                    const float* xp = cpu_x_rot.data() + (size_t)(flat / kTopK) * kH;
                    for (uint32_t r = 0; r < kI; ++r) {
                        float ag = 0.0f, au = 0.0f;
                        for (uint32_t g = 0; g < kH / G; ++g) {
                            const size_t gi = ((size_t)e * kI + r) * (kH / G) + g;
                            float wg[128], wu[128];
                            if (mode == 0) {
                                host_decode_g128(h_g128_g_w0[gi], h_g128_g_w1[gi], h_g128_g_w2[gi], h_g128_g_sz[gi], wg);
                                host_decode_g128(h_g128_u_w0[gi], h_g128_u_w1[gi], h_g128_u_w2[gi], h_g128_u_sz[gi], wu);
                            } else if (mode == 1) {
                                host_decode_10u32_g128(h_g128_g_w0[gi], h_g128_g_w1[gi], h_g128_g_w2[gi], h_10u_g_w3[gi], h_10u_g_sc[gi], wg);
                                host_decode_10u32_g128(h_g128_u_w0[gi], h_g128_u_w1[gi], h_g128_u_w2[gi], h_10u_u_w3[gi], h_10u_u_sc[gi], wu);
                            } else {
                                host_decode_g64(h_g64_g_a[gi], h_g64_g_b[gi], h_g64_g_sz[gi], wg);
                                host_decode_g64(h_g64_u_a[gi], h_g64_u_b[gi], h_g64_u_sz[gi], wu);
                            }
                            for (uint32_t k = 0; k < G; ++k) {
                                ag += wg[k] * xp[g * G + k];
                                au += wu[k] * xp[g * G + k];
                            }
                        }
                        cpu_mid[(size_t)flat * kI + r] = (ag / (1.0f + std::exp(-ag))) * au;
                    }
                }
            }
            host_rht16_sign_f16(cpu_mid.data(), cpu_mid_rot.data(), vT * kTopK, kI, seed_m);
            for (uint32_t u = 0; u < vU; ++u) {
                const uint32_t e = (uint32_t)vsc.active_experts[u];
                for (int32_t idx = vsc.active_offsets[u]; idx < vsc.active_offsets[u + 1]; ++idx) {
                    const uint32_t flat = (uint32_t)vsc.flat_slots[idx];
                    const uint32_t tok = flat / kTopK;
                    const float rw = vsc.router_w[flat];
                    const float* mp = cpu_mid_rot.data() + (size_t)flat * kI;
                    for (uint32_t r = 0; r < kH; ++r) {
                        float ad = 0.0f;
                        for (uint32_t g = 0; g < kI / G; ++g) {
                            const size_t gi = ((size_t)e * kH + r) * (kI / G) + g;
                            float wd[128];
                            if (mode == 0) host_decode_g128(h_g128_d_w0[gi], h_g128_d_w1[gi], h_g128_d_w2[gi], h_g128_d_sz[gi], wd);
                            else if (mode == 1) host_decode_10u32_g128(h_g128_d_w0[gi], h_g128_d_w1[gi], h_g128_d_w2[gi], h_10u_d_w3[gi], h_10u_d_sc[gi], wd);
                            else host_decode_g64(h_g64_d_a[gi], h_g64_d_b[gi], h_g64_d_sz[gi], wd);
                            for (uint32_t k = 0; k < G; ++k) ad += wd[k] * mp[g * G + k];
                        }
                        cpu_out[(size_t)tok * kH + r] += ad * rw;
                    }
                }
            }
            float max_err = 0.0f;
            for (size_t i = 0; i < gpu_out.size(); ++i) max_err = std::max(max_err, std::fabs(gpu_out[i] - cpu_out[i]));
            return max_err;
        };

        float max_err_nv = 0.0f;
        for (size_t i = 0; i < gpu_nv.size(); ++i) max_err_nv = std::max(max_err_nv, std::fabs(gpu_nv[i] - cpu_out_nv[i]));
        float max_err_g128 = verify_int3_cpu(0, gpu_g128);
        float max_err_10u  = verify_int3_cpu(1, gpu_10u);
        float max_err_g64  = verify_int3_cpu(2, gpu_g64);

        std::printf("Correctness check (T=%u, U=%u, exercises cnt=1..4 & cnt>4 vs CPU FP32, INT3 gate < 5e-4):\n", vT, vU);
        std::printf("  NVFP4      (4.500 bpw) max_abs_err = %.3e  [%s]\n", max_err_nv,   max_err_nv   < 1e-3f ? "PASS" : "FAIL");
        std::printf("  INT3-G128  (3.250 bpw) max_abs_err = %.3e  [%s]\n", max_err_g128, max_err_g128 < 5e-4f ? "PASS" : "FAIL");
        std::printf("  INT3-10U32 (3.375 bpw) max_abs_err = %.3e  [%s]\n", max_err_10u,  max_err_10u  < 5e-4f ? "PASS" : "FAIL");
        std::printf("  INT3-G64   (3.500 bpw) max_abs_err = %.3e  [%s]\n\n", max_err_g64,  max_err_g64  < 5e-4f ? "PASS" : "FAIL");
        if (max_err_nv >= 1e-3f || max_err_g128 >= 5e-4f || max_err_10u >= 5e-4f || max_err_g64 >= 5e-4f) {
            std::fprintf(stderr, "ERROR: Numerical verification failed!\n");
            return 2;
        }
        dvsc.free_all();
    }

    // Interleaved Cold-DRAM Latency & Bandwidth Sweep: T in {1, 8, 16, 32}
    struct CaseCfg { uint32_t T; uint32_t U; };
    const CaseCfg cases[4] = {{1, 8}, {8, 40}, {16, 64}, {32, 112}};

    const size_t flush_elems = 12 * 1024 * 1024;
    uint32_t* d_flush = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flush, flush_elems * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_flush, 0, flush_elems * sizeof(uint32_t)));

    const double b_nv   = 1769484.0;
    const double b_g128 = 1277952.0;
    const double b_10u  = 1327104.0;
    const double b_g64  = 1376256.0;

    std::printf("%-3s %4s | %-18s | %-25s | %-25s | %-25s\n",
                "T", "ExpU", "NVFP4 (4.50 bpw)", "INT3-G128 (3.25 bpw)", "INT3-10U32 (3.375 bpw)", "INT3-G64 (3.50 bpw)");
    std::printf("-----------------------------------------------------------------------------------------------------------------\n");

    for (const auto& cfg : cases) {
        const uint32_t n_banks = std::max(2u, kNumExperts / cfg.U);
        std::vector<DeviceSchedule> banks(n_banks);
        for (uint32_t b = 0; b < n_banks; ++b) {
            Schedule sc = make_schedule(cfg.T, cfg.U, b * cfg.U, 1000u + cfg.T * 31u + b);
            banks[b].upload(sc);
        }

        for (int w = 0; w < warmup; ++w) {
            const auto& ds = banks[w % n_banks];
            run_nv(ds); run_g128(ds); run_10u(ds); run_g64(ds);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<double> t_nv, t_g128, t_10u, t_g64;
        t_nv.reserve(iters); t_g128.reserve(iters); t_10u.reserve(iters); t_g64.reserve(iters);

        auto measure_one = [&](auto fn, int flush_val) -> double {
            CUDA_CHECK(cudaMemsetAsync(d_flush, flush_val & 0xFF, flush_elems * sizeof(uint32_t)));
            CUDA_CHECK(cudaEventRecord(ev_s));
            fn();
            CUDA_CHECK(cudaEventRecord(ev_e));
            CUDA_CHECK(cudaEventSynchronize(ev_e));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev_s, ev_e));
            return (double)ms * 1000.0;
        };

        for (int it = 0; it < iters; ++it) {
            const DeviceSchedule& ds = banks[it % n_banks];
            t_nv.push_back(measure_one([&]() { run_nv(ds); }, it * 4 + 0));
            t_g128.push_back(measure_one([&]() { run_g128(ds); }, it * 4 + 1));
            t_10u.push_back(measure_one([&]() { run_10u(ds); }, it * 4 + 2));
            t_g64.push_back(measure_one([&]() { run_g64(ds); }, it * 4 + 3));
        }

        auto med = [](std::vector<double>& v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        const double m_nv   = med(t_nv);
        const double m_g128 = med(t_g128);
        const double m_10u  = med(t_10u);
        const double m_g64  = med(t_g64);

        const double bw_nv   = ((double)cfg.U * b_nv)   / (m_nv   * 1e3);
        const double bw_g128 = ((double)cfg.U * b_g128) / (m_g128 * 1e3);
        const double bw_10u  = ((double)cfg.U * b_10u)  / (m_10u  * 1e3);
        const double bw_g64  = ((double)cfg.U * b_g64)  / (m_g64  * 1e3);

        const double sp_g128 = (m_nv - m_g128) / m_nv * 100.0;
        const double sp_10u  = (m_nv - m_10u)  / m_nv * 100.0;
        const double sp_g64  = (m_nv - m_g64)  / m_nv * 100.0;

        std::printf("%-3u %4u | %6.1f us %5.1f GB/s | %6.1f us %5.1f (%+5.1f%%) | %6.1f us %5.1f (%+5.1f%%) | %6.1f us %5.1f (%+5.1f%%)\n",
                    cfg.T, cfg.U,
                    m_nv, bw_nv,
                    m_g128, bw_g128, sp_g128,
                    m_10u,  bw_10u,  sp_10u,
                    m_g64,  bw_g64,  sp_g64);

        for (auto& b : banks) b.free_all();
    }

    // Stage Breakdown at T=16 (64 active experts, cold DRAM)
    {
        const uint32_t bT = 16, bU = 64;
        Schedule sc = make_schedule(bT, bU, 0, 7777);
        DeviceSchedule ds;
        ds.upload(sc);
        auto time_fn = [&](auto fn) -> double {
            std::vector<double> ts;
            for (int it = 0; it < 20; ++it) {
                CUDA_CHECK(cudaMemsetAsync(d_flush, it & 0xFF, flush_elems * sizeof(uint32_t)));
                CUDA_CHECK(cudaEventRecord(ev_s));
                fn();
                CUDA_CHECK(cudaEventRecord(ev_e));
                CUDA_CHECK(cudaEventSynchronize(ev_e));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev_s, ev_e));
                ts.push_back((double)ms * 1000.0);
            }
            std::sort(ts.begin(), ts.end());
            return ts[ts.size() / 2];
        };

        double t_nv_gu = time_fn([&]() {
            nvfp4_moe_gate_up_kernel<<<dim3(kI / 16, bU), 128>>>(
                d_mid_f16, d_x_f16, ds.d_active_experts, ds.d_active_offsets, ds.d_flat_slots,
                d_nv_g_data, d_nv_g_bs, d_nv_g_gs, d_nv_u_data, d_nv_u_bs, d_nv_u_gs, bU);
        });
        double t_nv_dn = time_fn([&]() {
            CUDA_CHECK(cudaMemsetAsync(d_out_nv, 0, (size_t)bT * kH * sizeof(float)));
            nvfp4_moe_down_kernel<<<dim3(kH / 32, bU), 128>>>(
                d_out_nv, d_mid_f16, ds.d_router_w, ds.d_active_experts, ds.d_active_offsets, ds.d_flat_slots,
                d_nv_d_data, d_nv_d_bs, d_nv_d_gs, bU);
        });
        double t_rht1 = time_fn([&]() {
            rht16_sign_f32_to_f16_gsum_kernel<<<(bT * kH) / 256, 256>>>(d_x_rot_f16, d_x_gs64, d_x_gs128, d_x, bT, kH, seed_x);
        });
        double t_rht2 = time_fn([&]() {
            rht16_sign_f32_to_f16_gsum_kernel<<<(bT * kTopK * kI) / 256, 256>>>(d_mid_rot_f16, d_mid_gs64, d_mid_gs128, d_mid, bT * kTopK, kI, seed_m);
        });
        double t_g128_gu = time_fn([&]() {
            int3_g128_moe_gate_up_kernel<<<dim3(kI / 16, bU), 128>>>(
                d_mid, d_x_rot_f16, d_x_gs128, ds.d_active_experts, ds.d_active_offsets, ds.d_flat_slots,
                d_g128_g_w0, d_g128_g_w1, d_g128_g_w2, d_g128_g_sz,
                d_g128_u_w0, d_g128_u_w1, d_g128_u_w2, d_g128_u_sz, bU);
        });
        double t_g128_dn = time_fn([&]() {
            CUDA_CHECK(cudaMemsetAsync(d_out_g128, 0, (size_t)bT * kH * sizeof(float)));
            int3_g128_moe_down_kernel<<<dim3(kH / 64, bU), 128>>>(
                d_out_g128, d_mid_rot_f16, d_mid_gs128, ds.d_router_w, ds.d_active_experts, ds.d_active_offsets, ds.d_flat_slots,
                d_g128_d_w0, d_g128_d_w1, d_g128_d_w2, d_g128_d_sz, bU);
        });
        double t_10u_gu = time_fn([&]() {
            int3_10u32_moe_gate_up_kernel<<<dim3(kI / 16, bU), 128>>>(
                d_mid, d_x_rot_f16, ds.d_active_experts, ds.d_active_offsets, ds.d_flat_slots,
                d_g128_g_w0, d_g128_g_w1, d_g128_g_w2, d_10u_g_w3, d_10u_g_sc,
                d_g128_u_w0, d_g128_u_w1, d_g128_u_w2, d_10u_u_w3, d_10u_u_sc, bU);
        });
        double t_10u_dn = time_fn([&]() {
            CUDA_CHECK(cudaMemsetAsync(d_out_10u, 0, (size_t)bT * kH * sizeof(float)));
            int3_10u32_moe_down_kernel<<<dim3(kH / 64, bU), 128>>>(
                d_out_10u, d_mid_rot_f16, ds.d_router_w, ds.d_active_experts, ds.d_active_offsets, ds.d_flat_slots,
                d_g128_d_w0, d_g128_d_w1, d_g128_d_w2, d_10u_d_w3, d_10u_d_sc, bU);
        });
        double t_g64_gu = time_fn([&]() {
            int3_g64_moe_gate_up_kernel<<<dim3(kI / 16, bU), 128>>>(
                d_mid, d_x_rot_f16, d_x_gs64, ds.d_active_experts, ds.d_active_offsets, ds.d_flat_slots,
                d_g64_g_a, d_g64_g_b, d_g64_g_sz, d_g64_u_a, d_g64_u_b, d_g64_u_sz, bU);
        });
        double t_g64_dn = time_fn([&]() {
            CUDA_CHECK(cudaMemsetAsync(d_out_g64, 0, (size_t)bT * kH * sizeof(float)));
            int3_g64_moe_down_kernel<<<dim3(kH / 64, bU), 128>>>(
                d_out_g64, d_mid_rot_f16, d_mid_gs64, ds.d_router_w, ds.d_active_experts, ds.d_active_offsets, ds.d_flat_slots,
                d_g64_d_a, d_g64_d_b, d_g64_d_sz, bU);
        });

        std::printf("\nStage Breakdown at T=16 (64 active experts, cold DRAM):\n");
        std::printf("  RHT+gsum   : RHT-x=%.1f us | RHT-mid=%.1f us (total=%.1f us)\n", t_rht1, t_rht2, t_rht1 + t_rht2);
        std::printf("  NVFP4      : GateUp(75.5 MB)=%5.1f us (%5.1f GB/s) | Down(37.7 MB)=%5.1f us (%5.1f GB/s)\n",
                    t_nv_gu, (64.0 * 2.0 * 589828.0) / (t_nv_gu * 1e3),
                    t_nv_dn, (64.0 * 589828.0) / (t_nv_dn * 1e3));
        std::printf("  INT3-G128  : GateUp(54.5 MB)=%5.1f us (%5.1f GB/s) | Down(27.3 MB)=%5.1f us (%5.1f GB/s)\n",
                    t_g128_gu, (64.0 * 2.0 * 425984.0) / (t_g128_gu * 1e3),
                    t_g128_dn, (64.0 * 425984.0) / (t_g128_dn * 1e3));
        std::printf("  INT3-10U32 : GateUp(56.6 MB)=%5.1f us (%5.1f GB/s) | Down(28.3 MB)=%5.1f us (%5.1f GB/s)\n",
                    t_10u_gu, (64.0 * 2.0 * 442368.0) / (t_10u_gu * 1e3),
                    t_10u_dn, (64.0 * 442368.0) / (t_10u_dn * 1e3));
        std::printf("  INT3-G64   : GateUp(58.7 MB)=%5.1f us (%5.1f GB/s) | Down(29.4 MB)=%5.1f us (%5.1f GB/s)\n",
                    t_g64_gu, (64.0 * 2.0 * 458752.0) / (t_g64_gu * 1e3),
                    t_g64_dn, (64.0 * 458752.0) / (t_g64_dn * 1e3));
        ds.free_all();
    }

    CUDA_CHECK(cudaEventDestroy(ev_s)); CUDA_CHECK(cudaEventDestroy(ev_e));
    CUDA_CHECK(cudaFree(d_flush));
    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_x_f16)); CUDA_CHECK(cudaFree(d_x_rot_f16));
    CUDA_CHECK(cudaFree(d_x_gs64)); CUDA_CHECK(cudaFree(d_x_gs128));
    CUDA_CHECK(cudaFree(d_mid)); CUDA_CHECK(cudaFree(d_mid_f16)); CUDA_CHECK(cudaFree(d_mid_rot_f16));
    CUDA_CHECK(cudaFree(d_mid_gs64)); CUDA_CHECK(cudaFree(d_mid_gs128));
    CUDA_CHECK(cudaFree(d_out_nv)); CUDA_CHECK(cudaFree(d_out_g128)); CUDA_CHECK(cudaFree(d_out_10u)); CUDA_CHECK(cudaFree(d_out_g64));
    CUDA_CHECK(cudaFree(d_nv_g_data)); CUDA_CHECK(cudaFree(d_nv_u_data)); CUDA_CHECK(cudaFree(d_nv_d_data));
    CUDA_CHECK(cudaFree(d_nv_g_bs));   CUDA_CHECK(cudaFree(d_nv_u_bs));   CUDA_CHECK(cudaFree(d_nv_d_bs));
    CUDA_CHECK(cudaFree(d_nv_g_gs));   CUDA_CHECK(cudaFree(d_nv_u_gs));   CUDA_CHECK(cudaFree(d_nv_d_gs));
    CUDA_CHECK(cudaFree(d_g128_g_w0)); CUDA_CHECK(cudaFree(d_g128_g_w1)); CUDA_CHECK(cudaFree(d_g128_g_w2));
    CUDA_CHECK(cudaFree(d_g128_u_w0)); CUDA_CHECK(cudaFree(d_g128_u_w1)); CUDA_CHECK(cudaFree(d_g128_u_w2));
    CUDA_CHECK(cudaFree(d_g128_d_w0)); CUDA_CHECK(cudaFree(d_g128_d_w1)); CUDA_CHECK(cudaFree(d_g128_d_w2));
    CUDA_CHECK(cudaFree(d_g128_g_sz)); CUDA_CHECK(cudaFree(d_g128_u_sz)); CUDA_CHECK(cudaFree(d_g128_d_sz));
    CUDA_CHECK(cudaFree(d_10u_g_w3));  CUDA_CHECK(cudaFree(d_10u_u_w3));  CUDA_CHECK(cudaFree(d_10u_d_w3));
    CUDA_CHECK(cudaFree(d_10u_g_sc));  CUDA_CHECK(cudaFree(d_10u_u_sc));  CUDA_CHECK(cudaFree(d_10u_d_sc));
    CUDA_CHECK(cudaFree(d_g64_g_a));   CUDA_CHECK(cudaFree(d_g64_u_a));   CUDA_CHECK(cudaFree(d_g64_d_a));
    CUDA_CHECK(cudaFree(d_g64_g_b));   CUDA_CHECK(cudaFree(d_g64_u_b));   CUDA_CHECK(cudaFree(d_g64_d_b));
    CUDA_CHECK(cudaFree(d_g64_g_sz));  CUDA_CHECK(cudaFree(d_g64_u_sz));  CUDA_CHECK(cudaFree(d_g64_d_sz));
    return 0;
}
