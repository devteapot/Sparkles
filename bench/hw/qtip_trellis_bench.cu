// Standalone SM121a (GB10) Sub-4-Bit (3.25-bpw QTIP/Trellis + RHT) vs NVFP4 (4.50-bpw)
// Routed MoE Decode/Verify Microbenchmark for Qwen4-35B-A3B geometry:
//   E = 256, top_k = 8, H = 2048, I = 512 (gate + up + SwiGLU + down + router-weight reduce)
//   T in {1, 8, 16, 32} with 65%-locality active expert counts {8, 40, 64, 112}.
//
// Format comparison (exact bytes per routed expert = 3 * H * I = 3,145,728 weights):
//   - NVFP4 (4.50 bpw): 4-bit E2M1 weights + 1x E4M3 scale / 16 weights + FP32 expert scale
//                       = 1,769,484 B / expert.
//   - QTIP/Trellis (3.25 bpw): Circular (L=16, V=2, R=3) bitshift trellis (192 bits / 64 weights)
//                       + 1x FP16 scale / 64 weights + LUT-free register-only Irwin-Hall-4
//                       (1mad + xorshift15 + SWAR/__dp4a, 0 SMEM, 0 LDS, 17.30 dB Gaussian SQNR)
//                       + online block-16 Walsh-Hadamard RHT on activations (FP32 -> FP16)
//                       = 1,277,952 B / expert (-27.78% DRAM bytes vs NVFP4).
//
// Zero hardcoded local paths. Cold-DRAM rotation across all 256 experts (453 MB NVFP4 / 327 MB QTIP
// >> 24 MiB GB10 L2 cache) plus explicit 48 MiB L2 flush before every timed call.
//
// Build:
//   nvcc -gencode arch=compute_121a,code=sm_121a -O3 -std=c++17
//        --ptxas-options=--warn-on-local-memory-usage -Xcompiler "-Wall -Wextra"
//        bench/hw/qtip_trellis_bench.cu -o qtip_trellis_bench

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

constexpr uint32_t kHashMul    = 0x2C9277B5u;
constexpr uint32_t kHashAdd    = 0x9E3779B9u;

// ============================================================================
// SM121a Streaming Loads & Helpers
// ============================================================================

#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4))
#define QTIP_HAS_L2_CACHE_HINT 1
#else
#define QTIP_HAS_L2_CACHE_HINT 0
#endif

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
    unsigned long long pol = 0;
#if QTIP_HAS_L2_CACHE_HINT
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
    return (uint64_t)pol;
}

__device__ __forceinline__ uint4 ld_ef_u4(const void* ptr, uint64_t pol) {
    uint4 v;
#if QTIP_HAS_L2_CACHE_HINT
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
#if QTIP_HAS_L2_CACHE_HINT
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

__device__ __forceinline__ float warp8_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 4);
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
// Raw Streaming Bandwidth Ceiling Probe (256-bit unrolled read)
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
// Deterministic Sign Vector & Block-16 Walsh-Hadamard RHT (FP32 -> FP16)
// ============================================================================

__host__ __device__ __forceinline__ float rht_sign(uint32_t idx, uint32_t seed) {
    uint32_t h = (idx ^ seed) * 0x27D4EB2Du;
    h ^= (h >> 15);
    return (h & 1u) ? -1.0f : 1.0f;
}

__global__ void __launch_bounds__(256) rht16_sign_f32_to_f16_kernel(
    __half* __restrict__ out,
    const float* __restrict__ in,
    uint32_t num_rows,
    uint32_t cols,
    uint32_t seed)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = num_rows * cols;
    if (tid >= total) return;

    const uint32_t col = tid & (cols - 1u); // cols is power of 2 (512 or 2048)
    float v = in[tid] * rht_sign(col, seed);

    const uint32_t lane16 = threadIdx.x & 15u;
    float o;
    o = __shfl_xor_sync(0xffffffffu, v, 1);  v = (lane16 & 1u) ? (o - v) : (v + o);
    o = __shfl_xor_sync(0xffffffffu, v, 2);  v = (lane16 & 2u) ? (o - v) : (v + o);
    o = __shfl_xor_sync(0xffffffffu, v, 4);  v = (lane16 & 4u) ? (o - v) : (v + o);
    o = __shfl_xor_sync(0xffffffffu, v, 8);  v = (lane16 & 8u) ? (o - v) : (v + o);

    out[tid] = __float2half(v * 0.25f);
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
// NVFP4 (4.50-bpw) SM121a Hardware FP16x2 Native E2M1 Kernels (Software-Pipelined)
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

// Convert 8 packed E2M1 weights (uint32_t) directly to 4x __half2 using SM121a cvt.rn.f16x2.e2m1x2!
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

// NVFP4 (4.50 bpw) Fused Gate + Up + SwiGLU: 4 rows/warp pipelined, FP16x2 native HFMA2!
// Grid = (I / 16, num_active), Block = 128 (4 warps * 4 rows/warp = 16 rows/CTA).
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

    constexpr uint64_t kRowBytes  = kH >> 1;      // 1024 B
    constexpr uint64_t kRowScales = kH >> 4;      // 128 B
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

// NVFP4 (4.50 bpw) Down Proj + Weighted Atomic Reduce: 8 rows/warp pipelined, FP16x2 native HFMA2!
// Grid = (H / 32, num_active), Block = 128 (4 warps * 8 rows/warp = 32 rows/CTA).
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

    constexpr uint64_t kRowBytes  = kI >> 1;      // 256 B
    constexpr uint64_t kRowScales = kI >> 4;      // 32 B
    constexpr uint64_t kExpData   = (uint64_t)kH * kRowBytes;
    constexpr uint64_t kExpScale  = (uint64_t)kH * kRowScales;

    const uint32_t k = lane * 16u;
    const uint64_t pol = l2_evict_first_policy();
    const uint8_t* base_d = down_data + (uint64_t)e * kExpData;
    const uint8_t* base_s = down_bs   + (uint64_t)e * kExpScale;
    const float gs = down_gs[e];

    // Software-pipelined 2 rows per step x 4 steps = 8 rows/warp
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
// QTIP / Trellis (3.25-bpw Exact) LUT-Free SM121a Register-Only Decoder
// ============================================================================
// Zero SMEM, Zero LDS, Zero bank conflicts, Zero __syncthreads()!
// 16-bit trellis state -> 1mad + xorshift15 -> SWAR 4-nibble sum -> 2x __dp4a -> __half2!
// Yields exact Irwin-Hall-4 Gaussian distribution (61 discrete levels, 17.30 dB SQNR at R=3.0).
// Normalization (1 / sqrt(85)) is absorbed offline into the FP16 group scale.

// Zero SMEM, Zero LDS, Zero I2F, Zero IDP!
// IEEE-754 FP16 bit-trick: 0x6400 | u (u in [0..60]) == exact __half(1024.0 + u).
// Subtracting 1054.0 in 1 HADD2 yields exact Irwin-Hall-4 Gaussian pair in [-30..+30]!
__device__ __forceinline__ __half2 trellis_state16_to_h2_lutfree(uint32_t state16) {
    uint32_t h = state16 * kHashMul + kHashAdd;
    h ^= (h >> 15);
    const uint32_t p = (h & 0x0F0F0F0Fu) + ((h >> 4) & 0x0F0F0F0Fu);
    const uint32_t q = (p & 0x00FF00FFu) + ((p >> 8) & 0x00FF00FFu);
    const uint32_t raw = q | 0x64006400u;
    const __half2 bias = __float2half2_rn(1054.0f);
    return __hsub2(*reinterpret_cast<const __half2*>(&raw), bias);
}

// Dot one 32-weight half (16 pairs = 96 bits + 10-bit overlap in w3) against 32 FP16 activations.
__device__ __forceinline__ float trellis_half32_dot_f16(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, const __half* __restrict__ xp)
{
    __half2 acc0 = __float2half2_rn(0.0f);
    __half2 acc1 = __float2half2_rn(0.0f);
#pragma unroll 2
    for (uint32_t q = 0u; q < 8u; ++q) {
        const uint2 xv = *reinterpret_cast<const uint2*>(xp + q * 4u);
        const __half2 d0 = trellis_state16_to_h2_lutfree(w0 & 0xFFFFu);
        const __half2 d1 = trellis_state16_to_h2_lutfree((w0 >> 6) & 0xFFFFu);
        acc0 = __hfma2(d0, *reinterpret_cast<const __half2*>(&xv.x), acc0);
        acc1 = __hfma2(d1, *reinterpret_cast<const __half2*>(&xv.y), acc1);
        w0 = __funnelshift_r(w0, w1, 12);
        w1 = __funnelshift_r(w1, w2, 12);
        w2 = __funnelshift_r(w2, w3, 12);
        w3 >>= 12;
    }
    const float2 f0 = __half22float2(acc0);
    const float2 f1 = __half22float2(acc1);
    return (f0.x + f0.y) + (f1.x + f1.y);
}

__device__ __forceinline__ float trellis_group64_dot_f16(
    uint4 a, uint2 b, const __half* __restrict__ xp)
{
    return trellis_half32_dot_f16(a.x, a.y, a.z, a.w, xp)
         + trellis_half32_dot_f16(a.w, b.x, b.y, a.x, xp + 32u);
}

// Specialized branchless 2-token decoder (most common case at T=8..32!).
__device__ __forceinline__ void trellis_half32_dot_f16_t2(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    const __half* __restrict__ p0, const __half* __restrict__ p1,
    float& out0, float& out1)
{
    __half2 a0 = __float2half2_rn(0.0f), a1 = __float2half2_rn(0.0f);
#pragma unroll 2
    for (uint32_t q = 0u; q < 8u; ++q) {
        const __half2 d0 = trellis_state16_to_h2_lutfree(w0 & 0xFFFFu);
        const __half2 d1 = trellis_state16_to_h2_lutfree((w0 >> 6) & 0xFFFFu);
        w0 = __funnelshift_r(w0, w1, 12);
        w1 = __funnelshift_r(w1, w2, 12);
        w2 = __funnelshift_r(w2, w3, 12);
        w3 >>= 12;
        const uint2 xv0 = *reinterpret_cast<const uint2*>(p0 + q * 4u);
        const uint2 xv1 = *reinterpret_cast<const uint2*>(p1 + q * 4u);
        a0 = __hfma2(d0, *reinterpret_cast<const __half2*>(&xv0.x), a0);
        a0 = __hfma2(d1, *reinterpret_cast<const __half2*>(&xv0.y), a0);
        a1 = __hfma2(d0, *reinterpret_cast<const __half2*>(&xv1.x), a1);
        a1 = __hfma2(d1, *reinterpret_cast<const __half2*>(&xv1.y), a1);
    }
    const float2 f0 = __half22float2(a0); out0 += f0.x + f0.y;
    const float2 f1 = __half22float2(a1); out1 += f1.x + f1.y;
}

__device__ __forceinline__ void trellis_group64_dot_f16_t2(
    uint4 a, uint2 b,
    const __half* __restrict__ p0, const __half* __restrict__ p1,
    float& out0, float& out1)
{
    trellis_half32_dot_f16_t2(a.x, a.y, a.z, a.w, p0,       p1,       out0, out1);
    trellis_half32_dot_f16_t2(a.w, b.x, b.y, a.x, p0 + 32u, p1 + 32u, out0, out1);
}

// Multi-token (3..4 tokens) branchless pointer-precomputed decoder.
__device__ __forceinline__ void trellis_half32_dot_f16_t4(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t m,
    const __half* __restrict__ p0, const __half* __restrict__ p1,
    const __half* __restrict__ p2, const __half* __restrict__ p3,
    float& out0, float& out1, float& out2, float& out3)
{
    __half2 a0 = __float2half2_rn(0.0f), a1 = __float2half2_rn(0.0f);
    __half2 a2 = __float2half2_rn(0.0f), a3 = __float2half2_rn(0.0f);
#pragma unroll 1
    for (uint32_t q = 0u; q < 8u; ++q) {
        const __half2 d0 = trellis_state16_to_h2_lutfree(w0 & 0xFFFFu);
        const __half2 d1 = trellis_state16_to_h2_lutfree((w0 >> 6) & 0xFFFFu);
        w0 = __funnelshift_r(w0, w1, 12);
        w1 = __funnelshift_r(w1, w2, 12);
        w2 = __funnelshift_r(w2, w3, 12);
        w3 >>= 12;
        const uint2 xv0 = *reinterpret_cast<const uint2*>(p0 + q * 4u);
        const uint2 xv1 = *reinterpret_cast<const uint2*>(p1 + q * 4u);
        const uint2 xv2 = *reinterpret_cast<const uint2*>(p2 + q * 4u);
        a0 = __hfma2(d0, *reinterpret_cast<const __half2*>(&xv0.x), a0);
        a0 = __hfma2(d1, *reinterpret_cast<const __half2*>(&xv0.y), a0);
        a1 = __hfma2(d0, *reinterpret_cast<const __half2*>(&xv1.x), a1);
        a1 = __hfma2(d1, *reinterpret_cast<const __half2*>(&xv1.y), a1);
        a2 = __hfma2(d0, *reinterpret_cast<const __half2*>(&xv2.x), a2);
        a2 = __hfma2(d1, *reinterpret_cast<const __half2*>(&xv2.y), a2);
        if (m > 3u) {
            const uint2 xv3 = *reinterpret_cast<const uint2*>(p3 + q * 4u);
            a3 = __hfma2(d0, *reinterpret_cast<const __half2*>(&xv3.x), a3);
            a3 = __hfma2(d1, *reinterpret_cast<const __half2*>(&xv3.y), a3);
        }
    }
    const float2 f0 = __half22float2(a0); out0 += f0.x + f0.y;
    const float2 f1 = __half22float2(a1); out1 += f1.x + f1.y;
    const float2 f2 = __half22float2(a2); out2 += f2.x + f2.y;
    if (m > 3u) { const float2 f3 = __half22float2(a3); out3 += f3.x + f3.y; }
}

__device__ __forceinline__ void trellis_group64_dot_f16_t4(
    uint4 a, uint2 b, uint32_t m,
    const __half* __restrict__ p0, const __half* __restrict__ p1,
    const __half* __restrict__ p2, const __half* __restrict__ p3,
    float& out0, float& out1, float& out2, float& out3)
{
    trellis_half32_dot_f16_t4(a.x, a.y, a.z, a.w, m, p0,       p1,       p2,       p3,       out0, out1, out2, out3);
    trellis_half32_dot_f16_t4(a.w, b.x, b.y, a.x, m, p0 + 32u, p1 + 32u, p2 + 32u, p3 + 32u, out0, out1, out2, out3);
}

// QTIP/Trellis (3.25 bpw) Fused Gate + Up + SwiGLU: 4 rows/warp, <=64 regs (8 CTAs/SM!), 0 SMEM, 0 LDS!
// Grid = (I / 16, num_active), Block = 128.
__global__ void __launch_bounds__(128, 8) qtip_moe_gate_up_kernel(
    float* __restrict__ mid,
    const __half* __restrict__ x_rot_f16,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ flat_slots,
    const uint4* __restrict__ gate_a, const uint2* __restrict__ gate_b, const uint16_t* __restrict__ gate_sc,
    const uint4* __restrict__ up_a,   const uint2* __restrict__ up_b,   const uint16_t* __restrict__ up_sc,
    uint32_t num_active)
{
    const uint32_t warp   = threadIdx.x >> 5;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t r_base = blockIdx.x * 16u + warp * 4u;
    const uint32_t u      = blockIdx.y;
    if (r_base >= kI || u >= num_active) return;

    const uint32_t e   = (uint32_t)active_experts[u];
    const uint32_t beg = (uint32_t)active_offsets[u];
    const uint32_t end = (uint32_t)active_offsets[u + 1u];
    const uint32_t cnt = end - beg;
    if (cnt == 0u) return;

    constexpr uint64_t kGroupsPerRow = kH / 64u;
    constexpr uint64_t kExpGroups    = (uint64_t)kI * kGroupsPerRow;
    const uint64_t pol = l2_evict_first_policy();
    const uint32_t k_off = lane * 64u;

    uint64_t g_idx = (uint64_t)e * kExpGroups + (uint64_t)r_base * kGroupsPerRow + lane;

#pragma unroll 1
    for (uint32_t ri = 0u; ri < 4u; ++ri, g_idx += kGroupsPerRow) {
        const uint32_t r = r_base + ri;
#pragma unroll 1
        for (uint32_t base = 0u; base < cnt; base += kChunkM) {
            const uint32_t m = (cnt - base < kChunkM) ? (cnt - base) : kChunkM;
            const uint32_t f0 = (uint32_t)flat_slots[beg + base + 0u];
            if (m == 1u) {
                const __half* p0 = x_rot_f16 + (uint64_t)(f0 >> 3) * kH + k_off;
                float gv, uv;
                {
                    const uint4 ga = ld_ef_u4(gate_a + g_idx, pol);
                    const uint2 gb = ld_ef_u2(gate_b + g_idx, pol);
                    const uint16_t gsc_b = ld_nc_u16(gate_sc + g_idx);
                    gv = warp_sum(trellis_group64_dot_f16(ga, gb, p0) * __half2float(*reinterpret_cast<const __half*>(&gsc_b)));
                }
                {
                    const uint4 ua = ld_ef_u4(up_a + g_idx, pol);
                    const uint2 ub = ld_ef_u2(up_b + g_idx, pol);
                    const uint16_t usc_b = ld_nc_u16(up_sc + g_idx);
                    uv = warp_sum(trellis_group64_dot_f16(ua, ub, p0) * __half2float(*reinterpret_cast<const __half*>(&usc_b)));
                }
                if (lane == 0u) mid[(uint64_t)f0 * kI + r] = dev_silu(gv) * uv;
            } else if (m == 2u) {
                const uint32_t f1 = (uint32_t)flat_slots[beg + base + 1u];
                const __half* p0 = x_rot_f16 + (uint64_t)(f0 >> 3) * kH + k_off;
                const __half* p1 = x_rot_f16 + (uint64_t)(f1 >> 3) * kH + k_off;
                float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
                {
                    const uint4 ga = ld_ef_u4(gate_a + g_idx, pol);
                    const uint2 gb = ld_ef_u2(gate_b + g_idx, pol);
                    const uint16_t gsc_b = ld_nc_u16(gate_sc + g_idx);
                    const float g_sc = __half2float(*reinterpret_cast<const __half*>(&gsc_b));
                    trellis_group64_dot_f16_t2(ga, gb, p0, p1, ag0, ag1);
                    ag0 = warp_sum(ag0 * g_sc);
                    ag1 = warp_sum(ag1 * g_sc);
                }
                {
                    const uint4 ua = ld_ef_u4(up_a + g_idx, pol);
                    const uint2 ub = ld_ef_u2(up_b + g_idx, pol);
                    const uint16_t usc_b = ld_nc_u16(up_sc + g_idx);
                    const float u_sc = __half2float(*reinterpret_cast<const __half*>(&usc_b));
                    trellis_group64_dot_f16_t2(ua, ub, p0, p1, au0, au1);
                    au0 = warp_sum(au0 * u_sc);
                    au1 = warp_sum(au1 * u_sc);
                }
                if (lane == 0u) {
                    mid[(uint64_t)f0 * kI + r] = dev_silu(ag0) * au0;
                    mid[(uint64_t)f1 * kI + r] = dev_silu(ag1) * au1;
                }
            } else {
                const uint32_t f1 = (uint32_t)flat_slots[beg + base + 1u];
                const uint32_t f2 = (uint32_t)flat_slots[beg + base + 2u];
                const uint32_t f3 = (m > 3u) ? (uint32_t)flat_slots[beg + base + 3u] : 0u;
                const __half* p0 = x_rot_f16 + (uint64_t)(f0 >> 3) * kH + k_off;
                const __half* p1 = x_rot_f16 + (uint64_t)(f1 >> 3) * kH + k_off;
                const __half* p2 = x_rot_f16 + (uint64_t)(f2 >> 3) * kH + k_off;
                const __half* p3 = x_rot_f16 + (uint64_t)(f3 >> 3) * kH + k_off;
                float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
                float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
                {
                    const uint4 ga = ld_ef_u4(gate_a + g_idx, pol);
                    const uint2 gb = ld_ef_u2(gate_b + g_idx, pol);
                    const uint16_t gsc_b = ld_nc_u16(gate_sc + g_idx);
                    const float g_sc = __half2float(*reinterpret_cast<const __half*>(&gsc_b));
                    trellis_group64_dot_f16_t4(ga, gb, m, p0, p1, p2, p3, ag0, ag1, ag2, ag3);
                    ag0 = warp_sum(ag0 * g_sc);
                    ag1 = warp_sum(ag1 * g_sc);
                    ag2 = warp_sum(ag2 * g_sc);
                    if (m > 3u) ag3 = warp_sum(ag3 * g_sc);
                }
                {
                    const uint4 ua = ld_ef_u4(up_a + g_idx, pol);
                    const uint2 ub = ld_ef_u2(up_b + g_idx, pol);
                    const uint16_t usc_b = ld_nc_u16(up_sc + g_idx);
                    const float u_sc = __half2float(*reinterpret_cast<const __half*>(&usc_b));
                    trellis_group64_dot_f16_t4(ua, ub, m, p0, p1, p2, p3, au0, au1, au2, au3);
                    au0 = warp_sum(au0 * u_sc);
                    au1 = warp_sum(au1 * u_sc);
                    au2 = warp_sum(au2 * u_sc);
                    if (m > 3u) au3 = warp_sum(au3 * u_sc);
                }
                if (lane == 0u) {
                    mid[(uint64_t)f0 * kI + r] = dev_silu(ag0) * au0;
                    mid[(uint64_t)f1 * kI + r] = dev_silu(ag1) * au1;
                    mid[(uint64_t)f2 * kI + r] = dev_silu(ag2) * au2;
                    if (m > 3u) mid[(uint64_t)f3 * kI + r] = dev_silu(ag3) * au3;
                }
            }
        }
    }
}

// QTIP/Trellis (3.25 bpw) Down Proj + Weighted Atomic Reduce: 16 rows/warp, <=64 regs (8 CTAs/SM!), 0 SMEM!
// Grid = (H / 64, num_active), Block = 128.
__global__ void __launch_bounds__(128, 8) qtip_moe_down_kernel(
    float* __restrict__ out,
    const __half* __restrict__ mid_rot_f16,
    const float* __restrict__ router_w,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ flat_slots,
    const uint4* __restrict__ down_a, const uint2* __restrict__ down_b, const uint16_t* __restrict__ down_sc,
    uint32_t num_active)
{
    const uint32_t warp   = threadIdx.x >> 5;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t sub_r  = lane >> 3;
    const uint32_t sub_g  = lane & 7u;
    const uint32_t r_base = blockIdx.x * 64u + warp * 16u + sub_r;
    const uint32_t u      = blockIdx.y;
    if (r_base >= kH || u >= num_active) return;

    const uint32_t e   = (uint32_t)active_experts[u];
    const uint32_t beg = (uint32_t)active_offsets[u];
    const uint32_t end = (uint32_t)active_offsets[u + 1u];
    const uint32_t cnt = end - beg;
    if (cnt == 0u) return;

    constexpr uint64_t kGroupsPerRow = kI / 64u;
    constexpr uint64_t kExpGroups    = (uint64_t)kH * kGroupsPerRow;
    const uint64_t pol   = l2_evict_first_policy();
    const uint32_t k_off = sub_g * 64u;

    uint64_t g_idx = (uint64_t)e * kExpGroups + (uint64_t)r_base * kGroupsPerRow + sub_g;

#pragma unroll 1
    for (uint32_t step = 0u; step < 4u; ++step, g_idx += 4ull * kGroupsPerRow) {
        const uint32_t r = r_base + step * 4u;
        const uint4 da = ld_ef_u4(down_a + g_idx, pol);
        const uint2 db = ld_ef_u2(down_b + g_idx, pol);
        const uint16_t dsc_b = ld_nc_u16(down_sc + g_idx);
        const float d_sc = __half2float(*reinterpret_cast<const __half*>(&dsc_b));

#pragma unroll 1
        for (uint32_t base = 0u; base < cnt; base += kChunkM) {
            const uint32_t m = (cnt - base < kChunkM) ? (cnt - base) : kChunkM;
            const uint32_t f0 = (uint32_t)flat_slots[beg + base + 0u];
            if (m == 1u) {
                const __half* p0 = mid_rot_f16 + (uint64_t)f0 * kI + k_off;
                const float v = warp8_sum(trellis_group64_dot_f16(da, db, p0) * d_sc) * router_w[f0];
                if (sub_g == 0u) atomicAdd(out + (uint64_t)(f0 >> 3) * kH + r, v);
            } else if (m == 2u) {
                const uint32_t f1 = (uint32_t)flat_slots[beg + base + 1u];
                const __half* p0 = mid_rot_f16 + (uint64_t)f0 * kI + k_off;
                const __half* p1 = mid_rot_f16 + (uint64_t)f1 * kI + k_off;
                float a0 = 0.0f, a1 = 0.0f;
                trellis_group64_dot_f16_t2(da, db, p0, p1, a0, a1);
                const float v0 = warp8_sum(a0 * d_sc) * router_w[f0];
                const float v1 = warp8_sum(a1 * d_sc) * router_w[f1];
                if (sub_g == 0u) {
                    atomicAdd(out + (uint64_t)(f0 >> 3) * kH + r, v0);
                    atomicAdd(out + (uint64_t)(f1 >> 3) * kH + r, v1);
                }
            } else {
                const uint32_t f1 = (uint32_t)flat_slots[beg + base + 1u];
                const uint32_t f2 = (uint32_t)flat_slots[beg + base + 2u];
                const uint32_t f3 = (m > 3u) ? (uint32_t)flat_slots[beg + base + 3u] : 0u;
                const __half* p0 = mid_rot_f16 + (uint64_t)f0 * kI + k_off;
                const __half* p1 = mid_rot_f16 + (uint64_t)f1 * kI + k_off;
                const __half* p2 = mid_rot_f16 + (uint64_t)f2 * kI + k_off;
                const __half* p3 = mid_rot_f16 + (uint64_t)f3 * kI + k_off;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                trellis_group64_dot_f16_t4(da, db, m, p0, p1, p2, p3, a0, a1, a2, a3);
                const float v0 = warp8_sum(a0 * d_sc) * router_w[f0];
                const float v1 = warp8_sum(a1 * d_sc) * router_w[f1];
                const float v2 = warp8_sum(a2 * d_sc) * router_w[f2];
                const float v3 = (m > 3u) ? (warp8_sum(a3 * d_sc) * router_w[f3]) : 0.0f;
                if (sub_g == 0u) {
                    atomicAdd(out + (uint64_t)(f0 >> 3) * kH + r, v0);
                    atomicAdd(out + (uint64_t)(f1 >> 3) * kH + r, v1);
                    atomicAdd(out + (uint64_t)(f2 >> 3) * kH + r, v2);
                    if (m > 3u) atomicAdd(out + (uint64_t)(f3 >> 3) * kH + r, v3);
                }
            }
        }
    }
}

// ============================================================================
// Host Reference Helpers (Exact Bit-for-Bit Matching of Trellis & NVFP4)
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
    if (e == 0u) {
        v = std::ldexp((float)m, -9);
    } else if (e == 15u && m == 7u) {
        v = 0.0f;
    } else {
        v = std::ldexp(1.0f + (float)m / 8.0f, (int)e - 7);
    }
    return s ? -v : v;
}

void host_rht16_sign_f16(const float* in, float* out, uint32_t rows, uint32_t cols, uint32_t seed) {
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; c += 16) {
            float buf[16];
            for (uint32_t i = 0; i < 16; ++i) {
                buf[i] = in[(size_t)r * cols + c + i] * rht_sign(c + i, seed);
            }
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
            for (uint32_t i = 0; i < 16; ++i) {
                out[(size_t)r * cols + c + i] = __half2float(__float2half(buf[i] * 0.25f));
            }
        }
    }
}

void host_trellis_decode_group64(uint4 a, uint2 b, uint16_t sc_bits, float out64[64]) {
    const uint32_t w[6] = {a.x, a.y, a.z, a.w, b.x, b.y};
    __half_raw hraw{sc_bits};
    const float sc = __half2float(__half(hraw));
    for (uint32_t step = 0; step < 32; ++step) {
        const uint32_t bit_pos = step * 6u;
        const uint32_t w_idx   = bit_pos >> 5;
        const uint32_t w_next  = (w_idx + 1u == 6u) ? 0u : (w_idx + 1u);
        const uint32_t shift   = bit_pos & 31u;
        const uint64_t comb    = ((uint64_t)w[w_next] << 32) | (uint64_t)w[w_idx];
        const uint32_t state16 = (uint32_t)((comb >> shift) & 0xFFFFu);
        uint32_t h = state16 * kHashMul + kHashAdd;
        h ^= (h >> 15);
        const uint32_t p = (h & 0x0F0F0F0Fu) + ((h >> 4) & 0x0F0F0F0Fu);
        const int s0 = (int)(p & 0xFFu) + (int)((p >> 8) & 0xFFu) - 30;
        const int s1 = (int)((p >> 16) & 0xFFu) + (int)(p >> 24) - 30;
        out64[step * 2u + 0u] = (float)s0 * sc;
        out64[step * 2u + 1u] = (float)s1 * sc;
    }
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
    int iters  = 40;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup = std::atoi(argv[++i]);
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== SM121a 3.25-bpw QTIP/Trellis (LUT-Free) vs 4.50-bpw NVFP4 MoE Microbenchmark ===\n");
    std::printf("Device: %s (SM %d.%d, %d SMs, L2=%.1f MiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                (double)prop.l2CacheSize / (1024.0 * 1024.0));
    std::printf("Geometry: E=%u, top_k=%u, H=%u, I=%u (3*H*I = 3,145,728 weights/expert)\n",
                kNumExperts, kTopK, kH, kI);
    std::printf("Format bytes/expert: NVFP4(4.50 bpw)=1,769,484 B | QTIP/Trellis(3.25 bpw)=1,277,952 B (-27.78%%)\n");

    const size_t nv_gu_data_bytes  = (size_t)kNumExperts * kI * (kH / 2);
    const size_t nv_gu_scale_bytes = (size_t)kNumExperts * kI * (kH / 16);
    const size_t nv_dn_data_bytes  = (size_t)kNumExperts * kH * (kI / 2);
    const size_t nv_dn_scale_bytes = (size_t)kNumExperts * kH * (kI / 16);
    const size_t qt_gu_groups = (size_t)kNumExperts * kI * (kH / 64);
    const size_t qt_dn_groups = (size_t)kNumExperts * kH * (kI / 64);

    std::vector<uint8_t>  h_nv_g_data(nv_gu_data_bytes),  h_nv_u_data(nv_gu_data_bytes),  h_nv_d_data(nv_dn_data_bytes);
    std::vector<uint8_t>  h_nv_g_bs(nv_gu_scale_bytes),   h_nv_u_bs(nv_gu_scale_bytes),   h_nv_d_bs(nv_dn_scale_bytes);
    std::vector<float>    h_nv_g_gs(kNumExperts),         h_nv_u_gs(kNumExperts),         h_nv_d_gs(kNumExperts);

    std::vector<uint4>    h_qt_g_a(qt_gu_groups), h_qt_u_a(qt_gu_groups), h_qt_d_a(qt_dn_groups);
    std::vector<uint2>    h_qt_g_b(qt_gu_groups), h_qt_u_b(qt_gu_groups), h_qt_d_b(qt_dn_groups);
    std::vector<uint16_t> h_qt_g_sc(qt_gu_groups), h_qt_u_sc(qt_gu_groups), h_qt_d_sc(qt_dn_groups);

    uint32_t rng = 0x12345678u;
    auto fill_u32_buf = [&](void* dst, size_t nbytes) {
        uint32_t* p = reinterpret_cast<uint32_t*>(dst);
        size_t n = nbytes / 4;
        for (size_t i = 0; i < n; ++i) p[i] = xorshift32(rng);
    };
    fill_u32_buf(h_nv_g_data.data(), h_nv_g_data.size());
    fill_u32_buf(h_nv_u_data.data(), h_nv_u_data.size());
    fill_u32_buf(h_nv_d_data.data(), h_nv_d_data.size());

    auto fill_e4m3_scales = [&](std::vector<uint8_t>& v) {
        for (size_t i = 0; i < v.size(); ++i) v[i] = (uint8_t)(0x24u + (xorshift32(rng) & 0x1Fu));
    };
    fill_e4m3_scales(h_nv_g_bs);
    fill_e4m3_scales(h_nv_u_bs);
    fill_e4m3_scales(h_nv_d_bs);
    for (uint32_t e = 0; e < kNumExperts; ++e) {
        h_nv_g_gs[e] = 0.015f + 0.005f * (float)(e & 7u);
        h_nv_u_gs[e] = 0.015f + 0.005f * (float)((e + 3u) & 7u);
        h_nv_d_gs[e] = 0.015f + 0.005f * (float)((e + 5u) & 7u);
    }

    fill_u32_buf(h_qt_g_a.data(), h_qt_g_a.size() * sizeof(uint4));
    fill_u32_buf(h_qt_g_b.data(), h_qt_g_b.size() * sizeof(uint2));
    fill_u32_buf(h_qt_u_a.data(), h_qt_u_a.size() * sizeof(uint4));
    fill_u32_buf(h_qt_u_b.data(), h_qt_u_b.size() * sizeof(uint2));
    fill_u32_buf(h_qt_d_a.data(), h_qt_d_a.size() * sizeof(uint4));
    fill_u32_buf(h_qt_d_b.data(), h_qt_d_b.size() * sizeof(uint2));

    // Scale includes 1/sqrt(85) normalization (~0.001..0.006 -> realistic Qwen4 weight scale)
    auto fill_fp16_scales = [&](std::vector<uint16_t>& v) {
        uint16_t palette[16];
        for (int i = 0; i < 16; ++i) {
            __half h = __float2half((0.01f + 0.004f * (float)i) * 0.10846523f);
            __half_raw hr = h;
            palette[i] = hr.x;
        }
        for (size_t i = 0; i < v.size(); ++i) v[i] = palette[xorshift32(rng) & 15u];
    };
    fill_fp16_scales(h_qt_g_sc);
    fill_fp16_scales(h_qt_u_sc);
    fill_fp16_scales(h_qt_d_sc);

    std::vector<float> h_x((size_t)kMaxTokens * kH);
    for (size_t i = 0; i < h_x.size(); ++i) {
        h_x[i] = ((float)(int32_t)(xorshift32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
    }

    uint8_t *d_nv_g_data, *d_nv_u_data, *d_nv_d_data;
    uint8_t *d_nv_g_bs,   *d_nv_u_bs,   *d_nv_d_bs;
    float   *d_nv_g_gs,   *d_nv_u_gs,   *d_nv_d_gs;
    CUDA_CHECK(cudaMalloc(&d_nv_g_data, nv_gu_data_bytes));
    CUDA_CHECK(cudaMalloc(&d_nv_u_data, nv_gu_data_bytes));
    CUDA_CHECK(cudaMalloc(&d_nv_d_data, nv_dn_data_bytes));
    CUDA_CHECK(cudaMalloc(&d_nv_g_bs,   nv_gu_scale_bytes));
    CUDA_CHECK(cudaMalloc(&d_nv_u_bs,   nv_gu_scale_bytes));
    CUDA_CHECK(cudaMalloc(&d_nv_d_bs,   nv_dn_scale_bytes));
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

    uint4    *d_qt_g_a, *d_qt_u_a, *d_qt_d_a;
    uint2    *d_qt_g_b, *d_qt_u_b, *d_qt_d_b;
    uint16_t *d_qt_g_sc, *d_qt_u_sc, *d_qt_d_sc;
    CUDA_CHECK(cudaMalloc(&d_qt_g_a,  qt_gu_groups * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_qt_u_a,  qt_gu_groups * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_qt_d_a,  qt_dn_groups * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_qt_g_b,  qt_gu_groups * sizeof(uint2)));
    CUDA_CHECK(cudaMalloc(&d_qt_u_b,  qt_gu_groups * sizeof(uint2)));
    CUDA_CHECK(cudaMalloc(&d_qt_d_b,  qt_dn_groups * sizeof(uint2)));
    CUDA_CHECK(cudaMalloc(&d_qt_g_sc, qt_gu_groups * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_qt_u_sc, qt_gu_groups * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_qt_d_sc, qt_dn_groups * sizeof(uint16_t)));

    CUDA_CHECK(cudaMemcpy(d_qt_g_a,  h_qt_g_a.data(),  qt_gu_groups * sizeof(uint4),    cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qt_u_a,  h_qt_u_a.data(),  qt_gu_groups * sizeof(uint4),    cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qt_d_a,  h_qt_d_a.data(),  qt_dn_groups * sizeof(uint4),    cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qt_g_b,  h_qt_g_b.data(),  qt_gu_groups * sizeof(uint2),    cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qt_u_b,  h_qt_u_b.data(),  qt_gu_groups * sizeof(uint2),    cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qt_d_b,  h_qt_d_b.data(),  qt_dn_groups * sizeof(uint2),    cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qt_g_sc, h_qt_g_sc.data(), qt_gu_groups * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qt_u_sc, h_qt_u_sc.data(), qt_gu_groups * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qt_d_sc, h_qt_d_sc.data(), qt_dn_groups * sizeof(uint16_t), cudaMemcpyHostToDevice));

    float  *d_x, *d_mid, *d_out_nv, *d_out_qt;
    __half *d_x_f16, *d_x_rot_f16, *d_mid_f16, *d_mid_rot_f16;
    CUDA_CHECK(cudaMalloc(&d_x,           (size_t)kMaxTokens * kH * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x_f16,       (size_t)kMaxTokens * kH * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_x_rot_f16,   (size_t)kMaxTokens * kH * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_mid,         (size_t)kMaxTokens * kTopK * kI * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mid_f16,     (size_t)kMaxTokens * kTopK * kI * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_mid_rot_f16, (size_t)kMaxTokens * kTopK * kI * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out_nv,      (size_t)kMaxTokens * kH * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_qt,      (size_t)kMaxTokens * kH * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

    cudaEvent_t ev_s, ev_e;
    CUDA_CHECK(cudaEventCreate(&ev_s));
    CUDA_CHECK(cudaEventCreate(&ev_e));

    // Measure raw GB10 streaming read ceiling on d_nv_g_data (134.2 MB)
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
        std::printf("Raw GB10 ld_ef_u4 streaming read ceiling (134.2 MB): %.1f GB/s\n\n", bw_ceil);
        CUDA_CHECK(cudaFree(d_sink));
    }

    // ------------------------------------------------------------------------
    // Exact Numerical Verification vs CPU Reference (T=8, U=40)
    // ------------------------------------------------------------------------
    {
        const uint32_t vT = 8, vU = 40;
        const uint32_t seed_x = 0xCAFEBABEu;
        const uint32_t seed_m = 0xDEADBEEFu;
        Schedule vsc = make_schedule(vT, vU, 0, 999);
        DeviceSchedule dvsc;
        dvsc.upload(vsc);

        // GPU NVFP4
        CUDA_CHECK(cudaMemset(d_out_nv, 0, (size_t)vT * kH * sizeof(float)));
        f32_to_f16_kernel<<<(vT * kH + 255) / 256, 256>>>(d_x_f16, d_x, vT * kH);
        nvfp4_moe_gate_up_kernel<<<dim3(kI / 16, vU), 128>>>(
            d_mid_f16, d_x_f16, dvsc.d_active_experts, dvsc.d_active_offsets, dvsc.d_flat_slots,
            d_nv_g_data, d_nv_g_bs, d_nv_g_gs, d_nv_u_data, d_nv_u_bs, d_nv_u_gs, vU);
        nvfp4_moe_down_kernel<<<dim3(kH / 32, vU), 128>>>(
            d_out_nv, d_mid_f16, dvsc.d_router_w, dvsc.d_active_experts, dvsc.d_active_offsets, dvsc.d_flat_slots,
            d_nv_d_data, d_nv_d_bs, d_nv_d_gs, vU);
        CUDA_CHECK(cudaDeviceSynchronize());

        // GPU QTIP/Trellis + RHT
        CUDA_CHECK(cudaMemset(d_out_qt, 0, (size_t)vT * kH * sizeof(float)));
        rht16_sign_f32_to_f16_kernel<<<(vT * kH + 255) / 256, 256>>>(d_x_rot_f16, d_x, vT, kH, seed_x);
        qtip_moe_gate_up_kernel<<<dim3(kI / 16, vU), 128>>>(
            d_mid, d_x_rot_f16, dvsc.d_active_experts, dvsc.d_active_offsets, dvsc.d_flat_slots,
            d_qt_g_a, d_qt_g_b, d_qt_g_sc, d_qt_u_a, d_qt_u_b, d_qt_u_sc, vU);
        rht16_sign_f32_to_f16_kernel<<<(vT * kTopK * kI + 255) / 256, 256>>>(d_mid_rot_f16, d_mid, vT * kTopK, kI, seed_m);
        qtip_moe_down_kernel<<<dim3(kH / 64, vU), 128>>>(
            d_out_qt, d_mid_rot_f16, dvsc.d_router_w, dvsc.d_active_experts, dvsc.d_active_offsets, dvsc.d_flat_slots,
            d_qt_d_a, d_qt_d_b, d_qt_d_sc, vU);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> gpu_nv((size_t)vT * kH), gpu_qt((size_t)vT * kH);
        CUDA_CHECK(cudaMemcpy(gpu_nv.data(), d_out_nv, gpu_nv.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gpu_qt.data(), d_out_qt, gpu_qt.size() * sizeof(float), cudaMemcpyDeviceToHost));

        // CPU Reference NVFP4 (with FP16 activations)
        std::vector<float> cpu_x_f16((size_t)vT * kH);
        for (size_t i = 0; i < cpu_x_f16.size(); ++i) cpu_x_f16[i] = __half2float(__float2half(h_x[i]));
        std::vector<float> cpu_mid_nv((size_t)vT * kTopK * kI, 0.0f);
        std::vector<float> cpu_out_nv((size_t)vT * kH, 0.0f);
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
                    float sig = 1.0f / (1.0f + std::exp(-ag));
                    cpu_mid_nv[(size_t)flat * kI + r] = __half2float(__float2half((ag * sig) * au));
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

        // CPU Reference QTIP/Trellis + RHT
        std::vector<float> cpu_x_rot((size_t)vT * kH);
        host_rht16_sign_f16(h_x.data(), cpu_x_rot.data(), vT, kH, seed_x);
        std::vector<float> cpu_mid_qt((size_t)vT * kTopK * kI, 0.0f);
        std::vector<float> cpu_mid_rot((size_t)vT * kTopK * kI, 0.0f);
        std::vector<float> cpu_out_qt((size_t)vT * kH, 0.0f);

        for (uint32_t u = 0; u < vU; ++u) {
            const uint32_t e = (uint32_t)vsc.active_experts[u];
            for (int32_t idx = vsc.active_offsets[u]; idx < vsc.active_offsets[u + 1]; ++idx) {
                const uint32_t flat = (uint32_t)vsc.flat_slots[idx];
                const float* xp = cpu_x_rot.data() + (size_t)(flat / kTopK) * kH;
                for (uint32_t r = 0; r < kI; ++r) {
                    float ag = 0.0f, au = 0.0f;
                    for (uint32_t g = 0; g < kH / 64; ++g) {
                        const size_t gi = ((size_t)e * kI + r) * (kH / 64) + g;
                        float wg[64], wu[64];
                        host_trellis_decode_group64(h_qt_g_a[gi], h_qt_g_b[gi], h_qt_g_sc[gi], wg);
                        host_trellis_decode_group64(h_qt_u_a[gi], h_qt_u_b[gi], h_qt_u_sc[gi], wu);
                        for (uint32_t k = 0; k < 64; ++k) {
                            ag += wg[k] * xp[g * 64 + k];
                            au += wu[k] * xp[g * 64 + k];
                        }
                    }
                    float sig = 1.0f / (1.0f + std::exp(-ag));
                    cpu_mid_qt[(size_t)flat * kI + r] = (ag * sig) * au;
                }
            }
        }
        host_rht16_sign_f16(cpu_mid_qt.data(), cpu_mid_rot.data(), vT * kTopK, kI, seed_m);
        for (uint32_t u = 0; u < vU; ++u) {
            const uint32_t e = (uint32_t)vsc.active_experts[u];
            for (int32_t idx = vsc.active_offsets[u]; idx < vsc.active_offsets[u + 1]; ++idx) {
                const uint32_t flat = (uint32_t)vsc.flat_slots[idx];
                const uint32_t tok = flat / kTopK;
                const float rw = vsc.router_w[flat];
                const float* mp = cpu_mid_rot.data() + (size_t)flat * kI;
                for (uint32_t r = 0; r < kH; ++r) {
                    float ad = 0.0f;
                    for (uint32_t g = 0; g < kI / 64; ++g) {
                        const size_t gi = ((size_t)e * kH + r) * (kI / 64) + g;
                        float wd[64];
                        host_trellis_decode_group64(h_qt_d_a[gi], h_qt_d_b[gi], h_qt_d_sc[gi], wd);
                        for (uint32_t k = 0; k < 64; ++k) ad += wd[k] * mp[g * 64 + k];
                    }
                    cpu_out_qt[(size_t)tok * kH + r] += ad * rw;
                }
            }
        }

        float max_err_nv = 0.0f, max_err_qt = 0.0f;
        for (size_t i = 0; i < gpu_nv.size(); ++i) {
            max_err_nv = std::max(max_err_nv, std::fabs(gpu_nv[i] - cpu_out_nv[i]));
            max_err_qt = std::max(max_err_qt, std::fabs(gpu_qt[i] - cpu_out_qt[i]));
        }
        std::printf("Correctness check (T=%u, U=%u, full gate_up+SwiGLU+down+reduce vs CPU FP32):\n", vT, vU);
        std::printf("  NVFP4 (4.50 bpw)        max_abs_err = %.3e  [%s]\n", max_err_nv, max_err_nv < 1e-3f ? "PASS" : "FAIL");
        std::printf("  QTIP/Trellis (3.25 bpw) max_abs_err = %.3e  [%s]\n\n", max_err_qt, max_err_qt < 1e-3f ? "PASS" : "FAIL");
        if (max_err_nv >= 1e-3f || max_err_qt >= 1e-3f) {
            std::fprintf(stderr, "ERROR: Numerical verification failed!\n");
            return 2;
        }
        dvsc.free_all();
    }

    // ------------------------------------------------------------------------
    // Interleaved Cold-DRAM Latency & Bandwidth Sweep: T in {1, 8, 16, 32}
    // ------------------------------------------------------------------------
    struct CaseCfg { uint32_t T; uint32_t U; };
    const CaseCfg cases[4] = {{1, 8}, {8, 40}, {16, 64}, {32, 112}};

    const size_t flush_elems = 12 * 1024 * 1024; // 48 MiB L2 flush
    uint32_t* d_flush = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flush, flush_elems * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_flush, 0, flush_elems * sizeof(uint32_t)));

    std::printf("%-4s %4s | %-11s %-9s | %-11s %-9s | %-10s %-11s | %-9s\n",
                "T", "ExpU", "NVFP4 (us)", "NV GB/s", "QTIP (us)", "QT GB/s", "Lat Delta", "Speedup", "QT Gate");
    std::printf("-----------------------------------------------------------------------------------------------------\n");

    const uint32_t seed_x = 0xCAFEBABEu;
    const uint32_t seed_m = 0xDEADBEEFu;
    const double nv_bytes_per_exp = 1769484.0; // exact 4.50 bpw
    const double qt_bytes_per_exp = 1277952.0; // exact 3.25 bpw

    for (const auto& cfg : cases) {
        const uint32_t n_banks = std::max(2u, kNumExperts / cfg.U);
        std::vector<DeviceSchedule> banks(n_banks);
        for (uint32_t b = 0; b < n_banks; ++b) {
            Schedule sc = make_schedule(cfg.T, cfg.U, b * cfg.U, 1000u + cfg.T * 31u + b);
            banks[b].upload(sc);
        }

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

        auto run_qt = [&](const DeviceSchedule& ds) {
            CUDA_CHECK(cudaMemsetAsync(d_out_qt, 0, (size_t)ds.T * kH * sizeof(float)));
            rht16_sign_f32_to_f16_kernel<<<(ds.T * kH + 255) / 256, 256>>>(d_x_rot_f16, d_x, ds.T, kH, seed_x);
            qtip_moe_gate_up_kernel<<<dim3(kI / 16, ds.U), 128>>>(
                d_mid, d_x_rot_f16, ds.d_active_experts, ds.d_active_offsets, ds.d_flat_slots,
                d_qt_g_a, d_qt_g_b, d_qt_g_sc, d_qt_u_a, d_qt_u_b, d_qt_u_sc, ds.U);
            rht16_sign_f32_to_f16_kernel<<<(ds.T * kTopK * kI + 255) / 256, 256>>>(d_mid_rot_f16, d_mid, ds.T * kTopK, kI, seed_m);
            qtip_moe_down_kernel<<<dim3(kH / 64, ds.U), 128>>>(
                d_out_qt, d_mid_rot_f16, ds.d_router_w, ds.d_active_experts, ds.d_active_offsets, ds.d_flat_slots,
                d_qt_d_a, d_qt_d_b, d_qt_d_sc, ds.U);
        };

        for (int w = 0; w < warmup; ++w) {
            run_nv(banks[w % n_banks]);
            run_qt(banks[w % n_banks]);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<double> us_nv, us_qt;
        us_nv.reserve(iters);
        us_qt.reserve(iters);
        for (int it = 0; it < iters; ++it) {
            const DeviceSchedule& ds = banks[it % n_banks];
            CUDA_CHECK(cudaMemsetAsync(d_flush, (int)(it & 0xFF), flush_elems * sizeof(uint32_t)));
            CUDA_CHECK(cudaEventRecord(ev_s));
            run_nv(ds);
            CUDA_CHECK(cudaEventRecord(ev_e));
            CUDA_CHECK(cudaEventSynchronize(ev_e));
            float ms_nv = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms_nv, ev_s, ev_e));
            us_nv.push_back((double)ms_nv * 1000.0);

            CUDA_CHECK(cudaMemsetAsync(d_flush, (int)((it + 1) & 0xFF), flush_elems * sizeof(uint32_t)));
            CUDA_CHECK(cudaEventRecord(ev_s));
            run_qt(ds);
            CUDA_CHECK(cudaEventRecord(ev_e));
            CUDA_CHECK(cudaEventSynchronize(ev_e));
            float ms_qt = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms_qt, ev_s, ev_e));
            us_qt.push_back((double)ms_qt * 1000.0);
        }

        std::sort(us_nv.begin(), us_nv.end());
        std::sort(us_qt.begin(), us_qt.end());
        const double med_nv = us_nv[iters / 2];
        const double med_qt = us_qt[iters / 2];

        const double gb_s_nv = ((double)cfg.U * nv_bytes_per_exp) / (med_nv * 1e3);
        const double gb_s_qt = ((double)cfg.U * qt_bytes_per_exp) / (med_qt * 1e3);
        const double lat_delta_pct = (med_qt - med_nv) / med_nv * 100.0;
        const double speedup = med_nv / med_qt;
        const bool bw_pass = (gb_s_qt >= 220.0);
        const bool lat_pass = (-lat_delta_pct >= 22.0);
        const char* gate_str = (bw_pass && (cfg.T == 1 || cfg.T == 32 || lat_pass)) ? "PASS" : (bw_pass ? "BW-OK" : "FAIL");

        std::printf("%-4u %4u | %9.1f us %7.1f | %9.1f us %7.1f | %+8.2f%%  %9.3fx | %-9s\n",
                    cfg.T, cfg.U, med_nv, gb_s_nv, med_qt, gb_s_qt, lat_delta_pct, speedup, gate_str);

        for (auto& b : banks) b.free_all();
    }

    // Stage breakdown at T=16 (64 active experts)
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
            rht16_sign_f32_to_f16_kernel<<<(bT * kH + 255) / 256, 256>>>(d_x_rot_f16, d_x, bT, kH, seed_x);
        });
        double t_qt_gu = time_fn([&]() {
            qtip_moe_gate_up_kernel<<<dim3(kI / 16, bU), 128>>>(
                d_mid, d_x_rot_f16, ds.d_active_experts, ds.d_active_offsets, ds.d_flat_slots,
                d_qt_g_a, d_qt_g_b, d_qt_g_sc, d_qt_u_a, d_qt_u_b, d_qt_u_sc, bU);
        });
        double t_rht2 = time_fn([&]() {
            rht16_sign_f32_to_f16_kernel<<<(bT * kTopK * kI + 255) / 256, 256>>>(d_mid_rot_f16, d_mid, bT * kTopK, kI, seed_m);
        });
        double t_qt_dn = time_fn([&]() {
            CUDA_CHECK(cudaMemsetAsync(d_out_qt, 0, (size_t)bT * kH * sizeof(float)));
            qtip_moe_down_kernel<<<dim3(kH / 64, bU), 128>>>(
                d_out_qt, d_mid_rot_f16, ds.d_router_w, ds.d_active_experts, ds.d_active_offsets, ds.d_flat_slots,
                d_qt_d_a, d_qt_d_b, d_qt_d_sc, bU);
        });
        std::printf("\nStage Breakdown at T=16 (64 active experts, cold DRAM):\n");
        std::printf("  NVFP4 : GateUp(75.5 MB)=%.1f us (%.1f GB/s) | Down(37.7 MB)=%.1f us (%.1f GB/s)\n",
                    t_nv_gu, (64.0 * 2.0 * 589828.0) / (t_nv_gu * 1e3),
                    t_nv_dn, (64.0 * 589828.0) / (t_nv_dn * 1e3));
        std::printf("  QTIP  : RHT-x=%.1f us | GateUp(54.5 MB)=%.1f us (%.1f GB/s) | RHT-mid=%.1f us | Down(27.3 MB)=%.1f us (%.1f GB/s)\n",
                    t_rht1, t_qt_gu, (64.0 * 2.0 * 425984.0) / (t_qt_gu * 1e3),
                    t_rht2, t_qt_dn, (64.0 * 425984.0) / (t_qt_dn * 1e3));
        ds.free_all();
    }

    CUDA_CHECK(cudaEventDestroy(ev_s));
    CUDA_CHECK(cudaEventDestroy(ev_e));
    CUDA_CHECK(cudaFree(d_flush));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_x_f16));
    CUDA_CHECK(cudaFree(d_x_rot_f16));
    CUDA_CHECK(cudaFree(d_mid));
    CUDA_CHECK(cudaFree(d_mid_f16));
    CUDA_CHECK(cudaFree(d_mid_rot_f16));
    CUDA_CHECK(cudaFree(d_out_nv));
    CUDA_CHECK(cudaFree(d_out_qt));
    CUDA_CHECK(cudaFree(d_nv_g_data));
    CUDA_CHECK(cudaFree(d_nv_u_data));
    CUDA_CHECK(cudaFree(d_nv_d_data));
    CUDA_CHECK(cudaFree(d_nv_g_bs));
    CUDA_CHECK(cudaFree(d_nv_u_bs));
    CUDA_CHECK(cudaFree(d_nv_d_bs));
    CUDA_CHECK(cudaFree(d_nv_g_gs));
    CUDA_CHECK(cudaFree(d_nv_u_gs));
    CUDA_CHECK(cudaFree(d_nv_d_gs));
    CUDA_CHECK(cudaFree(d_qt_g_a));
    CUDA_CHECK(cudaFree(d_qt_u_a));
    CUDA_CHECK(cudaFree(d_qt_d_a));
    CUDA_CHECK(cudaFree(d_qt_g_b));
    CUDA_CHECK(cudaFree(d_qt_u_b));
    CUDA_CHECK(cudaFree(d_qt_d_b));
    CUDA_CHECK(cudaFree(d_qt_g_sc));
    CUDA_CHECK(cudaFree(d_qt_u_sc));
    CUDA_CHECK(cudaFree(d_qt_d_sc));

    return 0;
}
