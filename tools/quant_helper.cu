/*
 * Q4GB10 v1 GPU Quantization Helper (NVIDIA GB10, sm_121a, CUDA 13.0)
 *
 * Implements:
 *   - MSE-optimal NVFP4 per-16-element UE4M3 scale search (adjacent-nibble E2M1 +
 *     128x4 swizzled UE4M3 block scales + per-matrix/per-expert FP32 global scale g)
 *   - Row-scaled FP8 E4M3 (Q4GB10_DTYPE_FP8_ROW, g_r = amax(row)/448, never 0x7f NaN)
 *   - Fast streaming BF16 copy / gate_up split with finiteness checking & IEEE CRC32
 *   - Persistent --server RPC mode (zero process-spawn overhead across 1,046+ tensors)
 *   - --self-test verification mode (CPU FP64 parity + MSE vs amax/6 SNR + CRC32)
 *
 * Compile:
 *   nvcc -gencode arch=compute_121a,code=sm_121a -O3 -lineinfo -lcublasLt -lcublas \
 *        tools/quant_helper.cu -o build/quant_helper
 */

#include "../src/models/qwen4/q4gb10_format.h"

#include <cuda_runtime.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

#define CHECK_CUDA(call) do {                                                \
    cudaError_t err__ = (call);                                              \
    if (err__ != cudaSuccess) {                                              \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",                         \
                __FILE__, __LINE__, cudaGetErrorString(err__));              \
        exit(1);                                                             \
    }                                                                        \
} while (0)

#define CHECK_CUBLAS(call) do {                                              \
    cublasStatus_t st__ = (call);                                            \
    if (st__ != CUBLAS_STATUS_SUCCESS) {                                     \
        fprintf(stderr, "cuBLAS error at %s:%d: status=%d\n",                \
                __FILE__, __LINE__, (int)st__);                              \
        exit(1);                                                             \
    }                                                                        \
} while (0)

// ============================================================================
// Fast Slice-by-8 IEEE 802.3 CRC32 (bit-exact with Python zlib.crc32)
// ============================================================================

static uint32_t g_crc_tables[8][256];
static bool g_crc_inited = false;

static void init_crc32_tables() {
    if (g_crc_inited) return;
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        }
        g_crc_tables[0][i] = c;
    }
    for (int t = 1; t < 8; ++t) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = g_crc_tables[t - 1][i];
            g_crc_tables[t][i] = g_crc_tables[0][c & 0xFFu] ^ (c >> 8);
        }
    }
    g_crc_inited = true;
}

static uint32_t crc32_update(uint32_t crc, const void* data, size_t len) {
    init_crc32_tables();
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint32_t c = crc ^ 0xFFFFFFFFu;
    while (len > 0 && ((uintptr_t)p & 7u) != 0) {
        c = g_crc_tables[0][(c ^ *p++) & 0xFFu] ^ (c >> 8);
        --len;
    }
    while (len >= 8) {
        uint32_t lo, hi;
        memcpy(&lo, p, 4);
        memcpy(&hi, p + 4, 4);
        lo ^= c;
        c = g_crc_tables[7][lo & 0xFFu] ^
            g_crc_tables[6][(lo >> 8) & 0xFFu] ^
            g_crc_tables[5][(lo >> 16) & 0xFFu] ^
            g_crc_tables[4][(lo >> 24) & 0xFFu] ^
            g_crc_tables[3][hi & 0xFFu] ^
            g_crc_tables[2][(hi >> 8) & 0xFFu] ^
            g_crc_tables[1][(hi >> 16) & 0xFFu] ^
            g_crc_tables[0][(hi >> 24) & 0xFFu];
        p += 8;
        len -= 8;
    }
    while (len > 0) {
        c = g_crc_tables[0][(c ^ *p++) & 0xFFu] ^ (c >> 8);
        --len;
    }
    return c ^ 0xFFFFFFFFu;
}

// ============================================================================
// POSIX exact pread / pwrite helpers
// ============================================================================

static bool pread_exact(int fd, void* buf, size_t nbytes, uint64_t offset) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t done = 0;
    while (done < nbytes) {
        ssize_t r = pread(fd, p + done, nbytes - done, (off_t)(offset + done));
        if (r <= 0) return false;
        done += (size_t)r;
    }
    return true;
}

static bool pwrite_exact(int fd, const void* buf, size_t nbytes, uint64_t offset) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t done = 0;
    while (done < nbytes) {
        ssize_t w = pwrite(fd, p + done, nbytes - done, (off_t)(offset + done));
        if (w <= 0) return false;
        done += (size_t)w;
    }
    return true;
}

// ============================================================================
// Constant LUTs & Device Helpers
// ============================================================================

__constant__ float c_ue4m3[128];
static float h_ue4m3[128];

static void init_ue4m3_lut() {
    h_ue4m3[0] = 0.0f;
    for (int c = 1; c < 8; ++c) {
        h_ue4m3[c] = (float)c / 512.0f;
    }
    for (int c = 8; c <= 126; ++c) {
        int exp = (c >> 3) - 7;
        int mant = c & 7;
        h_ue4m3[c] = ldexpf(1.0f + (float)mant / 8.0f, exp);
    }
    h_ue4m3[127] = 0.0f;
    CHECK_CUDA(cudaMemcpyToSymbol(c_ue4m3, h_ue4m3, sizeof(h_ue4m3)));
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
    uint32_t u = ((uint32_t)bits) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ bool bf16_bits_is_finite(uint16_t bits) {
    return (bits & 0x7F80u) != 0x7F80u;
}

__device__ __forceinline__ int float_to_ue4m3_code_clamped(float v) {
    if (v <= 0.0f) return 1;
    if (v >= 448.0f) return 126;
    __nv_fp8_storage_t s = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    int c = (int)((uint8_t)s & 0x7Fu);
    if (c < 1) c = 1;
    if (c > 126) c = 126;
    return c;
}

__device__ __forceinline__ void atomicMaxFloat(float* addr, float val) {
    unsigned int* addr_as_ui = reinterpret_cast<unsigned int*>(addr);
    unsigned int old = *addr_as_ui, assumed;
    do {
        assumed = old;
        if (__uint_as_float(assumed) >= val) break;
        old = atomicCAS(addr_as_ui, assumed, __float_as_uint(val));
    } while (assumed != old);
}

// ============================================================================
// Device Stats Accumulator
// ============================================================================

struct QuantStatsDev {
    double sum_w2;
    double sum_err2;
    double sum_hw2;
    double sum_herr2;
    float  max_abs_err;
    uint32_t pad0;
    unsigned long long zero_count;
    unsigned long long max_code_count;
    unsigned long long clipped_count;
    unsigned long long nonfinite_count;
};

struct QuantStatsHost {
    double sum_w2 = 0.0;
    double sum_err2 = 0.0;
    double sum_hw2 = 0.0;
    double sum_herr2 = 0.0;
    float  max_abs_err = 0.0f;
    uint64_t zero_count = 0;
    uint64_t max_code_count = 0;
    uint64_t clipped_count = 0;
    uint64_t nonfinite_count = 0;
    uint64_t n_elems = 0;
    float g_min = 0.0f;
    float g_max = 0.0f;
    uint32_t crc32 = 0;
};

// ============================================================================
// Kernel 1: Per-matrix / per-expert BF16 amax + finiteness check
// Supports strided source experts (e.g. gate_up_proj [E, src_rows, K], row_off)
// ============================================================================

__global__ void bf16_amax_kernel(
    const uint16_t* __restrict__ src,
    float* __restrict__ d_amax,
    unsigned long long* __restrict__ d_nonfinite,
    int E, int N, int K,
    int src_rows_per_e, int src_row_off)
{
    int e = blockIdx.y;
    if (e >= E) return;

    const uint64_t total = (uint64_t)N * (uint64_t)K;
    const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;

    const uint16_t* e_base = src + ((uint64_t)e * src_rows_per_e + src_row_off) * K;
    float local_max = 0.0f;
    unsigned long long local_nf = 0;

    // Vectorized uint4 (8 BF16 elements) path when K is multiple of 8
    const uint64_t total_v8 = total >> 3;
    const uint4* e_v8 = reinterpret_cast<const uint4*>(e_base);
    for (uint64_t v = idx; v < total_v8; v += stride) {
        uint4 pack = e_v8[v];
        uint16_t vals[8];
        vals[0] = (uint16_t)(pack.x & 0xFFFFu);
        vals[1] = (uint16_t)(pack.x >> 16);
        vals[2] = (uint16_t)(pack.y & 0xFFFFu);
        vals[3] = (uint16_t)(pack.y >> 16);
        vals[4] = (uint16_t)(pack.z & 0xFFFFu);
        vals[5] = (uint16_t)(pack.z >> 16);
        vals[6] = (uint16_t)(pack.w & 0xFFFFu);
        vals[7] = (uint16_t)(pack.w >> 16);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (!bf16_bits_is_finite(vals[i])) {
                local_nf++;
            } else {
                float fv = fabsf(bf16_bits_to_f32(vals[i]));
                if (fv > local_max) local_max = fv;
            }
        }
    }

    // Warp reduction
    for (int off = 16; off > 0; off >>= 1) {
        float other = __shfl_down_sync(0xFFFFFFFFu, local_max, off);
        if (other > local_max) local_max = other;
        local_nf += __shfl_down_sync(0xFFFFFFFFu, local_nf, off);
    }

    __shared__ float s_max[32];
    __shared__ unsigned long long s_nf[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) {
        s_max[wid] = local_max;
        s_nf[wid] = local_nf;
    }
    __syncthreads();

    if (wid == 0) {
        int nwarps = blockDim.x >> 5;
        float bmax = (lane < nwarps) ? s_max[lane] : 0.0f;
        unsigned long long bnf = (lane < nwarps) ? s_nf[lane] : 0ull;
        for (int off = 16; off > 0; off >>= 1) {
            float o = __shfl_down_sync(0xFFFFFFFFu, bmax, off);
            if (o > bmax) bmax = o;
            bnf += __shfl_down_sync(0xFFFFFFFFu, bnf, off);
        }
        if (lane == 0) {
            if (bmax > 0.0f) atomicMaxFloat(&d_amax[e], bmax);
            if (bnf > 0ull) atomicAdd(d_nonfinite, bnf);
        }
    }
}

// ============================================================================
// Kernel 2: NVFP4 MSE-Optimal Per-16-Element Block Quantization
//
// Each thread handles ONE 16-element block (e, r, j):
//   - Loads 16 BF16 elements (2 x uint4) into registers
//   - mode == 0 (mse): sweeps every contiguous UE4M3 code in
//       [max(1, ue4m3(0.65*amax/(6g)) - 2) .. min(126, ue4m3(1.50*amax/(4g)) + 2)]
//       (covers amax/6, amax/4, {0.70,0.80,0.90,0.95,1.00,1.05,1.15,1.25,1.40}
//       and all neighboring UE4M3 codes with zero gaps — ~18-22 candidates!)
//   - mode == 1 (exact): enumerates all 126 positive finite UE4M3 codes 1..126
//   - mode == 2 (amax6): single baseline amax/6 scale (for A/B self-test comparison)
//   - Writes adjacent-nibble packed codes (uint64_t) + exact 128x4 swizzled scale
//   - Accumulates exact FP64 reconstruction error stats
// ============================================================================

__device__ __forceinline__ float dequant_e2m1_nibble(uint8_t nib) {
    uint8_t mag = nib & 7u;
    float v = (mag == 0u) ? 0.0f :
              (mag == 1u) ? 0.5f :
              (mag == 2u) ? 1.0f :
              (mag == 3u) ? 1.5f :
              (mag == 4u) ? 2.0f :
              (mag == 5u) ? 3.0f :
              (mag == 6u) ? 4.0f : 6.0f;
    return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ float quant_e2m1_scalar(float x, uint8_t& nib) {
    uint8_t sign = (x < 0.0f) ? 8u : 0u;
    float a = fabsf(x);
    uint8_t mag;
    float q;
    if      (a <= 0.25f) { mag = 0u; q = 0.0f; }
    else if (a <  0.75f) { mag = 1u; q = 0.5f; }
    else if (a <= 1.25f) { mag = 2u; q = 1.0f; }
    else if (a <  1.75f) { mag = 3u; q = 1.5f; }
    else if (a <= 2.50f) { mag = 4u; q = 2.0f; }
    else if (a <  3.50f) { mag = 5u; q = 3.0f; }
    else if (a <= 5.00f) { mag = 6u; q = 4.0f; }
    else                 { mag = 7u; q = 6.0f; }
    nib = (mag == 0u) ? 0u : (sign | mag);
    return sign ? -q : q;
}

__global__ void nvfp4_quant_kernel(
    const uint16_t* __restrict__ src,
    const float* __restrict__ d_g,
    const float* __restrict__ d_h_diag, // optional [E, K] (or nullptr for unweighted MSE)
    uint8_t* __restrict__ d_Q,
    uint8_t* __restrict__ d_sf,
    QuantStatsDev* __restrict__ d_stats,
    int E, int N, int K, int Np, int Kp,
    int src_rows_per_e, int src_row_off,
    int mode)
{
    const int J_valid = K >> 4;
    const int J = Kp >> 4;
    const uint64_t blocks_per_e = (uint64_t)N * (uint64_t)J_valid;
    const uint64_t total_blocks = (uint64_t)E * blocks_per_e;

    const uint64_t bid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;

    double my_w2 = 0.0;
    double my_err2 = 0.0;
    double my_hw2 = 0.0;
    double my_herr2 = 0.0;
    float  my_max_err = 0.0f;
    unsigned long long my_zeros = 0;
    unsigned long long my_maxc = 0;
    unsigned long long my_clipped = 0;

    if (bid < total_blocks) {
        const int e = (int)(bid / blocks_per_e);
        const uint64_t rem = bid - (uint64_t)e * blocks_per_e;
        const int r = (int)(rem / (uint64_t)J_valid);
        const int j = (int)(rem - (uint64_t)r * (uint64_t)J_valid);

        const uint16_t* blk_ptr = src + (((uint64_t)e * src_rows_per_e + src_row_off + r) * K + (uint64_t)j * 16);
        const uint4* vp = reinterpret_cast<const uint4*>(blk_ptr);
        uint4 v0 = vp[0];
        uint4 v1 = vp[1];

        float w[16];
        w[0]  = bf16_bits_to_f32((uint16_t)(v0.x & 0xFFFFu));
        w[1]  = bf16_bits_to_f32((uint16_t)(v0.x >> 16));
        w[2]  = bf16_bits_to_f32((uint16_t)(v0.y & 0xFFFFu));
        w[3]  = bf16_bits_to_f32((uint16_t)(v0.y >> 16));
        w[4]  = bf16_bits_to_f32((uint16_t)(v0.z & 0xFFFFu));
        w[5]  = bf16_bits_to_f32((uint16_t)(v0.z >> 16));
        w[6]  = bf16_bits_to_f32((uint16_t)(v0.w & 0xFFFFu));
        w[7]  = bf16_bits_to_f32((uint16_t)(v0.w >> 16));
        w[8]  = bf16_bits_to_f32((uint16_t)(v1.x & 0xFFFFu));
        w[9]  = bf16_bits_to_f32((uint16_t)(v1.x >> 16));
        w[10] = bf16_bits_to_f32((uint16_t)(v1.y & 0xFFFFu));
        w[11] = bf16_bits_to_f32((uint16_t)(v1.y >> 16));
        w[12] = bf16_bits_to_f32((uint16_t)(v1.z & 0xFFFFu));
        w[13] = bf16_bits_to_f32((uint16_t)(v1.z >> 16));
        w[14] = bf16_bits_to_f32((uint16_t)(v1.w & 0xFFFFu));
        w[15] = bf16_bits_to_f32((uint16_t)(v1.w >> 16));

        float h[16];
        if (d_h_diag != nullptr) {
            const float* hp = d_h_diag + (uint64_t)e * K + (uint64_t)j * 16;
            const float4* hv = reinterpret_cast<const float4*>(hp);
            float4 h0 = hv[0], h1 = hv[1], h2 = hv[2], h3 = hv[3];
            h[0] = h0.x; h[1] = h0.y; h[2] = h0.z; h[3] = h0.w;
            h[4] = h1.x; h[5] = h1.y; h[6] = h1.z; h[7] = h1.w;
            h[8] = h2.x; h[9] = h2.y; h[10] = h2.z; h[11] = h2.w;
            h[12] = h3.x; h[13] = h3.y; h[14] = h3.z; h[15] = h3.w;
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) h[i] = 1.0f;
        }

        float blk_amax = 0.0f;
        float h_sum = 0.0f;
        float hw2_f = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float a = fabsf(w[i]);
            if (a > blk_amax) blk_amax = a;
            double wi2 = (double)w[i] * (double)w[i];
            my_w2 += wi2;
            my_hw2 += (double)h[i] * wi2;
            h_sum += h[i];
            hw2_f = fmaf(h[i] * w[i], w[i], hw2_f);
        }

        const float g = d_g[e];
        uint8_t best_sc = 0u;
        uint8_t best_bytes[8] = {0, 0, 0, 0, 0, 0, 0, 0};

        if (blk_amax == 0.0f) {
            best_sc = 0u;
            my_zeros = 16ull;
        } else {
            int c_lo, c_hi;
            if (mode == 1) {
                c_lo = 1;
                c_hi = 126;
            } else if (mode == 2) {
                int c0 = float_to_ue4m3_code_clamped((blk_amax / 6.0f) / g);
                c_lo = c0;
                c_hi = c0;
            } else if (d_h_diag != nullptr) {
                // Widened Hessian-aware search: allows clipping quiet-channel weight outliers
                // so high-Hessian channels get finer quantization resolution!
                float w_h_rms = sqrtf(hw2_f / fmaxf(h_sum, 1e-30f));
                float s_lo = fminf((0.50f * blk_amax / 6.0f) / g, (0.35f * w_h_rms / 6.0f) / g);
                float s_hi = (1.50f * blk_amax / 4.0f) / g;
                c_lo = float_to_ue4m3_code_clamped(s_lo) - 4;
                c_hi = float_to_ue4m3_code_clamped(s_hi) + 2;
                if (c_lo < 1) c_lo = 1;
                if (c_hi > 126) c_hi = 126;
                if (c_hi < c_lo) c_hi = c_lo;
            } else {
                float s_lo = (0.65f * blk_amax / 6.0f) / g;
                float s_hi = (1.50f * blk_amax / 4.0f) / g;
                c_lo = float_to_ue4m3_code_clamped(s_lo) - 2;
                c_hi = float_to_ue4m3_code_clamped(s_hi) + 2;
                if (c_lo < 1) c_lo = 1;
                if (c_hi > 126) c_hi = 126;
                if (c_hi < c_lo) c_hi = c_lo;
            }

            float best_sse = 1e38f;
            int win_sc = c_lo;

            for (int sc = c_lo; sc <= c_hi; ++sc) {
                float gs = g * c_ue4m3[sc];
                float inv_gs = 1.0f / gs;
                float sse = 0.0f;
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    float2 scaled = make_float2(w[2 * p] * inv_gs, w[2 * p + 1] * inv_gs);
                    __nv_fp4x2_storage_t q2 = __nv_cvt_float2_to_fp4x2(scaled, __NV_E2M1, cudaRoundNearest);
                    __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2(q2, __NV_E2M1);
                    float2 dq = __half22float2(*reinterpret_cast<const __half2*>(&h2));
                    float d0 = w[2 * p] - gs * dq.x;
                    float d1 = w[2 * p + 1] - gs * dq.y;
                    sse = fmaf(h[2 * p] * d0, d0, fmaf(h[2 * p + 1] * d1, d1, sse));
                }
                if (sse < best_sse) {
                    best_sse = sse;
                    win_sc = sc;
                }
            }

            best_sc = (uint8_t)win_sc;
            float gs = g * c_ue4m3[win_sc];
            float inv_gs = 1.0f / gs;
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                float s0 = w[2 * p] * inv_gs;
                float s1 = w[2 * p + 1] * inv_gs;
                if (fabsf(s0) > 6.0f) my_clipped++;
                if (fabsf(s1) > 6.0f) my_clipped++;
                __nv_fp4x2_storage_t q2 = __nv_cvt_float2_to_fp4x2(make_float2(s0, s1), __NV_E2M1, cudaRoundNearest);
                uint8_t b = (uint8_t)q2;
                uint8_t lo = b & 0x0Fu;
                uint8_t hi = (b >> 4) & 0x0Fu;
                if (lo == 0x08u) lo = 0x00u;
                if (hi == 0x08u) hi = 0x00u;
                best_bytes[p] = (uint8_t)(lo | (hi << 4));

                if ((lo & 7u) == 0u) my_zeros++;
                if ((hi & 7u) == 0u) my_zeros++;
                if ((lo & 7u) == 7u) my_maxc++;
                if ((hi & 7u) == 7u) my_maxc++;

                __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)best_bytes[p], __NV_E2M1);
                float2 dq = __half22float2(*reinterpret_cast<const __half2*>(&h2));
                double e0 = (double)w[2 * p] - (double)gs * (double)dq.x;
                double e1 = (double)w[2 * p + 1] - (double)gs * (double)dq.y;
                my_err2 += e0 * e0 + e1 * e1;
                my_herr2 += (double)h[2 * p] * e0 * e0 + (double)h[2 * p + 1] * e1 * e1;
                float ae0 = fabsf((float)e0);
                float ae1 = fabsf((float)e1);
                if (ae0 > my_max_err) my_max_err = ae0;
                if (ae1 > my_max_err) my_max_err = ae1;
            }
        }

        // Write 8 packed bytes (16 nibbles)
        uint64_t q_slice = (uint64_t)Np * (uint64_t)(Kp >> 1);
        uint8_t* dst_q = d_Q + (uint64_t)e * q_slice + (uint64_t)r * (uint64_t)(Kp >> 1) + (uint64_t)j * 8;
        uint64_t packed64;
        memcpy(&packed64, best_bytes, 8);
        *reinterpret_cast<uint64_t*>(dst_q) = packed64;

        // Write 128x4 swizzled UE4M3 scale
        uint64_t sf_slice = (uint64_t)Np * (uint64_t)J;
        uint64_t soff = q4gb10_nvfp4_scale_offset((uint64_t)r, (uint64_t)j, (uint64_t)J);
        d_sf[(uint64_t)e * sf_slice + soff] = best_sc;
    }

    // Block reduction of stats (minimize global atomics)
    for (int off = 16; off > 0; off >>= 1) {
        my_w2      += __shfl_down_sync(0xFFFFFFFFu, my_w2, off);
        my_err2    += __shfl_down_sync(0xFFFFFFFFu, my_err2, off);
        my_hw2     += __shfl_down_sync(0xFFFFFFFFu, my_hw2, off);
        my_herr2   += __shfl_down_sync(0xFFFFFFFFu, my_herr2, off);
        float om    = __shfl_down_sync(0xFFFFFFFFu, my_max_err, off);
        if (om > my_max_err) my_max_err = om;
        my_zeros   += __shfl_down_sync(0xFFFFFFFFu, my_zeros, off);
        my_maxc    += __shfl_down_sync(0xFFFFFFFFu, my_maxc, off);
        my_clipped += __shfl_down_sync(0xFFFFFFFFu, my_clipped, off);
    }

    __shared__ double s_w2[8];
    __shared__ double s_e2[8];
    __shared__ double s_hw2[8];
    __shared__ double s_he2[8];
    __shared__ float  s_me[8];
    __shared__ unsigned long long s_z[8];
    __shared__ unsigned long long s_mc[8];
    __shared__ unsigned long long s_cl[8];

    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) {
        s_w2[wid]  = my_w2;
        s_e2[wid]  = my_err2;
        s_hw2[wid] = my_hw2;
        s_he2[wid] = my_herr2;
        s_me[wid]  = my_max_err;
        s_z[wid]   = my_zeros;
        s_mc[wid]  = my_maxc;
        s_cl[wid]  = my_clipped;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int nwarps = blockDim.x >> 5;
        double bw2 = 0.0, be2 = 0.0, bhw2 = 0.0, bhe2 = 0.0;
        float bme = 0.0f;
        unsigned long long bz = 0, bmc = 0, bcl = 0;
        for (int i = 0; i < nwarps; ++i) {
            bw2  += s_w2[i];
            be2  += s_e2[i];
            bhw2 += s_hw2[i];
            bhe2 += s_he2[i];
            if (s_me[i] > bme) bme = s_me[i];
            bz   += s_z[i];
            bmc  += s_mc[i];
            bcl  += s_cl[i];
        }
        atomicAdd(&d_stats->sum_w2, bw2);
        atomicAdd(&d_stats->sum_err2, be2);
        atomicAdd(&d_stats->sum_hw2, bhw2);
        atomicAdd(&d_stats->sum_herr2, bhe2);
        atomicMaxFloat(&d_stats->max_abs_err, bme);
        atomicAdd(&d_stats->zero_count, bz);
        atomicAdd(&d_stats->max_code_count, bmc);
        atomicAdd(&d_stats->clipped_count, bcl);
    }
}

// ============================================================================
// Kernel 2B: Block-16-Ordered GPTQ Helper Kernels
// ============================================================================

__global__ void permute_bf16_to_f32_kernel(
    const uint16_t* __restrict__ src,
    const int* __restrict__ d_perm_col, // [K]: perm_col[new_c] = orig_c
    float* __restrict__ dst_w,          // [E * N, K] FP32
    int E, int N, int K,
    int src_rows_per_e, int src_row_off)
{
    uint64_t total = (uint64_t)E * (uint64_t)N * (uint64_t)K;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t p = idx; p < total; p += stride) {
        int new_c = (int)(p % (uint64_t)K);
        uint64_t row_flat = p / (uint64_t)K;
        int e = (int)(row_flat / (uint64_t)N);
        int r = (int)(row_flat - (uint64_t)e * N);
        int orig_c = d_perm_col[new_c];
        uint16_t bits = src[((uint64_t)e * src_rows_per_e + src_row_off + r) * K + orig_c];
        dst_w[p] = bf16_bits_to_f32(bits);
    }
}

/*
 * One thread per row (e, r) processes block `nb` (16 permuted columns [c0..c0+15]):
 *   - Caches U_blk[16][16] (upper triangular block of U where U^T U = H_p^{-1}) in shared memory
 *   - Searches UE4M3 scales `sc in [c_lo..c_hi]` running the EXACT 16-step intra-block GPTQ loop
 *     in registers, minimizing sum_{i=0..15} ((w[i] - q_i) / U[i][i])^2 (exact Schur-complement loss!)
 *   - Writes E_blk[row_flat, 0..15] = err_i for trailing cuBLAS SGEMM update
 *   - Unpermutes the 16 E2M1 nibbles via `orig_lane[0..15]` and writes packed Q + swizzled sf
 *     at original block index `orig_b`
 */
__global__ void nvfp4_gptq_block16_kernel(
    const float* __restrict__ d_W,        // [E * N, K] FP32 (current GPTQ working matrix)
    const float* __restrict__ d_U,        // [K, K] FP32 upper-triangular U (U^T U = H_p^{-1})
    const float* __restrict__ d_g,        // [E] FP32 global scales
    const uint8_t* __restrict__ d_orig_lane, // [16]: orig_lane[i] in 0..15
    float* __restrict__ d_E_blk,          // [E * N, 16] FP32 output scaled error for trailing GEMM
    uint8_t* __restrict__ d_Q,            // [E, Np, Kp/2]
    uint8_t* __restrict__ d_sf,           // [E, Np, Kp/16] swizzled
    QuantStatsDev* __restrict__ d_stats,
    int E, int N, int K, int Np, int Kp,
    int nb, int orig_b, int mode)
{
    __shared__ float s_U[16][16];
    __shared__ float s_inv_diag[16];
    __shared__ uint8_t s_olane[16];

    const int c0 = nb * 16;
    if (threadIdx.x < 256) {
        int i = threadIdx.x >> 4;
        int k = threadIdx.x & 15;
        s_U[i][k] = (k >= i) ? d_U[(size_t)(c0 + i) * K + (c0 + k)] : 0.0f;
    }
    if (threadIdx.x < 16) {
        float d = d_U[(size_t)(c0 + threadIdx.x) * K + (c0 + threadIdx.x)];
        s_inv_diag[threadIdx.x] = (d > 1e-20f) ? (1.0f / d) : 0.0f;
        s_olane[threadIdx.x] = d_orig_lane[threadIdx.x];
    }
    __syncthreads();

    const int total_rows = E * N;
    const int row_flat = blockIdx.x * blockDim.x + threadIdx.x;

    double my_w2 = 0.0;
    double my_err2 = 0.0;
    double my_herr2 = 0.0;
    float  my_max_err = 0.0f;
    unsigned long long my_zeros = 0;
    unsigned long long my_maxc = 0;
    unsigned long long my_clipped = 0;

    if (row_flat < total_rows) {
        const int e = row_flat / N;
        const int r = row_flat - e * N;
        const float* w_ptr = d_W + (uint64_t)row_flat * K + c0;

        float w0[16];
        float blk_amax = 0.0f;
        float inv_d2_sum = 0.0f;
        float hw2_f = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float v = w_ptr[i];
            w0[i] = v;
            float a = fabsf(v);
            if (a > blk_amax) blk_amax = a;
            my_w2 += (double)v * (double)v;
            float wt = s_inv_diag[i] * s_inv_diag[i];
            inv_d2_sum += wt;
            hw2_f = fmaf(wt * v, v, hw2_f);
        }

        const float g = d_g[e];
        uint8_t best_sc = 0u;
        uint64_t packed64 = 0ull;
        float* e_out = d_E_blk + (uint64_t)row_flat * 16;

        if (blk_amax == 0.0f) {
            best_sc = 0u;
            my_zeros = 16ull;
            #pragma unroll
            for (int i = 0; i < 16; ++i) e_out[i] = 0.0f;
        } else {
            int c_lo, c_hi;
            if (mode == 1) {
                c_lo = 1;
                c_hi = 126;
            } else if (mode == 2) {
                int c = float_to_ue4m3_code_clamped((blk_amax / 6.0f) / g);
                c_lo = c;
                c_hi = c;
            } else {
                float w_h_rms = sqrtf(hw2_f / fmaxf(inv_d2_sum, 1e-30f));
                float s_lo = fminf((0.50f * blk_amax / 6.0f) / g, (0.35f * w_h_rms / 6.0f) / g);
                float s_hi = (1.50f * blk_amax / 4.0f) / g;
                c_lo = float_to_ue4m3_code_clamped(s_lo) - 4;
                c_hi = float_to_ue4m3_code_clamped(s_hi) + 2;
                if (c_lo < 1) c_lo = 1;
                if (c_hi > 126) c_hi = 126;
                if (c_hi < c_lo) c_hi = c_lo;
            }

            float best_loss = 1e38f;
            int win_sc = c_lo;

            for (int sc = c_lo; sc <= c_hi; ++sc) {
                float gs = g * c_ue4m3[sc];
                float inv_gs = 1.0f / gs;
                float w[16];
                #pragma unroll
                for (int i = 0; i < 16; ++i) w[i] = w0[i];

                float loss = 0.0f;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    uint8_t dummy_nib;
                    float qi = quant_e2m1_scalar(w[i] * inv_gs, dummy_nib) * gs;
                    float err = (w[i] - qi) * s_inv_diag[i];
                    loss = fmaf(err, err, loss);
                    #pragma unroll
                    for (int k = i + 1; k < 16; ++k) {
                        w[k] = fmaf(-err, s_U[i][k], w[k]);
                    }
                }
                if (loss < best_loss) {
                    best_loss = loss;
                    win_sc = sc;
                }
            }

            best_sc = (uint8_t)win_sc;
            float gs = g * c_ue4m3[win_sc];
            float inv_gs = 1.0f / gs;
            float w[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) w[i] = w0[i];

            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float scaled = w[i] * inv_gs;
                if (fabsf(scaled) > 6.0f) my_clipped++;
                uint8_t nib = 0u;
                float qi = quant_e2m1_scalar(scaled, nib) * gs;
                if ((nib & 7u) == 0u) my_zeros++;
                if ((nib & 7u) == 7u) my_maxc++;

                double diff = (double)w[i] - (double)qi;
                float err = (float)diff * s_inv_diag[i];
                e_out[i] = err;
                my_err2 += diff * diff;
                my_herr2 += (double)err * (double)err;
                float ad = fabsf((float)diff);
                if (ad > my_max_err) my_max_err = ad;

                packed64 |= (uint64_t)(nib & 0x0Fu) << ((unsigned)s_olane[i] * 4u);
                #pragma unroll
                for (int k = i + 1; k < 16; ++k) {
                    w[k] = fmaf(-err, s_U[i][k], w[k]);
                }
            }
        }

        uint64_t q_slice = (uint64_t)Np * (uint64_t)(Kp >> 1);
        uint8_t* dst_q = d_Q + (uint64_t)e * q_slice + (uint64_t)r * (uint64_t)(Kp >> 1) + (uint64_t)orig_b * 8;
        *reinterpret_cast<uint64_t*>(dst_q) = packed64;

        const int J = Kp >> 4;
        uint64_t sf_slice = (uint64_t)Np * (uint64_t)J;
        uint64_t soff = q4gb10_nvfp4_scale_offset((uint64_t)r, (uint64_t)orig_b, (uint64_t)J);
        d_sf[(uint64_t)e * sf_slice + soff] = best_sc;
    }

    // Block reduction of stats
    for (int off = 16; off > 0; off >>= 1) {
        my_w2      += __shfl_down_sync(0xFFFFFFFFu, my_w2, off);
        my_err2    += __shfl_down_sync(0xFFFFFFFFu, my_err2, off);
        my_herr2   += __shfl_down_sync(0xFFFFFFFFu, my_herr2, off);
        float om    = __shfl_down_sync(0xFFFFFFFFu, my_max_err, off);
        if (om > my_max_err) my_max_err = om;
        my_zeros   += __shfl_down_sync(0xFFFFFFFFu, my_zeros, off);
        my_maxc    += __shfl_down_sync(0xFFFFFFFFu, my_maxc, off);
        my_clipped += __shfl_down_sync(0xFFFFFFFFu, my_clipped, off);
    }

    __shared__ double s_w2[8];
    __shared__ double s_e2[8];
    __shared__ double s_he2[8];
    __shared__ float  s_me[8];
    __shared__ unsigned long long s_z[8];
    __shared__ unsigned long long s_mc[8];
    __shared__ unsigned long long s_cl[8];

    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) {
        s_w2[wid]  = my_w2;
        s_e2[wid]  = my_err2;
        s_he2[wid] = my_herr2;
        s_me[wid]  = my_max_err;
        s_z[wid]   = my_zeros;
        s_mc[wid]  = my_maxc;
        s_cl[wid]  = my_clipped;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int nwarps = blockDim.x >> 5;
        double bw2 = 0.0, be2 = 0.0, bhe2 = 0.0;
        float bme = 0.0f;
        unsigned long long bz = 0, bmc = 0, bcl = 0;
        for (int i = 0; i < nwarps; ++i) {
            bw2  += s_w2[i];
            be2  += s_e2[i];
            bhe2 += s_he2[i];
            if (s_me[i] > bme) bme = s_me[i];
            bz   += s_z[i];
            bmc  += s_mc[i];
            bcl  += s_cl[i];
        }
        atomicAdd(&d_stats->sum_w2, bw2);
        atomicAdd(&d_stats->sum_err2, be2);
        atomicAdd(&d_stats->sum_herr2, bhe2);
        atomicMaxFloat(&d_stats->max_abs_err, bme);
        atomicAdd(&d_stats->zero_count, bz);
        atomicAdd(&d_stats->max_code_count, bmc);
        atomicAdd(&d_stats->clipped_count, bcl);
    }
}

__global__ void zero_strict_upper_fp64_kernel(double* d_A, int K) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t tot = (uint64_t)K * (uint64_t)K;
    if (idx < tot) {
        int r = (int)(idx % (uint64_t)K); // column-major: idx = r + c*K
        int c = (int)(idx / (uint64_t)K);
        if (r < c) d_A[idx] = 0.0;
    }
}

__global__ void set_identity_fp64_kernel(double* d_I, int K) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t tot = (uint64_t)K * (uint64_t)K;
    if (idx < tot) {
        int r = (int)(idx % (uint64_t)K);
        int c = (int)(idx / (uint64_t)K);
        d_I[idx] = (r == c) ? 1.0 : 0.0;
    }
}

// ============================================================================
// Kernel 2C: Exact Block-16 Coordinate Descent (CD) & Per-Expert EB Kernels
// ============================================================================

// Computes exact FP64 16x16 reverse-Cholesky U_bb (U_bb^T U_bb = H_bb^{-1}) and H_bb^{-1}
// for every 16-column diagonal block b in [0, K/16). Uses shared memory -> 0 register spills.
__global__ void compute_block16_hinv_u_kernel(
    const float* __restrict__ d_H,      // [K, K] row-major symmetric PD
    float* __restrict__ d_Hinv_blk,     // [J, 16, 16] row-major FP32
    float* __restrict__ d_U_blk,        // [J, 16, 16] row-major upper-triangular FP32
    int K)
{
    int b = blockIdx.x;
    if (b >= (K >> 4) || threadIdx.x != 0) return;

    __shared__ double s_A[16][16];
    __shared__ double s_Linv[16][16];
    __shared__ double s_U[16][16];

    const int c0 = b * 16;
    // Load reversed 16x16 subblock A = J_rev * H_bb * J_rev
    for (int r = 0; r < 16; ++r) {
        for (int c = 0; c < 16; ++c) {
            double v0 = (double)d_H[(size_t)(c0 + 15 - r) * K + (c0 + 15 - c)];
            double v1 = (double)d_H[(size_t)(c0 + 15 - c) * K + (c0 + 15 - r)];
            s_A[r][c] = 0.5 * (v0 + v1);
        }
    }

    // Lower Cholesky A = L L^T in place (with safety floor on diagonal)
    for (int j = 0; j < 16; ++j) {
        double sum = s_A[j][j];
        for (int k = 0; k < j; ++k) sum -= s_A[j][k] * s_A[j][k];
        if (!(sum > 1e-12)) sum = 1e-12;
        double diag = sqrt(sum);
        s_A[j][j] = diag;
        double inv_d = 1.0 / diag;
        for (int i = j + 1; i < 16; ++i) {
            double s = s_A[i][j];
            for (int k = 0; k < j; ++k) s -= s_A[i][k] * s_A[j][k];
            s_A[i][j] = s * inv_d;
        }
        for (int i = 0; i < j; ++i) s_A[i][j] = 0.0;
    }

    // Invert lower triangular L -> s_Linv
    for (int c = 0; c < 16; ++c) {
        for (int r = 0; r < 16; ++r) {
            if (r < c) {
                s_Linv[r][c] = 0.0;
            } else if (r == c) {
                s_Linv[r][c] = 1.0 / s_A[r][r];
            } else {
                double s = 0.0;
                for (int k = c; k < r; ++k) s += s_A[r][k] * s_Linv[k][c];
                s_Linv[r][c] = -s / s_A[r][r];
            }
        }
    }

    // Reverse both axes -> upper triangular U_bb (U_bb^T U_bb = H_bb^{-1})
    float* u_out = d_U_blk + (size_t)b * 256;
    for (int r = 0; r < 16; ++r) {
        for (int c = 0; c < 16; ++c) {
            double v = (c >= r) ? s_Linv[15 - r][15 - c] : 0.0;
            s_U[r][c] = v;
            u_out[r * 16 + c] = (float)v;
        }
    }

    // H_bb^{-1} = U_bb^T U_bb
    float* hinv_out = d_Hinv_blk + (size_t)b * 256;
    for (int r = 0; r < 16; ++r) {
        for (int c = 0; c < 16; ++c) {
            double s = 0.0;
            int kmax = (r < c) ? r : c;
            for (int k = 0; k <= kmax; ++k) s += s_U[k][r] * s_U[k][c];
            hinv_out[r * 16 + c] = (float)s;
        }
    }
}

__global__ void bf16_to_f32_strided_kernel(
    const uint16_t* __restrict__ src,
    float* __restrict__ dst,
    int E, int N, int K,
    int src_rows_per_e, int src_row_off)
{
    uint64_t total = (uint64_t)E * (uint64_t)N * (uint64_t)K;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t p = idx; p < total; p += stride) {
        int k = (int)(p % (uint64_t)K);
        uint64_t rf = p / (uint64_t)K;
        int e = (int)(rf / (uint64_t)N);
        int r = (int)(rf - (uint64_t)e * N);
        uint16_t bits = src[((uint64_t)e * src_rows_per_e + src_row_off + r) * K + k];
        dst[p] = bf16_bits_to_f32(bits);
    }
}

__global__ void dequant_nvfp4_to_f32_kernel(
    const uint8_t* __restrict__ d_Q,
    const uint8_t* __restrict__ d_sf,
    const float* __restrict__ d_g,
    float* __restrict__ d_Q_f32,
    int E, int N, int K, int Np, int Kp)
{
    const int J_valid = K >> 4;
    const int J = Kp >> 4;
    const uint64_t total_blocks = (uint64_t)E * (uint64_t)N * (uint64_t)J_valid;
    const uint64_t bid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (bid >= total_blocks) return;

    const uint64_t bpe = (uint64_t)N * (uint64_t)J_valid;
    const int e = (int)(bid / bpe);
    const uint64_t rem = bid - (uint64_t)e * bpe;
    const int r = (int)(rem / (uint64_t)J_valid);
    const int j = (int)(rem - (uint64_t)r * (uint64_t)J_valid);

    const uint64_t q_slice = (uint64_t)Np * (uint64_t)(Kp >> 1);
    const uint64_t sf_slice = (uint64_t)Np * (uint64_t)J;
    const uint8_t sc = d_sf[(uint64_t)e * sf_slice + q4gb10_nvfp4_scale_offset((uint64_t)r, (uint64_t)j, (uint64_t)J)];
    const float gs = d_g[e] * c_ue4m3[sc & 0x7Fu];

    const uint8_t* qp = d_Q + (uint64_t)e * q_slice + (uint64_t)r * (uint64_t)(Kp >> 1) + (uint64_t)j * 8;
    const uint64_t packed64 = *reinterpret_cast<const uint64_t*>(qp);
    float* out = d_Q_f32 + ((uint64_t)e * N + r) * K + (uint64_t)j * 16;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        uint8_t nib = (uint8_t)((packed64 >> ((unsigned)i * 4u)) & 0x0Fu);
        out[i] = gs * dequant_e2m1_nibble(nib);
    }
}

__global__ void sub_from_f32_inplace_kernel(
    const float* __restrict__ a,
    float* __restrict__ b_inout,
    uint64_t n)
{
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i = idx; i < n; i += stride) {
        b_inout[i] = a[i] - b_inout[i];
    }
}

/*
 * Exact Block-16 Joint Scale+Code Coordinate Descent Kernel (0 register spills):
 *   Optimizes NVFP4 block b (columns [16b..16b+15]) of every row in [0, E*N)
 *   to strictly minimize f(Q) = Tr((Q - W) H (Q - W)^T) with exact monotonicity guard.
 */
__global__ void nvfp4_cd_block16_kernel(
    const float* __restrict__ d_H,        // [K, K] row-major regularized Hessian
    const float* __restrict__ d_Hinv_blk, // [J, 16, 16]
    const float* __restrict__ d_U_blk,    // [J, 16, 16]
    const float* __restrict__ d_R,        // [E*N, K] current residual (Q - W) * H
    const float* __restrict__ d_g,        // [E] global scales
    float* __restrict__ d_Q_f32,          // [E*N, K] in/out dequantized FP32 weights
    float* __restrict__ d_dQ_blk,         // [E*N, 16] out delta Q for trailing R update
    uint8_t* __restrict__ d_Q,            // [E, Np, Kp/2] in/out packed nibbles
    uint8_t* __restrict__ d_sf,           // [E, Np, Kp/16] in/out swizzled scales
    int E, int N, int K, int Np, int Kp,
    int b, int mode)
{
    __shared__ float s_H[16][16];
    __shared__ float s_Hinv[16][16];
    __shared__ float s_U[16][16];
    __shared__ float s_inv_diag[16];

    const int c0 = b * 16;
    if (threadIdx.x < 256) {
        int i = threadIdx.x >> 4;
        int k = threadIdx.x & 15;
        s_H[i][k]    = d_H[(size_t)(c0 + i) * K + (c0 + k)];
        s_Hinv[i][k] = d_Hinv_blk[(size_t)b * 256 + i * 16 + k];
        s_U[i][k]    = d_U_blk[(size_t)b * 256 + i * 16 + k];
    }
    __syncthreads();
    if (threadIdx.x < 16) {
        float d = s_U[threadIdx.x][threadIdx.x];
        s_inv_diag[threadIdx.x] = (d > 1e-20f) ? (1.0f / d) : 0.0f;
    }
    __syncthreads();

    const int total_rows = E * N;
    const int row_flat = blockIdx.x * blockDim.x + threadIdx.x;
    if (row_flat >= total_rows) return;

    const int e = row_flat / N;
    const int r = row_flat - e * N;
    float* q_ptr = d_Q_f32 + (uint64_t)row_flat * K + c0;
    const float* r_ptr = d_R + (uint64_t)row_flat * K + c0;
    float* dq_out = d_dQ_blk + (uint64_t)row_flat * 16;

    // 1. Compute optimal continuous target w_star = q_old - H_bb^{-1} * R_b
    float w_star[16];
    float blk_amax = 0.0f;
    float inv_d2_sum = 0.0f;
    float hw2_f = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            acc = fmaf(s_Hinv[i][k], r_ptr[k], acc);
        }
        float v = q_ptr[i] - acc;
        w_star[i] = v;
        float a = fabsf(v);
        if (a > blk_amax) blk_amax = a;
        float wt = s_inv_diag[i] * s_inv_diag[i];
        inv_d2_sum += wt;
        hw2_f = fmaf(wt * v, v, hw2_f);
    }

    const float g = d_g[e];
    uint8_t best_sc = 0u;
    uint64_t packed64 = 0ull;
    float q_cand[16];

    if (blk_amax == 0.0f) {
        best_sc = 0u;
        #pragma unroll
        for (int i = 0; i < 16; ++i) q_cand[i] = 0.0f;
    } else {
        int c_lo, c_hi;
        if (mode == 1) {
            c_lo = 1;
            c_hi = 126;
        } else if (mode == 2) {
            int c = float_to_ue4m3_code_clamped((blk_amax / 6.0f) / g);
            c_lo = c;
            c_hi = c;
        } else {
            float w_h_rms = sqrtf(hw2_f / fmaxf(inv_d2_sum, 1e-30f));
            float s_lo = fminf((0.50f * blk_amax / 6.0f) / g, (0.35f * w_h_rms / 6.0f) / g);
            float s_hi = (1.50f * blk_amax / 4.0f) / g;
            c_lo = float_to_ue4m3_code_clamped(s_lo) - 4;
            c_hi = float_to_ue4m3_code_clamped(s_hi) + 2;
            if (c_lo < 1) c_lo = 1;
            if (c_hi > 126) c_hi = 126;
            if (c_hi < c_lo) c_hi = c_lo;
        }

        float best_loss = 1e38f;
        int win_sc = c_lo;
        for (int sc = c_lo; sc <= c_hi; ++sc) {
            float gs = g * c_ue4m3[sc];
            float inv_gs = 1.0f / gs;
            float w[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) w[i] = w_star[i];

            float loss = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                uint8_t dummy_nib;
                float qi = quant_e2m1_scalar(w[i] * inv_gs, dummy_nib) * gs;
                float err = (w[i] - qi) * s_inv_diag[i];
                loss = fmaf(err, err, loss);
                #pragma unroll
                for (int k = i + 1; k < 16; ++k) {
                    w[k] = fmaf(-err, s_U[i][k], w[k]);
                }
            }
            if (loss < best_loss) {
                best_loss = loss;
                win_sc = sc;
            }
        }

        best_sc = (uint8_t)win_sc;
        float gs = g * c_ue4m3[win_sc];
        float inv_gs = 1.0f / gs;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            uint8_t nib = 0u;
            float qi = quant_e2m1_scalar(w_star[i] * inv_gs, nib) * gs;
            q_cand[i] = qi;
            float err = (w_star[i] - qi) * s_inv_diag[i];
            packed64 |= (uint64_t)(nib & 0x0Fu) << ((unsigned)i * 4u);
            #pragma unroll
            for (int k = i + 1; k < 16; ++k) {
                w_star[k] = fmaf(-err, s_U[i][k], w_star[k]);
            }
        }
    }

    // 2. Strict monotonicity guard: delta_obj = d^T H_bb d + 2 d^T R_b < 0
    // Reuse w_star[] to store d[i] = q_cand[i] - q_old[i] (zero extra registers!)
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        w_star[i] = q_cand[i] - q_ptr[i];
    }
    float delta_obj = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float hd = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            hd = fmaf(s_H[i][k], w_star[k], hd);
        }
        delta_obj = fmaf(w_star[i], hd + 2.0f * r_ptr[i], delta_obj);
    }

    if (delta_obj < -1e-12f && isfinite(delta_obj)) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            q_ptr[i] = q_cand[i];
            dq_out[i] = w_star[i];
        }
        uint64_t q_slice = (uint64_t)Np * (uint64_t)(Kp >> 1);
        uint8_t* dst_q = d_Q + (uint64_t)e * q_slice + (uint64_t)r * (uint64_t)(Kp >> 1) + (uint64_t)b * 8;
        *reinterpret_cast<uint64_t*>(dst_q) = packed64;

        const int J = Kp >> 4;
        uint64_t sf_slice = (uint64_t)Np * (uint64_t)J;
        uint64_t soff = q4gb10_nvfp4_scale_offset((uint64_t)r, (uint64_t)b, (uint64_t)J);
        d_sf[(uint64_t)e * sf_slice + soff] = best_sc;
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) dq_out[i] = 0.0f;
    }
}

__global__ void nvfp4_recompute_stats_kernel(
    const uint16_t* __restrict__ src,
    const float* __restrict__ d_Q_f32,
    const uint8_t* __restrict__ d_Q,
    const uint8_t* __restrict__ d_sf,
    const float* __restrict__ d_g,
    QuantStatsDev* __restrict__ d_stats,
    int E, int N, int K, int Np, int Kp,
    int src_rows_per_e, int src_row_off)
{
    const int J_valid = K >> 4;
    const int J = Kp >> 4;
    const uint64_t bpe = (uint64_t)N * (uint64_t)J_valid;
    const uint64_t total_blocks = (uint64_t)E * bpe;
    const uint64_t bid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;

    double my_w2 = 0.0, my_err2 = 0.0;
    float my_max_err = 0.0f;
    unsigned long long my_zeros = 0, my_maxc = 0, my_clipped = 0;

    if (bid < total_blocks) {
        const int e = (int)(bid / bpe);
        const uint64_t rem = bid - (uint64_t)e * bpe;
        const int r = (int)(rem / (uint64_t)J_valid);
        const int j = (int)(rem - (uint64_t)r * (uint64_t)J_valid);

        const uint16_t* sp = src + (((uint64_t)e * src_rows_per_e + src_row_off + r) * K + (uint64_t)j * 16);
        const float* qp = d_Q_f32 + ((uint64_t)e * N + r) * K + (uint64_t)j * 16;
        const uint64_t q_slice = (uint64_t)Np * (uint64_t)(Kp >> 1);
        const uint64_t sf_slice = (uint64_t)Np * (uint64_t)J;
        const uint64_t packed64 = *reinterpret_cast<const uint64_t*>(
            d_Q + (uint64_t)e * q_slice + (uint64_t)r * (uint64_t)(Kp >> 1) + (uint64_t)j * 8);
        const uint8_t sc = d_sf[(uint64_t)e * sf_slice + q4gb10_nvfp4_scale_offset((uint64_t)r, (uint64_t)j, (uint64_t)J)];
        const float gs = d_g[e] * c_ue4m3[sc & 0x7Fu];
        const float inv_gs = (gs > 0.0f) ? (1.0f / gs) : 0.0f;

        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float w = bf16_bits_to_f32(sp[i]);
            float q = qp[i];
            my_w2 += (double)w * (double)w;
            double diff = (double)w - (double)q;
            my_err2 += diff * diff;
            float ad = fabsf((float)diff);
            if (ad > my_max_err) my_max_err = ad;
            if (gs > 0.0f && fabsf(w * inv_gs) > 6.0f) my_clipped++;
            uint8_t nib = (uint8_t)((packed64 >> ((unsigned)i * 4u)) & 0x0Fu);
            if ((nib & 7u) == 0u) my_zeros++;
            if ((nib & 7u) == 7u) my_maxc++;
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        my_w2      += __shfl_down_sync(0xFFFFFFFFu, my_w2, off);
        my_err2    += __shfl_down_sync(0xFFFFFFFFu, my_err2, off);
        float om    = __shfl_down_sync(0xFFFFFFFFu, my_max_err, off);
        if (om > my_max_err) my_max_err = om;
        my_zeros   += __shfl_down_sync(0xFFFFFFFFu, my_zeros, off);
        my_maxc    += __shfl_down_sync(0xFFFFFFFFu, my_maxc, off);
        my_clipped += __shfl_down_sync(0xFFFFFFFFu, my_clipped, off);
    }
    __shared__ double s_w2[8], s_e2[8];
    __shared__ float s_me[8];
    __shared__ unsigned long long s_z[8], s_mc[8], s_cl[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) {
        s_w2[wid] = my_w2; s_e2[wid] = my_err2; s_me[wid] = my_max_err;
        s_z[wid] = my_zeros; s_mc[wid] = my_maxc; s_cl[wid] = my_clipped;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int nwarps = blockDim.x >> 5;
        double bw2 = 0.0, be2 = 0.0; float bme = 0.0f;
        unsigned long long bz = 0, bmc = 0, bcl = 0;
        for (int i = 0; i < nwarps; ++i) {
            bw2 += s_w2[i]; be2 += s_e2[i];
            if (s_me[i] > bme) bme = s_me[i];
            bz += s_z[i]; bmc += s_mc[i]; bcl += s_cl[i];
        }
        atomicAdd(&d_stats->sum_w2, bw2);
        atomicAdd(&d_stats->sum_err2, be2);
        atomicMaxFloat(&d_stats->max_abs_err, bme);
        atomicAdd(&d_stats->zero_count, bz);
        atomicAdd(&d_stats->max_code_count, bmc);
        atomicAdd(&d_stats->clipped_count, bcl);
    }
}

// Reconstructs guaranteed-PSD Empirical-Bayes shrunk per-expert gate_up_proj Hessian on GPU:
//   H_est[r,c] = (r==c ? sigma_e[r]^2 : corr_weight * sigma_e[r] * C_layer[r,c] * sigma_e[c])
//                + mu_e[r] * mu_e[c]
//   with optional PSD congruence winsorization s[k] = min(1, sqrt(diag_cap / d_norm[k]))
//   H_out[r,c] = s[r] * (inv_mean_diag * H_est[r,c]) * s[c] + (r==c ? damp : 0)
__global__ void build_gu_expert_H_kernel(
    const float* __restrict__ d_C_layer,  // [K, K] unit-diag correlation matrix
    const float* __restrict__ d_sigma_e,  // [K] shrunk expert std (already pre-scaled by s[k] * sqrt(inv_mean_diag))
    const float* __restrict__ d_mu_e,     // [K] shrunk expert mean (already pre-scaled by s[k] * sqrt(inv_mean_diag))
    float* __restrict__ d_H_out,          // [K, K] normalized + winsorized + damped output
    int K, float corr_weight, float damp)
{
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t tot = (uint64_t)K * (uint64_t)K;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t p = idx; p < tot; p += stride) {
        int r = (int)(p / (uint64_t)K);
        int c = (int)(p - (uint64_t)r * K);
        float v;
        if (r == c) {
            v = d_sigma_e[r] * d_sigma_e[r] + d_mu_e[r] * d_mu_e[r] + damp;
        } else {
            float cov_term = (corr_weight != 0.0f) ? (corr_weight * d_sigma_e[r] * d_C_layer[p] * d_sigma_e[c]) : 0.0f;
            v = cov_term + d_mu_e[r] * d_mu_e[c];
        }
        d_H_out[p] = v;
    }
}

// ============================================================================
// Kernel 3: Row-Scaled FP8 E4M3 (Q4GB10_DTYPE_FP8_ROW)
// One block (256 threads) per row r in [0, N)
// ============================================================================

__global__ void fp8_row_quant_kernel(
    const uint16_t* __restrict__ src,
    uint8_t* __restrict__ d_Q,
    float* __restrict__ d_grow,
    QuantStatsDev* __restrict__ d_stats,
    int N, int K)
{
    const int r = blockIdx.x;
    if (r >= N) return;

    const uint16_t* row_src = src + (uint64_t)r * K;
    uint8_t* row_dst = d_Q + (uint64_t)r * K;

    // Pass 1: row amax + finiteness check
    float local_max = 0.0f;
    unsigned long long local_nf = 0;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        uint16_t bits = row_src[k];
        if (!bf16_bits_is_finite(bits)) {
            local_nf++;
        } else {
            float a = fabsf(bf16_bits_to_f32(bits));
            if (a > local_max) local_max = a;
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_down_sync(0xFFFFFFFFu, local_max, off);
        if (o > local_max) local_max = o;
        local_nf += __shfl_down_sync(0xFFFFFFFFu, local_nf, off);
    }

    __shared__ float s_max[8];
    __shared__ unsigned long long s_nf[8];
    __shared__ float s_row_g;
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) {
        s_max[wid] = local_max;
        s_nf[wid] = local_nf;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int nwarps = blockDim.x >> 5;
        float rmax = 0.0f;
        unsigned long long rnf = 0;
        for (int i = 0; i < nwarps; ++i) {
            if (s_max[i] > rmax) rmax = s_max[i];
            rnf += s_nf[i];
        }
        if (rnf > 0) atomicAdd(&d_stats->nonfinite_count, rnf);
        float gr = (rmax == 0.0f) ? 1.0f : fmaxf(rmax / 448.0f, 1e-30f);
        s_row_g = (rmax == 0.0f) ? 0.0f : gr;
        d_grow[r] = gr;
    }
    __syncthreads();

    float gr = s_row_g;
    double my_w2 = 0.0;
    double my_err2 = 0.0;
    float  my_max_err = 0.0f;
    unsigned long long my_zeros = 0;
    unsigned long long my_maxc = 0;

    if (gr == 0.0f) {
        for (int k = threadIdx.x; k < K; k += blockDim.x) {
            row_dst[k] = 0u;
            my_zeros++;
        }
    } else {
        float inv_g = 1.0f / gr;
        for (int k = threadIdx.x; k < K; k += blockDim.x) {
            float w = bf16_bits_to_f32(row_src[k]);
            my_w2 += (double)w * (double)w;
            float scaled = fminf(fmaxf(w * inv_g, -448.0f), 448.0f);
            __nv_fp8_storage_t s = __nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3);
            uint8_t c = (uint8_t)s;
            uint8_t mag = c & 0x7Fu;
            if (mag == 0x7Fu) {
                mag = 0x7Eu;
                c = (c & 0x80u) | 0x7Eu;
            }
            if (mag == 0u) {
                c = 0u; // canonical +0
                my_zeros++;
            } else if (mag == 0x7Eu) {
                my_maxc++;
            }
            row_dst[k] = c;

            float dq = (c & 0x80u) ? -c_ue4m3[mag] : c_ue4m3[mag];
            double err = (double)w - (double)gr * (double)dq;
            my_err2 += err * err;
            float ae = fabsf((float)err);
            if (ae > my_max_err) my_max_err = ae;
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        my_w2    += __shfl_down_sync(0xFFFFFFFFu, my_w2, off);
        my_err2  += __shfl_down_sync(0xFFFFFFFFu, my_err2, off);
        float om  = __shfl_down_sync(0xFFFFFFFFu, my_max_err, off);
        if (om > my_max_err) my_max_err = om;
        my_zeros += __shfl_down_sync(0xFFFFFFFFu, my_zeros, off);
        my_maxc  += __shfl_down_sync(0xFFFFFFFFu, my_maxc, off);
    }

    __shared__ double s_w2[8];
    __shared__ double s_e2[8];
    __shared__ float  s_me[8];
    __shared__ unsigned long long s_z[8];
    __shared__ unsigned long long s_mc[8];
    if (lane == 0) {
        s_w2[wid] = my_w2;
        s_e2[wid] = my_err2;
        s_me[wid] = my_max_err;
        s_z[wid]  = my_zeros;
        s_mc[wid] = my_maxc;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int nwarps = blockDim.x >> 5;
        double bw2 = 0.0, be2 = 0.0;
        float bme = 0.0f;
        unsigned long long bz = 0, bmc = 0;
        for (int i = 0; i < nwarps; ++i) {
            bw2 += s_w2[i];
            be2 += s_e2[i];
            if (s_me[i] > bme) bme = s_me[i];
            bz  += s_z[i];
            bmc += s_mc[i];
        }
        atomicAdd(&d_stats->sum_w2, bw2);
        atomicAdd(&d_stats->sum_err2, be2);
        atomicMaxFloat(&d_stats->max_abs_err, bme);
        atomicAdd(&d_stats->zero_count, bz);
        atomicAdd(&d_stats->max_code_count, bmc);
    }
}

// ============================================================================
// Reusable Staging Arena (keeps peak RAM < ~350 MiB across full 35B model)
// ============================================================================

struct QuantWorkspace {
    // Reusable device buffers
    uint16_t* d_bf16 = nullptr;
    size_t    d_bf16_cap = 0;

    uint8_t*  d_Q = nullptr;
    size_t    d_Q_cap = 0;

    uint8_t*  d_sf = nullptr;
    size_t    d_sf_cap = 0;

    float*    d_g = nullptr;
    size_t    d_g_cap = 0;

    float*    d_h_diag = nullptr;
    size_t    d_h_diag_cap = 0;

    // GPTQ device buffers
    float*    d_W_f32 = nullptr;
    size_t    d_W_f32_cap = 0;
    float*    d_U_f32 = nullptr;
    size_t    d_U_f32_cap = 0;
    float*    d_E_blk = nullptr;
    size_t    d_E_blk_cap = 0;
    int*      d_perm_col = nullptr;
    size_t    d_perm_col_cap = 0;
    uint8_t*  d_orig_lane = nullptr;
    double*   d_chol_A = nullptr;
    size_t    d_chol_A_cap = 0;
    double*   d_chol_B = nullptr;
    size_t    d_chol_B_cap = 0;

    // Coordinate Descent & EB-shrunk MoE GPU buffers
    float*    d_H_f32 = nullptr;
    size_t    d_H_f32_cap = 0;
    float*    d_Q_f32 = nullptr;
    size_t    d_Q_f32_cap = 0;
    float*    d_R_f32 = nullptr;
    size_t    d_R_f32_cap = 0;
    float*    d_Hinv_blk = nullptr;
    size_t    d_Hinv_blk_cap = 0;
    float*    d_U_blk = nullptr;
    size_t    d_U_blk_cap = 0;
    float*    d_C_layer = nullptr;
    size_t    d_C_layer_cap = 0;
    float*    d_vec_a = nullptr;
    size_t    d_vec_a_cap = 0;
    float*    d_vec_b = nullptr;
    size_t    d_vec_b_cap = 0;

    cublasHandle_t cublas = nullptr;
    QuantStatsDev* d_stats = nullptr;

    // Reusable host buffers
    std::vector<uint8_t> h_in;
    std::vector<uint8_t> h_Q;
    std::vector<uint8_t> h_sf;

    // Cached open source shard fd and Hessian .h2bin fd
    std::string cached_src_path;
    int cached_src_fd = -1;
    std::string cached_h_path;
    int cached_h_fd = -1;

    QuantWorkspace() {
        CHECK_CUDA(cudaMalloc(&d_stats, sizeof(QuantStatsDev)));
        CHECK_CUDA(cudaMalloc(&d_orig_lane, 16 * sizeof(uint8_t)));
        CHECK_CUBLAS(cublasCreate(&cublas));
    }

    ~QuantWorkspace() {
        if (cached_src_fd >= 0) close(cached_src_fd);
        if (cached_h_fd >= 0) close(cached_h_fd);
        if (cublas) cublasDestroy(cublas);
        if (d_bf16) cudaFree(d_bf16);
        if (d_Q) cudaFree(d_Q);
        if (d_sf) cudaFree(d_sf);
        if (d_g) cudaFree(d_g);
        if (d_h_diag) cudaFree(d_h_diag);
        if (d_W_f32) cudaFree(d_W_f32);
        if (d_U_f32) cudaFree(d_U_f32);
        if (d_E_blk) cudaFree(d_E_blk);
        if (d_perm_col) cudaFree(d_perm_col);
        if (d_orig_lane) cudaFree(d_orig_lane);
        if (d_chol_A) cudaFree(d_chol_A);
        if (d_chol_B) cudaFree(d_chol_B);
        if (d_H_f32) cudaFree(d_H_f32);
        if (d_Q_f32) cudaFree(d_Q_f32);
        if (d_R_f32) cudaFree(d_R_f32);
        if (d_Hinv_blk) cudaFree(d_Hinv_blk);
        if (d_U_blk) cudaFree(d_U_blk);
        if (d_C_layer) cudaFree(d_C_layer);
        if (d_vec_a) cudaFree(d_vec_a);
        if (d_vec_b) cudaFree(d_vec_b);
        if (d_stats) cudaFree(d_stats);
    }

    int open_src(const std::string& path) {
        if (cached_src_path == path && cached_src_fd >= 0) {
            return cached_src_fd;
        }
        if (cached_src_fd >= 0) {
            close(cached_src_fd);
            cached_src_fd = -1;
            cached_src_path.clear();
        }
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) return -1;
        cached_src_path = path;
        cached_src_fd = fd;
        return fd;
    }

    int open_h(const std::string& path) {
        if (cached_h_path == path && cached_h_fd >= 0) {
            return cached_h_fd;
        }
        if (cached_h_fd >= 0) {
            close(cached_h_fd);
            cached_h_fd = -1;
            cached_h_path.clear();
        }
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) return -1;
        cached_h_path = path;
        cached_h_fd = fd;
        return fd;
    }

    void ensure_d_bf16(size_t bytes) {
        if (bytes > d_bf16_cap) {
            if (d_bf16) cudaFree(d_bf16);
            CHECK_CUDA(cudaMalloc(&d_bf16, bytes));
            d_bf16_cap = bytes;
        }
    }
    void ensure_d_Q(size_t bytes) {
        if (bytes > d_Q_cap) {
            if (d_Q) cudaFree(d_Q);
            CHECK_CUDA(cudaMalloc(&d_Q, bytes));
            d_Q_cap = bytes;
        }
    }
    void ensure_d_sf(size_t bytes) {
        if (bytes > d_sf_cap) {
            if (d_sf) cudaFree(d_sf);
            CHECK_CUDA(cudaMalloc(&d_sf, bytes));
            d_sf_cap = bytes;
        }
    }
    void ensure_d_g(size_t count) {
        if (count > d_g_cap) {
            if (d_g) cudaFree(d_g);
            CHECK_CUDA(cudaMalloc(&d_g, count * sizeof(float)));
            d_g_cap = count;
        }
    }
    void ensure_d_h_diag(size_t count) {
        if (count > d_h_diag_cap) {
            if (d_h_diag) cudaFree(d_h_diag);
            CHECK_CUDA(cudaMalloc(&d_h_diag, count * sizeof(float)));
            d_h_diag_cap = count;
        }
    }
    void ensure_d_W_f32(size_t count) {
        if (count > d_W_f32_cap) {
            if (d_W_f32) cudaFree(d_W_f32);
            CHECK_CUDA(cudaMalloc(&d_W_f32, count * sizeof(float)));
            d_W_f32_cap = count;
        }
    }
    void ensure_d_U_f32(size_t count) {
        if (count > d_U_f32_cap) {
            if (d_U_f32) cudaFree(d_U_f32);
            CHECK_CUDA(cudaMalloc(&d_U_f32, count * sizeof(float)));
            d_U_f32_cap = count;
        }
    }
    void ensure_d_E_blk(size_t count) {
        if (count > d_E_blk_cap) {
            if (d_E_blk) cudaFree(d_E_blk);
            CHECK_CUDA(cudaMalloc(&d_E_blk, count * sizeof(float)));
            d_E_blk_cap = count;
        }
    }
    void ensure_d_perm_col(size_t count) {
        if (count > d_perm_col_cap) {
            if (d_perm_col) cudaFree(d_perm_col);
            CHECK_CUDA(cudaMalloc(&d_perm_col, count * sizeof(int)));
            d_perm_col_cap = count;
        }
    }
    void ensure_d_chol(size_t count) {
        if (count > d_chol_A_cap) {
            if (d_chol_A) cudaFree(d_chol_A);
            if (d_chol_B) cudaFree(d_chol_B);
            CHECK_CUDA(cudaMalloc(&d_chol_A, count * sizeof(double)));
            CHECK_CUDA(cudaMalloc(&d_chol_B, count * sizeof(double)));
            d_chol_A_cap = count;
            d_chol_B_cap = count;
        }
    }
    void ensure_d_H_f32(size_t count) {
        if (count > d_H_f32_cap) {
            if (d_H_f32) cudaFree(d_H_f32);
            CHECK_CUDA(cudaMalloc(&d_H_f32, count * sizeof(float)));
            d_H_f32_cap = count;
        }
    }
    void ensure_d_Q_f32(size_t count) {
        if (count > d_Q_f32_cap) {
            if (d_Q_f32) cudaFree(d_Q_f32);
            CHECK_CUDA(cudaMalloc(&d_Q_f32, count * sizeof(float)));
            d_Q_f32_cap = count;
        }
    }
    void ensure_d_R_f32(size_t count) {
        if (count > d_R_f32_cap) {
            if (d_R_f32) cudaFree(d_R_f32);
            CHECK_CUDA(cudaMalloc(&d_R_f32, count * sizeof(float)));
            d_R_f32_cap = count;
        }
    }
    void ensure_d_blk_mats(size_t j_count) {
        size_t need = j_count * 256u;
        if (need > d_Hinv_blk_cap) {
            if (d_Hinv_blk) cudaFree(d_Hinv_blk);
            if (d_U_blk) cudaFree(d_U_blk);
            CHECK_CUDA(cudaMalloc(&d_Hinv_blk, need * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_U_blk, need * sizeof(float)));
            d_Hinv_blk_cap = need;
            d_U_blk_cap = need;
        }
    }
    void ensure_d_C_layer(size_t count) {
        if (count > d_C_layer_cap) {
            if (d_C_layer) cudaFree(d_C_layer);
            CHECK_CUDA(cudaMalloc(&d_C_layer, count * sizeof(float)));
            d_C_layer_cap = count;
        }
    }
    void ensure_d_vecs(size_t count) {
        if (count > d_vec_a_cap) {
            if (d_vec_a) cudaFree(d_vec_a);
            if (d_vec_b) cudaFree(d_vec_b);
            CHECK_CUDA(cudaMalloc(&d_vec_a, count * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_vec_b, count * sizeof(float)));
            d_vec_a_cap = count;
            d_vec_b_cap = count;
        }
    }
};

// ============================================================================
// Core Operations
// ============================================================================

static int parse_mode(const std::string& s) {
    if (s == "mse") return 0;
    if (s == "exact") return 1;
    if (s == "amax6") return 2;
    return -1;
}

static void normalize_h_diag_host(std::vector<float>& h_diag, int E, int K, float h_damp, float h_power = 1.0f) {
    for (int e = 0; e < E; ++e) {
        float* row = h_diag.data() + (size_t)e * K;
        double sum = 0.0;
        int pos = 0;
        for (int k = 0; k < K; ++k) {
            float v = row[k];
            if (std::isfinite(v) && v > 0.0f) {
                sum += (double)v;
                pos++;
            } else {
                row[k] = 0.0f;
            }
        }
        if (pos == 0 || sum <= 0.0) {
            for (int k = 0; k < K; ++k) row[k] = 1.0f;
        } else {
            double inv_mean = (double)K / sum;
            for (int k = 0; k < K; ++k) {
                double norm_v = (double)row[k] * inv_mean;
                double pw = (h_power == 1.0f) ? norm_v : pow(norm_v, (double)h_power);
                row[k] = (float)pw + h_damp;
            }
        }
    }
}

static bool quantize_nvfp4_chunk_on_gpu(
    QuantWorkspace& ws,
    const uint16_t* h_bf16_ptr,
    int E_chunk, int N, int K, int Np, int Kp,
    int src_rows_per_e, int src_row_off,
    int mode,
    const float* fixed_g_host,     // if non-null, use these g[0..E_chunk-1] instead of computing amax
    const float* h_diag_chunk_host, // optional [E_chunk * K] normalized FP32 diag Hessian (or nullptr)
    std::vector<float>& out_g,
    uint8_t* h_Q_out,
    uint8_t* h_sf_out,
    QuantStatsDev& out_dev_stats,
    bool& had_nonfinite)
{
    const size_t bf16_bytes = (size_t)E_chunk * (size_t)src_rows_per_e * (size_t)K * 2;
    const size_t q_bytes = (size_t)E_chunk * (size_t)Np * (size_t)(Kp / 2);
    const size_t sf_bytes = (size_t)E_chunk * (size_t)Np * (size_t)(Kp / 16);

    ws.ensure_d_bf16(bf16_bytes);
    ws.ensure_d_Q(q_bytes);
    ws.ensure_d_sf(sf_bytes);
    ws.ensure_d_g((size_t)E_chunk);

    const float* d_h_ptr = nullptr;
    if (h_diag_chunk_host != nullptr) {
        size_t h_cnt = (size_t)E_chunk * (size_t)K;
        ws.ensure_d_h_diag(h_cnt);
        CHECK_CUDA(cudaMemcpy(ws.d_h_diag, h_diag_chunk_host, h_cnt * sizeof(float), cudaMemcpyHostToDevice));
        d_h_ptr = ws.d_h_diag;
    }

    CHECK_CUDA(cudaMemcpy(ws.d_bf16, h_bf16_ptr, bf16_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(ws.d_stats, 0, sizeof(QuantStatsDev)));

    if (Np != N || Kp != K) {
        CHECK_CUDA(cudaMemset(ws.d_Q, 0, q_bytes));
        CHECK_CUDA(cudaMemset(ws.d_sf, 0, sf_bytes));
    }

    out_g.resize(E_chunk);
    if (fixed_g_host != nullptr) {
        memcpy(out_g.data(), fixed_g_host, (size_t)E_chunk * sizeof(float));
        CHECK_CUDA(cudaMemcpy(ws.d_g, fixed_g_host, (size_t)E_chunk * sizeof(float), cudaMemcpyHostToDevice));
    } else {
        CHECK_CUDA(cudaMemset(ws.d_g, 0, (size_t)E_chunk * sizeof(float)));
        int grid_x = std::min(1024, std::max(1, (int)(((uint64_t)N * K / 8 + 255) / 256)));
        dim3 grid(grid_x, E_chunk);
        bf16_amax_kernel<<<grid, 256>>>(ws.d_bf16, ws.d_g, &ws.d_stats->nonfinite_count,
                                        E_chunk, N, K, src_rows_per_e, src_row_off);
        CHECK_CUDA(cudaDeviceSynchronize());

        QuantStatsDev tmp_st{};
        CHECK_CUDA(cudaMemcpy(&tmp_st, ws.d_stats, sizeof(QuantStatsDev), cudaMemcpyDeviceToHost));
        if (tmp_st.nonfinite_count > 0) {
            had_nonfinite = true;
            return false;
        }
        std::vector<float> h_amax(E_chunk);
        CHECK_CUDA(cudaMemcpy(h_amax.data(), ws.d_g, (size_t)E_chunk * sizeof(float), cudaMemcpyDeviceToHost));
        for (int e = 0; e < E_chunk; ++e) {
            float a = h_amax[e];
            if (!std::isfinite(a)) {
                had_nonfinite = true;
                return false;
            }
            out_g[e] = (a == 0.0f) ? 1.0f : fmaxf(a / (6.0f * 448.0f), 1e-30f);
        }
        CHECK_CUDA(cudaMemcpy(ws.d_g, out_g.data(), (size_t)E_chunk * sizeof(float), cudaMemcpyHostToDevice));
    }

    const uint64_t total_blocks = (uint64_t)E_chunk * (uint64_t)N * (uint64_t)(K / 16);
    const int threads = 256;
    const int grid_blocks = (int)((total_blocks + threads - 1) / threads);
    nvfp4_quant_kernel<<<grid_blocks, threads>>>(
        ws.d_bf16, ws.d_g, d_h_ptr, ws.d_Q, ws.d_sf, ws.d_stats,
        E_chunk, N, K, Np, Kp, src_rows_per_e, src_row_off, mode);
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaMemcpy(h_Q_out, ws.d_Q, q_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_sf_out, ws.d_sf, sf_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&out_dev_stats, ws.d_stats, sizeof(QuantStatsDev), cudaMemcpyDeviceToHost));
    return true;
}

// ============================================================================
// Block-16-Ordered Reverse-Cholesky GPTQ Engine (FP64 Cholesky via cuBLAS)
// ============================================================================

static bool cpu_cholesky_panel_lower_fp64(double* mat, int n, int ld) {
    // Column-major lower Cholesky in place on [n x n] with leading dim `ld`
    for (int j = 0; j < n; ++j) {
        double sum = mat[j + j * ld];
        for (int k = 0; k < j; ++k) {
            double v = mat[j + k * ld];
            sum -= v * v;
        }
        if (!(sum > 0.0) || !std::isfinite(sum)) return false;
        double diag = sqrt(sum);
        mat[j + j * ld] = diag;
        double inv_d = 1.0 / diag;
        for (int i = j + 1; i < n; ++i) {
            double s = mat[i + j * ld];
            for (int k = 0; k < j; ++k) {
                s -= mat[i + k * ld] * mat[j + k * ld];
            }
            mat[i + j * ld] = s * inv_d;
        }
        for (int i = 0; i < j; ++i) {
            mat[i + j * ld] = 0.0;
        }
    }
    return true;
}

/*
 * Computes upper-triangular U (row-major [K, K] FP32) such that U^T U = H_p^{-1}
 * using reverse-Cholesky in FP64 on GPU via cuBLAS (1 Cholesky + 1 Dtrsm):
 *   1. A = J_rev * H_p * J_rev
 *   2. L * L^T = A (blocked FP64 Cholesky, B=64)
 *   3. L_inv = L^{-1} (cublasDtrsm)
 *   4. U = J_rev * L_inv * J_rev  =>  U is upper triangular and U^T U = H_p^{-1}!
 */
static bool compute_gptq_U_on_gpu(
    QuantWorkspace& ws,
    const std::vector<float>& H_raw, // row-major [K, K] raw Hessian
    int K,
    float base_damp,
    std::vector<int>& out_perm_b,              // [J]: orig block index for new block nb
    std::vector<uint8_t>& out_orig_lane,       // [J * 16]: orig lane in 0..15
    std::vector<int>& out_perm_col,            // [K]: orig col index for new col c
    std::vector<float>& out_U_f32)             // row-major [K, K] FP32 upper-triangular U
{
    const int J = K / 16;

    // 1. Normalize H so mean(diag(H)) == 1.0 and isolate dead channels
    double diag_sum = 0.0;
    int pos_cnt = 0;
    for (int k = 0; k < K; ++k) {
        double d = (double)H_raw[(size_t)k * K + k];
        if (std::isfinite(d) && d > 0.0) {
            diag_sum += d;
            pos_cnt++;
        }
    }
    if (pos_cnt == 0 || diag_sum <= 0.0) {
        // Degenerate zero Hessian -> identity (falls back cleanly to unweighted block-16)
        out_perm_b.resize(J);
        out_orig_lane.resize(K);
        out_perm_col.resize(K);
        for (int b = 0; b < J; ++b) out_perm_b[b] = b;
        for (int b = 0; b < J; ++b)
            for (int i = 0; i < 16; ++i) {
                out_orig_lane[b * 16 + i] = (uint8_t)i;
                out_perm_col[b * 16 + i] = b * 16 + i;
            }
        out_U_f32.assign((size_t)K * K, 0.0f);
        for (int k = 0; k < K; ++k) out_U_f32[(size_t)k * K + k] = 1.0f;
        return true;
    }

    const double scale = (double)pos_cnt / diag_sum;
    std::vector<double> H_norm((size_t)K * K);
    std::vector<bool> is_dead(K, false);
    for (int k = 0; k < K; ++k) {
        double d = (double)H_raw[(size_t)k * K + k] * scale;
        if (!std::isfinite(d) || d <= 1e-12) is_dead[k] = true;
    }
    for (int r = 0; r < K; ++r) {
        for (int c = 0; c < K; ++c) {
            if (is_dead[r] || is_dead[c]) {
                H_norm[(size_t)r * K + c] = (r == c) ? 1.0 : 0.0;
            } else {
                // Symmetrize cleanly
                double v = 0.5 * ((double)H_raw[(size_t)r * K + c] + (double)H_raw[(size_t)c * K + r]) * scale;
                H_norm[(size_t)r * K + c] = std::isfinite(v) ? v : 0.0;
            }
        }
    }

    // 2. Block-16 actorder permutation (descending block trace + descending intra-block diag)
    std::vector<std::pair<double, int>> blk_scores(J);
    for (int b = 0; b < J; ++b) {
        double s = 0.0;
        for (int i = 0; i < 16; ++i) s += H_norm[(size_t)(b * 16 + i) * K + (b * 16 + i)];
        blk_scores[b] = {s, b};
    }
    std::stable_sort(blk_scores.begin(), blk_scores.end(),
                     [](const auto& a, const auto& b) { return a.first > b.first; });

    out_perm_b.resize(J);
    out_orig_lane.resize(K);
    out_perm_col.resize(K);
    for (int nb = 0; nb < J; ++nb) {
        int ob = blk_scores[nb].second;
        out_perm_b[nb] = ob;
        std::pair<double, int> lanes[16];
        for (int i = 0; i < 16; ++i) {
            int col = ob * 16 + i;
            lanes[i] = {H_norm[(size_t)col * K + col], i};
        }
        std::stable_sort(lanes, lanes + 16,
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        for (int i = 0; i < 16; ++i) {
            out_orig_lane[nb * 16 + i] = (uint8_t)lanes[i].second;
            out_perm_col[nb * 16 + i] = ob * 16 + lanes[i].second;
        }
    }

    // 3. Build reversed permuted matrix A = J_rev * (H_p + damp*I) * J_rev and run GPU blocked FP64 Cholesky
    ws.ensure_d_chol((size_t)K * K);
    std::vector<double> h_A((size_t)K * K);
    std::vector<double> h_panel(64 * 64);

    float damp = base_damp;
    bool chol_ok = false;
    for (int attempt = 0; attempt < 8; ++attempt) {
        for (int r = 0; r < K; ++r) {
            int pr = out_perm_col[K - 1 - r];
            for (int c = 0; c <= r; ++c) {
                int pc = out_perm_col[K - 1 - c];
                double val = H_norm[(size_t)pr * K + pc];
                if (r == c) val += (double)damp;
                // Column-major A[r + c*K] (symmetric: fill both or lower)
                h_A[(size_t)r + (size_t)c * K] = val;
                h_A[(size_t)c + (size_t)r * K] = val;
            }
        }
        CHECK_CUDA(cudaMemcpy(ws.d_chol_A, h_A.data(), (size_t)K * K * sizeof(double), cudaMemcpyHostToDevice));

        const int B = 64;
        const double one = 1.0, neg_one = -1.0;
        bool failed = false;
        for (int j = 0; j < K; j += B) {
            int jb = std::min(B, K - j);
            // Copy [jb x jb] diagonal block from d_chol_A (stride K) to host
            CHECK_CUDA(cudaMemcpy2D(
                h_panel.data(), (size_t)jb * sizeof(double),
                ws.d_chol_A + (size_t)j + (size_t)j * K, (size_t)K * sizeof(double),
                (size_t)jb * sizeof(double), jb, cudaMemcpyDeviceToHost));
            if (!cpu_cholesky_panel_lower_fp64(h_panel.data(), jb, jb)) {
                failed = true;
                break;
            }
            CHECK_CUDA(cudaMemcpy2D(
                ws.d_chol_A + (size_t)j + (size_t)j * K, (size_t)K * sizeof(double),
                h_panel.data(), (size_t)jb * sizeof(double),
                (size_t)jb * sizeof(double), jb, cudaMemcpyHostToDevice));

            int rem = K - (j + jb);
            if (rem > 0) {
                // L_21 = A_21 * L_jj^{-T}
                CHECK_CUBLAS(cublasDtrsm(
                    ws.cublas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER,
                    CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                    rem, jb, &one,
                    ws.d_chol_A + (size_t)j + (size_t)j * K, K,
                    ws.d_chol_A + (size_t)(j + jb) + (size_t)j * K, K));
                // A_22 -= L_21 * L_21^T (lower triangle)
                CHECK_CUBLAS(cublasDsyrk(
                    ws.cublas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N,
                    rem, jb, &neg_one,
                    ws.d_chol_A + (size_t)(j + jb) + (size_t)j * K, K,
                    &one,
                    ws.d_chol_A + (size_t)(j + jb) + (size_t)(j + jb) * K, K));
            }
        }
        if (!failed) {
            chol_ok = true;
            break;
        }
        damp = fmaxf(damp * 2.5f, 0.05f);
    }
    if (!chol_ok) return false;

    // Zero strict upper triangle of d_chol_A (now exact L) and solve L * d_chol_B = I
    int k2_blocks = (int)(((uint64_t)K * K + 255) / 256);
    zero_strict_upper_fp64_kernel<<<k2_blocks, 256>>>(ws.d_chol_A, K);
    set_identity_fp64_kernel<<<k2_blocks, 256>>>(ws.d_chol_B, K);
    const double one = 1.0;
    CHECK_CUBLAS(cublasDtrsm(
        ws.cublas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
        CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
        K, K, &one, ws.d_chol_A, K, ws.d_chol_B, K));
    CHECK_CUDA(cudaDeviceSynchronize());

    // Copy L^{-1} (column-major) and reverse both axes into row-major upper-triangular U
    CHECK_CUDA(cudaMemcpy(h_A.data(), ws.d_chol_B, (size_t)K * K * sizeof(double), cudaMemcpyDeviceToHost));
    out_U_f32.assign((size_t)K * K, 0.0f);
    for (int r = 0; r < K; ++r) {
        for (int c = r; c < K; ++c) {
            double v = h_A[(size_t)(K - 1 - r) + (size_t)(K - 1 - c) * K];
            out_U_f32[(size_t)r * K + c] = (float)v;
        }
    }
    return true;
}

static bool quantize_nvfp4_gptq_chunk_on_gpu(
    QuantWorkspace& ws,
    const uint16_t* h_bf16_ptr,
    int E_chunk, int N, int K, int Np, int Kp,
    int src_rows_per_e, int src_row_off,
    int mode,
    float g_headroom,
    const std::vector<int>& perm_b,
    const std::vector<uint8_t>& orig_lane,
    const std::vector<int>& perm_col,
    const std::vector<float>& h_U_f32,
    bool upload_U,
    std::vector<float>& out_g,
    uint8_t* h_Q_out,
    uint8_t* h_sf_out,
    QuantStatsDev& out_dev_stats,
    bool& had_nonfinite)
{
    const size_t bf16_bytes = (size_t)E_chunk * (size_t)src_rows_per_e * (size_t)K * 2;
    const size_t q_bytes = (size_t)E_chunk * (size_t)Np * (size_t)(Kp / 2);
    const size_t sf_bytes = (size_t)E_chunk * (size_t)Np * (size_t)(Kp / 16);
    const int total_rows = E_chunk * N;
    const int J = K / 16;

    ws.ensure_d_bf16(bf16_bytes);
    ws.ensure_d_Q(q_bytes);
    ws.ensure_d_sf(sf_bytes);
    ws.ensure_d_g((size_t)E_chunk);
    ws.ensure_d_W_f32((size_t)total_rows * (size_t)K);
    ws.ensure_d_U_f32((size_t)K * (size_t)K);
    ws.ensure_d_E_blk((size_t)total_rows * 16u);
    ws.ensure_d_perm_col((size_t)K);

    CHECK_CUDA(cudaMemcpy(ws.d_bf16, h_bf16_ptr, bf16_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(ws.d_stats, 0, sizeof(QuantStatsDev)));
    if (Np != N || Kp != K) {
        CHECK_CUDA(cudaMemset(ws.d_Q, 0, q_bytes));
        CHECK_CUDA(cudaMemset(ws.d_sf, 0, sf_bytes));
    }
    if (upload_U) {
        CHECK_CUDA(cudaMemcpy(ws.d_U_f32, h_U_f32.data(), (size_t)K * K * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ws.d_perm_col, perm_col.data(), (size_t)K * sizeof(int), cudaMemcpyHostToDevice));
    }

    // 1. Per-expert amax + finiteness check -> global scale g with GPTQ headroom
    CHECK_CUDA(cudaMemset(ws.d_g, 0, (size_t)E_chunk * sizeof(float)));
    int grid_x = std::min(1024, std::max(1, (int)(((uint64_t)N * K / 8 + 255) / 256)));
    bf16_amax_kernel<<<dim3(grid_x, E_chunk), 256>>>(
        ws.d_bf16, ws.d_g, &ws.d_stats->nonfinite_count,
        E_chunk, N, K, src_rows_per_e, src_row_off);
    CHECK_CUDA(cudaDeviceSynchronize());

    QuantStatsDev tmp_st{};
    CHECK_CUDA(cudaMemcpy(&tmp_st, ws.d_stats, sizeof(QuantStatsDev), cudaMemcpyDeviceToHost));
    if (tmp_st.nonfinite_count > 0) {
        had_nonfinite = true;
        return false;
    }
    std::vector<float> h_amax(E_chunk);
    CHECK_CUDA(cudaMemcpy(h_amax.data(), ws.d_g, (size_t)E_chunk * sizeof(float), cudaMemcpyDeviceToHost));
    out_g.resize(E_chunk);
    for (int e = 0; e < E_chunk; ++e) {
        float a = h_amax[e];
        if (!std::isfinite(a)) { had_nonfinite = true; return false; }
        out_g[e] = (a == 0.0f) ? 1.0f : fmaxf((g_headroom * a) / (6.0f * 448.0f), 1e-30f);
    }
    CHECK_CUDA(cudaMemcpy(ws.d_g, out_g.data(), (size_t)E_chunk * sizeof(float), cudaMemcpyHostToDevice));

    // 2. Permute BF16 source into working FP32 matrix d_W_f32 [total_rows, K]
    uint64_t tot_elems = (uint64_t)total_rows * (uint64_t)K;
    int p_blocks = (int)std::min((uint64_t)4096, (tot_elems + 255) / 256);
    permute_bf16_to_f32_kernel<<<p_blocks, 256>>>(
        ws.d_bf16, ws.d_perm_col, ws.d_W_f32, E_chunk, N, K, src_rows_per_e, src_row_off);

    // 3. Block-16 GPTQ loop
    const int row_blocks = (total_rows + 255) / 256;
    const float neg_one = -1.0f, pos_one = 1.0f;
    for (int nb = 0; nb < J; ++nb) {
        CHECK_CUDA(cudaMemcpy(ws.d_orig_lane, orig_lane.data() + nb * 16, 16 * sizeof(uint8_t), cudaMemcpyHostToDevice));
        nvfp4_gptq_block16_kernel<<<row_blocks, 256>>>(
            ws.d_W_f32, ws.d_U_f32, ws.d_g, ws.d_orig_lane,
            ws.d_E_blk, ws.d_Q, ws.d_sf, ws.d_stats,
            E_chunk, N, K, Np, Kp, nb, perm_b[nb], mode);

        int c0 = nb * 16;
        int c1 = c0 + 16;
        if (c1 < K) {
            int rem = K - c1;
            // Row-major: W[:, c1:K] -= E_blk[total_rows, 16] * U[c0:c0+16, c1:K]
            // Col-major: W^T[rem, total_rows] -= U^T[rem, 16] * E_blk^T[16, total_rows]
            CHECK_CUBLAS(cublasSgemm(
                ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                rem, total_rows, 16,
                &neg_one,
                ws.d_U_f32 + (size_t)c0 * K + c1, K,
                ws.d_E_blk, 16,
                &pos_one,
                ws.d_W_f32 + c1, K));
        }
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaMemcpy(h_Q_out, ws.d_Q, q_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_sf_out, ws.d_sf, sf_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&out_dev_stats, ws.d_stats, sizeof(QuantStatsDev), cudaMemcpyDeviceToHost));
    return true;
}

// ============================================================================
// Block-16 Coordinate Descent Refinement & Adaptive / EB-Shrunk MoE Drivers
// ============================================================================

static bool build_normalized_H_reg_host(
    const std::vector<float>& H_raw,
    int K, float damp,
    std::vector<float>& out_H_reg,
    std::vector<int>& out_block_order)
{
    const int J = K / 16;
    double diag_sum = 0.0;
    int pos_cnt = 0;
    for (int k = 0; k < K; ++k) {
        double d = (double)H_raw[(size_t)k * K + k];
        if (std::isfinite(d) && d > 0.0) { diag_sum += d; pos_cnt++; }
    }
    out_H_reg.assign((size_t)K * K, 0.0f);
    out_block_order.resize(J);
    if (pos_cnt == 0 || diag_sum <= 0.0) {
        for (int k = 0; k < K; ++k) out_H_reg[(size_t)k * K + k] = 1.0f + damp;
        for (int b = 0; b < J; ++b) out_block_order[b] = b;
        return false;
    }
    const double scale = (double)pos_cnt / diag_sum;
    std::vector<bool> is_dead(K, false);
    for (int k = 0; k < K; ++k) {
        double d = (double)H_raw[(size_t)k * K + k] * scale;
        if (!std::isfinite(d) || d <= 1e-12) is_dead[k] = true;
    }
    for (int r = 0; r < K; ++r) {
        for (int c = 0; c <= r; ++c) {
            float val;
            if (is_dead[r] || is_dead[c]) {
                val = (r == c) ? (1.0f + damp) : 0.0f;
            } else {
                double v = 0.5 * ((double)H_raw[(size_t)r * K + c] + (double)H_raw[(size_t)c * K + r]) * scale;
                if (!std::isfinite(v)) v = 0.0;
                if (r == c) v += (double)damp;
                val = (float)v;
            }
            out_H_reg[(size_t)r * K + c] = val;
            out_H_reg[(size_t)c * K + r] = val;
        }
    }
    std::vector<std::pair<double, int>> scores(J);
    for (int b = 0; b < J; ++b) {
        double s = 0.0;
        for (int i = 0; i < 16; ++i) s += (double)out_H_reg[(size_t)(b * 16 + i) * K + (b * 16 + i)];
        scores[b] = {s, b};
    }
    std::stable_sort(scores.begin(), scores.end(),
                     [](const auto& a, const auto& b) { return a.first > b.first; });
    for (int nb = 0; nb < J; ++nb) out_block_order[nb] = scores[nb].second;
    return true;
}

// Refines already-resident GPU (ws.d_Q, ws.d_sf, ws.d_g) against original ws.d_bf16
// using exact Block-16 Coordinate Descent on regularized GPU Hessian ws.d_H_f32 [K, K].
static void cd_refine_resident_on_gpu(
    QuantWorkspace& ws,
    int E_chunk, int N, int K, int Np, int Kp,
    int src_rows_per_e, int src_row_off,
    int mode, int cd_passes,
    const std::vector<int>& block_order,
    QuantStatsDev& out_dev_stats)
{
    if (cd_passes <= 0) return;
    const int total_rows = E_chunk * N;
    const int J = K / 16;
    const uint64_t tot_elems = (uint64_t)total_rows * (uint64_t)K;

    ws.ensure_d_W_f32(tot_elems);
    ws.ensure_d_Q_f32(tot_elems);
    ws.ensure_d_R_f32(tot_elems);
    ws.ensure_d_E_blk((size_t)total_rows * 16u);
    ws.ensure_d_blk_mats((size_t)J);

    // 1. Precompute exact FP64 16x16 H_bb^{-1} and U_bb for every block b on GPU
    compute_block16_hinv_u_kernel<<<J, 1>>>(ws.d_H_f32, ws.d_Hinv_blk, ws.d_U_blk, K);

    // 2. Unpack current d_Q -> d_Q_f32, load orig BF16 -> d_W_f32, compute Diff = Q - W in d_W_f32
    const uint64_t total_blocks = (uint64_t)E_chunk * (uint64_t)N * (uint64_t)J;
    dequant_nvfp4_to_f32_kernel<<<(int)((total_blocks + 255) / 256), 256>>>(
        ws.d_Q, ws.d_sf, ws.d_g, ws.d_Q_f32, E_chunk, N, K, Np, Kp);
    int e_blocks = (int)std::min((uint64_t)4096, (tot_elems + 255) / 256);
    bf16_to_f32_strided_kernel<<<e_blocks, 256>>>(
        ws.d_bf16, ws.d_W_f32, E_chunk, N, K, src_rows_per_e, src_row_off);
    sub_from_f32_inplace_kernel<<<e_blocks, 256>>>(ws.d_Q_f32, ws.d_W_f32, tot_elems);

    // 3. Initial residual R[total_rows, K] = Diff[total_rows, K] * H[K, K]
    const float one = 1.0f, zero = 0.0f;
    CHECK_CUBLAS(cublasSgemm(
        ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
        K, total_rows, K,
        &one, ws.d_H_f32, K, ws.d_W_f32, K,
        &zero, ws.d_R_f32, K));

    // 4. Exact monotone Block-16 Coordinate Descent sweeps
    const int row_blocks = (total_rows + 255) / 256;
    for (int pass = 0; pass < cd_passes; ++pass) {
        for (int nb = 0; nb < J; ++nb) {
            int b = block_order[nb];
            nvfp4_cd_block16_kernel<<<row_blocks, 256>>>(
                ws.d_H_f32, ws.d_Hinv_blk, ws.d_U_blk, ws.d_R_f32, ws.d_g,
                ws.d_Q_f32, ws.d_E_blk, ws.d_Q, ws.d_sf,
                E_chunk, N, K, Np, Kp, b, mode);
            int c0 = b * 16;
            CHECK_CUBLAS(cublasSgemm(
                ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                K, total_rows, 16,
                &one,
                ws.d_H_f32 + (size_t)c0 * K, K,
                ws.d_E_blk, 16,
                &one,
                ws.d_R_f32, K));
        }
    }

    // 5. Recompute exact weight-space stats after CD refinement
    CHECK_CUDA(cudaMemset(ws.d_stats, 0, sizeof(QuantStatsDev)));
    nvfp4_recompute_stats_kernel<<<(int)((total_blocks + 255) / 256), 256>>>(
        ws.d_bf16, ws.d_Q_f32, ws.d_Q, ws.d_sf, ws.d_g, ws.d_stats,
        E_chunk, N, K, Np, Kp, src_rows_per_e, src_row_off);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(&out_dev_stats, ws.d_stats, sizeof(QuantStatsDev), cudaMemcpyDeviceToHost));
}

// Guaranteed-PSD Ledoit-Wolf / Empirical-Bayes shrinkage + optional congruence winsorization
// for per-expert down_proj [K, K]
static void apply_eb_shrinkage_down_host(
    const std::vector<float>& H_in,
    int K, float neff, float eb_n0, float diag_cap,
    std::vector<float>& H_out)
{
    double diag_sum = 0.0;
    int pos_cnt = 0;
    for (int k = 0; k < K; ++k) {
        double d = (double)H_in[(size_t)k * K + k];
        if (std::isfinite(d) && d > 0.0) { diag_sum += d; pos_cnt++; }
    }
    H_out.assign((size_t)K * K, 0.0f);
    if (pos_cnt == 0 || diag_sum <= 0.0) {
        for (int k = 0; k < K; ++k) H_out[(size_t)k * K + k] = 1.0f;
        return;
    }
    const double scale = (double)pos_cnt / diag_sum;
    const double n_pos = (double)fmaxf(neff, 0.0f);
    const double alpha = (eb_n0 > 0.0f) ? ((double)eb_n0 / (n_pos + (double)eb_n0)) : 0.0;
    const double n_diag = 0.25 * (double)eb_n0;
    const double beta  = (n_diag > 0.0) ? (n_diag / (n_pos + n_diag)) : 0.0;

    // Optional PSD congruence winsorization: s[k] = min(1, sqrt(diag_cap / d_shrunk[k]))
    std::vector<double> s_win((size_t)K, 1.0);
    if (diag_cap > 0.0f) {
        for (int k = 0; k < K; ++k) {
            double dk = (double)H_in[(size_t)k * K + k] * scale;
            if (!std::isfinite(dk) || dk < 0.0) dk = 0.0;
            double ds = (1.0 - beta) * dk + beta;
            if (ds > (double)diag_cap) {
                s_win[k] = sqrt((double)diag_cap / ds);
            }
        }
    }

    // H_eff = S * ((1 - alpha) * H_norm + (alpha - beta) * diag(H_norm) + beta * I) * S
    // Guaranteed PSD because 0 <= beta <= alpha <= 1 and S H S^T preserves PSD!
    for (int r = 0; r < K; ++r) {
        double dr = (double)H_in[(size_t)r * K + r] * scale;
        if (!std::isfinite(dr) || dr < 0.0) dr = 0.0;
        double d_eff = ((1.0 - beta) * dr + beta) * s_win[r] * s_win[r];
        H_out[(size_t)r * K + r] = (float)d_eff;
        for (int c = 0; c < r; ++c) {
            double v = 0.5 * ((double)H_in[(size_t)r * K + c] + (double)H_in[(size_t)c * K + r]) * scale;
            if (!std::isfinite(v)) v = 0.0;
            float sv = (float)((1.0 - alpha) * v * s_win[r] * s_win[c]);
            H_out[(size_t)r * K + c] = sv;
            H_out[(size_t)c * K + r] = sv;
        }
    }
}

static bool handle_nvfp4_gptq_adapt(
    QuantWorkspace& ws, int out_fd,
    const std::string& src_path, uint64_t src_off,
    int E, int N, int K,
    uint64_t dst_q_off, uint64_t dst_sf_off, uint64_t dst_g_off,
    int mode,
    const std::string& h_full_path, uint64_t h_full_off,
    float base_damp, float g_headroom, int cd_passes,
    float max_err_cap, float max_snr_drop,
    QuantStatsHost& st, float& chosen_damp, std::string& err_msg)
{
    if (E != 1) { err_msg = "NVFP4_GPTQ_ADAPT requires E == 1 (dense 2D)"; return false; }
    int src_fd = ws.open_src(src_path);
    if (src_fd < 0) { err_msg = "failed to open src: " + src_path; return false; }
    int h_fd = ws.open_h(h_full_path);
    if (h_fd < 0) { err_msg = "failed to open h_full: " + h_full_path; return false; }

    const int Np = (int)q4gb10_align_up((uint64_t)N, 128u);
    const int Kp = (int)q4gb10_align_up((uint64_t)K, 64u);
    const int J = Kp / 16;
    const size_t bf16_bytes = (size_t)N * (size_t)K * 2;
    const size_t q_bytes = (size_t)Np * (size_t)(Kp / 2);
    const size_t sf_bytes = (size_t)Np * (size_t)J;

    ws.h_in.resize(bf16_bytes);
    ws.h_Q.resize(q_bytes);
    ws.h_sf.resize(sf_bytes);
    if (!pread_exact(src_fd, ws.h_in.data(), bf16_bytes, src_off)) {
        err_msg = "pread BF16 failed in gptq_adapt"; return false;
    }
    std::vector<float> H_raw((size_t)K * K);
    if (!pread_exact(h_fd, H_raw.data(), H_raw.size() * sizeof(float), h_full_off)) {
        err_msg = "pread H_full failed in gptq_adapt"; return false;
    }

    // 1. Measure unweighted MSE baseline (for adaptive SNR-drop & MaxErr safety cap)
    std::vector<float> unw_g;
    QuantStatsDev unw_st{};
    bool had_nf = false;
    if (!quantize_nvfp4_chunk_on_gpu(
            ws, reinterpret_cast<const uint16_t*>(ws.h_in.data()),
            1, N, K, Np, Kp, N, 0, mode, nullptr, nullptr,
            unw_g, ws.h_Q.data(), ws.h_sf.data(), unw_st, had_nf)) {
        err_msg = had_nf ? "non-finite BF16 in gptq_adapt" : "baseline quant failed";
        return false;
    }
    double unw_snr = 10.0 * log10(fmax(unw_st.sum_w2, 1e-30) / fmax(unw_st.sum_err2, 1e-30));
    double unw_clip_pct = 100.0 * (double)unw_st.clipped_count / (double)((uint64_t)N * K);
    float eff_err_cap = fmaxf(max_err_cap, 1.45f * unw_st.max_abs_err);

    // 2. Step damp upward until safety invariants hold (or final fallback)
    float damp = base_damp;
    chosen_damp = damp;
    std::vector<float> cg;
    QuantStatsDev best_dst{};
    for (int attempt = 0; attempt < 7; ++attempt) {
        std::vector<int> perm_b, perm_col;
        std::vector<uint8_t> orig_lane;
        std::vector<float> U_f32;
        if (!compute_gptq_U_on_gpu(ws, H_raw, K, damp, perm_b, orig_lane, perm_col, U_f32)) {
            damp = fmaxf(damp * 2.0f, 0.05f);
            continue;
        }
        QuantStatsDev dst{};
        if (!quantize_nvfp4_gptq_chunk_on_gpu(
                ws, reinterpret_cast<const uint16_t*>(ws.h_in.data()),
                1, N, K, Np, Kp, N, 0, mode, g_headroom,
                perm_b, orig_lane, perm_col, U_f32, true,
                cg, ws.h_Q.data(), ws.h_sf.data(), dst, had_nf)) {
            err_msg = "GPU gptq failed in adapt"; return false;
        }
        if (cd_passes > 0) {
            std::vector<float> H_reg;
            std::vector<int> blk_order;
            build_normalized_H_reg_host(H_raw, K, damp, H_reg, blk_order);
            ws.ensure_d_H_f32((size_t)K * K);
            CHECK_CUDA(cudaMemcpy(ws.d_H_f32, H_reg.data(), (size_t)K * K * sizeof(float), cudaMemcpyHostToDevice));
            cd_refine_resident_on_gpu(ws, 1, N, K, Np, Kp, N, 0, mode, cd_passes, blk_order, dst);
            CHECK_CUDA(cudaMemcpy(ws.h_Q.data(), ws.d_Q, q_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ws.h_sf.data(), ws.d_sf, sf_bytes, cudaMemcpyDeviceToHost));
        }

        double cand_snr = 10.0 * log10(fmax(dst.sum_w2, 1e-30) / fmax(dst.sum_err2, 1e-30));
        double snr_drop = unw_snr - cand_snr;
        double clip_pct = 100.0 * (double)dst.clipped_count / (double)((uint64_t)N * K);
        chosen_damp = damp;
        best_dst = dst;

        bool err_ok  = (max_err_cap <= 0.0f) || (dst.max_abs_err <= eff_err_cap);
        bool snr_ok  = (max_snr_drop <= 0.0f) || (snr_drop <= (double)max_snr_drop);
        bool clip_ok = (clip_pct <= fmax(6.0, 1.5 * unw_clip_pct));
        if (err_ok && snr_ok && clip_ok) {
            break;
        }
        damp = fmaxf(damp * 2.0f, 0.02f);
    }

    if (!pwrite_exact(out_fd, ws.h_Q.data(), q_bytes, dst_q_off) ||
        !pwrite_exact(out_fd, ws.h_sf.data(), sf_bytes, dst_sf_off) ||
        !pwrite_exact(out_fd, cg.data(), sizeof(float), dst_g_off)) {
        err_msg = "pwrite failed in gptq_adapt"; return false;
    }
    st = QuantStatsHost{};
    st.n_elems = (uint64_t)N * (uint64_t)K;
    st.sum_w2 = best_dst.sum_w2;
    st.sum_err2 = best_dst.sum_err2;
    st.sum_herr2 = best_dst.sum_herr2;
    st.max_abs_err = best_dst.max_abs_err;
    st.zero_count = best_dst.zero_count;
    st.max_code_count = best_dst.max_code_count;
    st.clipped_count = best_dst.clipped_count;
    st.g_min = cg[0];
    st.g_max = cg[0];
    uint32_t crc = crc32_update(0, ws.h_Q.data(), q_bytes);
    crc = crc32_update(crc, ws.h_sf.data(), sf_bytes);
    crc = crc32_update(crc, cg.data(), sizeof(float));
    st.crc32 = crc;
    return true;
}

static bool handle_nvfp4_gptq_eb(
    QuantWorkspace& ws, int out_fd,
    const std::string& src_path, uint64_t src_off,
    int E, int N, int K,
    uint64_t dst_q_off, uint64_t dst_sf_off, uint64_t dst_g_off,
    int mode,
    const std::string& h_full_path, uint64_t h_full_off, uint64_t neff_off,
    float eb_n0, float eb_min_n, float h_damp, float g_headroom, int cd_passes,
    float max_err_cap, float max_snr_drop, float diag_cap,
    QuantStatsHost& st, int& out_mse_fallbacks, std::string& err_msg)
{
    int src_fd = ws.open_src(src_path);
    if (src_fd < 0) { err_msg = "failed to open src: " + src_path; return false; }
    int h_fd = ws.open_h(h_full_path);
    if (h_fd < 0) { err_msg = "failed to open h_full: " + h_full_path; return false; }

    std::vector<float> neff((size_t)E, 0.0f);
    if (!pread_exact(h_fd, neff.data(), (size_t)E * sizeof(float), neff_off)) {
        err_msg = "pread neff failed in gptq_eb"; return false;
    }

    const int Np = (int)q4gb10_align_up((uint64_t)N, 128u);
    const int Kp = (int)q4gb10_align_up((uint64_t)K, 64u);
    const int J = Kp / 16;
    const size_t bytes_per_e = (size_t)N * (size_t)K * 2;
    const size_t q_slice = (size_t)Np * (size_t)(Kp / 2);
    const size_t sf_slice = (size_t)Np * (size_t)J;

    ws.h_in.resize(bytes_per_e);
    ws.h_Q.resize(q_slice);
    std::vector<uint8_t> h_sf_all((size_t)E * sf_slice);
    std::vector<float> h_g_all((size_t)E);
    std::vector<float> H_raw((size_t)K * K), H_shrunk((size_t)K * K);

    st = QuantStatsHost{};
    st.n_elems = (uint64_t)E * (uint64_t)N * (uint64_t)K;
    out_mse_fallbacks = 0;
    uint32_t crc_q = 0;

    for (int e = 0; e < E; ++e) {
        if (!pread_exact(src_fd, ws.h_in.data(), bytes_per_e, src_off + (uint64_t)e * bytes_per_e)) {
            err_msg = "pread BF16 failed in gptq_eb"; return false;
        }
        std::vector<float> cg;
        QuantStatsDev dst{};
        bool had_nf = false;

        if (neff[e] < eb_min_n) {
            // Safe unweighted MSE fallback for ultra-rare/dead experts
            out_mse_fallbacks++;
            if (!quantize_nvfp4_chunk_on_gpu(
                    ws, reinterpret_cast<const uint16_t*>(ws.h_in.data()),
                    1, N, K, Np, Kp, N, 0, mode, nullptr, nullptr,
                    cg, ws.h_Q.data(), h_sf_all.data() + (size_t)e * sf_slice,
                    dst, had_nf)) {
                err_msg = had_nf ? "non-finite BF16 in gptq_eb fallback" : "GPU quant fallback failed";
                return false;
            }
        } else {
            if (!pread_exact(h_fd, H_raw.data(), H_raw.size() * sizeof(float),
                             h_full_off + (uint64_t)e * (uint64_t)K * K * sizeof(float))) {
                err_msg = "pread per-expert H_full failed in gptq_eb"; return false;
            }
            apply_eb_shrinkage_down_host(H_raw, K, neff[e], eb_n0, diag_cap, H_shrunk);

            // Optional safety bound against unweighted MSE baseline
            double unw_snr = 0.0;
            float eff_err_cap = max_err_cap;
            if (max_err_cap > 0.0f || max_snr_drop > 0.0f) {
                std::vector<float> unw_g;
                QuantStatsDev unw_st{};
                if (!quantize_nvfp4_chunk_on_gpu(
                        ws, reinterpret_cast<const uint16_t*>(ws.h_in.data()),
                        1, N, K, Np, Kp, N, 0, mode, nullptr, nullptr,
                        unw_g, ws.h_Q.data(), h_sf_all.data() + (size_t)e * sf_slice,
                        unw_st, had_nf)) {
                    err_msg = "baseline quant failed in gptq_eb"; return false;
                }
                unw_snr = 10.0 * log10(fmax(unw_st.sum_w2, 1e-30) / fmax(unw_st.sum_err2, 1e-30));
                eff_err_cap = fmaxf(max_err_cap, 1.50f * unw_st.max_abs_err);
            }

            float damp = h_damp;
            int max_tries = (max_err_cap > 0.0f || max_snr_drop > 0.0f) ? 4 : 1;
            for (int attempt = 0; attempt < max_tries; ++attempt) {
                std::vector<int> perm_b, perm_col;
                std::vector<uint8_t> orig_lane;
                std::vector<float> U_f32;
                if (!compute_gptq_U_on_gpu(ws, H_shrunk, K, damp, perm_b, orig_lane, perm_col, U_f32)) {
                    damp = fmaxf(damp * 2.5f, 0.25f);
                    continue;
                }
                if (!quantize_nvfp4_gptq_chunk_on_gpu(
                        ws, reinterpret_cast<const uint16_t*>(ws.h_in.data()),
                        1, N, K, Np, Kp, N, 0, mode, g_headroom,
                        perm_b, orig_lane, perm_col, U_f32, true,
                        cg, ws.h_Q.data(), h_sf_all.data() + (size_t)e * sf_slice,
                        dst, had_nf)) {
                    err_msg = had_nf ? "non-finite BF16 in gptq_eb" : "GPU gptq_eb failed";
                    return false;
                }
                if (cd_passes > 0) {
                    std::vector<float> H_reg;
                    std::vector<int> blk_order;
                    build_normalized_H_reg_host(H_shrunk, K, damp, H_reg, blk_order);
                    ws.ensure_d_H_f32((size_t)K * K);
                    CHECK_CUDA(cudaMemcpy(ws.d_H_f32, H_reg.data(), (size_t)K * K * sizeof(float), cudaMemcpyHostToDevice));
                    cd_refine_resident_on_gpu(ws, 1, N, K, Np, Kp, N, 0, mode, cd_passes, blk_order, dst);
                    CHECK_CUDA(cudaMemcpy(ws.h_Q.data(), ws.d_Q, q_slice, cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(h_sf_all.data() + (size_t)e * sf_slice, ws.d_sf, sf_slice, cudaMemcpyDeviceToHost));
                }
                if (max_tries == 1) break;
                double cand_snr = 10.0 * log10(fmax(dst.sum_w2, 1e-30) / fmax(dst.sum_err2, 1e-30));
                bool err_ok = (max_err_cap <= 0.0f) || (dst.max_abs_err <= eff_err_cap);
                bool snr_ok = (max_snr_drop <= 0.0f) || ((unw_snr - cand_snr) <= (double)max_snr_drop);
                if (err_ok && snr_ok) break;
                damp *= 2.5f;
            }
        }

        h_g_all[e] = cg[0];
        if (!pwrite_exact(out_fd, ws.h_Q.data(), q_slice, dst_q_off + (uint64_t)e * q_slice)) {
            err_msg = "pwrite Q failed in gptq_eb"; return false;
        }
        crc_q = crc32_update(crc_q, ws.h_Q.data(), q_slice);
        st.sum_w2 += dst.sum_w2;
        st.sum_err2 += dst.sum_err2;
        st.sum_herr2 += dst.sum_herr2;
        if (dst.max_abs_err > st.max_abs_err) st.max_abs_err = dst.max_abs_err;
        st.zero_count += dst.zero_count;
        st.max_code_count += dst.max_code_count;
        st.clipped_count += dst.clipped_count;
    }

    if (!pwrite_exact(out_fd, h_sf_all.data(), h_sf_all.size(), dst_sf_off) ||
        !pwrite_exact(out_fd, h_g_all.data(), h_g_all.size() * sizeof(float), dst_g_off)) {
        err_msg = "pwrite sf/g failed in gptq_eb"; return false;
    }
    uint32_t crc = crc32_update(crc_q, h_sf_all.data(), h_sf_all.size());
    crc = crc32_update(crc, h_g_all.data(), h_g_all.size() * sizeof(float));
    st.crc32 = crc;
    st.g_min = *std::min_element(h_g_all.begin(), h_g_all.end());
    st.g_max = *std::max_element(h_g_all.begin(), h_g_all.end());
    return true;
}

static bool handle_nvfp4_split_cd_eb(
    QuantWorkspace& ws, int out_fd,
    const std::string& src_path, uint64_t src_off,
    int E, int N_half, int K,
    uint64_t gate_q_off, uint64_t gate_sf_off, uint64_t gate_g_off,
    uint64_t up_q_off,   uint64_t up_sf_off,   uint64_t up_g_off,
    int mode,
    const std::string& h_full_path,
    uint64_t h_layer_off, uint64_t mu_layer_off,
    uint64_t gu_diag_off, uint64_t gu_mean_off, uint64_t neff_off,
    float eb_n0, float eb_min_n, float h_damp, float g_headroom, int cd_passes,
    float corr_weight, float diag_cap,
    QuantStatsHost& st_gate, QuantStatsHost& st_up, int& out_mse_fallbacks, std::string& err_msg)
{
    int src_fd = ws.open_src(src_path);
    if (src_fd < 0) { err_msg = "failed to open src: " + src_path; return false; }
    int h_fd = ws.open_h(h_full_path);
    if (h_fd < 0) { err_msg = "failed to open h_full: " + h_full_path; return false; }

    std::vector<float> H_layer((size_t)K * K);
    std::vector<float> mu_layer((size_t)K);
    std::vector<float> gu_diag((size_t)E * K);
    std::vector<float> gu_mean((size_t)E * K);
    std::vector<float> neff((size_t)E);

    if (!pread_exact(h_fd, H_layer.data(), H_layer.size() * sizeof(float), h_layer_off) ||
        !pread_exact(h_fd, mu_layer.data(), mu_layer.size() * sizeof(float), mu_layer_off) ||
        !pread_exact(h_fd, gu_diag.data(), gu_diag.size() * sizeof(float), gu_diag_off) ||
        !pread_exact(h_fd, gu_mean.data(), gu_mean.size() * sizeof(float), gu_mean_off) ||
        !pread_exact(h_fd, neff.data(), neff.size() * sizeof(float), neff_off)) {
        err_msg = "pread EB metadata failed in split_cd_eb"; return false;
    }

    // Build layer-global centered correlation matrix C_layer [K, K] (guaranteed symmetric PSD, unit diag)
    std::vector<double> var_layer((size_t)K);
    std::vector<double> inv_std_layer((size_t)K);
    for (int k = 0; k < K; ++k) {
        double v = (double)H_layer[(size_t)k * K + k] - (double)mu_layer[k] * (double)mu_layer[k];
        if (!std::isfinite(v) || v < 1e-12) v = 1e-12;
        var_layer[k] = v;
        inv_std_layer[k] = 1.0 / sqrt(v);
    }
    std::vector<float> C_layer((size_t)K * K);
    for (int r = 0; r < K; ++r) {
        C_layer[(size_t)r * K + r] = 1.0f;
        for (int c = 0; c < r; ++c) {
            double cov = 0.5 * ((double)H_layer[(size_t)r * K + c] + (double)H_layer[(size_t)c * K + r])
                         - (double)mu_layer[r] * (double)mu_layer[c];
            double corr = cov * inv_std_layer[r] * inv_std_layer[c];
            if (!std::isfinite(corr)) corr = 0.0;
            if (corr > 1.0) corr = 1.0;
            if (corr < -1.0) corr = -1.0;
            C_layer[(size_t)r * K + c] = (float)corr;
            C_layer[(size_t)c * K + r] = (float)corr;
        }
    }
    ws.ensure_d_C_layer((size_t)K * K);
    ws.ensure_d_H_f32((size_t)K * K);
    ws.ensure_d_vecs((size_t)K);
    CHECK_CUDA(cudaMemcpy(ws.d_C_layer, C_layer.data(), (size_t)K * K * sizeof(float), cudaMemcpyHostToDevice));

    const int Np = (int)q4gb10_align_up((uint64_t)N_half, 128u);
    const int Kp = (int)q4gb10_align_up((uint64_t)K, 64u);
    const int J = Kp / 16;
    const size_t src_bytes_per_e = (size_t)(2 * N_half) * (size_t)K * 2;
    const size_t q_slice = (size_t)Np * (size_t)(Kp / 2);
    const size_t sf_slice = (size_t)Np * (size_t)J;

    ws.h_in.resize(src_bytes_per_e);
    ws.h_Q.resize(2 * q_slice);
    std::vector<uint8_t> h_sf_gate((size_t)E * sf_slice);
    std::vector<uint8_t> h_sf_up((size_t)E * sf_slice);
    std::vector<float> h_g_gate((size_t)E);
    std::vector<float> h_g_up((size_t)E);

    st_gate = QuantStatsHost{};
    st_up   = QuantStatsHost{};
    st_gate.n_elems = (uint64_t)E * (uint64_t)N_half * (uint64_t)K;
    st_up.n_elems   = (uint64_t)E * (uint64_t)N_half * (uint64_t)K;
    out_mse_fallbacks = 0;

    uint32_t crc_q_gate = 0, crc_q_up = 0;
    std::vector<float> h_sigma_e((size_t)K), h_mu_e((size_t)K);
    std::vector<int> blk_order(J);
    std::vector<std::pair<double, int>> blk_scores(J);

    ws.ensure_d_bf16(src_bytes_per_e);
    ws.ensure_d_Q(2 * q_slice);
    ws.ensure_d_sf(2 * sf_slice);
    ws.ensure_d_g(2);

    const int h_grid = (int)std::min((uint64_t)4096, ((uint64_t)K * K + 255) / 256);

    for (int e = 0; e < E; ++e) {
        if (!pread_exact(src_fd, ws.h_in.data(), src_bytes_per_e, src_off + (uint64_t)e * src_bytes_per_e)) {
            err_msg = "pread split BF16 failed in split_cd_eb"; return false;
        }
        CHECK_CUDA(cudaMemcpy(ws.d_bf16, ws.h_in.data(), src_bytes_per_e, cudaMemcpyHostToDevice));

        // 1. Compute gate & up amax -> g[0] = g_gate, g[1] = g_up (treat [2, N_half, K] cleanly!)
        CHECK_CUDA(cudaMemset(ws.d_stats, 0, sizeof(QuantStatsDev)));
        CHECK_CUDA(cudaMemset(ws.d_g, 0, 2 * sizeof(float)));
        if (Np != N_half || Kp != K) {
            CHECK_CUDA(cudaMemset(ws.d_Q, 0, 2 * q_slice));
            CHECK_CUDA(cudaMemset(ws.d_sf, 0, 2 * sf_slice));
        }
        int grid_x = std::min(1024, std::max(1, (int)(((uint64_t)N_half * K / 8 + 255) / 256)));
        bf16_amax_kernel<<<dim3(grid_x, 2), 256>>>(
            ws.d_bf16, ws.d_g, &ws.d_stats->nonfinite_count,
            2, N_half, K, N_half, 0);
        CHECK_CUDA(cudaDeviceSynchronize());

        QuantStatsDev tmp_st{};
        CHECK_CUDA(cudaMemcpy(&tmp_st, ws.d_stats, sizeof(QuantStatsDev), cudaMemcpyDeviceToHost));
        if (tmp_st.nonfinite_count > 0) {
            err_msg = "non-finite BF16 in split_cd_eb"; return false;
        }
        float amax2[2], g2[2];
        CHECK_CUDA(cudaMemcpy(amax2, ws.d_g, 2 * sizeof(float), cudaMemcpyDeviceToHost));
        bool do_cd = (cd_passes > 0) && (neff[e] >= eb_min_n);
        float hr = do_cd ? g_headroom : 1.0f;
        for (int h = 0; h < 2; ++h) {
            if (!std::isfinite(amax2[h])) { err_msg = "non-finite amax in split_cd_eb"; return false; }
            g2[h] = (amax2[h] == 0.0f) ? 1.0f : fmaxf((hr * amax2[h]) / (6.0f * 448.0f), 1e-30f);
        }
        CHECK_CUDA(cudaMemcpy(ws.d_g, g2, 2 * sizeof(float), cudaMemcpyHostToDevice));

        // 2. Initialize BOTH gate & up simultaneously with MSE-optimal NVFP4 (E_chunk=2, N=N_half, K)
        const uint64_t total_blocks = (uint64_t)2 * (uint64_t)N_half * (uint64_t)(K / 16);
        nvfp4_quant_kernel<<<(int)((total_blocks + 255) / 256), 256>>>(
            ws.d_bf16, ws.d_g, nullptr, ws.d_Q, ws.d_sf, ws.d_stats,
            2, N_half, K, Np, Kp, N_half, 0, mode);

        if (do_cd) {
            // 3. Build shrunk per-expert H_eff_e [K, K] on GPU (guaranteed PSD)
            const double n_pos = (double)fmaxf(neff[e], 0.0f);
            const double alpha = (eb_n0 > 0.0f) ? ((double)eb_n0 / (n_pos + (double)eb_n0)) : 0.0;
            const float* d_e = gu_diag.data() + (size_t)e * K;
            const float* m_e = gu_mean.data() + (size_t)e * K;

            double diag_sum = 0.0;
            for (int k = 0; k < K; ++k) {
                double raw_m = (double)m_e[k];
                double raw_d = (double)d_e[k];
                double raw_v = raw_d - raw_m * raw_m;
                if (!std::isfinite(raw_v) || raw_v < 0.0) raw_v = 0.0;
                double s_v = (1.0 - alpha) * raw_v + alpha * var_layer[k];
                double s_m = (1.0 - alpha) * raw_m + alpha * (double)mu_layer[k];
                h_sigma_e[k] = (float)sqrt(fmax(s_v, 1e-12));
                h_mu_e[k] = (float)s_m;
                diag_sum += s_v + s_m * s_m;
            }
            double inv_mean = (diag_sum > 1e-30) ? ((double)K / diag_sum) : 1.0;
            double sqrt_inv_mean = sqrt(inv_mean);
            // Pre-scale sigma_e & mu_e by sqrt(inv_mean) * s_win[k] (PSD congruence winsorization!)
            double post_diag_sum = 0.0;
            for (int k = 0; k < K; ++k) {
                double d_norm = ((double)h_sigma_e[k] * h_sigma_e[k] + (double)h_mu_e[k] * h_mu_e[k]) * inv_mean;
                double sw = (diag_cap > 0.0f && d_norm > (double)diag_cap) ? sqrt((double)diag_cap / d_norm) : 1.0;
                double fscale = sqrt_inv_mean * sw;
                h_sigma_e[k] = (float)((double)h_sigma_e[k] * fscale);
                h_mu_e[k]    = (float)((double)h_mu_e[k] * fscale);
                post_diag_sum += (double)h_sigma_e[k] * h_sigma_e[k] + (double)h_mu_e[k] * h_mu_e[k];
            }
            // Re-normalize to mean(diag) == 1.0 after winsorization so damp has consistent scale
            if (diag_cap > 0.0f && post_diag_sum > 1e-30) {
                float renorm = (float)sqrt((double)K / post_diag_sum);
                for (int k = 0; k < K; ++k) { h_sigma_e[k] *= renorm; h_mu_e[k] *= renorm; }
            }
            for (int b = 0; b < J; ++b) {
                double s = 0.0;
                for (int i = 0; i < 16; ++i) {
                    int k = b * 16 + i;
                    s += (double)h_sigma_e[k] * h_sigma_e[k] + (double)h_mu_e[k] * h_mu_e[k] + h_damp;
                }
                blk_scores[b] = {s, b};
            }
            std::stable_sort(blk_scores.begin(), blk_scores.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });
            for (int nb = 0; nb < J; ++nb) blk_order[nb] = blk_scores[nb].second;

            CHECK_CUDA(cudaMemcpy(ws.d_vec_a, h_sigma_e.data(), (size_t)K * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(ws.d_vec_b, h_mu_e.data(), (size_t)K * sizeof(float), cudaMemcpyHostToDevice));
            build_gu_expert_H_kernel<<<h_grid, 256>>>(
                ws.d_C_layer, ws.d_vec_a, ws.d_vec_b, ws.d_H_f32, K, corr_weight, h_damp);

            QuantStatsDev combined_st{};
            cd_refine_resident_on_gpu(ws, 2, N_half, K, Np, Kp, N_half, 0, mode, cd_passes, blk_order, combined_st);
        } else {
            out_mse_fallbacks++;
            CHECK_CUDA(cudaDeviceSynchronize());
        }

        // Recompute exact separate gate & up stats on GPU (tiny cost)
        QuantStatsDev st_g_dev{}, st_u_dev{};
        const uint64_t half_blocks = (uint64_t)N_half * (uint64_t)(K / 16);
        ws.ensure_d_Q_f32((size_t)2 * N_half * K);
        dequant_nvfp4_to_f32_kernel<<<(int)((total_blocks + 255) / 256), 256>>>(
            ws.d_Q, ws.d_sf, ws.d_g, ws.d_Q_f32, 2, N_half, K, Np, Kp);
        CHECK_CUDA(cudaMemset(ws.d_stats, 0, sizeof(QuantStatsDev)));
        nvfp4_recompute_stats_kernel<<<(int)((half_blocks + 255) / 256), 256>>>(
            ws.d_bf16, ws.d_Q_f32, ws.d_Q, ws.d_sf, ws.d_g, ws.d_stats,
            1, N_half, K, Np, Kp, 2 * N_half, 0);
        CHECK_CUDA(cudaMemcpy(&st_g_dev, ws.d_stats, sizeof(QuantStatsDev), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemset(ws.d_stats, 0, sizeof(QuantStatsDev)));
        nvfp4_recompute_stats_kernel<<<(int)((half_blocks + 255) / 256), 256>>>(
            ws.d_bf16, ws.d_Q_f32 + (size_t)N_half * K, ws.d_Q + q_slice, ws.d_sf + sf_slice, ws.d_g + 1, ws.d_stats,
            1, N_half, K, Np, Kp, 2 * N_half, N_half);
        CHECK_CUDA(cudaMemcpy(&st_u_dev, ws.d_stats, sizeof(QuantStatsDev), cudaMemcpyDeviceToHost));

        CHECK_CUDA(cudaMemcpy(ws.h_Q.data(), ws.d_Q, 2 * q_slice, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_sf_gate.data() + (size_t)e * sf_slice, ws.d_sf, sf_slice, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_sf_up.data() + (size_t)e * sf_slice, ws.d_sf + sf_slice, sf_slice, cudaMemcpyDeviceToHost));

        h_g_gate[e] = g2[0];
        h_g_up[e]   = g2[1];
        if (!pwrite_exact(out_fd, ws.h_Q.data(), q_slice, gate_q_off + (uint64_t)e * q_slice) ||
            !pwrite_exact(out_fd, ws.h_Q.data() + q_slice, q_slice, up_q_off + (uint64_t)e * q_slice)) {
            err_msg = "pwrite Q failed in split_cd_eb"; return false;
        }
        crc_q_gate = crc32_update(crc_q_gate, ws.h_Q.data(), q_slice);
        crc_q_up   = crc32_update(crc_q_up, ws.h_Q.data() + q_slice, q_slice);

        st_gate.sum_w2 += st_g_dev.sum_w2; st_gate.sum_err2 += st_g_dev.sum_err2;
        if (st_g_dev.max_abs_err > st_gate.max_abs_err) st_gate.max_abs_err = st_g_dev.max_abs_err;
        st_gate.zero_count += st_g_dev.zero_count; st_gate.max_code_count += st_g_dev.max_code_count;
        st_gate.clipped_count += st_g_dev.clipped_count;

        st_up.sum_w2 += st_u_dev.sum_w2; st_up.sum_err2 += st_u_dev.sum_err2;
        if (st_u_dev.max_abs_err > st_up.max_abs_err) st_up.max_abs_err = st_u_dev.max_abs_err;
        st_up.zero_count += st_u_dev.zero_count; st_up.max_code_count += st_u_dev.max_code_count;
        st_up.clipped_count += st_u_dev.clipped_count;
    }

    if (!pwrite_exact(out_fd, h_sf_gate.data(), h_sf_gate.size(), gate_sf_off) ||
        !pwrite_exact(out_fd, h_g_gate.data(), h_g_gate.size() * sizeof(float), gate_g_off) ||
        !pwrite_exact(out_fd, h_sf_up.data(), h_sf_up.size(), up_sf_off) ||
        !pwrite_exact(out_fd, h_g_up.data(), h_g_up.size() * sizeof(float), up_g_off)) {
        err_msg = "pwrite split_cd_eb sf/g failed"; return false;
    }

    uint32_t cg_crc = crc32_update(crc_q_gate, h_sf_gate.data(), h_sf_gate.size());
    st_gate.crc32 = crc32_update(cg_crc, h_g_gate.data(), h_g_gate.size() * sizeof(float));
    st_gate.g_min = *std::min_element(h_g_gate.begin(), h_g_gate.end());
    st_gate.g_max = *std::max_element(h_g_gate.begin(), h_g_gate.end());

    uint32_t cu_crc = crc32_update(crc_q_up, h_sf_up.data(), h_sf_up.size());
    st_up.crc32 = crc32_update(cu_crc, h_g_up.data(), h_g_up.size() * sizeof(float));
    st_up.g_min = *std::min_element(h_g_up.begin(), h_g_up.end());
    st_up.g_max = *std::max_element(h_g_up.begin(), h_g_up.end());
    return true;
}

static bool handle_nvfp4(
    QuantWorkspace& ws, int out_fd,
    const std::string& src_path, uint64_t src_off,
    int E, int N, int K,
    uint64_t dst_q_off, uint64_t dst_sf_off, uint64_t dst_g_off,
    int mode,
    const std::string& h_path, uint64_t h_off, float h_damp, float h_power,
    QuantStatsHost& st, std::string& err_msg)
{
    int src_fd = ws.open_src(src_path);
    if (src_fd < 0) { err_msg = "failed to open src: " + src_path; return false; }

    std::vector<float> h_diag_all;
    const bool use_h = !h_path.empty() && h_path != "-";
    if (use_h) {
        int h_fd = ws.open_h(h_path);
        if (h_fd < 0) { err_msg = "failed to open h_diag: " + h_path; return false; }
        h_diag_all.resize((size_t)E * (size_t)K);
        if (!pread_exact(h_fd, h_diag_all.data(), h_diag_all.size() * sizeof(float), h_off)) {
            err_msg = "pread h_diag failed"; return false;
        }
        normalize_h_diag_host(h_diag_all, E, K, h_damp, h_power);
    }

    const int Np = (int)q4gb10_align_up((uint64_t)N, 128u);
    const int Kp = (int)q4gb10_align_up((uint64_t)K, 64u);
    const int J = Kp / 16;

    st = QuantStatsHost{};
    st.n_elems = (uint64_t)E * (uint64_t)N * (uint64_t)K;

    if (E > 1) {
        const size_t bytes_per_e = (size_t)N * (size_t)K * 2;
        int chunk_e = (int)std::max((size_t)1, std::min((size_t)E, ((size_t)128 << 20) / std::max((size_t)1, bytes_per_e)));
        const size_t q_slice = (size_t)Np * (size_t)(Kp / 2);
        const size_t sf_slice = (size_t)Np * (size_t)J;

        ws.h_in.resize((size_t)chunk_e * bytes_per_e);
        ws.h_Q.resize((size_t)chunk_e * q_slice);
        std::vector<uint8_t> h_sf_all((size_t)E * sf_slice);
        std::vector<float> h_g_all((size_t)E);

        uint32_t crc_q = 0;
        for (int e0 = 0; e0 < E; e0 += chunk_e) {
            int ec = std::min(chunk_e, E - e0);
            uint64_t r_off = src_off + (uint64_t)e0 * bytes_per_e;
            if (!pread_exact(src_fd, ws.h_in.data(), (size_t)ec * bytes_per_e, r_off)) {
                err_msg = "pread_exact failed"; return false;
            }
            std::vector<float> cg;
            QuantStatsDev dst{};
            bool had_nf = false;
            const float* h_ptr = use_h ? (h_diag_all.data() + (size_t)e0 * K) : nullptr;
            if (!quantize_nvfp4_chunk_on_gpu(
                    ws, reinterpret_cast<const uint16_t*>(ws.h_in.data()),
                    ec, N, K, Np, Kp, N, 0, mode, nullptr, h_ptr,
                    cg, ws.h_Q.data(), h_sf_all.data() + (size_t)e0 * sf_slice,
                    dst, had_nf)) {
                err_msg = had_nf ? "non-finite BF16 source value detected" : "GPU quant failed";
                return false;
            }
            for (int i = 0; i < ec; ++i) h_g_all[e0 + i] = cg[i];
            if (!pwrite_exact(out_fd, ws.h_Q.data(), (size_t)ec * q_slice, dst_q_off + (uint64_t)e0 * q_slice)) {
                err_msg = "pwrite Q failed"; return false;
            }
            crc_q = crc32_update(crc_q, ws.h_Q.data(), (size_t)ec * q_slice);
            st.sum_w2 += dst.sum_w2;
            st.sum_err2 += dst.sum_err2;
            st.sum_hw2 += dst.sum_hw2;
            st.sum_herr2 += dst.sum_herr2;
            if (dst.max_abs_err > st.max_abs_err) st.max_abs_err = dst.max_abs_err;
            st.zero_count += dst.zero_count;
            st.max_code_count += dst.max_code_count;
            st.clipped_count += dst.clipped_count;
        }
        if (!pwrite_exact(out_fd, h_sf_all.data(), h_sf_all.size(), dst_sf_off)) {
            err_msg = "pwrite sf failed"; return false;
        }
        if (!pwrite_exact(out_fd, h_g_all.data(), h_g_all.size() * sizeof(float), dst_g_off)) {
            err_msg = "pwrite g failed"; return false;
        }
        uint32_t crc = crc32_update(crc_q, h_sf_all.data(), h_sf_all.size());
        crc = crc32_update(crc, h_g_all.data(), h_g_all.size() * sizeof(float));
        st.crc32 = crc;
        st.g_min = *std::min_element(h_g_all.begin(), h_g_all.end());
        st.g_max = *std::max_element(h_g_all.begin(), h_g_all.end());
        return true;
    }

    const int chunk_rows = (int)q4gb10_align_up(
        std::max((uint64_t)128, ((uint64_t)64 << 20) / std::max((uint64_t)1, (uint64_t)K * 2)), 128u);

    if (N <= chunk_rows) {
        const size_t bf16_bytes = (size_t)N * K * 2;
        const size_t q_bytes = (size_t)Np * (Kp / 2);
        const size_t sf_bytes = (size_t)Np * J;
        ws.h_in.resize(bf16_bytes);
        ws.h_Q.resize(q_bytes);
        ws.h_sf.resize(sf_bytes);
        if (!pread_exact(src_fd, ws.h_in.data(), bf16_bytes, src_off)) {
            err_msg = "pread_exact failed"; return false;
        }
        std::vector<float> cg;
        QuantStatsDev dst{};
        bool had_nf = false;
        const float* h_ptr = use_h ? h_diag_all.data() : nullptr;
        if (!quantize_nvfp4_chunk_on_gpu(
                ws, reinterpret_cast<const uint16_t*>(ws.h_in.data()),
                1, N, K, Np, Kp, N, 0, mode, nullptr, h_ptr,
                cg, ws.h_Q.data(), ws.h_sf.data(), dst, had_nf)) {
            err_msg = had_nf ? "non-finite BF16 source value detected" : "GPU quant failed";
            return false;
        }
        if (!pwrite_exact(out_fd, ws.h_Q.data(), q_bytes, dst_q_off) ||
            !pwrite_exact(out_fd, ws.h_sf.data(), sf_bytes, dst_sf_off) ||
            !pwrite_exact(out_fd, cg.data(), sizeof(float), dst_g_off)) {
            err_msg = "pwrite failed"; return false;
        }
        uint32_t crc = crc32_update(0, ws.h_Q.data(), q_bytes);
        crc = crc32_update(crc, ws.h_sf.data(), sf_bytes);
        crc = crc32_update(crc, cg.data(), sizeof(float));
        st.crc32 = crc;
        st.sum_w2 = dst.sum_w2;
        st.sum_err2 = dst.sum_err2;
        st.sum_hw2 = dst.sum_hw2;
        st.sum_herr2 = dst.sum_herr2;
        st.max_abs_err = dst.max_abs_err;
        st.zero_count = dst.zero_count;
        st.max_code_count = dst.max_code_count;
        st.clipped_count = dst.clipped_count;
        st.g_min = cg[0];
        st.g_max = cg[0];
        return true;
    }

    // Large 2D matrix (e.g. lm_head in recipe A): 2-pass streaming by 128-aligned row chunks
    ws.h_in.resize((size_t)chunk_rows * K * 2);
    ws.ensure_d_bf16((size_t)chunk_rows * K * 2);
    ws.ensure_d_g(1);

    float global_amax = 0.0f;
    for (int r0 = 0; r0 < N; r0 += chunk_rows) {
        int rc = std::min(chunk_rows, N - r0);
        size_t bytes = (size_t)rc * K * 2;
        if (!pread_exact(src_fd, ws.h_in.data(), bytes, src_off + (uint64_t)r0 * K * 2)) {
            err_msg = "pread pass1 failed"; return false;
        }
        CHECK_CUDA(cudaMemcpy(ws.d_bf16, ws.h_in.data(), bytes, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(ws.d_g, 0, sizeof(float)));
        CHECK_CUDA(cudaMemset(ws.d_stats, 0, sizeof(QuantStatsDev)));
        int grid_x = std::min(1024, std::max(1, (int)(((uint64_t)rc * K / 8 + 255) / 256)));
        bf16_amax_kernel<<<dim3(grid_x, 1), 256>>>(ws.d_bf16, ws.d_g, &ws.d_stats->nonfinite_count,
                                                   1, rc, K, rc, 0);
        CHECK_CUDA(cudaDeviceSynchronize());
        QuantStatsDev tmp_st{};
        float ca = 0.0f;
        CHECK_CUDA(cudaMemcpy(&tmp_st, ws.d_stats, sizeof(QuantStatsDev), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&ca, ws.d_g, sizeof(float), cudaMemcpyDeviceToHost));
        if (tmp_st.nonfinite_count > 0 || !std::isfinite(ca)) {
            err_msg = "non-finite BF16 value in large 2D matrix"; return false;
        }
        if (ca > global_amax) global_amax = ca;
    }

    float g_val = (global_amax == 0.0f) ? 1.0f : fmaxf(global_amax / (6.0f * 448.0f), 1e-30f);
    std::vector<uint8_t> h_sf_all((size_t)Np * J, 0u);
    ws.h_Q.resize((size_t)chunk_rows * (Kp / 2));

    uint32_t crc_q = 0;
    const float* h_ptr = use_h ? h_diag_all.data() : nullptr;
    for (int r0 = 0; r0 < N; r0 += chunk_rows) {
        int rc = std::min(chunk_rows, N - r0);
        int rcp = (int)q4gb10_align_up((uint64_t)rc, 128u);
        size_t bytes = (size_t)rc * K * 2;
        if (!pread_exact(src_fd, ws.h_in.data(), bytes, src_off + (uint64_t)r0 * K * 2)) {
            err_msg = "pread pass2 failed"; return false;
        }
        std::vector<float> cg;
        QuantStatsDev dst{};
        bool had_nf = false;
        size_t sf_off_bytes = (size_t)r0 * J;
        if (!quantize_nvfp4_chunk_on_gpu(
                ws, reinterpret_cast<const uint16_t*>(ws.h_in.data()),
                1, rc, K, rcp, Kp, rc, 0, mode, &g_val, h_ptr,
                cg, ws.h_Q.data(), h_sf_all.data() + sf_off_bytes, dst, had_nf)) {
            err_msg = "GPU quant pass2 failed"; return false;
        }
        size_t q_chunk_bytes = (size_t)rcp * (Kp / 2);
        if (!pwrite_exact(out_fd, ws.h_Q.data(), q_chunk_bytes, dst_q_off + (uint64_t)r0 * (Kp / 2))) {
            err_msg = "pwrite Q pass2 failed"; return false;
        }
        crc_q = crc32_update(crc_q, ws.h_Q.data(), q_chunk_bytes);
        st.sum_w2 += dst.sum_w2;
        st.sum_err2 += dst.sum_err2;
        st.sum_hw2 += dst.sum_hw2;
        st.sum_herr2 += dst.sum_herr2;
        if (dst.max_abs_err > st.max_abs_err) st.max_abs_err = dst.max_abs_err;
        st.zero_count += dst.zero_count;
        st.max_code_count += dst.max_code_count;
        st.clipped_count += dst.clipped_count;
    }
    if (!pwrite_exact(out_fd, h_sf_all.data(), h_sf_all.size(), dst_sf_off) ||
        !pwrite_exact(out_fd, &g_val, sizeof(float), dst_g_off)) {
        err_msg = "pwrite sf/g pass2 failed"; return false;
    }
    uint32_t crc = crc32_update(crc_q, h_sf_all.data(), h_sf_all.size());
    crc = crc32_update(crc, &g_val, sizeof(float));
    st.crc32 = crc;
    st.g_min = g_val;
    st.g_max = g_val;
    return true;
}

static bool handle_nvfp4_split(
    QuantWorkspace& ws, int out_fd,
    const std::string& src_path, uint64_t src_off,
    int E, int N_half, int K,
    uint64_t gate_q_off, uint64_t gate_sf_off, uint64_t gate_g_off,
    uint64_t up_q_off,   uint64_t up_sf_off,   uint64_t up_g_off,
    int mode,
    const std::string& h_path, uint64_t h_off, float h_damp, float h_power,
    QuantStatsHost& st_gate, QuantStatsHost& st_up, std::string& err_msg)
{
    int src_fd = ws.open_src(src_path);
    if (src_fd < 0) { err_msg = "failed to open src: " + src_path; return false; }

    std::vector<float> h_diag_all;
    const bool use_h = !h_path.empty() && h_path != "-";
    if (use_h) {
        int h_fd = ws.open_h(h_path);
        if (h_fd < 0) { err_msg = "failed to open h_diag: " + h_path; return false; }
        h_diag_all.resize((size_t)E * (size_t)K);
        if (!pread_exact(h_fd, h_diag_all.data(), h_diag_all.size() * sizeof(float), h_off)) {
            err_msg = "pread h_diag split failed"; return false;
        }
        normalize_h_diag_host(h_diag_all, E, K, h_damp, h_power);
    }

    const int Np = (int)q4gb10_align_up((uint64_t)N_half, 128u);
    const int Kp = (int)q4gb10_align_up((uint64_t)K, 64u);
    const int J = Kp / 16;

    const size_t src_bytes_per_e = (size_t)(2 * N_half) * (size_t)K * 2;
    const size_t q_slice = (size_t)Np * (size_t)(Kp / 2);
    const size_t sf_slice = (size_t)Np * (size_t)J;

    int chunk_e = (int)std::max((size_t)1, std::min((size_t)E, ((size_t)128 << 20) / std::max((size_t)1, src_bytes_per_e)));

    ws.h_in.resize((size_t)chunk_e * src_bytes_per_e);
    ws.h_Q.resize((size_t)chunk_e * q_slice);

    std::vector<uint8_t> h_sf_gate((size_t)E * sf_slice);
    std::vector<uint8_t> h_sf_up((size_t)E * sf_slice);
    std::vector<float> h_g_gate((size_t)E);
    std::vector<float> h_g_up((size_t)E);

    st_gate = QuantStatsHost{};
    st_up   = QuantStatsHost{};
    st_gate.n_elems = (uint64_t)E * (uint64_t)N_half * (uint64_t)K;
    st_up.n_elems   = (uint64_t)E * (uint64_t)N_half * (uint64_t)K;

    uint32_t crc_q_gate = 0, crc_q_up = 0;

    for (int e0 = 0; e0 < E; e0 += chunk_e) {
        int ec = std::min(chunk_e, E - e0);
        uint64_t r_off = src_off + (uint64_t)e0 * src_bytes_per_e;
        if (!pread_exact(src_fd, ws.h_in.data(), (size_t)ec * src_bytes_per_e, r_off)) {
            err_msg = "pread_exact failed in split"; return false;
        }

        const size_t bf16_bytes = (size_t)ec * src_bytes_per_e;
        ws.ensure_d_bf16(bf16_bytes);
        ws.ensure_d_Q((size_t)ec * q_slice);
        ws.ensure_d_sf((size_t)ec * sf_slice);
        ws.ensure_d_g((size_t)ec);
        CHECK_CUDA(cudaMemcpy(ws.d_bf16, ws.h_in.data(), bf16_bytes, cudaMemcpyHostToDevice));

        const float* d_h_ptr = nullptr;
        if (use_h) {
            size_t h_cnt = (size_t)ec * (size_t)K;
            ws.ensure_d_h_diag(h_cnt);
            CHECK_CUDA(cudaMemcpy(ws.d_h_diag, h_diag_all.data() + (size_t)e0 * K, h_cnt * sizeof(float), cudaMemcpyHostToDevice));
            d_h_ptr = ws.d_h_diag;
        }

        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            int row_off = half_idx * N_half;
            CHECK_CUDA(cudaMemset(ws.d_stats, 0, sizeof(QuantStatsDev)));
            CHECK_CUDA(cudaMemset(ws.d_g, 0, (size_t)ec * sizeof(float)));
            if (Np != N_half || Kp != K) {
                CHECK_CUDA(cudaMemset(ws.d_Q, 0, (size_t)ec * q_slice));
                CHECK_CUDA(cudaMemset(ws.d_sf, 0, (size_t)ec * sf_slice));
            }
            int grid_x = std::min(1024, std::max(1, (int)(((uint64_t)N_half * K / 8 + 255) / 256)));
            bf16_amax_kernel<<<dim3(grid_x, ec), 256>>>(
                ws.d_bf16, ws.d_g, &ws.d_stats->nonfinite_count,
                ec, N_half, K, 2 * N_half, row_off);
            CHECK_CUDA(cudaDeviceSynchronize());

            QuantStatsDev tmp_st{};
            CHECK_CUDA(cudaMemcpy(&tmp_st, ws.d_stats, sizeof(QuantStatsDev), cudaMemcpyDeviceToHost));
            if (tmp_st.nonfinite_count > 0) {
                err_msg = "non-finite BF16 in gate_up_proj"; return false;
            }
            std::vector<float> h_amax(ec), cg(ec);
            CHECK_CUDA(cudaMemcpy(h_amax.data(), ws.d_g, (size_t)ec * sizeof(float), cudaMemcpyDeviceToHost));
            for (int i = 0; i < ec; ++i) {
                float a = h_amax[i];
                if (!std::isfinite(a)) { err_msg = "non-finite amax"; return false; }
                cg[i] = (a == 0.0f) ? 1.0f : fmaxf(a / (6.0f * 448.0f), 1e-30f);
            }
            CHECK_CUDA(cudaMemcpy(ws.d_g, cg.data(), (size_t)ec * sizeof(float), cudaMemcpyHostToDevice));

            const uint64_t total_blocks = (uint64_t)ec * (uint64_t)N_half * (uint64_t)(K / 16);
            int grid_blocks = (int)((total_blocks + 255) / 256);
            nvfp4_quant_kernel<<<grid_blocks, 256>>>(
                ws.d_bf16, ws.d_g, d_h_ptr, ws.d_Q, ws.d_sf, ws.d_stats,
                ec, N_half, K, Np, Kp, 2 * N_half, row_off, mode);
            CHECK_CUDA(cudaDeviceSynchronize());

            QuantStatsDev dst{};
            CHECK_CUDA(cudaMemcpy(ws.h_Q.data(), ws.d_Q, (size_t)ec * q_slice, cudaMemcpyDeviceToHost));
            uint8_t* sf_dst = (half_idx == 0 ? h_sf_gate.data() : h_sf_up.data()) + (size_t)e0 * sf_slice;
            CHECK_CUDA(cudaMemcpy(sf_dst, ws.d_sf, (size_t)ec * sf_slice, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(&dst, ws.d_stats, sizeof(QuantStatsDev), cudaMemcpyDeviceToHost));

            uint64_t q_off = (half_idx == 0 ? gate_q_off : up_q_off) + (uint64_t)e0 * q_slice;
            if (!pwrite_exact(out_fd, ws.h_Q.data(), (size_t)ec * q_slice, q_off)) {
                err_msg = "pwrite Q split failed"; return false;
            }

            if (half_idx == 0) {
                for (int i = 0; i < ec; ++i) h_g_gate[e0 + i] = cg[i];
                crc_q_gate = crc32_update(crc_q_gate, ws.h_Q.data(), (size_t)ec * q_slice);
                st_gate.sum_w2 += dst.sum_w2;
                st_gate.sum_err2 += dst.sum_err2;
                st_gate.sum_hw2 += dst.sum_hw2;
                st_gate.sum_herr2 += dst.sum_herr2;
                if (dst.max_abs_err > st_gate.max_abs_err) st_gate.max_abs_err = dst.max_abs_err;
                st_gate.zero_count += dst.zero_count;
                st_gate.max_code_count += dst.max_code_count;
                st_gate.clipped_count += dst.clipped_count;
            } else {
                for (int i = 0; i < ec; ++i) h_g_up[e0 + i] = cg[i];
                crc_q_up = crc32_update(crc_q_up, ws.h_Q.data(), (size_t)ec * q_slice);
                st_up.sum_w2 += dst.sum_w2;
                st_up.sum_err2 += dst.sum_err2;
                st_up.sum_hw2 += dst.sum_hw2;
                st_up.sum_herr2 += dst.sum_herr2;
                if (dst.max_abs_err > st_up.max_abs_err) st_up.max_abs_err = dst.max_abs_err;
                st_up.zero_count += dst.zero_count;
                st_up.max_code_count += dst.max_code_count;
                st_up.clipped_count += dst.clipped_count;
            }
        }
    }

    if (!pwrite_exact(out_fd, h_sf_gate.data(), h_sf_gate.size(), gate_sf_off) ||
        !pwrite_exact(out_fd, h_g_gate.data(), h_g_gate.size() * sizeof(float), gate_g_off) ||
        !pwrite_exact(out_fd, h_sf_up.data(), h_sf_up.size(), up_sf_off) ||
        !pwrite_exact(out_fd, h_g_up.data(), h_g_up.size() * sizeof(float), up_g_off)) {
        err_msg = "pwrite split sf/g failed"; return false;
    }

    uint32_t cg_crc = crc32_update(crc_q_gate, h_sf_gate.data(), h_sf_gate.size());
    st_gate.crc32 = crc32_update(cg_crc, h_g_gate.data(), h_g_gate.size() * sizeof(float));
    st_gate.g_min = *std::min_element(h_g_gate.begin(), h_g_gate.end());
    st_gate.g_max = *std::max_element(h_g_gate.begin(), h_g_gate.end());

    uint32_t cu_crc = crc32_update(crc_q_up, h_sf_up.data(), h_sf_up.size());
    st_up.crc32 = crc32_update(cu_crc, h_g_up.data(), h_g_up.size() * sizeof(float));
    st_up.g_min = *std::min_element(h_g_up.begin(), h_g_up.end());
    st_up.g_max = *std::max_element(h_g_up.begin(), h_g_up.end());
    return true;
}

static bool handle_nvfp4_gptq(
    QuantWorkspace& ws, int out_fd,
    const std::string& src_path, uint64_t src_off,
    int E, int N, int K,
    uint64_t dst_q_off, uint64_t dst_sf_off, uint64_t dst_g_off,
    int mode,
    const std::string& h_full_path, uint64_t h_full_off, int h_full_shared,
    float h_damp, float g_headroom,
    QuantStatsHost& st, std::string& err_msg)
{
    int src_fd = ws.open_src(src_path);
    if (src_fd < 0) { err_msg = "failed to open src: " + src_path; return false; }
    int h_fd = ws.open_h(h_full_path);
    if (h_fd < 0) { err_msg = "failed to open h_full: " + h_full_path; return false; }

    const int Np = (int)q4gb10_align_up((uint64_t)N, 128u);
    const int Kp = (int)q4gb10_align_up((uint64_t)K, 64u);
    const int J = Kp / 16;
    const size_t bytes_per_e = (size_t)N * (size_t)K * 2;
    const size_t q_slice = (size_t)Np * (size_t)(Kp / 2);
    const size_t sf_slice = (size_t)Np * (size_t)J;

    st = QuantStatsHost{};
    st.n_elems = (uint64_t)E * (uint64_t)N * (uint64_t)K;

    std::vector<uint8_t> h_sf_all((size_t)E * sf_slice);
    std::vector<float> h_g_all((size_t)E);
    uint32_t crc_q = 0;

    if (h_full_shared) {
        // Single [K, K] Hessian shared across all E slices (dense 2D E=1, or shared-H MoE)
        std::vector<float> H_raw((size_t)K * K);
        if (!pread_exact(h_fd, H_raw.data(), H_raw.size() * sizeof(float), h_full_off)) {
            err_msg = "pread shared H_full failed"; return false;
        }
        std::vector<int> perm_b, perm_col;
        std::vector<uint8_t> orig_lane;
        std::vector<float> U_f32;
        if (!compute_gptq_U_on_gpu(ws, H_raw, K, h_damp, perm_b, orig_lane, perm_col, U_f32)) {
            err_msg = "Cholesky failed for shared H_full"; return false;
        }

        // Keep FP32 working matrix d_W_f32 <= 256 MiB
        int chunk_e = (int)std::max((size_t)1, std::min((size_t)E, ((size_t)256 << 20) / std::max((size_t)1, (size_t)N * K * 4)));
        ws.h_in.resize((size_t)chunk_e * bytes_per_e);
        ws.h_Q.resize((size_t)chunk_e * q_slice);

        for (int e0 = 0; e0 < E; e0 += chunk_e) {
            int ec = std::min(chunk_e, E - e0);
            if (!pread_exact(src_fd, ws.h_in.data(), (size_t)ec * bytes_per_e, src_off + (uint64_t)e0 * bytes_per_e)) {
                err_msg = "pread BF16 failed in gptq"; return false;
            }
            std::vector<float> cg;
            QuantStatsDev dst{};
            bool had_nf = false;
            if (!quantize_nvfp4_gptq_chunk_on_gpu(
                    ws, reinterpret_cast<const uint16_t*>(ws.h_in.data()),
                    ec, N, K, Np, Kp, N, 0, mode, g_headroom,
                    perm_b, orig_lane, perm_col, U_f32, (e0 == 0),
                    cg, ws.h_Q.data(), h_sf_all.data() + (size_t)e0 * sf_slice,
                    dst, had_nf)) {
                err_msg = had_nf ? "non-finite BF16 in gptq" : "GPU gptq failed";
                return false;
            }
            for (int i = 0; i < ec; ++i) h_g_all[e0 + i] = cg[i];
            if (!pwrite_exact(out_fd, ws.h_Q.data(), (size_t)ec * q_slice, dst_q_off + (uint64_t)e0 * q_slice)) {
                err_msg = "pwrite Q failed in gptq"; return false;
            }
            crc_q = crc32_update(crc_q, ws.h_Q.data(), (size_t)ec * q_slice);
            st.sum_w2 += dst.sum_w2;
            st.sum_err2 += dst.sum_err2;
            st.sum_herr2 += dst.sum_herr2;
            if (dst.max_abs_err > st.max_abs_err) st.max_abs_err = dst.max_abs_err;
            st.zero_count += dst.zero_count;
            st.max_code_count += dst.max_code_count;
            st.clipped_count += dst.clipped_count;
        }
    } else {
        // Per-expert [E, K, K] Hessians (e.g., down_proj [256, 2048, 512])
        ws.h_in.resize(bytes_per_e);
        ws.h_Q.resize(q_slice);
        std::vector<float> H_raw((size_t)K * K);
        for (int e = 0; e < E; ++e) {
            if (!pread_exact(src_fd, ws.h_in.data(), bytes_per_e, src_off + (uint64_t)e * bytes_per_e)) {
                err_msg = "pread BF16 failed in per-expert gptq"; return false;
            }
            if (!pread_exact(h_fd, H_raw.data(), H_raw.size() * sizeof(float),
                             h_full_off + (uint64_t)e * (uint64_t)K * K * sizeof(float))) {
                err_msg = "pread per-expert H_full failed"; return false;
            }
            std::vector<int> perm_b, perm_col;
            std::vector<uint8_t> orig_lane;
            std::vector<float> U_f32;
            if (!compute_gptq_U_on_gpu(ws, H_raw, K, h_damp, perm_b, orig_lane, perm_col, U_f32)) {
                err_msg = "Cholesky failed in per-expert gptq"; return false;
            }
            std::vector<float> cg;
            QuantStatsDev dst{};
            bool had_nf = false;
            if (!quantize_nvfp4_gptq_chunk_on_gpu(
                    ws, reinterpret_cast<const uint16_t*>(ws.h_in.data()),
                    1, N, K, Np, Kp, N, 0, mode, g_headroom,
                    perm_b, orig_lane, perm_col, U_f32, true,
                    cg, ws.h_Q.data(), h_sf_all.data() + (size_t)e * sf_slice,
                    dst, had_nf)) {
                err_msg = had_nf ? "non-finite BF16 in per-expert gptq" : "GPU per-expert gptq failed";
                return false;
            }
            h_g_all[e] = cg[0];
            if (!pwrite_exact(out_fd, ws.h_Q.data(), q_slice, dst_q_off + (uint64_t)e * q_slice)) {
                err_msg = "pwrite Q failed in per-expert gptq"; return false;
            }
            crc_q = crc32_update(crc_q, ws.h_Q.data(), q_slice);
            st.sum_w2 += dst.sum_w2;
            st.sum_err2 += dst.sum_err2;
            st.sum_herr2 += dst.sum_herr2;
            if (dst.max_abs_err > st.max_abs_err) st.max_abs_err = dst.max_abs_err;
            st.zero_count += dst.zero_count;
            st.max_code_count += dst.max_code_count;
            st.clipped_count += dst.clipped_count;
        }
    }

    if (!pwrite_exact(out_fd, h_sf_all.data(), h_sf_all.size(), dst_sf_off) ||
        !pwrite_exact(out_fd, h_g_all.data(), h_g_all.size() * sizeof(float), dst_g_off)) {
        err_msg = "pwrite sf/g failed in gptq"; return false;
    }
    uint32_t crc = crc32_update(crc_q, h_sf_all.data(), h_sf_all.size());
    crc = crc32_update(crc, h_g_all.data(), h_g_all.size() * sizeof(float));
    st.crc32 = crc;
    st.g_min = *std::min_element(h_g_all.begin(), h_g_all.end());
    st.g_max = *std::max_element(h_g_all.begin(), h_g_all.end());
    return true;
}

static bool handle_nvfp4_split_gptq(
    QuantWorkspace& ws, int out_fd,
    const std::string& src_path, uint64_t src_off,
    int E, int N_half, int K,
    uint64_t gate_q_off, uint64_t gate_sf_off, uint64_t gate_g_off,
    uint64_t up_q_off,   uint64_t up_sf_off,   uint64_t up_g_off,
    int mode,
    const std::string& h_full_path, uint64_t h_full_off,
    float h_damp, float g_headroom,
    QuantStatsHost& st_gate, QuantStatsHost& st_up, std::string& err_msg)
{
    int src_fd = ws.open_src(src_path);
    if (src_fd < 0) { err_msg = "failed to open src: " + src_path; return false; }
    int h_fd = ws.open_h(h_full_path);
    if (h_fd < 0) { err_msg = "failed to open h_full: " + h_full_path; return false; }

    std::vector<float> H_raw((size_t)K * K);
    if (!pread_exact(h_fd, H_raw.data(), H_raw.size() * sizeof(float), h_full_off)) {
        err_msg = "pread shared H_full split failed"; return false;
    }
    std::vector<int> perm_b, perm_col;
    std::vector<uint8_t> orig_lane;
    std::vector<float> U_f32;
    if (!compute_gptq_U_on_gpu(ws, H_raw, K, h_damp, perm_b, orig_lane, perm_col, U_f32)) {
        err_msg = "Cholesky failed in split gptq"; return false;
    }

    const int Np = (int)q4gb10_align_up((uint64_t)N_half, 128u);
    const int Kp = (int)q4gb10_align_up((uint64_t)K, 64u);
    const int J = Kp / 16;
    const size_t src_bytes_per_e = (size_t)(2 * N_half) * (size_t)K * 2;
    const size_t q_slice = (size_t)Np * (size_t)(Kp / 2);
    const size_t sf_slice = (size_t)Np * (size_t)J;

    int chunk_e = (int)std::max((size_t)1, std::min((size_t)E, ((size_t)256 << 20) / std::max((size_t)1, (size_t)N_half * K * 4)));
    ws.h_in.resize((size_t)chunk_e * src_bytes_per_e);
    ws.h_Q.resize((size_t)chunk_e * q_slice);

    std::vector<uint8_t> h_sf_gate((size_t)E * sf_slice);
    std::vector<uint8_t> h_sf_up((size_t)E * sf_slice);
    std::vector<float> h_g_gate((size_t)E);
    std::vector<float> h_g_up((size_t)E);

    st_gate = QuantStatsHost{};
    st_up   = QuantStatsHost{};
    st_gate.n_elems = (uint64_t)E * (uint64_t)N_half * (uint64_t)K;
    st_up.n_elems   = (uint64_t)E * (uint64_t)N_half * (uint64_t)K;

    uint32_t crc_q_gate = 0, crc_q_up = 0;
    bool u_uploaded = false;

    for (int e0 = 0; e0 < E; e0 += chunk_e) {
        int ec = std::min(chunk_e, E - e0);
        if (!pread_exact(src_fd, ws.h_in.data(), (size_t)ec * src_bytes_per_e, src_off + (uint64_t)e0 * src_bytes_per_e)) {
            err_msg = "pread split BF16 failed in gptq"; return false;
        }
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            std::vector<float> cg;
            QuantStatsDev dst{};
            bool had_nf = false;
            uint8_t* sf_dst = (half_idx == 0 ? h_sf_gate.data() : h_sf_up.data()) + (size_t)e0 * sf_slice;
            if (!quantize_nvfp4_gptq_chunk_on_gpu(
                    ws, reinterpret_cast<const uint16_t*>(ws.h_in.data()),
                    ec, N_half, K, Np, Kp, 2 * N_half, half_idx * N_half, mode, g_headroom,
                    perm_b, orig_lane, perm_col, U_f32, !u_uploaded,
                    cg, ws.h_Q.data(), sf_dst, dst, had_nf)) {
                err_msg = had_nf ? "non-finite BF16 in split gptq" : "GPU split gptq failed";
                return false;
            }
            u_uploaded = true;
            uint64_t q_off = (half_idx == 0 ? gate_q_off : up_q_off) + (uint64_t)e0 * q_slice;
            if (!pwrite_exact(out_fd, ws.h_Q.data(), (size_t)ec * q_slice, q_off)) {
                err_msg = "pwrite Q split gptq failed"; return false;
            }
            if (half_idx == 0) {
                for (int i = 0; i < ec; ++i) h_g_gate[e0 + i] = cg[i];
                crc_q_gate = crc32_update(crc_q_gate, ws.h_Q.data(), (size_t)ec * q_slice);
                st_gate.sum_w2 += dst.sum_w2;
                st_gate.sum_err2 += dst.sum_err2;
                st_gate.sum_herr2 += dst.sum_herr2;
                if (dst.max_abs_err > st_gate.max_abs_err) st_gate.max_abs_err = dst.max_abs_err;
                st_gate.zero_count += dst.zero_count;
                st_gate.max_code_count += dst.max_code_count;
                st_gate.clipped_count += dst.clipped_count;
            } else {
                for (int i = 0; i < ec; ++i) h_g_up[e0 + i] = cg[i];
                crc_q_up = crc32_update(crc_q_up, ws.h_Q.data(), (size_t)ec * q_slice);
                st_up.sum_w2 += dst.sum_w2;
                st_up.sum_err2 += dst.sum_err2;
                st_up.sum_herr2 += dst.sum_herr2;
                if (dst.max_abs_err > st_up.max_abs_err) st_up.max_abs_err = dst.max_abs_err;
                st_up.zero_count += dst.zero_count;
                st_up.max_code_count += dst.max_code_count;
                st_up.clipped_count += dst.clipped_count;
            }
        }
    }

    if (!pwrite_exact(out_fd, h_sf_gate.data(), h_sf_gate.size(), gate_sf_off) ||
        !pwrite_exact(out_fd, h_g_gate.data(), h_g_gate.size() * sizeof(float), gate_g_off) ||
        !pwrite_exact(out_fd, h_sf_up.data(), h_sf_up.size(), up_sf_off) ||
        !pwrite_exact(out_fd, h_g_up.data(), h_g_up.size() * sizeof(float), up_g_off)) {
        err_msg = "pwrite split gptq sf/g failed"; return false;
    }

    uint32_t cg_crc = crc32_update(crc_q_gate, h_sf_gate.data(), h_sf_gate.size());
    st_gate.crc32 = crc32_update(cg_crc, h_g_gate.data(), h_g_gate.size() * sizeof(float));
    st_gate.g_min = *std::min_element(h_g_gate.begin(), h_g_gate.end());
    st_gate.g_max = *std::max_element(h_g_gate.begin(), h_g_gate.end());

    uint32_t cu_crc = crc32_update(crc_q_up, h_sf_up.data(), h_sf_up.size());
    st_up.crc32 = crc32_update(cu_crc, h_g_up.data(), h_g_up.size() * sizeof(float));
    st_up.g_min = *std::min_element(h_g_up.begin(), h_g_up.end());
    st_up.g_max = *std::max_element(h_g_up.begin(), h_g_up.end());
    return true;
}

static bool handle_fp8_row(
    QuantWorkspace& ws, int out_fd,
    const std::string& src_path, uint64_t src_off,
    int N, int K,
    uint64_t dst_q_off, uint64_t dst_grow_off,
    QuantStatsHost& st, std::string& err_msg)
{
    int src_fd = ws.open_src(src_path);
    if (src_fd < 0) { err_msg = "failed to open src: " + src_path; return false; }

    st = QuantStatsHost{};
    st.n_elems = (uint64_t)N * (uint64_t)K;

    int chunk_rows = (int)std::max((size_t)1, std::min((size_t)N, ((size_t)64 << 20) / std::max((size_t)1, (size_t)K * 2)));
    ws.h_in.resize((size_t)chunk_rows * K * 2);
    ws.h_Q.resize((size_t)chunk_rows * K);
    std::vector<float> h_grow_all((size_t)N);

    ws.ensure_d_bf16((size_t)chunk_rows * K * 2);
    ws.ensure_d_Q((size_t)chunk_rows * K);
    ws.ensure_d_g((size_t)chunk_rows);

    uint32_t crc_q = 0;
    for (int r0 = 0; r0 < N; r0 += chunk_rows) {
        int rc = std::min(chunk_rows, N - r0);
        size_t in_bytes = (size_t)rc * K * 2;
        size_t q_bytes = (size_t)rc * K;
        if (!pread_exact(src_fd, ws.h_in.data(), in_bytes, src_off + (uint64_t)r0 * K * 2)) {
            err_msg = "pread failed in fp8_row"; return false;
        }
        CHECK_CUDA(cudaMemcpy(ws.d_bf16, ws.h_in.data(), in_bytes, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(ws.d_stats, 0, sizeof(QuantStatsDev)));

        fp8_row_quant_kernel<<<rc, 256>>>(ws.d_bf16, ws.d_Q, ws.d_g, ws.d_stats, rc, K);
        CHECK_CUDA(cudaDeviceSynchronize());

        QuantStatsDev dst{};
        CHECK_CUDA(cudaMemcpy(&dst, ws.d_stats, sizeof(QuantStatsDev), cudaMemcpyDeviceToHost));
        if (dst.nonfinite_count > 0) {
            err_msg = "non-finite BF16 value in fp8_row"; return false;
        }
        CHECK_CUDA(cudaMemcpy(ws.h_Q.data(), ws.d_Q, q_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_grow_all.data() + r0, ws.d_g, (size_t)rc * sizeof(float), cudaMemcpyDeviceToHost));

        if (!pwrite_exact(out_fd, ws.h_Q.data(), q_bytes, dst_q_off + (uint64_t)r0 * K)) {
            err_msg = "pwrite Q failed in fp8_row"; return false;
        }
        crc_q = crc32_update(crc_q, ws.h_Q.data(), q_bytes);
        st.sum_w2 += dst.sum_w2;
        st.sum_err2 += dst.sum_err2;
        if (dst.max_abs_err > st.max_abs_err) st.max_abs_err = dst.max_abs_err;
        st.zero_count += dst.zero_count;
        st.max_code_count += dst.max_code_count;
    }

    for (float g : h_grow_all) {
        if (!std::isfinite(g) || g <= 0.0f) {
            err_msg = "invalid FP8 row scale produced"; return false;
        }
    }
    if (!pwrite_exact(out_fd, h_grow_all.data(), h_grow_all.size() * sizeof(float), dst_grow_off)) {
        err_msg = "pwrite grow failed in fp8_row"; return false;
    }
    st.crc32 = crc32_update(crc_q, h_grow_all.data(), h_grow_all.size() * sizeof(float));
    st.g_min = *std::min_element(h_grow_all.begin(), h_grow_all.end());
    st.g_max = *std::max_element(h_grow_all.begin(), h_grow_all.end());
    return true;
}

static bool handle_copy_raw(
    QuantWorkspace& ws, int out_fd,
    const std::string& src_path, uint64_t src_off, uint64_t nbytes,
    uint64_t dst_off, int check_bf16_finite,
    uint32_t& out_crc, std::string& err_msg)
{
    int src_fd = ws.open_src(src_path);
    if (src_fd < 0) { err_msg = "failed to open src: " + src_path; return false; }

    const size_t CHUNK = 64ULL << 20;
    ws.h_in.resize(std::min((size_t)nbytes, CHUNK));
    uint32_t crc = 0;
    uint64_t done = 0;
    while (done < nbytes) {
        size_t take = (size_t)std::min((uint64_t)CHUNK, nbytes - done);
        if (!pread_exact(src_fd, ws.h_in.data(), take, src_off + done)) {
            err_msg = "pread failed in copy_raw"; return false;
        }
        if (check_bf16_finite) {
            const uint16_t* p16 = reinterpret_cast<const uint16_t*>(ws.h_in.data());
            size_t n16 = take >> 1;
            for (size_t i = 0; i < n16; ++i) {
                if ((p16[i] & 0x7F80u) == 0x7F80u) {
                    err_msg = "non-finite BF16 in copy_raw"; return false;
                }
            }
        }
        if (!pwrite_exact(out_fd, ws.h_in.data(), take, dst_off + done)) {
            err_msg = "pwrite failed in copy_raw"; return false;
        }
        crc = crc32_update(crc, ws.h_in.data(), take);
        done += take;
    }
    out_crc = crc;
    return true;
}

static bool handle_copy_split_bf16(
    QuantWorkspace& ws, int out_fd,
    const std::string& src_path, uint64_t src_off,
    int E, int N_half, int K,
    uint64_t gate_off, uint64_t up_off,
    uint32_t& gate_crc, uint32_t& up_crc, std::string& err_msg)
{
    int src_fd = ws.open_src(src_path);
    if (src_fd < 0) { err_msg = "failed to open src: " + src_path; return false; }

    const size_t half_bytes = (size_t)N_half * (size_t)K * 2;
    const size_t full_bytes = half_bytes * 2;
    ws.h_in.resize(full_bytes);
    gate_crc = 0;
    up_crc = 0;
    for (int e = 0; e < E; ++e) {
        if (!pread_exact(src_fd, ws.h_in.data(), full_bytes, src_off + (uint64_t)e * full_bytes)) {
            err_msg = "pread failed in copy_split_bf16"; return false;
        }
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(ws.h_in.data());
        for (size_t i = 0; i < full_bytes >> 1; ++i) {
            if ((p16[i] & 0x7F80u) == 0x7F80u) {
                err_msg = "non-finite BF16 in copy_split_bf16"; return false;
            }
        }
        if (!pwrite_exact(out_fd, ws.h_in.data(), half_bytes, gate_off + (uint64_t)e * half_bytes) ||
            !pwrite_exact(out_fd, ws.h_in.data() + half_bytes, half_bytes, up_off + (uint64_t)e * half_bytes)) {
            err_msg = "pwrite failed in copy_split_bf16"; return false;
        }
        gate_crc = crc32_update(gate_crc, ws.h_in.data(), half_bytes);
        up_crc   = crc32_update(up_crc, ws.h_in.data() + half_bytes, half_bytes);
    }
    return true;
}

// ============================================================================
// JSON Response Formatting
// ============================================================================

static std::string format_stats_json(const QuantStatsHost& st) {
    char buf[640];
    snprintf(buf, sizeof(buf),
             "{\"crc32\":%u,\"sum_w2\":%.17g,\"sum_err2\":%.17g,\"sum_hw2\":%.17g,\"sum_herr2\":%.17g,"
             "\"max_abs_err\":%.9g,\"zero_count\":%llu,\"max_code_count\":%llu,\"clipped_count\":%llu,"
             "\"n_elems\":%llu,\"g_min\":%.9g,\"g_max\":%.9g}",
             st.crc32, st.sum_w2, st.sum_err2, st.sum_hw2, st.sum_herr2,
             (double)st.max_abs_err,
             (unsigned long long)st.zero_count,
             (unsigned long long)st.max_code_count,
             (unsigned long long)st.clipped_count,
             (unsigned long long)st.n_elems,
             (double)st.g_min, (double)st.g_max);
    return std::string(buf);
}

// ============================================================================
// Persistent Server Loop
// ============================================================================

static int run_server(const std::string& out_path) {
    int out_fd = open(out_path.c_str(), O_RDWR | O_CREAT, 0644);
    if (out_fd < 0) {
        fprintf(stderr, "quant_helper: failed to open output file %s\n", out_path.c_str());
        return 1;
    }

    init_crc32_tables();
    init_ue4m3_lut();
    QuantWorkspace ws;

    char* line_buf = nullptr;
    size_t line_cap = 0;
    ssize_t line_len;
    while ((line_len = getline(&line_buf, &line_cap, stdin)) >= 0) {
        while (line_len > 0 && (line_buf[line_len - 1] == '\n' || line_buf[line_len - 1] == '\r')) {
            line_buf[--line_len] = '\0';
        }
        if (line_len == 0) continue;

        std::istringstream iss(line_buf);
        std::string cmd;
        iss >> cmd;

        if (cmd == "QUIT") {
            printf("{\"ok\":true}\n");
            fflush(stdout);
            break;
        } else if (cmd == "NVFP4") {
            std::string src_path, mode_str;
            uint64_t src_off, dst_q_off, dst_sf_off, dst_g_off;
            int E, N, K;
            iss >> src_path >> src_off >> E >> N >> K >> dst_q_off >> dst_sf_off >> dst_g_off >> mode_str;
            int mode = parse_mode(mode_str);
            if (!iss || mode < 0) {
                printf("{\"ok\":false,\"error\":\"bad NVFP4 args\"}\n");
                fflush(stdout);
                continue;
            }
            QuantStatsHost st;
            std::string err;
            bool ok = handle_nvfp4(ws, out_fd, src_path, src_off, E, N, K,
                                   dst_q_off, dst_sf_off, dst_g_off, mode, "", 0, 0.0f, 1.0f, st, err);
            if (ok) {
                printf("{\"ok\":true,\"stats\":%s}\n", format_stats_json(st).c_str());
            } else {
                printf("{\"ok\":false,\"error\":\"%s\"}\n", err.c_str());
            }
            fflush(stdout);
        } else if (cmd == "NVFP4_H") {
            std::string src_path, mode_str, h_path;
            uint64_t src_off, dst_q_off, dst_sf_off, dst_g_off, h_off;
            int E, N, K;
            float h_damp = 0.01f, h_power = 1.0f;
            iss >> src_path >> src_off >> E >> N >> K >> dst_q_off >> dst_sf_off >> dst_g_off
                >> mode_str >> h_path >> h_off >> h_damp;
            if (iss) { float tmp_p; if (iss >> tmp_p) h_power = tmp_p; }
            int mode = parse_mode(mode_str);
            if (mode < 0 || src_path.empty() || h_path.empty()) {
                printf("{\"ok\":false,\"error\":\"bad NVFP4_H args\"}\n");
                fflush(stdout);
                continue;
            }
            QuantStatsHost st;
            std::string err;
            bool ok = handle_nvfp4(ws, out_fd, src_path, src_off, E, N, K,
                                   dst_q_off, dst_sf_off, dst_g_off, mode, h_path, h_off, h_damp, h_power, st, err);
            if (ok) {
                printf("{\"ok\":true,\"stats\":%s}\n", format_stats_json(st).c_str());
            } else {
                printf("{\"ok\":false,\"error\":\"%s\"}\n", err.c_str());
            }
            fflush(stdout);
        } else if (cmd == "NVFP4_SPLIT") {
            std::string src_path, mode_str;
            uint64_t src_off, gq, gsf, gg, uq, usf, ug;
            int E, N_half, K;
            iss >> src_path >> src_off >> E >> N_half >> K >> gq >> gsf >> gg >> uq >> usf >> ug >> mode_str;
            int mode = parse_mode(mode_str);
            if (!iss || mode < 0) {
                printf("{\"ok\":false,\"error\":\"bad NVFP4_SPLIT args\"}\n");
                fflush(stdout);
                continue;
            }
            QuantStatsHost st_g, st_u;
            std::string err;
            bool ok = handle_nvfp4_split(ws, out_fd, src_path, src_off, E, N_half, K,
                                         gq, gsf, gg, uq, usf, ug, mode, "", 0, 0.0f, 1.0f, st_g, st_u, err);
            if (ok) {
                printf("{\"ok\":true,\"gate\":%s,\"up\":%s}\n",
                       format_stats_json(st_g).c_str(), format_stats_json(st_u).c_str());
            } else {
                printf("{\"ok\":false,\"error\":\"%s\"}\n", err.c_str());
            }
            fflush(stdout);
        } else if (cmd == "NVFP4_SPLIT_H") {
            std::string src_path, mode_str, h_path;
            uint64_t src_off, gq, gsf, gg, uq, usf, ug, h_off;
            int E, N_half, K;
            float h_damp = 0.01f, h_power = 1.0f;
            iss >> src_path >> src_off >> E >> N_half >> K >> gq >> gsf >> gg >> uq >> usf >> ug
                >> mode_str >> h_path >> h_off >> h_damp;
            if (iss) { float tmp_p; if (iss >> tmp_p) h_power = tmp_p; }
            int mode = parse_mode(mode_str);
            if (mode < 0 || src_path.empty() || h_path.empty()) {
                printf("{\"ok\":false,\"error\":\"bad NVFP4_SPLIT_H args\"}\n");
                fflush(stdout);
                continue;
            }
            QuantStatsHost st_g, st_u;
            std::string err;
            bool ok = handle_nvfp4_split(ws, out_fd, src_path, src_off, E, N_half, K,
                                         gq, gsf, gg, uq, usf, ug, mode, h_path, h_off, h_damp, h_power, st_g, st_u, err);
            if (ok) {
                printf("{\"ok\":true,\"gate\":%s,\"up\":%s}\n",
                       format_stats_json(st_g).c_str(), format_stats_json(st_u).c_str());
            } else {
                printf("{\"ok\":false,\"error\":\"%s\"}\n", err.c_str());
            }
            fflush(stdout);
        } else if (cmd == "NVFP4_GPTQ") {
            std::string src_path, mode_str, h_path;
            uint64_t src_off, dst_q_off, dst_sf_off, dst_g_off, h_off;
            int E, N, K, h_shared;
            float h_damp, g_headroom;
            iss >> src_path >> src_off >> E >> N >> K >> dst_q_off >> dst_sf_off >> dst_g_off
                >> mode_str >> h_path >> h_off >> h_shared >> h_damp >> g_headroom;
            int mode = parse_mode(mode_str);
            if (!iss || mode < 0) {
                printf("{\"ok\":false,\"error\":\"bad NVFP4_GPTQ args\"}\n");
                fflush(stdout);
                continue;
            }
            QuantStatsHost st;
            std::string err;
            bool ok = handle_nvfp4_gptq(ws, out_fd, src_path, src_off, E, N, K,
                                        dst_q_off, dst_sf_off, dst_g_off, mode,
                                        h_path, h_off, h_shared, h_damp, g_headroom, st, err);
            if (ok) {
                printf("{\"ok\":true,\"stats\":%s}\n", format_stats_json(st).c_str());
            } else {
                printf("{\"ok\":false,\"error\":\"%s\"}\n", err.c_str());
            }
            fflush(stdout);
        } else if (cmd == "NVFP4_SPLIT_GPTQ") {
            std::string src_path, mode_str, h_path;
            uint64_t src_off, gq, gsf, gg, uq, usf, ug, h_off;
            int E, N_half, K;
            float h_damp, g_headroom;
            iss >> src_path >> src_off >> E >> N_half >> K >> gq >> gsf >> gg >> uq >> usf >> ug
                >> mode_str >> h_path >> h_off >> h_damp >> g_headroom;
            int mode = parse_mode(mode_str);
            if (!iss || mode < 0) {
                printf("{\"ok\":false,\"error\":\"bad NVFP4_SPLIT_GPTQ args\"}\n");
                fflush(stdout);
                continue;
            }
            QuantStatsHost st_g, st_u;
            std::string err;
            bool ok = handle_nvfp4_split_gptq(ws, out_fd, src_path, src_off, E, N_half, K,
                                              gq, gsf, gg, uq, usf, ug, mode,
                                              h_path, h_off, h_damp, g_headroom, st_g, st_u, err);
            if (ok) {
                printf("{\"ok\":true,\"gate\":%s,\"up\":%s}\n",
                       format_stats_json(st_g).c_str(), format_stats_json(st_u).c_str());
            } else {
                printf("{\"ok\":false,\"error\":\"%s\"}\n", err.c_str());
            }
            fflush(stdout);
        } else if (cmd == "NVFP4_GPTQ_ADAPT") {
            std::string src_path, mode_str, h_path;
            uint64_t src_off, dst_q_off, dst_sf_off, dst_g_off, h_off;
            int E, N, K, cd_passes;
            float base_damp, g_headroom, max_err_cap, max_snr_drop;
            iss >> src_path >> src_off >> E >> N >> K >> dst_q_off >> dst_sf_off >> dst_g_off
                >> mode_str >> h_path >> h_off >> base_damp >> g_headroom >> cd_passes
                >> max_err_cap >> max_snr_drop;
            int mode = parse_mode(mode_str);
            if (!iss || mode < 0) {
                printf("{\"ok\":false,\"error\":\"bad NVFP4_GPTQ_ADAPT args\"}\n");
                fflush(stdout);
                continue;
            }
            QuantStatsHost st;
            float chosen_damp = base_damp;
            std::string err;
            bool ok = handle_nvfp4_gptq_adapt(ws, out_fd, src_path, src_off, E, N, K,
                                              dst_q_off, dst_sf_off, dst_g_off, mode,
                                              h_path, h_off, base_damp, g_headroom, cd_passes,
                                              max_err_cap, max_snr_drop, st, chosen_damp, err);
            if (ok) {
                printf("{\"ok\":true,\"chosen_damp\":%.9g,\"stats\":%s}\n",
                       (double)chosen_damp, format_stats_json(st).c_str());
            } else {
                printf("{\"ok\":false,\"error\":\"%s\"}\n", err.c_str());
            }
            fflush(stdout);
        } else if (cmd == "NVFP4_GPTQ_EB") {
            std::string src_path, mode_str, h_path;
            uint64_t src_off, dst_q_off, dst_sf_off, dst_g_off, h_off, neff_off;
            int E, N, K, cd_passes;
            float eb_n0, eb_min_n, h_damp, g_headroom, max_err_cap, max_snr_drop, diag_cap = 0.0f;
            iss >> src_path >> src_off >> E >> N >> K >> dst_q_off >> dst_sf_off >> dst_g_off
                >> mode_str >> h_path >> h_off >> neff_off >> eb_n0 >> eb_min_n
                >> h_damp >> g_headroom >> cd_passes >> max_err_cap >> max_snr_drop;
            if (iss) { float tmp_dc; if (iss >> tmp_dc) diag_cap = tmp_dc; }
            int mode = parse_mode(mode_str);
            if (mode < 0 || src_path.empty() || h_path.empty()) {
                printf("{\"ok\":false,\"error\":\"bad NVFP4_GPTQ_EB args\"}\n");
                fflush(stdout);
                continue;
            }
            QuantStatsHost st;
            int mse_fb = 0;
            std::string err;
            bool ok = handle_nvfp4_gptq_eb(ws, out_fd, src_path, src_off, E, N, K,
                                           dst_q_off, dst_sf_off, dst_g_off, mode,
                                           h_path, h_off, neff_off, eb_n0, eb_min_n,
                                           h_damp, g_headroom, cd_passes, max_err_cap, max_snr_drop, diag_cap,
                                           st, mse_fb, err);
            if (ok) {
                printf("{\"ok\":true,\"mse_fallbacks\":%d,\"stats\":%s}\n",
                       mse_fb, format_stats_json(st).c_str());
            } else {
                printf("{\"ok\":false,\"error\":\"%s\"}\n", err.c_str());
            }
            fflush(stdout);
        } else if (cmd == "NVFP4_SPLIT_CD_EB") {
            std::string src_path, mode_str, h_path;
            uint64_t src_off, gq, gsf, gg, uq, usf, ug;
            uint64_t h_layer_off, mu_layer_off, gu_diag_off, gu_mean_off, neff_off;
            int E, N_half, K, cd_passes;
            float eb_n0, eb_min_n, h_damp, g_headroom, corr_weight = 1.0f, diag_cap = 0.0f;
            iss >> src_path >> src_off >> E >> N_half >> K >> gq >> gsf >> gg >> uq >> usf >> ug
                >> mode_str >> h_path >> h_layer_off >> mu_layer_off >> gu_diag_off >> gu_mean_off >> neff_off
                >> eb_n0 >> eb_min_n >> h_damp >> g_headroom >> cd_passes;
            if (iss) { float tmp_cw; if (iss >> tmp_cw) corr_weight = tmp_cw; }
            if (iss) { float tmp_dc; if (iss >> tmp_dc) diag_cap = tmp_dc; }
            int mode = parse_mode(mode_str);
            if (mode < 0 || src_path.empty() || h_path.empty()) {
                printf("{\"ok\":false,\"error\":\"bad NVFP4_SPLIT_CD_EB args\"}\n");
                fflush(stdout);
                continue;
            }
            QuantStatsHost st_g, st_u;
            int mse_fb = 0;
            std::string err;
            bool ok = handle_nvfp4_split_cd_eb(ws, out_fd, src_path, src_off, E, N_half, K,
                                               gq, gsf, gg, uq, usf, ug, mode,
                                               h_path, h_layer_off, mu_layer_off, gu_diag_off, gu_mean_off, neff_off,
                                               eb_n0, eb_min_n, h_damp, g_headroom, cd_passes,
                                               corr_weight, diag_cap,
                                               st_g, st_u, mse_fb, err);
            if (ok) {
                printf("{\"ok\":true,\"mse_fallbacks\":%d,\"gate\":%s,\"up\":%s}\n",
                       mse_fb, format_stats_json(st_g).c_str(), format_stats_json(st_u).c_str());
            } else {
                printf("{\"ok\":false,\"error\":\"%s\"}\n", err.c_str());
            }
            fflush(stdout);
        } else if (cmd == "FP8_ROW") {
            std::string src_path;
            uint64_t src_off, dst_q_off, dst_grow_off;
            int N, K;
            iss >> src_path >> src_off >> N >> K >> dst_q_off >> dst_grow_off;
            if (!iss) {
                printf("{\"ok\":false,\"error\":\"bad FP8_ROW args\"}\n");
                fflush(stdout);
                continue;
            }
            QuantStatsHost st;
            std::string err;
            bool ok = handle_fp8_row(ws, out_fd, src_path, src_off, N, K,
                                     dst_q_off, dst_grow_off, st, err);
            if (ok) {
                printf("{\"ok\":true,\"stats\":%s}\n", format_stats_json(st).c_str());
            } else {
                printf("{\"ok\":false,\"error\":\"%s\"}\n", err.c_str());
            }
            fflush(stdout);
        } else if (cmd == "COPY_RAW") {
            std::string src_path;
            uint64_t src_off, nbytes, dst_off;
            int check_bf16 = 0;
            iss >> src_path >> src_off >> nbytes >> dst_off >> check_bf16;
            if (!iss) {
                printf("{\"ok\":false,\"error\":\"bad COPY_RAW args\"}\n");
                fflush(stdout);
                continue;
            }
            uint32_t crc = 0;
            std::string err;
            bool ok = handle_copy_raw(ws, out_fd, src_path, src_off, nbytes, dst_off, check_bf16, crc, err);
            if (ok) {
                printf("{\"ok\":true,\"crc32\":%u}\n", crc);
            } else {
                printf("{\"ok\":false,\"error\":\"%s\"}\n", err.c_str());
            }
            fflush(stdout);
        } else if (cmd == "COPY_SPLIT_BF16") {
            std::string src_path;
            uint64_t src_off, g_off, u_off;
            int E, N_half, K;
            iss >> src_path >> src_off >> E >> N_half >> K >> g_off >> u_off;
            if (!iss) {
                printf("{\"ok\":false,\"error\":\"bad COPY_SPLIT_BF16 args\"}\n");
                fflush(stdout);
                continue;
            }
            uint32_t gc = 0, uc = 0;
            std::string err;
            bool ok = handle_copy_split_bf16(ws, out_fd, src_path, src_off, E, N_half, K,
                                             g_off, u_off, gc, uc, err);
            if (ok) {
                printf("{\"ok\":true,\"gate_crc32\":%u,\"up_crc32\":%u}\n", gc, uc);
            } else {
                printf("{\"ok\":false,\"error\":\"%s\"}\n", err.c_str());
            }
            fflush(stdout);
        } else {
            printf("{\"ok\":false,\"error\":\"unknown command\"}\n");
            fflush(stdout);
        }
    }

    free(line_buf);
    close(out_fd);
    return 0;
}

// ============================================================================
// Self-Test Mode: Verifies NVFP4 MSE vs Exact vs amax/6, FP8_ROW, CRC32, Swizzle
// ============================================================================

static double e2m1_host(uint8_t c) {
    static const double m[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    return (c & 8u) ? -m[c & 7u] : m[c & 7u];
}

static int run_self_test() {
    init_crc32_tables();
    init_ue4m3_lut();
    QuantWorkspace ws;

    // 1. CRC32 standard test vector "123456789" -> 0xCBF43926
    const char* tv = "123456789";
    uint32_t crc_tv = crc32_update(0, tv, 9);
    if (crc_tv != 0xCBF43926u) {
        fprintf(stderr, "CRC32 FAIL: got 0x%08x, expected 0xCBF43926\n", crc_tv);
        return 1;
    }
    printf("[Self-Test 1] CRC32 standard vector: PASS (0x%08X)\n", crc_tv);

    // 2. Compare NVFP4 amax6 vs mse vs exact on Student-t3 heavy-tailed matrix [256, 256]
    const int N = 256, K = 256;
    std::mt19937 rng(121);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> h_bf16((size_t)N * K);
    std::vector<float> h_f32((size_t)N * K);
    for (int i = 0; i < N * K; ++i) {
        float z = nd(rng);
        float z1 = nd(rng), z2 = nd(rng), z3 = nd(rng);
        float t3 = z / sqrtf((z1 * z1 + z2 * z2 + z3 * z3) / 3.0f);
        __nv_bfloat16 b = __float2bfloat16_rn(t3);
        uint16_t bits;
        memcpy(&bits, &b, 2);
        h_bf16[i] = bits;
        h_f32[i] = __bfloat162float(b);
    }
    // Zero out row 0 to test all-zero block handling
    for (int k = 0; k < K; ++k) { h_bf16[k] = 0u; h_f32[k] = 0.0f; }

    double snrs[3] = {0, 0, 0};
    const char* names[3] = {"amax6", "mse  ", "exact"};
    int modes[3] = {2, 0, 1};
    for (int m = 0; m < 3; ++m) {
        std::vector<uint8_t> h_Q((size_t)N * (K / 2));
        std::vector<uint8_t> h_sf((size_t)N * (K / 16));
        std::vector<float> h_g;
        QuantStatsDev dst{};
        bool had_nf = false;
        bool ok = quantize_nvfp4_chunk_on_gpu(
            ws, h_bf16.data(), 1, N, K, N, K, N, 0, modes[m], nullptr, nullptr,
            h_g, h_Q.data(), h_sf.data(), dst, had_nf);
        if (!ok) { fprintf(stderr, "NVFP4 mode %s failed!\n", names[m]); return 1; }

        // Independent CPU FP64 dequantization & verification
        double cpu_w2 = 0.0, cpu_e2 = 0.0;
        for (int r = 0; r < N; ++r) {
            for (int j = 0; j < K / 16; ++j) {
                uint64_t soff = q4gb10_nvfp4_scale_offset((uint64_t)r, (uint64_t)j, (uint64_t)(K / 16));
                uint8_t sc = h_sf[soff];
                if (sc >= 0x7Fu) { fprintf(stderr, "Invalid UE4M3 scale 0x%02x!\n", sc); return 1; }
                double gs = (double)h_g[0] * (double)h_ue4m3[sc];
                for (int p = 0; p < 8; ++p) {
                    uint8_t b = h_Q[(size_t)r * (K / 2) + j * 8 + p];
                    double w0 = h_f32[(size_t)r * K + j * 16 + 2 * p];
                    double w1 = h_f32[(size_t)r * K + j * 16 + 2 * p + 1];
                    double q0 = gs * e2m1_host(b & 0xFu);
                    double q1 = gs * e2m1_host(b >> 4);
                    cpu_w2 += w0 * w0 + w1 * w1;
                    cpu_e2 += (w0 - q0) * (w0 - q0) + (w1 - q1) * (w1 - q1);
                }
            }
        }
        double snr_gpu = 10.0 * log10(dst.sum_w2 / dst.sum_err2);
        double snr_cpu = 10.0 * log10(cpu_w2 / cpu_e2);
        if (fabs(snr_gpu - snr_cpu) > 1e-5) {
            fprintf(stderr, "GPU vs CPU SNR mismatch: %.6f vs %.6f\n", snr_gpu, snr_cpu);
            return 1;
        }
        snrs[m] = snr_cpu;
        printf("[Self-Test 2.%d] NVFP4 %s on Student-t3 (256x256): SNR=%.4f dB (GPU==CPU exact)\n",
               m + 1, names[m], snr_cpu);
    }
    if (snrs[1] <= snrs[0] + 0.5 || fabs(snrs[2] - snrs[1]) > 0.05) {
        fprintf(stderr, "MSE search quality check failed: amax6=%.3f mse=%.3f exact=%.3f\n",
                snrs[0], snrs[1], snrs[2]);
        return 1;
    }

    // 3. Test FP8_ROW GPU quantizer vs CPU FP64 dequant
    ws.ensure_d_bf16((size_t)N * K * 2);
    ws.ensure_d_Q((size_t)N * K);
    ws.ensure_d_g((size_t)N);
    CHECK_CUDA(cudaMemcpy(ws.d_bf16, h_bf16.data(), (size_t)N * K * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(ws.d_stats, 0, sizeof(QuantStatsDev)));
    fp8_row_quant_kernel<<<N, 256>>>(ws.d_bf16, ws.d_Q, ws.d_g, ws.d_stats, N, K);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint8_t> fp8_Q((size_t)N * K);
    std::vector<float> fp8_g(N);
    QuantStatsDev fp8_st{};
    CHECK_CUDA(cudaMemcpy(fp8_Q.data(), ws.d_Q, fp8_Q.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(fp8_g.data(), ws.d_g, fp8_g.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&fp8_st, ws.d_stats, sizeof(QuantStatsDev), cudaMemcpyDeviceToHost));

    double f8_w2 = 0.0, f8_e2 = 0.0;
    for (int r = 0; r < N; ++r) {
        if (!std::isfinite(fp8_g[r]) || fp8_g[r] <= 0.0f) {
            fprintf(stderr, "Invalid FP8 g_row[%d]=%g\n", r, fp8_g[r]); return 1;
        }
        for (int k = 0; k < K; ++k) {
            uint8_t c = fp8_Q[(size_t)r * K + k];
            if ((c & 0x7Fu) == 0x7Fu) { fprintf(stderr, "NaN FP8 code 0x%02x!\n", c); return 1; }
            double w = h_f32[(size_t)r * K + k];
            double dq = (c & 0x80u) ? -(double)h_ue4m3[c & 0x7Fu] : (double)h_ue4m3[c & 0x7Fu];
            double wh = (double)fp8_g[r] * dq;
            f8_w2 += w * w;
            f8_e2 += (w - wh) * (w - wh);
        }
    }
    double snr8_gpu = 10.0 * log10(fp8_st.sum_w2 / fp8_st.sum_err2);
    double snr8_cpu = 10.0 * log10(f8_w2 / f8_e2);
    if (fabs(snr8_gpu - snr8_cpu) > 1e-4) {
        fprintf(stderr, "FP8 GPU vs CPU SNR mismatch: %.6f vs %.6f\n", snr8_gpu, snr8_cpu);
        return 1;
    }
    printf("[Self-Test 3] FP8_ROW on Student-t3 (256x256): SNR=%.4f dB (zero NaNs, GPU==CPU exact)\n", snr8_cpu);

    // 4. Test Diagonal Hessian-Weighted NVFP4 on skewed channel variances (1000x dynamic range)
    std::vector<float> h_skew(K);
    for (int k = 0; k < K; ++k) {
        // 2 salient channels per 16-block have 1000x larger H_jj than the other 14 channels
        h_skew[k] = ((k % 16) < 2) ? 1000.0f : 1.0f;
    }
    normalize_h_diag_host(h_skew, 1, K, 0.01f);

    auto eval_h_snr_cpu = [&](const std::vector<uint8_t>& q, const std::vector<uint8_t>& sf, float g_val,
                              const std::vector<float>& h_vec) -> double {
        double hw2 = 0.0, he2 = 0.0;
        for (int r = 0; r < N; ++r) {
            for (int j = 0; j < K / 16; ++j) {
                uint64_t soff = q4gb10_nvfp4_scale_offset((uint64_t)r, (uint64_t)j, (uint64_t)(K / 16));
                double gs = (double)g_val * (double)h_ue4m3[sf[soff]];
                for (int p = 0; p < 8; ++p) {
                    uint8_t b = q[(size_t)r * (K / 2) + j * 8 + p];
                    int k0 = j * 16 + 2 * p, k1 = k0 + 1;
                    double w0 = h_f32[(size_t)r * K + k0], w1 = h_f32[(size_t)r * K + k1];
                    double q0 = gs * e2m1_host(b & 0xFu), q1 = gs * e2m1_host(b >> 4);
                    hw2 += (double)h_vec[k0] * w0 * w0 + (double)h_vec[k1] * w1 * w1;
                    he2 += (double)h_vec[k0] * (w0 - q0) * (w0 - q0) + (double)h_vec[k1] * (w1 - q1) * (w1 - q1);
                }
            }
        }
        return 10.0 * log10(hw2 / he2);
    };

    std::vector<uint8_t> q_unw((size_t)N * (K / 2)), sf_unw((size_t)N * (K / 16));
    std::vector<uint8_t> q_hd((size_t)N * (K / 2)), sf_hd((size_t)N * (K / 16));
    std::vector<float> g_unw, g_hd;
    QuantStatsDev st_unw{}, st_hd{};
    bool nf_tmp = false;
    if (!quantize_nvfp4_chunk_on_gpu(ws, h_bf16.data(), 1, N, K, N, K, N, 0, 0, nullptr, nullptr,
                                     g_unw, q_unw.data(), sf_unw.data(), st_unw, nf_tmp) ||
        !quantize_nvfp4_chunk_on_gpu(ws, h_bf16.data(), 1, N, K, N, K, N, 0, 0, nullptr, h_skew.data(),
                                     g_hd, q_hd.data(), sf_hd.data(), st_hd, nf_tmp)) {
        fprintf(stderr, "Self-Test 4 failed during GPU quant\n"); return 1;
    }
    double hsnr_unw = eval_h_snr_cpu(q_unw, sf_unw, g_unw[0], h_skew);
    double hsnr_hd  = eval_h_snr_cpu(q_hd,  sf_hd,  g_hd[0],  h_skew);
    double hsnr_hd_gpu = 10.0 * log10(st_hd.sum_hw2 / st_hd.sum_herr2);
    if (fabs(hsnr_hd - hsnr_hd_gpu) > 1e-4 || hsnr_hd <= hsnr_unw + 1.5) {
        fprintf(stderr, "Self-Test 4 H-diag check failed: unw=%.4f hd=%.4f gpu=%.4f\n",
                hsnr_unw, hsnr_hd, hsnr_hd_gpu);
        return 1;
    }
    printf("[Self-Test 4] NVFP4 H-diag (1000x skew): H-SNR %.4f -> %.4f dB (+%.2f dB, GPU==CPU exact)\n",
           hsnr_unw, hsnr_hd, hsnr_hd - hsnr_unw);

    // 5. Test Block-16-Ordered Reverse-Cholesky GPTQ on correlated input Hessian H = X^T X
    const int T_syn = 512;
    std::vector<float> X_syn((size_t)T_syn * K);
    // Low-rank + noise correlated activations (realistic transformer activation spectrum)
    std::vector<float> lat((size_t)T_syn * 32);
    std::vector<float> proj((size_t)32 * K);
    for (auto& v : lat) v = nd(rng);
    for (auto& v : proj) v = nd(rng);
    for (int t = 0; t < T_syn; ++t) {
        for (int k = 0; k < K; ++k) {
            float s = 0.0f;
            for (int r = 0; r < 32; ++r) s += lat[(size_t)t * 32 + r] * proj[(size_t)r * K + k];
            X_syn[(size_t)t * K + k] = (s * 0.25f + 0.1f * nd(rng)) * (((k % 16) < 2) ? 5.0f : 1.0f);
        }
    }
    std::vector<float> H_corr((size_t)K * K, 0.0f);
    for (int r = 0; r < K; ++r) {
        for (int c = r; c < K; ++c) {
            double s = 0.0;
            for (int t = 0; t < T_syn; ++t) s += (double)X_syn[(size_t)t * K + r] * (double)X_syn[(size_t)t * K + c];
            float v = (float)(s / T_syn);
            H_corr[(size_t)r * K + c] = v;
            H_corr[(size_t)c * K + r] = v;
        }
    }
    std::vector<int> perm_b, perm_col;
    std::vector<uint8_t> orig_lane;
    std::vector<float> U_f32;
    if (!compute_gptq_U_on_gpu(ws, H_corr, K, 0.01f, perm_b, orig_lane, perm_col, U_f32)) {
        fprintf(stderr, "Self-Test 5 compute_gptq_U_on_gpu failed\n"); return 1;
    }
    // Verify U^T U * (H_p_norm + 0.01*I) == I
    double d_sum = 0.0;
    for (int k = 0; k < K; ++k) d_sum += H_corr[(size_t)k * K + k];
    double h_scale = (double)K / d_sum;
    double max_inv_err = 0.0;
    for (int i = 0; i < K; ++i) {
        for (int j = 0; j < K; ++j) {
            // (H_p * U^T U)[i, j]: first compute H_inv_ij = sum_k U[k, i] * U[k, j] for first 16 rows
            if (i >= 16) continue;
            double prod = 0.0;
            for (int m = 0; m < K; ++m) {
                double hp_im = (double)H_corr[(size_t)perm_col[i] * K + perm_col[m]] * h_scale + (i == m ? 0.01 : 0.0);
                double hinv_mj = 0.0;
                int kmax = std::min(m, j);
                for (int k = 0; k <= kmax; ++k) hinv_mj += (double)U_f32[(size_t)k * K + m] * (double)U_f32[(size_t)k * K + j];
                prod += hp_im * hinv_mj;
            }
            double err = fabs(prod - (i == j ? 1.0 : 0.0));
            if (err > max_inv_err) max_inv_err = err;
        }
    }
    if (max_inv_err > 1e-3) {
        fprintf(stderr, "Self-Test 5 reverse-Cholesky U^T U * H_p != I (max_err=%g)\n", max_inv_err);
        return 1;
    }

    std::vector<uint8_t> q_gptq((size_t)N * (K / 2)), sf_gptq((size_t)N * (K / 16));
    std::vector<float> g_gptq;
    QuantStatsDev st_gptq{};
    if (!quantize_nvfp4_gptq_chunk_on_gpu(
            ws, h_bf16.data(), 1, N, K, N, K, N, 0, 0, 1.10f,
            perm_b, orig_lane, perm_col, U_f32, true,
            g_gptq, q_gptq.data(), sf_gptq.data(), st_gptq, nf_tmp)) {
        fprintf(stderr, "Self-Test 5 GPTQ GPU quant failed\n"); return 1;
    }
    auto eval_full_H_snr = [&](const std::vector<uint8_t>& q, const std::vector<uint8_t>& sf, float g_val) -> double {
        std::vector<double> Wq((size_t)N * K);
        for (int r = 0; r < N; ++r) {
            for (int j = 0; j < K / 16; ++j) {
                uint64_t soff = q4gb10_nvfp4_scale_offset((uint64_t)r, (uint64_t)j, (uint64_t)(K / 16));
                double gs = (double)g_val * (double)h_ue4m3[sf[soff]];
                for (int p = 0; p < 8; ++p) {
                    uint8_t b = q[(size_t)r * (K / 2) + j * 8 + p];
                    Wq[(size_t)r * K + j * 16 + 2 * p]     = gs * e2m1_host(b & 0xFu);
                    Wq[(size_t)r * K + j * 16 + 2 * p + 1] = gs * e2m1_host(b >> 4);
                }
            }
        }
        double sig = 0.0, err = 0.0;
        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < K; ++c) {
                double dw_h = 0.0, w_h = 0.0;
                for (int m = 0; m < K; ++m) {
                    double hcm = (double)H_corr[(size_t)c * K + m];
                    w_h  += (double)h_f32[(size_t)r * K + m] * hcm;
                    dw_h += ((double)h_f32[(size_t)r * K + m] - Wq[(size_t)r * K + m]) * hcm;
                }
                sig += (double)h_f32[(size_t)r * K + c] * w_h;
                err += ((double)h_f32[(size_t)r * K + c] - Wq[(size_t)r * K + c]) * dw_h;
            }
        }
        return 10.0 * log10(sig / err);
    };
    std::vector<float> h_corr_diag(K);
    for (int k = 0; k < K; ++k) h_corr_diag[k] = H_corr[(size_t)k * K + k];
    normalize_h_diag_host(h_corr_diag, 1, K, 0.01f);
    quantize_nvfp4_chunk_on_gpu(ws, h_bf16.data(), 1, N, K, N, K, N, 0, 0, nullptr, h_corr_diag.data(),
                                g_hd, q_hd.data(), sf_hd.data(), st_hd, nf_tmp);

    double out_unw  = eval_full_H_snr(q_unw,  sf_unw,  g_unw[0]);
    double out_hd   = eval_full_H_snr(q_hd,   sf_hd,   g_hd[0]);
    double out_gptq = eval_full_H_snr(q_gptq, sf_gptq, g_gptq[0]);
    if (out_gptq <= out_hd + 1.0) {
        fprintf(stderr, "Self-Test 5 GPTQ output SNR check failed: unw=%.4f hd=%.4f gptq=%.4f\n",
                out_unw, out_hd, out_gptq);
        return 1;
    }
    printf("[Self-Test 5] Block-16 GPTQ (max_inv_err=%.2e): Out-SNR unw=%.2f -> H-diag=%.2f -> GPTQ=%.2f dB (+%.2f dB)\n",
           max_inv_err, out_unw, out_hd, out_gptq, out_gptq - out_unw);

    // 6. Test Exact Block-16 Coordinate Descent (standalone from MSE AND post-GPTQ refinement)
    std::vector<float> H_reg_st6;
    std::vector<int> blk_order_st6;
    build_normalized_H_reg_host(H_corr, K, 0.01f, H_reg_st6, blk_order_st6);
    ws.ensure_d_H_f32((size_t)K * K);
    CHECK_CUDA(cudaMemcpy(ws.d_H_f32, H_reg_st6.data(), (size_t)K * K * sizeof(float), cudaMemcpyHostToDevice));

    // 6a. Standalone CD from unweighted MSE
    std::vector<uint8_t> q_cd_only((size_t)N * (K / 2)), sf_cd_only((size_t)N * (K / 16));
    std::vector<float> g_cd_only;
    QuantStatsDev st_cd_only{};
    quantize_nvfp4_chunk_on_gpu(ws, h_bf16.data(), 1, N, K, N, K, N, 0, 0, nullptr, nullptr,
                                g_cd_only, q_cd_only.data(), sf_cd_only.data(), st_cd_only, nf_tmp);
    cd_refine_resident_on_gpu(ws, 1, N, K, N, K, N, 0, 0, 3, blk_order_st6, st_cd_only);
    CHECK_CUDA(cudaMemcpy(q_cd_only.data(), ws.d_Q, q_cd_only.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(sf_cd_only.data(), ws.d_sf, sf_cd_only.size(), cudaMemcpyDeviceToHost));
    double out_cd_only = eval_full_H_snr(q_cd_only, sf_cd_only, g_cd_only[0]);

    // 6b. Post-GPTQ CD refinement (starting from q_gptq)
    std::vector<uint8_t> q_gptq_cd((size_t)N * (K / 2)), sf_gptq_cd((size_t)N * (K / 16));
    std::vector<float> g_gptq_cd;
    QuantStatsDev st_gptq_cd{};
    quantize_nvfp4_gptq_chunk_on_gpu(
        ws, h_bf16.data(), 1, N, K, N, K, N, 0, 0, 1.10f,
        perm_b, orig_lane, perm_col, U_f32, true,
        g_gptq_cd, q_gptq_cd.data(), sf_gptq_cd.data(), st_gptq_cd, nf_tmp);
    cd_refine_resident_on_gpu(ws, 1, N, K, N, K, N, 0, 0, 3, blk_order_st6, st_gptq_cd);
    CHECK_CUDA(cudaMemcpy(q_gptq_cd.data(), ws.d_Q, q_gptq_cd.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(sf_gptq_cd.data(), ws.d_sf, sf_gptq_cd.size(), cudaMemcpyDeviceToHost));
    double out_gptq_cd = eval_full_H_snr(q_gptq_cd, sf_gptq_cd, g_gptq_cd[0]);

    if (out_cd_only <= out_hd + 3.0 || out_gptq_cd < out_gptq + 0.1) {
        fprintf(stderr, "Self-Test 6 Block-16 CD failed: hd=%.4f cd_only=%.4f gptq=%.4f gptq+cd=%.4f\n",
                out_hd, out_cd_only, out_gptq, out_gptq_cd);
        return 1;
    }
    printf("[Self-Test 6] Block-16 CD (3 passes): MSE->CD=%.2f dB (+%.2f dB vs H-diag), GPTQ->GPTQ+CD=%.2f->%.2f dB (+%.2f dB)\n",
           out_cd_only, out_cd_only - out_hd, out_gptq, out_gptq_cd, out_gptq_cd - out_gptq);

    // 7. Test Empirical-Bayes Ledoit-Wolf shrinkage PSD & smoothness
    std::vector<float> H_eb_rare, H_eb_rich;
    apply_eb_shrinkage_down_host(H_corr, K, 16.0f, 512.0f, 16.0f, H_eb_rare);
    apply_eb_shrinkage_down_host(H_corr, K, 8192.0f, 512.0f, 16.0f, H_eb_rich);
    std::vector<int> pb7, pc7;
    std::vector<uint8_t> ol7;
    std::vector<float> U7_rare, U7_rich;
    if (!compute_gptq_U_on_gpu(ws, H_eb_rare, K, 0.01f, pb7, ol7, pc7, U7_rare) ||
        !compute_gptq_U_on_gpu(ws, H_eb_rich, K, 0.01f, pb7, ol7, pc7, U7_rich)) {
        fprintf(stderr, "Self-Test 7 EB-shrunk Cholesky failed!\n");
        return 1;
    }
    double off_rare = 0.0, off_rich = 0.0;
    for (int r = 0; r < K; ++r)
        for (int c = 0; c < r; ++c) {
            off_rare += fabs((double)H_eb_rare[(size_t)r * K + c]);
            off_rich += fabs((double)H_eb_rich[(size_t)r * K + c]);
        }
    if (!(off_rare < 0.1 * off_rich)) {
        fprintf(stderr, "Self-Test 7 EB shrinkage ratio invalid: rare=%g rich=%g\n", off_rare, off_rich);
        return 1;
    }
    printf("[Self-Test 7] Empirical-Bayes Ledoit-Wolf shrinkage: PSD PASS (off-diag rare/rich=%.4f)\n",
           off_rare / off_rich);

    printf("=== quant_helper SELF-TEST: ALL PASS ===\n");
    return 0;
}

int main(int argc, char** argv) {
    bool server = false;
    bool self_test = false;
    std::string out_path;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--server") server = true;
        else if (a == "--self-test") self_test = true;
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }
    if (self_test) {
        return run_self_test();
    }
    if (server && !out_path.empty()) {
        return run_server(out_path);
    }
    fprintf(stderr, "Usage:\n  %s --self-test\n  %s --server --out <output.q4gb10>\n", argv[0], argv[0]);
    return 1;
}
