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

__global__ void nvfp4_quant_kernel(
    const uint16_t* __restrict__ src,
    const float* __restrict__ d_g,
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
        // Load 16 BF16 = 32 bytes via 2x uint4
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

        float blk_amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float a = fabsf(w[i]);
            if (a > blk_amax) blk_amax = a;
            my_w2 += (double)w[i] * (double)w[i];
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
            } else {
                // MSE search: full contiguous range covering 0.65*(amax/6) through 1.50*(amax/4) +-2 codes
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
                    sse = fmaf(d0, d0, fmaf(d1, d1, sse));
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
                // Canonicalize -0.0 (0x8) -> +0.0 (0x0)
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
        float om    = __shfl_down_sync(0xFFFFFFFFu, my_max_err, off);
        if (om > my_max_err) my_max_err = om;
        my_zeros   += __shfl_down_sync(0xFFFFFFFFu, my_zeros, off);
        my_maxc    += __shfl_down_sync(0xFFFFFFFFu, my_maxc, off);
        my_clipped += __shfl_down_sync(0xFFFFFFFFu, my_clipped, off);
    }

    __shared__ double s_w2[8];
    __shared__ double s_e2[8];
    __shared__ float  s_me[8];
    __shared__ unsigned long long s_z[8];
    __shared__ unsigned long long s_mc[8];
    __shared__ unsigned long long s_cl[8];

    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) {
        s_w2[wid] = my_w2;
        s_e2[wid] = my_err2;
        s_me[wid] = my_max_err;
        s_z[wid]  = my_zeros;
        s_mc[wid] = my_maxc;
        s_cl[wid] = my_clipped;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int nwarps = blockDim.x >> 5;
        double bw2 = 0.0, be2 = 0.0;
        float bme = 0.0f;
        unsigned long long bz = 0, bmc = 0, bcl = 0;
        for (int i = 0; i < nwarps; ++i) {
            bw2 += s_w2[i];
            be2 += s_e2[i];
            if (s_me[i] > bme) bme = s_me[i];
            bz  += s_z[i];
            bmc += s_mc[i];
            bcl += s_cl[i];
        }
        atomicAdd(&d_stats->sum_w2, bw2);
        atomicAdd(&d_stats->sum_err2, be2);
        atomicMaxFloat(&d_stats->max_abs_err, bme);
        atomicAdd(&d_stats->zero_count, bz);
        atomicAdd(&d_stats->max_code_count, bmc);
        atomicAdd(&d_stats->clipped_count, bcl);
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

    QuantStatsDev* d_stats = nullptr;

    // Reusable host buffers
    std::vector<uint8_t> h_in;
    std::vector<uint8_t> h_Q;
    std::vector<uint8_t> h_sf;

    // Cached open source shard fd
    std::string cached_src_path;
    int cached_src_fd = -1;

    QuantWorkspace() {
        CHECK_CUDA(cudaMalloc(&d_stats, sizeof(QuantStatsDev)));
    }

    ~QuantWorkspace() {
        if (cached_src_fd >= 0) close(cached_src_fd);
        if (d_bf16) cudaFree(d_bf16);
        if (d_Q) cudaFree(d_Q);
        if (d_sf) cudaFree(d_sf);
        if (d_g) cudaFree(d_g);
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

static bool quantize_nvfp4_chunk_on_gpu(
    QuantWorkspace& ws,
    const uint16_t* h_bf16_ptr,
    int E_chunk, int N, int K, int Np, int Kp,
    int src_rows_per_e, int src_row_off,
    int mode,
    const float* fixed_g_host, // if non-null, use these g[0..E_chunk-1] instead of computing amax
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
        ws.d_bf16, ws.d_g, ws.d_Q, ws.d_sf, ws.d_stats,
        E_chunk, N, K, Np, Kp, src_rows_per_e, src_row_off, mode);
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaMemcpy(h_Q_out, ws.d_Q, q_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_sf_out, ws.d_sf, sf_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&out_dev_stats, ws.d_stats, sizeof(QuantStatsDev), cudaMemcpyDeviceToHost));
    return true;
}

static bool handle_nvfp4(
    QuantWorkspace& ws, int out_fd,
    const std::string& src_path, uint64_t src_off,
    int E, int N, int K,
    uint64_t dst_q_off, uint64_t dst_sf_off, uint64_t dst_g_off,
    int mode, QuantStatsHost& st, std::string& err_msg)
{
    int src_fd = ws.open_src(src_path);
    if (src_fd < 0) { err_msg = "failed to open src: " + src_path; return false; }

    const int Np = (int)q4gb10_align_up((uint64_t)N, 128u);
    const int Kp = (int)q4gb10_align_up((uint64_t)K, 64u);
    const int J = Kp / 16;

    st = QuantStatsHost{};
    st.n_elems = (uint64_t)E * (uint64_t)N * (uint64_t)K;

    if (E > 1) {
        // Chunk across experts (keep <= 128 MiB BF16 per chunk)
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
            if (!quantize_nvfp4_chunk_on_gpu(
                    ws, reinterpret_cast<const uint16_t*>(ws.h_in.data()),
                    ec, N, K, Np, Kp, N, 0, mode, nullptr,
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

    // E == 1 (2D matrix, possibly large like lm_head [248320, 2048]):
    // Chunk along N in multiples of 128 rows so 128x4 scale tiles remain contiguous!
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
        if (!quantize_nvfp4_chunk_on_gpu(
                ws, reinterpret_cast<const uint16_t*>(ws.h_in.data()),
                1, N, K, Np, Kp, N, 0, mode, nullptr,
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
        size_t sf_off_bytes = (size_t)r0 * J; // r0 is multiple of 128 -> exact tile boundary!
        if (!quantize_nvfp4_chunk_on_gpu(
                ws, reinterpret_cast<const uint16_t*>(ws.h_in.data()),
                1, rc, K, rcp, Kp, rc, 0, mode, &g_val,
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
    int mode, QuantStatsHost& st_gate, QuantStatsHost& st_up, std::string& err_msg)
{
    int src_fd = ws.open_src(src_path);
    if (src_fd < 0) { err_msg = "failed to open src: " + src_path; return false; }

    const int Np = (int)q4gb10_align_up((uint64_t)N_half, 128u);
    const int Kp = (int)q4gb10_align_up((uint64_t)K, 64u);
    const int J = Kp / 16;

    const size_t src_bytes_per_e = (size_t)(2 * N_half) * (size_t)K * 2;
    const size_t q_slice = (size_t)Np * (size_t)(Kp / 2);
    const size_t sf_slice = (size_t)Np * (size_t)J;

    // 32 experts per chunk = 128 MiB BF16 read ONCE for both gate & up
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

        // Upload BF16 chunk ONCE to GPU
        const size_t bf16_bytes = (size_t)ec * src_bytes_per_e;
        ws.ensure_d_bf16(bf16_bytes);
        ws.ensure_d_Q((size_t)ec * q_slice);
        ws.ensure_d_sf((size_t)ec * sf_slice);
        ws.ensure_d_g((size_t)ec);
        CHECK_CUDA(cudaMemcpy(ws.d_bf16, ws.h_in.data(), bf16_bytes, cudaMemcpyHostToDevice));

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
                ws.d_bf16, ws.d_g, ws.d_Q, ws.d_sf, ws.d_stats,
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
                if (dst.max_abs_err > st_gate.max_abs_err) st_gate.max_abs_err = dst.max_abs_err;
                st_gate.zero_count += dst.zero_count;
                st_gate.max_code_count += dst.max_code_count;
                st_gate.clipped_count += dst.clipped_count;
            } else {
                for (int i = 0; i < ec; ++i) h_g_up[e0 + i] = cg[i];
                crc_q_up = crc32_update(crc_q_up, ws.h_Q.data(), (size_t)ec * q_slice);
                st_up.sum_w2 += dst.sum_w2;
                st_up.sum_err2 += dst.sum_err2;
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
    char buf[512];
    snprintf(buf, sizeof(buf),
             "{\"crc32\":%u,\"sum_w2\":%.17g,\"sum_err2\":%.17g,\"max_abs_err\":%.9g,"
             "\"zero_count\":%llu,\"max_code_count\":%llu,\"clipped_count\":%llu,"
             "\"n_elems\":%llu,\"g_min\":%.9g,\"g_max\":%.9g}",
             st.crc32, st.sum_w2, st.sum_err2, (double)st.max_abs_err,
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
                                   dst_q_off, dst_sf_off, dst_g_off, mode, st, err);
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
                                         gq, gsf, gg, uq, usf, ug, mode, st_g, st_u, err);
            if (ok) {
                printf("{\"ok\":true,\"gate\":%s,\"up\":%s}\n",
                       format_stats_json(st_g).c_str(), format_stats_json(st_u).c_str());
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
            ws, h_bf16.data(), 1, N, K, N, K, N, 0, modes[m], nullptr,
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
