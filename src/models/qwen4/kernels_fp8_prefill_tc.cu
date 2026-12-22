/*
 * Clean-Room MIT SM121 (NVIDIA Blackwell GB10, sm_121a) TMA + QMMA.16832
 * FP8 E4M3 Dense Prefill GEMM Suite for Qwen4-35B-A3B.
 *
 * Key Architectural Features:
 *   - Hardware 2D TMA (cp.async.bulk.tensor.2d) with SWIZZLE_64B / SWIZZLE_128B
 *     resolved lazily via cudaGetDriverEntryPointByVersion (ZERO -lcuda dependency).
 *   - Multi-stage (2/3/4-stage) mbarrier ring buffer with ZERO WAR/WAW/RAW hazards.
 *   - Software-pipelined bank-conflict-free ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16
 *     overlapping A/B fragment reloads across k-substeps with mma.sync.aligned.m16n8k32.
 *   - L2-coherent serpentine CTA swizzle + matched L2::cache_hint (evict_last on pinned
 *     stationary operand, evict_first on streaming operand) tuned for 48-SM GB10 (24 MiB L2).
 *   - Inline FP32 register epilogue applying a_scale[m] * b_scale[n] * extra_scale
 *     with 128-bit coalesced BF16/FP16/FP32 stores (streaming st.cs for large >20 MiB outputs).
 *   - Single-kernel fused AND Split-K HC Down (GEMM + scale/hc + SiLU + per-token E4M3 quantize).
 *   - Single-kernel fused MoE Shared Gate+Up+SwiGLU+FP8 Quantize (reads X_fp8 1.00x, zero
 *     intermediate BF16 writes!).
 *   - 100% STACK:0 LOCAL:0, CALL.REL == 0 (inline PTX ex2/rcp fast_silu, 2D grid dividers).
 */

#include "kernels_fp8_prefill_tc.h"
#include "core/sm121_primitives.cuh"

#include <cuda.h>
#include <cudaTypedefs.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>

namespace qwen4 {

using sparkles::sm121::l2_discard_128b;
using sparkles::sm121::l2_evict_first_policy;
using sparkles::sm121::mma_m16n8k32_e4m3_f32;

namespace {

/* ============================================================================
 * 1. Device PTX Primitives (Zero CALL.REL, Zero Spills)
 * ============================================================================ */

__device__ __forceinline__ void fp8_st_cs_u4(void* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ uint64_t fp8_l2_evict_last_policy() {
    unsigned long long pol = 0;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
#endif
    return static_cast<uint64_t>(pol);
}

/* Overflow-safe inline PTX fast SiLU (ZERO CALL.REL, < 1e-6 rel error vs IEEE expf). */
__device__ __forceinline__ float fp8_fast_silu_f32(float x) {
    constexpr float kNegLog2E = -1.4426950408889634f;
    const float ax = fabsf(x);
    float e;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(ax * kNegLog2E));
    float inv;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(1.0f + e));
    const float sig = (x >= 0.0f) ? inv : (e * inv);
    return x * sig;
}

__device__ __forceinline__ float fp8_fast_rcp_f32(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void fp8_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr)
{
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
__device__ __forceinline__ void fp8_mbar_init(uint64_t* m, uint32_t cnt) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(m));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(s), "r"(cnt) : "memory");
}

__device__ __forceinline__ void fp8_mbar_expect_tx(uint64_t* m, uint32_t bytes) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(m));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(s), "r"(bytes) : "memory");
}

__device__ __forceinline__ void fp8_mbar_wait(uint64_t* m, uint32_t phase) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(m));
    asm volatile(
        "{\n\t.reg .pred p;\n\t"
        "L_FP8TC_MBW_%=:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
        "@!p bra L_FP8TC_MBW_%=;\n\t}\n"
        :: "r"(s), "r"(phase) : "memory");
}

__device__ __forceinline__ void fp8_tma_load_2d(
    void* smem_dst, const CUtensorMap* tmap, uint64_t* mbar, int32_t c0, int32_t c1)
{
    const uint32_t ds = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const uint32_t ms = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];\n"
        :: "r"(ds), "l"(tmap), "r"(c0), "r"(c1), "r"(ms) : "memory");
}

__device__ __forceinline__ void fp8_tma_load_2d_hint(
    void* smem_dst, const CUtensorMap* tmap, uint64_t* mbar, int32_t c0, int32_t c1, uint64_t hint)
{
#if SPARKLES_HAS_L2_CACHE_HINT
    const uint32_t ds = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const uint32_t ms = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1, {%2, %3}], [%4], %5;\n"
        :: "r"(ds), "l"(tmap), "r"(c0), "r"(c1), "r"(ms), "l"(hint) : "memory");
#else
    (void)hint;
    fp8_tma_load_2d(smem_dst, tmap, mbar, c0, c1);
#endif
}
#endif

__device__ __forceinline__ uint8_t fp8_f32_to_e4m3_rn(float v) {
    uint16_t h;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(h) : "f"(v));
    return static_cast<uint8_t>(h & 0xFFu);
}

template <uint32_t BK>
__device__ __forceinline__ uint32_t swiz_u4(uint32_t row, uint32_t c16) {
    if constexpr (BK == 64u) {
        return c16 ^ ((row >> 1) & 3u);
    } else {
        return c16 ^ (row & 7u);
    }
}

__device__ __forceinline__ void cta_swizzle_l2_coherent(
    uint32_t m_tiles, uint32_t n_tiles, uint32_t M, uint32_t N, uint32_t K,
    uint32_t l2_hints, uint32_t& bm_idx, uint32_t& bn_idx)
{
    const uint32_t flat = blockIdx.y * n_tiles + blockIdx.x;
    const bool w_stationary = (l2_hints == 2u) || (l2_hints == 0u && N < M);

    if (w_stationary) {
        /* When streaming X (l2_hints==2) and W fits in L2 (<=12 MiB), span all n_tiles so X is read 1.00x.
         * When both operands fit in L2 (l2_hints==0), cap group at 8 to prevent L2 partition hotspots! */
        const uint64_t w_bytes = static_cast<uint64_t>(N) * K;
        const uint32_t grp_n = (l2_hints == 2u && w_bytes <= 12ull * 1024ull * 1024ull)
                               ? n_tiles
                               : ((n_tiles < 8u) ? n_tiles : 8u);
        const uint32_t g_n = (grp_n == 0u) ? 1u : grp_n;
        const uint32_t tiles_per_grp = m_tiles * g_n;
        const uint32_t grp_id = flat / tiles_per_grp;
        const uint32_t rem    = flat - grp_id * tiles_per_grp;
        const uint32_t n_base = grp_id * g_n;
        const uint32_t grp_w  = (n_tiles - n_base < g_n) ? (n_tiles - n_base) : g_n;
        const uint32_t m_step = rem / grp_w;
        const uint32_t n_off  = rem - m_step * grp_w;
        bn_idx = n_base + n_off;
        bm_idx = (grp_id & 1u) ? (m_tiles - 1u - m_step) : m_step;
    } else {
        /* When streaming W (l2_hints==1) and X fits in L2 (<=12 MiB), span all m_tiles so W is read 1.00x.
         * When both operands fit in L2 (l2_hints==0), cap group at 8 to prevent L2 partition hotspots! */
        const uint64_t x_bytes = static_cast<uint64_t>(M) * K;
        const uint32_t grp_m = (l2_hints == 1u && x_bytes <= 12ull * 1024ull * 1024ull)
                               ? m_tiles
                               : ((m_tiles < 8u) ? m_tiles : 8u);
        const uint32_t g_m = (grp_m == 0u) ? 1u : grp_m;
        const uint32_t tiles_per_grp = n_tiles * g_m;
        const uint32_t grp_id = flat / tiles_per_grp;
        const uint32_t rem    = flat - grp_id * tiles_per_grp;
        const uint32_t m_base = grp_id * g_m;
        const uint32_t grp_h  = (m_tiles - m_base < g_m) ? (m_tiles - m_base) : g_m;
        const uint32_t n_step = rem / grp_h;
        const uint32_t m_off  = rem - n_step * grp_h;
        bm_idx = m_base + m_off;
        bn_idx = (grp_id & 1u) ? (n_tiles - 1u - n_step) : n_step;
    }
}

/* ============================================================================
 * 2. Zero-lcuda Lazy TMA Encoder + Thread-Local Descriptor Cache
 * ============================================================================ */

struct TmaEncoderRuntime {
    std::mutex                        mu;
    PFN_cuTensorMapEncodeTiled_v12000 pfn_encode = nullptr;
    bool                              probed     = false;

    static TmaEncoderRuntime& instance() {
        static TmaEncoderRuntime rt;
        return rt;
    }

    PFN_cuTensorMapEncodeTiled_v12000 get_encoder() {
        std::lock_guard<std::mutex> lk(mu);
        if (!probed) {
            probed = true;
            void* fn = nullptr;
            cudaDriverEntryPointQueryResult qres = cudaDriverEntryPointSymbolNotFound;
            if (cudaGetDriverEntryPointByVersion(
                    "cuTensorMapEncodeTiled", &fn, 12000u, cudaEnableDefault, &qres) == cudaSuccess &&
                qres == cudaDriverEntryPointSuccess && fn != nullptr) {
                pfn_encode = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
            }
        }
        return pfn_encode;
    }
};

struct TmaCacheEntry {
    const void* ptr        = nullptr;
    uint32_t    rows       = 0u;
    uint32_t    cols       = 0u;
    uint32_t    box_cols   = 0u;
    uint32_t    box_rows   = 0u;
    uint32_t    l2_promo   = 0u;
    bool        valid      = false;
    CUtensorMap tmap{};
};

static bool encode_tma_2d_u8_cached(
    CUtensorMap& out_tm,
    const void* ptr,
    uint32_t rows,
    uint32_t cols,
    uint32_t box_cols,
    uint32_t box_rows,
    CUtensorMapL2promotion l2_promo = CU_TENSOR_MAP_L2_PROMOTION_L2_128B)
{
    if (ptr == nullptr || rows == 0u || cols == 0u) return false;
    if ((reinterpret_cast<uintptr_t>(ptr) & 15u) != 0u || (cols & 15u) != 0u) return false;

    static constexpr uint32_t kCacheSize = 64u;
    thread_local TmaCacheEntry cache[kCacheSize];

    const uintptr_t p_bits = reinterpret_cast<uintptr_t>(ptr);
    const uint32_t slot = static_cast<uint32_t>(
        ((p_bits >> 8) ^ (p_bits >> 17) ^ (static_cast<uintptr_t>(rows) * 131u) ^
         (static_cast<uintptr_t>(cols) * 17u) ^ (static_cast<uintptr_t>(box_cols) << 3) ^
         box_rows ^ static_cast<uint32_t>(l2_promo)) & (kCacheSize - 1u));

    TmaCacheEntry& e = cache[slot];
    if (e.valid && e.ptr == ptr && e.rows == rows && e.cols == cols &&
        e.box_cols == box_cols && e.box_rows == box_rows &&
        e.l2_promo == static_cast<uint32_t>(l2_promo)) {
        out_tm = e.tmap;
        return true;
    }

    auto fn = TmaEncoderRuntime::instance().get_encoder();
    if (!fn) return false;

    const cuuint64_t gdim[2] = {static_cast<cuuint64_t>(cols), static_cast<cuuint64_t>(rows)};
    const cuuint64_t gstr[1] = {static_cast<cuuint64_t>(cols)};
    const cuuint32_t bdim[2] = {box_cols, box_rows};
    const cuuint32_t estr[2] = {1u, 1u};
    const CUtensorMapSwizzle swiz =
        (box_cols == 128u) ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B;

    CUtensorMap tm{};
    if (fn(&tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2u, const_cast<void*>(ptr),
           gdim, gstr, bdim, estr,
           CU_TENSOR_MAP_INTERLEAVE_NONE, swiz,
           l2_promo, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        return false;
    }

    e.ptr      = ptr;
    e.rows     = rows;
    e.cols     = cols;
    e.box_cols = box_cols;
    e.box_rows = box_rows;
    e.l2_promo = static_cast<uint32_t>(l2_promo);
    e.tmap     = tm;
    e.valid    = true;
    out_tm     = tm;
    return true;
}

template <auto KernelFn>
static bool ensure_kernel_smem(uint32_t smem_bytes, bool max_carveout = true) {
    static std::once_flag once;
    static bool ok = false;
    std::call_once(once, [&]() {
        bool good = true;
        if (smem_bytes > 48u * 1024u) {
            good = (cudaFuncSetAttribute(
                        KernelFn,
                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                        static_cast<int>(smem_bytes)) == cudaSuccess);
        }
        if (good && max_carveout) {
            cudaFuncSetAttribute(
                KernelFn,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                cudaSharedmemCarveoutMaxShared);
        }
        ok = good;
    });
    return ok;
}

/* ============================================================================
 * 3. Software-Pipelined Warp Compute Body (Zero-Stall ldmatrix Across ks!)
 * ============================================================================ */

template <uint32_t BM, uint32_t BN, uint32_t BK, uint32_t kMT>
__device__ __forceinline__ void warp_qmma_stage(
    float (&d0)[kMT][8], float (&d1)[kMT][8], float (&d2)[kMT][8], float (&d3)[kMT][8],
    const uint4 (&s_A)[BM][BK >> 4],
    const uint4 (&s_B)[BN][BK >> 4],
    uint32_t a_row_base, uint32_t ldm_a_c16,
    uint32_t b_row_base, uint32_t ldm_b_c16)
{
    constexpr uint32_t kKSteps = BK >> 5;
    uint32_t a0[kMT], a1[kMT], a2[kMT], a3[kMT];
    uint32_t b0, b1, b2, b3;

    #pragma unroll
    for (uint32_t im = 0u; im < kMT; ++im) {
        const uint32_t ar = a_row_base + im * 16u;
        fp8_ldmatrix_x4(a0[im], a1[im], a2[im], a3[im], &s_A[ar][swiz_u4<BK>(ar, ldm_a_c16)]);
    }
    fp8_ldmatrix_x4(b0, b1, b2, b3, &s_B[b_row_base][swiz_u4<BK>(b_row_base, ldm_b_c16)]);

    #pragma unroll
    for (uint32_t ks = 0u; ks < kKSteps; ++ks) {
        const uint32_t bc = ks * 2u + ldm_b_c16;
        const uint32_t ac_next = (ks + 1u) * 2u + ldm_a_c16;
        const uint32_t bc_next = (ks + 1u) * 2u + ldm_b_c16;

        #pragma unroll
        for (uint32_t ip = 0u; ip < 3u; ++ip) {
            uint32_t bn0_r, bn1_r, bn2_r, bn3_r;
            const uint32_t br_next = b_row_base + (ip + 1u) * 16u;
            fp8_ldmatrix_x4(bn0_r, bn1_r, bn2_r, bn3_r, &s_B[br_next][swiz_u4<BK>(br_next, bc)]);
            #pragma unroll
            for (uint32_t im = 0u; im < kMT; ++im) {
                mma_m16n8k32_e4m3_f32(d0[im][ip * 2u],      d1[im][ip * 2u],
                                      d2[im][ip * 2u],      d3[im][ip * 2u],
                                      a0[im], a1[im], a2[im], a3[im], b0, b1);
                mma_m16n8k32_e4m3_f32(d0[im][ip * 2u + 1u], d1[im][ip * 2u + 1u],
                                      d2[im][ip * 2u + 1u], d3[im][ip * 2u + 1u],
                                      a0[im], a1[im], a2[im], a3[im], b2, b3);
            }
            b0 = bn0_r; b1 = bn1_r; b2 = bn2_r; b3 = bn3_r;
        }

        uint32_t b_next0 = 0u, b_next1 = 0u, b_next2 = 0u, b_next3 = 0u;
        if (ks + 1u < kKSteps) {
            fp8_ldmatrix_x4(b_next0, b_next1, b_next2, b_next3,
                            &s_B[b_row_base][swiz_u4<BK>(b_row_base, bc_next)]);
        }
        #pragma unroll
        for (uint32_t im = 0u; im < kMT; ++im) {
            mma_m16n8k32_e4m3_f32(d0[im][6], d1[im][6], d2[im][6], d3[im][6],
                                  a0[im], a1[im], a2[im], a3[im], b0, b1);
            mma_m16n8k32_e4m3_f32(d0[im][7], d1[im][7], d2[im][7], d3[im][7],
                                  a0[im], a1[im], a2[im], a3[im], b2, b3);
            if (ks + 1u < kKSteps) {
                const uint32_t ar = a_row_base + im * 16u;
                fp8_ldmatrix_x4(a0[im], a1[im], a2[im], a3[im], &s_A[ar][swiz_u4<BK>(ar, ac_next)]);
            }
        }
        b0 = b_next0; b1 = b_next1; b2 = b_next2; b3 = b_next3;
    }
}

/* ============================================================================
 * 4. Core Templated SM121 TMA + QMMA.16832 FP8 GEMM Kernel
 * ============================================================================ */

template <
    uint32_t BM,
    uint32_t BN,
    uint32_t BK,
    uint32_t WM_WARPS,
    uint32_t WN_WARPS,
    uint32_t STAGES,
    uint32_t MIN_BLOCKS,
    uint32_t OUT_MODE,
    bool     ST_CS>
__global__ void __launch_bounds__(WM_WARPS * WN_WARPS * 32u, MIN_BLOCKS)
k_fp8_prefill_qmma_tma(
    const __grid_constant__ CUtensorMap tmapA,
    const __grid_constant__ CUtensorMap tmapB,
    void* __restrict__ Y_out,
    const float* __restrict__ a_scale,
    const float* __restrict__ b_scale,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float extra_scale,
    uint32_t split_k,
    uint32_t use_l2_hints)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    static_assert(BK == 64u || BK == 128u, "BK must be 64 or 128");
    static_assert(BN / WN_WARPS == 64u, "Each warp covers 64 N-cols");
    static_assert(BM % (WM_WARPS * 16u) == 0u, "BM must be a multiple of WM_WARPS*16");
    static_assert(STAGES >= 2u && STAGES <= 4u, "STAGES must be 2..4");

    constexpr uint32_t kThreads     = WM_WARPS * WN_WARPS * 32u;
    constexpr uint32_t kWM          = BM / WM_WARPS;
    constexpr uint32_t kMT          = kWM / 16u;
    constexpr uint32_t kC16         = BK >> 4;
    constexpr uint32_t kTxBytes     = (BM + BN) * BK;
    constexpr uint32_t kOutStride16 = BN + 8u;
    constexpr uint32_t kEpF32Rows   = (BM >= 32u) ? (BM / 2u) : BM;
    constexpr uint32_t kEpF32Passes = BM / kEpF32Rows;
    constexpr uint32_t kOutStride32 = BN + 4u;

    const uint32_t n_tiles = gridDim.x;
    const uint32_t m_tiles = gridDim.y;
    const uint32_t sk_idx  = (OUT_MODE == 3u) ? blockIdx.z : 0u;

    uint32_t bm_idx = 0u, bn_idx = 0u;
    cta_swizzle_l2_coherent(m_tiles, n_tiles, M, N, K, use_l2_hints, bm_idx, bn_idx);

    const uint32_t bm0  = bm_idx * BM;
    const uint32_t bn0  = bn_idx * BN;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp / WN_WARPS;
    const uint32_t wn   = warp - wm * WN_WARPS;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint32_t total_kt = K / BK;
    uint32_t k_beg = 0u;
    uint32_t k_end = total_kt;
    if constexpr (OUT_MODE == 3u) {
        const uint32_t base_kt = total_kt / split_k;
        const uint32_t rem_kt  = total_kt - base_kt * split_k;
        k_beg = sk_idx * base_kt + ((sk_idx < rem_kt) ? sk_idx : rem_kt);
        k_end = k_beg + base_kt + ((sk_idx < rem_kt) ? 1u : 0u);
    }
    const uint32_t n_kt = (k_end > k_beg) ? (k_end - k_beg) : 0u;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4 s_A[STAGES][BM][kC16];
                alignas(128) uint4 s_B[STAGES][BN][kC16];
            } p;
            struct {
                alignas(128) uint16_t s_out16[BM][kOutStride16];
                alignas(16)  float    s_asc[BM];
                alignas(16)  float    s_bsc[BN];
            } e16;
            struct {
                alignas(128) float s_out32[kEpF32Rows][kOutStride32];
                alignas(16)  float s_asc[BM];
                alignas(16)  float s_bsc[BN];
            } e32;
        } u;
        uint64_t mb[STAGES];
    };
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    const bool     use_h = (use_l2_hints != 0u);
    const uint64_t h_ef  = (tid == 0u && use_h) ? l2_evict_first_policy() : 0ull;
    const uint64_t h_el  = (tid == 0u && use_h) ? fp8_l2_evict_last_policy() : 0ull;

    if (tid == 0u) {
        #pragma unroll
        for (uint32_t s = 0u; s < STAGES; ++s) {
            fp8_mbar_init(&sm.mb[s], 1u);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    auto issue_stage = [&](uint32_t st, uint32_t kt) {
        if (tid == 0u) {
            fp8_mbar_expect_tx(&sm.mb[st], kTxBytes);
            const int32_t kc = static_cast<int32_t>(kt * BK);
            if (use_h) {
                const uint64_t hA = (use_l2_hints == 2u) ? h_ef : h_el;
                const uint64_t hB = (use_l2_hints == 2u) ? h_el : h_ef;
                fp8_tma_load_2d_hint(&sm.u.p.s_A[st][0][0], &tmapA, &sm.mb[st], kc, static_cast<int32_t>(bm0), hA);
                if constexpr (BM == 256u) {
                    fp8_tma_load_2d_hint(&sm.u.p.s_A[st][128][0], &tmapA, &sm.mb[st], kc, static_cast<int32_t>(bm0 + 128u), hA);
                }
                fp8_tma_load_2d_hint(&sm.u.p.s_B[st][0][0], &tmapB, &sm.mb[st], kc, static_cast<int32_t>(bn0), hB);
                if constexpr (BN == 256u) {
                    fp8_tma_load_2d_hint(&sm.u.p.s_B[st][128][0], &tmapB, &sm.mb[st], kc, static_cast<int32_t>(bn0 + 128u), hB);
                }
            } else {
                fp8_tma_load_2d(&sm.u.p.s_A[st][0][0], &tmapA, &sm.mb[st], kc, static_cast<int32_t>(bm0));
                if constexpr (BM == 256u) {
                    fp8_tma_load_2d(&sm.u.p.s_A[st][128][0], &tmapA, &sm.mb[st], kc, static_cast<int32_t>(bm0 + 128u));
                }
                fp8_tma_load_2d(&sm.u.p.s_B[st][0][0], &tmapB, &sm.mb[st], kc, static_cast<int32_t>(bn0));
                if constexpr (BN == 256u) {
                    fp8_tma_load_2d(&sm.u.p.s_B[st][128][0], &tmapB, &sm.mb[st], kc, static_cast<int32_t>(bn0 + 128u));
                }
            }
        }
    };

    const uint32_t preload = (n_kt < (STAGES - 1u)) ? n_kt : (STAGES - 1u);
    #pragma unroll
    for (uint32_t s = 0u; s < STAGES - 1u; ++s) {
        if (s < preload) {
            issue_stage(s, k_beg + s);
        }
    }

    float d0[kMT][8], d1[kMT][8], d2[kMT][8], d3[kMT][8];
    #pragma unroll
    for (uint32_t im = 0u; im < kMT; ++im) {
        #pragma unroll
        for (uint32_t in = 0u; in < 8u; ++in) {
            d0[im][in] = 0.0f;
            d1[im][in] = 0.0f;
            d2[im][in] = 0.0f;
            d3[im][in] = 0.0f;
        }
    }

    const bool     wm_active  = (bm0 + wm * kWM < M);
    const uint32_t ldm_a_roff = ((lane >> 3) & 1u) * 8u + (lane & 7u);
    const uint32_t ldm_a_c16  = lane >> 4;
    const uint32_t ldm_b_roff = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_b_c16  = (lane >> 3) & 1u;
    const uint32_t a_row_base = wm * kWM + ldm_a_roff;
    const uint32_t b_row_base = wn * 64u + ldm_b_roff;

    uint32_t st_cur = 0u;
    uint32_t st_iss = (STAGES - 1u);
    uint32_t phase  = 0u;

    for (uint32_t iter = 0u; iter < n_kt; ++iter) {
        if (iter + (STAGES - 1u) < n_kt) {
            issue_stage(st_iss, k_beg + iter + (STAGES - 1u));
        }
        fp8_mbar_wait(&sm.mb[st_cur], phase);

        if (wm_active) {
            warp_qmma_stage<BM, BN, BK, kMT>(
                d0, d1, d2, d3,
                sm.u.p.s_A[st_cur], sm.u.p.s_B[st_cur],
                a_row_base, ldm_a_c16, b_row_base, ldm_b_c16);
        }

        __syncthreads();
        st_iss = st_cur;
        ++st_cur;
        if (st_cur == STAGES) {
            st_cur = 0u;
            phase ^= 1u;
        }
    }

    if constexpr (OUT_MODE == 0u || OUT_MODE == 1u) {
        static_assert(sizeof(sm.u.e16) <= sizeof(sm.u.p), "e16 epilogue exceeds pipeline SMEM");

        for (uint32_t i = tid; i < BM; i += kThreads) {
            const float asc = (a_scale != nullptr && bm0 + i < M) ? __ldg(a_scale + bm0 + i) : 1.0f;
            sm.u.e16.s_asc[i] = asc * extra_scale;
        }
        for (uint32_t i = tid; i < BN; i += kThreads) {
            sm.u.e16.s_bsc[i] = (b_scale != nullptr && bn0 + i < N) ? __ldg(b_scale + bn0 + i) : 1.0f;
        }
        __syncthreads();

        if (wm_active) {
            #pragma unroll
            for (uint32_t im = 0u; im < kMT; ++im) {
                const uint32_t r0 = wm * kWM + im * 16u + gid;
                const uint32_t r1 = r0 + 8u;
                const float sa0 = sm.u.e16.s_asc[r0];
                const float sa1 = sm.u.e16.s_asc[r1];
                #pragma unroll
                for (uint32_t in = 0u; in < 8u; ++in) {
                    const uint32_t c0 = wn * 64u + in * 8u + tid4 * 2u;
                    const float sb0 = sm.u.e16.s_bsc[c0];
                    const float sb1 = sm.u.e16.s_bsc[c0 + 1u];
                    const float v0 = d0[im][in] * (sa0 * sb0);
                    const float v1 = d1[im][in] * (sa0 * sb1);
                    const float v2 = d2[im][in] * (sa1 * sb0);
                    const float v3 = d3[im][in] * (sa1 * sb1);
                    if constexpr (OUT_MODE == 0u) {
                        const __nv_bfloat162 p0 = __float22bfloat162_rn(make_float2(v0, v1));
                        const __nv_bfloat162 p1 = __float22bfloat162_rn(make_float2(v2, v3));
                        *reinterpret_cast<uint32_t*>(&sm.u.e16.s_out16[r0][c0]) = *reinterpret_cast<const uint32_t*>(&p0);
                        *reinterpret_cast<uint32_t*>(&sm.u.e16.s_out16[r1][c0]) = *reinterpret_cast<const uint32_t*>(&p1);
                    } else {
                        const __half2 p0 = __float22half2_rn(make_float2(v0, v1));
                        const __half2 p1 = __float22half2_rn(make_float2(v2, v3));
                        *reinterpret_cast<uint32_t*>(&sm.u.e16.s_out16[r0][c0]) = *reinterpret_cast<const uint32_t*>(&p0);
                        *reinterpret_cast<uint32_t*>(&sm.u.e16.s_out16[r1][c0]) = *reinterpret_cast<const uint32_t*>(&p1);
                    }
                }
            }
        }
        __syncthreads();

        uint16_t* Y16 = reinterpret_cast<uint16_t*>(Y_out);
        const bool y_aligned = ((reinterpret_cast<uintptr_t>(Y16) & 15u) == 0u) && ((N & 7u) == 0u);
        constexpr uint32_t kColsU4 = BN >> 3;
        constexpr uint32_t kTotU4  = BM * kColsU4;
        for (uint32_t idx = tid; idx < kTotU4; idx += kThreads) {
            const uint32_t r_loc = idx / kColsU4;
            const uint32_t c8    = idx - r_loc * kColsU4;
            const uint32_t gm    = bm0 + r_loc;
            const uint32_t gn    = bn0 + c8 * 8u;
            if (gm < M) {
                if (y_aligned && gn + 8u <= N) {
                    const uint4 v = *reinterpret_cast<const uint4*>(&sm.u.e16.s_out16[r_loc][c8 * 8u]);
                    uint16_t* dst = Y16 + static_cast<size_t>(gm) * N + gn;
                    if constexpr (ST_CS) {
                        fp8_st_cs_u4(dst, v);
                    } else {
                        *reinterpret_cast<uint4*>(dst) = v;
                    }
                } else if (gn < N) {
                    #pragma unroll 1
                    for (uint32_t j = 0u; j < 8u && gn + j < N; ++j) {
                        Y16[static_cast<size_t>(gm) * N + gn + j] = sm.u.e16.s_out16[r_loc][c8 * 8u + j];
                    }
                }
            }
        }
    } else {
        static_assert(sizeof(sm.u.e32) <= sizeof(sm.u.p), "e32 epilogue exceeds pipeline SMEM");

        if constexpr (OUT_MODE == 2u) {
            for (uint32_t i = tid; i < BM; i += kThreads) {
                const float asc = (a_scale != nullptr && bm0 + i < M) ? __ldg(a_scale + bm0 + i) : 1.0f;
                sm.u.e32.s_asc[i] = asc * extra_scale;
            }
            for (uint32_t i = tid; i < BN; i += kThreads) {
                sm.u.e32.s_bsc[i] = (b_scale != nullptr && bn0 + i < N) ? __ldg(b_scale + bn0 + i) : 1.0f;
            }
            __syncthreads();
        }

        float* Y32 = reinterpret_cast<float*>(Y_out);
        if constexpr (OUT_MODE == 3u) {
            Y32 += static_cast<size_t>(sk_idx) * static_cast<size_t>(M) * static_cast<size_t>(N);
        }
        const bool y_aligned = ((reinterpret_cast<uintptr_t>(Y32) & 15u) == 0u) && ((N & 3u) == 0u);
        constexpr uint32_t kColsF4 = BN >> 2;
        constexpr uint32_t kTotF4  = kEpF32Rows * kColsF4;

        #pragma unroll
        for (uint32_t half = 0u; half < kEpF32Passes; ++half) {
            const uint32_t row_lo = half * kEpF32Rows;
            const uint32_t row_hi = row_lo + kEpF32Rows;
            if (wm_active) {
                #pragma unroll
                for (uint32_t im = 0u; im < kMT; ++im) {
                    const uint32_t r_tile = wm * kWM + im * 16u;
                    if (r_tile >= row_lo && r_tile < row_hi) {
                        const uint32_t r0_g = r_tile + gid;
                        const uint32_t r1_g = r0_g + 8u;
                        const uint32_t r0_s = r0_g - row_lo;
                        const uint32_t r1_s = r1_g - row_lo;
                        const float sa0 = (OUT_MODE == 2u) ? sm.u.e32.s_asc[r0_g] : 1.0f;
                        const float sa1 = (OUT_MODE == 2u) ? sm.u.e32.s_asc[r1_g] : 1.0f;
                        #pragma unroll
                        for (uint32_t in = 0u; in < 8u; ++in) {
                            const uint32_t c0 = wn * 64u + in * 8u + tid4 * 2u;
                            if constexpr (OUT_MODE == 2u) {
                                const float sb0 = sm.u.e32.s_bsc[c0];
                                const float sb1 = sm.u.e32.s_bsc[c0 + 1u];
                                *reinterpret_cast<float2*>(&sm.u.e32.s_out32[r0_s][c0]) =
                                    make_float2(d0[im][in] * (sa0 * sb0), d1[im][in] * (sa0 * sb1));
                                *reinterpret_cast<float2*>(&sm.u.e32.s_out32[r1_s][c0]) =
                                    make_float2(d2[im][in] * (sa1 * sb0), d3[im][in] * (sa1 * sb1));
                            } else {
                                *reinterpret_cast<float2*>(&sm.u.e32.s_out32[r0_s][c0]) =
                                    make_float2(d0[im][in], d1[im][in]);
                                *reinterpret_cast<float2*>(&sm.u.e32.s_out32[r1_s][c0]) =
                                    make_float2(d2[im][in], d3[im][in]);
                            }
                        }
                    }
                }
            }
            __syncthreads();

            for (uint32_t idx = tid; idx < kTotF4; idx += kThreads) {
                const uint32_t r_loc = idx / kColsF4;
                const uint32_t c4    = idx - r_loc * kColsF4;
                const uint32_t gm    = bm0 + row_lo + r_loc;
                const uint32_t gn    = bn0 + c4 * 4u;
                if (gm < M) {
                    if (y_aligned && gn + 4u <= N) {
                        const uint4 v = *reinterpret_cast<const uint4*>(&sm.u.e32.s_out32[r_loc][c4 * 4u]);
                        float* dst = Y32 + static_cast<size_t>(gm) * N + gn;
                        if constexpr (ST_CS) {
                            fp8_st_cs_u4(dst, v);
                        } else {
                            *reinterpret_cast<uint4*>(dst) = v;
                        }
                    } else if (gn < N) {
                        #pragma unroll 1
                        for (uint32_t j = 0u; j < 4u && gn + j < N; ++j) {
                            Y32[static_cast<size_t>(gm) * N + gn + j] = sm.u.e32.s_out32[r_loc][c4 * 4u + j];
                        }
                    }
                }
            }
            if (half + 1u < kEpF32Passes) {
                __syncthreads();
            }
        }
    }
#else
    (void)tmapA; (void)tmapB; (void)Y_out; (void)a_scale; (void)b_scale;
    (void)M; (void)N; (void)K; (void)extra_scale; (void)split_k; (void)use_l2_hints;
#endif
}

/* ============================================================================
 * 5. Single-Kernel Fused HC Down (N == 256, ZERO CALL.REL, ZERO Scratch)
 * ============================================================================ */

template <uint32_t BM, uint32_t BK, uint32_t WM_WARPS, uint32_t STAGES, uint32_t MIN_BLOCKS>
__global__ void __launch_bounds__(WM_WARPS * 4u * 32u, MIN_BLOCKS)
k_fp8_hc_down_fused_single(
    const __grid_constant__ CUtensorMap tmapA,
    const __grid_constant__ CUtensorMap tmapB,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scale,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    uint32_t M,
    uint32_t Tp,
    uint32_t K,
    float inv_hc)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    static_assert(BM == 16u || BM == 32u || BM == 48u, "BM must be 16, 32, or 48");
    static_assert(BM / WM_WARPS == 16u, "Each M-warp handles 16 rows");
    static_assert(BK == 64u || BK == 128u, "BK must be 64 or 128");

    constexpr uint32_t BN       = 256u;
    constexpr uint32_t kThreads = WM_WARPS * 4u * 32u;
    constexpr uint32_t kC16     = BK >> 4;
    constexpr uint32_t kTxBytes = (BM + BN) * BK;

    const uint32_t bm0  = blockIdx.x * BM;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp >> 2;
    const uint32_t wn   = warp & 3u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    if (bm0 >= M) {
        for (uint32_t r = 0u; r < BM; ++r) {
            const uint32_t gm = bm0 + r;
            if (gm < Tp) {
                for (uint32_t c = tid; c < 256u; c += kThreads) {
                    dst_fp8[static_cast<size_t>(gm) * 256u + c] = 0u;
                }
                if (tid == 0u) dst_scale[gm] = 1.0f;
            }
        }
        return;
    }

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4 s_A[STAGES][BM][kC16];
                alignas(128) uint4 s_B[STAGES][BN][kC16];
            } p;
            struct {
                alignas(16) float s_wmax[BM][4];
                alignas(16) float s_asc[BM];
                alignas(16) float s_bsc[BN];
                alignas(16) float s_inv_sc[BM];
                alignas(16) uint8_t s_q[BM][256];
            } e;
        } u;
        uint64_t mb[STAGES];
    };
    static_assert(sizeof(Sm::u.e) <= sizeof(Sm::u.p), "HC single epilogue exceeds SMEM");
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    const uint64_t h_ef = (tid == 0u) ? l2_evict_first_policy() : 0ull;
    const uint64_t h_el = (tid == 0u) ? fp8_l2_evict_last_policy() : 0ull;

    if (tid == 0u) {
        #pragma unroll
        for (uint32_t s = 0u; s < STAGES; ++s) {
            fp8_mbar_init(&sm.mb[s], 1u);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    auto issue_stage = [&](uint32_t st, uint32_t kt) {
        if (tid == 0u) {
            fp8_mbar_expect_tx(&sm.mb[st], kTxBytes);
            const int32_t kc = static_cast<int32_t>(kt * BK);
            fp8_tma_load_2d_hint(&sm.u.p.s_A[st][0][0],   &tmapA, &sm.mb[st], kc, static_cast<int32_t>(bm0), h_ef);
            fp8_tma_load_2d_hint(&sm.u.p.s_B[st][0][0],   &tmapB, &sm.mb[st], kc, 0,   h_el);
            fp8_tma_load_2d_hint(&sm.u.p.s_B[st][128][0], &tmapB, &sm.mb[st], kc, 128, h_el);
        }
    };

    const uint32_t n_kt = K / BK;
    const uint32_t preload = (n_kt < (STAGES - 1u)) ? n_kt : (STAGES - 1u);
    #pragma unroll
    for (uint32_t s = 0u; s < STAGES - 1u; ++s) {
        if (s < preload) issue_stage(s, s);
    }

    float d0[1][8], d1[1][8], d2[1][8], d3[1][8];
    #pragma unroll
    for (uint32_t in = 0u; in < 8u; ++in) {
        d0[0][in] = 0.0f; d1[0][in] = 0.0f; d2[0][in] = 0.0f; d3[0][in] = 0.0f;
    }

    const uint32_t ldm_a_roff = ((lane >> 3) & 1u) * 8u + (lane & 7u);
    const uint32_t ldm_a_c16  = lane >> 4;
    const uint32_t ldm_b_roff = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_b_c16  = (lane >> 3) & 1u;
    const uint32_t a_row_base = wm * 16u + ldm_a_roff;
    const uint32_t b_row_base = wn * 64u + ldm_b_roff;

    uint32_t st_cur = 0u;
    uint32_t st_iss = (STAGES - 1u);
    uint32_t phase  = 0u;

    for (uint32_t iter = 0u; iter < n_kt; ++iter) {
        if (iter + (STAGES - 1u) < n_kt) {
            issue_stage(st_iss, iter + (STAGES - 1u));
        }
        fp8_mbar_wait(&sm.mb[st_cur], phase);

        warp_qmma_stage<BM, BN, BK, 1u>(
            d0, d1, d2, d3,
            sm.u.p.s_A[st_cur], sm.u.p.s_B[st_cur],
            a_row_base, ldm_a_c16, b_row_base, ldm_b_c16);

        __syncthreads();
        st_iss = st_cur;
        ++st_cur;
        if (st_cur == STAGES) {
            st_cur = 0u;
            phase ^= 1u;
        }
    }

    if (tid < BM) {
        const uint32_t gm = bm0 + tid;
        sm.u.e.s_asc[tid] = (gm < M) ? (__ldg(x_scale + gm) * inv_hc) : 0.0f;
    }
    for (uint32_t i = tid; i < 256u; i += kThreads) {
        sm.u.e.s_bsc[i] = __ldg(w_scale + i);
    }
    __syncthreads();

    const uint32_t r0 = wm * 16u + gid;
    const uint32_t r1 = r0 + 8u;
    const float sa0 = sm.u.e.s_asc[r0];
    const float sa1 = sm.u.e.s_asc[r1];

    float v0[8], v1[8], v2[8], v3[8];
    float mx0 = 0.0f, mx1 = 0.0f;
    #pragma unroll
    for (uint32_t in = 0u; in < 8u; ++in) {
        const uint32_t c0 = wn * 64u + in * 8u + tid4 * 2u;
        const float sb0 = sm.u.e.s_bsc[c0];
        const float sb1 = sm.u.e.s_bsc[c0 + 1u];
        v0[in] = fp8_fast_silu_f32(d0[0][in] * (sa0 * sb0));
        v1[in] = fp8_fast_silu_f32(d1[0][in] * (sa0 * sb1));
        v2[in] = fp8_fast_silu_f32(d2[0][in] * (sa1 * sb0));
        v3[in] = fp8_fast_silu_f32(d3[0][in] * (sa1 * sb1));
        mx0 = fmaxf(mx0, fmaxf(fabsf(v0[in]), fabsf(v1[in])));
        mx1 = fmaxf(mx1, fmaxf(fabsf(v2[in]), fabsf(v3[in])));
    }

    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

    if (tid4 == 0u) {
        sm.u.e.s_wmax[r0][wn] = mx0;
        sm.u.e.s_wmax[r1][wn] = mx1;
    }
    __syncthreads();

    if (tid < BM) {
        const uint32_t gm = bm0 + tid;
        if (gm < M) {
            const float bmx = fmaxf(
                fmaxf(sm.u.e.s_wmax[tid][0], sm.u.e.s_wmax[tid][1]),
                fmaxf(sm.u.e.s_wmax[tid][2], sm.u.e.s_wmax[tid][3]));
            const float sc = bmx * (1.0f / 448.0f);
            const float eff_sc = (sc > 1e-30f) ? sc : 1.0f;
            dst_scale[gm] = eff_sc;
            sm.u.e.s_inv_sc[tid] = fp8_fast_rcp_f32(eff_sc);
        } else if (gm < Tp) {
            dst_scale[gm] = 1.0f;
            sm.u.e.s_inv_sc[tid] = 0.0f;
        }
    }
    __syncthreads();

    const float inv0 = sm.u.e.s_inv_sc[r0];
    const float inv1 = sm.u.e.s_inv_sc[r1];
    #pragma unroll
    for (uint32_t in = 0u; in < 8u; ++in) {
        const uint32_t c0 = wn * 64u + in * 8u + tid4 * 2u;
        const uint16_t p0 = static_cast<uint16_t>(fp8_f32_to_e4m3_rn(v0[in] * inv0)) |
                           (static_cast<uint16_t>(fp8_f32_to_e4m3_rn(v1[in] * inv0)) << 8);
        const uint16_t p1 = static_cast<uint16_t>(fp8_f32_to_e4m3_rn(v2[in] * inv1)) |
                           (static_cast<uint16_t>(fp8_f32_to_e4m3_rn(v3[in] * inv1)) << 8);
        *reinterpret_cast<uint16_t*>(&sm.u.e.s_q[r0][c0]) = p0;
        *reinterpret_cast<uint16_t*>(&sm.u.e.s_q[r1][c0]) = p1;
    }
    __syncthreads();

    constexpr uint32_t kTotU4 = BM * 16u;
    for (uint32_t idx = tid; idx < kTotU4; idx += kThreads) {
        const uint32_t r_loc = idx >> 4;
        const uint32_t c16   = idx & 15u;
        const uint32_t gm    = bm0 + r_loc;
        if (gm < Tp) {
            const uint4 v = (gm < M)
                ? *reinterpret_cast<const uint4*>(&sm.u.e.s_q[r_loc][c16 * 16u])
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(dst_fp8 + static_cast<size_t>(gm) * 256u + c16 * 16u) = v;
        }
    }
#else
    (void)tmapA; (void)tmapB; (void)dst_fp8; (void)dst_scale;
    (void)x_scale; (void)w_scale; (void)M; (void)Tp; (void)K; (void)inv_hc;
#endif
}

/* Grid-stride single-kernel TMA Fused HC Down (N == 256, ZERO d_part scratch, 2-stream overlap safe).
 * Keeps X_fp8 L2-resident (KEEP_X_L2=true -> evict_last) for immediate downstream hc_up reuse! */
template <uint32_t BM, uint32_t BK, uint32_t WM_WARPS, uint32_t STAGES, uint32_t MIN_BLOCKS, bool KEEP_X_L2>
__global__ void __launch_bounds__(WM_WARPS * 4u * 32u, MIN_BLOCKS)
k_fp8_hc_down_fused_single_gs(
    const __grid_constant__ CUtensorMap tmapA,
    const __grid_constant__ CUtensorMap tmapB,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scale,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    uint32_t M,
    uint32_t Tp,
    uint32_t K,
    float inv_hc,
    uint32_t n_m_tiles)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    static_assert(BM == 16u || BM == 32u, "BM must be 16 or 32");
    static_assert(BM / WM_WARPS == 16u, "Each M-warp handles 16 rows");
    static_assert(BK == 64u || BK == 128u, "BK must be 64 or 128");

    constexpr uint32_t BN       = 256u;
    constexpr uint32_t kThreads = WM_WARPS * 4u * 32u;
    constexpr uint32_t kC16     = BK >> 4;
    constexpr uint32_t kTxBytes = (BM + BN) * BK;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp >> 2;
    const uint32_t wn   = warp & 3u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4 s_A[STAGES][BM][kC16];
                alignas(128) uint4 s_B[STAGES][BN][kC16];
            } p;
            struct {
                alignas(16) float s_wmax[BM][4];
                alignas(16) float s_asc[BM];
                alignas(16) float s_inv_sc[BM];
                alignas(16) uint8_t s_q[BM][256];
            } e;
        } u;
        alignas(16) float s_bsc[BN];
        uint64_t mb[STAGES];
    };
    static_assert(sizeof(Sm::u.e) <= sizeof(Sm::u.p), "HC single gs epilogue exceeds SMEM");
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    const uint64_t h_ef = (tid == 0u) ? l2_evict_first_policy() : 0ull;
    const uint64_t h_el = (tid == 0u) ? fp8_l2_evict_last_policy() : 0ull;
    const uint64_t h_a  = KEEP_X_L2 ? h_el : h_ef;

    for (uint32_t i = tid; i < 256u; i += kThreads) {
        sm.s_bsc[i] = __ldg(w_scale + i);
    }
    if (tid == 0u) {
        #pragma unroll
        for (uint32_t s = 0u; s < STAGES; ++s) {
            fp8_mbar_init(&sm.mb[s], 1u);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    const uint32_t ldm_a_roff = ((lane >> 3) & 1u) * 8u + (lane & 7u);
    const uint32_t ldm_a_c16  = lane >> 4;
    const uint32_t ldm_b_roff = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_b_c16  = (lane >> 3) & 1u;
    const uint32_t a_row_base = wm * 16u + ldm_a_roff;
    const uint32_t b_row_base = wn * 64u + ldm_b_roff;
    const uint32_t n_kt       = K / BK;
    const uint32_t preload    = (n_kt < (STAGES - 1u)) ? n_kt : (STAGES - 1u);
    const uint32_t r0         = wm * 16u + gid;
    const uint32_t r1         = r0 + 8u;

    uint32_t phase_mask = 0u;
    for (uint32_t tile = blockIdx.x; tile < n_m_tiles; tile += gridDim.x) {
        const uint32_t bm0 = tile * BM;
        if (bm0 >= M) {
            for (uint32_t r = 0u; r < BM; ++r) {
                const uint32_t gm = bm0 + r;
                if (gm < Tp) {
                    for (uint32_t c = tid; c < 256u; c += kThreads) {
                        dst_fp8[static_cast<size_t>(gm) * 256u + c] = 0u;
                    }
                    if (tid == 0u) dst_scale[gm] = 1.0f;
                }
            }
            if (tile + gridDim.x < n_m_tiles) __syncthreads();
            continue;
        }

        auto issue_stage = [&](uint32_t st, uint32_t kt) {
            if (tid == 0u) {
                fp8_mbar_expect_tx(&sm.mb[st], kTxBytes);
                const int32_t kc = static_cast<int32_t>(kt * BK);
                fp8_tma_load_2d_hint(&sm.u.p.s_A[st][0][0],   &tmapA, &sm.mb[st], kc, static_cast<int32_t>(bm0), h_a);
                fp8_tma_load_2d_hint(&sm.u.p.s_B[st][0][0],   &tmapB, &sm.mb[st], kc, 0,   h_el);
                fp8_tma_load_2d_hint(&sm.u.p.s_B[st][128][0], &tmapB, &sm.mb[st], kc, 128, h_el);
            }
        };

        #pragma unroll
        for (uint32_t s = 0u; s < STAGES - 1u; ++s) {
            if (s < preload) issue_stage(s, s);
        }

        float d0[1][8], d1[1][8], d2[1][8], d3[1][8];
        #pragma unroll
        for (uint32_t in = 0u; in < 8u; ++in) {
            d0[0][in] = 0.0f; d1[0][in] = 0.0f; d2[0][in] = 0.0f; d3[0][in] = 0.0f;
        }

        uint32_t st_cur = 0u;
        uint32_t st_iss = (STAGES - 1u);
        for (uint32_t iter = 0u; iter < n_kt; ++iter) {
            if (iter + (STAGES - 1u) < n_kt) {
                issue_stage(st_iss, iter + (STAGES - 1u));
            }
            fp8_mbar_wait(&sm.mb[st_cur], (phase_mask >> st_cur) & 1u);
            phase_mask ^= (1u << st_cur);

            warp_qmma_stage<BM, BN, BK, 1u>(
                d0, d1, d2, d3,
                sm.u.p.s_A[st_cur], sm.u.p.s_B[st_cur],
                a_row_base, ldm_a_c16, b_row_base, ldm_b_c16);

            __syncthreads();
            st_iss = st_cur;
            ++st_cur;
            if (st_cur == STAGES) st_cur = 0u;
        }

        if (tid < BM) {
            const uint32_t gm = bm0 + tid;
            sm.u.e.s_asc[tid] = (gm < M) ? (__ldg(x_scale + gm) * inv_hc) : 0.0f;
        }
        __syncthreads();

        const float sa0 = sm.u.e.s_asc[r0];
        const float sa1 = sm.u.e.s_asc[r1];

        float v0[8], v1[8], v2[8], v3[8];
        float mx0 = 0.0f, mx1 = 0.0f;
        #pragma unroll
        for (uint32_t in = 0u; in < 8u; ++in) {
            const uint32_t c0 = wn * 64u + in * 8u + tid4 * 2u;
            const float sb0 = sm.s_bsc[c0];
            const float sb1 = sm.s_bsc[c0 + 1u];
            v0[in] = fp8_fast_silu_f32(d0[0][in] * (sa0 * sb0));
            v1[in] = fp8_fast_silu_f32(d1[0][in] * (sa0 * sb1));
            v2[in] = fp8_fast_silu_f32(d2[0][in] * (sa1 * sb0));
            v3[in] = fp8_fast_silu_f32(d3[0][in] * (sa1 * sb1));
            mx0 = fmaxf(mx0, fmaxf(fabsf(v0[in]), fabsf(v1[in])));
            mx1 = fmaxf(mx1, fmaxf(fabsf(v2[in]), fabsf(v3[in])));
        }

        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

        if (tid4 == 0u) {
            sm.u.e.s_wmax[r0][wn] = mx0;
            sm.u.e.s_wmax[r1][wn] = mx1;
        }
        __syncthreads();

        if (tid < BM) {
            const uint32_t gm = bm0 + tid;
            if (gm < M) {
                const float bmx = fmaxf(
                    fmaxf(sm.u.e.s_wmax[tid][0], sm.u.e.s_wmax[tid][1]),
                    fmaxf(sm.u.e.s_wmax[tid][2], sm.u.e.s_wmax[tid][3]));
                const float sc = bmx * (1.0f / 448.0f);
                const float eff_sc = (sc > 1e-30f) ? sc : 1.0f;
                dst_scale[gm] = eff_sc;
                sm.u.e.s_inv_sc[tid] = fp8_fast_rcp_f32(eff_sc);
            } else if (gm < Tp) {
                dst_scale[gm] = 1.0f;
                sm.u.e.s_inv_sc[tid] = 0.0f;
            }
        }
        __syncthreads();

        const float inv0 = sm.u.e.s_inv_sc[r0];
        const float inv1 = sm.u.e.s_inv_sc[r1];
        #pragma unroll
        for (uint32_t in = 0u; in < 8u; ++in) {
            const uint32_t c0 = wn * 64u + in * 8u + tid4 * 2u;
            const uint16_t p0 = static_cast<uint16_t>(fp8_f32_to_e4m3_rn(v0[in] * inv0)) |
                               (static_cast<uint16_t>(fp8_f32_to_e4m3_rn(v1[in] * inv0)) << 8);
            const uint16_t p1 = static_cast<uint16_t>(fp8_f32_to_e4m3_rn(v2[in] * inv1)) |
                               (static_cast<uint16_t>(fp8_f32_to_e4m3_rn(v3[in] * inv1)) << 8);
            *reinterpret_cast<uint16_t*>(&sm.u.e.s_q[r0][c0]) = p0;
            *reinterpret_cast<uint16_t*>(&sm.u.e.s_q[r1][c0]) = p1;
        }
        __syncthreads();

        constexpr uint32_t kTotU4 = BM * 16u;
        for (uint32_t idx = tid; idx < kTotU4; idx += kThreads) {
            const uint32_t r_loc = idx >> 4;
            const uint32_t c16   = idx & 15u;
            const uint32_t gm    = bm0 + r_loc;
            if (gm < Tp) {
                const uint4 v = (gm < M)
                    ? *reinterpret_cast<const uint4*>(&sm.u.e.s_q[r_loc][c16 * 16u])
                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(dst_fp8 + static_cast<size_t>(gm) * 256u + c16 * 16u) = v;
            }
        }
        if (tile + gridDim.x < n_m_tiles) __syncthreads();
    }
#else
    (void)tmapA; (void)tmapB; (void)dst_fp8; (void)dst_scale;
    (void)x_scale; (void)w_scale; (void)M; (void)Tp; (void)K; (void)inv_hc; (void)n_m_tiles;
#endif
}

/* ============================================================================
 * 6. Single-Kernel Fused MoE Shared Gate + Up + SwiGLU + Per-Token FP8 Quantize
 *    (N == 512, 256 threads = 1x8 warps, each warp covers 64 cols of BOTH gate & up!)
 *    Reads X_fp8 [M, K] ONCE (1.00x), pins W_gate+W_up (2 MiB) in L2 (evict_last),
 *    eliminates d_sh_gate (4 MiB) + d_sh_up (4 MiB) + swiglu_scale_quant_fp8!
 * ============================================================================ */

template <uint32_t BM>
__global__ void __launch_bounds__(256, 1)
k_fp8_shared_gate_up_swiglu_quant(
    const __grid_constant__ CUtensorMap tmapA,
    const __grid_constant__ CUtensorMap tmapWg,
    const __grid_constant__ CUtensorMap tmapWu,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scale,
    const float* __restrict__ x_scale,
    const float* __restrict__ wg_scale,
    const float* __restrict__ wu_scale,
    uint32_t M,
    uint32_t Tp,
    uint32_t K)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    static_assert(BM == 16u || BM == 32u || BM == 48u, "BM must be 16, 32, or 48");
    constexpr uint32_t kMT      = BM / 16u; /* 1 or 2 */
    constexpr uint32_t BK       = 64u;
    constexpr uint32_t BN       = 512u;
    constexpr uint32_t kC16     = 4u;
    constexpr uint32_t kABytes  = BM * BK;      /* 1 KiB or 2 KiB */
    constexpr uint32_t kWBytes  = BN * BK;      /* 32 KiB */

    const uint32_t bm0  = blockIdx.x * BM;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wn   = tid >> 5;   /* 0..7 -> 64 cols each = 512 cols total! */
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;  /* 0..7 */
    const uint32_t tid4 = lane & 3u;  /* 0..3 */

    if (bm0 >= M) {
        for (uint32_t r = 0u; r < BM; ++r) {
            const uint32_t gm = bm0 + r;
            if (gm < Tp) {
                for (uint32_t c = tid; c < 512u; c += 256u) {
                    dst_fp8[static_cast<size_t>(gm) * 512u + c] = 0u;
                }
                if (tid == 0u) dst_scale[gm] = 1.0f;
            }
        }
        return;
    }

    /* Pipeline SMEM:
     *   s_A[2][BM][4]    : 2 KiB (BM=16) or 4 KiB (BM=32)
     *   s_W[2][512][4]   : 64 KiB (ping-pong: slot 0 = W_gate, slot 1 = W_up!)
     * Total = 66 KiB or 68 KiB <= 99 KiB! */
    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4 s_A[2][BM][kC16];
                alignas(128) uint4 s_W[2][BN][kC16];
            } p;
            struct {
                alignas(16) float   s_wmax[BM][8];
                alignas(16) float   s_asc[BM];
                alignas(16) float   s_inv_sc[BM];
                alignas(16) float   s_gsc[BN];
                alignas(16) float   s_usc[BN];
                alignas(16) uint8_t s_q[BM][BN];
            } e;
        } u;
        uint64_t mb_g[2]; /* A + W_gate for stage (k & 1) */
        uint64_t mb_u[2]; /* W_up for stage (k & 1) */
    };
    static_assert(sizeof(Sm::u.e) <= sizeof(Sm::u.p), "SwiGLU epilogue exceeds SMEM");
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    const uint64_t h_ef = (tid == 0u) ? l2_evict_first_policy() : 0ull;
    const uint64_t h_el = (tid == 0u) ? fp8_l2_evict_last_policy() : 0ull;

    if (tid == 0u) {
        fp8_mbar_init(&sm.mb_g[0], 1u);
        fp8_mbar_init(&sm.mb_g[1], 1u);
        fp8_mbar_init(&sm.mb_u[0], 1u);
        fp8_mbar_init(&sm.mb_u[1], 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    auto issue_a_and_wg = [&](uint32_t a_slot, uint32_t kt) {
        if (tid == 0u) {
            fp8_mbar_expect_tx(&sm.mb_g[a_slot], kABytes + kWBytes);
            const int32_t kc = static_cast<int32_t>(kt * BK);
            fp8_tma_load_2d_hint(&sm.u.p.s_A[a_slot][0][0], &tmapA, &sm.mb_g[a_slot], kc, static_cast<int32_t>(bm0), h_ef);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                fp8_tma_load_2d_hint(&sm.u.p.s_W[0][q * 128][0], &tmapWg, &sm.mb_g[a_slot], kc, q * 128, h_el);
            }
        }
    };
    auto issue_wu = [&](uint32_t a_slot, uint32_t kt) {
        if (tid == 0u) {
            fp8_mbar_expect_tx(&sm.mb_u[a_slot], kWBytes);
            const int32_t kc = static_cast<int32_t>(kt * BK);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                fp8_tma_load_2d_hint(&sm.u.p.s_W[1][q * 128][0], &tmapWu, &sm.mb_u[a_slot], kc, q * 128, h_el);
            }
        }
    };

    const uint32_t n_kt = K / BK;
    if (n_kt > 0u) {
        issue_a_and_wg(0u, 0u);
    }

    float g0[kMT][8], g1[kMT][8], g2[kMT][8], g3[kMT][8];
    float u0[kMT][8], u1[kMT][8], u2[kMT][8], u3[kMT][8];
    #pragma unroll
    for (uint32_t im = 0u; im < kMT; ++im) {
        #pragma unroll
        for (uint32_t in = 0u; in < 8u; ++in) {
            g0[im][in] = 0.0f; g1[im][in] = 0.0f; g2[im][in] = 0.0f; g3[im][in] = 0.0f;
            u0[im][in] = 0.0f; u1[im][in] = 0.0f; u2[im][in] = 0.0f; u3[im][in] = 0.0f;
        }
    }

    const uint32_t ldm_a_roff = ((lane >> 3) & 1u) * 8u + (lane & 7u);
    const uint32_t ldm_a_c16  = lane >> 4;
    const uint32_t ldm_b_roff = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_b_c16  = (lane >> 3) & 1u;
    const uint32_t b_row_base = wn * 64u + ldm_b_roff;

    /* Ping-pong protocol (100% hazard-free):
     *   - Start of kt: s_W[0] has W_gate(kt) + s_A[st] has A(kt); s_W[1] is FREE (finished at end of kt-1)!
     *   - Issue W_up(kt) into s_W[1] right away!
     *   - Wait mb_g[st], compute gate += A(kt) @ W_gate(kt)^T using s_A[st] & s_W[0].
     *   - __syncthreads() -> now s_W[0] is FREE (and s_A[st^1] was already freed at end of kt-1)!
     *   - If kt+1 < n_kt: issue A(kt+1) -> s_A[st^1] AND W_gate(kt+1) -> s_W[0]!
     *   - Wait mb_u[st], compute up += A(kt) @ W_up(kt)^T using s_A[st] & s_W[1].
     *   - __syncthreads() -> now s_W[1] and s_A[st] are FREE! */
    uint32_t ph_g = 0u, ph_u = 0u;
    for (uint32_t kt = 0u; kt < n_kt; ++kt) {
        const uint32_t st = kt & 1u;
        const uint32_t st_next = st ^ 1u;

        issue_wu(st, kt);
        fp8_mbar_wait(&sm.mb_g[st], (ph_g >> st) & 1u);
        ph_g ^= (1u << st);

        warp_qmma_stage<BM, BN, BK, kMT>(
            g0, g1, g2, g3,
            sm.u.p.s_A[st], sm.u.p.s_W[0],
            ldm_a_roff, ldm_a_c16, b_row_base, ldm_b_c16);
        __syncthreads();

        if (kt + 1u < n_kt) {
            issue_a_and_wg(st_next, kt + 1u);
        }
        fp8_mbar_wait(&sm.mb_u[st], (ph_u >> st) & 1u);
        ph_u ^= (1u << st);

        warp_qmma_stage<BM, BN, BK, kMT>(
            u0, u1, u2, u3,
            sm.u.p.s_A[st], sm.u.p.s_W[1],
            ldm_a_roff, ldm_a_c16, b_row_base, ldm_b_c16);
        __syncthreads();
    }

    /* Fused Epilogue: SiLU(gate * wg_sc * x_sc) * (up * wu_sc * x_sc) -> per-token E4M3 quantize! */
    if (tid < BM) {
        const uint32_t gm = bm0 + tid;
        sm.u.e.s_asc[tid] = (gm < M) ? __ldg(x_scale + gm) : 0.0f;
    }
    for (uint32_t i = tid; i < 512u; i += 256u) {
        sm.u.e.s_gsc[i] = __ldg(wg_scale + i);
        sm.u.e.s_usc[i] = __ldg(wu_scale + i);
    }
    __syncthreads();

    /* Compute SwiGLU in registers (reuse g0..g3 to store final mid values -> ZERO extra regs!) */
    #pragma unroll
    for (uint32_t im = 0u; im < kMT; ++im) {
        const uint32_t r0 = im * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        const float sa0 = sm.u.e.s_asc[r0];
        const float sa1 = sm.u.e.s_asc[r1];
        float mx0 = 0.0f, mx1 = 0.0f;
        #pragma unroll
        for (uint32_t in = 0u; in < 8u; ++in) {
            const uint32_t c0 = wn * 64u + in * 8u + tid4 * 2u;
            const float gs0 = sm.u.e.s_gsc[c0];
            const float gs1 = sm.u.e.s_gsc[c0 + 1u];
            const float us0 = sm.u.e.s_usc[c0];
            const float us1 = sm.u.e.s_usc[c0 + 1u];
            const float m0 = fp8_fast_silu_f32(g0[im][in] * (sa0 * gs0)) * (u0[im][in] * (sa0 * us0));
            const float m1 = fp8_fast_silu_f32(g1[im][in] * (sa0 * gs1)) * (u1[im][in] * (sa0 * us1));
            const float m2 = fp8_fast_silu_f32(g2[im][in] * (sa1 * gs0)) * (u2[im][in] * (sa1 * us0));
            const float m3 = fp8_fast_silu_f32(g3[im][in] * (sa1 * gs1)) * (u3[im][in] * (sa1 * us1));
            g0[im][in] = m0; g1[im][in] = m1; g2[im][in] = m2; g3[im][in] = m3;
            mx0 = fmaxf(mx0, fmaxf(fabsf(m0), fabsf(m1)));
            mx1 = fmaxf(mx1, fmaxf(fabsf(m2), fabsf(m3)));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        if (tid4 == 0u) {
            sm.u.e.s_wmax[r0][wn] = mx0;
            sm.u.e.s_wmax[r1][wn] = mx1;
        }
    }
    __syncthreads();

    if (tid < BM) {
        const uint32_t gm = bm0 + tid;
        if (gm < M) {
            float bmx = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                bmx = fmaxf(bmx, sm.u.e.s_wmax[tid][w]);
            }
            const float sc = bmx * (1.0f / 448.0f);
            const float eff_sc = (sc > 1e-30f) ? sc : 1.0f;
            dst_scale[gm] = eff_sc;
            sm.u.e.s_inv_sc[tid] = fp8_fast_rcp_f32(eff_sc);
        } else if (gm < Tp) {
            dst_scale[gm] = 1.0f;
            sm.u.e.s_inv_sc[tid] = 0.0f;
        }
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t im = 0u; im < kMT; ++im) {
        const uint32_t r0 = im * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        const float inv0 = sm.u.e.s_inv_sc[r0];
        const float inv1 = sm.u.e.s_inv_sc[r1];
        #pragma unroll
        for (uint32_t in = 0u; in < 8u; ++in) {
            const uint32_t c0 = wn * 64u + in * 8u + tid4 * 2u;
            const uint16_t p0 = static_cast<uint16_t>(fp8_f32_to_e4m3_rn(g0[im][in] * inv0)) |
                               (static_cast<uint16_t>(fp8_f32_to_e4m3_rn(g1[im][in] * inv0)) << 8);
            const uint16_t p1 = static_cast<uint16_t>(fp8_f32_to_e4m3_rn(g2[im][in] * inv1)) |
                               (static_cast<uint16_t>(fp8_f32_to_e4m3_rn(g3[im][in] * inv1)) << 8);
            *reinterpret_cast<uint16_t*>(&sm.u.e.s_q[r0][c0]) = p0;
            *reinterpret_cast<uint16_t*>(&sm.u.e.s_q[r1][c0]) = p1;
        }
    }
    __syncthreads();

    /* Coalesced 128-bit store of [BM, 512] quantized FP8 output. */
    constexpr uint32_t kTotU4 = BM * 32u;
    for (uint32_t idx = tid; idx < kTotU4; idx += 256u) {
        const uint32_t r_loc = idx >> 5;
        const uint32_t c16   = idx & 31u;
        const uint32_t gm    = bm0 + r_loc;
        if (gm < Tp) {
            const uint4 v = (gm < M)
                ? *reinterpret_cast<const uint4*>(&sm.u.e.s_q[r_loc][c16 * 16u])
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(dst_fp8 + static_cast<size_t>(gm) * 512u + c16 * 16u) = v;
        }
    }
#else
    (void)tmapA; (void)tmapWg; (void)tmapWu; (void)dst_fp8; (void)dst_scale;
    (void)x_scale; (void)wg_scale; (void)wu_scale; (void)M; (void)Tp; (void)K;
#endif
}

/* ============================================================================
 * 7. Split-K Reducers (2D Grid -> ZERO 64-bit Division, ZERO CALL.REL!)
 * ============================================================================ */

template <uint32_t OUT_MODE>
__global__ void __launch_bounds__(256) k_fp8_splitk_reduce(
    void* __restrict__ Y_out,
    const float* __restrict__ partials,
    const float* __restrict__ a_scale,
    const float* __restrict__ b_scale,
    float extra_scale,
    uint32_t M,
    uint32_t N,
    uint32_t split_k)
{
    const uint32_t m  = blockIdx.y;
    const uint32_t c4 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n4 = N >> 2;
    if (m >= M || c4 >= n4) return;

    const uint32_t c = c4 << 2;
    const uint64_t plane_stride = static_cast<uint64_t>(M) * N;
    const uint64_t off = static_cast<uint64_t>(m) * N + c;

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t s = 0u; s < split_k; ++s) {
        const float4 p = *reinterpret_cast<const float4*>(partials + static_cast<uint64_t>(s) * plane_stride + off);
        acc.x += p.x;
        acc.y += p.y;
        acc.z += p.z;
        acc.w += p.w;
    }

    const float sa = ((a_scale != nullptr) ? __ldg(a_scale + m) : 1.0f) * extra_scale;
    const float4 sb = (b_scale != nullptr)
        ? __ldg(reinterpret_cast<const float4*>(b_scale + c))
        : make_float4(1.0f, 1.0f, 1.0f, 1.0f);

    acc.x *= sa * sb.x;
    acc.y *= sa * sb.y;
    acc.z *= sa * sb.z;
    acc.w *= sa * sb.w;

    if constexpr (OUT_MODE == 0u) {
        const __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(acc.x, acc.y));
        const __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(acc.z, acc.w));
        *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(Y_out) + off) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
    } else if constexpr (OUT_MODE == 1u) {
        const __half2 h0 = __float22half2_rn(make_float2(acc.x, acc.y));
        const __half2 h1 = __float22half2_rn(make_float2(acc.z, acc.w));
        *reinterpret_cast<uint2*>(reinterpret_cast<__half*>(Y_out) + off) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    } else {
        *reinterpret_cast<float4*>(reinterpret_cast<float*>(Y_out) + off) = acc;
    }
}

__global__ void __launch_bounds__(128) k_fp8_hc_down_splitk_silu_quant(
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scale,
    const float* __restrict__ partials,
    const float* __restrict__ w_scale,
    const float* __restrict__ x_scale,
    uint32_t M,
    uint32_t Tp,
    uint32_t N,
    float inv_hc,
    uint32_t split_k)
{
    const uint32_t t = blockIdx.x;
    if (t >= Tp) return;
    const uint32_t tid = threadIdx.x;
    uint8_t* out_row = dst_fp8 + static_cast<uint64_t>(t) * N;

    if (t >= M) {
        for (uint32_t c = tid; c < N; c += 128u) out_row[c] = 0u;
        if (tid == 0u) dst_scale[t] = 1.0f;
        return;
    }

    const float xs = __ldg(x_scale + t) * inv_hc;
    const uint64_t plane_stride = static_cast<uint64_t>(M) * N;
    __shared__ float smem[4];

    if (N == 256u) {
        const uint32_t c0 = tid * 2u;
        const uint64_t row_off = static_cast<uint64_t>(t) * 256ull + c0;
        float s0 = 0.0f, s1 = 0.0f;
        for (uint32_t s = 0u; s < split_k; ++s) {
            const float2 p = *reinterpret_cast<const float2*>(
                partials + static_cast<uint64_t>(s) * plane_stride + row_off);
            s0 += p.x;
            s1 += p.y;
        }
        const float2 ws = __ldg(reinterpret_cast<const float2*>(w_scale + c0));
        const float v0 = fp8_fast_silu_f32(s0 * ws.x * xs);
        const float v1 = fp8_fast_silu_f32(s1 * ws.y * xs);

        float mx = fmaxf(fabsf(v0), fabsf(v1));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        }
        if ((tid & 31u) == 0u) smem[tid >> 5] = mx;
        __syncthreads();

        if (tid < split_k * 8u) {
            const uint32_t sp   = tid >> 3;
            const uint32_t line = tid & 7u;
            const void* ptr = reinterpret_cast<const uint8_t*>(
                partials + static_cast<uint64_t>(sp) * plane_stride + static_cast<uint64_t>(t) * 256ull)
                + static_cast<uint64_t>(line) * 128ull;
            if ((reinterpret_cast<uintptr_t>(ptr) & 127u) == 0u) {
                l2_discard_128b(ptr);
            }
        }

        if (tid == 0u) {
            const float bmx = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
            const float sc  = bmx * (1.0f / 448.0f);
            smem[0] = (sc > 1e-30f) ? sc : 1.0f;
            dst_scale[t] = smem[0];
        }
        __syncthreads();

        const float inv_s = fp8_fast_rcp_f32(smem[0]);
        const uint8_t q0 = fp8_f32_to_e4m3_rn(v0 * inv_s);
        const uint8_t q1 = fp8_f32_to_e4m3_rn(v1 * inv_s);
        *reinterpret_cast<uint16_t*>(out_row + c0) = static_cast<uint16_t>(q0) | (static_cast<uint16_t>(q1) << 8);
        return;
    }

    float mx = 0.0f;
    for (uint32_t c = tid; c < N; c += 128u) {
        float acc = 0.0f;
        for (uint32_t s = 0u; s < split_k; ++s) {
            acc += partials[static_cast<uint64_t>(s) * plane_stride + static_cast<uint64_t>(t) * N + c];
        }
        const float v = fp8_fast_silu_f32(acc * __ldg(w_scale + c) * xs);
        mx = fmaxf(mx, fabsf(v));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    }
    if ((tid & 31u) == 0u) smem[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0u) {
        const float bmx = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
        const float sc  = bmx * (1.0f / 448.0f);
        smem[0] = (sc > 1e-30f) ? sc : 1.0f;
        dst_scale[t] = smem[0];
    }
    __syncthreads();
    const float inv_s = fp8_fast_rcp_f32(smem[0]);
    for (uint32_t c = tid; c < N; c += 128u) {
        float acc = 0.0f;
        for (uint32_t s = 0u; s < split_k; ++s) {
            acc += partials[static_cast<uint64_t>(s) * plane_stride + static_cast<uint64_t>(t) * N + c];
        }
        const float v = fp8_fast_silu_f32(acc * __ldg(w_scale + c) * xs);
        out_row[c] = fp8_f32_to_e4m3_rn(v * inv_s);
    }
}

/* ============================================================================
 * 8. Typed Launch Helpers & Empirically Tuned GB10 Dispatch
 * ============================================================================ */

template <
    uint32_t BM, uint32_t BN, uint32_t BK,
    uint32_t WM_WARPS, uint32_t WN_WARPS,
    uint32_t STAGES, uint32_t MIN_BLOCKS,
    uint32_t OUT_MODE, bool ST_CS>
static bool launch_tile_impl(
    void* Y_out,
    const uint8_t* X_fp8,
    const uint8_t* W_fp8,
    const float* a_scale,
    const float* b_scale,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float extra_scale,
    uint32_t split_k,
    uint32_t use_l2_hints,
    cudaStream_t stream)
{
    const uint32_t box_a_rows = (BM == 256u) ? 128u : BM;
    const uint32_t box_b_rows = (BN == 256u) ? 128u : BN;
    const CUtensorMapL2promotion l2_promo =
        (BK == 128u) ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B : CU_TENSOR_MAP_L2_PROMOTION_L2_128B;

    CUtensorMap tmapA{}, tmapB{};
    if (!encode_tma_2d_u8_cached(tmapA, X_fp8, M, K, BK, box_a_rows, l2_promo)) return false;
    if (!encode_tma_2d_u8_cached(tmapB, W_fp8, N, K, BK, box_b_rows, l2_promo)) return false;

    constexpr uint32_t kPipeBytes = STAGES * (BM + BN) * BK;
    constexpr uint32_t kSmemBytes = kPipeBytes + 128u;
    constexpr uint32_t kThreads   = WM_WARPS * WN_WARPS * 32u;

    auto kern = k_fp8_prefill_qmma_tma<BM, BN, BK, WM_WARPS, WN_WARPS, STAGES, MIN_BLOCKS, OUT_MODE, ST_CS>;
    if (!ensure_kernel_smem<k_fp8_prefill_qmma_tma<BM, BN, BK, WM_WARPS, WN_WARPS, STAGES, MIN_BLOCKS, OUT_MODE, ST_CS>>(
            kSmemBytes, true)) {
        return false;
    }

    const dim3 grid((N + BN - 1u) / BN, (M + BM - 1u) / BM, (OUT_MODE == 3u) ? split_k : 1u);
    kern<<<grid, kThreads, kSmemBytes, stream>>>(
        tmapA, tmapB, Y_out, a_scale, b_scale, M, N, K, extra_scale, split_k, use_l2_hints);
    return cudaGetLastError() == cudaSuccess;
}

template <
    uint32_t BM, uint32_t BN, uint32_t BK,
    uint32_t WM_WARPS, uint32_t WN_WARPS,
    uint32_t STAGES, uint32_t MIN_BLOCKS>
static bool launch_tile_dispatch_out(
    void* Y_out,
    Fp8TcOutDtype out_dtype,
    const uint8_t* X_fp8,
    const uint8_t* W_fp8,
    const float* a_scale,
    const float* b_scale,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float extra_scale,
    uint32_t use_l2_hints,
    bool streaming_store,
    cudaStream_t stream)
{
    if (out_dtype == FP8_TC_OUT_BF16) {
        if (streaming_store) {
            return launch_tile_impl<BM, BN, BK, WM_WARPS, WN_WARPS, STAGES, MIN_BLOCKS, 0u, true>(
                Y_out, X_fp8, W_fp8, a_scale, b_scale, M, N, K, extra_scale, 1u, use_l2_hints, stream);
        }
        return launch_tile_impl<BM, BN, BK, WM_WARPS, WN_WARPS, STAGES, MIN_BLOCKS, 0u, false>(
            Y_out, X_fp8, W_fp8, a_scale, b_scale, M, N, K, extra_scale, 1u, use_l2_hints, stream);
    }
    if (out_dtype == FP8_TC_OUT_FP16) {
        if (streaming_store) {
            return launch_tile_impl<BM, BN, BK, WM_WARPS, WN_WARPS, STAGES, MIN_BLOCKS, 1u, true>(
                Y_out, X_fp8, W_fp8, a_scale, b_scale, M, N, K, extra_scale, 1u, use_l2_hints, stream);
        }
        return launch_tile_impl<BM, BN, BK, WM_WARPS, WN_WARPS, STAGES, MIN_BLOCKS, 1u, false>(
            Y_out, X_fp8, W_fp8, a_scale, b_scale, M, N, K, extra_scale, 1u, use_l2_hints, stream);
    }
    if (streaming_store) {
        return launch_tile_impl<BM, BN, BK, WM_WARPS, WN_WARPS, STAGES, MIN_BLOCKS, 2u, true>(
            Y_out, X_fp8, W_fp8, a_scale, b_scale, M, N, K, extra_scale, 1u, use_l2_hints, stream);
    }
    return launch_tile_impl<BM, BN, BK, WM_WARPS, WN_WARPS, STAGES, MIN_BLOCKS, 2u, false>(
        Y_out, X_fp8, W_fp8, a_scale, b_scale, M, N, K, extra_scale, 1u, use_l2_hints, stream);
}

static uint32_t pick_l2_hint_mode(uint32_t M, uint32_t N, uint32_t K) {
    const uint64_t a_bytes = static_cast<uint64_t>(M) * K;
    const uint64_t b_bytes = static_cast<uint64_t>(N) * K;
    if (a_bytes + b_bytes <= 16ull * 1024ull * 1024ull) {
        return 0u;
    }
    return (b_bytes >= a_bytes) ? 1u : 2u;
}

static Fp8TcTileMode select_auto_tile(
    uint32_t M, uint32_t N, uint32_t K,
    bool has_splitk_ws, size_t splitk_ws_bytes,
    uint32_t& out_splitk)
{
    out_splitk = 1u;
    if (has_splitk_ws && K >= 4096u && M <= 1536u && N <= 512u) {
        const uint32_t base_ctas = ((M + 63u) / 64u) * ((N + 127u) / 128u);
        if (base_ctas < 48u) {
            uint32_t sk = (96u + base_ctas - 1u) / std::max(1u, base_ctas);
            sk = std::min<uint32_t>(sk, std::min<uint32_t>(6u, K / 128u));
            while (sk > 1u && fp8_prefill_tc_splitk_ws_bytes(M, N, sk) > splitk_ws_bytes) --sk;
            if (sk > 1u) {
                out_splitk = sk;
                return FP8_TC_TILE_SPLITK_64x128;
            }
        }
    }
    /* Empirically fastest GB10 tiles from live cold-DRAM sweep:
     *   - Skinny N <= 512, M >= 1024: 64x128x64_S3 (or 128x128x128_S3)
     *   - Square / tall-K L2-resident (M==4096, N<=4096, K>=2048): 128x128x64_S3 (175.8 TF!)
     *   - Wide-N / short-K (in_proj_qkv 4096x8192x2048, shared_down 4096x2048x512):
     *     128x128x64_W8 (256T, 2 CTAs/SM = 16 warps/SM, 125 regs, 48 KiB SMEM -> 172.8 TF!)
     *   - Small M <= 512, wide N >= 4096: 128x128x64_S3 */
    if (M >= 1024u && N <= 512u) {
        return FP8_TC_TILE_64x128x64_S3;
    }
    if (M >= 2048u && N >= 2048u && N <= 4096u && K >= 2048u) {
        return FP8_TC_TILE_128x128x64_S3;
    }
    if (M <= 512u && N >= 4096u) {
        return FP8_TC_TILE_128x128x64_S3;
    }
    return FP8_TC_TILE_128x128x64_W8;
}

} // namespace

/* ============================================================================
 * 9. Public C++ API
 * ============================================================================ */

bool fp8_prefill_tc_supported(
    const uint8_t* X_fp8,
    const uint8_t* W_fp8,
    uint32_t M,
    uint32_t N,
    uint32_t K)
{
    if (!X_fp8 || !W_fp8 || M == 0u || N < 16u || K < 64u) return false;
    if ((K & 63u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(X_fp8) & 15u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(W_fp8) & 15u) != 0u) return false;
    return TmaEncoderRuntime::instance().get_encoder() != nullptr;
}

bool launch_fp8_prefill_tc(
    void* Y_out,
    Fp8TcOutDtype out_dtype,
    const uint8_t* X_fp8,
    const uint8_t* W_fp8,
    const float* a_scale,
    const float* b_scale,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    cudaStream_t stream,
    float extra_scale,
    float* d_splitk_ws,
    size_t splitk_ws_bytes,
    Fp8TcTileMode tile_override,
    uint32_t splitk_override)
{
    if (!Y_out || !fp8_prefill_tc_supported(X_fp8, W_fp8, M, N, K)) return false;

    uint32_t split_k = 1u;
    Fp8TcTileMode mode = tile_override;
    if (mode == FP8_TC_TILE_AUTO) {
        mode = select_auto_tile(M, N, K, d_splitk_ws != nullptr, splitk_ws_bytes, split_k);
    } else if (mode == FP8_TC_TILE_SPLITK_64x128 || mode == FP8_TC_TILE_SPLITK_32x256) {
        split_k = (splitk_override >= 2u) ? splitk_override : 3u;
    }
    if (splitk_override >= 2u && (mode == FP8_TC_TILE_SPLITK_64x128 || mode == FP8_TC_TILE_SPLITK_32x256)) {
        split_k = std::min<uint32_t>(splitk_override, K / 128u);
    }

    if ((mode == FP8_TC_TILE_128x128x128_S3 || mode == FP8_TC_TILE_64x128x128_S3 ||
         mode == FP8_TC_TILE_SPLITK_32x256) && (K & 127u) != 0u) {
        if (mode == FP8_TC_TILE_128x128x128_S3) mode = FP8_TC_TILE_128x128x64_W8;
        else if (mode == FP8_TC_TILE_64x128x128_S3) mode = FP8_TC_TILE_64x128x64_S3;
        else mode = FP8_TC_TILE_SPLITK_64x128;
    }

    const uint32_t elem_b = (out_dtype == FP8_TC_OUT_FP32) ? 4u : 2u;
    const uint64_t out_bytes = static_cast<uint64_t>(M) * static_cast<uint64_t>(N) * elem_b;
    const bool streaming_store = (out_bytes > 20ull * 1024ull * 1024ull);
    const uint32_t l2_hints = pick_l2_hint_mode(M, N, K);

    if ((mode == FP8_TC_TILE_SPLITK_64x128 || mode == FP8_TC_TILE_SPLITK_32x256) &&
        split_k >= 2u && d_splitk_ws != nullptr &&
        fp8_prefill_tc_splitk_ws_bytes(M, N, split_k) <= splitk_ws_bytes &&
        ((N & 3u) == 0u)) {
        bool ok = false;
        if (mode == FP8_TC_TILE_SPLITK_32x256) {
            ok = launch_tile_impl<32u, 256u, 128u, 2u, 4u, 2u, 1u, 3u, false>(
                d_splitk_ws, X_fp8, W_fp8, nullptr, nullptr, M, N, K, 1.0f, split_k, l2_hints, stream);
        } else {
            ok = launch_tile_impl<64u, 128u, 64u, 2u, 2u, 3u, 2u, 3u, false>(
                d_splitk_ws, X_fp8, W_fp8, nullptr, nullptr, M, N, K, 1.0f, split_k, l2_hints, stream);
        }
        if (!ok) return false;

        const uint32_t n4 = N >> 2;
        const dim3 red_grid((n4 + 255u) / 256u, M);
        if (out_dtype == FP8_TC_OUT_BF16) {
            k_fp8_splitk_reduce<0u><<<red_grid, 256, 0, stream>>>(
                Y_out, d_splitk_ws, a_scale, b_scale, extra_scale, M, N, split_k);
        } else if (out_dtype == FP8_TC_OUT_FP16) {
            k_fp8_splitk_reduce<1u><<<red_grid, 256, 0, stream>>>(
                Y_out, d_splitk_ws, a_scale, b_scale, extra_scale, M, N, split_k);
        } else {
            k_fp8_splitk_reduce<2u><<<red_grid, 256, 0, stream>>>(
                Y_out, d_splitk_ws, a_scale, b_scale, extra_scale, M, N, split_k);
        }
        return cudaGetLastError() == cudaSuccess;
    }

    switch (mode) {
        case FP8_TC_TILE_128x128x64_W8:
            return launch_tile_dispatch_out<128u, 128u, 64u, 4u, 2u, 3u, 2u>(
                Y_out, out_dtype, X_fp8, W_fp8, a_scale, b_scale, M, N, K, extra_scale, l2_hints, streaming_store, stream);
        case FP8_TC_TILE_128x128x128_S3:
            return launch_tile_dispatch_out<128u, 128u, 128u, 4u, 2u, 3u, 1u>(
                Y_out, out_dtype, X_fp8, W_fp8, a_scale, b_scale, M, N, K, extra_scale, l2_hints, streaming_store, stream);
        case FP8_TC_TILE_128x256x64_S4:
            return launch_tile_dispatch_out<128u, 256u, 64u, 2u, 4u, 4u, 1u>(
                Y_out, out_dtype, X_fp8, W_fp8, a_scale, b_scale, M, N, K, extra_scale, l2_hints, streaming_store, stream);
        case FP8_TC_TILE_256x128x64_S4:
            return launch_tile_dispatch_out<256u, 128u, 64u, 4u, 2u, 4u, 1u>(
                Y_out, out_dtype, X_fp8, W_fp8, a_scale, b_scale, M, N, K, extra_scale, l2_hints, streaming_store, stream);
        case FP8_TC_TILE_64x128x64_S3:
            return launch_tile_dispatch_out<64u, 128u, 64u, 2u, 2u, 3u, 2u>(
                Y_out, out_dtype, X_fp8, W_fp8, a_scale, b_scale, M, N, K, extra_scale, l2_hints, streaming_store, stream);
        case FP8_TC_TILE_64x128x128_S3:
            return launch_tile_dispatch_out<64u, 128u, 128u, 4u, 2u, 3u, 1u>(
                Y_out, out_dtype, X_fp8, W_fp8, a_scale, b_scale, M, N, K, extra_scale, l2_hints, streaming_store, stream);
        case FP8_TC_TILE_64x256x64_S2:
            return launch_tile_dispatch_out<64u, 256u, 64u, 1u, 4u, 2u, 2u>(
                Y_out, out_dtype, X_fp8, W_fp8, a_scale, b_scale, M, N, K, extra_scale, l2_hints, streaming_store, stream);
        case FP8_TC_TILE_32x256x64_S2:
            return launch_tile_dispatch_out<32u, 256u, 64u, 2u, 4u, 2u, 2u>(
                Y_out, out_dtype, X_fp8, W_fp8, a_scale, b_scale, M, N, K, extra_scale, l2_hints, streaming_store, stream);
        case FP8_TC_TILE_128x128x64_S3:
        default:
            return launch_tile_dispatch_out<128u, 128u, 64u, 2u, 2u, 3u, 2u>(
                Y_out, out_dtype, X_fp8, W_fp8, a_scale, b_scale, M, N, K, extra_scale, l2_hints, streaming_store, stream);
    }
}

bool launch_fp8_hc_down_silu_quant_tc(
    uint8_t* dst_fp8,
    float* dst_scale,
    const uint8_t* X_fp8,
    const float* x_scale,
    const uint8_t* W_down_fp8,
    const float* w_scale,
    float* d_splitk_ws,
    size_t splitk_ws_bytes,
    uint32_t M,
    uint32_t Tp,
    uint32_t N,
    uint32_t K,
    uint32_t hc,
    cudaStream_t stream,
    uint32_t splitk_override,
    uint32_t hc_mode)
{
    if (!dst_fp8 || !dst_scale || !x_scale || !w_scale || hc == 0u || Tp < M) return false;
    if (!fp8_prefill_tc_supported(X_fp8, W_down_fp8, M, N, K)) return false;
    if ((N & 15u) != 0u) return false;

    const float inv_hc = 1.0f / static_cast<float>(hc);
    uint32_t mode = hc_mode;
    if (mode == 0u) {
        if (d_splitk_ws != nullptr && fp8_prefill_tc_splitk_ws_bytes(M, N, 3u) <= splitk_ws_bytes && K >= 4096u) {
            mode = 5u; /* Split-K 64x128x64_S3 (fastest L2-HOT in real Qwen4 L2-strip!) */
        } else {
            mode = (N == 256u && (K & 127u) == 0u) ? 2u : 1u; /* FUSED_32x256_128 (fastest Cold-DRAM, zero scratch!) */
        }
    }

    if ((mode >= 1u && mode <= 3u) && N == 256u) {
        if (mode == 2u && (K & 127u) == 0u) {
            CUtensorMap tmapA{}, tmapB{};
            if (!encode_tma_2d_u8_cached(tmapA, X_fp8, M, K, 128u, 32u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) return false;
            if (!encode_tma_2d_u8_cached(tmapB, W_down_fp8, 256u, K, 128u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) return false;
            constexpr uint32_t kSmem = 2u * (32u + 256u) * 128u + 128u;
            if (!ensure_kernel_smem<k_fp8_hc_down_fused_single<32u, 128u, 2u, 2u, 1u>>(kSmem, true)) return false;
            k_fp8_hc_down_fused_single<32u, 128u, 2u, 2u, 1u><<<(Tp + 31u) / 32u, 256, kSmem, stream>>>(
                tmapA, tmapB, dst_fp8, dst_scale, x_scale, w_scale, M, Tp, K, inv_hc);
            return cudaGetLastError() == cudaSuccess;
        }
        if (mode == 3u) {
            CUtensorMap tmapA{}, tmapB{};
            if (!encode_tma_2d_u8_cached(tmapA, X_fp8, M, K, 64u, 32u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) return false;
            if (!encode_tma_2d_u8_cached(tmapB, W_down_fp8, 256u, K, 64u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) return false;
            constexpr uint32_t kSmem = 2u * (32u + 256u) * 64u + 128u; /* 36,992 B -> 2 CTAs/SM! */
            if (!ensure_kernel_smem<k_fp8_hc_down_fused_single<32u, 64u, 2u, 2u, 2u>>(kSmem, true)) return false;
            k_fp8_hc_down_fused_single<32u, 64u, 2u, 2u, 2u><<<(Tp + 31u) / 32u, 256, kSmem, stream>>>(
                tmapA, tmapB, dst_fp8, dst_scale, x_scale, w_scale, M, Tp, K, inv_hc);
            return cudaGetLastError() == cudaSuccess;
        }
        CUtensorMap tmapA{}, tmapB{};
        if (!encode_tma_2d_u8_cached(tmapA, X_fp8, M, K, 64u, 16u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) return false;
        if (!encode_tma_2d_u8_cached(tmapB, W_down_fp8, 256u, K, 64u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) return false;
        constexpr uint32_t kSmem = 2u * (16u + 256u) * 64u + 128u;
        if (!ensure_kernel_smem<k_fp8_hc_down_fused_single<16u, 64u, 1u, 2u, 2u>>(kSmem, true)) return false;
        k_fp8_hc_down_fused_single<16u, 64u, 1u, 2u, 2u><<<(Tp + 15u) / 16u, 128, kSmem, stream>>>(
            tmapA, tmapB, dst_fp8, dst_scale, x_scale, w_scale, M, Tp, K, inv_hc);
        return cudaGetLastError() == cudaSuccess;
    }

    if (!d_splitk_ws) return false;
    uint32_t split_k = splitk_override;
    if (split_k == 0u) split_k = 3u;
    const uint32_t k_unit = (mode == 4u && (K & 127u) == 0u) ? 128u : 64u;
    split_k = std::max(1u, std::min<uint32_t>(split_k, K / k_unit));
    while (split_k > 1u && fp8_prefill_tc_splitk_ws_bytes(M, N, split_k) > splitk_ws_bytes) --split_k;
    if (fp8_prefill_tc_splitk_ws_bytes(M, N, split_k) > splitk_ws_bytes) return false;

    const uint32_t l2_hints = 2u;
    bool ok = false;
    if (mode == 4u && (K & 127u) == 0u) {
        ok = launch_tile_impl<32u, 256u, 128u, 2u, 4u, 2u, 1u, 3u, false>(
            d_splitk_ws, X_fp8, W_down_fp8, nullptr, nullptr, M, N, K, 1.0f, split_k, l2_hints, stream);
    } else if (mode == 6u) {
        ok = launch_tile_impl<64u, 128u, 64u, 4u, 2u, 3u, 2u, 3u, false>(
            d_splitk_ws, X_fp8, W_down_fp8, nullptr, nullptr, M, N, K, 1.0f, split_k, l2_hints, stream);
    } else {
        ok = launch_tile_impl<64u, 128u, 64u, 2u, 2u, 3u, 2u, 3u, false>(
            d_splitk_ws, X_fp8, W_down_fp8, nullptr, nullptr, M, N, K, 1.0f, split_k, l2_hints, stream);
    }
    if (!ok) return false;

    k_fp8_hc_down_splitk_silu_quant<<<Tp, 128, 0, stream>>>(
        dst_fp8, dst_scale, d_splitk_ws, w_scale, x_scale, M, Tp, N, inv_hc, split_k);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_fp8_hc_down_silu_quant_tc_gs(
    uint8_t* dst_fp8,
    float* dst_scale,
    const uint8_t* X_fp8,
    const float* x_scale,
    const uint8_t* W_down_fp8,
    const float* w_scale,
    uint32_t M,
    uint32_t Tp,
    uint32_t N,
    uint32_t K,
    uint32_t hc,
    cudaStream_t stream,
    uint32_t max_ctas,
    uint32_t gs_mode,
    bool keep_x_l2)
{
    if (!dst_fp8 || !dst_scale || !x_scale || !w_scale || hc == 0u || Tp < M || N != 256u) return false;
    if (!fp8_prefill_tc_supported(X_fp8, W_down_fp8, M, N, K)) return false;

    const float inv_hc = 1.0f / static_cast<float>(hc);
    uint32_t mode = gs_mode;
    if (mode == 2u && (K & 127u) != 0u) mode = 3u;
    if (mode < 1u || mode > 3u) mode = 3u;

    if (mode == 2u) {
        CUtensorMap tmapA{}, tmapB{};
        if (!encode_tma_2d_u8_cached(tmapA, X_fp8, M, K, 128u, 32u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) return false;
        if (!encode_tma_2d_u8_cached(tmapB, W_down_fp8, 256u, K, 128u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) return false;
        constexpr uint32_t kSmem = 2u * (32u + 256u) * 128u + 1152u;
        const uint32_t n_tiles = (Tp + 31u) / 32u;
        const uint32_t grid    = (max_ctas > 0u) ? std::min(max_ctas, n_tiles) : n_tiles;
        if (keep_x_l2) {
            if (!ensure_kernel_smem<k_fp8_hc_down_fused_single_gs<32u, 128u, 2u, 2u, 1u, true>>(kSmem, true)) return false;
            k_fp8_hc_down_fused_single_gs<32u, 128u, 2u, 2u, 1u, true><<<grid, 256, kSmem, stream>>>(
                tmapA, tmapB, dst_fp8, dst_scale, x_scale, w_scale, M, Tp, K, inv_hc, n_tiles);
        } else {
            if (!ensure_kernel_smem<k_fp8_hc_down_fused_single_gs<32u, 128u, 2u, 2u, 1u, false>>(kSmem, true)) return false;
            k_fp8_hc_down_fused_single_gs<32u, 128u, 2u, 2u, 1u, false><<<grid, 256, kSmem, stream>>>(
                tmapA, tmapB, dst_fp8, dst_scale, x_scale, w_scale, M, Tp, K, inv_hc, n_tiles);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    if (mode == 3u) {
        CUtensorMap tmapA{}, tmapB{};
        if (!encode_tma_2d_u8_cached(tmapA, X_fp8, M, K, 64u, 32u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) return false;
        if (!encode_tma_2d_u8_cached(tmapB, W_down_fp8, 256u, K, 64u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) return false;
        constexpr uint32_t kSmem = 2u * (32u + 256u) * 64u + 1152u; /* ~38 KiB -> 2 CTAs/SM! */
        const uint32_t n_tiles = (Tp + 31u) / 32u;
        const uint32_t grid    = (max_ctas > 0u) ? std::min(max_ctas, n_tiles) : n_tiles;
        if (keep_x_l2) {
            if (!ensure_kernel_smem<k_fp8_hc_down_fused_single_gs<32u, 64u, 2u, 2u, 2u, true>>(kSmem, true)) return false;
            k_fp8_hc_down_fused_single_gs<32u, 64u, 2u, 2u, 2u, true><<<grid, 256, kSmem, stream>>>(
                tmapA, tmapB, dst_fp8, dst_scale, x_scale, w_scale, M, Tp, K, inv_hc, n_tiles);
        } else {
            if (!ensure_kernel_smem<k_fp8_hc_down_fused_single_gs<32u, 64u, 2u, 2u, 2u, false>>(kSmem, true)) return false;
            k_fp8_hc_down_fused_single_gs<32u, 64u, 2u, 2u, 2u, false><<<grid, 256, kSmem, stream>>>(
                tmapA, tmapB, dst_fp8, dst_scale, x_scale, w_scale, M, Tp, K, inv_hc, n_tiles);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    CUtensorMap tmapA{}, tmapB{};
    if (!encode_tma_2d_u8_cached(tmapA, X_fp8, M, K, 64u, 16u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) return false;
    if (!encode_tma_2d_u8_cached(tmapB, W_down_fp8, 256u, K, 64u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) return false;
    constexpr uint32_t kSmem = 2u * (16u + 256u) * 64u + 1152u; /* ~36 KiB -> 2 CTAs/SM! */
    const uint32_t n_tiles = (Tp + 15u) / 16u;
    const uint32_t grid    = (max_ctas > 0u) ? std::min(max_ctas, n_tiles) : n_tiles;
    if (keep_x_l2) {
        if (!ensure_kernel_smem<k_fp8_hc_down_fused_single_gs<16u, 64u, 1u, 2u, 2u, true>>(kSmem, true)) return false;
        k_fp8_hc_down_fused_single_gs<16u, 64u, 1u, 2u, 2u, true><<<grid, 128, kSmem, stream>>>(
            tmapA, tmapB, dst_fp8, dst_scale, x_scale, w_scale, M, Tp, K, inv_hc, n_tiles);
    } else {
        if (!ensure_kernel_smem<k_fp8_hc_down_fused_single_gs<16u, 64u, 1u, 2u, 2u, false>>(kSmem, true)) return false;
        k_fp8_hc_down_fused_single_gs<16u, 64u, 1u, 2u, 2u, false><<<grid, 128, kSmem, stream>>>(
            tmapA, tmapB, dst_fp8, dst_scale, x_scale, w_scale, M, Tp, K, inv_hc, n_tiles);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_fp8_shared_gate_up_swiglu_quant_tc(
    uint8_t* dst_fp8,
    float* dst_scale,
    const uint8_t* X_fp8,
    const float* x_scale,
    const uint8_t* W_gate_fp8,
    const float* wg_scale,
    const uint8_t* W_up_fp8,
    const float* wu_scale,
    uint32_t M,
    uint32_t Tp,
    uint32_t N,
    uint32_t K,
    cudaStream_t stream,
    uint32_t swiglu_mode)
{
    if (!dst_fp8 || !dst_scale || !x_scale || !wg_scale || !wu_scale || Tp < M) return false;
    if (N != 512u || !fp8_prefill_tc_supported(X_fp8, W_gate_fp8, M, N, K)) return false;
    if (!W_up_fp8 || (reinterpret_cast<uintptr_t>(W_up_fp8) & 15u) != 0u) return false;

    const uint32_t mode = (swiglu_mode != 0u) ? swiglu_mode : ((M >= 2048u) ? 3u : ((M >= 512u) ? 2u : 1u));
    const uint32_t bm = (mode == 3u) ? 48u : ((mode == 2u) ? 32u : 16u);

    CUtensorMap tmapA{}, tmapWg{}, tmapWu{};
    if (!encode_tma_2d_u8_cached(tmapA,  X_fp8,      M,    K, 64u, bm,   CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) return false;
    if (!encode_tma_2d_u8_cached(tmapWg, W_gate_fp8, 512u, K, 64u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) return false;
    if (!encode_tma_2d_u8_cached(tmapWu, W_up_fp8,   512u, K, 64u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) return false;

    if (mode == 3u) {
        constexpr uint32_t kSmem = 2u * (48u + 512u) * 64u + 128u; /* 71,808 B */
        if (!ensure_kernel_smem<k_fp8_shared_gate_up_swiglu_quant<48u>>(kSmem, true)) return false;
        k_fp8_shared_gate_up_swiglu_quant<48u><<<(Tp + 47u) / 48u, 256, kSmem, stream>>>(
            tmapA, tmapWg, tmapWu, dst_fp8, dst_scale, x_scale, wg_scale, wu_scale, M, Tp, K);
    } else if (mode == 2u) {
        constexpr uint32_t kSmem = 2u * (32u + 512u) * 64u + 128u; /* 69,760 B */
        if (!ensure_kernel_smem<k_fp8_shared_gate_up_swiglu_quant<32u>>(kSmem, true)) return false;
        k_fp8_shared_gate_up_swiglu_quant<32u><<<(Tp + 31u) / 32u, 256, kSmem, stream>>>(
            tmapA, tmapWg, tmapWu, dst_fp8, dst_scale, x_scale, wg_scale, wu_scale, M, Tp, K);
    } else {
        constexpr uint32_t kSmem = 2u * (16u + 512u) * 64u + 128u; /* 67,712 B */
        if (!ensure_kernel_smem<k_fp8_shared_gate_up_swiglu_quant<16u>>(kSmem, true)) return false;
        k_fp8_shared_gate_up_swiglu_quant<16u><<<(Tp + 15u) / 16u, 256, kSmem, stream>>>(
            tmapA, tmapWg, tmapWu, dst_fp8, dst_scale, x_scale, wg_scale, wu_scale, M, Tp, K);
    }
    return cudaGetLastError() == cudaSuccess;
}

} // namespace qwen4
