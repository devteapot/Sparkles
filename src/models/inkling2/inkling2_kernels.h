#pragma once
/*
 * Pure host kernel launcher declarations for the bespoke Inkling-2-Mini SM121 backend.
 */

#include "inkling2_config.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace sparkles {
namespace ink2 {

/* 1. Embedding + embed_norm: tokens[M] -> out[M, H] (BF16) */
void launch_embed_norm(const int32_t* d_tokens,
                       const __nv_bfloat16* d_embed,
                       const __nv_bfloat16* d_embed_norm_w,
                       __nv_bfloat16* d_out,
                       uint32_t M,
                       cudaStream_t stream);

/* 2. BlockAttentionResidual:
 *    block_states[num_blocks, M, H] (BF16) + partial[M, H] (FP32 or BF16) -> out[num_q, M, H] (FP32)
 *    If partial_is_fp32 == false, partial_bf16 is used instead of partial_f32. */
void launch_block_attn_res(const __nv_bfloat16* const* d_block_ptrs,
                           uint32_t num_blocks,
                           const float* d_partial_f32,
                           const __nv_bfloat16* d_partial_bf16,
                           const float* d_queries, /* [num_q, H] FP32 */
                           uint32_t num_q,
                           float* d_out,           /* [num_q, M, H] FP32 */
                           uint32_t M,
                           cudaStream_t stream);

/* Fused single-query BlockAttentionResidual + RMSNorm -> BF16 (eliminates d_attn_in/d_mlp_in write+read) */
void launch_block_attn_res_rmsnorm(const __nv_bfloat16* const* d_block_ptrs,
                                   uint32_t num_blocks,
                                   const float* d_partial_f32,
                                   const __nv_bfloat16* d_partial_bf16,
                                   const float* d_query,        /* [H] FP32 */
                                   const __nv_bfloat16* d_norm_w, /* [H] BF16 */
                                   __nv_bfloat16* d_out,        /* [M, H] BF16 */
                                   uint32_t M,
                                   cudaStream_t stream);

/* Fused 3-query BlockAttentionResidual + 3x RMSNorm for full layers (no messages) */
void launch_block_attn_res_3q_rmsnorm(const __nv_bfloat16* const* d_block_ptrs,
                                      uint32_t num_blocks,
                                      const __nv_bfloat16* d_partial_bf16,
                                      const float* d_queries,        /* [3, H] FP32 */
                                      const __nv_bfloat16* d_qw,
                                      const __nv_bfloat16* d_kw,
                                      const __nv_bfloat16* d_vw,
                                      __nv_bfloat16* d_q_out,
                                      __nv_bfloat16* d_k_out,
                                      __nv_bfloat16* d_v_out,
                                      uint32_t M,
                                      cudaStream_t stream);

/* 3. MessageGate:
 *    y = (1 - tanh(W_f @ z)) * h + tanh(W_g @ z) * m, where z = W_d @ cat(norm(h), norm(m)) */
void launch_message_gate_prep(const float* d_h,
                              const float* d_m,
                              __nv_bfloat16* d_cat_normed, /* [M, 2*H] BF16 */
                              uint32_t M,
                              cudaStream_t stream);

void launch_message_gate_apply(const float* d_h,
                               const float* d_m,
                               const float* d_z,           /* [M, 64] FP32 */
                               const __nv_bfloat16* d_w_forget, /* [H, 64] BF16 */
                               const __nv_bfloat16* d_w_gain,   /* [H, 64] BF16 */
                               float* d_out,               /* [M, H] FP32 */
                               uint32_t M,
                               cudaStream_t stream);

/* 4. RMSNorm: in[M, H] (FP32 or BF16) * w[H] (BF16) -> out[M, H] (BF16) */
void launch_rmsnorm_f32_to_bf16(const float* d_in,
                                const __nv_bfloat16* d_w,
                                __nv_bfloat16* d_out,
                                uint32_t M,
                                cudaStream_t stream);

void launch_rmsnorm_bf16_to_bf16(const __nv_bfloat16* d_in,
                                 const __nv_bfloat16* d_w,
                                 __nv_bfloat16* d_out,
                                 uint32_t M,
                                 cudaStream_t stream);

/* 5. Vectorized 2-row-per-warp 256-bit L2::evict_first BF16 GEMV & Fused Attention Projections */
void launch_bf16_gemv_bf16(const __nv_bfloat16* d_x,
                           const __nv_bfloat16* d_w,
                           __nv_bfloat16* d_y,
                           uint32_t M, uint32_t N, uint32_t K,
                           cudaStream_t stream);

void launch_bf16_gemv_f32(const __nv_bfloat16* d_x,
                          const __nv_bfloat16* d_w,
                          float* d_y,
                          uint32_t M, uint32_t N, uint32_t K,
                          cudaStream_t stream);

/* Direct zero-scratch small-batch (2 <= M <= 8) BF16 GEMM matching M=1 reduction order */
void launch_bf16_gemm_small_bf16(const __nv_bfloat16* d_x,
                                 const __nv_bfloat16* d_w,
                                 __nv_bfloat16* d_y,
                                 uint32_t M, uint32_t N, uint32_t K,
                                 cudaStream_t stream);

void launch_bf16_gemm_small_f32(const __nv_bfloat16* d_x,
                                const __nv_bfloat16* d_w,
                                float* d_y,
                                uint32_t M, uint32_t N, uint32_t K,
                                cudaStream_t stream);

/* Fused Q(3072)+R(384)+Gate(3072)+Sink(24,f32) [+ optional K(1024)+V(1024) when wk!=nullptr] for M==1 decode */
void launch_bf16_gemv_attn_fused(const __nv_bfloat16* d_x,
                                 const __nv_bfloat16* d_wq,
                                 const __nv_bfloat16* d_wr,
                                 const __nv_bfloat16* d_wgate,
                                 const __nv_bfloat16* d_wsink,
                                 const __nv_bfloat16* d_wk,
                                 const __nv_bfloat16* d_wv,
                                 __nv_bfloat16* d_q_out,
                                 __nv_bfloat16* d_r_out,
                                 __nv_bfloat16* d_gate_out,
                                 float* d_sink_out,
                                 __nv_bfloat16* d_k_out,
                                 __nv_bfloat16* d_v_out,
                                 cudaStream_t stream);

/* Fused K/V(1024, bf16) + dyn_sconv weight_proj(32, f32) for M==1 full-attention decode */
void launch_bf16_gemv_kv_dynw_fused(const __nv_bfloat16* d_x,
                                    const __nv_bfloat16* d_wkv,
                                    const __nv_bfloat16* d_wwp,
                                    __nv_bfloat16* d_kv_out,
                                    float* d_dynw_out,
                                    cudaStream_t stream);

/* 6. Static & Dynamic ShortConvolution (k=4):
 *    For prefill (single session, T tokens): updates d_state[3, C] in-place (unless write_state == false,
 *    used by transactional M=8 speculative verify which saves pre-conv inputs to d_save_in).
 *    For batched decode (B slots, 1 token each): updates d_state_base[slot_id * state_stride] in-place. */
void launch_static_sconv_prefill(const __nv_bfloat16* d_x,  /* [T, C] */
                                 const float* d_w,          /* [C, 4] FP32 (w[0]=t-3..w[3]=t) */
                                 float* d_state,            /* [3, C] FP32 (0=t-3, 1=t-2, 2=t-1) */
                                 __nv_bfloat16* d_out,      /* [T, C] */
                                 uint32_t T, uint32_t C,
                                 cudaStream_t stream,
                                 bool write_state = true,
                                 __nv_bfloat16* d_save_in = nullptr);

void launch_static_sconv_decode(const __nv_bfloat16* d_x,   /* [B, C] */
                                const float* d_w,           /* [C, 4] FP32 */
                                float* d_state_pool,        /* [max_batch, state_stride] */
                                uint32_t state_stride,
                                uint32_t state_offset,
                                const uint32_t* d_slot_ids, /* [B] */
                                __nv_bfloat16* d_out,       /* [B, C] */
                                uint32_t B, uint32_t C,
                                cudaStream_t stream);

void launch_dynamic_sconv_prefill(const __nv_bfloat16* d_x,    /* [T, 1024] */
                                  const float* d_dyn_w,        /* [T, 8, 4] FP32 (lag 0..3) */
                                  const __nv_bfloat16* d_stat_w, /* [4, 1024] BF16 (lag 0..3) */
                                  float* d_state,              /* [3, 1024] FP32 */
                                  __nv_bfloat16* d_out,        /* [T, 1024] */
                                  uint32_t T,
                                  cudaStream_t stream,
                                  bool write_state = true,
                                  __nv_bfloat16* d_save_in = nullptr);

void launch_dynamic_sconv_decode(const __nv_bfloat16* d_x,     /* [B, 1024] */
                                 const float* d_dyn_w,         /* [B, 8, 4] FP32 */
                                 const __nv_bfloat16* d_stat_w,/* [4, 1024] BF16 */
                                 float* d_state_pool,
                                 uint32_t state_stride,
                                 uint32_t state_offset,
                                 const uint32_t* d_slot_ids,
                                 __nv_bfloat16* d_out,         /* [B, 1024] */
                                 uint32_t B,
                                 cudaStream_t stream);

/* 7. Q / K / V / Rel post-projection norms & KV cache store */
void launch_q_rel_norm(const __nv_bfloat16* d_q_in,     /* [M, 24, 128] */
                       const __nv_bfloat16* d_q_scale,  /* [24, 128] */
                       __nv_bfloat16* d_q_out,          /* [M, 24, 128] */
                       const __nv_bfloat16* d_r_in,     /* [M, 24, 16] */
                       const __nv_bfloat16* d_r_scale,  /* [24, 16] */
                       __nv_bfloat16* d_r_out,          /* [M, 24, 16] */
                       const uint32_t* d_pos,           /* [M] */
                       bool is_full,
                       uint32_t M,
                       cudaStream_t stream);

/* Normalize K (L2Clip) and V (UnweightedRMSNorm) into scratch buffers (for race-free chunked SWA prefill) */
void launch_kv_norm_only(const __nv_bfloat16* d_k_in,  /* [M, 8, 128] */
                         const __nv_bfloat16* d_v_in,  /* [M, 8, 128] */
                         __nv_bfloat16* d_k_out,       /* [M, 8, 128] */
                         __nv_bfloat16* d_v_out,       /* [M, 8, 128] */
                         uint32_t M,
                         cudaStream_t stream);

/* Commit the last min(M, 1024) normalized tokens from scratch into sliding ring after prefill attention */
void launch_kv_ring_commit_sliding(const __nv_bfloat16* d_k_norm, /* [M, 8, 128] */
                                   const __nv_bfloat16* d_v_norm, /* [M, 8, 128] */
                                   __nv_bfloat16* d_ring_k,       /* [max_batch, 40, 1024, 8, 128] */
                                   __nv_bfloat16* d_ring_v,
                                   uint32_t swa_idx,
                                   uint32_t sess,
                                   uint32_t start_pos,
                                   uint32_t M,
                                   cudaStream_t stream);

/* Normalize K (L2Clip) and V (UnweightedRMSNorm) and write directly to sliding ring (decode, 1 tok/slot) */
void launch_kv_norm_store_sliding(const __nv_bfloat16* d_k_in,  /* [M, 8, 128] */
                                  const __nv_bfloat16* d_v_in,  /* [M, 8, 128] */
                                  __nv_bfloat16* d_ring_k,      /* [max_batch, 40, 1024, 8, 128] */
                                  __nv_bfloat16* d_ring_v,
                                  uint32_t swa_idx,
                                  const uint32_t* d_slot_ids,   /* [M] (or nullptr -> slot0) */
                                  const uint32_t* d_pos,        /* [M] */
                                  uint32_t M,
                                  cudaStream_t stream);

void launch_kv_norm_store_full(const __nv_bfloat16* d_k_in,     /* [M, 8, 128] */
                               const __nv_bfloat16* d_v_in,     /* [M, 8, 128] */
                               __nv_bfloat16* d_pool_k,         /* [num_pages, 8_full, 16, 8, 128] */
                               __nv_bfloat16* d_pool_v,
                               uint32_t full_idx,
                               const int32_t* d_page_tables,    /* [max_batch, max_pages_per_seq] */
                               uint32_t max_pages_per_seq,
                               const uint32_t* d_slot_ids,      /* [M] (or nullptr -> slot0) */
                               const uint32_t* d_pos,           /* [M] */
                               uint32_t M,
                               cudaStream_t stream);

/* 8. Relative logits: R[M, 24, 16] @ proj[16, 1024] -> rel_logits[M, 24, 1024] (BF16) */
void launch_rel_logits(const __nv_bfloat16* d_r,        /* [M, 24, 16] */
                       const __nv_bfloat16* d_proj,     /* [16, 1024] */
                       __nv_bfloat16* d_rel_logits,     /* [M, 24, 1024] */
                       uint32_t M,
                       cudaStream_t stream);

/* 9. Attention (Sliding W=1024 ring & Full paged KV) with RelBias + Per-Token Sink + Sigmoid Gate */
void launch_attn_sliding_prefill(const __nv_bfloat16* d_q,          /* [M, 24, 128] */
                                 const __nv_bfloat16* d_ring_k,     /* [max_batch, 40, 1024, 8, 128] */
                                 const __nv_bfloat16* d_ring_v,
                                 const __nv_bfloat16* d_chunk_k,    /* [M, 8, 128] normalized */
                                 const __nv_bfloat16* d_chunk_v,    /* [M, 8, 128] normalized */
                                 uint32_t swa_idx,
                                 uint32_t sess,
                                 uint32_t start_pos,
                                 const __nv_bfloat16* d_rel_logits, /* [M, 24, 1024] */
                                 const float* d_sinks,              /* [M, 24] */
                                 const __nv_bfloat16* d_gate,       /* [M, 3072] */
                                 __nv_bfloat16* d_out,              /* [M, 3072] (gated!) */
                                 uint32_t M,
                                 cudaStream_t stream);

void launch_attn_sliding(const __nv_bfloat16* d_q,          /* [M, 24, 128] */
                         const __nv_bfloat16* d_ring_k,     /* [max_batch, 40, 1024, 8, 128] */
                         const __nv_bfloat16* d_ring_v,
                         uint32_t swa_idx,
                         const __nv_bfloat16* d_rel_logits, /* [M, 24, 1024] */
                         const float* d_sinks,              /* [M, 24] */
                         const __nv_bfloat16* d_gate,       /* [M, 3072] */
                         const uint32_t* d_slot_ids,        /* [M] (or nullptr -> slot0) */
                         const uint32_t* d_pos,             /* [M] */
                         __nv_bfloat16* d_out,              /* [M, 3072] (gated!) */
                         uint32_t M,
                         cudaStream_t stream);

void launch_attn_full(const __nv_bfloat16* d_q,             /* [M, 24, 128] */
                      const __nv_bfloat16* d_pool_k,        /* [num_pages, 8_full, 16, 8, 128] */
                      const __nv_bfloat16* d_pool_v,
                      uint32_t full_idx,
                      const int32_t* d_page_tables,         /* [max_batch, max_pages_per_seq] */
                      uint32_t max_pages_per_seq,
                      const __nv_bfloat16* d_rel_logits,    /* [M, 24, 1024] */
                      const float* d_sinks,                 /* [M, 24] */
                      const __nv_bfloat16* d_gate,          /* [M, 3072] */
                      const uint32_t* d_slot_ids,           /* [M] (or nullptr -> slot0) */
                      const uint32_t* d_pos,                /* [M] */
                      __nv_bfloat16* d_out,                 /* [M, 3072] (gated!) */
                      uint32_t M,
                      cudaStream_t stream);

/* 10. Residual updates */
void launch_residual_add_bf16_to_f32(const __nv_bfloat16* d_a,
                                     const __nv_bfloat16* d_b,
                                     float* d_out,
                                     uint32_t n_elems,
                                     cudaStream_t stream);

void launch_bf16_to_f32(const __nv_bfloat16* d_in, float* d_out, uint32_t n_elems, cudaStream_t stream);

void launch_residual_add_f32_bf16_to_bf16(const float* d_res,
                                          const __nv_bfloat16* d_delta,
                                          __nv_bfloat16* d_out,
                                          uint32_t n_elems,
                                          cudaStream_t stream);

/* 11. MoE Router (parallel multi-CTA) + Native NVFP4 (L0..19) & MXFP8 (L20..23) Experts */
void launch_moe_router(const __nv_bfloat16* d_x,       /* [M, H] */
                       const __nv_bfloat16* d_w,       /* [128, H] */
                       const float* d_bias,            /* [128] */
                       float* d_router_scores,         /* [M, 128] scratch */
                       float* d_router_biased,         /* [M, 128] scratch */
                       int32_t* d_top_idx,             /* [M, 8] */
                       float* d_top_w,                 /* [M, 8] */
                       uint32_t M,
                       cudaStream_t stream);

void launch_moe_nvfp4(const __nv_bfloat16* d_x,        /* [M, H] */
                      const int32_t* d_top_idx,        /* [M, 8] */
                      const float* d_top_w,            /* [M, 8] */
                      const uint8_t* d_w13,            /* [128, 2304, 1152] */
                      const uint8_t* d_w13_scale,      /* [128, 2304, 144] F8_E4M3 */
                      const float* d_w13_factor,       /* [128] = amax / denom */
                      const uint8_t* d_w2,             /* [128, 2304, 576] */
                      const uint8_t* d_w2_scale,       /* [128, 2304, 72] F8_E4M3 */
                      const float* d_w2_factor,        /* [128] = amax / denom */
                      __nv_bfloat16* d_act_buf,        /* [M, 8, 1152] scratch */
                      __nv_bfloat16* d_out,            /* [M, H] */
                      uint32_t M,
                      cudaStream_t stream);

void launch_moe_mxfp8(const __nv_bfloat16* d_x,        /* [M, H] */
                      const int32_t* d_top_idx,        /* [M, 8] */
                      const float* d_top_w,            /* [M, 8] */
                      const uint8_t* d_w13,            /* [128, 2304, 2304] F8_E4M3 */
                      const uint8_t* d_w13_scale,      /* [128, 2304, 72] UE8M0 */
                      const uint8_t* d_w2,             /* [128, 2304, 1152] F8_E4M3 */
                      const uint8_t* d_w2_scale,       /* [128, 2304, 36] UE8M0 */
                      __nv_bfloat16* d_act_buf,        /* [M, 8, 1152] scratch */
                      __nv_bfloat16* d_out,            /* [M, H] */
                      uint32_t M,
                      cudaStream_t stream);

/* 12. Logit softcap (in-place FP32) + parallel 64-CTA greedy argmax */
void launch_logit_softcap(float* d_logits, uint32_t M, uint32_t V, cudaStream_t stream);

void launch_argmax_f32(const float* d_logits,
                       float* d_tmp_vals,   /* [M * 64] scratch */
                       int32_t* d_tmp_idxs, /* [M * 64] scratch */
                       int32_t* d_out_tok,
                       uint32_t M, uint32_t V, cudaStream_t stream);

/* 13. Copy a full-attention paged KV page (all 8 full logical layers, 16 tokens) */
void launch_copy_kv_page(__nv_bfloat16* d_pool_k,
                         __nv_bfloat16* d_pool_v,
                         int32_t dst_page,
                         int32_t src_page,
                         cudaStream_t stream);

/* 14. Transactional M=8 DSpark speculative verify/commit helpers (slot 0) */
void launch_prep_verify_m8_inputs(int32_t anchor_tok,
                                  const int32_t* d_draft_out,
                                  uint32_t start_pos,
                                  int32_t* d_tok_in,
                                  uint32_t* d_pos_in,
                                  uint32_t* d_slot_in,
                                  cudaStream_t stream);

/* Single-launch exact sconv prefix commit across all 48 logical layers for acc in 1..8 */
void launch_sconv_commit_prefix(float* d_sconv_slot0,
                                const __nv_bfloat16* d_verify_in,
                                uint32_t acc,
                                cudaStream_t stream);

/* Single-launch exact sliding-window KV ring commit across all 40 SWA layers for acc in 1..8 */
void launch_swa_verify_commit_all(const __nv_bfloat16* d_verify_k,
                                  const __nv_bfloat16* d_verify_v,
                                  __nv_bfloat16* d_ring_k,
                                  __nv_bfloat16* d_ring_v,
                                  uint32_t start_pos,
                                  uint32_t acc,
                                  cudaStream_t stream);

} /* namespace ink2 */
} /* namespace sparkles */
