#pragma once

// CUDA kernels for the Qwen4-35B-A3B Vision Transformer (qwen4_moe_vision):
//   - patch_embed bias + 4-tap bilinear pos_embed interpolation
//   - 2D axial ViT RoPE table computation
//   - LayerNorm (mean + variance, eps=1e-6, BF16 weight & bias)
//   - QKV bias + split to head-major [H, N, D] + 2D axial RoPE on Q and K
//   - Tiled bidirectional FlashAttention over cu_seqlens (O(N) VRAM, exact FP32 softmax)
//   - Bias + residual add, bias + gelu_pytorch_tanh, bias + gelu_erf, bias-only

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace qwengine::kernels {

// out[n, d] = bf16(float(patch_out[n, d]) + float(bias[d]) + sum_{k=0..3} w[n,k]*pos_embed[idx[n,k], d])
void vision_patch_bias_pos_embed(const __nv_bfloat16* patch_out, const __nv_bfloat16* bias,
                                 const __nv_bfloat16* pos_embed, const int32_t* interp_indices,
                                 const float* interp_weights, int32_t num_patches,
                                 int32_t hidden_size, __nv_bfloat16* out, cudaStream_t stream);

// Computes cos_out[N, head_dim/2] and sin_out[N, head_dim/2] in FP32 from pos_hw[N, 2] (row, col).
// For head_dim=72: spatial_dim=36, 18 freqs for H (cols 0..17), 18 freqs for W (cols 18..35).
void vision_compute_axial_rope(const int32_t* pos_hw, int32_t num_patches, int32_t head_dim,
                               float rope_theta, float* cos_out, float* sin_out,
                               cudaStream_t stream);

// Exact nn.LayerNorm(hidden_size, eps=1e-6) with BF16 weight & bias -> BF16 out.
void vision_layernorm(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                      const __nv_bfloat16* bias, int32_t rows, int32_t hidden_size, float eps,
                      __nv_bfloat16* out, cudaStream_t stream);

// Adds qkv_bias[3*H*D], splits [N, 3, H, D] into head-major Q, K, V [H, N, D], and applies
// FP32 NeoX 2D axial RoPE (cos/sin [N, D/2]) to Q and K.
void vision_qkv_bias_split_rope(const __nv_bfloat16* qkv, const __nv_bfloat16* qkv_bias,
                                const float* rope_cos, const float* rope_sin, int32_t num_patches,
                                int32_t num_heads, int32_t head_dim, __nv_bfloat16* q_out,
                                __nv_bfloat16* k_out, __nv_bfloat16* v_out, cudaStream_t stream);

// Tiled bidirectional FlashAttention over packed variable-length segments cu_seqlens[num_segs+1].
// q, k, v: BF16 [H, N, D] (head-major). out: BF16 [N, H*D] (token-major).
// Supports D <= 128 (optimized for Qwen4 ViT D=72, H=16).
void vision_flash_attention(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                            const int32_t* cu_seqlens, int32_t num_segments, int32_t max_seg_len,
                            int32_t num_patches, int32_t num_heads, int32_t head_dim,
                            __nv_bfloat16* out, cudaStream_t stream);

// inout[r, d] = bf16(float(inout[r, d]) + float(addend[r, d]) + float(bias[d]))
void vision_bias_residual_add(__nv_bfloat16* inout, const __nv_bfloat16* addend,
                              const __nv_bfloat16* bias, int32_t rows, int32_t cols,
                              cudaStream_t stream);

// out[r, d] = bf16(act(float(in[r, d]) + float(bias[d])))
// act_kind: 0 = identity (bias only), 1 = gelu_pytorch_tanh, 2 = gelu_erf (exact nn.GELU)
void vision_bias_act(const __nv_bfloat16* in, const __nv_bfloat16* bias, int32_t rows, int32_t cols,
                     int32_t act_kind, __nv_bfloat16* out, cudaStream_t stream);

}  // namespace qwengine::kernels
