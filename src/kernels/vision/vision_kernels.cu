#include "kernels/vision/vision.h"

#include "core/device.h"
#include "kernels/common/warp.cuh"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

__global__ void vision_patch_bias_pos_embed_kernel(
    const __nv_bfloat16* __restrict__ patch_out, const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ pos_embed, const int32_t* __restrict__ interp_indices,
    const float* __restrict__ interp_weights, int32_t num_patches, int32_t hidden_size,
    __nv_bfloat16* __restrict__ out) {
    const int n = static_cast<int>(blockIdx.x);
    if (n >= num_patches) return;

    const int i0 = interp_indices[n * 4 + 0];
    const int i1 = interp_indices[n * 4 + 1];
    const int i2 = interp_indices[n * 4 + 2];
    const int i3 = interp_indices[n * 4 + 3];
    const float w0 = interp_weights[n * 4 + 0];
    const float w1 = interp_weights[n * 4 + 1];
    const float w2 = interp_weights[n * 4 + 2];
    const float w3 = interp_weights[n * 4 + 3];

    const int64_t row_off = static_cast<int64_t>(n) * hidden_size;
    const __nv_bfloat16* pe0 = pos_embed + static_cast<int64_t>(i0) * hidden_size;
    const __nv_bfloat16* pe1 = pos_embed + static_cast<int64_t>(i1) * hidden_size;
    const __nv_bfloat16* pe2 = pos_embed + static_cast<int64_t>(i2) * hidden_size;
    const __nv_bfloat16* pe3 = pos_embed + static_cast<int64_t>(i3) * hidden_size;

    for (int d = static_cast<int>(threadIdx.x); d < hidden_size; d += static_cast<int>(blockDim.x)) {
        // Match PyTorch:
        //   hidden = bf16(patch_proj + bias)
        //   pos = bf16(sum_k(float(pos_embed[idx_k]) * w_k))
        //   out = bf16(float(hidden) + float(pos))
        const float h_val =
            __bfloat162float(__float2bfloat16_rn(__bfloat162float(patch_out[row_off + d]) +
                                                 __bfloat162float(bias[d])));
        const float pos_f = __bfloat162float(pe0[d]) * w0 + __bfloat162float(pe1[d]) * w1 +
                            __bfloat162float(pe2[d]) * w2 + __bfloat162float(pe3[d]) * w3;
        const float pos_bf = __bfloat162float(__float2bfloat16_rn(pos_f));
        out[row_off + d] = __float2bfloat16_rn(h_val + pos_bf);
    }
}

__global__ void vision_compute_axial_rope_kernel(const int32_t* __restrict__ pos_hw,
                                                 int32_t num_patches, int32_t half_dim,
                                                 float rope_theta, float* __restrict__ cos_out,
                                                 float* __restrict__ sin_out) {
    const int n = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.y) +
                  static_cast<int>(threadIdx.y);
    const int j = static_cast<int>(threadIdx.x);
    if (n >= num_patches || j >= half_dim) return;

    const int quarter = half_dim / 2;  // 18 for head_dim=72
    const bool is_w = (j >= quarter);
    const int f_idx = is_w ? (j - quarter) : j;
    const int coord = pos_hw[n * 2 + (is_w ? 1 : 0)];
    const float inv_freq = 1.0f / powf(rope_theta, static_cast<float>(2 * f_idx) /
                                                       static_cast<float>(half_dim));
    const float angle = static_cast<float>(coord) * inv_freq;
    float s, c;
    sincosf(angle, &s, &c);
    cos_out[static_cast<int64_t>(n) * half_dim + j] = c;
    sin_out[static_cast<int64_t>(n) * half_dim + j] = s;
}

__global__ void vision_layernorm_kernel(const __nv_bfloat16* __restrict__ x,
                                        const __nv_bfloat16* __restrict__ weight,
                                        const __nv_bfloat16* __restrict__ bias, int32_t rows,
                                        int32_t hidden_size, float eps,
                                        __nv_bfloat16* __restrict__ out) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const __nv_bfloat16* src = x + static_cast<int64_t>(row) * hidden_size;
    __nv_bfloat16* dst = out + static_cast<int64_t>(row) * hidden_size;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = static_cast<int>(blockDim.x) >> 5;

    __shared__ float smem[32];

    float local_sum = 0.0f;
    for (int d = tid; d < hidden_size; d += static_cast<int>(blockDim.x)) {
        local_sum += __bfloat162float(src[d]);
    }
    local_sum = warp_sum(local_sum);
    if (lane == 0) smem[warp] = local_sum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nwarps) ? smem[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) smem[0] = v / static_cast<float>(hidden_size);
    }
    __syncthreads();
    const float mean = smem[0];

    float local_var = 0.0f;
    for (int d = tid; d < hidden_size; d += static_cast<int>(blockDim.x)) {
        const float diff = __bfloat162float(src[d]) - mean;
        local_var += diff * diff;
    }
    local_var = warp_sum(local_var);
    if (lane == 0) smem[warp] = local_var;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nwarps) ? smem[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();
    const float inv_std = smem[0];

    for (int d = tid; d < hidden_size; d += static_cast<int>(blockDim.x)) {
        const float xn = (__bfloat162float(src[d]) - mean) * inv_std;
        const float y = xn * __bfloat162float(weight[d]) + __bfloat162float(bias[d]);
        dst[d] = __float2bfloat16_rn(y);
    }
}

__global__ void vision_qkv_bias_split_rope_kernel(
    const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ qkv_bias,
    const float* __restrict__ rope_cos, const float* __restrict__ rope_sin, int32_t num_patches,
    int32_t num_heads, int32_t head_dim, __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ v_out) {
    // Grid: (num_patches, num_heads), Block: (head_dim / 2) = 36 threads.
    // Each thread handles pair (j, j + half_dim) for Q, K, and V.
    const int n = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int j = static_cast<int>(threadIdx.x);
    const int half_dim = head_dim / 2;
    if (n >= num_patches || h >= num_heads || j >= half_dim) return;

    const int dim = num_heads * head_dim;  // 1152
    const int64_t row_base = static_cast<int64_t>(n) * (3 * dim);
    const int q_col = h * head_dim;
    const int k_col = dim + h * head_dim;
    const int v_col = 2 * dim + h * head_dim;

    const float c = rope_cos[static_cast<int64_t>(n) * half_dim + j];
    const float s = rope_sin[static_cast<int64_t>(n) * half_dim + j];

    // Q (add bias in BF16-rounded linear output, then FP32 RoPE -> BF16)
    const float q0 = __bfloat162float(__float2bfloat16_rn(
        __bfloat162float(qkv[row_base + q_col + j]) + __bfloat162float(qkv_bias[q_col + j])));
    const float q1 = __bfloat162float(__float2bfloat16_rn(
        __bfloat162float(qkv[row_base + q_col + j + half_dim]) +
        __bfloat162float(qkv_bias[q_col + j + half_dim])));

    // K
    const float k0 = __bfloat162float(__float2bfloat16_rn(
        __bfloat162float(qkv[row_base + k_col + j]) + __bfloat162float(qkv_bias[k_col + j])));
    const float k1 = __bfloat162float(__float2bfloat16_rn(
        __bfloat162float(qkv[row_base + k_col + j + half_dim]) +
        __bfloat162float(qkv_bias[k_col + j + half_dim])));

    // V (no RoPE)
    const __nv_bfloat16 v0 = __float2bfloat16_rn(
        __bfloat162float(qkv[row_base + v_col + j]) + __bfloat162float(qkv_bias[v_col + j]));
    const __nv_bfloat16 v1 = __float2bfloat16_rn(
        __bfloat162float(qkv[row_base + v_col + j + half_dim]) +
        __bfloat162float(qkv_bias[v_col + j + half_dim]));

    // Head-major layout: [H, N, D]
    const int64_t dst_base = (static_cast<int64_t>(h) * num_patches + n) * head_dim;
    q_out[dst_base + j] = __float2bfloat16_rn(q0 * c - q1 * s);
    q_out[dst_base + j + half_dim] = __float2bfloat16_rn(q1 * c + q0 * s);
    k_out[dst_base + j] = __float2bfloat16_rn(k0 * c - k1 * s);
    k_out[dst_base + j + half_dim] = __float2bfloat16_rn(k1 * c + k0 * s);
    v_out[dst_base + j] = v0;
    v_out[dst_base + j + half_dim] = v1;
}

// Tiled bidirectional FlashAttention kernel for Qwen4 ViT (head_dim = 72).
// One CTA processes 4 query rows for one (segment, head).
// Each warp owns 1 query row; lane l computes full dot(Q, K[l]) for tile key l in [0..31],
// then online-softmaxes across the 32 lanes and accumulates O in registers.
constexpr int kFaWarps = 4;
constexpr int kFaTileK = 32;
constexpr int kFaHeadDim72 = 72;
constexpr int kFaStride72 = 74;  // 74 bf16 = 37 u32 words -> gcd(37, 32)=1 (zero bank conflicts)

__global__ __launch_bounds__(kFaWarps * 32) void vision_flash_attention_d72_kernel(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V, const int32_t* __restrict__ cu_seqlens,
    int32_t num_patches, int32_t num_heads, float scale, __nv_bfloat16* __restrict__ out) {
    const int q_tile = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int seg = static_cast<int>(blockIdx.z);

    const int seg_start = cu_seqlens[seg];
    const int seg_end = cu_seqlens[seg + 1];
    const int seg_len = seg_end - seg_start;
    const int q_base = q_tile * kFaWarps;
    if (q_base >= seg_len) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_local = q_base + warp;
    const bool q_valid = (q_local < seg_len);
    const int q_global = seg_start + q_local;

    const int64_t head_off = static_cast<int64_t>(head) * num_patches * kFaHeadDim72;
    const __nv_bfloat16* Qh = Q + head_off;
    const __nv_bfloat16* Kh = K + head_off;
    const __nv_bfloat16* Vh = V + head_off;

    __shared__ float s_q[kFaWarps][kFaHeadDim72];
    __shared__ __nv_bfloat16 s_k[kFaTileK][kFaStride72];
    __shared__ __nv_bfloat16 s_v[kFaTileK][kFaStride72];
    __shared__ float s_p[kFaWarps][kFaTileK];

    if (q_valid) {
        const __nv_bfloat16* q_row = Qh + static_cast<int64_t>(q_global) * kFaHeadDim72;
        for (int d = lane; d < kFaHeadDim72; d += 32) {
            s_q[warp][d] = __bfloat162float(q_row[d]);
        }
    }
    __syncwarp();

    float m_acc = -INFINITY;
    float l_acc = 0.0f;
    // Registers for output row of this warp: lane holds d=lane, d=lane+32, and (lane<8) d=lane+64.
    float o0 = 0.0f;
    float o1 = 0.0f;
    float o2 = 0.0f;

    for (int k_tile = 0; k_tile < seg_len; k_tile += kFaTileK) {
        const int k_count = min(kFaTileK, seg_len - k_tile);
        // Cooperatively load K and V tiles: 128 threads load k_count * 72 elements.
        const int total_elems = k_count * kFaHeadDim72;
        for (int idx = tid; idx < total_elems; idx += kFaWarps * 32) {
            const int r = idx / kFaHeadDim72;
            const int d = idx - r * kFaHeadDim72;
            const int64_t g_off = static_cast<int64_t>(seg_start + k_tile + r) * kFaHeadDim72 + d;
            s_k[r][d] = Kh[g_off];
            s_v[r][d] = Vh[g_off];
        }
        __syncthreads();

        if (q_valid) {
            float score = -INFINITY;
            if (lane < k_count) {
                float dot = 0.0f;
                const __nv_bfloat16* kr = s_k[lane];
                const float* qr = s_q[warp];
#pragma unroll 8
                for (int d = 0; d < kFaHeadDim72; ++d) {
                    dot = __fmaf_rn(qr[d], __bfloat162float(kr[d]), dot);
                }
                score = dot * scale;
            }
            const float tile_max = warp_max(score);
            const float new_m = fmaxf(m_acc, tile_max);
            const float alpha = (m_acc == -INFINITY) ? 0.0f : expf(m_acc - new_m);
            const float p = (lane < k_count) ? expf(score - new_m) : 0.0f;
            const float tile_sum = warp_sum(p);
            l_acc = l_acc * alpha + tile_sum;
            m_acc = new_m;
            s_p[warp][lane] = p;
            __syncwarp();

            o0 *= alpha;
            o1 *= alpha;
            o2 *= alpha;
#pragma unroll 4
            for (int r = 0; r < k_count; ++r) {
                const float pr = s_p[warp][r];
                const __nv_bfloat16* vr = s_v[r];
                o0 = __fmaf_rn(pr, __bfloat162float(vr[lane]), o0);
                o1 = __fmaf_rn(pr, __bfloat162float(vr[lane + 32]), o1);
                if (lane < 8) {
                    o2 = __fmaf_rn(pr, __bfloat162float(vr[lane + 64]), o2);
                }
            }
        }
        __syncthreads();
    }

    if (q_valid) {
        const float inv_l = (l_acc > 0.0f) ? (1.0f / l_acc) : 0.0f;
        __nv_bfloat16* dst =
            out + static_cast<int64_t>(q_global) * (num_heads * kFaHeadDim72) + head * kFaHeadDim72;
        dst[lane] = __float2bfloat16_rn(o0 * inv_l);
        dst[lane + 32] = __float2bfloat16_rn(o1 * inv_l);
        if (lane < 8) {
            dst[lane + 64] = __float2bfloat16_rn(o2 * inv_l);
        }
    }
}

__global__ void vision_bias_residual_add_kernel(__nv_bfloat16* __restrict__ inout,
                                                const __nv_bfloat16* __restrict__ addend,
                                                const __nv_bfloat16* __restrict__ bias,
                                                int32_t rows, int32_t cols) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    const int64_t total = static_cast<int64_t>(rows) * cols;
    if (idx >= total) return;
    const int col = static_cast<int>(idx % cols);
    const float proj = __bfloat162float(
        __float2bfloat16_rn(__bfloat162float(addend[idx]) + __bfloat162float(bias[col])));
    inout[idx] = __float2bfloat16_rn(__bfloat162float(inout[idx]) + proj);
}

__device__ __forceinline__ float gelu_pytorch_tanh(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    const float inner = kSqrt2OverPi * (x + kCoeff * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__device__ __forceinline__ float gelu_erf(float x) {
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    return 0.5f * x * (1.0f + erff(x * kInvSqrt2));
}

__global__ void vision_bias_act_kernel(const __nv_bfloat16* __restrict__ in,
                                       const __nv_bfloat16* __restrict__ bias, int32_t rows,
                                       int32_t cols, int32_t act_kind,
                                       __nv_bfloat16* __restrict__ out) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    const int64_t total = static_cast<int64_t>(rows) * cols;
    if (idx >= total) return;
    const int col = static_cast<int>(idx % cols);
    float v = __bfloat162float(
        __float2bfloat16_rn(__bfloat162float(in[idx]) + __bfloat162float(bias[col])));
    if (act_kind == 1) {
        v = gelu_pytorch_tanh(v);
    } else if (act_kind == 2) {
        v = gelu_erf(v);
    }
    out[idx] = __float2bfloat16_rn(v);
}

}  // namespace

void vision_patch_bias_pos_embed(const __nv_bfloat16* patch_out, const __nv_bfloat16* bias,
                                 const __nv_bfloat16* pos_embed, const int32_t* interp_indices,
                                 const float* interp_weights, int32_t num_patches,
                                 int32_t hidden_size, __nv_bfloat16* out, cudaStream_t stream) {
    if (num_patches <= 0) return;
    vision_patch_bias_pos_embed_kernel<<<static_cast<unsigned>(num_patches), 256, 0, stream>>>(
        patch_out, bias, pos_embed, interp_indices, interp_weights, num_patches, hidden_size, out);
    CUDA_CHECK(cudaGetLastError());
}

void vision_compute_axial_rope(const int32_t* pos_hw, int32_t num_patches, int32_t head_dim,
                               float rope_theta, float* cos_out, float* sin_out,
                               cudaStream_t stream) {
    if (num_patches <= 0) return;
    const int half_dim = head_dim / 2;
    const dim3 block(static_cast<unsigned>(half_dim), 4);
    const dim3 grid(static_cast<unsigned>((num_patches + 3) / 4));
    vision_compute_axial_rope_kernel<<<grid, block, 0, stream>>>(pos_hw, num_patches, half_dim,
                                                                 rope_theta, cos_out, sin_out);
    CUDA_CHECK(cudaGetLastError());
}

void vision_layernorm(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                      const __nv_bfloat16* bias, int32_t rows, int32_t hidden_size, float eps,
                      __nv_bfloat16* out, cudaStream_t stream) {
    if (rows <= 0) return;
    vision_layernorm_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        x, weight, bias, rows, hidden_size, eps, out);
    CUDA_CHECK(cudaGetLastError());
}

void vision_qkv_bias_split_rope(const __nv_bfloat16* qkv, const __nv_bfloat16* qkv_bias,
                                const float* rope_cos, const float* rope_sin, int32_t num_patches,
                                int32_t num_heads, int32_t head_dim, __nv_bfloat16* q_out,
                                __nv_bfloat16* k_out, __nv_bfloat16* v_out, cudaStream_t stream) {
    if (num_patches <= 0) return;
    const dim3 grid(static_cast<unsigned>(num_patches), static_cast<unsigned>(num_heads));
    const dim3 block(static_cast<unsigned>(head_dim / 2));
    vision_qkv_bias_split_rope_kernel<<<grid, block, 0, stream>>>(
        qkv, qkv_bias, rope_cos, rope_sin, num_patches, num_heads, head_dim, q_out, k_out, v_out);
    CUDA_CHECK(cudaGetLastError());
}

void vision_flash_attention(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                            const int32_t* cu_seqlens, int32_t num_segments, int32_t max_seg_len,
                            int32_t num_patches, int32_t num_heads, int32_t head_dim,
                            __nv_bfloat16* out, cudaStream_t stream) {
    if (num_patches <= 0 || num_segments <= 0) return;
    if (head_dim != kFaHeadDim72) {
        throw std::invalid_argument("vision_flash_attention: only head_dim=72 is implemented");
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int q_tiles = (max_seg_len + kFaWarps - 1) / kFaWarps;
    const dim3 grid(static_cast<unsigned>(q_tiles), static_cast<unsigned>(num_heads),
                    static_cast<unsigned>(num_segments));
    vision_flash_attention_d72_kernel<<<grid, kFaWarps * 32, 0, stream>>>(
        q, k, v, cu_seqlens, num_patches, num_heads, scale, out);
    CUDA_CHECK(cudaGetLastError());
}

void vision_bias_residual_add(__nv_bfloat16* inout, const __nv_bfloat16* addend,
                              const __nv_bfloat16* bias, int32_t rows, int32_t cols,
                              cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(rows) * cols;
    if (total <= 0) return;
    const unsigned grid = static_cast<unsigned>((total + 255) / 256);
    vision_bias_residual_add_kernel<<<grid, 256, 0, stream>>>(inout, addend, bias, rows, cols);
    CUDA_CHECK(cudaGetLastError());
}

void vision_bias_act(const __nv_bfloat16* in, const __nv_bfloat16* bias, int32_t rows, int32_t cols,
                     int32_t act_kind, __nv_bfloat16* out, cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(rows) * cols;
    if (total <= 0) return;
    const unsigned grid = static_cast<unsigned>((total + 255) / 256);
    vision_bias_act_kernel<<<grid, 256, 0, stream>>>(in, bias, rows, cols, act_kind, out);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwengine::kernels
