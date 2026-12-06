#include "vision/vision_encoder.h"

#include "core/device.h"
#include "kernels/vision/vision.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace qwengine::vision {
namespace {

constexpr std::size_t kAlign = 256;
std::size_t align_up(std::size_t n) { return (n + kAlign - 1) & ~(kAlign - 1); }

}  // namespace

VisionEncoder::VisionEncoder(const VisionWeights& weights, kernels::CublasLtContext* cublas,
                             void* cublas_workspace, std::size_t cublas_workspace_bytes)
    : weights_(weights),
      cublas_(cublas),
      cublas_ws_(cublas_workspace),
      cublas_ws_bytes_(cublas_workspace_bytes) {}

DeviceBuffer VisionEncoder::encode(std::span<const PreprocessedImage> images,
                                   cudaStream_t stream) const {
    if (!weights_.loaded()) {
        throw std::logic_error("VisionEncoder::encode called without loaded VisionWeights");
    }
    if (images.empty()) return {};

    const VisionConfig& cfg = weights_.config();
    const int32_t H = cfg.hidden_size;           // 1152
    const int32_t I = cfg.intermediate_size;     // 4304
    const int32_t P = cfg.patch_dim();           // 1536
    const int32_t M = cfg.merger_hidden_size();  // 4608
    const int32_t O = cfg.out_hidden_size;       // 2048
    const int32_t heads = cfg.num_heads;         // 16
    const int32_t hdim = cfg.head_dim();         // 72
    const int32_t merge = cfg.spatial_merge_size;  // 2
    const int32_t side = static_cast<int32_t>(std::lround(std::sqrt(cfg.num_position_embeddings)));

    int64_t total_patches_64 = 0;
    int32_t max_seg_len = 0;
    std::vector<int32_t> cu_seqlens;
    cu_seqlens.push_back(0);
    for (const auto& img : images) {
        if (img.grid.h <= 0 || img.grid.w <= 0 || (img.grid.h % merge) != 0 ||
            (img.grid.w % merge) != 0) {
            throw std::invalid_argument("VisionEncoder: invalid grid_thw");
        }
        const int32_t np = img.grid.num_patches();
        if (img.patches_bf16.size() != static_cast<std::size_t>(np) * P) {
            throw std::invalid_argument("VisionEncoder: patch buffer size mismatch");
        }
        const int32_t frame_patches = img.grid.h * img.grid.w;
        for (int32_t ft = 0; ft < img.grid.t; ++ft) {
            total_patches_64 += frame_patches;
            cu_seqlens.push_back(static_cast<int32_t>(total_patches_64));
            max_seg_len = std::max(max_seg_len, frame_patches);
        }
    }
    const int32_t N = static_cast<int32_t>(total_patches_64);
    const int32_t N_merged = N / (merge * merge);
    const int32_t num_segments = static_cast<int32_t>(cu_seqlens.size()) - 1;

    // Host-side precomputation of bilinear pos_embed taps and ViT 2D position_ids (block-merge order).
    std::vector<uint16_t> host_patches;
    host_patches.reserve(static_cast<std::size_t>(N) * P);
    std::vector<int32_t> host_interp_idx(static_cast<std::size_t>(N) * 4);
    std::vector<float> host_interp_w(static_cast<std::size_t>(N) * 4);
    std::vector<int32_t> host_pos_hw(static_cast<std::size_t>(N) * 2);

    int32_t patch_cursor = 0;
    for (const auto& img : images) {
        host_patches.insert(host_patches.end(), img.patches_bf16.begin(), img.patches_bf16.end());
        const int32_t gh = img.grid.h;
        const int32_t gw = img.grid.w;
        const int32_t blocks_w = gw / merge;
        const float denom_h = static_cast<float>(std::max(1, gh - 1));
        const float denom_w = static_cast<float>(std::max(1, gw - 1));
        const float scale_h = static_cast<float>(side - 1) / denom_h;
        const float scale_w = static_cast<float>(side - 1) / denom_w;

        for (int32_t ft = 0; ft < img.grid.t; ++ft) {
            for (int32_t within = 0; within < gh * gw; ++within) {
                const int32_t in_col = within % merge;
                const int32_t in_row = (within / merge) % merge;
                const int32_t block_col = (within / (merge * merge)) % blocks_w;
                const int32_t block_row = within / (merge * merge * blocks_w);
                const int32_t row = block_row * merge + in_row;
                const int32_t col = block_col * merge + in_col;

                host_pos_hw[static_cast<std::size_t>(patch_cursor) * 2 + 0] = row;
                host_pos_hw[static_cast<std::size_t>(patch_cursor) * 2 + 1] = col;

                const float sh = static_cast<float>(row) * scale_h;
                const float sw = static_cast<float>(col) * scale_w;
                const int32_t fh = static_cast<int32_t>(std::floor(sh));
                const int32_t fw = static_cast<int32_t>(std::floor(sw));
                const float dh = sh - static_cast<float>(fh);
                const float dw = sw - static_cast<float>(fw);
                const int32_t h0 = std::clamp(fh, 0, side - 1);
                const int32_t h1 = std::clamp(fh + 1, 0, side - 1);
                const int32_t w0 = std::clamp(fw, 0, side - 1);
                const int32_t w1 = std::clamp(fw + 1, 0, side - 1);
                const float wh0 = 1.0f - dh;
                const float wh1 = dh;
                const float ww0 = 1.0f - dw;
                const float ww1 = dw;

                const std::size_t base4 = static_cast<std::size_t>(patch_cursor) * 4;
                host_interp_idx[base4 + 0] = h0 * side + w0;
                host_interp_idx[base4 + 1] = h0 * side + w1;
                host_interp_idx[base4 + 2] = h1 * side + w0;
                host_interp_idx[base4 + 3] = h1 * side + w1;
                host_interp_w[base4 + 0] = wh0 * ww0;
                host_interp_w[base4 + 1] = wh0 * ww1;
                host_interp_w[base4 + 2] = wh1 * ww0;
                host_interp_w[base4 + 3] = wh1 * ww1;
                ++patch_cursor;
            }
        }
    }

    // Allocate single transient GPU scratch arena for the ViT forward pass (freed on return).
    // Buffer sizes:
    //   hidden[N, H], norm_buf[N, H], proj_buf[N, H]
    //   big_buf: max(patches[N, P], qkv[N, 3H], mlp_mid[N, I], merger_mid[N_merged, M])
    //   q_buf[N, H], k_buf[N, H], v_buf[N, H]
    //   rope_cos[N, hdim/2], rope_sin[N, hdim/2]
    //   interp_idx[N, 4], interp_w[N, 4], pos_hw[N, 2], cu_seqlens[num_segs+1]
    const std::size_t big_elems = std::max<std::size_t>(
        {static_cast<std::size_t>(N) * P, static_cast<std::size_t>(N) * 3 * H,
         static_cast<std::size_t>(N) * I, static_cast<std::size_t>(N_merged) * M});
    const std::size_t act_h_bytes = align_up(static_cast<std::size_t>(N) * H * sizeof(__nv_bfloat16));
    const std::size_t big_bytes = align_up(big_elems * sizeof(__nv_bfloat16));
    const std::size_t rope_bytes = align_up(static_cast<std::size_t>(N) * (hdim / 2) * sizeof(float));
    const std::size_t idx_bytes = align_up(static_cast<std::size_t>(N) * 4 * sizeof(int32_t));
    const std::size_t w_bytes = align_up(static_cast<std::size_t>(N) * 4 * sizeof(float));
    const std::size_t hw_bytes = align_up(static_cast<std::size_t>(N) * 2 * sizeof(int32_t));
    const std::size_t cu_bytes = align_up(cu_seqlens.size() * sizeof(int32_t));
    const bool need_local_cublas_ws = (cublas_ws_ == nullptr || cublas_ws_bytes_ < (32ull << 20));
    const std::size_t local_cublas_bytes = need_local_cublas_ws ? (32ull << 20) : 0;

    std::size_t total_scratch = 0;
    auto carve = [&](std::size_t sz) -> std::size_t {
        const std::size_t off = total_scratch;
        total_scratch += align_up(sz);
        return off;
    };
    const std::size_t off_hidden = carve(act_h_bytes);
    const std::size_t off_norm = carve(act_h_bytes);
    const std::size_t off_proj = carve(act_h_bytes);
    const std::size_t off_q = carve(act_h_bytes);
    const std::size_t off_k = carve(act_h_bytes);
    const std::size_t off_v = carve(act_h_bytes);
    const std::size_t off_big = carve(big_bytes);
    const std::size_t off_cos = carve(rope_bytes);
    const std::size_t off_sin = carve(rope_bytes);
    const std::size_t off_idx = carve(idx_bytes);
    const std::size_t off_w = carve(w_bytes);
    const std::size_t off_hw = carve(hw_bytes);
    const std::size_t off_cu = carve(cu_bytes);
    const std::size_t off_cublas = carve(local_cublas_bytes);

    DeviceBuffer scratch = DeviceBuffer(total_scratch);
    auto* base = static_cast<unsigned char*>(scratch.p);
    auto* hidden = reinterpret_cast<__nv_bfloat16*>(base + off_hidden);
    auto* norm_buf = reinterpret_cast<__nv_bfloat16*>(base + off_norm);
    auto* proj_buf = reinterpret_cast<__nv_bfloat16*>(base + off_proj);
    auto* q_buf = reinterpret_cast<__nv_bfloat16*>(base + off_q);
    auto* k_buf = reinterpret_cast<__nv_bfloat16*>(base + off_k);
    auto* v_buf = reinterpret_cast<__nv_bfloat16*>(base + off_v);
    auto* big_buf = reinterpret_cast<__nv_bfloat16*>(base + off_big);
    auto* rope_cos = reinterpret_cast<float*>(base + off_cos);
    auto* rope_sin = reinterpret_cast<float*>(base + off_sin);
    auto* d_idx = reinterpret_cast<int32_t*>(base + off_idx);
    auto* d_w = reinterpret_cast<float*>(base + off_w);
    auto* d_hw = reinterpret_cast<int32_t*>(base + off_hw);
    auto* d_cu = reinterpret_cast<int32_t*>(base + off_cu);
    void* lt_ws = need_local_cublas_ws ? static_cast<void*>(base + off_cublas) : cublas_ws_;
    const std::size_t lt_ws_bytes = need_local_cublas_ws ? local_cublas_bytes : cublas_ws_bytes_;

    DeviceBuffer output =
        DeviceBuffer(align_up(static_cast<std::size_t>(N_merged) * O * sizeof(__nv_bfloat16)));
    auto* out_ptr = static_cast<__nv_bfloat16*>(output.p);

    // Upload inputs (patches -> big_buf, metadata -> d_idx/d_w/d_hw/d_cu).
    CUDA_CHECK(cudaMemcpyAsync(big_buf, host_patches.data(),
                               host_patches.size() * sizeof(uint16_t), cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(d_idx, host_interp_idx.data(),
                               host_interp_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(d_w, host_interp_w.data(), host_interp_w.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_hw, host_pos_hw.data(), host_pos_hw.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_cu, cu_seqlens.data(), cu_seqlens.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));

    // 1. Patch embedding GEMM [N, 1536] @ [1152, 1536]^T -> proj_buf[N, 1152], then +bias +pos_embed -> hidden.
    kernels::linear_bf16_gemm_raw(big_buf, N, weights_.patch_embed().weight, proj_buf, false,
                                  cublas_, lt_ws, lt_ws_bytes, stream);
    kernels::vision_patch_bias_pos_embed(proj_buf, weights_.patch_embed().bias,
                                         weights_.pos_embed(), d_idx, d_w, N, H, hidden, stream);
    kernels::vision_compute_axial_rope(d_hw, N, hdim, cfg.rope_theta, rope_cos, rope_sin, stream);

    // 2. 27 ViT blocks.
    for (int32_t l = 0; l < cfg.depth; ++l) {
        const auto& blk = weights_.blocks()[static_cast<std::size_t>(l)];
        // Attention sub-block
        kernels::vision_layernorm(hidden, blk.norm1.weight, blk.norm1.bias, N, H, cfg.norm_eps,
                                  norm_buf, stream);
        kernels::linear_bf16_gemm_raw(norm_buf, N, blk.qkv.weight, big_buf, false, cublas_, lt_ws,
                                      lt_ws_bytes, stream);
        kernels::vision_qkv_bias_split_rope(big_buf, blk.qkv.bias, rope_cos, rope_sin, N, heads,
                                            hdim, q_buf, k_buf, v_buf, stream);
        kernels::vision_flash_attention(q_buf, k_buf, v_buf, d_cu, num_segments, max_seg_len, N,
                                        heads, hdim, norm_buf, stream);
        kernels::linear_bf16_gemm_raw(norm_buf, N, blk.proj.weight, proj_buf, false, cublas_, lt_ws,
                                      lt_ws_bytes, stream);
        kernels::vision_bias_residual_add(hidden, proj_buf, blk.proj.bias, N, H, stream);

        // MLP sub-block (gelu_pytorch_tanh)
        kernels::vision_layernorm(hidden, blk.norm2.weight, blk.norm2.bias, N, H, cfg.norm_eps,
                                  norm_buf, stream);
        kernels::linear_bf16_gemm_raw(norm_buf, N, blk.mlp_fc1.weight, big_buf, false, cublas_,
                                      lt_ws, lt_ws_bytes, stream);
        kernels::vision_bias_act(big_buf, blk.mlp_fc1.bias, N, I, /*gelu_pytorch_tanh=*/1, big_buf,
                                 stream);
        kernels::linear_bf16_gemm_raw(big_buf, N, blk.mlp_fc2.weight, proj_buf, false, cublas_,
                                      lt_ws, lt_ws_bytes, stream);
        kernels::vision_bias_residual_add(hidden, proj_buf, blk.mlp_fc2.bias, N, H, stream);
    }

    // 3. PatchMerger (use_postshuffle_norm=false):
    //    LayerNorm(1152) on each patch -> view [N/4, 4608] -> fc1(4608->4608) + GELU(erf) -> fc2(4608->2048).
    kernels::vision_layernorm(hidden, weights_.merger_norm().weight, weights_.merger_norm().bias, N,
                              H, cfg.norm_eps, norm_buf, stream);
    kernels::linear_bf16_gemm_raw(norm_buf, N_merged, weights_.merger_fc1().weight, big_buf, false,
                                  cublas_, lt_ws, lt_ws_bytes, stream);
    kernels::vision_bias_act(big_buf, weights_.merger_fc1().bias, N_merged, M, /*gelu_erf=*/2,
                             big_buf, stream);
    kernels::linear_bf16_gemm_raw(big_buf, N_merged, weights_.merger_fc2().weight, out_ptr, false,
                                  cublas_, lt_ws, lt_ws_bytes, stream);
    kernels::vision_bias_act(out_ptr, weights_.merger_fc2().bias, N_merged, O, /*bias_only=*/0,
                             out_ptr, stream);

    // Wait for stream before scratch buffer and host vectors are destroyed.
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return output;
}

}  // namespace qwengine::vision
