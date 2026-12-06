#pragma once

#include <cstdint>
#include <vector>

namespace qwengine::vision {

struct VisionConfig {
    int32_t depth = 27;
    int32_t hidden_size = 1152;
    int32_t intermediate_size = 4304;
    int32_t num_heads = 16;
    int32_t in_channels = 3;
    int32_t patch_size = 16;
    int32_t spatial_merge_size = 2;
    int32_t temporal_patch_size = 2;
    int32_t out_hidden_size = 2048;
    int32_t num_position_embeddings = 2304;  // 48 * 48
    float rope_theta = 10000.0f;
    float norm_eps = 1e-6f;
    int32_t min_pixels = 65536;
    int32_t max_pixels = 8388608;  // native up to ~4K (3840x2160), configurable up to 16777216
    int32_t image_token_id = 248056;
    int32_t vision_start_token_id = 248053;
    int32_t vision_end_token_id = 248054;

    [[nodiscard]] constexpr int32_t head_dim() const noexcept { return hidden_size / num_heads; }
    [[nodiscard]] constexpr int32_t patch_dim() const noexcept {
        return in_channels * temporal_patch_size * patch_size * patch_size;
    }
    [[nodiscard]] constexpr int32_t merge_unit() const noexcept {
        return spatial_merge_size * spatial_merge_size;
    }
    [[nodiscard]] constexpr int32_t merger_hidden_size() const noexcept {
        return hidden_size * merge_unit();
    }
    [[nodiscard]] constexpr int32_t factor() const noexcept {
        return patch_size * spatial_merge_size;
    }
};

struct GridThw {
    int32_t t = 1;
    int32_t h = 0;
    int32_t w = 0;

    [[nodiscard]] constexpr int32_t num_patches() const noexcept { return t * h * w; }
    [[nodiscard]] constexpr int32_t num_merged_tokens(int32_t merge = 2) const noexcept {
        return (t * h * w) / (merge * merge);
    }
};

struct PreprocessedImage {
    GridThw grid{};
    // Raw BF16 bit patterns (uint16_t), shape [grid.t * grid.h * grid.w, 1536].
    std::vector<uint16_t> patches_bf16;
    int32_t orig_height = 0;
    int32_t orig_width = 0;
};

}  // namespace qwengine::vision
