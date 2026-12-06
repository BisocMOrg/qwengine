#pragma once

#include "core/arena.h"
#include "core/safetensors.h"
#include "kernels/linear/linear.h"
#include "vision/vision_config.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <filesystem>
#include <vector>

namespace qwengine::vision {

struct VisionLayerNormWeights {
    const __nv_bfloat16* weight = nullptr;
    const __nv_bfloat16* bias = nullptr;
};

struct VisionLinearWeights {
    kernels::Bf16Weight weight{};  // [n, k] row-major BF16
    const __nv_bfloat16* bias = nullptr;  // [n] BF16
};

struct VisionBlockWeights {
    VisionLayerNormWeights norm1;
    VisionLinearWeights qkv;       // [3456, 1152]
    VisionLinearWeights proj;      // [1152, 1152]
    VisionLayerNormWeights norm2;
    VisionLinearWeights mlp_fc1;   // [4304, 1152]
    VisionLinearWeights mlp_fc2;   // [1152, 4304]
};

class VisionWeights {
public:
    VisionWeights() = default;

    // Loads all 333 model.visual.* BF16 tensors from a SafetensorsModel (either full checkpoint
    // directory or a single safetensors shard like model-00001-of-00003.safetensors).
    // If model.visual.patch_embed.proj.weight is absent, returns without error and loaded()==false.
    void load(const SafetensorsModel& model, const VisionConfig& cfg, cudaStream_t stream,
              int read_threads = 6);
    void load(const std::filesystem::path& path, const VisionConfig& cfg, cudaStream_t stream,
              int read_threads = 6);

    [[nodiscard]] bool loaded() const noexcept { return loaded_; }
    [[nodiscard]] const VisionConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] std::size_t bytes() const noexcept { return buffer_.bytes; }

    [[nodiscard]] const VisionLinearWeights& patch_embed() const noexcept { return patch_embed_; }
    [[nodiscard]] const __nv_bfloat16* pos_embed() const noexcept { return pos_embed_; }
    [[nodiscard]] const std::vector<VisionBlockWeights>& blocks() const noexcept { return blocks_; }
    [[nodiscard]] const VisionLayerNormWeights& merger_norm() const noexcept { return merger_norm_; }
    [[nodiscard]] const VisionLinearWeights& merger_fc1() const noexcept { return merger_fc1_; }
    [[nodiscard]] const VisionLinearWeights& merger_fc2() const noexcept { return merger_fc2_; }

private:
    bool loaded_ = false;
    VisionConfig cfg_{};
    DeviceBuffer buffer_;
    VisionLinearWeights patch_embed_{};
    const __nv_bfloat16* pos_embed_ = nullptr;
    std::vector<VisionBlockWeights> blocks_;
    VisionLayerNormWeights merger_norm_{};
    VisionLinearWeights merger_fc1_{};
    VisionLinearWeights merger_fc2_{};
};

}  // namespace qwengine::vision
