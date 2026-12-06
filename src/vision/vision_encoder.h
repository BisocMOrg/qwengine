#pragma once

#include "core/arena.h"
#include "kernels/linear/linear.h"
#include "vision/vision_config.h"
#include "vision/vision_weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <span>

namespace qwengine::vision {

// Runs the 27-layer Qwen4-35B-A3B ViT + 2x2 spatial PatchMerger on one or more preprocessed images.
// Temporary activation buffers are allocated on demand and released upon return so steady-state
// VRAM footprint during text decoding is zero beyond VisionWeights (~852 MiB).
class VisionEncoder {
public:
    VisionEncoder(const VisionWeights& weights, kernels::CublasLtContext* cublas,
                  void* cublas_workspace, std::size_t cublas_workspace_bytes);

    // Encodes all images in a single packed ViT pass.
    // Returns a DeviceBuffer holding BF16 [total_merged_tokens, out_hidden_size=2048].
    DeviceBuffer encode(std::span<const PreprocessedImage> images, cudaStream_t stream) const;

private:
    const VisionWeights& weights_;
    kernels::CublasLtContext* cublas_ = nullptr;
    void* cublas_ws_ = nullptr;
    std::size_t cublas_ws_bytes_ = 0;
};

}  // namespace qwengine::vision
