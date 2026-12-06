#pragma once

// GPU-resident Looped-Qwen4-35B-A3B (Open-Channel v4, mlx_t2 / mlx_t3) adapter weights.
// Loads either a directory containing mlx_t2.safetensors and/or mlx_t3.safetensors, or a single
// safetensors file directly. Shared base matrices (~23 MiB BF16) are transposed once at load time
// to row-major [out, in], and zero-centered RMSNorm weights have 1.0f pre-added.

#include "core/arena.h"
#include "kernels/loop/loop.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <filesystem>

namespace qwengine::model {

struct LoopPassGates {
    const float* gs_tanh = nullptr;  // F32 [8192]
    const float* gm_tanh = nullptr;  // F32 [8192]
    std::array<const float*, kernels::kLoopQsaCount> gamma_tanh{};            // [4] x F32 [8192]
    std::array<const float*, kernels::kLoopQsaCount> one_plus_dkappa_tanh{};  // [4] x F32 [8192]
};

class LoopWeights {
public:
    LoopWeights() = default;
    static LoopWeights load(const std::filesystem::path& path, cudaStream_t stream);

    [[nodiscard]] bool loaded() const noexcept { return max_passes_ > 1; }
    [[nodiscard]] std::int32_t max_passes() const noexcept { return max_passes_; }
    [[nodiscard]] bool has_t2() const noexcept { return has_t2_; }
    [[nodiscard]] bool has_t3() const noexcept { return has_t3_; }
    [[nodiscard]] bool supports_passes(std::int32_t num_passes) const noexcept {
        if (num_passes == 1) return true;
        if (num_passes == 2) return has_t2_;
        if (num_passes == 3) return has_t3_;
        return false;
    }
    [[nodiscard]] std::size_t vram_bytes() const noexcept { return buf_.bytes; }

    [[nodiscard]] kernels::LoopEntryParams entry_params(std::int32_t num_passes,
                                                        std::int32_t pass) const;
    [[nodiscard]] kernels::LoopMixerParams mixer_params(std::int32_t num_passes,
                                                        std::int32_t pass,
                                                        std::int32_t mixer_slot) const;

private:
    [[nodiscard]] const LoopPassGates& gates_for(std::int32_t num_passes, std::int32_t pass) const;

    DeviceBuffer buf_;
    std::int32_t max_passes_ = 1;
    bool has_t2_             = false;
    bool has_t3_             = false;

    const __nv_bfloat16* entry_a_ = nullptr;  // BF16 [128][16384]
    const __nv_bfloat16* entry_b_ = nullptr;  // BF16 [8192][128]
    const float* norm_s_          = nullptr;  // F32 [8192] (1 + w)
    const float* norm_a_          = nullptr;  // F32 [8192] (1 + w)

    std::array<const __nv_bfloat16*, kernels::kLoopQsaCount> mix_a_{};      // [4] x BF16 [128][8192]
    std::array<const __nv_bfloat16*, kernels::kLoopQsaCount> mix_b_{};      // [4] x BF16 [8192][128]
    std::array<const float*, kernels::kLoopQsaCount> mixer_norm_{};         // [4] x F32 [8192] (1 + w)

    LoopPassGates t2_pass1_{};
    LoopPassGates t3_pass1_{};
    LoopPassGates t3_pass2_{};
};

}  // namespace qwengine::model
