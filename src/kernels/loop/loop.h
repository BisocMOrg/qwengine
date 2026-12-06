#pragma once

// Looped-Qwen4-35B-A3B (Open-Channel v4, mlx_t2 / mlx_t3) CUDA kernels.
//
// Operates on 4-stream FP32 residuals X [T][4][2048] (row-major [T][8192]):
//   1. WorkspaceEntry (before core layer 12 on extra passes p >= 1):
//        ns = GroupedOnePlusRMSNorm(s_prev, one_plus_norm_s)
//        na = GroupedOnePlusRMSNorm(anchor, one_plus_norm_a)
//        s_hat = rms_match_per_stream(ns, anchor)
//        cat = [ns_0..3, na_0..3]  (non-interleaved [T][16384])
//        delta = (cat @ entry_a^T) @ entry_b^T   (entry_a [128][16384], entry_b [8192][128])
//        delta_eff = rms_match_per_stream(delta, anchor)
//        out = anchor + gs_tanh * (s_hat - anchor) + gm_tanh * delta_eff
//   2. CrossPassMixer (before layers {15, 19, 23, 27} on extra passes p >= 1):
//        u = GroupedOnePlusRMSNorm(s_prev, one_plus_norm)
//        delta = (u @ mix_a^T) @ mix_b^T         (mix_a [128][8192], mix_b [8192][128])
//        delta_eff = rms_match_per_stream(delta, x)
//        x = one_plus_dkappa_tanh * x + gamma_tanh * delta_eff
//   3. LoopCD-Hidden (after final pass T-1, before layer 28; CUDA-graph safe device omega):
//        ext = x + omega * (x - s_0)
//        x = rms_match_per_stream(ext, x)

#include "core/model_dims.h"
#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwengine::kernels {

inline constexpr std::int32_t kLoopCoreStart   = 12;
inline constexpr std::int32_t kLoopCoreEnd     = 28;  // exclusive: layers 12..27
inline constexpr std::int32_t kLoopCoreLayers  = kLoopCoreEnd - kLoopCoreStart;  // 16
inline constexpr std::int32_t kLoopGdnBegin    = 9;   // dims::gdn_index(12)
inline constexpr std::int32_t kLoopGdnEnd      = 21;  // exclusive: 12 GDN layers 9..20
inline constexpr std::int32_t kLoopQsaBegin    = 3;   // dims::qsa_index(15)
inline constexpr std::int32_t kLoopQsaCount    = 4;   // layers 15, 19, 23, 27
inline constexpr std::int32_t kLoopRank        = 128;
inline constexpr std::int32_t kLoopEntryInDim  = 2 * dims::kStreamHidden;  // 16384
inline constexpr std::int32_t kLoopMaxPasses   = 3;
inline constexpr std::int32_t kLoopDecodeMaxT  = 16;

// Maps core QSA layer {15, 19, 23, 27} -> mixer index {0, 1, 2, 3}, or -1 otherwise.
constexpr std::int32_t loop_mixer_slot(std::int32_t layer) noexcept {
    switch (layer) {
    case 15: return 0;
    case 19: return 1;
    case 23: return 2;
    case 27: return 3;
    default: return -1;
    }
}

struct LoopEntryParams {
    const float* one_plus_norm_s = nullptr;  // F32 [8192]
    const float* one_plus_norm_a = nullptr;  // F32 [8192]
    const __nv_bfloat16* entry_a = nullptr;  // BF16 [128][16384]
    const __nv_bfloat16* entry_b = nullptr;  // BF16 [8192][128]
    const float* gs_tanh         = nullptr;  // F32 [8192]
    const float* gm_tanh         = nullptr;  // F32 [8192]
};

struct LoopMixerParams {
    const float* one_plus_norm        = nullptr;  // F32 [8192]
    const __nv_bfloat16* mix_a        = nullptr;  // BF16 [128][8192]
    const __nv_bfloat16* mix_b        = nullptr;  // BF16 [8192][128]
    const float* gamma_tanh           = nullptr;  // F32 [8192]
    const float* one_plus_dkappa_tanh = nullptr;  // F32 [8192]
};

struct LoopScratch {
    void* cat                   = nullptr;
    void* mid                   = nullptr;
    float* delta                = nullptr;
    float* stats                = nullptr;
    void* linear_ws             = nullptr;
    std::size_t linear_ws_bytes = 0;
    CublasLtContext* cublas     = nullptr;
};

void loop_workspace_entry(const float* anchor, const float* s_prev, float* out, std::int32_t T,
                          const LoopEntryParams& p, const LoopScratch& sc, cudaStream_t stream);

void loop_cross_pass_mixer(float* x_inout, const float* s_prev, std::int32_t T,
                           const LoopMixerParams& p, const LoopScratch& sc, cudaStream_t stream);

// CUDA-graph safe: reads *omega_dev on device; returns immediately when *omega_dev == 0.0f.
void loop_cd_hidden(float* x_inout, const float* s_0, const float* omega_dev, std::int32_t T,
                    cudaStream_t stream);

}  // namespace qwengine::kernels
