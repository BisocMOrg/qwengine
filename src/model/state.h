#pragma once

// Persistent per-sequence device state: GDN recurrent/conv state and verify records (pass 0 plus
// optional extra Looped-Qwen4 core passes), QSA paged KV caches and indexer state (10 main layers,
// optional MTP layer, plus optional extra Looped-Qwen4 core QSA caches), PLE conv state, and
// DFlash2 sliding-window KV ring buffers.
#include "core/arena.h"
#include "core/model_dims.h"
#include "kernels/dflash/dflash.h"
#include "kernels/gdn/gdn.h"
#include "kernels/loop/loop.h"
#include "kernels/qsa/qsa.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace qwengine::model {

// QSA cache index: main QSA layers 0..9 (layer / 4), MTP = 10.
inline constexpr int32_t kQsaCaches = 11;
inline constexpr int32_t kMtpCache  = 10;

struct StateOptions {
  int32_t max_context = 131072;  // tokens (rounded up to whole 64-token pages)
  kernels::QsaKvFormat kv_format = kernels::QsaKvFormat::K8V8;
  bool has_mtp = true;
  bool has_dflash = false;
  int32_t max_loop_passes = 1;   // 1 (stock), 2, or 3
  int32_t loop_max_context = 0;  // 0 = same as max_context; cap extra T>=2 QSA caches
};

struct QsaLayerState {
  kernels::QsaKvCache kv;
  __nv_bfloat16* ring = nullptr;        // [16][128]
  __nv_bfloat16* block_keys = nullptr;  // [capacity / 4][128]
  int32_t* ring_mrope = nullptr;        // [16][3] 3D M-RoPE coords for ring slots
};

struct PositionRegion {
  std::size_t offset = 0;  // from the start of the state allocation
  std::size_t bytes = 0;
  std::size_t bytes_per_token = 0;
};

class ModelState {
 public:
  static std::size_t device_bytes(const StateOptions& options);
  static std::vector<PositionRegion> position_regions(const StateOptions& options);

  explicit ModelState(const StateOptions& options, void* memory = nullptr);
  ModelState(const ModelState&) = delete;
  ModelState& operator=(const ModelState&) = delete;

  void reset(cudaStream_t stream);

  [[nodiscard]] int32_t capacity() const noexcept { return capacity_; }
  [[nodiscard]] int32_t loop_capacity() const noexcept { return loop_capacity_; }
  [[nodiscard]] int32_t max_blocks() const noexcept { return capacity_ / 4; }
  [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
  [[nodiscard]] kernels::QsaKvFormat kv_format() const noexcept { return options_.kv_format; }
  [[nodiscard]] int32_t max_loop_passes() const noexcept { return max_loop_passes_; }

  // GDN: pass 0 = base layers 0..29, pass >= 1 = extra loop core passes (uses layers 9..20).
  [[nodiscard]] const kernels::GdnStatePool& gdn_pool(int32_t pass = 0) const {
    return gdn_pools_.at(std::size_t(pass));
  }
  [[nodiscard]] const kernels::GdnRecords& gdn_records(int32_t pass = 0) const {
    return gdn_records_.at(std::size_t(pass));
  }
  [[nodiscard]] kernels::GdnStepControl* gdn_control() const noexcept { return gdn_control_; }
  [[nodiscard]] float* gdn_recurrent(int32_t gdn_layer, int32_t pass = 0) const;
  [[nodiscard]] __nv_bfloat16* gdn_conv(int32_t gdn_layer, int32_t pass = 0) const;

  [[nodiscard]] const QsaLayerState& qsa(int32_t cache) const { return qsa_.at(std::size_t(cache)); }
  [[nodiscard]] int32_t qsa_cache_index(int32_t layer, int32_t pass = 0) const;

  // PLE conv state bf16 [9][8192] (oldest first).
  [[nodiscard]] __nv_bfloat16* ple_conv_state() const noexcept { return ple_state_; }

  // DFlash2 sliding-window KV ring buffers (BF16 [ring_cap][256] per layer).
  [[nodiscard]] bool has_dflash() const noexcept { return options_.has_dflash; }
  [[nodiscard]] __nv_bfloat16* dflash_k_ring(int32_t layer) const {
    return dflash_k_.at(std::size_t(layer));
  }
  [[nodiscard]] __nv_bfloat16* dflash_v_ring(int32_t layer) const {
    return dflash_v_.at(std::size_t(layer));
  }

  struct Region {
    void* data;
    std::size_t bytes;
  };
  [[nodiscard]] std::vector<Region> snapshot_regions() const;

 private:
  StateOptions options_;
  int32_t capacity_ = 0;
  int32_t loop_capacity_ = 0;
  int32_t max_loop_passes_ = 1;
  int32_t base_qsa_caches_ = kQsaCaches;
  int32_t num_qsa_caches_ = kQsaCaches;
  DeviceBuffer buffer_;
  unsigned char* base_ = nullptr;
  std::size_t bytes_ = 0;
  std::array<kernels::GdnStatePool, kernels::kLoopMaxPasses> gdn_pools_{};
  std::array<kernels::GdnRecords, kernels::kLoopMaxPasses> gdn_records_{};
  kernels::GdnStepControl* gdn_control_ = nullptr;
  std::vector<QsaLayerState> qsa_;
  __nv_bfloat16* ple_state_ = nullptr;
  std::array<__nv_bfloat16*, kernels::kDflashLayers> dflash_k_{};
  std::array<__nv_bfloat16*, kernels::kDflashLayers> dflash_v_{};
  unsigned char* dflash_ring_base_ = nullptr;
  std::size_t dflash_ring_bytes_ = 0;
  std::size_t gdn_pool_bytes_ = 0;
};

}  // namespace qwengine::model
