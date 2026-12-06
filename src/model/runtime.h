#pragma once

// ModelRuntime owns everything one loaded Qwen4-35B-A3B model needs: GPU-resident weights (FP8
// dense + NVFP4 routed experts + optional MTP), mmap/RAM FP8 PLE n-gram table, per-sequence
// state, workspace, and the Forward composer. It runs eager prefill chunks; decode/verify graphs
// are built on top of it by StepRunner (model/step_graph.h).
#include "core/arena.h"
#include "core/host_memory.h"
#include "io/ple_store.h"
#include "kernels/linear/linear.h"
#include "kernels/qsa/qsa.h"
#include "model/config.h"
#include "model/dflash_weights.h"
#include "model/forward.h"
#include "model/loop_weights.h"
#include "model/state.h"
#include "vision/vision_config.h"
#include "vision/vision_encoder.h"
#include "vision/vision_weights.h"
#include "model/weights.h"
#include "model/workspace.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace qwengine::model {

struct RuntimeOptions {
    std::filesystem::path model_dir;
    int32_t max_context              = 131072;
    int32_t prefill_chunk            = 4096;
    kernels::QsaKvFormat kv          = kernels::QsaKvFormat::K8V8;
    bool dense_bf16                  = false;
    kernels::Fp8LinearPath fp8_path  = kernels::Fp8LinearPath::Auto;
    bool mtp                         = true;
    std::filesystem::path dflash_dir;
    bool dflash_use_draft_head       = true;
    std::filesystem::path loop_dir;
    int32_t loop_passes              = 0;     // 0 = auto (max available if loop_dir set, else 1)
    float loop_cd_omega              = 0.0f;
    int32_t loop_max_context         = 0;     // 0 = same as max_context; cap extra T>=2 KV caches
    bool vision                      = true;  // load Qwen4 ViT weights when present in model_dir
    int32_t vision_max_pixels        = 8388608;
    int32_t logit_rows               = 16;
    int read_threads                 = 8;
};

struct PrefillHooks {
    // Called (after a stream sync) once the embedding (layer = -1) and each main layer finished
    // for the chunk at rows [0, T) = positions [pos0, pos0 + T).
    std::function<void(int32_t layer, int32_t pos0, int32_t T)> after_layer;
    // When set, logits are computed for every position of the chunk in slices of logit_rows and
    // passed as device FP32 [rows][248320] (valid until the callback returns).
    std::function<void(int32_t pos0, int32_t rows, const float* logits)> on_logits;
    // Called after every completed chunk with the new position (e.g. to take session snapshots).
    std::function<void(int32_t position)> after_chunk;
};

class ModelRuntime {
public:
    explicit ModelRuntime(const RuntimeOptions& options);
    ~ModelRuntime();
    ModelRuntime(const ModelRuntime&)            = delete;
    ModelRuntime& operator=(const ModelRuntime&) = delete;

    [[nodiscard]] const RuntimeOptions& options() const noexcept { return options_; }
    [[nodiscard]] const ModelConfig& config() const noexcept { return config_; }
    [[nodiscard]] const ModelWeights& weights() const noexcept { return weights_; }
    [[nodiscard]] ModelWeights& mutable_weights() noexcept { return weights_; }
    [[nodiscard]] const DFlashWeights& dflash_weights() const noexcept { return dflash_weights_; }
    [[nodiscard]] bool has_dflash() const noexcept { return dflash_weights_.loaded(); }
    [[nodiscard]] const LoopWeights& loop_weights() const noexcept { return loop_weights_; }
    [[nodiscard]] int32_t loop_capacity() const noexcept { return state_->loop_capacity(); }
    [[nodiscard]] int32_t active_max_context() const noexcept {
        return active_loop_passes_ >= 2 ? std::min(options_.max_context, state_->loop_capacity())
                                        : options_.max_context;
    }
    [[nodiscard]] bool has_loop() const noexcept { return loop_weights_.loaded(); }
    [[nodiscard]] bool has_vision() const noexcept { return vision_weights_.loaded(); }
    [[nodiscard]] const vision::VisionConfig& vision_config() const noexcept { return vision_config_; }
    [[nodiscard]] int32_t mrope_delta() const noexcept { return mrope_delta_; }
    [[nodiscard]] int32_t active_loop_passes() const noexcept { return active_loop_passes_; }
    [[nodiscard]] float active_loop_cd_omega() const noexcept { return active_loop_cd_omega_; }
    void set_loop_mode(int32_t passes, float cd_omega);
    [[nodiscard]] ModelState& state() noexcept { return *state_; }
    [[nodiscard]] const ModelState& state() const noexcept { return *state_; }
    [[nodiscard]] Workspace& ws() noexcept { return workspace_->get(); }
    [[nodiscard]] const WorkspaceBuffer& workspace_buffer() const noexcept { return *workspace_; }
    [[nodiscard]] Forward& forward() noexcept { return *forward_; }
    [[nodiscard]] cudaStream_t stream() const noexcept { return stream_; }
    [[nodiscard]] io::PleStore& ple_store() noexcept { return *ple_store_; }
    [[nodiscard]] const io::PleStore& ple_store() const noexcept { return *ple_store_; }
    [[nodiscard]] bool ple_in_vram() const noexcept { return ple_vram_.p != nullptr; }
    [[nodiscard]] std::size_t ple_vram_bytes() const noexcept { return ple_vram_.bytes; }
    [[nodiscard]] uint8_t* ple_staging_host() const noexcept {
        return static_cast<uint8_t*>(ple_buf_.data());
    }
    [[nodiscard]] const uint8_t* ple_staging_device() const noexcept {
        return static_cast<const uint8_t*>(ple_buf_.device_ptr());
    }
    [[nodiscard]] std::size_t host_pinned_bytes() const noexcept {
        return ple_buf_.size() + (input_staging_ ? input_staging_->size() : 0);
    }

    // New sequence: zero all state, position 0, n-gram history at sequence start.
    void reset_sequence();
    [[nodiscard]] int32_t position() const noexcept { return position_; }
    [[nodiscard]] const io::NgramHistory& ngram_history() const noexcept { return history_; }

    // Eager prefill of `tokens` at the current position (chunks of prefill_chunk). When MTP is
    // enabled, the MTP layer runs over every prompt position whose next token is known.
    void prefill(std::span<const int32_t> tokens, const PrefillHooks* hooks = nullptr,
                 std::optional<int32_t> next_token = std::nullopt);

    // Multimodal prefill: encodes `images` with Qwen4 Vision ViT, overlays visual embeddings
    // onto <|image_pad|> positions, and applies exact 3D interleaved M-RoPE + delta tracking.
    void prefill_multimodal(std::span<const int32_t> tokens,
                            std::span<const vision::PreprocessedImage> images,
                            const PrefillHooks* hooks = nullptr,
                            std::optional<int32_t> next_token = std::nullopt);
    [[nodiscard]] int32_t last_rows() const noexcept { return last_rows_; }

    // Next nonzero step sequence number (used by draft RNG).
    uint32_t next_seq();

    // Advance position/history after tokens were committed by a decode/verify step.
    void commit(std::span<const int32_t> tokens);

    // DFlash2 per-sequence recently-used out-of-draft-vocab token supplement (<= 512 ids).
    void reset_dflash_supplement(std::span<const int32_t> seed_tokens = {});
    void note_dflash_tokens(std::span<const int32_t> tokens);
    void sync_dflash_supplement(cudaStream_t s);

    // Session snapshots (GDN recurrent + conv, PLE conv, indexer raw-key rings).
    [[nodiscard]] std::size_t snapshot_bytes() const;
    void snapshot_to(void* host) const;
    void restore_from(const void* host, int32_t position, const io::NgramHistory& history);

    [[nodiscard]] std::string summary() const;

private:
    void prefill_chunk(const int32_t* tokens, int32_t T, bool has_next, int32_t next,
                       const PrefillHooks* hooks, const int32_t* mrope_pos_dev = nullptr,
                       const __nv_bfloat16* vis_embeds = nullptr,
                       const int32_t* vis_indices_dev = nullptr, int32_t vis_count = 0);

    RuntimeOptions options_;
    ModelConfig config_;
    cudaStream_t stream_     = nullptr;
    cudaStream_t bg_stream_  = nullptr;  // lowest priority; verify GDN/PLE folds
    cudaStream_t aux_stream_ = nullptr;  // short parallel branches inside a layer
    ModelWeights weights_;
    DFlashWeights dflash_weights_;
    LoopWeights loop_weights_;
    vision::VisionConfig vision_config_;
    vision::VisionWeights vision_weights_;
    std::unique_ptr<vision::VisionEncoder> vision_encoder_;
    int32_t mrope_delta_        = 0;
    int32_t active_loop_passes_ = 1;
    float active_loop_cd_omega_ = 0.0f;
    std::unique_ptr<io::PleStore> ple_store_;
    DeviceBuffer ple_vram_;
    kernels::PleDeviceTable ple_device_table_{};
    std::unique_ptr<ModelState> state_;
    std::unique_ptr<WorkspaceBuffer> workspace_;
    std::unique_ptr<kernels::CublasLtContext> cublas_;
    MappedHostBuffer ple_buf_;
    std::unique_ptr<PinnedHostBuffer> input_staging_;
    std::unique_ptr<Forward> forward_;
    io::NgramHistory history_{};
    int32_t position_  = 0;
    int32_t last_rows_ = 0;
    uint32_t seq_      = 0;

    // Host tracking for DFlash2 per-sequence supplement (only active when draft_head is built).
    std::vector<uint8_t> dflash_in_draft_vocab_;
    std::vector<uint32_t> dflash_supp_stamp_;
    uint32_t dflash_supp_epoch_ = 1;
    std::array<int32_t, kernels::kDflashMaxSupplement> dflash_supp_ids_{};
    int32_t dflash_supp_count_     = 0;
    int32_t dflash_supp_write_pos_ = 0;
    bool dflash_supp_dirty_        = true;
    std::unique_ptr<PinnedHostBuffer> dflash_supp_stage_;
};

}  // namespace qwengine::model
