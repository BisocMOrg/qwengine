#include "model/runtime.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "core/safetensors.h"
#include "qwengine/types.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace qwengine::model {
namespace {

constexpr int32_t kDefaultDraftVocab = 32768;

}  // namespace

ModelRuntime::ModelRuntime(const RuntimeOptions& options) : options_(options) {
    if (options_.prefill_chunk < dims::kMaxStepTokens ||
        options_.prefill_chunk % dims::kMaxStepTokens != 0) {
        throw std::invalid_argument("prefill_chunk must be a positive multiple of " +
                                    std::to_string(dims::kMaxStepTokens));
    }
    if (options_.logit_rows < dims::kMaxStepTokens) options_.logit_rows = dims::kMaxStepTokens;

    const auto t0 = std::chrono::steady_clock::now();
    config_       = ModelConfig::from_model_dir(options_.model_dir);
    if (options_.max_context > config_.max_positions) {
        throw std::invalid_argument("max_context exceeds model max_position_embeddings (" +
                                    std::to_string(config_.max_positions) + ")");
    }

    CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin | cudaDeviceMapHost));
    int least_prio = 0, greatest_prio = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));
    CUDA_CHECK(cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, greatest_prio));
    CUDA_CHECK(cudaStreamCreateWithPriority(&bg_stream_, cudaStreamNonBlocking, least_prio));
    const int aux_prio = std::min(least_prio, greatest_prio + 1);
    CUDA_CHECK(cudaStreamCreateWithPriority(&aux_stream_, cudaStreamNonBlocking, aux_prio));

    const bool has_dflash = !options_.dflash_dir.empty();
    if (has_dflash) options_.mtp = false;

    try {
        SafetensorsModel sf(options_.model_dir);
        WeightsOptions wopt;
        wopt.dense_bf16       = options_.dense_bf16;
        wopt.load_mtp_experts = options_.mtp;
        wopt.read_threads     = options_.read_threads;
        weights_              = ModelWeights::load(sf, stream_, wopt);

        if (has_dflash) {
            dflash_weights_ =
                DFlashWeights::load(options_.dflash_dir, stream_, options_.dense_bf16);
        }
        if (!options_.loop_dir.empty()) {
            loop_weights_ = LoopWeights::load(options_.loop_dir, stream_);
        }
        vision_config_.max_pixels = options_.vision_max_pixels;
        if (options_.vision) {
            vision_weights_.load(sf, vision_config_, stream_, options_.read_threads);
        }

        if (options_.mtp || (has_dflash && options_.dflash_use_draft_head)) {
            const std::filesystem::path vocab_path = options_.model_dir / "draft-vocab.bin";
            std::error_code ec;
            const auto bytes = std::filesystem::file_size(vocab_path, ec);
            std::vector<int32_t> vocab;
            if (!ec && (bytes == 32768 * sizeof(int32_t) || bytes == 49152 * sizeof(int32_t))) {
                vocab.resize(bytes / sizeof(int32_t));
                std::ifstream in(vocab_path, std::ios::binary);
                if (!in.read(reinterpret_cast<char*>(vocab.data()), std::streamsize(bytes))) {
                    throw StartupError("cannot read " + vocab_path.string());
                }
            } else {
                // Qwen4 BPE IDs 0..N-33 are ordered by merge frequency rank; append the 32 core
                // control/special tokens (248044..248075: <|endoftext|>, <|im_end|>, </think>,
                // <tool_call>, etc.). 32,768 rows (64 MiB) or 49,152 rows (96 MiB) stay L2-resident
                // on RTX 5090 while target verification always uses the full 248,320-row lm_head.
                int32_t draft_vocab_size = kDefaultDraftVocab;
                if (has_dflash) {
                    if (const char* env = std::getenv("QWENGINE_DFLASH_DRAFT_VOCAB")) {
                        const int v = std::atoi(env);
                        if (v == 32768 || v == 49152) draft_vocab_size = v;
                    }
                }
                constexpr int32_t kSpecialBase  = 248044;
                constexpr int32_t kSpecialCount = 32;
                const int32_t bpe_count         = draft_vocab_size - kSpecialCount;
                vocab.resize(std::size_t(draft_vocab_size));
                for (int32_t i = 0; i < bpe_count; ++i) vocab[std::size_t(i)] = i;
                for (int32_t i = 0; i < kSpecialCount; ++i) {
                    vocab[std::size_t(bpe_count + i)] = kSpecialBase + i;
                }
            }
            weights_.build_draft_head(vocab, stream_);
            if (has_dflash) {
                dflash_in_draft_vocab_.assign(dims::kVocab, 0);
                for (int32_t id : vocab) {
                    if (id >= 0 && id < dims::kVocab) dflash_in_draft_vocab_[std::size_t(id)] = 1;
                }
                dflash_supp_stamp_.assign(dims::kVocab, 0);
                dflash_supp_epoch_ = 1;
                dflash_supp_stage_ = std::make_unique<PinnedHostBuffer>(
                    sizeof(int32_t) * (kernels::kDflashMaxSupplement + 4));
            }
            spdlog::info("Draft head: {} draft-vocabulary rows ({:.1f} MiB){}", vocab.size(),
                         double(vocab.size()) * dims::kHidden / double(1 << 20),
                         has_dflash ? " + 512-token per-sequence supplement" : "");
        }

        const int32_t eos =
            config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
        ple_store_ = std::make_unique<io::PleStore>(sf, eos);

        StateOptions sopt;
        sopt.max_context      = options_.max_context;
        sopt.loop_max_context = options_.loop_max_context;
        sopt.kv_format        = options_.kv;
        sopt.has_mtp          = options_.mtp;
        sopt.has_dflash       = has_dflash;
        sopt.max_loop_passes  = loop_weights_.max_passes();
        state_                = std::make_unique<ModelState>(sopt);

        WorkspaceOptions wsopt;
        wsopt.max_tokens = options_.prefill_chunk;
        wsopt.logit_rows = options_.logit_rows;
        wsopt.max_blocks = (state_->capacity() + 3) / 4;
        wsopt.dense_bf16 = options_.dense_bf16;
        wsopt.has_dflash = has_dflash;
        wsopt.has_loop   = loop_weights_.loaded();
        workspace_       = std::make_unique<WorkspaceBuffer>(wsopt);

        cublas_ = std::make_unique<kernels::CublasLtContext>();

        // Keep the 19.07 GiB PLE table directly in VRAM on 48-96+ GB GPUs (zero page faults,
        // zero host gather, zero PCIe traffic). On 32 GB GPUs, stay on mmap + parallel gather +
        // background sequential page-cache pre-warming.
        int force_ple_vram = -1;
        if (const char* env = std::getenv("QWENGINE_PLE_VRAM")) {
            if (std::strcmp(env, "0") == 0) force_ple_vram = 0;
            else if (std::strcmp(env, "1") == 0) force_ple_vram = 1;
        }
        std::size_t free_vram = 0, total_vram = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
        const std::uint64_t ple_total_bytes = ple_store_->table_bytes();
        const bool load_ple_vram =
            (force_ple_vram == 1) ||
            (force_ple_vram != 0 && free_vram >= ple_total_bytes + (2ULL << 30));

        if (load_ple_vram) {
            const auto t_ple = std::chrono::steady_clock::now();
            ple_vram_        = DeviceBuffer(static_cast<std::size_t>(ple_total_bytes));
            const std::size_t sbytes = static_cast<std::size_t>(ple_store_->shard_bytes());
            PinnedHostBuffer stage[2] = {PinnedHostBuffer(sbytes), PinnedHostBuffer(sbytes)};
            cudaEvent_t copy_done[2]  = {nullptr, nullptr};
            CUDA_CHECK(cudaEventCreateWithFlags(&copy_done[0], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&copy_done[1], cudaEventDisableTiming));
            try {
                auto* dst_base = static_cast<std::uint8_t*>(ple_vram_.p);
                for (int s = 0; s < io::kNgramShards; ++s) {
                    const int slot = s & 1;
                    if (s >= 2) CUDA_CHECK(cudaEventSynchronize(copy_done[slot]));
                    ple_store_->read_shard(s, stage[slot].data());
                    CUDA_CHECK(cudaMemcpyAsync(dst_base + std::size_t(s) * sbytes,
                                               stage[slot].data(), sbytes, cudaMemcpyHostToDevice,
                                               stream_));
                    CUDA_CHECK(cudaEventRecord(copy_done[slot], stream_));
                }
                CUDA_CHECK(cudaStreamSynchronize(stream_));
            } catch (...) {
                cudaEventDestroy(copy_done[0]);
                cudaEventDestroy(copy_done[1]);
                throw;
            }
            cudaEventDestroy(copy_done[0]);
            cudaEventDestroy(copy_done[1]);

            const io::PleParams& pp    = ple_store_->params();
            ple_device_table_.data     = static_cast<const std::uint8_t*>(ple_vram_.p);
            ple_device_table_.eos      = pp.eos;
            ple_device_table_.weight_scale = pp.weight_scale;
            std::copy_n(pp.multipliers, 3, ple_device_table_.multipliers);
            std::copy_n(pp.head_sizes, io::kNgramHeads, ple_device_table_.head_sizes);
            std::copy_n(pp.head_offsets, io::kNgramHeads, ple_device_table_.head_offsets);
            ple_store_->release_host_mappings();

            const double ple_secs =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ple).count();
            spdlog::info("loaded PLE table into VRAM ({:.2f} GiB in {:.2f} s)",
                         double(ple_total_bytes) / double(1ULL << 30), ple_secs);
        } else {
            const std::size_t ple_bytes =
                std::size_t(options_.prefill_chunk) * dims::kPleHeads * dims::kPleRowBytes;
            bool use_wc = true;
            if (const char* env = std::getenv("QWENGINE_PLE_WC")) {
                if (std::strcmp(env, "0") == 0) use_wc = false;
            }
            ple_buf_ = MappedHostBuffer(ple_bytes, /*write_combined=*/use_wc);
            if (!ple_store_->try_load_ram(options_.read_threads)) {
                ple_store_->start_background_prewarm();
            }
        }
        input_staging_ = std::make_unique<PinnedHostBuffer>(
            sizeof(int32_t) * (2 * std::size_t(options_.prefill_chunk) + 64));
    } catch (const std::exception& e) {
        const std::string what = e.what();
        if (what.find("out of memory") != std::string::npos ||
            what.find("cudaMalloc") != std::string::npos) {
            throw StartupError("not enough GPU memory for qwengine (" + what +
                               "); stop other GPU processes or lower --ctx / --prefill-chunk");
        }
        throw;
    }

    ForwardContext ctx;
    ctx.weights          = &weights_;
    ctx.state            = state_.get();
    ctx.ws               = &workspace_->get();
    ctx.ple_rows         = ple_in_vram() ? nullptr : ple_staging_device();
    ctx.ple_weight_scale = ple_store_->weight_scale();
    ctx.ple_device_table = ple_device_table_;
    ctx.dense_bf16       = options_.dense_bf16;
    ctx.fp8_path         = options_.fp8_path;
    ctx.cublas           = cublas_.get();
    ctx.bg_stream        = bg_stream_;
    ctx.aux_stream       = aux_stream_;
    ctx.dflash           = has_dflash ? &dflash_weights_ : nullptr;
    ctx.loop             = loop_weights_.loaded() ? &loop_weights_ : nullptr;
    forward_             = std::make_unique<Forward>(ctx);
    if (vision_weights_.loaded()) {
        vision_encoder_ = std::make_unique<vision::VisionEncoder>(
            vision_weights_, cublas_.get(), workspace_->get().linear_ws,
            workspace_->get().linear_ws_bytes);
    }

    const int32_t init_passes =
        options_.loop_passes > 0 ? options_.loop_passes : loop_weights_.max_passes();
    set_loop_mode(init_passes, options_.loop_cd_omega);
    reset_sequence();
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    spdlog::info("runtime ready in {:.1f} s: {}", secs, summary());
}

ModelRuntime::~ModelRuntime() {
    if (stream_) {
        cudaStreamSynchronize(stream_);
        forward_.reset();
        if (bg_stream_) {
            cudaStreamSynchronize(bg_stream_);
            cudaStreamDestroy(bg_stream_);
        }
        if (aux_stream_) {
            cudaStreamSynchronize(aux_stream_);
            cudaStreamDestroy(aux_stream_);
        }
        cudaStreamDestroy(stream_);
    }
}

void ModelRuntime::set_loop_mode(int32_t passes, float cd_omega) {
    if (!loop_weights_.supports_passes(passes)) {
        throw std::invalid_argument("unsupported loop_passes=" + std::to_string(passes) +
                                    " for loaded loop adapter");
    }
    if (cd_omega < -1.0f || cd_omega > 1.0f) {
        throw std::invalid_argument("loop_cd_omega must be in [-1, 1]");
    }
    active_loop_passes_   = passes;
    active_loop_cd_omega_ = (passes >= 2) ? cd_omega : 0.0f;
    if (ws().loop_cd_omega_dev != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        CUDA_CHECK(cudaMemcpyAsync(ws().loop_cd_omega_dev, &active_loop_cd_omega_, sizeof(float),
                                   cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
}

void ModelRuntime::reset_sequence() {
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    state_->reset(stream_);
    const int32_t eos =
        config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
    history_   = io::NgramHistory::start(eos);
    position_    = 0;
    last_rows_   = 0;
    mrope_delta_ = 0;
    reset_dflash_supplement();
}

void ModelRuntime::reset_dflash_supplement(std::span<const int32_t> seed_tokens) {
    if (dflash_in_draft_vocab_.empty()) return;
    if (++dflash_supp_epoch_ == 0) {
        std::fill(dflash_supp_stamp_.begin(), dflash_supp_stamp_.end(), 0u);
        dflash_supp_epoch_ = 1;
    }
    dflash_supp_count_     = 0;
    dflash_supp_write_pos_ = 0;
    dflash_supp_dirty_     = true;
    if (!seed_tokens.empty()) note_dflash_tokens(seed_tokens);
}

void ModelRuntime::note_dflash_tokens(std::span<const int32_t> tokens) {
    if (dflash_in_draft_vocab_.empty()) return;
    const uint32_t ep = dflash_supp_epoch_;
    for (const int32_t tok : tokens) {
        if (tok < 0 || tok >= dims::kVocab) continue;
        if (dflash_in_draft_vocab_[std::size_t(tok)]) continue;
        if (dflash_supp_stamp_[std::size_t(tok)] == ep) continue;
        if (dflash_supp_count_ < kernels::kDflashMaxSupplement) {
            dflash_supp_ids_[std::size_t(dflash_supp_count_++)] = tok;
        } else {
            const int32_t old_tok = dflash_supp_ids_[std::size_t(dflash_supp_write_pos_)];
            dflash_supp_stamp_[std::size_t(old_tok)]               = 0u;
            dflash_supp_ids_[std::size_t(dflash_supp_write_pos_)]  = tok;
            dflash_supp_write_pos_ = (dflash_supp_write_pos_ + 1) % kernels::kDflashMaxSupplement;
        }
        dflash_supp_stamp_[std::size_t(tok)] = ep;
        dflash_supp_dirty_                   = true;
    }
}

void ModelRuntime::sync_dflash_supplement(cudaStream_t s) {
    if (!dflash_supp_dirty_ || dflash_in_draft_vocab_.empty() || !dflash_supp_stage_) return;
    auto* stage = static_cast<int32_t*>(dflash_supp_stage_->data());
    stage[0]    = dflash_supp_count_;
    if (dflash_supp_count_ > 0) {
        std::memcpy(stage + 4, dflash_supp_ids_.data(),
                    sizeof(int32_t) * std::size_t(dflash_supp_count_));
        CUDA_CHECK(cudaMemcpyAsync(ws().dflash_supp_ids, stage + 4,
                                   sizeof(int32_t) * std::size_t(dflash_supp_count_),
                                   cudaMemcpyHostToDevice, s));
    }
    CUDA_CHECK(cudaMemcpyAsync(ws().dflash_supp_count, stage, sizeof(int32_t),
                               cudaMemcpyHostToDevice, s));
    dflash_supp_dirty_ = false;
}

uint32_t ModelRuntime::next_seq() {
    ++seq_;
    if (seq_ == 0) seq_ = 1;
    return seq_;
}

void ModelRuntime::commit(std::span<const int32_t> tokens) {
    const int32_t eos =
        config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
    history_ = history_.advanced(tokens.data(), int(tokens.size()), eos);
    position_ += int32_t(tokens.size());
    note_dflash_tokens(tokens);
}

void ModelRuntime::prefill(std::span<const int32_t> tokens, const PrefillHooks* hooks,
                           std::optional<int32_t> next_token) {
    if (tokens.empty()) return;
    if (position_ + int64_t(tokens.size()) > active_max_context()) {
        throw std::length_error("prompt exceeds the context capacity");
    }
    note_dflash_tokens(tokens);
    std::size_t done = 0;
    while (done < tokens.size()) {
        int32_t T =
            int32_t(std::min<std::size_t>(std::size_t(options_.prefill_chunk), tokens.size() - done));
        // Snapshot hooks see exact 4096-token boundaries even with nondivisor chunk sizes.
        if (hooks && hooks->after_chunk) T = std::min(T, 4096 - position_ % 4096);
        const bool last     = done + std::size_t(T) == tokens.size();
        const bool has_next = !last || next_token.has_value();
        const int32_t next  = last ? next_token.value_or(0) : tokens[done + std::size_t(T)];
        prefill_chunk(tokens.data() + done, T, has_next, next, hooks);
        done += std::size_t(T);
    }
}

void ModelRuntime::prefill_multimodal(std::span<const int32_t> tokens,
                                      std::span<const vision::PreprocessedImage> images,
                                      const PrefillHooks* hooks,
                                      std::optional<int32_t> next_token) {
    if (images.empty()) {
        prefill(tokens, hooks, next_token);
        return;
    }
    if (!vision_weights_.loaded() || !vision_encoder_) {
        throw std::runtime_error("multimodal input received, but Qwen4 vision encoder is not loaded");
    }
    if (tokens.empty()) return;
    if (position_ + int64_t(tokens.size()) > active_max_context()) {
        throw std::length_error("prompt exceeds the context capacity");
    }

    // 1. Encode all images into BF16 [total_vis_tokens, 2048] on GPU.
    const auto t_vis = std::chrono::steady_clock::now();
    DeviceBuffer vis_buf = vision_encoder_->encode(images, stream_);
    const double vis_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_vis).count();

    // 2. Build exact 3D M-RoPE position_ids [N, 3] and mrope_delta matching Qwen4MoeModel.get_rope_index.
    const int32_t img_tok = vision_config_.image_token_id;
    const int32_t merge   = vision_config_.spatial_merge_size;
    const std::size_t N   = tokens.size();
    std::vector<int32_t> mrope_host(N * 3, 0);
    int32_t current_pos = position_ + mrope_delta_;
    int32_t max_3d_pos  = current_pos - 1;
    std::size_t img_idx = 0;
    std::size_t total_vis_tokens = 0;

    for (std::size_t i = 0; i < N;) {
        if (tokens[i] == img_tok) {
            if (img_idx >= images.size()) {
                throw std::invalid_argument("prefill_multimodal: more <|image_pad|> spans than images");
            }
            const auto& g = images[img_idx++].grid;
            const int32_t llm_h = g.h / merge;
            const int32_t llm_w = g.w / merge;
            const std::size_t n_vis = static_cast<std::size_t>(llm_h) * llm_w;
            if (i + n_vis > N) {
                throw std::invalid_argument("prefill_multimodal: truncated <|image_pad|> span");
            }
            for (int32_t r = 0; r < llm_h; ++r) {
                for (int32_t c = 0; c < llm_w; ++c) {
                    const std::size_t pos_idx = i + static_cast<std::size_t>(r) * llm_w + c;
                    if (tokens[pos_idx] != img_tok) {
                        throw std::invalid_argument("prefill_multimodal: non-contiguous <|image_pad|> span");
                    }
                    const int32_t pt = current_pos;
                    const int32_t ph = current_pos + r;
                    const int32_t pw = current_pos + c;
                    mrope_host[pos_idx * 3 + 0] = pt;
                    mrope_host[pos_idx * 3 + 1] = ph;
                    mrope_host[pos_idx * 3 + 2] = pw;
                    max_3d_pos = std::max({max_3d_pos, pt, ph, pw});
                }
            }
            current_pos += std::max(llm_h, llm_w);
            total_vis_tokens += n_vis;
            i += n_vis;
        } else {
            mrope_host[i * 3 + 0] = current_pos;
            mrope_host[i * 3 + 1] = current_pos;
            mrope_host[i * 3 + 2] = current_pos;
            max_3d_pos = std::max(max_3d_pos, current_pos);
            ++current_pos;
            ++i;
        }
    }
    if (img_idx != images.size()) {
        throw std::invalid_argument("prefill_multimodal: fewer <|image_pad|> spans than images");
    }
    mrope_delta_ = (max_3d_pos + 1) - (position_ + static_cast<int32_t>(N));
    spdlog::info("vision: encoded {} image(s) ({} visual tokens) in {:.1f} ms; mrope_delta={}",
                 images.size(), total_vis_tokens, vis_ms, mrope_delta_);

    // 3. Prefill chunks with per-chunk 3D M-RoPE and visual embedding overlays.
    note_dflash_tokens(tokens);
    const std::size_t max_chunk = static_cast<std::size_t>(options_.prefill_chunk);
    DeviceBuffer chunk_mrope_dev(max_chunk * 3 * sizeof(int32_t));
    DeviceBuffer chunk_vis_idx_dev(max_chunk * sizeof(int32_t));
    std::vector<int32_t> vis_indices_host;
    vis_indices_host.reserve(max_chunk);
    const auto* vis_base = static_cast<const __nv_bfloat16*>(vis_buf.p);

    std::size_t done = 0;
    std::size_t vis_cursor = 0;
    while (done < N) {
        int32_t T = static_cast<int32_t>(std::min<std::size_t>(max_chunk, N - done));
        if (hooks && hooks->after_chunk) T = std::min(T, 4096 - position_ % 4096);
        const bool last     = done + std::size_t(T) == N;
        const bool has_next = !last || next_token.has_value();
        const int32_t next  = last ? next_token.value_or(0) : tokens[done + std::size_t(T)];

        vis_indices_host.clear();
        for (int32_t t = 0; t < T; ++t) {
            if (tokens[done + std::size_t(t)] == img_tok) {
                vis_indices_host.push_back(t);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(chunk_mrope_dev.p, mrope_host.data() + done * 3,
                                   static_cast<std::size_t>(T) * 3 * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_));
        const int32_t vis_count = static_cast<int32_t>(vis_indices_host.size());
        if (vis_count > 0) {
            CUDA_CHECK(cudaMemcpyAsync(chunk_vis_idx_dev.p, vis_indices_host.data(),
                                       static_cast<std::size_t>(vis_count) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream_));
        }
        const __nv_bfloat16* vis_slice =
            vis_count > 0 ? vis_base + vis_cursor * dims::kHidden : nullptr;
        prefill_chunk(tokens.data() + done, T, has_next, next, hooks,
                      static_cast<const int32_t*>(chunk_mrope_dev.p), vis_slice,
                      vis_count > 0 ? static_cast<const int32_t*>(chunk_vis_idx_dev.p) : nullptr,
                      vis_count);
        vis_cursor += static_cast<std::size_t>(vis_count);
        done += static_cast<std::size_t>(T);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void ModelRuntime::prefill_chunk(const int32_t* tokens, int32_t T, bool has_next, int32_t next,
                                 const PrefillHooks* hooks, const int32_t* mrope_pos_dev,
                                 const __nv_bfloat16* vis_embeds, const int32_t* vis_indices_dev,
                                 int32_t vis_count) {
    Workspace& w     = ws();
    const int32_t p0 = position_;

    auto* stage = static_cast<int32_t*>(input_staging_->data());
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    std::memcpy(stage, tokens, sizeof(int32_t) * std::size_t(T));
    stage[T]     = has_next ? next : 0;
    int32_t* pos = stage + T + 1;
    for (int32_t t = 0; t < T; ++t) pos[t] = p0 + t;
    CUDA_CHECK(cudaMemcpyAsync(w.tokens, stage, sizeof(int32_t) * std::size_t(T + 1),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(w.positions, pos, sizeof(int32_t) * std::size_t(T),
                               cudaMemcpyHostToDevice, stream_));

    // Gather FP8 PLE rows from host RAM/mmap into host-mapped pinned staging before layer 1
    // (skipped completely when the PLE table is VRAM-resident).
    if (ple_in_vram()) {
        ple_store_->note_lookups(static_cast<std::uint64_t>(T) * io::kNgramHeads);
    } else {
        ple_store_->gather_tokens(tokens, T, history_, ple_staging_host());
    }

    StepIo io;
    io.T             = T;
    io.tokens        = w.tokens;
    io.positions     = w.positions;
    io.pass          = Pass::Prefill;
    io.last_position = p0 + T - 1;
    io.ple_prev1     = history_.prev1;
    io.ple_prev2     = history_.prev2;
    io.mrope_pos     = mrope_pos_dev;
    io.vis_embeds    = vis_embeds;
    io.vis_indices   = vis_indices_dev;
    io.vis_count     = vis_count;

    forward_->embed(io, stream_);
    if (hooks && hooks->after_layer) {
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        hooks->after_layer(-1, p0, T);
    }
    std::function<void(int32_t)> after_cb;
    if (hooks && hooks->after_layer) {
        after_cb = [&](int32_t l) {
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            hooks->after_layer(l, p0, T);
        };
    }
    forward_->run_all_layers(io, active_loop_passes_, stream_, after_cb);
    if (hooks && hooks->on_logits) {
        forward_->final_mixer(weights_.mixer(), w.X, T, w.mix, stream_);
        for (int32_t r0 = 0; r0 < T; r0 += options_.logit_rows) {
            const int32_t rows = std::min(options_.logit_rows, T - r0);
            forward_->lm_head(w.mix + std::size_t(r0) * dims::kHidden, rows, w.logits, stream_);
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            hooks->on_logits(p0 + r0, rows, w.logits);
        }
    }
    if (options_.mtp) {
        const int32_t cols = has_next ? T : T - 1;
        if (cols > 0) {
            StepIo mio        = io;
            mio.T             = cols;
            mio.tokens        = w.tokens + 1;
            mio.last_position = p0 + cols - 1;
            forward_->mtp_layer_prefill(w.X, mio, stream_);
        }
    }
    if (dflash_weights_.loaded()) {
        forward_->dflash_context_materialize(T, nullptr, nullptr, p0, stream_);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    const int32_t eos =
        config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
    history_   = history_.advanced(tokens, T, eos);
    position_ += T;
    last_rows_ = T;
    if (hooks && hooks->after_chunk) hooks->after_chunk(position_);
}

std::size_t ModelRuntime::snapshot_bytes() const {
    std::size_t total = 0;
    for (const auto& r : state_->snapshot_regions()) total += (r.bytes + 255) / 256 * 256;
    return total;
}

void ModelRuntime::snapshot_to(void* host) const {
    auto* dst = static_cast<unsigned char*>(host);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    for (const auto& r : state_->snapshot_regions()) {
        CUDA_CHECK(cudaMemcpyAsync(dst, r.data, r.bytes, cudaMemcpyDeviceToHost, stream_));
        dst += (r.bytes + 255) / 256 * 256;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void ModelRuntime::restore_from(const void* host, int32_t position,
                                const io::NgramHistory& history) {
    if (position < 0 || position > options_.max_context) {
        throw std::out_of_range("snapshot position");
    }
    const auto* src = static_cast<const unsigned char*>(host);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    for (const auto& r : state_->snapshot_regions()) {
        CUDA_CHECK(cudaMemcpyAsync(r.data, src, r.bytes, cudaMemcpyHostToDevice, stream_));
        src += (r.bytes + 255) / 256 * 256;
    }
    const kernels::GdnStepControl control{0, 0, 0, 0};
    CUDA_CHECK(cudaMemcpyAsync(state_->gdn_control(), &control, sizeof(control),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    position_  = position;
    history_   = history;
    last_rows_ = 0;
}

std::string ModelRuntime::summary() const {
    constexpr double kGiB = double(1ull << 30);
    std::ostringstream o;
    o << std::fixed << std::setprecision(2)
      << "dense " << double(weights_.dense_vram_bytes()) / kGiB << " GiB, "
      << "NVFP4 experts " << double(weights_.experts_vram_bytes()) / kGiB << " GiB, "
      << "state " << double(state_->bytes()) / kGiB << " GiB, "
      << "workspace " << double(workspace_->bytes()) / kGiB << " GiB, "
      << "PLE " << (ple_in_vram() ? "vram" : ple_store_->ram_mode_name()) << " "
      << double(ple_store_->table_bytes()) / kGiB << " GiB, "
      << "ctx " << options_.max_context
      << (state_->loop_capacity() < state_->capacity()
              ? (" (loop_ctx " + std::to_string(state_->loop_capacity()) + ")")
              : std::string{})
      << ", chunk " << options_.prefill_chunk << ", kv "
      << (options_.kv == kernels::QsaKvFormat::K4V4   ? "k4v4"
          : options_.kv == kernels::QsaKvFormat::K8V4 ? "k8v4"
          : options_.kv == kernels::QsaKvFormat::K8V8 ? "k8v8"
                                                      : "bf16")
      << ", dense " << (options_.dense_bf16 ? "bf16" : "fp8")
      << ", mtp " << (options_.mtp ? "on" : "off");
    if (dflash_weights_.loaded()) {
        o << ", dflash2 " << double(dflash_weights_.vram_bytes()) / kGiB << " GiB";
    }
    if (loop_weights_.loaded()) {
        o << ", loop T=" << active_loop_passes_ << " cd=" << active_loop_cd_omega_ << " ("
          << double(loop_weights_.vram_bytes()) / double(1 << 20) << " MiB)";
    }
    return o.str();
}

}  // namespace qwengine::model
