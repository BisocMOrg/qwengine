#include "vision/vision_weights.h"

#include "core/device.h"

#include <spdlog/spdlog.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace qwengine::vision {
namespace {

constexpr std::size_t kAlign = 256;

std::size_t align_up(std::size_t n) { return (n + kAlign - 1) & ~(kAlign - 1); }

struct PlannedTensor {
    SafetensorsRef ref;
    std::size_t offset = 0;
    const __nv_bfloat16** dst_ptr = nullptr;
};

}  // namespace

void VisionWeights::load(const std::filesystem::path& path, const VisionConfig& cfg,
                         cudaStream_t stream, int read_threads) {
    SafetensorsModel model(path);
    load(model, cfg, stream, read_threads);
}

void VisionWeights::load(const SafetensorsModel& model, const VisionConfig& cfg,
                         cudaStream_t stream, int read_threads) {
    loaded_ = false;
    cfg_ = cfg;
    if (!model.contains("model.visual.patch_embed.proj.weight")) {
        spdlog::info("vision: no model.visual.* tensors found; vision encoder disabled");
        return;
    }

    std::vector<PlannedTensor> plan;
    std::size_t cursor = 0;

    auto add = [&](const std::string& name, const __nv_bfloat16** dst_ptr,
                   std::int64_t expected_numel) {
        SafetensorsRef ref = model.at(name);
        if (ref->dtype != "BF16") {
            throw std::runtime_error("vision weight " + name + " has dtype " + ref->dtype +
                                     ", expected BF16");
        }
        if (expected_numel > 0 && ref->numel() != expected_numel) {
            throw std::runtime_error("vision weight " + name + " numel mismatch: got " +
                                     std::to_string(ref->numel()) + ", expected " +
                                     std::to_string(expected_numel));
        }
        cursor = align_up(cursor);
        plan.push_back(PlannedTensor{ref, cursor, dst_ptr});
        cursor += ref->bytes;
    };

    const int64_t H = cfg.hidden_size;
    const int64_t I = cfg.intermediate_size;
    const int64_t P = cfg.patch_dim();
    const int64_t M = cfg.merger_hidden_size();
    const int64_t O = cfg.out_hidden_size;

    patch_embed_.weight.n = cfg.hidden_size;
    patch_embed_.weight.k = cfg.patch_dim();
    add("model.visual.patch_embed.proj.weight", &patch_embed_.weight.data, H * P);
    add("model.visual.patch_embed.proj.bias", &patch_embed_.bias, H);
    add("model.visual.pos_embed.weight", &pos_embed_,
        static_cast<int64_t>(cfg.num_position_embeddings) * H);

    blocks_.assign(static_cast<std::size_t>(cfg.depth), VisionBlockWeights{});
    for (int32_t l = 0; l < cfg.depth; ++l) {
        const std::string p = "model.visual.blocks." + std::to_string(l) + ".";
        auto& b = blocks_[static_cast<std::size_t>(l)];
        add(p + "norm1.weight", &b.norm1.weight, H);
        add(p + "norm1.bias", &b.norm1.bias, H);
        b.qkv.weight.n = cfg.hidden_size * 3;
        b.qkv.weight.k = cfg.hidden_size;
        add(p + "attn.qkv.weight", &b.qkv.weight.data, 3 * H * H);
        add(p + "attn.qkv.bias", &b.qkv.bias, 3 * H);
        b.proj.weight.n = cfg.hidden_size;
        b.proj.weight.k = cfg.hidden_size;
        add(p + "attn.proj.weight", &b.proj.weight.data, H * H);
        add(p + "attn.proj.bias", &b.proj.bias, H);
        add(p + "norm2.weight", &b.norm2.weight, H);
        add(p + "norm2.bias", &b.norm2.bias, H);
        b.mlp_fc1.weight.n = cfg.intermediate_size;
        b.mlp_fc1.weight.k = cfg.hidden_size;
        add(p + "mlp.linear_fc1.weight", &b.mlp_fc1.weight.data, I * H);
        add(p + "mlp.linear_fc1.bias", &b.mlp_fc1.bias, I);
        b.mlp_fc2.weight.n = cfg.hidden_size;
        b.mlp_fc2.weight.k = cfg.intermediate_size;
        add(p + "mlp.linear_fc2.weight", &b.mlp_fc2.weight.data, H * I);
        add(p + "mlp.linear_fc2.bias", &b.mlp_fc2.bias, H);
    }

    add("model.visual.merger.norm.weight", &merger_norm_.weight, H);
    add("model.visual.merger.norm.bias", &merger_norm_.bias, H);
    merger_fc1_.weight.n = cfg.merger_hidden_size();
    merger_fc1_.weight.k = cfg.merger_hidden_size();
    add("model.visual.merger.linear_fc1.weight", &merger_fc1_.weight.data, M * M);
    add("model.visual.merger.linear_fc1.bias", &merger_fc1_.bias, M);
    merger_fc2_.weight.n = cfg.out_hidden_size;
    merger_fc2_.weight.k = cfg.merger_hidden_size();
    add("model.visual.merger.linear_fc2.weight", &merger_fc2_.weight.data, O * M);
    add("model.visual.merger.linear_fc2.bias", &merger_fc2_.bias, O);

    const std::size_t total_bytes = align_up(cursor);
    buffer_ = DeviceBuffer(total_bytes);
    auto* base = static_cast<unsigned char*>(buffer_.p);

    std::vector<UploadRequest> reqs;
    reqs.reserve(plan.size());
    for (const auto& item : plan) {
        void* dst = base + item.offset;
        *item.dst_ptr = static_cast<const __nv_bfloat16*>(dst);
        reqs.push_back(upload_request(item.ref, dst));
    }

    UploadOptions uo;
    uo.reader_threads = std::max(1, read_threads);
    DeviceUploader uploader(uo);
    const UploadStats stats = uploader.upload(reqs, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    loaded_ = true;
    spdlog::info("vision: loaded {} BF16 tensors ({:.2f} MiB) in {:.2f}s ({:.1f} GiB/s)",
                 plan.size(), double(total_bytes) / double(1ull << 20), stats.seconds,
                 stats.gib_per_second());
}

}  // namespace qwengine::vision
