#include "model/loop_weights.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "core/safetensors.h"

#include <spdlog/spdlog.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwengine::model {
namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }
constexpr std::array<int, 4> kMixerLayers = {15, 19, 23, 27};

float bf16_to_f32(std::uint16_t bits) {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

std::uint16_t f32_to_bf16(float f) {
    std::uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(float));
    const std::uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<std::uint16_t>(u >> 16);
}

std::vector<std::uint16_t> read_transposed_bf16(const SafetensorsFile& sf, const std::string& name,
                                                std::int64_t rows, std::int64_t cols) {
    const auto* t = sf.find(name);
    if (!t) throw std::runtime_error("LoopWeights: missing tensor " + name);
    if (t->shape.size() != 2 || t->shape[0] != rows || t->shape[1] != cols) {
        throw std::runtime_error("LoopWeights: unexpected shape for " + name);
    }
    std::vector<std::uint16_t> out(static_cast<std::size_t>(rows * cols));
    if (t->dtype == "BF16") {
        std::vector<std::uint16_t> raw(static_cast<std::size_t>(rows * cols));
        sf.read(*t, raw.data());
        for (std::int64_t r = 0; r < rows; ++r) {
            for (std::int64_t c = 0; c < cols; ++c) {
                out[static_cast<std::size_t>(c * rows + r)] =
                    raw[static_cast<std::size_t>(r * cols + c)];
            }
        }
    } else if (t->dtype == "F32") {
        std::vector<float> raw(static_cast<std::size_t>(rows * cols));
        sf.read(*t, raw.data());
        for (std::int64_t r = 0; r < rows; ++r) {
            for (std::int64_t c = 0; c < cols; ++c) {
                out[static_cast<std::size_t>(c * rows + r)] =
                    f32_to_bf16(raw[static_cast<std::size_t>(r * cols + c)]);
            }
        }
    } else {
        throw std::runtime_error("LoopWeights: unsupported dtype " + t->dtype + " for " + name);
    }
    return out;
}

std::vector<float> read_stream_f32(const SafetensorsFile& sf, const std::string& name,
                                   float add_bias = 0.0f) {
    const auto* t = sf.find(name);
    if (!t) throw std::runtime_error("LoopWeights: missing tensor " + name);
    std::int64_t nelem = 1;
    for (auto d : t->shape) nelem *= d;
    if (nelem != dims::kStreamHidden) {
        throw std::runtime_error("LoopWeights: unexpected element count for " + name);
    }
    std::vector<float> out(dims::kStreamHidden);
    if (t->dtype == "F32") {
        sf.read(*t, out.data());
    } else if (t->dtype == "BF16") {
        std::vector<std::uint16_t> raw(dims::kStreamHidden);
        sf.read(*t, raw.data());
        for (std::size_t i = 0; i < dims::kStreamHidden; ++i) out[i] = bf16_to_f32(raw[i]);
    } else {
        throw std::runtime_error("LoopWeights: unsupported dtype " + t->dtype + " for " + name);
    }
    if (add_bias != 0.0f) {
        for (float& v : out) v += add_bias;
    }
    return out;
}

struct HostPassGates {
    std::vector<float> gs_tanh;
    std::vector<float> gm_tanh;
    std::array<std::vector<float>, 4> gamma_tanh;
    std::array<std::vector<float>, 4> one_plus_dkappa_tanh;
};

HostPassGates read_pass_gates(const SafetensorsFile& sf, int pass_idx) {
    HostPassGates g;
    const std::string p = "pass." + std::to_string(pass_idx) + ".";
    g.gs_tanh = read_stream_f32(sf, p + "workspace_entry.gs_tanh");
    g.gm_tanh = read_stream_f32(sf, p + "workspace_entry.gm_tanh");
    for (std::size_t i = 0; i < 4; ++i) {
        const std::string mp = p + "mixer." + std::to_string(kMixerLayers[i]) + ".";
        g.gamma_tanh[i]           = read_stream_f32(sf, mp + "gamma_tanh");
        g.one_plus_dkappa_tanh[i] = read_stream_f32(sf, mp + "one_plus_dkappa_tanh");
    }
    return g;
}

}  // namespace

LoopWeights LoopWeights::load(const std::filesystem::path& path, cudaStream_t stream) {
    std::filesystem::path t2_path;
    std::filesystem::path t3_path;
    if (std::filesystem::is_directory(path)) {
        if (std::filesystem::is_regular_file(path / "mlx_t2.safetensors")) {
            t2_path = path / "mlx_t2.safetensors";
        }
        if (std::filesystem::is_regular_file(path / "mlx_t3.safetensors")) {
            t3_path = path / "mlx_t3.safetensors";
        }
        if (t2_path.empty() && t3_path.empty()) {
            throw std::runtime_error("LoopWeights: no mlx_t2.safetensors or mlx_t3.safetensors in " +
                                     path.string());
        }
    } else if (std::filesystem::is_regular_file(path)) {
        SafetensorsFile probe(path);
        if (probe.find("pass.2.workspace_entry.gs_tanh") != nullptr) {
            t3_path = path;
        } else if (probe.find("pass.1.workspace_entry.gs_tanh") != nullptr) {
            t2_path = path;
        } else {
            throw std::runtime_error("LoopWeights: unrecognized loop adapter file " + path.string());
        }
    } else {
        throw std::runtime_error("LoopWeights: path does not exist: " + path.string());
    }

    const std::filesystem::path& base_path = !t3_path.empty() ? t3_path : t2_path;
    SafetensorsFile sf_base(base_path);

    auto entry_a = read_transposed_bf16(sf_base, "workspace_entry.entry_a_t",
                                        kernels::kLoopEntryInDim, kernels::kLoopRank);
    auto entry_b = read_transposed_bf16(sf_base, "workspace_entry.entry_b_t",
                                        kernels::kLoopRank, dims::kStreamHidden);
    auto norm_s  = read_stream_f32(sf_base, "workspace_entry.norm_s.weight", 1.0f);
    auto norm_a  = read_stream_f32(sf_base, "workspace_entry.norm_a.weight", 1.0f);

    std::array<std::vector<std::uint16_t>, 4> mix_a, mix_b;
    std::array<std::vector<float>, 4> mixer_norm;
    for (std::size_t i = 0; i < 4; ++i) {
        const std::string pfx = "mixer." + std::to_string(kMixerLayers[i]) + ".";
        mix_a[i]      = read_transposed_bf16(sf_base, pfx + "mix_a_t", dims::kStreamHidden,
                                             kernels::kLoopRank);
        mix_b[i]      = read_transposed_bf16(sf_base, pfx + "mix_b_t", kernels::kLoopRank,
                                             dims::kStreamHidden);
        mixer_norm[i] = read_stream_f32(sf_base, pfx + "norm.weight", 1.0f);
    }

    LoopWeights w;
    HostPassGates ht2_p1, ht3_p1, ht3_p2;
    if (!t2_path.empty()) {
        SafetensorsFile sf_t2(t2_path);
        ht2_p1    = read_pass_gates(sf_t2, 1);
        w.has_t2_ = true;
    }
    if (!t3_path.empty()) {
        SafetensorsFile sf_t3(t3_path);
        ht3_p1    = read_pass_gates(sf_t3, 1);
        ht3_p2    = read_pass_gates(sf_t3, 2);
        w.has_t3_ = true;
    }
    w.max_passes_ = w.has_t3_ ? 3 : (w.has_t2_ ? 2 : 1);

    std::vector<std::pair<const void*, std::size_t>> chunks;
    std::vector<std::size_t> offsets;
    std::size_t total = 0;
    auto push_chunk = [&](const void* ptr, std::size_t bytes) -> std::size_t {
        const std::size_t off = total;
        chunks.emplace_back(ptr, bytes);
        offsets.push_back(off);
        total = align_up(total + bytes);
        return off;
    };

    const std::size_t off_ea = push_chunk(entry_a.data(), entry_a.size() * 2);
    const std::size_t off_eb = push_chunk(entry_b.data(), entry_b.size() * 2);
    const std::size_t off_ns = push_chunk(norm_s.data(), norm_s.size() * 4);
    const std::size_t off_na = push_chunk(norm_a.data(), norm_a.size() * 4);

    std::array<std::size_t, 4> off_ma{}, off_mb{}, off_mn{};
    for (std::size_t i = 0; i < 4; ++i) {
        off_ma[i] = push_chunk(mix_a[i].data(), mix_a[i].size() * 2);
        off_mb[i] = push_chunk(mix_b[i].data(), mix_b[i].size() * 2);
        off_mn[i] = push_chunk(mixer_norm[i].data(), mixer_norm[i].size() * 4);
    }

    struct GateOffsets {
        std::size_t gs = 0, gm = 0;
        std::array<std::size_t, 4> gam{}, opdk{};
    };
    auto push_gates = [&](const HostPassGates& hg) -> GateOffsets {
        GateOffsets go;
        go.gs = push_chunk(hg.gs_tanh.data(), hg.gs_tanh.size() * 4);
        go.gm = push_chunk(hg.gm_tanh.data(), hg.gm_tanh.size() * 4);
        for (std::size_t i = 0; i < 4; ++i) {
            go.gam[i]  = push_chunk(hg.gamma_tanh[i].data(), hg.gamma_tanh[i].size() * 4);
            go.opdk[i] = push_chunk(hg.one_plus_dkappa_tanh[i].data(),
                                    hg.one_plus_dkappa_tanh[i].size() * 4);
        }
        return go;
    };

    GateOffsets go_t2_p1{}, go_t3_p1{}, go_t3_p2{};
    if (w.has_t2_) go_t2_p1 = push_gates(ht2_p1);
    if (w.has_t3_) {
        go_t3_p1 = push_gates(ht3_p1);
        go_t3_p2 = push_gates(ht3_p2);
    }

    std::vector<unsigned char> staging(total, 0);
    for (std::size_t i = 0; i < chunks.size(); ++i) {
        std::memcpy(staging.data() + offsets[i], chunks[i].first, chunks[i].second);
    }
    w.buf_ = DeviceBuffer(total);
    CUDA_CHECK(cudaMemcpyAsync(w.buf_.p, staging.data(), total, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    auto* base  = static_cast<const unsigned char*>(w.buf_.p);
    w.entry_a_  = reinterpret_cast<const __nv_bfloat16*>(base + off_ea);
    w.entry_b_  = reinterpret_cast<const __nv_bfloat16*>(base + off_eb);
    w.norm_s_   = reinterpret_cast<const float*>(base + off_ns);
    w.norm_a_   = reinterpret_cast<const float*>(base + off_na);
    for (std::size_t i = 0; i < 4; ++i) {
        w.mix_a_[i]      = reinterpret_cast<const __nv_bfloat16*>(base + off_ma[i]);
        w.mix_b_[i]      = reinterpret_cast<const __nv_bfloat16*>(base + off_mb[i]);
        w.mixer_norm_[i] = reinterpret_cast<const float*>(base + off_mn[i]);
    }
    auto bind_gates = [&](const GateOffsets& go) -> LoopPassGates {
        LoopPassGates pg;
        pg.gs_tanh = reinterpret_cast<const float*>(base + go.gs);
        pg.gm_tanh = reinterpret_cast<const float*>(base + go.gm);
        for (std::size_t i = 0; i < 4; ++i) {
            pg.gamma_tanh[i]           = reinterpret_cast<const float*>(base + go.gam[i]);
            pg.one_plus_dkappa_tanh[i] = reinterpret_cast<const float*>(base + go.opdk[i]);
        }
        return pg;
    };
    if (w.has_t2_) w.t2_pass1_ = bind_gates(go_t2_p1);
    if (w.has_t3_) {
        w.t3_pass1_ = bind_gates(go_t3_p1);
        w.t3_pass2_ = bind_gates(go_t3_p2);
    }

    spdlog::info("loaded Looped-Qwen4 v4 adapter ({:.2f} MiB VRAM, supports{}{})",
                 double(total) / double(1 << 20), w.has_t2_ ? " T=2" : "", w.has_t3_ ? " T=3" : "");
    return w;
}

const LoopPassGates& LoopWeights::gates_for(std::int32_t num_passes, std::int32_t pass) const {
    if (num_passes == 2 && has_t2_ && pass == 1) return t2_pass1_;
    if (num_passes == 3 && has_t3_) {
        if (pass == 1) return t3_pass1_;
        if (pass == 2) return t3_pass2_;
    }
    throw std::invalid_argument("LoopWeights: invalid (num_passes=" + std::to_string(num_passes) +
                                ", pass=" + std::to_string(pass) + ")");
}

kernels::LoopEntryParams LoopWeights::entry_params(std::int32_t num_passes,
                                                   std::int32_t pass) const {
    const LoopPassGates& g = gates_for(num_passes, pass);
    return kernels::LoopEntryParams{norm_s_, norm_a_, entry_a_, entry_b_, g.gs_tanh, g.gm_tanh};
}

kernels::LoopMixerParams LoopWeights::mixer_params(std::int32_t num_passes, std::int32_t pass,
                                                   std::int32_t mixer_slot) const {
    if (mixer_slot < 0 || mixer_slot >= kernels::kLoopQsaCount) {
        throw std::out_of_range("LoopWeights: invalid mixer_slot");
    }
    const LoopPassGates& g = gates_for(num_passes, pass);
    const std::size_t i    = static_cast<std::size_t>(mixer_slot);
    return kernels::LoopMixerParams{mixer_norm_[i], mix_a_[i], mix_b_[i], g.gamma_tanh[i],
                                    g.one_plus_dkappa_tanh[i]};
}

}  // namespace qwengine::model
