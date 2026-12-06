// Standalone Qwen4 Vision (qwen4_moe_vision) test & FP64 reference parity verifier.
#include "core/device.h"
#include "core/safetensors.h"
#include "kernels/linear/linear.h"
#include "vision/image_preprocess.h"
#include "vision/vision_encoder.h"
#include "vision/vision_weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

using namespace qwengine;
using namespace qwengine::vision;

static void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7fffu + lsb) >> 16);
}

static float round_bf16(float f) { return bf16_to_f32(f32_to_bf16(f)); }

static std::vector<float> load_f32(const SafetensorsFile& sf, const std::string& name) {
    auto raw = sf.read(name);
    const size_t n = raw.size() / 2;
    std::vector<float> out(n);
    const auto* p = reinterpret_cast<const uint16_t*>(raw.data());
    for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(p[i]);
    return out;
}

static void cpu_layernorm(const std::vector<float>& x, const std::vector<float>& w,
                          const std::vector<float>& b, int rows, int D, float eps,
                          std::vector<float>& out) {
    out.resize(static_cast<size_t>(rows) * D);
    for (int r = 0; r < rows; ++r) {
        double mean = 0.0;
        for (int d = 0; d < D; ++d) mean += x[r * D + d];
        mean /= D;
        double var = 0.0;
        for (int d = 0; d < D; ++d) {
            double diff = x[r * D + d] - mean;
            var += diff * diff;
        }
        var /= D;
        double inv = 1.0 / std::sqrt(var + eps);
        for (int d = 0; d < D; ++d) {
            double y = (x[r * D + d] - mean) * inv * w[d] + b[d];
            out[r * D + d] = round_bf16(static_cast<float>(y));
        }
    }
}

static void cpu_linear(const std::vector<float>& x, const std::vector<float>& w,
                       const std::vector<float>& b, int M, int N, int K,
                       std::vector<float>& out) {
    out.resize(static_cast<size_t>(M) * N);
    for (int m = 0; m < M; ++m) {
        const float* xr = x.data() + static_cast<size_t>(m) * K;
        for (int n = 0; n < N; ++n) {
            const float* wr = w.data() + static_cast<size_t>(n) * K;
            double acc = 0.0;
            for (int k = 0; k < K; ++k) acc += static_cast<double>(xr[k]) * wr[k];
            out[static_cast<size_t>(m) * N + n] =
                round_bf16(round_bf16(static_cast<float>(acc)) + b[n]);
        }
    }
}

// Independent CPU reference of Qwen4MoeVisionModel (full 27 layers + PatchMerger) on real weights.
static std::vector<float> cpu_ref_vision(const std::string& shard_path, const PreprocessedImage& img,
                                         const VisionConfig& cfg) {
    SafetensorsFile sf(shard_path);
    const int N = img.grid.num_patches();
    const int gh = img.grid.h, gw = img.grid.w;
    const int H = cfg.hidden_size, I = cfg.intermediate_size, P = cfg.patch_dim();
    const int heads = cfg.num_heads, D = cfg.head_dim(), merge = cfg.spatial_merge_size;
    const int side = 48;

    std::vector<float> x_in(static_cast<size_t>(N) * P);
    for (size_t i = 0; i < x_in.size(); ++i) x_in[i] = bf16_to_f32(img.patches_bf16[i]);

    auto pw = load_f32(sf, "model.visual.patch_embed.proj.weight");
    auto pb = load_f32(sf, "model.visual.patch_embed.proj.bias");
    auto pe = load_f32(sf, "model.visual.pos_embed.weight");

    std::vector<float> hidden;
    cpu_linear(x_in, pw, pb, N, H, P, hidden);

    // Bilinear pos_embed + 2D RoPE
    std::vector<int> rows(N), cols(N);
    const int bw = gw / merge;
    for (int n = 0; n < N; ++n) {
        int ic = n % merge, ir = (n / merge) % merge;
        int bc = (n / 4) % bw, br = n / (4 * bw);
        rows[n] = br * merge + ir;
        cols[n] = bc * merge + ic;

        double sh = double(rows[n]) * (side - 1) / std::max(1, gh - 1);
        double sw = double(cols[n]) * (side - 1) / std::max(1, gw - 1);
        int fh = int(std::floor(sh)), fw = int(std::floor(sw));
        double dh = sh - fh, dw = sw - fw;
        int h0 = std::clamp(fh, 0, side - 1), h1 = std::clamp(fh + 1, 0, side - 1);
        int w0 = std::clamp(fw, 0, side - 1), w1 = std::clamp(fw + 1, 0, side - 1);
        double wts[4] = {(1 - dh) * (1 - dw), (1 - dh) * dw, dh * (1 - dw), dh * dw};
        int idx[4] = {h0 * side + w0, h0 * side + w1, h1 * side + w0, h1 * side + w1};
        for (int d = 0; d < H; ++d) {
            double pval = 0.0;
            for (int k = 0; k < 4; ++k) pval += wts[k] * pe[static_cast<size_t>(idx[k]) * H + d];
            hidden[static_cast<size_t>(n) * H + d] =
                round_bf16(hidden[static_cast<size_t>(n) * H + d] + round_bf16(float(pval)));
        }
    }

    std::vector<double> inv_freq(18);
    for (int i = 0; i < 18; ++i) inv_freq[i] = 1.0 / std::pow(10000.0, double(2 * i) / 36.0);
    std::vector<double> rcos(static_cast<size_t>(N) * 36), rsin(static_cast<size_t>(N) * 36);
    for (int n = 0; n < N; ++n) {
        for (int i = 0; i < 18; ++i) {
            double ah = rows[n] * inv_freq[i], aw = cols[n] * inv_freq[i];
            rcos[n * 36 + i] = std::cos(ah);
            rsin[n * 36 + i] = std::sin(ah);
            rcos[n * 36 + 18 + i] = std::cos(aw);
            rsin[n * 36 + 18 + i] = std::sin(aw);
        }
    }

    std::vector<float> norm_buf, qkv, q(N * H), k(N * H), v(N * H), attn_out(N * H), proj, mlp1, mlp2;
    const double scale = 1.0 / std::sqrt(double(D));
    for (int l = 0; l < cfg.depth; ++l) {
        std::string p = "model.visual.blocks." + std::to_string(l) + ".";
        cpu_layernorm(hidden, load_f32(sf, p + "norm1.weight"), load_f32(sf, p + "norm1.bias"),
                      N, H, cfg.norm_eps, norm_buf);
        cpu_linear(norm_buf, load_f32(sf, p + "attn.qkv.weight"), load_f32(sf, p + "attn.qkv.bias"),
                   N, 3 * H, H, qkv);
        for (int n = 0; n < N; ++n) {
            for (int h = 0; h < heads; ++h) {
                for (int j = 0; j < 36; ++j) {
                    double c = rcos[n * 36 + j], s = rsin[n * 36 + j];
                    double q0 = qkv[n * 3 * H + h * D + j];
                    double q1 = qkv[n * 3 * H + h * D + j + 36];
                    q[(h * N + n) * D + j] = round_bf16(float(q0 * c - q1 * s));
                    q[(h * N + n) * D + j + 36] = round_bf16(float(q1 * c + q0 * s));

                    double k0 = qkv[n * 3 * H + H + h * D + j];
                    double k1 = qkv[n * 3 * H + H + h * D + j + 36];
                    k[(h * N + n) * D + j] = round_bf16(float(k0 * c - k1 * s));
                    k[(h * N + n) * D + j + 36] = round_bf16(float(k1 * c + k0 * s));

                    v[(h * N + n) * D + j] = qkv[n * 3 * H + 2 * H + h * D + j];
                    v[(h * N + n) * D + j + 36] = qkv[n * 3 * H + 2 * H + h * D + j + 36];
                }
            }
        }
        for (int h = 0; h < heads; ++h) {
            std::vector<double> scores(N);
            for (int qi = 0; qi < N; ++qi) {
                double mx = -1e300;
                for (int ki = 0; ki < N; ++ki) {
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d)
                        dot += double(q[(h * N + qi) * D + d]) * k[(h * N + ki) * D + d];
                    scores[ki] = dot * scale;
                    mx = std::max(mx, scores[ki]);
                }
                double sum = 0.0;
                for (int ki = 0; ki < N; ++ki) {
                    scores[ki] = std::exp(scores[ki] - mx);
                    sum += scores[ki];
                }
                for (int d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int ki = 0; ki < N; ++ki)
                        acc += (scores[ki] / sum) * v[(h * N + ki) * D + d];
                    attn_out[qi * H + h * D + d] = round_bf16(float(acc));
                }
            }
        }
        cpu_linear(attn_out, load_f32(sf, p + "attn.proj.weight"),
                   load_f32(sf, p + "attn.proj.bias"), N, H, H, proj);
        for (size_t i = 0; i < hidden.size(); ++i) hidden[i] = round_bf16(hidden[i] + proj[i]);

        cpu_layernorm(hidden, load_f32(sf, p + "norm2.weight"), load_f32(sf, p + "norm2.bias"),
                      N, H, cfg.norm_eps, norm_buf);
        cpu_linear(norm_buf, load_f32(sf, p + "mlp.linear_fc1.weight"),
                   load_f32(sf, p + "mlp.linear_fc1.bias"), N, I, H, mlp1);
        for (float& x : mlp1) {
            double xd = x;
            double g = 0.5 * xd * (1.0 + std::tanh(0.7978845608028654 * (xd + 0.044715 * xd * xd * xd)));
            x = round_bf16(float(g));
        }
        cpu_linear(mlp1, load_f32(sf, p + "mlp.linear_fc2.weight"),
                   load_f32(sf, p + "mlp.linear_fc2.bias"), N, H, I, mlp2);
        for (size_t i = 0; i < hidden.size(); ++i) hidden[i] = round_bf16(hidden[i] + mlp2[i]);
    }

    // PatchMerger
    cpu_layernorm(hidden, load_f32(sf, "model.visual.merger.norm.weight"),
                  load_f32(sf, "model.visual.merger.norm.bias"), N, H, cfg.norm_eps, norm_buf);
    const int Nm = N / 4;
    const int M = cfg.merger_hidden_size();
    std::vector<float> m1, m2;
    cpu_linear(norm_buf, load_f32(sf, "model.visual.merger.linear_fc1.weight"),
               load_f32(sf, "model.visual.merger.linear_fc1.bias"), Nm, M, M, m1);
    for (float& x : m1) {
        double xd = x;
        x = round_bf16(float(0.5 * xd * (1.0 + std::erf(xd * 0.7071067811865475))));
    }
    cpu_linear(m1, load_f32(sf, "model.visual.merger.linear_fc2.weight"),
               load_f32(sf, "model.visual.merger.linear_fc2.bias"), Nm, cfg.out_hidden_size, M, m2);
    return m2;
}

int main() {
    // 1. Test smart_resize
    {
        auto [h, w] = smart_resize(1080, 1920, 32, 65536, 16777216);
        check(h == 1088 && w == 1920, "smart_resize 1080x1920 -> 1088x1920");
        auto [h2, w2] = smart_resize(100, 100, 32, 65536, 16777216);
        check(h2 == 256 && w2 == 256, "smart_resize 100x100 -> 256x256");
        auto [h3, w3] = smart_resize(4000, 3000, 32, 65536, 4194304);
        check(h3 % 32 == 0 && w3 % 32 == 0 && h3 * w3 <= 4194304, "smart_resize max_pixels clamp");
    }

    // 2. Test base64 decode & data URI
    {
        auto b = base64_decode("SGVsbG8sIFdvcmxkIQ==");
        check(std::string(b.begin(), b.end()) == "Hello, World!", "base64_decode");
        auto u = decode_data_image_url("data:image/png;base64,SGVsbG8=");
        check(std::string(u.begin(), u.end()) == "Hello", "decode_data_image_url");
    }

    // 3. Full 27-layer FP64 CPU reference parity + speed benchmark on real model weights
    const char* default_shard =
        "/home/bisocm/models/Qwen4-35B-A3B-NVFP4-Abliterated/model-00001-of-00003.safetensors";
    if (!std::filesystem::exists(default_shard)) {
        std::printf("test_vision CPU/preprocess PASS (no real shard present)\n");
        return 0;
    }

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    VisionConfig cfg;
    VisionWeights weights;
    weights.load(default_shard, cfg, stream, 6);
    check(weights.loaded(), "real shard load");
    kernels::CublasLtContext cublas;
    VisionEncoder enc(weights, &cublas, nullptr, 0);

    // 3A. Non-square parity test: grid=(1, 6, 8) = 96x128 (48 patches -> 12 merged tokens)
    {
        PreprocessedImage img;
        img.grid = GridThw{1, 6, 8};
        img.patches_bf16.resize(48u * 1536u);
        uint32_t rng = 123456789u;
        for (auto& v : img.patches_bf16) {
            rng = rng * 1664525u + 1013904223u;
            float f = (float(rng >> 8) / float(1 << 24)) * 2.0f - 1.0f;
            v = f32_to_bf16(f);
        }
        DeviceBuffer gpu_buf = enc.encode({&img, 1}, stream);
        std::vector<uint16_t> gpu_u16(12u * 2048u);
        CUDA_CHECK(cudaMemcpy(gpu_u16.data(), gpu_buf.p, gpu_u16.size() * sizeof(uint16_t),
                              cudaMemcpyDeviceToHost));
        std::vector<float> ref = cpu_ref_vision(default_shard, img, cfg);
        double max_abs = 0.0, sum_abs = 0.0, dot = 0.0, n_ref = 0.0, n_gpu = 0.0, err2 = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            double r = ref[i], g = bf16_to_f32(gpu_u16[i]);
            double d = std::fabs(r - g);
            max_abs = std::max(max_abs, d);
            sum_abs += d;
            err2 += d * d;
            dot += r * g;
            n_ref += r * r;
            n_gpu += g * g;
        }
        double cos_sim = dot / (std::sqrt(n_ref) * std::sqrt(n_gpu));
        double rel_l2 = std::sqrt(err2 / n_ref);
        std::printf("27-layer ViT parity grid=(1,6,8): max_abs=%.5f mean_abs=%.6f rel_l2=%.6f cos_sim=%.7f\n",
                    max_abs, sum_abs / double(ref.size()), rel_l2, cos_sim);
        check(cos_sim > 0.9995, "27-layer ViT cosine similarity < 0.9995!");
        check(rel_l2 < 0.03, "27-layer ViT rel_l2 >= 0.03!");
    }

    // 3B. RTX 5090 latency benchmark on realistic resolutions
    for (auto [H, W] : std::vector<std::pair<int,int>>{{512, 512}, {1024, 1024}, {1088, 1920}}) {
        std::vector<uint8_t> rgb(static_cast<size_t>(H) * W * 3, 100);
        auto img = preprocess_rgb(rgb.data(), H, W, cfg);
        DeviceBuffer warm = enc.encode({&img, 1}, stream);
        auto t0 = std::chrono::steady_clock::now();
        DeviceBuffer out = enc.encode({&img, 1}, stream);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("  RTX 5090 encode %dx%d (grid=%dx%d -> %d vis tokens): %.2f ms\n",
                    H, W, img.grid.h, img.grid.w, img.grid.num_merged_tokens(), ms);
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("ALL VISION TESTS PASSED!\n");
    return 0;
}
