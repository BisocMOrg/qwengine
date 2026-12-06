// Standalone CUDA vs CPU FP64 reference parity test for Looped-Qwen4-35B-A3B v4 kernels
// (WorkspaceEntry, CrossPassMixer, LoopCD-Hidden) across decode T=1, verify T=8, and prefill T=64.

#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/linear/linear.h"
#include "kernels/loop/loop.h"
#include "model/loop_weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <vector>

namespace {

using namespace qwengine;
using namespace qwengine::kernels;

float bf16_to_f32(std::uint16_t b) {
    const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

std::vector<float> make_vec(std::size_t n, std::uint64_t seed, float scale = 1.0f) {
    std::vector<float> v(n);
    std::uint64_t x = seed;
    for (std::size_t i = 0; i < n; ++i) {
        x = x * 6364136223846793005ULL + 1442695040888963407ULL;
        const double u = static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);
        v[i] = static_cast<float>((u * 2.0 - 1.0) * scale);
    }
    return v;
}

void grouped_rms_norm_ref(const float* x, const float* op_w, float* out, int T) {
    for (int t = 0; t < T; ++t) {
        for (int s = 0; s < 4; ++s) {
            const float* xs = x + (t * 4 + s) * 2048;
            const float* ws = op_w + s * 2048;
            float* os       = out + (t * 4 + s) * 2048;
            double ss       = 0.0;
            for (int d = 0; d < 2048; ++d) ss += double(xs[d]) * double(xs[d]);
            const double inv = 1.0 / std::sqrt(ss / 2048.0 + 1e-6);
            for (int d = 0; d < 2048; ++d) os[d] = static_cast<float>(double(xs[d]) * inv * double(ws[d]));
        }
    }
}

void rms_match_ref(const float* src, const float* ref, float* out, int T) {
    for (int t = 0; t < T; ++t) {
        for (int s = 0; s < 4; ++s) {
            const float* xs = src + (t * 4 + s) * 2048;
            const float* rs = ref + (t * 4 + s) * 2048;
            float* os       = out + (t * 4 + s) * 2048;
            double s1 = 0.0, s2 = 0.0;
            for (int d = 0; d < 2048; ++d) {
                s1 += double(xs[d]) * double(xs[d]);
                s2 += double(rs[d]) * double(rs[d]);
            }
            const double ratio = std::sqrt(s2 / 2048.0 + 1e-6) / std::sqrt(s1 / 2048.0 + 1e-6);
            for (int d = 0; d < 2048; ++d) os[d] = static_cast<float>(double(xs[d]) * ratio);
        }
    }
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

}  // namespace

int main() {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    CublasLtContext cublas;

    const std::filesystem::path loop_dir = "/models/Looped-Qwen4-35B-A3B";
    if (!std::filesystem::exists(loop_dir / "mlx_t3.safetensors")) {
        std::cout << "SKIP: loop weights not present at " << loop_dir << "\n";
        return 0;
    }

    auto lw = model::LoopWeights::load(loop_dir, stream);
    if (!lw.has_t2() || !lw.has_t3() || lw.max_passes() != 3) {
        std::cerr << "FAIL: expected both T=2 and T=3 loaded\n";
        return 1;
    }

    auto ep = lw.entry_params(3, 1);
    auto mp = lw.mixer_params(3, 1, 0);

    std::vector<float> h_op_ws(8192), h_op_wa(8192), h_gs(8192), h_gm(8192);
    std::vector<std::uint16_t> h_ea(128 * 16384), h_eb(8192 * 128);
    CUDA_CHECK(cudaMemcpy(h_op_ws.data(), ep.one_plus_norm_s, 8192 * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_op_wa.data(), ep.one_plus_norm_a, 8192 * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_gs.data(), ep.gs_tanh, 8192 * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_gm.data(), ep.gm_tanh, 8192 * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ea.data(), ep.entry_a, h_ea.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_eb.data(), ep.entry_b, h_eb.size() * 2, cudaMemcpyDeviceToHost));

    std::vector<float> h_mn(8192), h_gam(8192), h_opdk(8192);
    std::vector<std::uint16_t> h_ma(128 * 8192), h_mb(8192 * 128);
    CUDA_CHECK(cudaMemcpy(h_mn.data(), mp.one_plus_norm, 8192 * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_gam.data(), mp.gamma_tanh, 8192 * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_opdk.data(), mp.one_plus_dkappa_tanh, 8192 * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ma.data(), mp.mix_a, h_ma.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_mb.data(), mp.mix_b, h_mb.size() * 2, cudaMemcpyDeviceToHost));

    constexpr int kMaxT = 64;
    DeviceBuffer d_anchor(kMaxT * 8192 * 4);
    DeviceBuffer d_sprev(kMaxT * 8192 * 4);
    DeviceBuffer d_out(kMaxT * 8192 * 4);
    DeviceBuffer d_cat(kMaxT * 16384 * 4);
    DeviceBuffer d_mid(kMaxT * 128 * 4);
    DeviceBuffer d_delta(kMaxT * 8192 * 4);
    DeviceBuffer d_stats(kMaxT * 8 * 4);
    DeviceBuffer d_linws(32ULL << 20);
    DeviceBuffer d_omega(16);

    LoopScratch sc{d_cat.p, d_mid.p, static_cast<float*>(d_delta.p), static_cast<float*>(d_stats.p),
                   d_linws.p, d_linws.bytes, &cublas};

    for (int T : {1, 8, 64}) {
        auto h_anchor = make_vec(T * 8192, 100 + T, 2.5f);
        auto h_sprev  = make_vec(T * 8192, 200 + T, 3.0f);
        CUDA_CHECK(cudaMemcpy(d_anchor.p, h_anchor.data(), T * 8192 * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sprev.p, h_sprev.data(), T * 8192 * 4, cudaMemcpyHostToDevice));

        // 1. WorkspaceEntry GPU
        loop_workspace_entry(static_cast<const float*>(d_anchor.p),
                             static_cast<const float*>(d_sprev.p),
                             static_cast<float*>(d_out.p), T, ep, sc, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> gpu_entry(T * 8192);
        CUDA_CHECK(cudaMemcpy(gpu_entry.data(), d_out.p, T * 8192 * 4, cudaMemcpyDeviceToHost));

        // 1. WorkspaceEntry CPU FP64 ref
        std::vector<float> ns(T * 8192), na(T * 8192), s_hat(T * 8192);
        grouped_rms_norm_ref(h_sprev.data(), h_op_ws.data(), ns.data(), T);
        grouped_rms_norm_ref(h_anchor.data(), h_op_wa.data(), na.data(), T);
        rms_match_ref(ns.data(), h_anchor.data(), s_hat.data(), T);

        std::vector<float> ref_delta(T * 8192, 0.0f);
        for (int t = 0; t < T; ++t) {
            std::vector<double> mid(128, 0.0);
            for (int r = 0; r < 128; ++r) {
                double acc = 0.0;
                for (int k = 0; k < 8192; ++k) {
                    acc += double(ns[t * 8192 + k]) * double(bf16_to_f32(h_ea[r * 16384 + k]));
                }
                for (int k = 0; k < 8192; ++k) {
                    acc += double(na[t * 8192 + k]) * double(bf16_to_f32(h_ea[r * 16384 + 8192 + k]));
                }
                mid[r] = acc;
            }
            for (int o = 0; o < 8192; ++o) {
                double acc = 0.0;
                for (int r = 0; r < 128; ++r) acc += mid[r] * double(bf16_to_f32(h_eb[o * 128 + r]));
                ref_delta[t * 8192 + o] = static_cast<float>(acc);
            }
        }
        std::vector<float> ref_delta_m(T * 8192);
        rms_match_ref(ref_delta.data(), h_anchor.data(), ref_delta_m.data(), T);
        std::vector<float> ref_entry(T * 8192);
        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < 8192; ++i) {
                const int idx = t * 8192 + i;
                ref_entry[idx] = h_anchor[idx] + h_gs[i] * (s_hat[idx] - h_anchor[idx]) +
                                 h_gm[i] * ref_delta_m[idx];
            }
        }
        const float err_entry = max_abs_diff(gpu_entry, ref_entry);
        const float tol_entry = (T <= 16) ? 1e-5f : 5e-4f;
        std::cout << "T=" << T << " WorkspaceEntry max_abs_diff=" << err_entry << "\n";
        if (err_entry > tol_entry) {
            std::cerr << "FAIL: WorkspaceEntry diff " << err_entry << " > " << tol_entry << "\n";
            return 1;
        }

        // 2. CrossPassMixer GPU
        CUDA_CHECK(cudaMemcpy(d_out.p, h_anchor.data(), T * 8192 * 4, cudaMemcpyHostToDevice));
        loop_cross_pass_mixer(static_cast<float*>(d_out.p),
                              static_cast<const float*>(d_sprev.p), T, mp, sc, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> gpu_mix(T * 8192);
        CUDA_CHECK(cudaMemcpy(gpu_mix.data(), d_out.p, T * 8192 * 4, cudaMemcpyDeviceToHost));

        std::vector<float> u(T * 8192);
        grouped_rms_norm_ref(h_sprev.data(), h_mn.data(), u.data(), T);
        std::vector<float> ref_md(T * 8192, 0.0f);
        for (int t = 0; t < T; ++t) {
            std::vector<double> mid(128, 0.0);
            for (int r = 0; r < 128; ++r) {
                double acc = 0.0;
                for (int k = 0; k < 8192; ++k) {
                    acc += double(u[t * 8192 + k]) * double(bf16_to_f32(h_ma[r * 8192 + k]));
                }
                mid[r] = acc;
            }
            for (int o = 0; o < 8192; ++o) {
                double acc = 0.0;
                for (int r = 0; r < 128; ++r) acc += mid[r] * double(bf16_to_f32(h_mb[o * 128 + r]));
                ref_md[t * 8192 + o] = static_cast<float>(acc);
            }
        }
        std::vector<float> ref_md_m(T * 8192);
        rms_match_ref(ref_md.data(), h_anchor.data(), ref_md_m.data(), T);
        std::vector<float> ref_mix(T * 8192);
        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < 8192; ++i) {
                const int idx = t * 8192 + i;
                ref_mix[idx] = h_opdk[i] * h_anchor[idx] + h_gam[i] * ref_md_m[idx];
            }
        }
        const float err_mix = max_abs_diff(gpu_mix, ref_mix);
        const float tol_mix = (T <= 16) ? 1e-5f : 5e-4f;
        std::cout << "T=" << T << " CrossPassMixer max_abs_diff=" << err_mix << "\n";
        if (err_mix > tol_mix) {
            std::cerr << "FAIL: CrossPassMixer diff " << err_mix << " > " << tol_mix << "\n";
            return 1;
        }

        // 3. LoopCD-Hidden GPU (omega=0.0 and omega=0.15)
        for (float omega : {0.0f, 0.15f}) {
            CUDA_CHECK(cudaMemcpy(d_omega.p, &omega, sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_out.p, h_sprev.data(), T * 8192 * 4, cudaMemcpyHostToDevice));
            loop_cd_hidden(static_cast<float*>(d_out.p),
                           static_cast<const float*>(d_anchor.p),
                           static_cast<const float*>(d_omega.p), T, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> gpu_cd(T * 8192);
            CUDA_CHECK(cudaMemcpy(gpu_cd.data(), d_out.p, T * 8192 * 4, cudaMemcpyDeviceToHost));

            std::vector<float> ref_cd = h_sprev;
            if (omega != 0.0f) {
                std::vector<float> ext(T * 8192);
                for (std::size_t i = 0; i < ext.size(); ++i) {
                    ext[i] = h_sprev[i] + omega * (h_sprev[i] - h_anchor[i]);
                }
                rms_match_ref(ext.data(), h_sprev.data(), ref_cd.data(), T);
            }
            const float err_cd = max_abs_diff(gpu_cd, ref_cd);
            std::cout << "T=" << T << " LoopCD(omega=" << omega << ") max_abs_diff=" << err_cd << "\n";
            if (err_cd > 1e-5f) {
                std::cerr << "FAIL: LoopCD diff " << err_cd << "\n";
                return 1;
            }
        }
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    std::cout << "ALL LOOP ADAPTER PARITY CHECKS PASSED!\n";
    return 0;
}
