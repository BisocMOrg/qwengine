#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/qsa/qsa.h"
#include "kernels/qsa/qsa_common.cuh"
#include "model/state.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using namespace qwengine;
using namespace qwengine::kernels;
using namespace qwengine::model;

void require(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(msg);
}

void test_qsa_k4v4_vs_bf16_and_fused() {
    constexpr int32_t T   = 96;   // spans 2 KV pages (64 + 32)
    constexpr int32_t Cap = 128;  // 2 pages

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.7f);

    std::vector<__nv_bfloat16> h_qkv(std::size_t(T) * qsa::kQkvLd);
    for (auto& x : h_qkv) x = __float2bfloat16(dist(rng));
    std::vector<float> h_qnorm(qsa::kHeadDim, 1.0f);
    std::vector<float> h_knorm(qsa::kHeadDim, 1.0f);
    for (int i = 0; i < qsa::kHeadDim; ++i) {
        h_qnorm[std::size_t(i)] = 0.8f + 0.002f * float(i);
        h_knorm[std::size_t(i)] = 0.9f + 0.001f * float(i);
    }
    std::vector<int32_t> h_pos(T);
    for (int32_t i = 0; i < T; ++i) h_pos[std::size_t(i)] = i;
    std::vector<int32_t> h_counts(T, 0);
    std::vector<int32_t> h_selected(std::size_t(T) * qsa::kTopBlocks, 0);

    DeviceBuffer d_qkv(h_qkv.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_qnorm(h_qnorm.size() * sizeof(float));
    DeviceBuffer d_knorm(h_knorm.size() * sizeof(float));
    DeviceBuffer d_pos(h_pos.size() * sizeof(int32_t));
    DeviceBuffer d_counts(h_counts.size() * sizeof(int32_t));
    DeviceBuffer d_selected(h_selected.size() * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpy(d_qkv.p, h_qkv.data(), d_qkv.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qnorm.p, h_qnorm.data(), d_qnorm.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_knorm.p, h_knorm.data(), d_knorm.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos.p, h_pos.data(), d_pos.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_counts.p, h_counts.data(), d_counts.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_selected.p, h_selected.data(), d_selected.bytes, cudaMemcpyHostToDevice));

    DeviceBuffer d_q(std::size_t(T) * qsa::kHeads * qsa::kHeadDim * sizeof(__nv_bfloat16));
    DeviceBuffer d_k(std::size_t(T) * qsa::kKvHeads * qsa::kHeadDim * sizeof(__nv_bfloat16));
    DeviceBuffer d_ws(std::max<std::size_t>(qsa_attention_workspace_bytes(T), 256));

    // Allocate BF16, K4V4 (unfused), K4V4 (fused) caches.
    DeviceBuffer buf_bf16(qsa_kv_layer_bytes(QsaKvFormat::BF16, Cap));
    DeviceBuffer buf_k4_u(qsa_kv_layer_bytes(QsaKvFormat::K4V4, Cap));
    DeviceBuffer buf_k4_f(qsa_kv_layer_bytes(QsaKvFormat::K4V4, Cap));
    buf_bf16.fill(0);
    buf_k4_u.fill(0);
    buf_k4_f.fill(0);
    const QsaKvCache kv_bf16 = qsa_kv_cache_view(QsaKvFormat::BF16, buf_bf16.p, Cap);
    const QsaKvCache kv_k4_u = qsa_kv_cache_view(QsaKvFormat::K4V4, buf_k4_u.p, Cap);
    const QsaKvCache kv_k4_f = qsa_kv_cache_view(QsaKvFormat::K4V4, buf_k4_f.p, Cap);

    require(qsa_kv_bytes_per_token(QsaKvFormat::K4V4) == 576u, "K4V4 bytes_per_token != 576");

    DeviceBuffer out_bf16(std::size_t(T) * qsa::kOutLd * sizeof(__nv_bfloat16));
    DeviceBuffer out_k4_u(std::size_t(T) * qsa::kOutLd * sizeof(__nv_bfloat16));
    DeviceBuffer out_k4_f(std::size_t(T) * qsa::kOutLd * sizeof(__nv_bfloat16));

    // 1. BF16 reference (prefill T=96)
    qsa_qk_norm_rope(static_cast<const __nv_bfloat16*>(d_qkv.p), static_cast<const float*>(d_qnorm.p),
                     static_cast<const float*>(d_knorm.p), static_cast<const int32_t*>(d_pos.p), T,
                     static_cast<__nv_bfloat16*>(d_q.p), static_cast<__nv_bfloat16*>(d_k.p), nullptr);
    qsa_kv_append(kv_bf16, static_cast<const __nv_bfloat16*>(d_k.p),
                  static_cast<const __nv_bfloat16*>(d_qkv.p) + qsa::kValueCol, qsa::kQkvLd,
                  static_cast<const int32_t*>(d_pos.p), T, nullptr);
    qsa_attention(kv_bf16, static_cast<const __nv_bfloat16*>(d_q.p),
                  static_cast<const __nv_bfloat16*>(d_qkv.p), static_cast<const int32_t*>(d_pos.p),
                  static_cast<const int32_t*>(d_selected.p), static_cast<const int32_t*>(d_counts.p),
                  T, d_ws.p, d_ws.bytes, static_cast<__nv_bfloat16*>(out_bf16.p), nullptr);

    // 2. K4V4 unfused (prefill T=96)
    qsa_kv_append(kv_k4_u, static_cast<const __nv_bfloat16*>(d_k.p),
                  static_cast<const __nv_bfloat16*>(d_qkv.p) + qsa::kValueCol, qsa::kQkvLd,
                  static_cast<const int32_t*>(d_pos.p), T, nullptr);
    qsa_attention(kv_k4_u, static_cast<const __nv_bfloat16*>(d_q.p),
                  static_cast<const __nv_bfloat16*>(d_qkv.p), static_cast<const int32_t*>(d_pos.p),
                  static_cast<const int32_t*>(d_selected.p), static_cast<const int32_t*>(d_counts.p),
                  T, d_ws.p, d_ws.bytes, static_cast<__nv_bfloat16*>(out_k4_u.p), nullptr);

    // 3. K4V4 fused (prefill T=96)
    d_q.fill(0);
    qsa_qk_norm_rope_kv_append(kv_k4_f, static_cast<const __nv_bfloat16*>(d_qkv.p),
                               static_cast<const float*>(d_qnorm.p), static_cast<const float*>(d_knorm.p),
                               static_cast<const int32_t*>(d_pos.p), T,
                               static_cast<__nv_bfloat16*>(d_q.p), static_cast<__nv_bfloat16*>(d_k.p),
                               nullptr);
    qsa_attention(kv_k4_f, static_cast<const __nv_bfloat16*>(d_q.p),
                  static_cast<const __nv_bfloat16*>(d_qkv.p), static_cast<const int32_t*>(d_pos.p),
                  static_cast<const int32_t*>(d_selected.p), static_cast<const int32_t*>(d_counts.p),
                  T, d_ws.p, d_ws.bytes, static_cast<__nv_bfloat16*>(out_k4_f.p), nullptr);

    std::vector<__nv_bfloat16> h_bf(std::size_t(T) * qsa::kOutLd);
    std::vector<__nv_bfloat16> h_u(std::size_t(T) * qsa::kOutLd);
    std::vector<__nv_bfloat16> h_f(std::size_t(T) * qsa::kOutLd);
    CUDA_CHECK(cudaMemcpy(h_bf.data(), out_bf16.p, out_bf16.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_u.data(), out_k4_u.p, out_k4_u.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_f.data(), out_k4_f.p, out_k4_f.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    double dot = 0.0, na = 0.0, nb = 0.0, err2 = 0.0, max_fused_diff = 0.0;
    for (std::size_t i = 0; i < h_bf.size(); ++i) {
        const double a = __bfloat162float(h_bf[i]);
        const double b = __bfloat162float(h_f[i]);
        const double u = __bfloat162float(h_u[i]);
        dot += a * b;
        na += a * a;
        nb += b * b;
        err2 += (a - b) * (a - b);
        max_fused_diff = std::max(max_fused_diff, std::fabs(b - u));
    }
    const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb));
    const double rel_rmse = std::sqrt(err2 / na);
    std::cout << "  K4V4 prefill T=96 vs BF16: cos_sim=" << cos_sim
              << " rel_rmse=" << rel_rmse
              << " fused_vs_unfused_max=" << max_fused_diff << "\n";
    require(max_fused_diff == 0.0, "K4V4 fused vs unfused mismatch!");
    require(cos_sim > 0.992 && rel_rmse < 0.13, "K4V4 prefill accuracy out of bounds");

    // 4. Decode split-K path (T=1 at position 95)
    DeviceBuffer out_dec_bf(qsa::kOutLd * sizeof(__nv_bfloat16));
    DeviceBuffer out_dec_k4(qsa::kOutLd * sizeof(__nv_bfloat16));
    const auto* q_last   = static_cast<const __nv_bfloat16*>(d_q.p) + std::size_t(T - 1) * qsa::kHeads * qsa::kHeadDim;
    const auto* qkv_last = static_cast<const __nv_bfloat16*>(d_qkv.p) + std::size_t(T - 1) * qsa::kQkvLd;
    const auto* pos_last = static_cast<const int32_t*>(d_pos.p) + (T - 1);
    const auto* sel_last = static_cast<const int32_t*>(d_selected.p) + std::size_t(T - 1) * qsa::kTopBlocks;
    const auto* cnt_last = static_cast<const int32_t*>(d_counts.p) + (T - 1);
    qsa_attention(kv_bf16, q_last, qkv_last, pos_last, sel_last, cnt_last, 1, d_ws.p, d_ws.bytes,
                  static_cast<__nv_bfloat16*>(out_dec_bf.p), nullptr);
    qsa_attention(kv_k4_f, q_last, qkv_last, pos_last, sel_last, cnt_last, 1, d_ws.p, d_ws.bytes,
                  static_cast<__nv_bfloat16*>(out_dec_k4.p), nullptr);

    std::vector<__nv_bfloat16> h_dbf(qsa::kOutLd), h_dk4(qsa::kOutLd);
    CUDA_CHECK(cudaMemcpy(h_dbf.data(), out_dec_bf.p, out_dec_bf.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_dk4.data(), out_dec_k4.p, out_dec_k4.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    double ddot = 0.0, dna = 0.0, dnb = 0.0, dpre_diff = 0.0;
    for (std::size_t i = 0; i < h_dbf.size(); ++i) {
        const double a = __bfloat162float(h_dbf[i]);
        const double b = __bfloat162float(h_dk4[i]);
        const double p = __bfloat162float(h_f[std::size_t(T - 1) * qsa::kOutLd + i]);
        ddot += a * b;
        dna += a * a;
        dnb += b * b;
        dpre_diff = std::max(dpre_diff, std::fabs(b - p));
    }
    const double dcos = ddot / (std::sqrt(dna) * std::sqrt(dnb));
    std::cout << "  K4V4 decode T=1 (split-K) vs BF16: cos_sim=" << dcos
              << " vs_prefill_max_diff=" << dpre_diff << "\n";
    require(dcos > 0.988 && dpre_diff < 1e-3, "K4V4 decode split-K accuracy/consistency failed");
}

void test_asymmetric_1m_state_layout() {
    // Verify 1M base + 256K loop K4V4 VRAM footprint fits comfortably under 8 GiB.
    StateOptions big;
    big.max_context      = 1048576;
    big.loop_max_context = 262144;
    big.kv_format        = QsaKvFormat::K4V4;
    big.has_mtp          = false;
    big.has_dflash       = true;
    big.max_loop_passes  = 3;
    const std::size_t bytes_1m = ModelState::device_bytes(big);
    const double gib_1m = double(bytes_1m) / double(1ull << 30);
    std::cout << "  ModelState(1M base + 256K loop, K4V4, T=3, DFlash2) = " << gib_1m << " GiB\n";
    require(gib_1m > 7.4 && gib_1m < 7.9, "Unexpected 1M+256K K4V4 state size");

    // Actually allocate a scaled asymmetric state on GPU and verify layer views + reset.
    StateOptions small;
    small.max_context      = 4096;
    small.loop_max_context = 1024;
    small.kv_format        = QsaKvFormat::K4V4;
    small.has_mtp          = false;
    small.has_dflash       = true;
    small.max_loop_passes  = 3;
    ModelState st(small);
    require(st.capacity() == 4096, "base capacity mismatch");
    require(st.loop_capacity() == 1024, "loop capacity mismatch");
    require(st.qsa(0).kv.capacity_tokens == 4096, "base QSA layer 0 capacity mismatch");
    require(st.qsa(9).kv.capacity_tokens == 4096, "base QSA layer 9 capacity mismatch");
    require(st.qsa(st.qsa_cache_index(15, 1)).kv.capacity_tokens == 1024, "loop pass 1 capacity mismatch");
    require(st.qsa(st.qsa_cache_index(27, 2)).kv.capacity_tokens == 1024, "loop pass 2 capacity mismatch");
    st.reset(nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::cout << "  Asymmetric ModelState(4096 base / 1024 loop) GPU alloc & reset OK\n";
}

}  // namespace

int main() {
    std::cout << "[test_k4v4_and_1m]\n";
    test_qsa_k4v4_vs_bf16_and_fused();
    test_asymmetric_1m_state_layout();
    std::cout << "PASS\n";
    return 0;
}
