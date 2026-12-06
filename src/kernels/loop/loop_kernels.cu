#include "kernels/loop/loop.h"

#include "core/device.h"
#include "kernels/common/warp.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

constexpr int kHidden    = dims::kHidden;       // 2048
constexpr int kStreams   = dims::kStreams;      // 4
constexpr int kStreamDim = dims::kStreamHidden; // 8192
constexpr int kEntryIn   = kLoopEntryInDim;     // 16384
constexpr int kRank      = kLoopRank;           // 128
constexpr float kEps     = dims::kRmsEps;       // 1e-6f
constexpr float kInvH    = 1.0f / static_cast<float>(kHidden);
constexpr int kBlock     = 256;                 // 8 warps, 8 elements/thread = 2048
constexpr int kWarps     = kBlock / 32;

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    val = warp_sum(val);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) total += smem[w];
    __syncthreads();
    return total;
}

template <typename CatT>
__device__ __forceinline__ void store_cat8(CatT* dst, const float (&v)[8]);

template <>
__device__ __forceinline__ void store_cat8<float>(float* dst, const float (&v)[8]) {
    *reinterpret_cast<float4*>(dst)     = make_float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(v[4], v[5], v[6], v[7]);
}

template <>
__device__ __forceinline__ void store_cat8<__nv_bfloat16>(__nv_bfloat16* dst, const float (&v)[8]) {
    __nv_bfloat162 p[4];
    p[0] = __floats2bfloat162_rn(v[0], v[1]);
    p[1] = __floats2bfloat162_rn(v[2], v[3]);
    p[2] = __floats2bfloat162_rn(v[4], v[5]);
    p[3] = __floats2bfloat162_rn(v[6], v[7]);
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(p);
}

template <typename CatT>
__device__ __forceinline__ void load_cat8(const CatT* src, float (&v)[8]);

template <>
__device__ __forceinline__ void load_cat8<float>(const float* src, float (&v)[8]) {
    const float4 a = *reinterpret_cast<const float4*>(src);
    const float4 b = *reinterpret_cast<const float4*>(src + 4);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

template <>
__device__ __forceinline__ void load_cat8<__nv_bfloat16>(const __nv_bfloat16* src, float (&v)[8]) {
    const uint4 raw = *reinterpret_cast<const uint4*>(src);
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float2 f0 = __bfloat1622float2(p[0]);
    float2 f1 = __bfloat1622float2(p[1]);
    float2 f2 = __bfloat1622float2(p[2]);
    float2 f3 = __bfloat1622float2(p[3]);
    v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
    v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
}

// -----------------------------------------------------------------------------
// 1. WorkspaceEntry norm: grid = (T, 4), block = 256
template <typename CatT>
__global__ __launch_bounds__(kBlock) void loop_entry_norm_kernel(
    const float* __restrict__ anchor, const float* __restrict__ s_prev,
    const float* __restrict__ op_ws, const float* __restrict__ op_wa,
    CatT* __restrict__ cat, float* __restrict__ stats) {
    __shared__ float smem[kWarps];
    const int t            = static_cast<int>(blockIdx.x);
    const int s            = static_cast<int>(blockIdx.y);
    const int d0           = static_cast<int>(threadIdx.x) * 8;
    const std::int64_t off = (static_cast<std::int64_t>(t) * kStreams + s) * kHidden + d0;
    const int woff         = s * kHidden + d0;

    float af[8], sf[8], ws[8], wa[8];
    load_cat8<float>(anchor + off, af);
    load_cat8<float>(s_prev + off, sf);
    load_cat8<float>(op_ws + woff, ws);
    load_cat8<float>(op_wa + woff, wa);

    float ss_a = 0.0f, ss_s = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        ss_a = fmaf(af[i], af[i], ss_a);
        ss_s = fmaf(sf[i], sf[i], ss_s);
    }
    const float sum_a = block_reduce_sum(ss_a, smem);
    const float sum_s = block_reduce_sum(ss_s, smem);

    const float var_a = sum_a * kInvH + kEps;
    const float rms_a = sqrtf(var_a);
    const float inv_a = rsqrtf(var_a);
    const float inv_s = rsqrtf(sum_s * kInvH + kEps);

    float ns[8], na[8];
    float ss_ns = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        ns[i] = sf[i] * inv_s * ws[i];
        na[i] = af[i] * inv_a * wa[i];
        ss_ns = fmaf(ns[i], ns[i], ss_ns);
    }
    const float sum_ns      = block_reduce_sum(ss_ns, smem);
    const float rms_ns      = sqrtf(sum_ns * kInvH + kEps);
    const float scale_s_hat = rms_a / rms_ns;

    if (threadIdx.x == 0) {
        stats[static_cast<std::int64_t>(t) * 8 + s]     = rms_a;
        stats[static_cast<std::int64_t>(t) * 8 + 4 + s] = scale_s_hat;
    }

    const std::int64_t cat_base = static_cast<std::int64_t>(t) * kEntryIn + s * kHidden + d0;
    store_cat8<CatT>(cat + cat_base, ns);
    store_cat8<CatT>(cat + cat_base + kStreamDim, na);
}

// -----------------------------------------------------------------------------
// 2. Decode/verify low-rank projections (FP32 acts x BF16 weights -> FP32)
// proj_a: mid[T][128] = x[T][K] @ W[128][K]^T, grid = (128), block = 256
template <int MaxT, int K>
__global__ __launch_bounds__(kBlock) void loop_proj_a_decode_kernel(
    const float* __restrict__ x, const __nv_bfloat16* __restrict__ W, float* __restrict__ mid,
    int T) {
    __shared__ float sw[MaxT][kWarps];
    const int r    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float acc[MaxT];
#pragma unroll
    for (int t = 0; t < MaxT; ++t) acc[t] = 0.0f;

    const __nv_bfloat16* wrow = W + static_cast<std::int64_t>(r) * K;
    for (int k = tid * 8; k < K; k += kBlock * 8) {
        const uint4 wraw        = *reinterpret_cast<const uint4*>(wrow + k);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&wraw);
        const float2 w01 = __bfloat1622float2(p[0]);
        const float2 w23 = __bfloat1622float2(p[1]);
        const float2 w45 = __bfloat1622float2(p[2]);
        const float2 w67 = __bfloat1622float2(p[3]);
#pragma unroll
        for (int t = 0; t < MaxT; ++t) {
            if (t < T) {
                const float* xt = x + static_cast<std::int64_t>(t) * K + k;
                const float4 x0 = *reinterpret_cast<const float4*>(xt);
                const float4 x1 = *reinterpret_cast<const float4*>(xt + 4);
                float a         = acc[t];
                a = fmaf(x0.x, w01.x, a);
                a = fmaf(x0.y, w01.y, a);
                a = fmaf(x0.z, w23.x, a);
                a = fmaf(x0.w, w23.y, a);
                a = fmaf(x1.x, w45.x, a);
                a = fmaf(x1.y, w45.y, a);
                a = fmaf(x1.z, w67.x, a);
                a = fmaf(x1.w, w67.y, a);
                acc[t] = a;
            }
        }
    }

#pragma unroll
    for (int t = 0; t < MaxT; ++t) {
        if (t < T) {
            const float s = warp_sum(acc[t]);
            if (lane == 0) sw[t][warp] = s;
        }
    }
    __syncthreads();
    if (tid < T) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) total += sw[tid][w];
        mid[static_cast<std::int64_t>(tid) * kRank + r] = total;
    }
}

// proj_b: delta[T][8192] = mid[T][128] @ W[8192][128]^T, grid = (256), block = 256 (32 rows/CTA)
template <int MaxT>
__global__ __launch_bounds__(kBlock) void loop_proj_b_decode_kernel(
    const float* __restrict__ mid, const __nv_bfloat16* __restrict__ W, float* __restrict__ delta,
    int T) {
    __shared__ float smid[MaxT][kRank];
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int total_mid = T * kRank;
    for (int idx = tid; idx < total_mid; idx += kBlock) {
        smid[idx >> 7][idx & 127] = mid[idx];
    }
    __syncthreads();

    const int row_base = static_cast<int>(blockIdx.x) * 32 + warp * 4;
    const int k0       = lane * 4;

#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        const int row           = row_base + ri;
        const uint2 wraw        = *reinterpret_cast<const uint2*>(W + static_cast<std::int64_t>(row) * kRank + k0);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&wraw);
        const float2 w01        = __bfloat1622float2(p[0]);
        const float2 w23        = __bfloat1622float2(p[1]);
#pragma unroll
        for (int t = 0; t < MaxT; ++t) {
            if (t < T) {
                const float4 m = *reinterpret_cast<const float4*>(&smid[t][k0]);
                float acc      = fmaf(m.x, w01.x, fmaf(m.y, w01.y, fmaf(m.z, w23.x, m.w * w23.y)));
                acc            = warp_sum(acc);
                if (lane == 0) {
                    delta[static_cast<std::int64_t>(t) * kStreamDim + row] = acc;
                }
            }
        }
    }
}

template <int K>
void dispatch_proj_a(const float* x, const __nv_bfloat16* W, float* mid, int T, cudaStream_t s) {
    if (T == 1) {
        loop_proj_a_decode_kernel<1, K><<<kRank, kBlock, 0, s>>>(x, W, mid, 1);
    } else if (T <= 4) {
        loop_proj_a_decode_kernel<4, K><<<kRank, kBlock, 0, s>>>(x, W, mid, T);
    } else if (T <= 8) {
        loop_proj_a_decode_kernel<8, K><<<kRank, kBlock, 0, s>>>(x, W, mid, T);
    } else {
        loop_proj_a_decode_kernel<16, K><<<kRank, kBlock, 0, s>>>(x, W, mid, T);
    }
    CUDA_CHECK(cudaGetLastError());
}

void dispatch_proj_b(const float* mid, const __nv_bfloat16* W, float* delta, int T, cudaStream_t s) {
    constexpr int kBlocks = kStreamDim / 32;  // 256
    if (T == 1) {
        loop_proj_b_decode_kernel<1><<<kBlocks, kBlock, 0, s>>>(mid, W, delta, 1);
    } else if (T <= 4) {
        loop_proj_b_decode_kernel<4><<<kBlocks, kBlock, 0, s>>>(mid, W, delta, T);
    } else if (T <= 8) {
        loop_proj_b_decode_kernel<8><<<kBlocks, kBlock, 0, s>>>(mid, W, delta, T);
    } else {
        loop_proj_b_decode_kernel<16><<<kBlocks, kBlock, 0, s>>>(mid, W, delta, T);
    }
    CUDA_CHECK(cudaGetLastError());
}

// -----------------------------------------------------------------------------
// 3. WorkspaceEntry combine: grid = (T, 4), block = 256
template <typename CatT>
__global__ __launch_bounds__(kBlock) void loop_entry_combine_kernel(
    const float* __restrict__ anchor, const CatT* __restrict__ cat,
    const float* __restrict__ delta, const float* __restrict__ stats,
    const float* __restrict__ gs_tanh, const float* __restrict__ gm_tanh,
    float* __restrict__ out) {
    __shared__ float smem[kWarps];
    const int t            = static_cast<int>(blockIdx.x);
    const int s            = static_cast<int>(blockIdx.y);
    const int d0           = static_cast<int>(threadIdx.x) * 8;
    const std::int64_t off = (static_cast<std::int64_t>(t) * kStreams + s) * kHidden + d0;
    const int woff         = s * kHidden + d0;

    float dv[8];
    load_cat8<float>(delta + off, dv);
    float ss_d = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss_d = fmaf(dv[i], dv[i], ss_d);
    const float rms_d = sqrtf(block_reduce_sum(ss_d, smem) * kInvH + kEps);

    const float rms_a       = stats[static_cast<std::int64_t>(t) * 8 + s];
    const float scale_s_hat = stats[static_cast<std::int64_t>(t) * 8 + 4 + s];
    const float scale_d     = rms_a / rms_d;

    float af[8], ns[8], gs[8], gm[8], res[8];
    load_cat8<float>(anchor + off, af);
    load_cat8<CatT>(cat + static_cast<std::int64_t>(t) * kEntryIn + s * kHidden + d0, ns);
    load_cat8<float>(gs_tanh + woff, gs);
    load_cat8<float>(gm_tanh + woff, gm);

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float s_hat = ns[i] * scale_s_hat;
        res[i] = fmaf(gm[i], dv[i] * scale_d, fmaf(gs[i], s_hat - af[i], af[i]));
    }
    store_cat8<float>(out + off, res);
}

// -----------------------------------------------------------------------------
// 4. CrossPassMixer norm & combine: grid = (T, 4), block = 256
template <typename OutT>
__global__ __launch_bounds__(kBlock) void loop_mixer_norm_kernel(
    const float* __restrict__ s_prev, const float* __restrict__ op_w, OutT* __restrict__ u_out) {
    __shared__ float smem[kWarps];
    const int t            = static_cast<int>(blockIdx.x);
    const int s            = static_cast<int>(blockIdx.y);
    const int d0           = static_cast<int>(threadIdx.x) * 8;
    const std::int64_t off = (static_cast<std::int64_t>(t) * kStreams + s) * kHidden + d0;
    const int woff         = s * kHidden + d0;

    float sf[8], w[8];
    load_cat8<float>(s_prev + off, sf);
    load_cat8<float>(op_w + woff, w);

    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(sf[i], sf[i], ss);
    const float inv_s = rsqrtf(block_reduce_sum(ss, smem) * kInvH + kEps);

    float u[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) u[i] = sf[i] * inv_s * w[i];
    store_cat8<OutT>(u_out + off, u);
}

__global__ __launch_bounds__(kBlock) void loop_mixer_combine_kernel(
    float* __restrict__ x_inout, const float* __restrict__ delta,
    const float* __restrict__ gamma_tanh, const float* __restrict__ one_plus_dkappa_tanh) {
    __shared__ float smem[kWarps];
    const int t            = static_cast<int>(blockIdx.x);
    const int s            = static_cast<int>(blockIdx.y);
    const int d0           = static_cast<int>(threadIdx.x) * 8;
    const std::int64_t off = (static_cast<std::int64_t>(t) * kStreams + s) * kHidden + d0;
    const int woff         = s * kHidden + d0;

    float xv[8], dv[8], gam[8], opdk[8];
    load_cat8<float>(x_inout + off, xv);
    load_cat8<float>(delta + off, dv);
    load_cat8<float>(gamma_tanh + woff, gam);
    load_cat8<float>(one_plus_dkappa_tanh + woff, opdk);

    float ss_x = 0.0f, ss_d = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        ss_x = fmaf(xv[i], xv[i], ss_x);
        ss_d = fmaf(dv[i], dv[i], ss_d);
    }
    const float rms_x   = sqrtf(block_reduce_sum(ss_x, smem) * kInvH + kEps);
    const float rms_d   = sqrtf(block_reduce_sum(ss_d, smem) * kInvH + kEps);
    const float scale_d = rms_x / rms_d;

    float res[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        res[i] = fmaf(gam[i], dv[i] * scale_d, opdk[i] * xv[i]);
    }
    store_cat8<float>(x_inout + off, res);
}

// -----------------------------------------------------------------------------
// 5. LoopCD-Hidden: grid = (T, 4), block = 256
__global__ __launch_bounds__(kBlock) void loop_cd_hidden_kernel(
    float* __restrict__ x_inout, const float* __restrict__ s_0,
    const float* __restrict__ omega_dev) {
    const float omega = *omega_dev;
    if (omega == 0.0f) return;

    __shared__ float smem[kWarps];
    const int t            = static_cast<int>(blockIdx.x);
    const int s            = static_cast<int>(blockIdx.y);
    const int d0           = static_cast<int>(threadIdx.x) * 8;
    const std::int64_t off = (static_cast<std::int64_t>(t) * kStreams + s) * kHidden + d0;

    float mf[8], rf[8], ext[8];
    load_cat8<float>(x_inout + off, mf);
    load_cat8<float>(s_0 + off, rf);

    float ss_m = 0.0f, ss_e = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        ext[i] = fmaf(omega, mf[i] - rf[i], mf[i]);
        ss_m   = fmaf(mf[i], mf[i], ss_m);
        ss_e   = fmaf(ext[i], ext[i], ss_e);
    }
    const float rms_m = sqrtf(block_reduce_sum(ss_m, smem) * kInvH + kEps);
    const float rms_e = sqrtf(block_reduce_sum(ss_e, smem) * kInvH + kEps);
    const float scale = rms_m / rms_e;

    float res[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) res[i] = ext[i] * scale;
    store_cat8<float>(x_inout + off, res);
}

}  // namespace

void loop_workspace_entry(const float* anchor, const float* s_prev, float* out, std::int32_t T,
                          const LoopEntryParams& p, const LoopScratch& sc, cudaStream_t stream) {
    if (T <= 0) return;
    const dim3 grid_ts(static_cast<unsigned>(T), kStreams);
    if (T <= kLoopDecodeMaxT) {
        auto* cat_f32 = static_cast<float*>(sc.cat);
        auto* mid_f32 = static_cast<float*>(sc.mid);
        loop_entry_norm_kernel<float><<<grid_ts, kBlock, 0, stream>>>(
            anchor, s_prev, p.one_plus_norm_s, p.one_plus_norm_a, cat_f32, sc.stats);
        CUDA_CHECK(cudaGetLastError());
        dispatch_proj_a<kEntryIn>(cat_f32, p.entry_a, mid_f32, T, stream);
        dispatch_proj_b(mid_f32, p.entry_b, sc.delta, T, stream);
        loop_entry_combine_kernel<float><<<grid_ts, kBlock, 0, stream>>>(
            anchor, cat_f32, sc.delta, sc.stats, p.gs_tanh, p.gm_tanh, out);
        CUDA_CHECK(cudaGetLastError());
    } else {
        auto* cat_bf16 = static_cast<__nv_bfloat16*>(sc.cat);
        auto* mid_bf16 = static_cast<__nv_bfloat16*>(sc.mid);
        loop_entry_norm_kernel<__nv_bfloat16><<<grid_ts, kBlock, 0, stream>>>(
            anchor, s_prev, p.one_plus_norm_s, p.one_plus_norm_a, cat_bf16, sc.stats);
        CUDA_CHECK(cudaGetLastError());
        linear_bf16_gemm_raw(cat_bf16, T, Bf16Weight{p.entry_a, kRank, kEntryIn}, mid_bf16,
                             /*out_is_f32=*/false, sc.cublas, sc.linear_ws, sc.linear_ws_bytes,
                             stream);
        linear_bf16_gemm_raw(mid_bf16, T, Bf16Weight{p.entry_b, kStreamDim, kRank}, sc.delta,
                             /*out_is_f32=*/true, sc.cublas, sc.linear_ws, sc.linear_ws_bytes,
                             stream);
        loop_entry_combine_kernel<__nv_bfloat16><<<grid_ts, kBlock, 0, stream>>>(
            anchor, cat_bf16, sc.delta, sc.stats, p.gs_tanh, p.gm_tanh, out);
        CUDA_CHECK(cudaGetLastError());
    }
}

void loop_cross_pass_mixer(float* x_inout, const float* s_prev, std::int32_t T,
                           const LoopMixerParams& p, const LoopScratch& sc, cudaStream_t stream) {
    if (T <= 0) return;
    const dim3 grid_ts(static_cast<unsigned>(T), kStreams);
    if (T <= kLoopDecodeMaxT) {
        auto* u_f32   = static_cast<float*>(sc.cat);
        auto* mid_f32 = static_cast<float*>(sc.mid);
        loop_mixer_norm_kernel<float><<<grid_ts, kBlock, 0, stream>>>(s_prev, p.one_plus_norm, u_f32);
        CUDA_CHECK(cudaGetLastError());
        dispatch_proj_a<kStreamDim>(u_f32, p.mix_a, mid_f32, T, stream);
        dispatch_proj_b(mid_f32, p.mix_b, sc.delta, T, stream);
    } else {
        auto* u_bf16   = static_cast<__nv_bfloat16*>(sc.cat);
        auto* mid_bf16 = static_cast<__nv_bfloat16*>(sc.mid);
        loop_mixer_norm_kernel<__nv_bfloat16><<<grid_ts, kBlock, 0, stream>>>(
            s_prev, p.one_plus_norm, u_bf16);
        CUDA_CHECK(cudaGetLastError());
        linear_bf16_gemm_raw(u_bf16, T, Bf16Weight{p.mix_a, kRank, kStreamDim}, mid_bf16,
                             /*out_is_f32=*/false, sc.cublas, sc.linear_ws, sc.linear_ws_bytes,
                             stream);
        linear_bf16_gemm_raw(mid_bf16, T, Bf16Weight{p.mix_b, kStreamDim, kRank}, sc.delta,
                             /*out_is_f32=*/true, sc.cublas, sc.linear_ws, sc.linear_ws_bytes,
                             stream);
    }
    loop_mixer_combine_kernel<<<grid_ts, kBlock, 0, stream>>>(x_inout, sc.delta, p.gamma_tanh,
                                                              p.one_plus_dkappa_tanh);
    CUDA_CHECK(cudaGetLastError());
}

void loop_cd_hidden(float* x_inout, const float* s_0, const float* omega_dev, std::int32_t T,
                    cudaStream_t stream) {
    if (T <= 0) return;
    const dim3 grid_ts(static_cast<unsigned>(T), kStreams);
    loop_cd_hidden_kernel<<<grid_ts, kBlock, 0, stream>>>(x_inout, s_0, omega_dev);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwengine::kernels
