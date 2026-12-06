#include "model/state.h"

#include "core/device.h"
#include "core/model_dims.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace qwengine::model {
namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

int32_t round_capacity(int32_t tokens) {
  if (tokens <= 0) throw std::invalid_argument("max_context must be positive");
  const int32_t page = kernels::kQsaKvPageTokens;
  if (tokens > std::numeric_limits<int32_t>::max() - (page - 1))
    throw std::invalid_argument("max_context exceeds the page-aligned position range");
  return (tokens + page - 1) / page * page;
}

int32_t validate_loop_passes(int32_t p) {
  if (p < 1 || p > kernels::kLoopMaxPasses) {
    throw std::invalid_argument("max_loop_passes must be in [1, 3]");
  }
  return p;
}

struct Layout {
  int32_t max_loop_passes = 1;
  std::array<std::size_t, kernels::kLoopMaxPasses> gdn_pool{};
  std::array<std::size_t, kernels::kLoopMaxPasses> gdn_records{};
  std::size_t gdn_control = 0;
  int32_t base_qsa = kQsaCaches;
  int32_t num_qsa = kQsaCaches;
  int32_t loop_cap = 0;
  std::vector<int32_t> layer_cap;
  std::vector<std::size_t> kv;
  std::vector<std::size_t> indexer;
  std::vector<std::size_t> indexer_bytes;
  std::size_t ple = 0, ring_mrope = 0, dflash_ring = 0, dflash_ring_bytes = 0, total = 0;
  std::size_t gdn_pool_bytes = 0;
};

Layout layout(const StateOptions& o) {
  const int32_t cap = round_capacity(o.max_context);
  const int32_t loop_cap =
      (o.loop_max_context > 0 && o.loop_max_context < cap) ? round_capacity(o.loop_max_context) : cap;
  Layout l;
  l.loop_cap = loop_cap;
  l.max_loop_passes = validate_loop_passes(o.max_loop_passes);
  l.base_qsa = o.has_mtp ? kQsaCaches : kMtpCache;
  l.num_qsa = l.base_qsa + (l.max_loop_passes - 1) * kernels::kLoopQsaCount;
  l.layer_cap.resize(std::size_t(l.num_qsa), cap);
  l.kv.resize(std::size_t(l.num_qsa), 0);
  l.indexer.resize(std::size_t(l.num_qsa), 0);
  l.indexer_bytes.resize(std::size_t(l.num_qsa), 0);

  std::size_t off = 0;
  l.gdn_pool_bytes = kernels::gdn_state_pool_bytes(1);
  const std::size_t rec_bytes = kernels::gdn_records_bytes();
  for (int p = 0; p < l.max_loop_passes; ++p) {
    l.gdn_pool[std::size_t(p)] = off;    off = align_up(off + l.gdn_pool_bytes);
    l.gdn_records[std::size_t(p)] = off; off = align_up(off + rec_bytes);
  }
  l.gdn_control = off; off = align_up(off + sizeof(kernels::GdnStepControl));
  for (int i = 0; i < l.num_qsa; ++i) {
    const int32_t c = (i < l.base_qsa) ? cap : loop_cap;
    l.layer_cap[std::size_t(i)] = c;
    const std::size_t kv_bytes = kernels::qsa_kv_layer_bytes(o.kv_format, c);
    const std::size_t idx_bytes = kernels::indexer_state_bytes(c);
    l.kv[std::size_t(i)] = off;            off = align_up(off + kv_bytes);
    l.indexer[std::size_t(i)] = off;       off = align_up(off + idx_bytes);
    l.indexer_bytes[std::size_t(i)] = idx_bytes;
  }
  l.ple = off; off = align_up(off + std::size_t(dims::kPleConvState) * dims::kStreamHidden * 2);
  l.ring_mrope = off; off = align_up(off + std::size_t(l.num_qsa) * 256);
  if (o.has_dflash) {
    const std::size_t layer_kv_bytes =
        std::size_t(kernels::kDflashRingCapacity) * kernels::kDflashKvDim * sizeof(__nv_bfloat16);
    l.dflash_ring = off;
    l.dflash_ring_bytes = std::size_t(kernels::kDflashLayers) * 2 * layer_kv_bytes;
    off = align_up(off + l.dflash_ring_bytes);
  }
  l.total = off;
  return l;
}

}  // namespace

std::size_t ModelState::device_bytes(const StateOptions& options) { return layout(options).total; }

std::vector<PositionRegion> ModelState::position_regions(const StateOptions& options) {
  const Layout l = layout(options);
  std::vector<PositionRegion> regions;
  for (int i = 0; i < l.num_qsa; ++i) {
    const int32_t c = l.layer_cap[std::size_t(i)];
    const auto planes = kernels::qsa_kv_planes(options.kv_format, c);
    for (const auto& p : planes)
      if (p.bytes) regions.push_back({l.kv[std::size_t(i)] + p.offset, p.bytes, p.bytes / std::size_t(c)});
    const std::size_t keys = std::size_t(c / 4) * 128 * 2;
    regions.push_back({l.indexer[std::size_t(i)] + align_up(16 * 128 * 2), keys, keys / std::size_t(c)});
  }
  return regions;
}

ModelState::ModelState(const StateOptions& options, void* memory)
    : options_(options), capacity_(round_capacity(options.max_context)) {
  const Layout l = layout(options);
  loop_capacity_ = l.loop_cap;
  max_loop_passes_ = l.max_loop_passes;
  base_qsa_caches_ = l.base_qsa;
  num_qsa_caches_ = l.num_qsa;
  bytes_ = l.total;
  if (memory) {
    base_ = static_cast<unsigned char*>(memory);
  } else {
    buffer_ = DeviceBuffer(l.total);
    buffer_.fill(0);
    base_ = static_cast<unsigned char*>(buffer_.p);
  }
  auto* base = base_;
  gdn_pool_bytes_ = l.gdn_pool_bytes;
  for (int p = 0; p < max_loop_passes_; ++p) {
    gdn_pools_[std::size_t(p)] =
        kernels::gdn_state_pool_bind(base + l.gdn_pool[std::size_t(p)], l.gdn_pool_bytes, 1);
    gdn_records_[std::size_t(p)] =
        kernels::gdn_records_bind(base + l.gdn_records[std::size_t(p)], kernels::gdn_records_bytes());
  }
  gdn_control_ = reinterpret_cast<kernels::GdnStepControl*>(base + l.gdn_control);
  qsa_.resize(std::size_t(l.num_qsa));
  for (int i = 0; i < l.num_qsa; ++i) {
    const int32_t c = l.layer_cap[std::size_t(i)];
    QsaLayerState& q = qsa_[std::size_t(i)];
    q.kv = kernels::qsa_kv_cache_view(options.kv_format, base + l.kv[std::size_t(i)], c);
    auto* ix = base + l.indexer[std::size_t(i)];
    q.ring = reinterpret_cast<__nv_bfloat16*>(ix);
    q.block_keys = reinterpret_cast<__nv_bfloat16*>(ix + align_up(16 * 128 * 2));
    q.ring_mrope = reinterpret_cast<int32_t*>(base + l.ring_mrope + std::size_t(i) * 256);
    if (align_up(16 * 128 * 2) + std::size_t(c / 4) * 128 * 2 > l.indexer_bytes[std::size_t(i)])
      throw std::logic_error("indexer state layout does not fit indexer_state_bytes");
  }
  ple_state_ = reinterpret_cast<__nv_bfloat16*>(base + l.ple);
  if (options.has_dflash) {
    dflash_ring_base_ = base + l.dflash_ring;
    dflash_ring_bytes_ = l.dflash_ring_bytes;
    const std::size_t elems =
        std::size_t(kernels::kDflashRingCapacity) * kernels::kDflashKvDim;
    auto* p = reinterpret_cast<__nv_bfloat16*>(dflash_ring_base_);
    for (int i = 0; i < kernels::kDflashLayers; ++i) {
      dflash_k_[std::size_t(i)] = p;
      p += elems;
      dflash_v_[std::size_t(i)] = p;
      p += elems;
    }
  }
}

void ModelState::reset(cudaStream_t stream) {
  std::size_t at = 0;
  for (const PositionRegion& r : position_regions(options_)) {
    if (r.offset > at) CUDA_CHECK(cudaMemsetAsync(base_ + at, 0, r.offset - at, stream));
    at = std::max(at, r.offset + r.bytes);
  }
  if (bytes_ > at) CUDA_CHECK(cudaMemsetAsync(base_ + at, 0, bytes_ - at, stream));
  const kernels::GdnStepControl control{0, 0, 0, 0};
  CUDA_CHECK(cudaMemcpyAsync(gdn_control_, &control, sizeof(control), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

float* ModelState::gdn_recurrent(int32_t gdn_layer, int32_t pass) const {
  return kernels::gdn_recurrent_state(gdn_pool(pass), 0, gdn_layer);
}

__nv_bfloat16* ModelState::gdn_conv(int32_t gdn_layer, int32_t pass) const {
  return kernels::gdn_conv_state(gdn_pool(pass), 0, gdn_layer);
}

int32_t ModelState::qsa_cache_index(int32_t layer, int32_t pass) const {
  const int32_t qi = dims::qsa_index(layer);
  if (pass == 0) return qi;
  const int32_t local = qi - kernels::kLoopQsaBegin;
  if (pass < 1 || pass >= max_loop_passes_ || local < 0 || local >= kernels::kLoopQsaCount) {
    throw std::out_of_range("ModelState::qsa_cache_index: invalid (layer, pass)");
  }
  return base_qsa_caches_ + (pass - 1) * kernels::kLoopQsaCount + local;
}

std::vector<ModelState::Region> ModelState::snapshot_regions() const {
  std::vector<Region> r;
  r.reserve(std::size_t(3 + 2 * (max_loop_passes_ - 1) + num_qsa_caches_ + (options_.has_dflash ? 1 : 0)));
  r.push_back({gdn_pools_[0].recurrent, kernels::gdn_state_slot_recurrent_bytes()});
  r.push_back({gdn_pools_[0].conv, kernels::gdn_state_slot_conv_bytes()});
  // For extra loop passes, only the 12 core GDN layers [9..21) are active.
  constexpr std::size_t kCoreGdnCount =
      std::size_t(kernels::kLoopGdnEnd - kernels::kLoopGdnBegin);
  constexpr std::size_t kCoreRecBytes =
      kCoreGdnCount * kernels::gdn_dims::kRecurrentLayerElems * sizeof(float);
  constexpr std::size_t kCoreConvBytes =
      kCoreGdnCount * kernels::gdn_dims::kConvLayerElems * sizeof(__nv_bfloat16);
  for (int p = 1; p < max_loop_passes_; ++p) {
    r.push_back({gdn_recurrent(kernels::kLoopGdnBegin, p), kCoreRecBytes});
    r.push_back({gdn_conv(kernels::kLoopGdnBegin, p), kCoreConvBytes});
  }
  r.push_back({ple_state_, std::size_t(dims::kPleConvState) * dims::kStreamHidden * 2});
  for (int i = 0; i < num_qsa_caches_; ++i) {
    r.push_back({qsa_[std::size_t(i)].ring, 16 * 128 * 2});
    r.push_back({qsa_[std::size_t(i)].ring_mrope, 16 * 3 * sizeof(int32_t)});
  }
  if (options_.has_dflash && dflash_ring_bytes_ > 0) {
    r.push_back({dflash_ring_base_, dflash_ring_bytes_});
  }
  return r;
}

}  // namespace qwengine::model
