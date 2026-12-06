#include "io/ple_store.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#ifndef MAP_HUGE_SHIFT
#define MAP_HUGE_SHIFT 26
#endif
#ifndef MAP_HUGE_2MB
#define MAP_HUGE_2MB (21 << MAP_HUGE_SHIFT)
#endif
#ifndef MAP_HUGE_1GB
#define MAP_HUGE_1GB (30 << MAP_HUGE_SHIFT)
#endif

namespace qwengine::io {
namespace {

std::uint64_t query_mem_available_bytes() {
    std::ifstream in("/proc/meminfo");
    std::string key;
    std::uint64_t kb = 0;
    std::string unit;
    while (in >> key >> kb >> unit) {
        if (key == "MemAvailable:") return kb * 1024ULL;
    }
    return 0;
}

void pread_exact(int fd, void* dst, std::size_t bytes, std::uint64_t offset,
                 const std::string& label) {
    auto* out        = static_cast<std::uint8_t*>(dst);
    std::size_t done = 0;
    while (done < bytes) {
        const ssize_t n = ::pread(fd, out + done, bytes - done,
                                  static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("PleStore: pread failed on " + label + ": " +
                                     std::strerror(errno));
        }
        if (n == 0) {
            throw std::runtime_error("PleStore: unexpected EOF reading " + label);
        }
        done += static_cast<std::size_t>(n);
    }
}

}  // namespace

NgramHistory NgramHistory::advanced(const std::int32_t* tokens, int n, std::int32_t eos) const {
    if (n <= 0) return *this;
    if (n == 1) return NgramHistory{tokens[0], prev1 == eos ? eos : prev1};
    const std::int32_t p1 = tokens[n - 1];
    const std::int32_t p2 = tokens[n - 2];
    return NgramHistory{p1, p2};
}

void ngram_row_ids(const PleParams& p, const std::int32_t* tokens, int T,
                   const NgramHistory& history, std::uint64_t* out) {
    std::int32_t prev1    = history.prev1;
    std::int32_t prev2    = history.prev2;
    const std::int64_t m0 = p.multipliers[0];
    const std::int64_t m1 = p.multipliers[1];
    const std::int64_t m2 = p.multipliers[2];
    for (int t = 0; t < T; ++t) {
        const std::int32_t x0     = tokens[t];
        const std::int32_t h1     = prev1;
        const std::int32_t h2     = (prev1 == p.eos) ? p.eos : prev2;
        const std::int64_t mixed2 = (static_cast<std::int64_t>(x0) * m0) ^
                                    (static_cast<std::int64_t>(h1) * m1);
        const std::int64_t mixed3 = mixed2 ^ (static_cast<std::int64_t>(h2) * m2);
        std::uint64_t* row        = out + static_cast<std::size_t>(t) * kNgramHeads;
        for (int h = 0; h < kNgramHeadsPerOrder; ++h) {
            row[h] = static_cast<std::uint64_t>(mixed2 % p.head_sizes[h] + p.head_offsets[h]);
        }
        for (int h = kNgramHeadsPerOrder; h < kNgramHeads; ++h) {
            row[h] = static_cast<std::uint64_t>(mixed3 % p.head_sizes[h] + p.head_offsets[h]);
        }
        prev2 = prev1;
        prev1 = x0;
    }
}

PleStore::PleStore(const SafetensorsModel& model, std::int32_t eos) {
    constexpr const char* kPrefix = "model.language_model.layers.1.ple.ple_embedding.";
    params_.eos                   = eos;

    auto read_i64 = [&](const std::string& name, std::int64_t* dst, std::size_t count) {
        const auto ref = model.at(name);
        if (ref->dtype != "I64" || ref->bytes != count * sizeof(std::int64_t)) {
            throw std::runtime_error("PleStore: unexpected dtype/size for " + name);
        }
        ref.file->read(*ref.tensor, dst);
    };
    read_i64(std::string(kPrefix) + "layer_multipliers", params_.multipliers, 3);
    read_i64(std::string(kPrefix) + "ngram_heads_vocab_sizes", params_.head_sizes, kNgramHeads);
    read_i64(std::string(kPrefix) + "ngram_heads_offsets", params_.head_offsets, kNgramHeads);

    {
        const std::string ws_name = std::string(kPrefix) + "ngram_embedding.weight_scale";
        const auto ref            = model.at(ws_name);
        if (ref->dtype == "F32" && ref->bytes == sizeof(float)) {
            ref.file->read(*ref.tensor, &params_.weight_scale);
        } else if (ref->dtype == "BF16" && ref->bytes == sizeof(std::uint16_t)) {
            std::uint16_t bits = 0;
            ref.file->read(*ref.tensor, &bits);
            const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
            std::memcpy(&params_.weight_scale, &u, sizeof(float));
        } else {
            throw std::runtime_error("PleStore: unexpected weight_scale dtype/size (" + ref->dtype +
                                     ")");
        }
    }

    // mmap every unique safetensors shard that holds ngram_embedding.shard_0..127.
    std::unordered_map<const SafetensorsFile*, const std::uint8_t*> file_map;
    shard_base_.resize(kNgramShards, nullptr);
    shard_locs_.resize(kNgramShards);
    try {
        for (int s = 0; s < kNgramShards; ++s) {
            const std::string name = std::string(kPrefix) + "ngram_embedding.shard_" +
                                     std::to_string(s) + ".weight";
            const auto ref = model.at(name);
            if (ref->dtype != "F8_E4M3" || ref->shape.size() != 2 ||
                ref->shape[1] != kNgramRowBytes) {
                throw std::runtime_error("PleStore: unexpected shard tensor " + name);
            }
            const auto rows = static_cast<std::uint64_t>(ref->shape[0]);
            if (s == 0) {
                params_.shard_rows = rows;
            } else if (rows != params_.shard_rows) {
                throw std::runtime_error("PleStore: unequal shard row count in " + name);
            }
            shard_locs_[std::size_t(s)] = ShardLocation{ref.file->path(), ref->offset, ref->bytes};
            auto it                     = file_map.find(ref.file);
            if (it == file_map.end()) {
                const std::size_t len = static_cast<std::size_t>(ref.file->file_size());
                void* addr = ::mmap(nullptr, len, PROT_READ, MAP_SHARED, ref.file->fd(), 0);
                if (addr == MAP_FAILED) {
                    throw std::runtime_error("PleStore: mmap failed for " +
                                             ref.file->path().string());
                }
                ::madvise(addr, len, MADV_RANDOM);
                mappings_.push_back(MappedFile{ref.file->path(), addr, len});
                it = file_map.emplace(ref.file, static_cast<const std::uint8_t*>(addr)).first;
            }
            shard_base_[std::size_t(s)] = it->second + ref->offset;
        }
    } catch (...) {
        for (const auto& m : mappings_) {
            if (m.addr && m.addr != MAP_FAILED) ::munmap(m.addr, m.length);
        }
        mappings_.clear();
        throw;
    }

    params_.total_rows = params_.shard_rows * kNgramShards;
    for (int h = 0; h < kNgramHeads; ++h) {
        if (params_.head_sizes[h] <= 0 || params_.head_offsets[h] < 0 ||
            static_cast<std::uint64_t>(params_.head_offsets[h] + params_.head_sizes[h]) >
                params_.total_rows) {
            throw std::runtime_error("PleStore: head range exceeds total PLE rows");
        }
    }
}

PleStore::~PleStore() {
    stop_prewarm();
    stop_gather_pool();
    release_host_mappings();
}

void PleStore::read_shard(int s, void* dst) const {
    if (s < 0 || s >= kNgramShards) {
        throw std::out_of_range("PleStore::read_shard: invalid shard index");
    }
    const ShardLocation& loc = shard_locs_[std::size_t(s)];
    const int fd             = ::open(loc.path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("PleStore::read_shard: cannot open " + loc.path.string() + ": " +
                                 std::strerror(errno));
    }
    try {
        pread_exact(fd, dst, static_cast<std::size_t>(loc.bytes), loc.offset, loc.path.string());
    } catch (...) {
        ::close(fd);
        throw;
    }
    ::close(fd);
}

const char* PleStore::ram_mode_name() const noexcept { return ram_mode_; }

bool PleStore::try_load_ram(int read_threads) {
    if (contiguous_base_ != nullptr) return true;
    std::string mode = "auto";
    if (const char* env = std::getenv("QWENGINE_PLE_RAM")) {
        mode = env;
    } else if (const char* env = std::getenv("QWENGINE_PLE_HUGETLB")) {
        if (std::strcmp(env, "0") == 0) mode = "0";
        else if (std::strcmp(env, "1") == 0) mode = "1g";
    }
    if (mode == "0" || mode == "off" || mode == "mmap") return false;

    const std::size_t tbytes = static_cast<std::size_t>(table_bytes());
    constexpr std::size_t k1G = std::size_t(1) << 30;
    constexpr std::size_t k2M = std::size_t(2) << 20;
    auto align_up = [](std::size_t v, std::size_t a) { return (v + a - 1) / a * a; };

    void* addr         = MAP_FAILED;
    std::size_t mbytes = 0;
    const char* chosen = "mmap";

    auto try_hugetlb = [&](std::size_t page_sz, int huge_flag, const char* label) -> bool {
        const std::size_t sz = align_up(tbytes, page_sz);
        void* p = ::mmap(nullptr, sz, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | huge_flag, -1, 0);
        if (p != MAP_FAILED) {
            addr   = p;
            mbytes = sz;
            chosen = label;
            return true;
        }
        return false;
    };

    auto try_thp = [&]() -> bool {
        const std::uint64_t avail = query_mem_available_bytes();
        const std::uint64_t need  = static_cast<std::uint64_t>(tbytes) + (10ULL << 30);
        if (mode != "thp" && avail < need) {
            spdlog::info("PLE RAM THP skipped (MemAvailable {:.1f} GiB < {:.1f} GiB)",
                         double(avail) / double(k1G), double(need) / double(k1G));
            return false;
        }
        const std::size_t sz   = align_up(tbytes, k2M);
        const std::size_t span = sz + k2M;
        void* raw = ::mmap(nullptr, span, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw == MAP_FAILED) return false;
        const auto base    = reinterpret_cast<std::uintptr_t>(raw);
        const auto aligned = (base + k2M - 1) & ~(std::uintptr_t(k2M) - 1);
        const std::size_t head = aligned - base;
        const std::size_t tail = span - head - sz;
        if (head) ::munmap(raw, head);
        if (tail) ::munmap(reinterpret_cast<void*>(aligned + sz), tail);
        addr   = reinterpret_cast<void*>(aligned);
        mbytes = sz;
        chosen = "thp-2M";
        ::madvise(addr, mbytes, MADV_HUGEPAGE);
        return true;
    };

    bool ok = false;
    if (mode == "1g" || mode == "hugetlb") {
        ok = try_hugetlb(k1G, MAP_HUGE_1GB, "hugetlb-1G");
    } else if (mode == "2m") {
        ok = try_hugetlb(k2M, MAP_HUGE_2MB, "hugetlb-2M");
    } else if (mode == "thp") {
        ok = try_thp();
    } else {
        ok = try_hugetlb(k1G, MAP_HUGE_1GB, "hugetlb-1G") ||
             try_hugetlb(k2M, MAP_HUGE_2MB, "hugetlb-2M") ||
             try_thp();
    }
    if (!ok || addr == MAP_FAILED) {
        spdlog::info("PLE contiguous RAM ({}) unavailable; staying on mmap", mode);
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::unordered_map<std::string, int> fds;
    std::vector<int> shard_fd(kNgramShards, -1);
    try {
        for (int s = 0; s < kNgramShards; ++s) {
            const std::string key = shard_locs_[std::size_t(s)].path.string();
            auto it = fds.find(key);
            if (it == fds.end()) {
                const int fd = ::open(key.c_str(), O_RDONLY);
                if (fd < 0) {
                    throw std::runtime_error("PleStore: cannot open " + key + ": " +
                                             std::strerror(errno));
                }
                ::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
                it = fds.emplace(key, fd).first;
            }
            shard_fd[std::size_t(s)] = it->second;
        }

        const int nthreads = std::clamp(read_threads > 0 ? read_threads : 8, 1, 8);
        std::atomic<int> next_shard{0};
        std::mutex err_mu;
        std::exception_ptr first_err;
        const std::size_t sbytes = static_cast<std::size_t>(shard_bytes());
        auto* dst_base           = static_cast<std::uint8_t*>(addr);

        std::vector<std::thread> loaders;
        loaders.reserve(static_cast<std::size_t>(nthreads));
        for (int w = 0; w < nthreads; ++w) {
            loaders.emplace_back([&] {
                try {
                    for (;;) {
                        const int s = next_shard.fetch_add(1, std::memory_order_relaxed);
                        if (s >= kNgramShards) break;
                        const ShardLocation& loc = shard_locs_[std::size_t(s)];
                        pread_exact(shard_fd[std::size_t(s)],
                                    dst_base + static_cast<std::size_t>(s) * sbytes,
                                    static_cast<std::size_t>(loc.bytes), loc.offset,
                                    loc.path.string());
                    }
                } catch (...) {
                    std::lock_guard lock(err_mu);
                    if (!first_err) first_err = std::current_exception();
                }
            });
        }
        for (auto& t : loaders) t.join();
        for (const auto& [_, fd] : fds) ::close(fd);
        if (first_err) std::rethrow_exception(first_err);
    } catch (...) {
        for (const auto& [_, fd] : fds) ::close(fd);
        ::munmap(addr, mbytes);
        throw;
    }

    stop_prewarm();
    for (const auto& m : mappings_) {
        if (m.addr && m.addr != MAP_FAILED) ::munmap(m.addr, m.length);
    }
    mappings_.clear();

    ram_base_        = addr;
    ram_bytes_       = mbytes;
    contiguous_base_ = static_cast<const std::uint8_t*>(addr);
    ram_mode_        = chosen;
    const std::size_t sbytes = static_cast<std::size_t>(shard_bytes());
    for (int s = 0; s < kNgramShards; ++s) {
        shard_base_[std::size_t(s)] = contiguous_base_ + static_cast<std::size_t>(s) * sbytes;
    }

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    spdlog::info("loaded PLE table into contiguous {} RAM ({:.2f} GiB in {:.2f} s, {:.2f} GB/s)",
                 chosen, double(tbytes) / double(k1G), secs,
                 secs > 0.0 ? (double(tbytes) / 1e9) / secs : 0.0);
    return true;
}

void PleStore::release_host_mappings() {
    stop_prewarm();
    for (const auto& m : mappings_) {
        if (m.addr && m.addr != MAP_FAILED) ::munmap(m.addr, m.length);
    }
    mappings_.clear();
    if (ram_base_ && ram_base_ != MAP_FAILED) {
        ::munmap(ram_base_, ram_bytes_);
    }
    ram_base_        = nullptr;
    ram_bytes_       = 0;
    contiguous_base_ = nullptr;
    ram_mode_        = "mmap";
    std::fill(shard_base_.begin(), shard_base_.end(), nullptr);
}

void PleStore::start_background_prewarm() {
    if (mappings_.empty() || prewarm_thread_.joinable()) return;
    int force = -1;
    if (const char* env = std::getenv("QWENGINE_PLE_PREWARM")) {
        if (std::strcmp(env, "0") == 0) force = 0;
        else if (std::strcmp(env, "1") == 0) force = 1;
    }
    if (force == 0) return;

    const std::uint64_t need_bytes = table_bytes() + (8ULL << 30);
    const std::uint64_t avail      = query_mem_available_bytes();
    if (force != 1 && avail < need_bytes) {
        spdlog::info("PLE page-cache prewarm skipped (MemAvailable {:.1f} GiB < {:.1f} GiB)",
                     double(avail) / double(1ULL << 30), double(need_bytes) / double(1ULL << 30));
        return;
    }

    std::vector<std::pair<std::filesystem::path, std::size_t>> targets;
    targets.reserve(mappings_.size());
    for (const auto& m : mappings_) targets.emplace_back(m.path, m.length);

    prewarm_stop_.store(false, std::memory_order_relaxed);
    prewarm_thread_ = std::thread([this, targets = std::move(targets)] {
        constexpr std::size_t kBufBytes = 4ULL << 20;  // 4 MiB sequential chunks
        std::vector<std::uint8_t> buf(kBufBytes);
        for (const auto& [path, len] : targets) {
            if (prewarm_stop_.load(std::memory_order_relaxed)) return;
            const int fd = ::open(path.c_str(), O_RDONLY);
            if (fd < 0) continue;
            ::posix_fadvise(fd, 0, static_cast<off_t>(len), POSIX_FADV_SEQUENTIAL);
            std::size_t off = 0;
            while (off < len && !prewarm_stop_.load(std::memory_order_relaxed)) {
                const std::size_t want = std::min(kBufBytes, len - off);
                const ssize_t n        = ::pread(fd, buf.data(), want, static_cast<off_t>(off));
                if (n <= 0) {
                    if (n < 0 && errno == EINTR) continue;
                    break;
                }
                off += static_cast<std::size_t>(n);
            }
            ::close(fd);
        }
    });
}

void PleStore::stop_prewarm() {
    prewarm_stop_.store(true, std::memory_order_relaxed);
    if (prewarm_thread_.joinable()) prewarm_thread_.join();
}

void PleStore::ensure_gather_pool() {
    if (!workers_.empty()) return;
    const unsigned hw       = std::thread::hardware_concurrency();
    const std::size_t count = std::clamp<std::size_t>(hw ? hw : 8U, 4U, 16U);
    pool_stop_              = false;
    workers_.reserve(count);
    for (std::size_t w = 0; w < count; ++w) {
        workers_.emplace_back([this, w, count] {
            std::uint64_t seen = 0;
            for (;;) {
                const std::uint64_t* ids = nullptr;
                std::uint8_t* staging    = nullptr;
                std::size_t total        = 0;
                {
                    std::unique_lock lock(pool_mu_);
                    pool_cv_.wait(lock, [&] { return pool_stop_ || job_gen_ != seen; });
                    if (pool_stop_) return;
                    seen    = job_gen_;
                    ids     = job_ids_;
                    staging = job_staging_;
                    total   = job_total_;
                }
                const std::size_t begin = (total * w) / count;
                const std::size_t end   = (total * (w + 1)) / count;
                gather_slice(ids, staging, begin, end);
                {
                    std::lock_guard lock(pool_mu_);
                    if (--workers_pending_ == 0) pool_done_cv_.notify_one();
                }
            }
        });
    }
}

void PleStore::stop_gather_pool() {
    if (workers_.empty()) return;
    {
        std::lock_guard lock(pool_mu_);
        pool_stop_ = true;
    }
    pool_cv_.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) t.join();
    }
    workers_.clear();
}

void PleStore::gather_slice(const std::uint64_t* ids, std::uint8_t* staging, std::size_t begin,
                            std::size_t end) const noexcept {
    constexpr std::size_t kPrefetchAhead = 8;
    const std::uint8_t* const cbase      = contiguous_base_;
    if (cbase != nullptr) {
        const std::size_t pre_end = std::min(end, begin + kPrefetchAhead);
        for (std::size_t i = begin; i < pre_end; ++i) {
            const std::uint8_t* p = cbase + (ids[i] << 7);
            __builtin_prefetch(p, 0, 0);
            __builtin_prefetch(p + 64, 0, 0);
        }
        for (std::size_t i = begin; i < end; ++i) {
            if (i + kPrefetchAhead < end) {
                const std::uint8_t* p = cbase + (ids[i + kPrefetchAhead] << 7);
                __builtin_prefetch(p, 0, 0);
                __builtin_prefetch(p + 64, 0, 0);
            }
            std::memcpy(staging + (i << 7), cbase + (ids[i] << 7), kNgramRowBytes);
        }
    } else {
        const std::uint64_t sr = params_.shard_rows;
        const auto row_ptr = [&](std::size_t i) -> const std::uint8_t* {
            const std::uint64_t row   = ids[i];
            const std::uint64_t shard = row / sr;
            const std::uint64_t local = row - shard * sr;
            return shard_base_[static_cast<std::size_t>(shard)] + (local << 7);
        };
        const std::size_t pre_end = std::min(end, begin + kPrefetchAhead);
        for (std::size_t i = begin; i < pre_end; ++i) {
            const std::uint8_t* p = row_ptr(i);
            __builtin_prefetch(p, 0, 0);
            __builtin_prefetch(p + 64, 0, 0);
        }
        for (std::size_t i = begin; i < end; ++i) {
            if (i + kPrefetchAhead < end) {
                const std::uint8_t* p = row_ptr(i + kPrefetchAhead);
                __builtin_prefetch(p, 0, 0);
                __builtin_prefetch(p + 64, 0, 0);
            }
            std::memcpy(staging + (i << 7), row_ptr(i), kNgramRowBytes);
        }
    }
#if defined(__x86_64__) || defined(_M_X64)
    _mm_sfence();
#endif
}

void PleStore::gather_tokens(const std::int32_t* tokens, int T, const NgramHistory& history,
                             std::uint8_t* staging) {
    if (T <= 0) return;
    constexpr int kStackMaxT     = 16;
    constexpr int kParallelMinT  = 64;
    std::uint64_t stack_ids[kStackMaxT * kNgramHeads];
    const std::uint8_t* stack_ptrs[kStackMaxT * kNgramHeads];
    std::vector<std::uint64_t> heap_ids;
    std::uint64_t* ids = stack_ids;
    const std::size_t n = static_cast<std::size_t>(T) * kNgramHeads;
    if (T > kStackMaxT) {
        heap_ids.resize(n);
        ids = heap_ids.data();
    }
    ngram_row_ids(params_, tokens, T, history, ids);
    if (T <= kStackMaxT) {
        if (const std::uint8_t* const cbase = contiguous_base_; cbase != nullptr) {
            constexpr std::size_t kPrefetchAhead = 8;
            const std::size_t pre_end            = std::min(n, kPrefetchAhead);
            for (std::size_t i = 0; i < pre_end; ++i) {
                const std::uint8_t* p = cbase + (ids[i] << 7);
                __builtin_prefetch(p, 0, 0);
                __builtin_prefetch(p + 64, 0, 0);
            }
            for (std::size_t i = 0; i < n; ++i) {
                if (i + kPrefetchAhead < n) {
                    const std::uint8_t* p = cbase + (ids[i + kPrefetchAhead] << 7);
                    __builtin_prefetch(p, 0, 0);
                    __builtin_prefetch(p + 64, 0, 0);
                }
                std::memcpy(staging + (i << 7), cbase + (ids[i] << 7), kNgramRowBytes);
            }
        } else {
            const std::uint64_t sr = params_.shard_rows;
            for (std::size_t i = 0; i < n; ++i) {
                const std::uint64_t row   = ids[i];
                const std::uint64_t shard = row / sr;
                const std::uint64_t local = row - shard * sr;
                const std::uint8_t* src =
                    shard_base_[static_cast<std::size_t>(shard)] + (local << 7);
                stack_ptrs[i] = src;
                __builtin_prefetch(src, 0, 0);
                __builtin_prefetch(src + 64, 0, 0);
            }
            for (std::size_t i = 0; i < n; ++i) {
                std::memcpy(staging + (i << 7), stack_ptrs[i], kNgramRowBytes);
            }
        }
#if defined(__x86_64__) || defined(_M_X64)
        _mm_sfence();
#endif
    } else if (T >= kParallelMinT) {
        ensure_gather_pool();
        {
            std::lock_guard lock(pool_mu_);
            job_ids_         = ids;
            job_staging_     = staging;
            job_total_       = n;
            workers_pending_ = workers_.size();
            ++job_gen_;
        }
        pool_cv_.notify_all();
        std::unique_lock lock(pool_mu_);
        pool_done_cv_.wait(lock, [&] { return workers_pending_ == 0; });
    } else {
        gather_slice(ids, staging, 0, n);
    }
    lookups_ += n;
}

}  // namespace qwengine::io
