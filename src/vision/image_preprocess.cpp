#include "vision/image_preprocess.h"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#include "stb_image.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace qwengine::vision {
namespace {

uint16_t float_to_bf16_rn(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    if ((bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    const uint32_t rounding_bias = 0x7fffu + lsb;
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

// Pillow / torchvision bicubic kernel (Keys cubic with a = -0.5).
inline float bicubic_weight(float x) {
    x = std::fabs(x);
    if (x < 1.0f) {
        return (1.5f * x - 2.5f) * x * x + 1.0f;
    }
    if (x < 2.0f) {
        return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
    }
    return 0.0f;
}

struct AxisCoeffs {
    int32_t ksize = 0;
    std::vector<int32_t> bounds;   // [dst_len * 2]: (xmin, count)
    std::vector<float> weights;    // [dst_len * ksize]
};

// Matches Pillow's / torchvision's antialias bicubic 1D filter table.
AxisCoeffs build_bicubic_coeffs(int32_t src_len, int32_t dst_len) {
    const double scale = static_cast<double>(src_len) / static_cast<double>(dst_len);
    const double filterscale = std::max(1.0, scale);
    const double support = 2.0 * filterscale;
    const int32_t ksize = static_cast<int32_t>(std::ceil(support)) * 2 + 1;

    AxisCoeffs c;
    c.ksize = ksize;
    c.bounds.resize(static_cast<size_t>(dst_len) * 2);
    c.weights.assign(static_cast<size_t>(dst_len) * static_cast<size_t>(ksize), 0.0f);

    const double ss = 1.0 / filterscale;
    for (int32_t i = 0; i < dst_len; ++i) {
        const double center = (static_cast<double>(i) + 0.5) * scale;
        int32_t xmin = static_cast<int32_t>(std::floor(center - support + 0.5));
        if (xmin < 0) xmin = 0;
        int32_t xmax = static_cast<int32_t>(std::floor(center + support + 0.5));
        if (xmax > src_len) xmax = src_len;
        const int32_t count = std::max(0, xmax - xmin);
        c.bounds[static_cast<size_t>(i) * 2 + 0] = xmin;
        c.bounds[static_cast<size_t>(i) * 2 + 1] = count;

        float* wrow = c.weights.data() + static_cast<size_t>(i) * static_cast<size_t>(ksize);
        double wsum = 0.0;
        for (int32_t j = 0; j < count; ++j) {
            const double dist = (static_cast<double>(xmin + j) + 0.5 - center) * ss;
            const float w = bicubic_weight(static_cast<float>(dist));
            wrow[j] = w;
            wsum += w;
        }
        if (wsum != 0.0) {
            const float inv = static_cast<float>(1.0 / wsum);
            for (int32_t j = 0; j < count; ++j) wrow[j] *= inv;
        }
    }
    return c;
}

// Separable bicubic resize RGB8 [src_h, src_w, 3] -> float [dst_h, dst_w, 3] in [0, 255].
std::vector<float> resize_bicubic_rgb(const uint8_t* src, int32_t src_h, int32_t src_w,
                                      int32_t dst_h, int32_t dst_w) {
    if (src_h == dst_h && src_w == dst_w) {
        std::vector<float> out(static_cast<size_t>(dst_h) * dst_w * 3);
        for (size_t i = 0; i < out.size(); ++i) out[i] = static_cast<float>(src[i]);
        return out;
    }

    // Horizontal pass: [src_h, src_w, 3] -> [src_h, dst_w, 3]
    const AxisCoeffs cx = build_bicubic_coeffs(src_w, dst_w);
    std::vector<float> tmp(static_cast<size_t>(src_h) * dst_w * 3);
    for (int32_t y = 0; y < src_h; ++y) {
        const uint8_t* srow = src + static_cast<size_t>(y) * src_w * 3;
        float* trow = tmp.data() + static_cast<size_t>(y) * dst_w * 3;
        for (int32_t x = 0; x < dst_w; ++x) {
            const int32_t xmin = cx.bounds[static_cast<size_t>(x) * 2 + 0];
            const int32_t count = cx.bounds[static_cast<size_t>(x) * 2 + 1];
            const float* w = cx.weights.data() + static_cast<size_t>(x) * cx.ksize;
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int32_t j = 0; j < count; ++j) {
                const uint8_t* p = srow + static_cast<size_t>(xmin + j) * 3;
                const float wj = w[j];
                r += wj * static_cast<float>(p[0]);
                g += wj * static_cast<float>(p[1]);
                b += wj * static_cast<float>(p[2]);
            }
            trow[static_cast<size_t>(x) * 3 + 0] = r;
            trow[static_cast<size_t>(x) * 3 + 1] = g;
            trow[static_cast<size_t>(x) * 3 + 2] = b;
        }
    }

    // Vertical pass: [src_h, dst_w, 3] -> [dst_h, dst_w, 3]
    const AxisCoeffs cy = build_bicubic_coeffs(src_h, dst_h);
    std::vector<float> out(static_cast<size_t>(dst_h) * dst_w * 3);
    for (int32_t y = 0; y < dst_h; ++y) {
        const int32_t ymin = cy.bounds[static_cast<size_t>(y) * 2 + 0];
        const int32_t count = cy.bounds[static_cast<size_t>(y) * 2 + 1];
        const float* w = cy.weights.data() + static_cast<size_t>(y) * cy.ksize;
        float* orow = out.data() + static_cast<size_t>(y) * dst_w * 3;
        for (int32_t x = 0; x < dst_w; ++x) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int32_t j = 0; j < count; ++j) {
                const float* p = tmp.data() + (static_cast<size_t>(ymin + j) * dst_w + x) * 3;
                const float wj = w[j];
                r += wj * p[0];
                g += wj * p[1];
                b += wj * p[2];
            }
            orow[static_cast<size_t>(x) * 3 + 0] = std::clamp(r, 0.0f, 255.0f);
            orow[static_cast<size_t>(x) * 3 + 1] = std::clamp(g, 0.0f, 255.0f);
            orow[static_cast<size_t>(x) * 3 + 2] = std::clamp(b, 0.0f, 255.0f);
        }
    }
    return out;
}

}  // namespace

std::vector<uint8_t> base64_decode(std::string_view encoded) {
    static constexpr int8_t kTable[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    std::vector<uint8_t> out;
    out.reserve((encoded.size() * 3) / 4);
    uint32_t val = 0;
    int valb = -8;
    for (unsigned char ch : encoded) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
        const int8_t d = kTable[ch];
        if (d == -2) break;  // '=' padding
        if (d < 0) throw std::invalid_argument("base64_decode: invalid base64 character");
        val = (val << 6) | static_cast<uint32_t>(d);
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<uint8_t>((val >> valb) & 0xffu));
            valb -= 8;
        }
    }
    return out;
}

std::vector<uint8_t> decode_data_image_url(std::string_view url) {
    constexpr std::string_view kPrefix = "data:image/";
    if (url.size() <= kPrefix.size() || url.substr(0, kPrefix.size()) != kPrefix) {
        throw std::invalid_argument(
            "image_url must be a base64 data URI (data:image/<fmt>;base64,...)");
    }
    const size_t comma = url.find(',');
    if (comma == std::string_view::npos) {
        throw std::invalid_argument("malformed data:image URI (missing comma)");
    }
    const std::string_view meta = url.substr(0, comma);
    if (meta.find(";base64") == std::string_view::npos) {
        throw std::invalid_argument("data:image URI must use ;base64 encoding");
    }
    auto bytes = base64_decode(url.substr(comma + 1));
    if (bytes.empty()) {
        throw std::invalid_argument("empty base64 image payload");
    }
    return bytes;
}

std::pair<int32_t, int32_t> smart_resize(int32_t height, int32_t width, int32_t factor,
                                         int32_t min_pixels, int32_t max_pixels) {
    if (height <= 0 || width <= 0) {
        throw std::invalid_argument("smart_resize: image dimensions must be positive");
    }
    const double aspect =
        static_cast<double>(std::max(height, width)) / static_cast<double>(std::min(height, width));
    if (aspect > 200.0) {
        throw std::invalid_argument("smart_resize: aspect ratio exceeds 200");
    }
    auto round_even = [](double v) -> int64_t {
        // Python round() uses round-half-to-even (nearbyint under default FE_TONEAREST).
        return static_cast<int64_t>(std::nearbyint(v));
    };
    int64_t h_bar = std::max<int64_t>(factor, round_even(static_cast<double>(height) / factor) * factor);
    int64_t w_bar = std::max<int64_t>(factor, round_even(static_cast<double>(width) / factor) * factor);
    if (h_bar * w_bar > max_pixels) {
        const double beta =
            std::sqrt((static_cast<double>(height) * static_cast<double>(width)) / max_pixels);
        h_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::floor(height / beta / factor)) * factor);
        w_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::floor(width / beta / factor)) * factor);
    } else if (h_bar * w_bar < min_pixels) {
        const double beta =
            std::sqrt(static_cast<double>(min_pixels) / (static_cast<double>(height) * width));
        h_bar = static_cast<int64_t>(std::ceil(height * beta / factor)) * factor;
        w_bar = static_cast<int64_t>(std::ceil(width * beta / factor)) * factor;
    }
    return {static_cast<int32_t>(h_bar), static_cast<int32_t>(w_bar)};
}

PreprocessedImage preprocess_rgb(const uint8_t* rgb, int32_t height, int32_t width,
                                 const VisionConfig& cfg) {
    const auto [rh, rw] = smart_resize(height, width, cfg.factor(), cfg.min_pixels, cfg.max_pixels);
    const std::vector<float> resized = resize_bicubic_rgb(rgb, height, width, rh, rw);

    const int32_t ps = cfg.patch_size;
    const int32_t ms = cfg.spatial_merge_size;
    const int32_t tp = cfg.temporal_patch_size;
    const int32_t grid_h = rh / ps;
    const int32_t grid_w = rw / ps;
    const int32_t blocks_h = grid_h / ms;
    const int32_t blocks_w = grid_w / ms;
    const int32_t patch_dim = cfg.patch_dim();  // 1536

    PreprocessedImage out;
    out.grid = GridThw{1, grid_h, grid_w};
    out.orig_height = height;
    out.orig_width = width;
    out.patches_bf16.resize(static_cast<size_t>(grid_h) * grid_w * patch_dim);

    // Block-grouped patchify: [blocks_h, blocks_w, ms, ms, C=3, T=2, ps, ps]
    // Normalization: (pixel / 255.0 - 0.5) / 0.5 = pixel * (2.0 / 255.0) - 1.0
    constexpr float kScale = 2.0f / 255.0f;
    size_t patch_idx = 0;
    for (int32_t bh = 0; bh < blocks_h; ++bh) {
        for (int32_t bw = 0; bw < blocks_w; ++bw) {
            for (int32_t mh = 0; mh < ms; ++mh) {
                for (int32_t mw = 0; mw < ms; ++mw) {
                    const int32_t y0 = (bh * ms + mh) * ps;
                    const int32_t x0 = (bw * ms + mw) * ps;
                    uint16_t* dst = out.patches_bf16.data() + patch_idx * patch_dim;
                    for (int32_t c = 0; c < 3; ++c) {
                        for (int32_t py = 0; py < ps; ++py) {
                            const float* row =
                                resized.data() + (static_cast<size_t>(y0 + py) * rw + x0) * 3;
                            for (int32_t px = 0; px < ps; ++px) {
                                const float norm = row[static_cast<size_t>(px) * 3 + c] * kScale - 1.0f;
                                const uint16_t bf = float_to_bf16_rn(norm);
                                for (int32_t t = 0; t < tp; ++t) {
                                    const size_t f =
                                        ((static_cast<size_t>(c) * tp + t) * ps + py) * ps + px;
                                    dst[f] = bf;
                                }
                            }
                        }
                    }
                    ++patch_idx;
                }
            }
        }
    }
    return out;
}

PreprocessedImage preprocess_image_bytes(std::span<const uint8_t> bytes, const VisionConfig& cfg) {
    if (bytes.empty()) {
        throw std::invalid_argument("preprocess_image_bytes: empty image buffer");
    }
    if (bytes.size() > (64u << 20)) {
        throw std::invalid_argument("preprocess_image_bytes: image payload exceeds 64 MiB limit");
    }
    int w = 0, h = 0, comp = 0;
    unsigned char* rgb = stbi_load_from_memory(
        bytes.data(), static_cast<int>(bytes.size()), &w, &h, &comp, 3);
    if (!rgb) {
        const char* reason = stbi_failure_reason();
        throw std::invalid_argument(std::string("failed to decode image: ") +
                                    (reason ? reason : "unknown format"));
    }
    try {
        PreprocessedImage res = preprocess_rgb(rgb, h, w, cfg);
        stbi_image_free(rgb);
        return res;
    } catch (...) {
        stbi_image_free(rgb);
        throw;
    }
}

PreprocessedImage preprocess_image_url(std::string_view url, const VisionConfig& cfg) {
    const auto bytes = decode_data_image_url(url);
    return preprocess_image_bytes(bytes, cfg);
}

}  // namespace qwengine::vision
