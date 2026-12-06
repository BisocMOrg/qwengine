#pragma once

#include "vision/vision_config.h"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace qwengine::vision {

// Standard base64 decoder (ignores ASCII whitespace). Throws std::invalid_argument on malformed input.
std::vector<uint8_t> base64_decode(std::string_view encoded);

// Decodes a data:image/...;base64,... URL into raw image bytes (PNG/JPEG/BMP/GIF/TGA/etc.).
// Throws std::invalid_argument on unsupported scheme or malformed data URL.
std::vector<uint8_t> decode_data_image_url(std::string_view url);

// Exact port of HF Qwen2VLImageProcessor smart_resize.
std::pair<int32_t, int32_t> smart_resize(int32_t height, int32_t width, int32_t factor = 32,
                                         int32_t min_pixels = 65536, int32_t max_pixels = 8388608);

// Preprocesses raw RGB8 pixels [height, width, 3] into Qwen4 block-grouped BF16 patches.
PreprocessedImage preprocess_rgb(const uint8_t* rgb, int32_t height, int32_t width,
                                 const VisionConfig& cfg = {});

// Decodes compressed image bytes (PNG/JPEG/etc. via stb_image) and preprocesses into patches.
PreprocessedImage preprocess_image_bytes(std::span<const uint8_t> bytes,
                                         const VisionConfig& cfg = {});

// Convenience: decodes a data:image/...;base64,... URL and preprocesses into patches.
PreprocessedImage preprocess_image_url(std::string_view url, const VisionConfig& cfg = {});

}  // namespace qwengine::vision
