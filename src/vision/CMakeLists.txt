# qwengine_vision_preprocess: pure-CPU image decode, smart_resize, bicubic & patchify.
add_library(qwengine_vision_preprocess STATIC
  image_preprocess.cpp
)
qwengine_internal_includes(qwengine_vision_preprocess)
target_include_directories(qwengine_vision_preprocess PRIVATE ${PROJECT_SOURCE_DIR}/third_party/stb)

# qwengine_vision: GPU BF16 ViT weights loader and VisionEncoder.
add_library(qwengine_vision STATIC
  vision_weights.cpp
  vision_encoder.cpp
)
qwengine_cuda_target(qwengine_vision)
qwengine_internal_includes(qwengine_vision)
target_link_libraries(qwengine_vision PUBLIC
  qwengine_vision_preprocess
  qwengine_core
  qwengine_kernels_vision
  qwengine_kernels_linear
  spdlog::spdlog
  CUDA::cudart)
