# Qwen4 Vision (qwen4_moe_vision) CUDA kernels.
add_library(qwengine_kernels_vision STATIC
  vision_kernels.cu
)
qwengine_cuda_target(qwengine_kernels_vision)
qwengine_internal_includes(qwengine_kernels_vision)
target_link_libraries(qwengine_kernels_vision PUBLIC qwengine_core CUDA::cudart)
