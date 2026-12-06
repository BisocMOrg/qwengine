# Looped-Qwen4-35B-A3B v4 adapter kernels (WorkspaceEntry, CrossPassMixer, LoopCD-Hidden).
add_library(qwengine_kernels_loop STATIC
  loop_kernels.cu
)
qwengine_cuda_target(qwengine_kernels_loop)
qwengine_internal_includes(qwengine_kernels_loop)
target_link_libraries(qwengine_kernels_loop PUBLIC qwengine_core qwengine_kernels_linear)
