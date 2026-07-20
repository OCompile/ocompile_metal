#include <metal_stdlib>
using namespace metal;

kernel void vector_add_kernel(
    device const float* x_ptr     [[buffer(0)]],
    device const float* y_ptr     [[buffer(1)]],
    device float* out_ptr         [[buffer(2)]],
    device const int& n_elements  [[buffer(3)]],
    uint pid                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    uint BLOCK_SIZE = 1024;
    uint offset = pid * BLOCK_SIZE + tid;
    if (offset < n_elements) {
        out_ptr[offset] = x_ptr[offset] + y_ptr[offset];
    }
}