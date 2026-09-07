# mini_triton/runtime_msl.py

MSL_HEADER = """#include <metal_stdlib>
using namespace metal;

inline float mt_block_sum(float val, uint tid, uint simd_lane, uint simd_group) {
    float simd_total = simd_sum(val);
    threadgroup float shared_sums[32];

    if (simd_lane == 0) {
        shared_sums[simd_group] = simd_total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float block_total = 0.0f;
    if (simd_group == 0) {
        float g_val = (tid < 32) ? shared_sums[tid] : 0.0f;
        block_total = simd_sum(g_val);
    }
    
    if (tid == 0) {
        shared_sums[0] = block_total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    return shared_sums[0];
}
"""