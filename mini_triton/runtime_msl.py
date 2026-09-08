# runtime_msl.py

MSL_BASE_HEADER = """#include <metal_stdlib>
using namespace metal;
"""

MSL_REDUCTION_HEADER = """#include <metal_stdlib>
using namespace metal;

inline float mt_block_sum(
    float val,
    uint tid,
    uint simd_lane,
    uint simd_group,
    threadgroup float* shared_sums,
    uint num_simd_groups
) {
    float simd_total = simd_sum(val);

    if (simd_lane == 0) {
        shared_sums[simd_group] = simd_total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float block_total = 0.0f;
    if (simd_group == 0) {
        // shared_sums is sized for the hardware max (32 groups) but only the
        // first num_simd_groups entries are ever written for this dispatch --
        // reading past that is uninitialized threadgroup memory.
        float g_val = (tid < num_simd_groups) ? shared_sums[tid] : 0.0f;
        block_total = simd_sum(g_val);
    }

    if (tid == 0) {
        shared_sums[0] = block_total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    return shared_sums[0];
}
"""