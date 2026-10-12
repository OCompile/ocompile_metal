# runtime_msl.py

MSL_BASE_HEADER = """#include <metal_stdlib>
using namespace metal;
"""

MSL_REDUCTION_HEADER = """#include <metal_stdlib>
using namespace metal;

// Each reduction kind is a tiny op-struct: the SIMD-group intrinsic that
// reduces within one simdgroup, and the identity element used to pad
// simd_group==0's read past num_simd_groups (0.0 for sum, -INFINITY for
// max -- the one piece that actually differs per reduction kind).
struct mt_reduce_sum_op {
    static inline float simd_reduce(float v) { return simd_sum(v); }
    static inline float identity() { return 0.0f; }
};

struct mt_reduce_max_op {
    static inline float simd_reduce(float v) { return simd_max(v); }
    static inline float identity() { return -INFINITY; }
};

// Shared two-level (simdgroup -> threadgroup) reduction shape, parameterized
// by Op so it isn't duplicated per reduction kind.
template<typename Op>
inline float mt_block_reduce(
    float val,
    uint tid,
    uint simd_lane,
    uint simd_group,
    threadgroup float* shared_sums,
    uint num_simd_groups
) {
    float simd_total = Op::simd_reduce(val);

    if (simd_lane == 0) {
        shared_sums[simd_group] = simd_total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float block_total = Op::identity();
    if (simd_group == 0) {
        float g_val = (tid < num_simd_groups) ? shared_sums[tid] : Op::identity();
        block_total = Op::simd_reduce(g_val);
    }

    if (tid == 0) {
        shared_sums[0] = block_total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    return shared_sums[0];
}

inline float mt_block_sum(
    float val, uint tid, uint simd_lane, uint simd_group,
    threadgroup float* shared_sums, uint num_simd_groups
) {
    return mt_block_reduce<mt_reduce_sum_op>(val, tid, simd_lane, simd_group, shared_sums, num_simd_groups);
}

inline float mt_block_max(
    float val, uint tid, uint simd_lane, uint simd_group,
    threadgroup float* shared_sums, uint num_simd_groups
) {
    return mt_block_reduce<mt_reduce_max_op>(val, tid, simd_lane, simd_group, shared_sums, num_simd_groups);
}
"""
