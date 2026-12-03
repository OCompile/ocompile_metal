# runtime_msl.py

MSL_BASE_HEADER = """#include <metal_stdlib>
using namespace metal;
"""

MSL_REDUCTION_HEADER = """#include <metal_stdlib>
using namespace metal;

// Each reduction kind is a tiny op-struct: the SIMD-group intrinsic that
// reduces within one simdgroup, and the identity element used to pad
// simd_group==0's read past num_simd_groups (the one piece that actually
// differs per reduction kind). Both are templated on the ACCUMULATOR type,
// which is not always the value type -- see mt_block_reduce.
template<typename Acc>
struct mt_reduce_sum_op {
    static inline Acc simd_reduce(Acc v) { return simd_sum(v); }
    static inline Acc identity() { return Acc(0); }
};

template<typename Acc>
struct mt_reduce_max_op {
    static inline Acc simd_reduce(Acc v) { return simd_max(v); }
    // For a floating-point Acc this is -INFINITY. numeric_limits<Acc>::lowest()
    // alone would be -FLT_MAX, which is NOT equivalent: a kernel whose data
    // genuinely contains -INFINITY (softmax's masked fill value, for one) would
    // see its max come back as -FLT_MAX instead. An integer Acc has no infinity,
    // so lowest() is the only identity available there. has_infinity is a
    // compile-time constant, so this folds away per instantiation.
    static inline Acc identity() {
        return numeric_limits<Acc>::has_infinity
            ? -numeric_limits<Acc>::infinity()
            : numeric_limits<Acc>::lowest();
    }
};

// Shared two-level (simdgroup -> threadgroup) reduction shape, parameterized
// by Op so it isn't duplicated per reduction kind.
//
// T is the value type, Acc the type the reduction accumulates in, and they
// differ on purpose: a half sum accumulates in float and casts back on the way
// out, the same policy Triton applies, since accumulating a block of halves in
// half loses precision the caller never asked to lose. For every other
// supported type Acc == T, which makes an int32 reduction exact -- it used to
// round-trip through float32 and silently return the wrong integer past 2^24
// (GitHub issue #60). Acc is deduced from the threadgroup buffer the caller
// passes, so the caller's buffer type is what picks the accumulator.
//
// Note int64 and bool are NOT instantiable here: Metal's
// __is_valid_simdgroup_type rejects both, so simd_sum/simd_max don't exist for
// them. visit_ReduceOp raises before emitting a call rather than letting the
// template error surface as an unreadable Metal diagnostic.
template<typename T, typename Acc, typename Op>
inline T mt_block_reduce(
    T val,
    uint tid,
    uint simd_lane,
    uint simd_group,
    threadgroup Acc* shared_sums,
    uint num_simd_groups
) {
    Acc simd_total = Op::simd_reduce(Acc(val));

    if (simd_lane == 0) {
        shared_sums[simd_group] = simd_total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    Acc block_total = Op::identity();
    if (simd_group == 0) {
        Acc g_val = (tid < num_simd_groups) ? shared_sums[tid] : Op::identity();
        block_total = Op::simd_reduce(g_val);
    }

    if (tid == 0) {
        shared_sums[0] = block_total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    return T(shared_sums[0]);
}

template<typename T, typename Acc>
inline T mt_block_sum(
    T val, uint tid, uint simd_lane, uint simd_group,
    threadgroup Acc* shared_sums, uint num_simd_groups
) {
    return mt_block_reduce<T, Acc, mt_reduce_sum_op<Acc>>(val, tid, simd_lane, simd_group, shared_sums, num_simd_groups);
}

template<typename T, typename Acc>
inline T mt_block_max(
    T val, uint tid, uint simd_lane, uint simd_group,
    threadgroup Acc* shared_sums, uint num_simd_groups
) {
    return mt_block_reduce<T, Acc, mt_reduce_max_op<Acc>>(val, tid, simd_lane, simd_group, shared_sums, num_simd_groups);
}
"""
