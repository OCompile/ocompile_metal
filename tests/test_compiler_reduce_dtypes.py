"""
Reductions over non-float32 tiles, on real Metal hardware (GitHub issue #60).

Every reduction used to go through `mt_block_sum(float, ...)` with a
`threadgroup float shared_sums[32]` buffer, whatever the tile's dtype was.
An int32 sum therefore accumulated in float32 and converted back -- exact for
small values, and silently wrong once the true result exceeded 2^24, with no
error of any kind. `mt_block_reduce` is now templated on both the value type
and the accumulator type, and `visit_ReduceOp` picks the accumulator from
REDUCE_ACC_DTYPE.

test_compiler_reduce.py covers the float32 path; these cover the rest.
"""
import pytest
import torch

import ocompile_metal.language as tl
from ocompile_metal.jit import jit


BLOCK_SIZE = 64


@jit
def sum_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    tl.store(out_ptr + pid, tl.sum(x))


@jit
def max_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    tl.store(out_ptr + pid, tl.max(x))


def test_int32_sum_is_exact_past_float32_precision():
    """The regression that motivated #60: a float32 accumulator can't
    represent 2^24 + 1, so this returned 16777216 and reported success."""
    x = torch.zeros(BLOCK_SIZE, dtype=torch.int32)
    x[0] = 2**24      # largest integer float32 holds exactly
    x[1] = 1          # true sum = 2^24 + 1, not representable
    out = torch.zeros(1, dtype=torch.int32)

    sum_kernel[(1,)](x, out, BLOCK_SIZE, BLOCK_SIZE=BLOCK_SIZE)

    assert out.item() == int(x.sum()) == 2**24 + 1


def test_int32_max_over_all_negative_values():
    """An integer accumulator has no -INFINITY to use as a max identity, so
    it uses numeric_limits<int>::lowest() -- which must not win the max when
    every real value is negative."""
    x = torch.full((BLOCK_SIZE,), -5, dtype=torch.int32)
    x[7] = -2
    out = torch.zeros(1, dtype=torch.int32)

    max_kernel[(1,)](x, out, BLOCK_SIZE, BLOCK_SIZE=BLOCK_SIZE)

    assert out.item() == int(x.max()) == -2


def test_float16_sum_accumulates_in_float32():
    """A half tile accumulates in float and casts back on output, so the
    result matches a float32 reference rather than a half-accumulated one."""
    x = torch.full((BLOCK_SIZE,), 0.01, dtype=torch.float16)
    out = torch.zeros(1, dtype=torch.float16)

    sum_kernel[(1,)](x, out, BLOCK_SIZE, BLOCK_SIZE=BLOCK_SIZE)

    expected = x.to(torch.float32).sum().to(torch.float16)
    assert out.item() == expected.item()


@pytest.mark.parametrize("dtype", [torch.int64, torch.bool])
def test_unsupported_reduce_dtype_raises(dtype):
    """Metal's __is_valid_simdgroup_type rejects long and bool, so
    simd_sum/simd_max have no overload for them. Raise before emitting the
    call rather than letting it surface as a Metal template error -- and
    never fall back to reducing through float, which is what made #60 silent."""
    x = torch.ones(BLOCK_SIZE, dtype=dtype)
    out = torch.zeros(1, dtype=dtype)

    with pytest.raises(NotImplementedError, match="simdgroup reduction intrinsics"):
        sum_kernel[(1,)](x, out, BLOCK_SIZE, BLOCK_SIZE=BLOCK_SIZE)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
