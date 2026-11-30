import pytest

from ocompile_metal.compiler import infer_threads_per_threadgroup


def test_single_convention():
    assert infer_threads_per_threadgroup({"BLOCK_SIZE": 64}) == 64
    assert infer_threads_per_threadgroup({"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 16, "BLOCK_SIZE_K": 8}) == 512
    assert infer_threads_per_threadgroup({"BLOCK_N": 128}) == 128


def test_ambiguous_conventions_raise():
    with pytest.raises(NotImplementedError, match="more than one block-size convention"):
        infer_threads_per_threadgroup({"BLOCK_SIZE": 64, "BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 32})


def test_unrecognized_raises():
    with pytest.raises(NotImplementedError, match="doesn't recognize"):
        infer_threads_per_threadgroup({"TILE": 64})
