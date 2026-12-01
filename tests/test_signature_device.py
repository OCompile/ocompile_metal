"""
Tensor arguments must live in host memory (GitHub issue #58).

generate_objc_harness borrows the tensor's own allocation --
newBufferWithBytesNoCopy on `data_ptr()` -- instead of allocating a device
buffer and copying into it. That call adopts a CPU virtual address, so an
MPS tensor's pointer used to reach Objective-C and take the process down
with SIGSEGV and no traceback. build_signature is the one classification
point both jit.py and jit_old.py go through, so the check lives there.
"""
import pytest
import torch

from ocompile_metal.signature import build_signature


requires_mps = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="no MPS device to build a non-host tensor on"
)


def test_cpu_tensor_builds_a_pointer_spec():
    (spec,) = build_signature(["x_ptr"], (torch.zeros(8),))
    assert spec.kind == "pointer"
    assert spec.dtype == torch.float32


@requires_mps
def test_non_host_tensor_raises_naming_the_argument_and_device():
    with pytest.raises(ValueError, match=r"argument 'x_ptr' is on device 'mps.*\.cpu\(\)"):
        build_signature(["x_ptr"], (torch.zeros(8, device="mps"),))


@requires_mps
def test_zero_dim_non_host_tensor_is_still_accepted_as_a_scalar():
    """A 0-dim tensor is read with .item() before any classification, so it
    never becomes a pointer and its device never matters."""
    (spec,) = build_signature(["alpha"], (torch.tensor(2.5, device="mps"),))
    assert spec.kind == "scalar_float"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
