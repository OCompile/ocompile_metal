"""
Which devices a tensor argument may live on (GitHub issue #58).

CPU tensors are borrowed in place and MPS tensors are bound as the Metal
buffers they already are (see generate_objc_harness). Anything else has no
buffer the harness can bind, so build_signature -- the one classification
point every @jit launch goes through -- rejects it by name.

Before MPS support, an MPS tensor's storage handle reached
newBufferWithBytesNoCopy as if it were a host address and took the process
down with SIGSEGV and no traceback.
"""
import pytest
import torch

from ocompile_metal.signature import build_signature


requires_mps = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="no MPS device available"
)


def test_cpu_tensor_builds_a_pointer_spec():
    (spec,) = build_signature(["x_ptr"], (torch.zeros(8),))
    assert spec.kind == "pointer"
    assert spec.dtype == torch.float32


@requires_mps
def test_mps_tensor_builds_a_pointer_spec():
    (spec,) = build_signature(["x_ptr"], (torch.zeros(8, device="mps"),))
    assert spec.kind == "pointer"
    assert spec.dtype == torch.float32


def test_unsupported_device_raises_naming_the_argument_and_device():
    # "meta" exists on every machine and has no storage to bind.
    with pytest.raises(ValueError, match=r"argument 'x_ptr' is on device 'meta.*CPU and MPS"):
        build_signature(["x_ptr"], (torch.zeros(8, device="meta"),))


@requires_mps
def test_zero_dim_mps_tensor_is_still_accepted_as_a_scalar():
    """A 0-dim tensor is read with .item() before any classification, so it
    never becomes a pointer and its device never matters."""
    (spec,) = build_signature(["alpha"], (torch.tensor(2.5, device="mps"),))
    assert spec.kind == "scalar_float"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
