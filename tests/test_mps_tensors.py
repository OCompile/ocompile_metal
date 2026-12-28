"""
MPS tensors as kernel arguments.

An MPS tensor already is a Metal buffer, so the harness binds it directly
instead of borrowing host memory. PyTorch's MPS ops run on their own command
queue, separate from the harness's, so the harness synchronizes the MPS
stream before encoding. The ordering tests below are the evidence that this
holds in both directions: a torch op enqueued just before a launch must be
finished when the kernel reads, and a torch op enqueued just after must see
the kernel's writes.
"""
import pytest
import torch

import ocompile_metal.language as ocml
from ocompile_metal.jit import jit

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="no MPS device available"
)


@jit
def scale_kernel(x_ptr, out_ptr, scale, n_elements, BLOCK_SIZE: ocml.constexpr):
    pid = ocml.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + ocml.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = ocml.load(x_ptr + offsets, mask=mask)
    ocml.store(out_ptr + offsets, x * scale, mask=mask)


N = 100_000


def _launch(x, out, scale=2.0, n=N):
    grid = lambda meta: ((n + meta["BLOCK_SIZE"] - 1) // meta["BLOCK_SIZE"],)
    scale_kernel[grid](x, out, scale, n, BLOCK_SIZE=1024)


def test_mps_input_and_output_match_torch():
    x = torch.randn(N, device="mps")
    out = torch.zeros(N, device="mps")
    _launch(x, out)
    assert torch.allclose(out.cpu(), (x * 2.0).cpu(), atol=1e-5)


def test_kernel_reads_result_of_a_torch_op_enqueued_just_before():
    """No manual synchronize: without the harness's own, the kernel could
    read `y` before the multiply has written it."""
    x = torch.randn(N, device="mps")
    for _ in range(20):  # make the pending torch work long enough to matter
        x = x * 1.0001
    y = x * 3.0
    out = torch.zeros(N, device="mps")
    _launch(y, out)
    assert torch.allclose(out.cpu(), (y * 2.0).cpu(), atol=1e-4)


def test_torch_op_enqueued_just_after_sees_the_kernel_result():
    x = torch.randn(N, device="mps")
    out = torch.zeros(N, device="mps")
    _launch(x, out)
    after = out + 1.0  # no manual synchronize between the two
    assert torch.allclose(after.cpu(), (x * 2.0 + 1.0).cpu(), atol=1e-5)


def test_offset_view_of_an_mps_tensor_is_bound_at_its_storage_offset():
    n = 5_000
    x_full = torch.randn(n + 7, device="mps")
    out_full = torch.zeros(n + 7, device="mps")
    x, out = x_full[7:], out_full[7:]  # contiguous, but storage_offset != 0
    _launch(x, out, n=n)
    assert torch.allclose(out.cpu(), (x * 2.0).cpu(), atol=1e-5)
    assert torch.count_nonzero(out_full[:7]) == 0  # nothing before the view was touched


def test_noncontiguous_mps_input_is_read_correctly():
    x = torch.randn(2 * N, device="mps")[::2]
    assert not x.is_contiguous()
    out = torch.zeros(N, device="mps")
    _launch(x, out)
    assert torch.allclose(out.cpu(), (x * 2.0).cpu(), atol=1e-5)


def test_noncontiguous_mps_output_is_rejected():
    x = torch.randn(N, device="mps")
    out = torch.zeros(2 * N, device="mps")[::2]
    with pytest.raises(ValueError, match="not contiguous"):
        _launch(x, out)


def test_mixed_cpu_input_and_mps_output():
    x = torch.randn(N)
    out = torch.zeros(N, device="mps")
    _launch(x, out)
    assert torch.allclose(out.cpu(), x * 2.0, atol=1e-5)


def test_cpu_launch_is_unchanged():
    x = torch.randn(N)
    out = torch.zeros(N)
    _launch(x, out)
    assert torch.allclose(out, x * 2.0, atol=1e-5)
