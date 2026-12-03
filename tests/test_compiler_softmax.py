import torch
import ocompile_metal.language as ocml
from ocompile_metal.jit import jit

@jit
def softmax_kernel(output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE: ocml.constexpr,
                    num_stages: ocml.constexpr):
    row_start = ocml.program_id(0)
    row_step = ocml.num_programs(0)

    for row_idx in ocml.range(row_start, n_rows, row_step, num_stages=num_stages):
        #the entries are stored along a flat array, this retreives the starting pointer for the row along that array
        row_start_ptr = input_ptr + row_idx * input_row_stride
        col_offsets = ocml.arange(0, BLOCK_SIZE)
        input_ptrs = row_start_ptr + col_offsets
        # Load the row into SRAM, using a mask since BLOCK_SIZE may be > than n_cols
        mask = col_offsets < n_cols
        row = ocml.load(input_ptrs, mask=mask, other=-float('inf'))

        row_minus_max = row - ocml.max(row, axis=0)
        numerator = ocml.exp(row_minus_max)
        denominator = ocml.sum(numerator, axis=0)
        softmax_output = numerator / denominator

        output_row_start_ptr = output_ptr + row_idx * output_row_stride
        output_ptrs = output_row_start_ptr + col_offsets
        ocml.store(output_ptrs, softmax_output, mask=mask)


def test_softmax_kernel():
    n_rows, n_cols = 8, 100
    BLOCK_SIZE = 128

    x = torch.randn(n_rows, n_cols, dtype=torch.float32)
    out = torch.zeros(n_rows, n_cols, dtype=torch.float32)

    # Fewer programs than rows -- forces ocml.range's persistent loop (each
    # program handles multiple rows) rather than trivially one row/program,
    # exercising ocml.num_programs/ocml.range for real.
    num_programs = 4
    grid = (num_programs,)
    softmax_kernel[grid](
        out, x, x.stride(0), out.stride(0), n_rows, n_cols,
        BLOCK_SIZE=BLOCK_SIZE, num_stages=2,
    )

    expected = torch.softmax(x, dim=1)
    print("max abs diff:", (out - expected).abs().max().item())
    assert torch.allclose(out, expected, atol=1e-5), "softmax mismatch"


if __name__ == "__main__":
    test_softmax_kernel()
