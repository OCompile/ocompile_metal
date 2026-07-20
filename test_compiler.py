import torch
from mini_triton.jit import jit

@jit
def vector_add(x_ptr, y_ptr, out_ptr, n_elements):
    """
    This Python docstring / function signature represents our JIT goal.
    For this step of the sandbox, our compiler.py will feed our written
    vector_add.metal file directly to the GPU driver!
    """
    pass

def main():
    print('test starting')
    N = 50_000

    #CPU allocation
    cpu_x = torch.randn(N, dtype=torch.float32)
    cpu_y = torch.randn(N, dtype=torch.float32)
    cpu_out = torch.zeros(N, dtype=torch.float32)

    print(f"Generated two random tensors of size {N:,} elements.")

    #Invoke our custom syntax launcher: my_kernel[grid](*args)
    grid = (1,)
    print(f"Invoking MiniJIT launcher with grid configuration: {grid}...")
    vector_add[grid](cpu_x, cpu_y, cpu_out, N)

    #Ground truth
    expected_out = cpu_x + cpu_y

    # 5. Assert absolute functional correctness!
    print("Verifying GPU mathematical accuracy against PyTorch...")
    if torch.allclose(cpu_out, expected_out, atol=1e-5):
        print(f"   Sample indices check out:")
        print(f"   Input X[0]: {cpu_x[0].item():.4f} + Input Y[0]: {cpu_y[0].item():.4f}")
        print(f"   GPU Result: {cpu_out[0].item():.4f} | PyTorch Expected: {expected_out[0].item():.4f}")
    else:
        print("Numerical mismatch encountered between GPU and PyTorch.")

if __name__ == "__main__":
    main()



