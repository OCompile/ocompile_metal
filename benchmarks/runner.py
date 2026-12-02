# benchmarks/runner.py
"""
Runs each BenchCase in benchmarks/cases.py: warms up and times the compiled
ocompile_metal kernel and its torch-MPS reference with matched methodology,
derives GB/s and TFLOPS from known bytes_moved/flops, and separately times
the one-time compilation pipeline (frontend/codegen/ext-compile/pipeline-
compile) as a diagnostic that's never blended into the execution comparison.

Run with: python -m benchmarks.runner
"""
import statistics
import time
from typing import Callable

import torch

from benchmarks.cases import BENCH_CASES, BenchCase
from ocompile_metal.compiler import IRBuilder, generate_objc_harness, compile_kernel, resolve_num_threads
from ocompile_metal.msl_lowering import generate_msl
from ocompile_metal.signature import build_signature, build_tile_signature, mark_writable_pointers

N_ITERS = 50
N_WARMUP = 5


def time_calls(fn: Callable[[], None], n_iters: int = N_ITERS, n_warmup: int = N_WARMUP) -> list[float]:
    for _ in range(n_warmup):
        fn()
    times = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        times.append(t1 - t0)
    return times


def time_compile_stages(case: BenchCase) -> dict:
    """
    Replicates MiniJITFunction.run()'s compile path (jit.py) stage by stage,
    calling the same public functions directly instead of going through
    jit.py, so each stage can be timed separately. This is a throwaway
    compile purely for diagnostics -- its compiled module/pipeline is never
    reused for the actual timed execution benchmark below.
    """
    kernel_fn = case.kernel
    inputs = case.make_inputs()
    runtime_values = inputs["args"]
    constexpr_values = inputs["kwargs"]
    runtime_names = kernel_fn.runtime_names
    constexpr_names = kernel_fn.constexpr_names

    t0 = time.perf_counter()
    num_threads = resolve_num_threads(constexpr_values, None)
    arg_specs = build_signature(runtime_names, runtime_values)
    initial_symbol_table = build_tile_signature(runtime_names, runtime_values, constexpr_names, constexpr_values)
    t1 = time.perf_counter()

    ir_nodes = IRBuilder(kernel_fn.fn, initial_symbol_table, num_threads).build()
    mark_writable_pointers(arg_specs, ir_nodes)
    t2 = time.perf_counter()

    msl_code = generate_msl(ir_nodes, arg_specs, num_threads, kernel_name=kernel_fn.fn.__name__)
    cpp_source = generate_objc_harness(msl_code, arg_specs, num_threads, kernel_name=kernel_fn.fn.__name__)
    t3 = time.perf_counter()

    compiled = compile_kernel(cpp_source, kernel_name=kernel_fn.fn.__name__)
    t4 = time.perf_counter()

    grid_dims = inputs["grid"](constexpr_values) if callable(inputs["grid"]) else inputs["grid"]
    if isinstance(grid_dims, int):
        grid_dims = (grid_dims, 1, 1)
    elif len(grid_dims) == 1:
        grid_dims = (grid_dims[0], 1, 1)
    elif len(grid_dims) == 2:
        grid_dims = (grid_dims[0], grid_dims[1], 1)

    launch_args = [val.item() if isinstance(val, torch.Tensor) and val.ndim == 0 else val for val in runtime_values]
    compiled.launch(*launch_args, int(grid_dims[0]), int(grid_dims[1]), int(grid_dims[2]))
    t5 = time.perf_counter()

    return {
        "frontend": t1 - t0,
        "ir_build": t2 - t1,
        "codegen": t3 - t2,
        "ext_compile": t4 - t3,
        "pipeline_compile": t5 - t4,
    }


def run_case(case: BenchCase) -> dict:
    compile_stages = time_compile_stages(case)

    # Fresh cache for the actual benchmarked run -- the diagnostic compile
    # above used its own throwaway module, and clearing here also guards
    # against kernels (e.g. vector_sum_kernel) that bake a runtime scalar
    # into the IR at build time, where the cache key wouldn't otherwise
    # change across sizes.
    case.kernel.kernel_cache.clear()
    inputs = case.make_inputs()

    mini_fn = lambda: case.kernel[inputs["grid"]](*inputs["args"], **inputs["kwargs"])
    mini_times = time_calls(mini_fn)
    mini_median = statistics.median(mini_times)

    ref_fn = case.torch_reference(inputs["ref_inputs"])

    def timed_ref():
        ref_fn()
        torch.mps.synchronize()

    ref_times = time_calls(timed_ref)
    ref_median = statistics.median(ref_times)

    return {
        "name": case.name,
        "size": case.size,
        "mini_ms": mini_median * 1000,
        "mini_gbps": case.bytes_moved / mini_median / 1e9,
        "mini_tflops": case.flops / mini_median / 1e12,
        "ref_ms": ref_median * 1000,
        "ref_gbps": case.bytes_moved / ref_median / 1e9,
        "speedup": ref_median / mini_median,
        "compile_stages": compile_stages,
    }


def print_execution_table(rows: list[dict]) -> None:
    header = f"{'kernel':<20}{'size':>10}{'mini ms':>12}{'mini GB/s':>12}{'mps ms':>12}{'mps GB/s':>12}{'speedup':>10}"
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['name']:<20}{r['size']:>10}{r['mini_ms']:>12.4f}{r['mini_gbps']:>12.2f}"
            f"{r['ref_ms']:>12.4f}{r['ref_gbps']:>12.2f}{r['speedup']:>10.2f}"
        )


def print_compile_table(rows: list[dict]) -> None:
    header = f"{'kernel':<20}{'size':>10}{'frontend':>10}{'ir_build':>10}{'codegen':>10}{'ext_compile':>12}{'pipeline':>10}"
    print(header)
    print("-" * len(header))
    for r in rows:
        s = r["compile_stages"]
        print(
            f"{r['name']:<20}{r['size']:>10}"
            f"{s['frontend']*1000:>10.3f}{s['ir_build']*1000:>10.3f}{s['codegen']*1000:>10.3f}"
            f"{s['ext_compile']*1000:>12.3f}{s['pipeline_compile']*1000:>10.3f}"
        )


def main():
    rows = [run_case(case) for case in BENCH_CASES]

    print("\n=== Execution (steady-state, ms/launch and derived GB/s) ===")
    print_execution_table(rows)

    print("\n=== Compilation latency (one-time, ms per stage) ===")
    print_compile_table(rows)


if __name__ == "__main__":
    main()
