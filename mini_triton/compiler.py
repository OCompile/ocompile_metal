import ast
import hashlib
from mini_triton.signature import ArgSpec, generate_msl_signature
from torch.utils.cpp_extension import load_inline


class MSLVisitor(ast.NodeVisitor):
    def __init__(self, arg_specs: list[ArgSpec], constexpr_values: dict):
        self.env = {}
        for k, v in constexpr_values.items():
            if isinstance(v, bool):
                self.env[k] = "true" if v else "false"
            else:
                self.env[k] = str(v)
        self.pre_lines = []
        self.body_lines = []
        self.mask_expr = None
        self.arg_names = {spec.name for spec in arg_specs}

    def visit_FunctionDef(self, node: ast.FunctionDef):
        for stmt in node.body:
            self.visit(stmt)

    def eval_expr(self, node) -> str:
        if isinstance(node, ast.Name):
            return self.env.get(node.id, node.id)

        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                return "true" if node.value else "false"
            elif isinstance(node.value, float):
                return f"{node.value}f"  # Force MSL float literal
            return str(node.value)

        if isinstance(node, ast.BinOp):
            lhs = self.eval_expr(node.left)
            rhs = self.eval_expr(node.right)
            op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}[type(node.op)]
            return f"({lhs} {op} {rhs})"

        if isinstance(node, ast.Compare):
            assert len(node.ops) == 1, "Only single comparisons supported"
            lhs = self.eval_expr(node.left)
            rhs = self.eval_expr(node.comparators[0])
            op = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "=="}[type(node.ops[0])]
            return f"({lhs} {op} {rhs})"

        if isinstance(node, ast.Call):
            return self.eval_call(node)

        raise NotImplementedError(f"Unhandled node type: {ast.dump(node)}")

    def _call_name(self, func_node) -> str:
        if isinstance(func_node, ast.Attribute):
            return f"{func_node.value.id}.{func_node.attr}"
        return func_node.id

    def eval_call(self, node: ast.Call) -> str:
        func_name = self._call_name(node.func)

        if func_name == "tl.program_id":
            # axis can arrive positionally (tl.program_id(0)) or as a
            # keyword (tl.program_id(axis=0)) -- node.args only covers the
            # first case, so fall back to node.keywords for the second.
            if node.args:
                axis_node = node.args[0]
            else:
                axis_node = next((kw.value for kw in node.keywords if kw.arg == "axis"), None)
            axis = axis_node.value if isinstance(axis_node, ast.Constant) else 0
            axis_map = {0: "x", 1: "y", 2: "z"}
            return f"threadgroup_position_in_grid.{axis_map[axis]}"

        if func_name == "tl.arange":
            return "thread_index_in_threadgroup"

        if func_name == "tl.load":
            ptr_expr = self.eval_expr(node.args[0])
            return f"(*( {ptr_expr} ))"

        raise NotImplementedError(f"Unhandled function call: {func_name}")

    def visit_Assign(self, node: ast.Assign):
        target = node.targets[0].id
        val = self.eval_expr(node.value)
        self.env[target] = val

        if target == "mask":
            self.mask_expr = val
        else:
            # Let MSL infer the type dynamically (handles floats, ints, bools, etc.)
            self.body_lines.append(f"auto {target} = {val};")

    def visit_AugAssign(self, node: ast.AugAssign):
        """Handles statements like `acc += tl.load(...)`"""
        target = node.target.id
        val = self.eval_expr(node.value)
        op_map = {ast.Add: "+=", ast.Sub: "-=", ast.Mult: "*=", ast.Div: "/="}
        op_str = op_map[type(node.op)]
        self.body_lines.append(f"{target} {op_str} {val};")
        self.env[target] = target

    def visit_For(self, node: ast.For):
        """Handles `for i in range(start, stop):` loops."""
        iter_target = node.target.id

        # Verify loop from: range(start, stop)
        assert isinstance(node.iter, ast.Call), "Loop iterator must be a call to range()"
        assert self._call_name(node.iter.func) in ("range", "tl.range"), "Only range() loops supported"

        args = node.iter.args
        if len(args) == 1:
            start_str = "0"
            stop_str = self.eval_expr(args[0])
            step_str = "1"
        elif len(args) == 2:
            start_str = self.eval_expr(args[0])
            stop_str = self.eval_expr(args[1])
            step_str = "1"
        elif len(args) == 3:
            start_str = self.eval_expr(args[0])
            stop_str = self.eval_expr(args[1])
            step_str = self.eval_expr(args[2])

        self.body_lines.append(f"for (int {iter_target} = {start_str}; {iter_target} < {stop_str}; {iter_target} += {step_str}) {{")
        
        # Save outer scope lines and emit inner loop body
        outer_body_lines = self.body_lines
        self.body_lines = []
        
        for stmt in node.body:
            self.visit(stmt)
            
        inner_lines = [f"    {line}" for line in self.body_lines]
        outer_body_lines.extend(inner_lines)
        outer_body_lines.append("}")
        
        self.body_lines = outer_body_lines

    def visit_Expr(self, node: ast.Expr):
        if not isinstance(node.value, ast.Call):
            return
        call = node.value
        func_name = self._call_name(call.func)
        if func_name == "tl.store":
            ptr_expr = self.eval_expr(call.args[0])
            val_expr = self.eval_expr(call.args[1])
            self.body_lines.append(f"*( {ptr_expr} ) = {val_expr};")

    def get_msl_body(self) -> str:
        lines = list(self.pre_lines)
        if self.mask_expr:
            guarded = "\n        ".join(self.body_lines)
            lines.append(f"if ({self.mask_expr}) {{\n        {guarded}\n    }}")
        else:
            lines.extend(self.body_lines)
        return "\n    ".join(lines)


# Pragmatic special case, not a general mechanism: recognize the specific
# shape `acc = 0; for i in range(a, b): acc += tl.load(ptr + i); tl.store(out, acc)`
# and emit a real parallel SIMD-group reduction instead of walking it through
# the generic per-statement codegen, which would produce a single-thread
# sequential sum (or worse: every dispatched thread redundantly repeating it).
# A real `tl.sum()` primitive belongs here eventually -- this hand-matches
# the one shape that exists today so `vector_sum_kernel` stops wasting the
# GPU, without blocking on designing that generalization first.
REDUCTION_THREADS_PER_THREADGROUP = 64
REDUCTION_SIMD_GROUPS = REDUCTION_THREADS_PER_THREADGROUP // 32


def _match_scalar_reduction(fn_def: ast.FunctionDef) -> dict | None:
    body = fn_def.body
    if len(body) != 3:
        return None
    init, loop, store = body

    # 1. `acc = 0` (or `0.0`)
    if not (isinstance(init, ast.Assign) and len(init.targets) == 1
            and isinstance(init.targets[0], ast.Name)):
        return None
    acc_name = init.targets[0].id
    if not (isinstance(init.value, ast.Constant) and init.value.value in (0, 0.0)):
        return None

    # 2. `for i in range(a, b): acc += tl.load(ptr + i)`
    if not (isinstance(loop, ast.For) and isinstance(loop.target, ast.Name)
            and len(loop.body) == 1):
        return None
    loop_var = loop.target.id
    aug = loop.body[0]
    if not (isinstance(aug, ast.AugAssign) and isinstance(aug.op, ast.Add)
            and isinstance(aug.target, ast.Name) and aug.target.id == acc_name
            and isinstance(aug.value, ast.Call)):
        return None
    call_func = aug.value.func
    if not (isinstance(call_func, ast.Attribute) and call_func.attr == "load"):
        return None
    ptr_arg = aug.value.args[0] if aug.value.args else None
    if not (isinstance(ptr_arg, ast.BinOp) and isinstance(ptr_arg.op, ast.Add)
            and isinstance(ptr_arg.left, ast.Name) and isinstance(ptr_arg.right, ast.Name)
            and ptr_arg.right.id == loop_var):
        return None
    ptr_name = ptr_arg.left.id

    if len(loop.iter.args) != 2 or not isinstance(loop.iter.args[1], ast.Name):
        return None
    bound_name = loop.iter.args[1].id

    # 3. `tl.store(out_ptr, acc)`
    if not (isinstance(store, ast.Expr) and isinstance(store.value, ast.Call)):
        return None
    store_func = store.value.func
    if not (isinstance(store_func, ast.Attribute) and store_func.attr == "store"):
        return None
    store_args = store.value.args
    if not (len(store_args) == 2 and isinstance(store_args[0], ast.Name)
            and isinstance(store_args[1], ast.Name) and store_args[1].id == acc_name):
        return None

    return {"ptr_name": ptr_name, "out_name": store_args[0].id, "bound_name": bound_name}


def _generate_reduction_msl(match: dict, kernel_name: str, arg_specs: list[ArgSpec]) -> str:
    buf_params = ",\n".join(
        f"    {spec.msl_decl} {spec.name} [[buffer({spec.index})]]" for spec in arg_specs
    )
    return f"""#include <metal_stdlib>
using namespace metal;

kernel void {kernel_name}(
{buf_params},
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {{
    float thread_sum = 0.0f;
    for (int i = tid; i < {match['bound_name']}; i += {REDUCTION_THREADS_PER_THREADGROUP}) {{
        thread_sum += {match['ptr_name']}[i];
    }}

    float simd_total = simd_sum(thread_sum);

    threadgroup float shared_sums[{REDUCTION_SIMD_GROUPS}];
    if (simd_lane == 0) {{
        shared_sums[simd_group] = simd_total;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {{
        float final_sum = 0.0f;
        for (uint g = 0; g < {REDUCTION_SIMD_GROUPS}; ++g) {{
            final_sum += shared_sums[g];
        }}
        *{match['out_name']} = final_sum;
    }}
}}
"""


def generate_msl(
    tree: ast.Module,
    arg_specs: list[ArgSpec],
    constexpr_values: dict[str, int | str | bool],
    kernel_name: str = "vector_add_kernel",
) -> tuple[str, dict | None]:
    """Returns (msl_code, dispatch_override). dispatch_override is None unless
    a special-cased pattern (currently just the scalar reduction above) needs
    a specific launch configuration different from the normal BLOCK_SIZE-driven
    default -- see generate_objc_harness / jit.py's run()."""
    fn_def = tree.body[0]
    assert isinstance(fn_def, ast.FunctionDef), "Expected a FunctionDef node at top level"

    reduction_match = _match_scalar_reduction(fn_def)
    if reduction_match is not None:
        msl_code = _generate_reduction_msl(reduction_match, kernel_name, arg_specs)
        return msl_code, {"BLOCK_SIZE": REDUCTION_THREADS_PER_THREADGROUP}

    visitor = MSLVisitor(arg_specs, constexpr_values)
    visitor.visit(fn_def)
    body_lines = visitor.get_msl_body()

    signature = generate_msl_signature(arg_specs)

    # Automatically generate #define macros for every constexpr parameter
    defines = []
    for k, v in constexpr_values.items():
        val_str = "true" if v is True else "false" if v is False else str(v)
        defines.append(f"#define {k} {val_str}")
    defines_str = "\n".join(defines)

    msl_code = f"""#include <metal_stdlib>
using namespace metal;

{defines_str}

kernel void {kernel_name}(
{signature}
) {{
    {body_lines}
}}
"""
    return msl_code, None


def generate_objc_harness(
    msl_code: str,
    arg_specs: list[ArgSpec],
    constexpr_values: dict[str, int | str | bool],
    kernel_name: str = "vector_add_kernel",
) -> str:
    cpp_signature_args = []
    binding_statements = []
    block_size = constexpr_values.get("BLOCK_SIZE", 1024)

    for spec in arg_specs:
        if spec.kind == "pointer":
            cpp_signature_args.append(f"torch::Tensor {spec.name}")
            binding_statements.append(f"""
        auto {spec.name}_contig = {spec.name}.contiguous();
        id<MTLBuffer> buf_{spec.name} = [device newBufferWithBytesNoCopy:{spec.name}_contig.data_ptr()
                                                                 length:{spec.name}_contig.nbytes()
                                                                options:MTLResourceStorageModeShared
                                                            deallocator:nil];
        [encoder setBuffer:buf_{spec.name} offset:0 atIndex:{spec.index}];""")
        elif spec.kind == "scalar_bool":
            cpp_signature_args.append(f"bool {spec.name}")
            binding_statements.append(f"        [encoder setBytes:&{spec.name} length:sizeof(bool) atIndex:{spec.index}];")
        elif spec.kind == "scalar_int":
            cpp_signature_args.append(f"int {spec.name}")
            binding_statements.append(f"        [encoder setBytes:&{spec.name} length:sizeof(int) atIndex:{spec.index}];")
        elif spec.kind == "scalar_float":
            cpp_signature_args.append(f"float {spec.name}")
            binding_statements.append(f"        [encoder setBytes:&{spec.name} length:sizeof(float) atIndex:{spec.index}];")

    cpp_signature_args.extend(["int grid_x", "int grid_y", "int grid_z"])

    return f"""#include <torch/extension.h>
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <iostream>

static NSString *shaderSource = [NSString stringWithUTF8String:R"MSL(
{msl_code}
)MSL"];

void launch({", ".join(cpp_signature_args)}) {{
    @autoreleasepool {{
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        NSError *error = nil;
        
        id<MTLLibrary> library = [device newLibraryWithSource:shaderSource options:nil error:&error];
        if (!library) {{
            std::cerr << "METAL COMPILATION FAILED:\\n" << [[error localizedDescription] UTF8String] << "\\n";
            return;
        }}
        
        id<MTLFunction> function = [library newFunctionWithName:@"{kernel_name}"];
        id<MTLComputePipelineState> pipelineState = [device newComputePipelineStateWithFunction:function error:&error];

        id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
        [encoder setComputePipelineState:pipelineState];

{"\n".join(binding_statements)}

        [encoder dispatchThreadgroups:MTLSizeMake(grid_x, grid_y, grid_z)
                threadsPerThreadgroup:MTLSizeMake({block_size}, 1, 1)];
        [encoder endEncoding];
        [commandBuffer commit];
        [commandBuffer waitUntilCompleted];
    }}
}}
"""
# NB: no PYBIND11_MODULE block here on purpose -- compile_kernel() passes
# functions=["launch"] to load_inline, which generates its own pybind11
# binding wrapper automatically. Writing one here too caused clang to see
# PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) defined twice.


def compile_kernel(
    cpp_source: str,
    kernel_name: str = "vector_add_kernel",
    verbose: bool = False,
):
    """
    JIT-compiles an Objective-C++ Metal harness using PyTorch's cpp_extension loader.
    """
    src_hash = hashlib.md5(cpp_source.encode("utf-8")).hexdigest()[:8]
    module_name = f"metal_{kernel_name}_{src_hash}"

    extra_cflags = [
        "-O3",
        "-std=c++17",
        "-fobjc-arc",
        "-x", "objective-c++",
    ]

    extra_ldflags = [
        "-framework",
        "Metal",
        "-framework",
        "Foundation",
    ]

    module = load_inline(
        name=module_name,
        cpp_sources=[cpp_source],
        functions=["launch"],
        extra_cflags=extra_cflags,
        extra_ldflags=extra_ldflags,
        with_cuda=False,
        verbose=verbose,
    )

    return module