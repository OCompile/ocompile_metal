import ast
import hashlib
from mini_triton.signature import ArgSpec
from torch.utils.cpp_extension import load_inline
from mini_triton.runtime_msl import MSL_BASE_HEADER, MSL_REDUCTION_HEADER


class MSLVisitor(ast.NodeVisitor):
    TRITON_DTYPE_MAP = {
        "float32": "float",
        "float16": "half",
        "int32": "int",
        "int64": "long",
        "int8": "char",
        "bool": "bool",
    }

    BINOP_MAP = {
        ast.Add: "+",
        ast.Sub: "-",
        ast.Mult: "*",
        ast.Div: "/",
        ast.Mod: "%",
        ast.BitAnd: "&",
        ast.BitOr: "|",
        ast.BitXor: "^",
        ast.LShift: "<<",
        ast.RShift: ">>",
    }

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
        self.arg_specs = arg_specs
        self.constexpr_values = constexpr_values
        self.uses_reduction = False
        self.symbol_table = {} #track variable metadeta (i.e. array v.s. scalar )
        self.kernel_args = self.get_kernel_args()

    def get_kernel_args(self):
        args = [f"{spec.msl_decl} {spec.name} [[buffer({spec.index})]]" for spec in self.arg_specs]
        args.append("uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]")
        args.append("uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]")
        if self.uses_reduction:
            args.append("uint simd_lane [[thread_index_in_simdgroup]]")
            args.append("uint simd_group [[simdgroup_index_in_threadgroup]]")
        return ",\n        ".join(args)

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
            op = self._map_binop(node.op)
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

    def _extract_arg(self, node: ast.Call, pos: int, kw_name: str, default=None):
        """Extracts an argument positionally or via keyword fallback."""
        if len(node.args) > pos:
            return node.args[pos]
        for kw in node.keywords:
            if kw.arg == kw_name:
                return kw.value
        return default

    def _map_binop(self, op: ast.operator) -> str:
        op_type = type(op)
        if op_type in self.BINOP_MAP:
            return self.BINOP_MAP[op_type]
        raise NotImplementedError(f"Unsupported binary operator: {op_type.__name__}")

    def _map_dtype_to_msl(self, dtype_node: ast.AST | None) -> str:
        if dtype_node is None:
            return "float"
        dtype_name = getattr(dtype_node, "attr", getattr(dtype_node, "id", "float32"))
        return self.TRITON_DTYPE_MAP.get(dtype_name, "float")

    def eval_call(self, node: ast.Call) -> str | dict:
            # Extracts 'sum' from tl.sum, standard.sum, or direct sum()
            func_name = getattr(node.func, "attr", getattr(node.func, "id", ""))

            if func_name == "program_id":
                axis_node = self._extract_arg(node, 0, "axis")
                axis = axis_node.value if isinstance(axis_node, ast.Constant) else 0
                axis_map = {0: "x", 1: "y", 2: "z"}
                return f"threadgroup_position_in_grid.{axis_map[axis]}"

            if func_name == "arange":
                return "thread_index_in_threadgroup"

            if func_name == "load":
                ptr_expr = self.eval_expr(node.args[0])
                return f"(*( {ptr_expr} ))"

            if func_name == "sum":
                axis_node = self._extract_arg(node, 1, "axis")
                # If axis is omitted OR explicitly set to 0/None for 1D threadgroup reduction
                axis_val = None
                if axis_node is not None and isinstance(axis_node, ast.Constant):
                    axis_val = axis_node.value

                    if axis_node is None or axis_val == 0:
                        self.uses_reduction = True
                        arg_expr = self.eval_expr(node.args[0])
                        block_size = self.constexpr_values.get("BLOCK_SIZE", self.constexpr_values.get("BLOCK_N", 1024))
                        num_simd_groups = (block_size + 31) // 32
                        return (
                            f"mt_block_sum({arg_expr}, thread_index_in_threadgroup, "
                            f"simd_lane, simd_group, shared_sums, {num_simd_groups})"
                        )
                    else:
                        raise NotImplementedError(
                            f"tl.sum(x, axis={axis_val}) for multi-dimensional tiles is not supported yet."
                        )

            if func_name == "zeros":
                # Extract shape (arg 0) and dtype (arg 1 or kwarg)
                shape_node = self._extract_arg(node, 0, "shape")
                dtype_node = self._extract_arg(node, 1, "dtype")

                if isinstance(shape_node, (ast.Tuple, ast.List)):
                   shape = [self.eval_expr(elt) for elt in shape_node.elts]  
                else:
                    shape = [self.eval_expr(shape_node)]

                msl_dtype = self._map_dtype_to_msl(dtype_node)
                return {"kind": "alloc", "dtype": msl_dtype, "shape": shape}

            raise NotImplementedError(f"Unhandled function call: {func_name}")

    def visit_Assign(self, node: ast.Assign):
        target = node.targets[0].id
        val = self.eval_expr(node.value)

        # Handle Array Allocations (e.g., tl.zeros)
        if isinstance(val, dict) and val.get("kind") == "alloc":
            shape_str = "".join([f"[{dim}]" for dim in val["shape"]])
            dtype = val["dtype"]
            self.symbol_table[target] = {"type": "array", "shape": val["shape"], "dtype": dtype}
            self.pre_lines.append(f"{dtype} {target}{shape_str} = {{0.0f}};")
            return

        if target == "mask":
            self.mask_expr = val
        elif target in self.constexpr_values:
            self.env[target] = val
        else:
            self.symbol_table[target] = {"type": "scalar"}
            self.pre_lines.append(f"auto {target} = {val};")

    def visit_AugAssign(self, node: ast.AugAssign):
        if isinstance(node.target, ast.Name):
            target_name = node.target.id
        else:
            target_name = self.eval_expr(node.target)

        op_str = self._map_binop(node.op)
        val_expr = self.eval_expr(node.value)

        symbol_info = self.symbol_table.get(target_name, {})
        if symbol_info.get("type") == "array":
            self.body_lines.append(f"{target_name}[0] {op_str}= {val_expr};")
        else:
            self.body_lines.append(f"{target_name} {op_str}= {val_expr};")

    def visit_Expr(self, node: ast.Expr):
        if not isinstance(node.value, ast.Call):
            return
        call = node.value
        func_name = getattr(call.func, "attr", getattr(call.func, "id", ""))
        if func_name in ("store", "tl.store"):
            ptr_expr = self.eval_expr(call.args[0])
            val_expr = self.eval_expr(call.args[1])
            self.body_lines.append(f"*( {ptr_expr} ) = {val_expr};")

    def visit_For(self, node: ast.For):
        # Parses range(start, stop, step) loops
        target_name = node.target.id
        call = node.iter
        
        start = self.eval_expr(call.args[0])
        stop = self.eval_expr(call.args[1])
        step = self.eval_expr(call.args[2])

        self.body_lines.append(f"for (uint32_t {target_name} = {start}; {target_name} < {stop}; {target_name} += {step}) {{")
        for stmt in node.body:
            self.visit(stmt)
        self.body_lines.append("}")

    def get_msl_body(self) -> str:
        lines = list(self.pre_lines)
        if self.mask_expr:
            guarded = "\n        ".join(self.body_lines)
            lines.append(f"if ({self.mask_expr}) {{\n        {guarded}\n    }}")
        else:
            lines.extend(self.body_lines)
        return "\n    ".join(lines)


def generate_msl(
    fn_def: ast.FunctionDef,
    arg_specs: list[ArgSpec],
    constexpr_values: dict[str, int | str | bool],
) -> str:
    visitor = MSLVisitor(arg_specs, constexpr_values)
    visitor.visit(fn_def)

    # Pick the string header based on whether tl.sum was encountered
    header = (
        MSL_REDUCTION_HEADER if visitor.uses_reduction else MSL_BASE_HEADER
    )
    shared_decl = (
        "    threadgroup float shared_sums[32];\n"
        if visitor.uses_reduction
        else ""
    )

    body = visitor.get_msl_body()

    # String concatenation produces the final full MSL C++ code string
    msl_code = f"""{header}

    kernel void {fn_def.name}(
        {visitor.get_kernel_args()}
    ) {{
    {shared_decl}{body}
    }}
    """
    return msl_code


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