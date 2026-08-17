import ast
import hashlib
from mini_triton.signature import ArgSpec, DTYPE_MAP
from torch.utils.cpp_extension import load_inline


BLOCK_SIZE = 1024

class MSLVisitor(ast.NodeVisitor):
    '''
    Walks a kernel written in python and emits an MSL kernel body
    '''
    def __init__(self, arg_specs: list[ArgSpec]):
        self.env = {}
        self.pre_lines = []
        self.body_lines = []
        self.mask_expr = None
        self.arg_names = {spec.name for spec in arg_specs}

    def visit_FunctionDef(self, node: ast.FunctionDef):
        self.args = [a.arg for a in node.args.args]
        for stmt in node.body:
            self.visit(stmt)

    #Get Variables and Names
    def eval_expr(self, node) -> str:
        if isinstance(node, ast.Name):
            if node.id in self.env:
                return self.env[node.id]
            if node.id in self.args:
                return node.id

        if isinstance(node, ast.BinOp):
            lhs = self.eval_expr(node.left)
            rhs = self.eval_expr(node.right)
            op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}[type(node.op)]
            return f"({lhs} {op} {rhs})"

        if isinstance(node, ast.Compare):
            assert len(node.ops) == 1, "only single comparisons supported"
            lhs = self.eval_expr(node.left)
            rhs = self.eval_expr(node.comparators[0])
            op = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}[type(node.ops[0])]
            return f"({lhs} {op} {rhs})"

        if isinstance(node, ast.Call):
            return self.eval_call(node)

        raise NotImplementedError(f"unhandled expr node: {ast.dump(node)}") 
    
    def _call_name(self, func_node) -> str:
        # turns tl.program_id -> "tl.program_id"
        if isinstance(func_node, ast.Attribute):
            return f"{func_node.value.id}.{func_node.attr}"
        return func_node.id

    def _to_index_expr(self, ptr_plus_offset: str) -> str:
        # "(x_ptr + offsets)" -> "x_ptr[offsets]"
        inner = ptr_plus_offset
        if inner.startswith("(") and inner.endswith(")"):
            inner = inner[1:-1]
        ptr, offset = [s.strip() for s in inner.split("+", 1)]
        return f"{ptr}[{offset}]"

    #Get Operators
    def eval_call(self, node: ast.Call) -> str:
        func_name = self._call_name(node.func)

        if func_name == "tl.program_id":
            axis = 0
            if node.args and isinstance(node.args[0], ast.Constant):
                axis = node.args[0].value
            #Protect against key-word arguments
            elif node.keywords:
                for kw in node.keywords:
                    if kw.arg == "axis" and isinstance(kw.value, ast.Constant):
                        axis = kw.value.value
            axis_map = {0: "x", 1: "y", 2: "z"}
            return f"threadgroup_position_in_grid.{axis_map[axis]}"
    
        if func_name == "tl.arange":
            # tl.arange(0, BLOCK_SIZE) -> the per-thread lane index
            return "thread_index_in_threadgroup"

        if func_name == "tl.load":
            ptr_expr = self.eval_expr(node.args[0])  
            return self._to_index_expr(ptr_expr)

        raise NotImplementedError(f"unhandled call: {func_name}")

    #Statement Handling
    def visit_Assign(self, node: ast.Assign):
        target = node.targets[0].id
        val = self.eval_expr(node.value)
        self.env[target] = val

        if target == "mask":
            self.mask_expr = val
        else:
            self.pre_lines.append(f"uint {target} = {val};")

    def visit_Expr(self, node: ast.Expr):
        # top-level call, e.g. tl.store(out_ptr + offsets, x + y, mask=mask)
        call = node.value
        func_name = self._call_name(call.func)
        if func_name == "tl.store":
            ptr_expr = self.eval_expr(call.args[0])
            index_expr = self._to_index_expr(ptr_expr)
            value_expr = self.eval_expr(call.args[1])
            self.body_lines.append(f"{index_expr} = {value_expr};")
        else:
            raise NotImplementedError(f"unhandled top-level call: {func_name}")

    #Get Metal Shading Language
    def get_msl_body(self) -> str:
        lines = list(self.pre_lines)
        if self.mask_expr:
            guarded = "\n        ".join(self.body_lines)
            lines.append(f"if ({self.mask_expr}) {{\n        {guarded}\n    }}")
        else:
            lines.extend(self.body_lines)
        return "\n    ".join(lines)
       
MSL_KERNEL_TEMPLATE = """
#include <metal_stdlib>
using namespace metal;
#define BLOCK_SIZE {block_size}
kernel void {kernel_name}(
    device const float* x_ptr     [[buffer(0)]],
    device const float* y_ptr     [[buffer(1)]],
    device float* out_ptr         [[buffer(2)]],
    device const int& n_elements  [[buffer(3)]],
    uint3 threadgroup_position_in_grid  [[threadgroup_position_in_grid]],
    uint thread_index_in_threadgroup    [[thread_index_in_threadgroup]]
) {{
    {body}
}}
"""
MSL_TYPE = {
    "pointer": "device float*",
    "scalar_int": "device const int&",
    "scalar_float": "device const float&",
}

def generate_msl_signature(specs: list[ArgSpec]) -> str:
    lines = []
    for spec in specs:
        if spec.kind == "pointer":
            msl_type = "device float*" if spec.is_output else "device const float*"
        else:
            msl_type = MSL_TYPE[spec.kind]
        lines.append(f"    {msl_type} {spec.name} [[buffer({spec.index})]],")
    lines.append("    uint3 threadgroup_position_in_grid  [[threadgroup_position_in_grid]],")
    lines.append("    uint thread_index_in_threadgroup    [[thread_index_in_threadgroup]]")
    return "\n".join(lines)

def generate_msl(tree: ast.Module, kernel_name: str = "vector_add_kernel") -> str:
    fn_def = tree.body[0]
    assert isinstance(fn_def, ast.FunctionDef)

    visitor = MSLVisitor()
    visitor.visit(fn_def)
    body = visitor.get_msl_body()

    return f"""
    #include <metal_stdlib>
    using namespace metal;
    #define BLOCK_SIZE {BLOCK_SIZE}
    kernel void {kernel_name}(
    {signature}
    ) {{
        {body}
    }}
    """

CPP_HARNESS_TEMPLATE = """
#include <torch/extension.h>
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <iostream>
#include <cstring>

static NSString *shaderSource = [NSString stringWithUTF8String:R"MSL(
{msl_source}
)MSL"];

void launch(torch::Tensor x, torch::Tensor y, torch::Tensor out, int n_elements) {{
    @autoreleasepool {{
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:shaderSource options:nil error:&error];
        if (!library) {{
            std::cerr << "METAL COMPILATION FAILED:\\n" << [[error localizedDescription] UTF8String] << "\\n" << std::flush;
            return;
        }}
        id<MTLFunction> function = [library newFunctionWithName:@"vector_add_kernel"];
        id<MTLComputePipelineState> pipelineState = [device newComputePipelineStateWithFunction:function error:&error];

        id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
        [encoder setComputePipelineState:pipelineState];

        auto x_contig = x.contiguous();
        auto y_contig = y.contiguous();
        auto out_contig = out.contiguous();
        size_t buffer_size = x_contig.numel() * sizeof(float);

        id<MTLBuffer> bufX = [device newBufferWithBytes:x_contig.data_ptr<float>() length:buffer_size options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufY = [device newBufferWithBytes:y_contig.data_ptr<float>() length:buffer_size options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufOut = [device newBufferWithLength:buffer_size options:MTLResourceStorageModeShared];

        [encoder setBuffer:bufX offset:0 atIndex:0];
        [encoder setBuffer:bufY offset:0 atIndex:1];
        [encoder setBuffer:bufOut offset:0 atIndex:2];
        [encoder setBytes:&n_elements length:sizeof(int) atIndex:3];

        int block_size = {block_size};
        int num_blocks = (n_elements + block_size - 1) / block_size;
        [encoder dispatchThreadgroups:MTLSizeMake(num_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(block_size, 1, 1)];
        [encoder endEncoding];
        [commandBuffer commit];
        [commandBuffer waitUntilCompleted];

        memcpy(out_contig.data_ptr<float>(), [bufOut contents], buffer_size);
        if (!out.is_contiguous()) {{ out.copy_(out_contig); }}
    }}
}}
"""

def compile_kernel(cache_key: str, tree: ast.Module):
    hash_id = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:16]
    msl_source = generate_msl(tree)
    print("=== GENERATED MSL ===")
    print(msl_source)
    print("======================")

    full_cpp = CPP_HARNESS_TEMPLATE.format(msl_source=msl_source, block_size=BLOCK_SIZE)
    compiled_extension = load_inline(
        name=f"inline_metal_{hash_id}",
        cpp_sources=[full_cpp],
        functions=["launch"],
        extra_cflags=["-x objective-c++", "-framework Metal -framework Foundation"],
    )
    return hash_id, compiled_extension