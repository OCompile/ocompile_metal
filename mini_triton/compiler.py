import os
import hashlib
from torch.utils.cpp_extension import load_inline

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
METAL_SHADER_PATH = os.path.join(CURRENT_DIR, "src", "vector_add.metal")

with open(METAL_SHADER_PATH, "r") as f:
    METAL_SHADER_CODE = f.read()

RAW_METAL_SHADER = METAL_SHADER_CODE

# We handle the f-string formatting safely by ensuring Objective-C square brackets 
# and C++ string escape symbols don't get eaten or misparsed by Python.
CPP_HARNESS = f"""
#include <torch/extension.h>
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <iostream>
#include <cstring>

static NSString *shaderSource = [NSString stringWithUTF8String:R"MSL(
{RAW_METAL_SHADER}
)MSL"];

void launch(torch::Tensor x, torch::Tensor y, torch::Tensor out, int n_elements) {{
    @autoreleasepool {{
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {{
            std::cerr << "CRITICAL ERROR: Could not create default Metal Device.\\n" << std::flush;
            return;
        }}
        
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue) {{
            std::cerr << "CRITICAL ERROR: Could not create Metal Command Queue.\\n" << std::flush;
            return;
        }}
        
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:shaderSource options:nil error:&error];
        if (!library) {{
            std::cerr << "METAL COMPILATION FAILED! MSL Syntax error:\\n" 
                      << [[error localizedDescription] UTF8String] << "\\n" << std::flush;
            return;
        }}
        
        id<MTLFunction> function = [library newFunctionWithName:@"vector_add_kernel"];
        if (!function) {{
            std::cerr << "CRITICAL ERROR: Kernel function 'vector_add_kernel' not found in library!\\n" << std::flush;
            return;
        }}
        
        id<MTLComputePipelineState> pipelineState = [device newComputePipelineStateWithFunction:function error:&error];
        if (!pipelineState) {{
            std::cerr << "CRITICAL ERROR: Failed to create Pipeline State: " 
                      << [[error localizedDescription] UTF8String] << "\\n" << std::flush;
            return;
        }}
        
        id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
        if (!encoder) {{
            std::cerr << "CRITICAL ERROR: Failed to create Compute Command Encoder.\\n" << std::flush;
            return;
        }}
        
        [encoder setComputePipelineState:pipelineState];
        
        auto x_contig = x.contiguous();
        auto y_contig = y.contiguous();
        auto out_contig = out.contiguous();

        size_t buffer_size = x_contig.numel() * sizeof(float);

        // setBytes: is only valid for small (<=4KB) constant data, so the
        // actual tensor payloads need real MTLBuffers, not inline bytes.
        id<MTLBuffer> bufX = [device newBufferWithBytes:x_contig.data_ptr<float>()
                                                  length:buffer_size
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufY = [device newBufferWithBytes:y_contig.data_ptr<float>()
                                                  length:buffer_size
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufOut = [device newBufferWithLength:buffer_size
                                                    options:MTLResourceStorageModeShared];

        [encoder setBuffer:bufX offset:0 atIndex:0];
        [encoder setBuffer:bufY offset:0 atIndex:1];
        [encoder setBuffer:bufOut offset:0 atIndex:2];
        [encoder setBytes:&n_elements length:sizeof(int) atIndex:3];
        
        int block_size = 1024;
        int num_blocks = (n_elements + block_size - 1) / block_size;
        
        [encoder dispatchThreadgroups:MTLSizeMake(num_blocks, 1, 1) 
                threadsPerThreadgroup:MTLSizeMake(block_size, 1, 1)];
        [encoder endEncoding];
        [commandBuffer commit];
        [commandBuffer waitUntilCompleted];

        memcpy(out_contig.data_ptr<float>(), [bufOut contents], buffer_size);

        if (!out.is_contiguous()) {{
            out.copy_(out_contig);
        }}
        
        std::cout << "Metal kernel execution completed successfully.\\n" << std::flush;
    }}
}}
"""

def compile_kernel(cache_key: str):
    hash_id = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:16]
    compiled_extension = load_inline(
        name=f"inline_metal_{hash_id}",
        cpp_sources=[CPP_HARNESS],
        functions=["launch"],
        extra_cflags=["-x objective-c++", "-framework Metal -framework Foundation"] # ◄── Updated here!
    )

    return hash_id, compiled_extension