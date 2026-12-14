// Metal 4 TensorOps köprüsü: mpp::matmul2d çekirdeğini çalıştırır.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <chrono>
#include <cstring>
#include <string>

#include "tensor_ops.hpp"

namespace m5qwen {

namespace {
std::string g_error;

id<MTLComputePipelineState> make_pipeline(id<MTLDevice> device, const char* metallib, NSError** error) {
  id<MTLLibrary> library = [device newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib]] error:error];
  if (library == nil) return nil;
  id<MTLFunction> function = [library newFunctionWithName:@"tensor_gemm"];
  if (function == nil) return nil;
  return [device newComputePipelineStateWithFunction:function error:error];
}
}  // namespace

const char* tensor_last_error() { return g_error.c_str(); }

bool run_tensor_gemm(const void* A, const void* B, float* C, uint32_t M, uint32_t N, uint32_t K,
                     const char* metallib) {
  @autoreleasepool {
    g_error.clear();
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device == nil) {
      g_error = "Metal cihazı yok";
      return false;
    }
    NSError* error = nil;
    id<MTLComputePipelineState> pipeline = make_pipeline(device, metallib, &error);
    if (pipeline == nil) {
      g_error = std::string("pipeline oluşturulamadı: ") + (error ? error.localizedDescription.UTF8String : "fonksiyon yok");
      return false;
    }
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLBuffer> bufA = [device newBufferWithBytes:A length:NSUInteger(M) * K * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufB = [device newBufferWithBytes:B length:NSUInteger(K) * N * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufC = [device newBufferWithLength:NSUInteger(M) * N * sizeof(float) options:MTLResourceStorageModeShared];
    std::memset(bufC.contents, 0, NSUInteger(M) * N * sizeof(float));

    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pipeline];
    [enc setBuffer:bufA offset:0 atIndex:0];
    [enc setBuffer:bufB offset:0 atIndex:1];
    [enc setBuffer:bufC offset:0 atIndex:2];
    [enc setBytes:&M length:sizeof(M) atIndex:3];
    [enc setBytes:&N length:sizeof(N) atIndex:4];
    [enc setBytes:&K length:sizeof(K) atIndex:5];
    const NSUInteger simdWidth = pipeline.threadExecutionWidth;
    [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, (M + 63) / 64, 1)
        threadsPerThreadgroup:MTLSizeMake(simdWidth * 4, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error != nil) {
      g_error = std::string("GPU hatası: ") + cb.error.localizedDescription.UTF8String;
      return false;
    }
    std::memcpy(C, bufC.contents, NSUInteger(M) * N * sizeof(float));
    return true;
  }
}

double benchmark_tensor_gemm(uint32_t M, uint32_t N, uint32_t K, int iters, const char* metallib) {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device == nil) return 0;
    NSError* error = nil;
    id<MTLComputePipelineState> pipeline = make_pipeline(device, metallib, &error);
    if (pipeline == nil) return 0;
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLBuffer> bufA = [device newBufferWithLength:NSUInteger(M) * K * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufB = [device newBufferWithLength:NSUInteger(K) * N * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufC = [device newBufferWithLength:NSUInteger(M) * N * sizeof(float) options:MTLResourceStorageModeShared];
    std::memset(bufA.contents, 0x11, NSUInteger(M) * K * 2);
    std::memset(bufB.contents, 0x11, NSUInteger(K) * N * 2);
    std::memset(bufC.contents, 0, NSUInteger(M) * N * sizeof(float));

    const NSUInteger simdWidth = pipeline.threadExecutionWidth;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; i++) {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pipeline];
      [enc setBuffer:bufA offset:0 atIndex:0];
      [enc setBuffer:bufB offset:0 atIndex:1];
      [enc setBuffer:bufC offset:0 atIndex:2];
      [enc setBytes:&M length:sizeof(M) atIndex:3];
      [enc setBytes:&N length:sizeof(N) atIndex:4];
      [enc setBytes:&K length:sizeof(K) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, (M + 63) / 64, 1)
          threadsPerThreadgroup:MTLSizeMake(simdWidth * 4, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    return 2.0 * double(M) * N * K * iters / sec;
  }
}

}  // namespace m5qwen
