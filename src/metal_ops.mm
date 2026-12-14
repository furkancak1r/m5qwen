// Metal köprüsü: cihaz, kütüphane, pipeline ve tamponlar (yalnız resmi Metal API'si).
// ARC ile uyum için Objective-C nesneleri void* olarak tutulur, sahiplik elde tutulur.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstring>
#include <string>

#include "metal_ops.hpp"

namespace m5qwen {

namespace {
std::string g_error;
}

const char* metal_last_error() { return g_error.c_str(); }

struct MatvecQ4K {
  void* device = nullptr;
  void* pipeline = nullptr;
  void* queue = nullptr;
  void* bufW = nullptr;
  void* bufX = nullptr;
  void* bufOut = nullptr;
  uint32_t n_rows = 0;
  uint32_t n_cols = 0;
};

MatvecQ4K* matvec_q4k_create(const void* W, const float* x, uint32_t n_rows, uint32_t n_cols,
                             const char* metallib) {
  @autoreleasepool {
    g_error.clear();
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device == nil) {
      g_error = "Metal cihazı yok";
      return nullptr;
    }
    NSError* error = nil;
    id<MTLLibrary> library = [device newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib]] error:&error];
    if (library == nil) {
      g_error = std::string("metallib yüklenemedi: ") + (error ? error.localizedDescription.UTF8String : "?");
      return nullptr;
    }
    id<MTLFunction> function = [library newFunctionWithName:@"matvec_q4k"];
    if (function == nil) {
      g_error = "matvec_q4k fonksiyonu bulunamadı";
      return nullptr;
    }
    id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function error:&error];
    if (pipeline == nil) {
      g_error = std::string("pipeline oluşturulamadı: ") + (error ? error.localizedDescription.UTF8String : "?");
      return nullptr;
    }
    auto* s = new MatvecQ4K();
    s->n_rows = n_rows;
    s->n_cols = n_cols;
    s->device = (void*)CFBridgingRetain(device);
    s->pipeline = (void*)CFBridgingRetain(pipeline);
    s->queue = (void*)CFBridgingRetain([device newCommandQueue]);
    // Zero-copy: birleşik bellek için paylaşımlı depolama, kopya yalnız kurulumda.
    const NSUInteger w_bytes = NSUInteger(n_rows) * (n_cols / 256) * 144;
    s->bufW = (void*)CFBridgingRetain([device newBufferWithBytes:W length:w_bytes options:MTLResourceStorageModeShared]);
    s->bufX = (void*)CFBridgingRetain([device newBufferWithBytes:x length:NSUInteger(n_cols) * sizeof(float) options:MTLResourceStorageModeShared]);
    s->bufOut = (void*)CFBridgingRetain([device newBufferWithLength:NSUInteger(n_rows) * sizeof(float) options:MTLResourceStorageModeShared]);
    return s;
  }
}

bool matvec_q4k_run(MatvecQ4K* s, float* out) {
  @autoreleasepool {
    if (s == nullptr) return false;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)s->pipeline;
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)s->queue;
    id<MTLBuffer> bufW = (__bridge id<MTLBuffer>)s->bufW;
    id<MTLBuffer> bufX = (__bridge id<MTLBuffer>)s->bufX;
    id<MTLBuffer> bufOut = (__bridge id<MTLBuffer>)s->bufOut;
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pipeline];
    [enc setBuffer:bufW offset:0 atIndex:0];
    [enc setBuffer:bufX offset:0 atIndex:1];
    [enc setBuffer:bufOut offset:0 atIndex:2];
    // Çekirdek düzeni: 128 iş parçacığı = 4 SIMD grup = 4 satır/threadgroup.
    uint32_t cols = s->n_cols, rows = s->n_rows;
    [enc setBytes:&cols length:sizeof(cols) atIndex:3];
    [enc setBytes:&rows length:sizeof(rows) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((s->n_rows + 3) / 4, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error != nil) {
      g_error = std::string("GPU hatası: ") + cb.error.localizedDescription.UTF8String;
      return false;
    }
    std::memcpy(out, bufOut.contents, NSUInteger(s->n_rows) * sizeof(float));
    return true;
  }
}

void matvec_q4k_destroy(MatvecQ4K* s) {
  if (s == nullptr) return;
  for (void* p : {s->bufW, s->bufX, s->bufOut, s->queue, s->pipeline, s->device}) {
    if (p != nullptr) CFRelease((CFTypeRef)p);
  }
  delete s;
}

}  // namespace m5qwen
