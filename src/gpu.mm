// Metal 4 GPU oturumu ve tampon yönetimi (yalnız resmi Apple API'leri).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <map>
#include <mutex>
#include <stdexcept>
#include <string>

#include "gpu.hpp"

namespace m5qwen {

namespace {
std::mutex g_mutex;
}  // namespace

GpuBuffer::GpuBuffer(size_t bytes) : size_(bytes) {
  id<MTLDevice> dev = (__bridge id<MTLDevice>)Gpu::get().device_handle();
  id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  if (b == nil) throw std::runtime_error("GpuBuffer: paylaşımlı tampon oluşturulamadı");
  handle_ = (void*)CFBridgingRetain(b);
}

GpuBuffer GpuBuffer::no_copy(const void* ptr, size_t bytes) {
  id<MTLDevice> dev = (__bridge id<MTLDevice>)Gpu::get().device_handle();
  const size_t page = 16384;  // Apple Silicon sayfa boyu
  if (reinterpret_cast<uintptr_t>(ptr) % page != 0)
    throw std::runtime_error("GpuBuffer::no_copy: işaretçi sayfa hizalı değil");
  const size_t len = bytes / page * page;
  id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:(void*)ptr length:len
                                          options:MTLResourceStorageModeShared deallocator:nil];
  if (b == nil) throw std::runtime_error("GpuBuffer::no_copy: tampon oluşturulamadı");
  GpuBuffer out;
  out.handle_ = (void*)CFBridgingRetain(b);
  out.size_ = len;
  return out;
}

GpuBuffer::~GpuBuffer() {
  if (handle_ != nullptr) CFRelease((CFTypeRef)handle_);
}

GpuBuffer::GpuBuffer(GpuBuffer&& o) noexcept : handle_(o.handle_), size_(o.size_) {
  o.handle_ = nullptr;
  o.size_ = 0;
}

GpuBuffer& GpuBuffer::operator=(GpuBuffer&& o) noexcept {
  if (this != &o) {
    if (handle_ != nullptr) CFRelease((CFTypeRef)handle_);
    handle_ = o.handle_;
    size_ = o.size_;
    o.handle_ = nullptr;
    o.size_ = 0;
  }
  return *this;
}

void* GpuBuffer::contents() const {
  if (handle_ == nullptr) return nullptr;
  return [(__bridge id<MTLBuffer>)handle_ contents];
}

struct Gpu::Pipeline {
  std::string name;
  void* state = nullptr;
};

Gpu& Gpu::get() {
  static Gpu* instance = new Gpu();
  return *instance;
}

Gpu::Gpu() {
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  if (device == nil) throw std::runtime_error("Gpu: Metal cihazı yok");
  device_name_ = device.name.UTF8String;
  queue_ = (void*)CFBridgingRetain([device newCommandQueue]);
  device_ = (void*)CFBridgingRetain(device);
}

Gpu::~Gpu() = default;

void Gpu::load_library(const std::string& metallib_path) {
  std::lock_guard<std::mutex> lock(g_mutex);
  if (library_ != nullptr) return;
  NSError* error = nil;
  id<MTLLibrary> lib = [(__bridge id<MTLDevice>)device_
      newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib_path.c_str()]]
                  error:&error];
  if (lib == nil) {
    error_ = std::string("metallib yüklenemedi: ") + (error ? error.localizedDescription.UTF8String : "?");
    throw std::runtime_error(error_);
  }
  library_ = (void*)CFBridgingRetain(lib);
}

void* Gpu::pipeline(const std::string& name) {
  std::lock_guard<std::mutex> lock(g_mutex);
  for (Pipeline* p : pipelines_) {
    if (p->name == name) return p->state;
  }
  if (library_ == nullptr) throw std::runtime_error("Gpu: kütüphane yüklenmedi");
  id<MTLFunction> fn = [(__bridge id<MTLLibrary>)library_
      newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
  if (fn == nil) throw std::runtime_error("Gpu: çekirdek bulunamadı: " + name);
  NSError* error = nil;
  id<MTLComputePipelineState> st =
      [(__bridge id<MTLDevice>)device_ newComputePipelineStateWithFunction:fn error:&error];
  if (st == nil)
    throw std::runtime_error("Gpu: pipeline oluşturulamadı: " + name + ": " +
                             (error ? error.localizedDescription.UTF8String : "?"));
  auto* p = new Pipeline{name, (void*)CFBridgingRetain(st)};
  pipelines_.push_back(p);
  return p->state;
}

GpuTensor gpu_tensor(const TensorRef& t) {
  static std::map<const uint8_t*, GpuBuffer>* cache = new std::map<const uint8_t*, GpuBuffer>();
  static std::mutex* cache_mutex = new std::mutex();
  std::lock_guard<std::mutex> lock(*cache_mutex);
  auto it = cache->find(t.data);
  if (it == cache->end()) {
    const size_t page = 16384;
    const uintptr_t p = reinterpret_cast<uintptr_t>(t.data);
    const uintptr_t aligned = p / page * page;
    const size_t extra = p - aligned;
    const size_t bytes = extra + size_t(tensor_bytes(t.type(), t.elements()));
    const size_t len = (bytes + page - 1) / page * page;
    it = cache->emplace(t.data, GpuBuffer::no_copy(reinterpret_cast<const void*>(aligned), len)).first;
  }
  GpuTensor gt;
  gt.buf = &it->second;
  gt.offset = reinterpret_cast<uintptr_t>(t.data) % 16384;
  return gt;
}

}  // namespace m5qwen
