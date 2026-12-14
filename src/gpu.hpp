#pragma once
// Metal 4 GPU oturumu: cihaz, kuyruk, pipeline önbelleği ve tamponlar.
// Yalnız resmi Apple Metal API'si kullanılır.
#include <cstdint>
#include <string>
#include <vector>

#include "model.hpp"

namespace m5qwen {

// Paylaşımlı (CPU+GPU görünür) Metal tamponu; birleşik bellekte kopyasız.
class GpuBuffer {
 public:
  GpuBuffer() = default;
  explicit GpuBuffer(size_t bytes);
  // mmap'lenmiş salt-okunur ağırlık bölgesi üzerinde sıfır-kopya tampon.
  static GpuBuffer no_copy(const void* ptr, size_t bytes);
  ~GpuBuffer();
  GpuBuffer(GpuBuffer&& o) noexcept;
  GpuBuffer& operator=(GpuBuffer&& o) noexcept;
  GpuBuffer(const GpuBuffer&) = delete;
  GpuBuffer& operator=(const GpuBuffer&) = delete;

  void* handle() const { return handle_; }
  void* contents() const;
  size_t size() const { return size_; }

 private:
  void* handle_ = nullptr;
  size_t size_ = 0;
};

// GPU oturumu (tekil): pipeline'lar isimle tembel oluşturulur.
class Gpu {
 public:
  static Gpu& get();
  // metallib yolundan kütüphaneyi yükle (bir kez).
  void load_library(const std::string& metallib_path);
  // İsimli compute pipeline'ı döndürür (void* = id<MTLComputePipelineState>).
  void* pipeline(const std::string& name);
  void* device_handle() const { return device_; }
  void* queue_handle() const { return queue_; }
  std::string device_name() const { return device_name_; }
  const std::string& last_error() const { return error_; }

 private:
  Gpu();
  ~Gpu();
  Gpu(const Gpu&) = delete;
  Gpu& operator=(const Gpu&) = delete;

  void* device_ = nullptr;
  void* queue_ = nullptr;
  void* library_ = nullptr;
  std::string device_name_;
  std::string error_;
  struct Pipeline;
  std::vector<Pipeline*> pipelines_;
};

// Bir tensörün GPU tamponu ve o tampon içindeki ofseti.
// Tampon, tensör verisinin sayfa hizasına hizalanmış sıfır-kopya görünümüdür.
struct GpuTensor {
  const GpuBuffer* buf = nullptr;
  uint64_t offset = 0;
};
GpuTensor gpu_tensor(const TensorRef& t);

}  // namespace m5qwen
