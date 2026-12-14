#pragma once
// GPU işlem dağıtımı (Metal).
#include <cstdint>

#include "model.hpp"

namespace m5qwen {

// Belirtilen düğümde metallib'i yükle (bir kez).
void gpu_init(const std::string& metallib_path);
bool gpu_available();

// y[out] = W x, W GGUF [in, out]. GPU varsa true, sonuç y'ye yazılır.
bool gpu_matvec(const TensorRef& w, const float* x, float* y);
// [in, ffn, uzman] tensörünün e. uzmanı için y[ffn] = W_e x.
bool gpu_matvec_expert(const TensorRef& w, uint64_t e, const float* x, float* y);
// Tüm tensörleri bir kez dokunarak GPU sayfa hatalarını öne al (env: M5Q_WARMTOUCH).
void gpu_warm_touch(const TensorStore& store);

}  // namespace m5qwen
