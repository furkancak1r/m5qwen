#pragma once
// CPU referans işlemleri: normalizasyon, aktivasyon, nicemlenmiş matris-vektör.
#include <cstdint>

#include "model.hpp"

namespace m5qwen {

// RMSNorm: out = x / rms(x) * w.  out, x ile aynı olabilir.
void rmsnorm(const float* x, const float* w, float* out, int n, float eps);

// Yerinde softmax (sayısal kararlı).
void softmax_inplace(float* x, int n);

// Yerinde SiLU.
void silu_inplace(float* x, int n);

// Nokta çarpımı.
float dot_f32(const float* a, const float* b, int n);

// y[out] = W x; W GGUF [in, out] düzeninde (her satır bir çıkış nöronu).
void matvec(const TensorRef& w, const float* x, float* y);

// İsteğe bağlı hızlandırıcı kancası (ör. Metal). true dönerse sonuç y'ye yazılmıştır.
using MatvecHook = bool (*)(const TensorRef&, const float*, float*);
using MatvecExpertHook = bool (*)(const TensorRef&, uint64_t expert, const float*, float*);
void set_matvec_hook(MatvecHook hook);
void set_matvec_expert_hook(MatvecExpertHook hook);
bool call_matvec_expert_hook(const TensorRef& w, uint64_t expert, const float* x, float* y);

// Bir nicemlenmiş satırı float'a açar.
void dequant_row(const TensorRef& w, uint64_t row, float* out);

// Nicemlenmiş W [in, out] için tek satırın bayt boyu.
uint64_t tensor_row_bytes(const TensorRef& w);

}  // namespace m5qwen
