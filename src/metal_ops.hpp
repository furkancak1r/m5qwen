#pragma once
// Metal çalıştırma köprüsü (Objective-C++ .mm içinde).
#include <cstdint>

namespace m5qwen {

// Kalıcı Q4_K matvec oturumu: cihaz, pipeline ve tamponlar bir kez hazırlanır.
struct MatvecQ4K;

// W: n_rows x n_cols Q4_K ağırlığı, x: n_cols float. metallib: derlenmiş .metallib yolu.
// Hata durumunda nullptr döner; nedeni metal_last_error() verir.
MatvecQ4K* matvec_q4k_create(const void* W, const float* x, uint32_t n_rows, uint32_t n_cols,
                             const char* metallib);
// out: n_rows float. Senkron çalışır.
bool matvec_q4k_run(MatvecQ4K* session, float* out);
void matvec_q4k_destroy(MatvecQ4K* session);

// Son Metal hatası (varsa).
const char* metal_last_error();

}  // namespace m5qwen
