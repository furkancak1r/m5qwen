#pragma once
// Metal 4 TensorOps köprüsü (M5 Neural Accelerator yolu).
#include <cstdint>

namespace m5qwen {

// C = A * B; A: M x K half, B: K x N half, C: M x N float. metallib: derlenmiş kütüphane.
bool run_tensor_gemm(const void* A, const void* B, float* C, uint32_t M, uint32_t N, uint32_t K,
                     const char* metallib);

// Aynı GEMM'in tekrarlı ölçümü; saniye başına işlem (2*M*N*K) döner.
double benchmark_tensor_gemm(uint32_t M, uint32_t N, uint32_t K, int iters, const char* metallib);

// Son TensorOps hatası (varsa).
const char* tensor_last_error();

}  // namespace m5qwen
