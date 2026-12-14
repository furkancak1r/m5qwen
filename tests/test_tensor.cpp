// M5 Neural Accelerator (mpp::matmul2d) doğruluk ve hız testi: make test-tensor
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "tensor_ops.hpp"

int main(int argc, char** argv) {
  const char* metallib = argc > 1 ? argv[1] : "build/m5qwen.metallib";
  const uint32_t M = 128, N = 128, K = 256;

  std::mt19937 rng(7);
  std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
  std::vector<_Float16> A(size_t(M) * K), B(size_t(K) * N);
  for (auto& v : A) v = _Float16(uni(rng));
  for (auto& v : B) v = _Float16(uni(rng));

  // CPU referansı (çift duyarlık).
  std::vector<double> ref(size_t(M) * N, 0.0);
  for (uint32_t m = 0; m < M; m++)
    for (uint32_t n = 0; n < N; n++) {
      double acc = 0;
      for (uint32_t k = 0; k < K; k++) acc += double(float(A[size_t(m) * K + k])) * double(float(B[size_t(k) * N + n]));
      ref[size_t(m) * N + n] = acc;
    }

  std::vector<float> C(size_t(M) * N, 0.0f);
  if (!m5qwen::run_tensor_gemm(A.data(), B.data(), C.data(), M, N, K, metallib)) {
    std::printf("TensorOps çalıştırılamadı: %s\n", m5qwen::tensor_last_error());
    return 1;
  }
  int fails = 0;
  double max_rel = 0;
  for (size_t i = 0; i < C.size(); i++) {
    double denom = std::max(1.0, std::fabs(ref[i]));
    double rel = std::fabs(double(C[i]) - ref[i]) / denom;
    max_rel = std::max(max_rel, rel);
    if (rel > 1e-2) fails++;
  }
  std::printf("TensorOps doğruluk: %ux%ux%u, en büyük bağıl hata %.3e, %d başarısız\n", M, N, K, max_rel, fails);

  // Hız: büyük kare GEMM.
  for (uint32_t dim : {1024u, 2048u}) {
    double flops = m5qwen::benchmark_tensor_gemm(dim, dim, dim, 5, metallib);
    std::printf("TensorOps hız: %u^3 GEMM, %.1f GFLOP/s\n", dim, flops / 1e9);
  }
  return fails == 0 ? 0 : 1;
}
