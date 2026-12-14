// Metal Q4_K matvec doğruluk ve bant genişliği testi: make test-metal
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "metal_ops.hpp"
#include "quant.hpp"

using namespace m5qwen;

int main(int argc, char** argv) {
  const char* metallib = argc > 1 ? argv[1] : "build/m5qwen.metallib";
  const uint32_t n_cols = 256 * 32;  // 32 süper blok
  const uint32_t n_rows = argc > 2 ? uint32_t(std::atoi(argv[2])) : 2048;

  std::mt19937 rng(42);
  std::uniform_int_distribution<int> byte(0, 255);
  std::uniform_real_distribution<float> uni(-1.0f, 1.0f);

  std::vector<block_q4_K> W(size_t(n_rows) * (n_cols / 256));
  for (auto& b : W) {
    b.d = _Float16(0.01f + std::abs(uni(rng)) * 0.02f);
    b.dmin = _Float16(std::abs(uni(rng)) * 0.01f);
    for (auto& s : b.scales) s = uint8_t(byte(rng));
    for (auto& q : b.qs) q = uint8_t(byte(rng));
  }
  std::vector<float> x(n_cols);
  for (auto& v : x) v = uni(rng);

  // CPU referansı.
  std::vector<float> ref(n_rows);
  for (uint32_t r = 0; r < n_rows; r++) ref[r] = dot_q4_K_f32(W.data() + size_t(r) * (n_cols / 256), x.data(), n_cols);

  MatvecQ4K* session = matvec_q4k_create(W.data(), x.data(), n_rows, n_cols, metallib);
  if (session == nullptr) {
    std::printf("Metal çalıştırılamadı: %s\n", metal_last_error());
    return 1;
  }
  std::vector<float> gpu(n_rows);
  if (!matvec_q4k_run(session, gpu.data())) {
    std::printf("GPU hatası: %s\n", metal_last_error());
    return 1;
  }

  int fails = 0;
  double max_rel = 0;
  for (uint32_t r = 0; r < n_rows; r++) {
    double denom = std::max(1.0, double(std::fabs(ref[r])));
    double rel = std::fabs(double(gpu[r]) - double(ref[r])) / denom;
    max_rel = std::max(max_rel, rel);
    if (rel > 2e-3) fails++;
  }
  std::printf("doğruluk: %u satır, en büyük bağıl hata %.3e, %d başarısız\n", n_rows, max_rel, fails);

  // Isınma + ölçüm.
  matvec_q4k_run(session, gpu.data());
  const int iters = 20;
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; i++) {
    if (!matvec_q4k_run(session, gpu.data())) return 1;
  }
  auto t1 = std::chrono::steady_clock::now();
  double sec = std::chrono::duration<double>(t1 - t0).count() / iters;
  double bytes = double(n_rows) * (n_cols / 256) * 144;
  std::printf("performans: %.3f ms/çağrı, %.1f GB/s ağırlık okuma, %.1f GFLOP/s (2 işlem/eleman)\n",
              sec * 1e3, bytes / sec / 1e9, 2.0 * double(n_rows) * n_cols / sec / 1e9);
  matvec_q4k_destroy(session);
  return fails == 0 ? 0 : 1;
}
