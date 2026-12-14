#pragma once
// GGML nicemleme blok yapıları ve CPU referans çekirdekleri.
// Amaç: Metal çekirdeklerinin sayısal doğruluğunu karşılaştıracağımız referans.
#include <cstdint>
#include <cstddef>

namespace m5qwen {

constexpr int kQK_K = 256;   // K-quant süper blok boyu
constexpr int kQK8_0 = 32;   // Q8_0 blok boyu

// llama.cpp / GGML bellek düzeniyle birebir aynı (little-endian).
struct block_q4_K {
  _Float16 d;      // süper blok ölçeği
  _Float16 dmin;   // süper blok min ölçeği
  uint8_t scales[12];
  uint8_t qs[kQK_K / 2];
};
static_assert(sizeof(block_q4_K) == 144, "Q4_K blok boyu 144 bayt olmalı");

struct block_q8_0 {
  _Float16 d;
  int8_t qs[kQK8_0];
};
static_assert(sizeof(block_q8_0) == 34, "Q8_0 blok boyu 34 bayt olmalı");

struct block_q5_K {
  _Float16 d;
  _Float16 dmin;
  uint8_t scales[12];
  uint8_t qh[32];
  uint8_t qs[128];
};
static_assert(sizeof(block_q5_K) == 176, "Q5_K blok boyu 176 bayt olmalı");

struct block_q6_K {
  uint8_t ql[128];
  uint8_t qh[64];
  int8_t scales[16];
  _Float16 d;
};
static_assert(sizeof(block_q6_K) == 210, "Q6_K blok boyu 210 bayt olmalı");

struct block_iq4_xs {
  _Float16 d;
  uint16_t scales_h;
  uint8_t scales_l[4];
  uint8_t qs[128];
};
static_assert(sizeof(block_iq4_xs) == 136, "IQ4_XS blok boyu 136 bayt olmalı");

// IQ4_NL: 32 eleman, 16 bayt nibble + ölçek (PLE tablosunun türü).
struct block_iq4_nl {
  _Float16 d;
  uint8_t qs[16];
};
static_assert(sizeof(block_iq4_nl) == 18, "IQ4_NL blok boyu 18 bayt olmalı");

// 6-bit ölçek/min çözümü (llama.cpp get_scale_min_k4 ile aynı).
inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
  if (j < 4) {
    *d = q[j] & 63;
    *m = q[j + 4] & 63;
  } else {
    *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

// Bir Q4_K bloğunu 256 float'a açar.
void dequantize_q4_K(const block_q4_K& b, float* out256);

// K elemanlı Q4_K satırını açar; k, 256'nın katı olmalı.
void dequantize_row_q4_K(const block_q4_K* x, float* y, int64_t k);

// Q8_0 bloğunu 32 float'a açar.
void dequantize_q8_0(const block_q8_0& b, float* out32);

// Füzyonlu referans: Q4_K satırı ile K elemanlı float vektörün nokta çarpımı.
float dot_q4_K_f32(const block_q4_K* x, const float* y, int64_t k);

void dequantize_q5_K(const block_q5_K& b, float* out256);
void dequantize_q6_K(const block_q6_K& b, float* out256);
void dequantize_iq4_xs(const block_iq4_xs& b, float* out256);
void dequantize_iq4_nl(const block_iq4_nl& b, float* out32);
// BF16: üst 16 bit, float'ın üst 16 bitidir.
inline float bf16_to_float(uint16_t v) {
  uint32_t bits = uint32_t(v) << 16;
  float f;
  __builtin_memcpy(&f, &bits, sizeof(f));
  return f;
}

// Nicemlenmiş bir satırın (n eleman) float vektörle nokta çarpımı.
// type: GGML tür kimliği (0 F32, 1 F16, 30 BF16, 8 Q8_0, 12 Q4_K, 13 Q5_K, 14 Q6_K, 23 IQ4_XS).
float dot_row(const void* row, uint32_t type, const float* x, int64_t n);

// Füzyonlu referans: Q8_0 satırı ile float vektör.
float dot_q8_0_f32(const block_q8_0* x, const float* y, int64_t k);

}  // namespace m5qwen
