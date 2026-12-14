#include "quant.hpp"

namespace m5qwen {

void dequantize_q4_K(const block_q4_K& b, float* out256) {
  const float d = static_cast<float>(b.d);
  const float min = static_cast<float>(b.dmin);
  const uint8_t* q = b.qs;
  int is = 0;
  float* y = out256;
  for (int j = 0; j < kQK_K; j += 64) {
    uint8_t sc, m;
    get_scale_min_k4(is + 0, b.scales, &sc, &m);
    const float d1 = d * sc;
    const float m1 = min * m;
    get_scale_min_k4(is + 1, b.scales, &sc, &m);
    const float d2 = d * sc;
    const float m2 = min * m;
    for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
    for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
    q += 32;
    is += 2;
  }
}

void dequantize_row_q4_K(const block_q4_K* x, float* y, int64_t k) {
  for (int64_t i = 0; i < k / kQK_K; i++) dequantize_q4_K(x[i], y + i * kQK_K);
}

void dequantize_q8_0(const block_q8_0& b, float* out32) {
  const float d = static_cast<float>(b.d);
  for (int i = 0; i < kQK8_0; i++) out32[i] = d * static_cast<float>(b.qs[i]);
}

void dequantize_q5_K(const block_q5_K& b, float* y) {
  const float d = static_cast<float>(b.d);
  const float min = static_cast<float>(b.dmin);
  const uint8_t* ql = b.qs;
  const uint8_t* qh = b.qh;
  int is = 0;
  int shift = 0;
  for (int j = 0; j < kQK_K; j += 64) {
    uint8_t sc, m;
    get_scale_min_k4(is + 0, b.scales, &sc, &m);
    const float d1 = d * sc;
    const float m1 = min * m;
    get_scale_min_k4(is + 1, b.scales, &sc, &m);
    const float d2 = d * sc;
    const float m2 = min * m;
    for (int l = 0; l < 32; ++l) y[j + l] = d1 * float((ql[l] & 0xF) + ((qh[l] >> shift) & 1) * 16) - m1;
    for (int l = 0; l < 32; ++l) y[j + 32 + l] = d2 * float((ql[l] >> 4) + ((qh[l] >> (shift + 1)) & 1) * 16) - m2;
    ql += 32;
    is += 2;
    shift += 2;
  }
}

void dequantize_q6_K(const block_q6_K& b, float* y) {
  const float d = static_cast<float>(b.d);
  const uint8_t* ql = b.ql;
  const uint8_t* qh = b.qh;
  const int8_t* sc = b.scales;
  for (int n = 0; n < kQK_K; n += 128) {
    for (int l = 0; l < 32; ++l) {
      const int is = l / 16;
      const int q1 = int((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
      const int q2 = int((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
      const int q3 = int((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
      const int q4 = int((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
      y[n + l + 0] = d * float(sc[is + 0]) * float(q1);
      y[n + l + 32] = d * float(sc[is + 2]) * float(q2);
      y[n + l + 64] = d * float(sc[is + 4]) * float(q3);
      y[n + l + 96] = d * float(sc[is + 6]) * float(q4);
    }
    ql += 64;
    qh += 32;
    sc += 8;
  }
}

static constexpr int8_t kvalues_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

void dequantize_iq4_xs(const block_iq4_xs& b, float* y) {
  const float d = static_cast<float>(b.d);
  for (int ib = 0; ib < kQK_K / 32; ++ib) {
    const int ls = int(((b.scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((b.scales_h >> (2 * ib)) & 3) << 4));
    const float dl = d * float(ls - 32);
    for (int j = 0; j < 16; ++j) {
      y[ib * 32 + j] = dl * float(kvalues_iq4nl[b.qs[ib * 16 + j] & 0xF]);
      y[ib * 32 + j + 16] = dl * float(kvalues_iq4nl[b.qs[ib * 16 + j] >> 4]);
    }
  }
}

void dequantize_iq4_nl(const block_iq4_nl& b, float* y) {
  const float d = static_cast<float>(b.d);
  for (int j = 0; j < 16; ++j) {
    y[j] = d * float(kvalues_iq4nl[b.qs[j] & 0xF]);
    y[j + 16] = d * float(kvalues_iq4nl[b.qs[j] >> 4]);
  }
}

float dot_q4_K_f32(const block_q4_K* x, const float* y, int64_t k) {
  float sum = 0.0f;
  float tmp[kQK_K];
  for (int64_t i = 0; i < k / kQK_K; i++) {
    dequantize_q4_K(x[i], tmp);
    for (int j = 0; j < kQK_K; j++) sum += tmp[j] * y[i * kQK_K + j];
  }
  return sum;
}

float dot_row(const void* row, uint32_t type, const float* x, int64_t n) {
  const uint8_t* p = static_cast<const uint8_t*>(row);
  float sum = 0.0f;
  float tmp[256];
  switch (type) {
    case 0: {
      const float* f = reinterpret_cast<const float*>(p);
      for (int64_t i = 0; i < n; i++) sum += f[i] * x[i];
      return sum;
    }
    case 1: {
      const _Float16* h = reinterpret_cast<const _Float16*>(p);
      for (int64_t i = 0; i < n; i++) sum += float(h[i]) * x[i];
      return sum;
    }
    case 30: {
      const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
      for (int64_t i = 0; i < n; i++) sum += bf16_to_float(h[i]) * x[i];
      return sum;
    }
    case 8: {
      const block_q8_0* b = reinterpret_cast<const block_q8_0*>(p);
      for (int64_t i = 0; i < n / kQK8_0; i++) {
        dequantize_q8_0(b[i], tmp);
        for (int j = 0; j < kQK8_0; j++) sum += tmp[j] * x[i * kQK8_0 + j];
      }
      return sum;
    }
    case 12: {
      const block_q4_K* b = reinterpret_cast<const block_q4_K*>(p);
      for (int64_t i = 0; i < n / kQK_K; i++) {
        dequantize_q4_K(b[i], tmp);
        for (int j = 0; j < kQK_K; j++) sum += tmp[j] * x[i * kQK_K + j];
      }
      return sum;
    }
    case 13: {
      const block_q5_K* b = reinterpret_cast<const block_q5_K*>(p);
      for (int64_t i = 0; i < n / kQK_K; i++) {
        dequantize_q5_K(b[i], tmp);
        for (int j = 0; j < kQK_K; j++) sum += tmp[j] * x[i * kQK_K + j];
      }
      return sum;
    }
    case 14: {
      const block_q6_K* b = reinterpret_cast<const block_q6_K*>(p);
      for (int64_t i = 0; i < n / kQK_K; i++) {
        dequantize_q6_K(b[i], tmp);
        for (int j = 0; j < kQK_K; j++) sum += tmp[j] * x[i * kQK_K + j];
      }
      return sum;
    }
    case 20: {
      const block_iq4_nl* b = reinterpret_cast<const block_iq4_nl*>(p);
      for (int64_t i = 0; i < n / 32; i++) {
        float t[32];
        dequantize_iq4_nl(b[i], t);
        for (int j = 0; j < 32; j++) sum += t[j] * x[i * 32 + j];
      }
      return sum;
    }
    case 23: {
      const block_iq4_xs* b = reinterpret_cast<const block_iq4_xs*>(p);
      for (int64_t i = 0; i < n / kQK_K; i++) {
        dequantize_iq4_xs(b[i], tmp);
        for (int j = 0; j < kQK_K; j++) sum += tmp[j] * x[i * kQK_K + j];
      }
      return sum;
    }
    default:
      return 0.0f;
  }
}

float dot_q8_0_f32(const block_q8_0* x, const float* y, int64_t k) {
  float sum = 0.0f;
  float tmp[kQK8_0];
  for (int64_t i = 0; i < k / kQK8_0; i++) {
    dequantize_q8_0(x[i], tmp);
    for (int j = 0; j < kQK8_0; j++) sum += tmp[j] * y[i * kQK8_0 + j];
  }
  return sum;
}

}  // namespace m5qwen
