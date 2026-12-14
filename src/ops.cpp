#include "ops.hpp"

#include <dispatch/dispatch.h>

#include <cmath>
#include <cstring>
#include <stdexcept>

#include "gguf.hpp"
#include "quant.hpp"

namespace m5qwen {

namespace {
MatvecHook g_matvec_hook = nullptr;
MatvecExpertHook g_matvec_expert_hook = nullptr;
}  // namespace

void set_matvec_hook(MatvecHook hook) { g_matvec_hook = hook; }
void set_matvec_expert_hook(MatvecExpertHook hook) { g_matvec_expert_hook = hook; }
bool call_matvec_expert_hook(const TensorRef& w, uint64_t expert, const float* x, float* y) {
  return g_matvec_expert_hook != nullptr && g_matvec_expert_hook(w, expert, x, y);
}

void rmsnorm(const float* x, const float* w, float* out, int n, float eps) {
  double sum = 0;
  for (int i = 0; i < n; i++) sum += double(x[i]) * x[i];
  float scale = 1.0f / std::sqrt(float(sum / n) + eps);
  for (int i = 0; i < n; i++) out[i] = x[i] * scale * (w ? w[i] : 1.0f);
}

void softmax_inplace(float* x, int n) {
  float maxv = x[0];
  for (int i = 1; i < n; i++) maxv = x[i] > maxv ? x[i] : maxv;
  float sum = 0;
  for (int i = 0; i < n; i++) {
    x[i] = std::exp(x[i] - maxv);
    sum += x[i];
  }
  float inv = 1.0f / sum;
  for (int i = 0; i < n; i++) x[i] *= inv;
}

void silu_inplace(float* x, int n) {
  for (int i = 0; i < n; i++) x[i] = x[i] / (1.0f + std::exp(-x[i]));
}

float dot_f32(const float* a, const float* b, int n) {
  float s = 0;
  for (int i = 0; i < n; i++) s += a[i] * b[i];
  return s;
}

uint64_t tensor_row_bytes(const TensorRef& w) {
  return tensor_bytes(w.type(), w.ne(0));
}

namespace {

struct MatvecCtx {
  const TensorRef* w;
  const float* x;
  float* y;
  uint64_t row;
  int64_t in;
};

void matvec_row(void* ctxp, size_t o) {
  const auto* c = static_cast<const MatvecCtx*>(ctxp);
  c->y[o] = dot_row(c->w->data + o * c->row, c->w->type(), c->x, c->in);
}

}  // namespace

void matvec(const TensorRef& w, const float* x, float* y) {
  if (w.info->dims.size() != 2) throw std::runtime_error("matvec: 2 boyut bekleniyor: " + w.name());
  if (g_matvec_hook != nullptr && g_matvec_hook(w, x, y)) return;
  const uint64_t in = w.ne(0), out = w.ne(1);
  const uint64_t row = tensor_row_bytes(w);
  if (out < 64) {
    const uint8_t* p = w.data;
    for (uint64_t o = 0; o < out; o++, p += row) y[o] = dot_row(p, w.type(), x, int64_t(in));
    return;
  }
  // çıktı satırlarını çekirdeklere yay (satırlar bağımsız, x salt okunur).
  MatvecCtx ctx{&w, x, y, row, int64_t(in)};
  dispatch_apply_f(out, DISPATCH_APPLY_AUTO, &ctx, matvec_row);
}

void dequant_row(const TensorRef& w, uint64_t row_index, float* out) {
  const uint64_t in = w.ne(0);
  const uint64_t row = tensor_row_bytes(w);
  const uint8_t* p = w.data + row_index * row;
  switch (w.type()) {
    case 0: std::memcpy(out, p, in * sizeof(float)); break;
    case 1: {
      const _Float16* h = reinterpret_cast<const _Float16*>(p);
      for (uint64_t i = 0; i < in; i++) out[i] = float(h[i]);
      break;
    }
    case 30: {
      const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
      for (uint64_t i = 0; i < in; i++) out[i] = bf16_to_float(h[i]);
      break;
    }
    case 8: {
      const block_q8_0* b = reinterpret_cast<const block_q8_0*>(p);
      for (uint64_t i = 0; i < in / 32; i++) dequantize_q8_0(b[i], out + i * 32);
      break;
    }
    case 12: {
      const block_q4_K* b = reinterpret_cast<const block_q4_K*>(p);
      for (uint64_t i = 0; i < in / 256; i++) dequantize_q4_K(b[i], out + i * 256);
      break;
    }
    case 13: {
      const block_q5_K* b = reinterpret_cast<const block_q5_K*>(p);
      for (uint64_t i = 0; i < in / 256; i++) dequantize_q5_K(b[i], out + i * 256);
      break;
    }
    case 14: {
      const block_q6_K* b = reinterpret_cast<const block_q6_K*>(p);
      for (uint64_t i = 0; i < in / 256; i++) dequantize_q6_K(b[i], out + i * 256);
      break;
    }
    case 20: {
      const block_iq4_nl* b = reinterpret_cast<const block_iq4_nl*>(p);
      for (uint64_t i = 0; i < in / 32; i++) dequantize_iq4_nl(b[i], out + i * 32);
      break;
    }
    case 23: {
      const block_iq4_xs* b = reinterpret_cast<const block_iq4_xs*>(p);
      for (uint64_t i = 0; i < in / 256; i++) dequantize_iq4_xs(b[i], out + i * 256);
      break;
    }
    default: throw std::runtime_error("dequant_row: desteklenmeyen tür " + std::to_string(w.type()) + ": " + w.name());
  }
}

}  // namespace m5qwen
