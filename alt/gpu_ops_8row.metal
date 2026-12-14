// Metal 4 çekirdekleri: m5qwen GPU yolu.
// Nicem blok yapıları C tarafındaki GGML yerleşimiyle birebir.
#include "ggml_blocks.h"


// ---- matvec çekirdekleri: her SIMD grubu bir çıktı satırı ----
// Bir threadgroup 128 iş parçacığı = 4 SIMD grup = 4 satır; indirgeme simd_sum (bariyersiz).
#define MATVEC_TAIL(ROWS)                                              \
  const float r = simd_sum(acc);                                        \
  if (lane == 0 && row < ROWS) out[row] = r;

#define MATVEC_KERNEL(NAME, ROWT, DOTEXPR)                                                   \
  kernel void NAME(device const ROWT* W [[buffer(0)]], device const float* x [[buffer(1)]],   \
                   device float* out [[buffer(2)]], constant uint& n_cols [[buffer(3)]],      \
                   constant uint& n_rows [[buffer(4)]],                                       \
                   uint tg [[threadgroup_position_in_grid]],                                  \
                   uint tid [[thread_position_in_threadgroup]]) {                             \
    const uint sg = tid / 32u, lane = tid % 32u;                                              \
    const uint row = tg * 8u + sg;                                                            \
    float acc = 0.0f;                                                                        \
    if (row < n_rows) {                                                                      \
      acc = DOTEXPR;                                                                         \
    }                                                                                        \
    MATVEC_TAIL(n_rows)                                                                      \
  }

MATVEC_KERNEL(matvec_f32, float,
              rowdot_f32(W + row * n_cols, x, n_cols, lane, 32u))
MATVEC_KERNEL(matvec_f16, half,
              rowdot_f16(W + row * n_cols, x, n_cols, lane, 32u))
MATVEC_KERNEL(matvec_bf16, ushort,
              rowdot_bf16(W + row * n_cols, x, n_cols, lane, 32u))
MATVEC_KERNEL(matvec_q8_0, block_q8_0,
              rowdot_q8_0(W + row * (n_cols / 32u), x, n_cols / 32u, lane, 32u))
MATVEC_KERNEL(matvec_q4k, block_q4_K,
              rowdot_q4k(W + row * (n_cols / 256u), x, n_cols / 256u, lane, 32u))
MATVEC_KERNEL(matvec_q5k, block_q5_K,
              rowdot_q5k(W + row * (n_cols / 256u), x, n_cols / 256u, lane, 32u))
MATVEC_KERNEL(matvec_q6k, block_q6_K,
              rowdot_q6k(W + row * (n_cols / 256u), x, n_cols / 256u, lane, 32u))
MATVEC_KERNEL(matvec_iq4xs, block_iq4_xs,
              rowdot_iq4xs(W + row * (n_cols / 256u), x, n_cols / 256u, lane, 32u))
MATVEC_KERNEL(matvec_iq4nl, block_iq4_nl,
              rowdot_iq4nl(W + row * (n_cols / 32u), x, n_cols / 32u, lane, 32u))
