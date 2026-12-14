// Metal 4 çekirdekleri: qwen4exp token grafiği (matvec ailesi gpu_ops.metal'de).
#include "ggml_blocks.h"

// ---- temel öğe işlemleri ----
kernel void silu_inplace(device float* x [[buffer(0)]], constant uint& n [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
  if (i >= n) return;
  x[i] = x[i] / (1.0f + exp(-x[i]));
}

kernel void sigmoid_inplace(device float* x [[buffer(0)]], constant uint& n [[buffer(1)]],
                            uint i [[thread_position_in_grid]]) {
  if (i >= n) return;
  x[i] = 1.0f / (1.0f + exp(-x[i]));
}

// a *= sigmoid(b)
kernel void mul_sigmoid(device float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                        constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= n) return;
  a[i] *= 1.0f / (1.0f + exp(-b[i]));
}

// a *= b
kernel void mul_inplace(device float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                        constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= n) return;
  a[i] *= b[i];
}

// dst += a
kernel void add_inplace(device float* dst [[buffer(0)]], device const float* a [[buffer(1)]],
                        constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= n) return;
  dst[i] += a[i];
}

// res[s][i] += block[i] * w[s]
kernel void hc_scatter_add(device float* res [[buffer(0)]], device const float* block [[buffer(1)]],
                           device const float* w [[buffer(2)]], constant uint& n_embd [[buffer(3)]],
                           constant uint& hc [[buffer(4)]], uint idx [[thread_position_in_grid]]) {
  if (idx >= n_embd * hc) return;
  res[idx] += block[idx % n_embd] * w[idx / n_embd];
}

// 2*sigmoid(inject/hc) -> w
kernel void inject_weights(device const float* inject [[buffer(0)]], device float* w [[buffer(1)]],
                           constant uint& hc [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= hc) return;
  w[i] = 2.0f / (1.0f + exp(-inject[i] / float(hc)));
}

// Akış başına RMSNorm (grup = n_embd), sonra w[hc*n_embd] gaması ile ölçek.
kernel void rms_norm_grouped(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                             device float* out [[buffer(2)]], constant uint& n_embd [[buffer(3)]],
                             constant float& eps [[buffer(4)]], uint stream [[threadgroup_position_in_grid]],
                             uint tid [[thread_position_in_threadgroup]],
                             uint tgsize [[threads_per_threadgroup]]) {
  const device float* xs = x + stream * n_embd;
  float sum = 0;
  for (uint i = tid; i < n_embd; i += tgsize) sum += xs[i] * xs[i];
  threadgroup float sh[256];
  sh[tid] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tgsize / 2; s > 0; s >>= 1) {
    if (tid < s) sh[tid] += sh[tid + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float scale = 1.0f / sqrt(sh[0] / float(n_embd) + eps);
  for (uint i = tid; i < n_embd; i += tgsize)
    out[stream * n_embd + i] = xs[i] * scale * w[stream * n_embd + i];
}

// Kafa başına RMSNorm: her threadgroup bir kafa, gama [head_dim].
kernel void rms_norm_heads(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                           device float* out [[buffer(2)]], constant uint& head_dim [[buffer(3)]],
                           constant float& eps [[buffer(4)]], uint head [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]],
                           uint tgsize [[threads_per_threadgroup]]) {
  const device float* xs = x + head * head_dim;
  float sum = 0;
  for (uint i = tid; i < head_dim; i += tgsize) sum += xs[i] * xs[i];
  threadgroup float sh[256];
  sh[tid] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tgsize / 2; s > 0; s >>= 1) {
    if (tid < s) sh[tid] += sh[tid + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float scale = 1.0f / sqrt(sh[0] / float(head_dim) + eps);
  for (uint i = tid; i < head_dim; i += tgsize) out[head * head_dim + i] = xs[i] * scale * w[i];
}

// Kafa başına L2 normalizasyonu (q/k için).
kernel void l2_norm_heads(device float* x [[buffer(0)]], constant uint& head_dim [[buffer(1)]],
                          constant float& eps [[buffer(2)]], uint head [[threadgroup_position_in_grid]],
                          uint tid [[thread_position_in_threadgroup]],
                          uint tgsize [[threads_per_threadgroup]]) {
  device float* xs = x + head * head_dim;
  float sum = 0;
  for (uint i = tid; i < head_dim; i += tgsize) sum += xs[i] * xs[i];
  threadgroup float sh[256];
  sh[tid] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tgsize / 2; s > 0; s >>= 1) {
    if (tid < s) sh[tid] += sh[tid + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float scale = 1.0f / sqrt(max(sh[0], eps));
  for (uint i = tid; i < head_dim; i += tgsize) xs[i] *= scale;
}

// Kademeli nedensel derinlik-bazlı evrişim (tek adım) + isteğe bağlı SiLU.
kernel void conv_step(device const float* w [[buffer(0)]], device float* history [[buffer(1)]],
                      device const float* x [[buffer(2)]], device float* out [[buffer(3)]],
                      constant uint& channels [[buffer(4)]], constant uint& kern [[buffer(5)]],
                      constant uint& dil [[buffer(6)]], constant uint& hist [[buffer(7)]],
                      constant uint& do_silu [[buffer(8)]], uint c [[threadgroup_position_in_grid]],
                      uint tid [[thread_position_in_threadgroup]]) {
  if (tid != 0) return;
  float acc = 0;
  for (uint k = 0; k < kern; k++) {
    const uint t = hist - (kern - 1 - k) * dil;
    const float src = t < hist ? history[t * channels + c] : x[c];
    acc += w[c * kern + k] * src;
  }
  out[c] = do_silu ? acc / (1.0f + exp(-acc)) : acc;
  for (uint t = 0; t + 1 < hist; t++) history[t * channels + c] = history[(t + 1) * channels + c];
  history[(hist - 1) * channels + c] = x[c];
}

// RoPE (NEOX eşleşmesi, ilk n_rot boyut), metin için tek konum.
kernel void rope(device float* x [[buffer(0)]], constant uint& n_heads [[buffer(1)]],
                 constant uint& head_dim [[buffer(2)]], constant uint& n_rot [[buffer(3)]],
                 constant uint& pos [[buffer(4)]], constant float& freq_base [[buffer(5)]],
                 uint tid [[thread_position_in_grid]]) {
  const uint nhalf = n_rot / 2;
  const uint total = n_heads * nhalf;
  if (tid >= total) return;
  const uint h = tid / nhalf, i = tid % nhalf;
  const float theta = pow(freq_base, -2.0f * float(i) / float(n_rot));
  const float angle = float(pos) * theta;
  const float c = cos(angle), s = sin(angle);
  device float* v = x + h * head_dim;
  const float a = v[i], b = v[i + nhalf];
  v[i] = a * c - b * s;
  v[i + nhalf] = a * s + b * c;
}

// GDN yinelemesi: her threadgroup bir v kafası. M[j][i] = S[i][j].
kernel void gdn_delta(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]],
                      device const float* v [[buffer(2)]], device const float* g [[buffer(3)]],
                      device const float* beta [[buffer(4)]], device float* state [[buffer(5)]],
                      device float* out [[buffer(6)]], constant uint& kd [[buffer(7)]],
                      constant uint& vd [[buffer(8)]], constant uint& n_k_heads [[buffer(9)]],
                      uint hv [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                      uint tgsize [[threads_per_threadgroup]]) {
  const uint hk = hv % n_k_heads;
  const device float* qh = q + hk * kd;
  const device float* kh = k + hk * kd;
  const device float* vh = v + hv * vd;
  device float* M = state + size_t(hv) * vd * vd;

  const float decay = exp(g[hv]);
  for (uint i = tid; i < vd * vd; i += tgsize) M[i] *= decay;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup float delta[256];
  for (uint j = tid; j < vd; j += tgsize) {
    float sum = 0;
    for (uint i = 0; i < vd; i++) sum += M[j * vd + i] * kh[i];
    delta[j] = (vh[j] - sum) * beta[hv];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = tid; j < vd; j += tgsize) {
    const float dj = delta[j];
    for (uint i = 0; i < vd; i++) M[j * vd + i] += kh[i] * dj;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float scale = 1.0f / sqrt(float(vd));
  for (uint j = tid; j < vd; j += tgsize) {
    float sum = 0;
    for (uint i = 0; i < vd; i++) sum += M[j * vd + i] * qh[i];
    out[hv * vd + j] = sum * scale;
  }
}

// GDN çıkış kapılı normalizasyonu: RMSNorm(x, vd) * gama * sigmoid(z)
kernel void gdn_norm_gated(device float* x [[buffer(0)]], device const float* z [[buffer(1)]],
                           device const float* w [[buffer(2)]], constant uint& vd [[buffer(3)]],
                           constant float& eps [[buffer(4)]], uint hv [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]],
                           uint tgsize [[threads_per_threadgroup]]) {
  device float* xh = x + hv * vd;
  float sum = 0;
  for (uint i = tid; i < vd; i += tgsize) sum += xh[i] * xh[i];
  threadgroup float sh[256];
  sh[tid] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tgsize / 2; s > 0; s >>= 1) {
    if (tid < s) sh[tid] += sh[tid + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float scale = 1.0f / sqrt(sh[0] / float(vd) + eps);
  for (uint i = tid; i < vd; i += tgsize) {
    const float zi = 1.0f / (1.0f + exp(-z[hv * vd + i]));
    xh[i] = xh[i] * scale * w[i] * zi;
  }
}

// KV önbelleğine yaz.
kernel void kv_append(device const float* k [[buffer(0)]], device const float* v [[buffer(1)]],
                      device float* kcache [[buffer(2)]], device float* vcache [[buffer(3)]],
                      constant uint& kv_dim [[buffer(4)]], constant uint& pos [[buffer(5)]],
                      uint i [[thread_position_in_grid]]) {
  if (i >= kv_dim) return;
  kcache[pos * kv_dim + i] = k[i];
  vcache[pos * kv_dim + i] = v[i];
}

// Tek sorgu için GQA dikkat: her threadgroup bir q kafası.
kernel void attn_decode(device const float* q [[buffer(0)]], device const float* kcache [[buffer(1)]],
                        device const float* vcache [[buffer(2)]], device float* out [[buffer(3)]],
                        device float* probs [[buffer(9)]],
                        constant uint& head_dim [[buffer(4)]], constant uint& kv_dim [[buffer(5)]],
                        constant uint& n_head [[buffer(6)]], constant uint& n_head_kv [[buffer(7)]],
                        constant uint& n_kv [[buffer(8)]], uint h [[threadgroup_position_in_grid]],
                        uint tid [[thread_position_in_threadgroup]],
                        uint tgsize [[threads_per_threadgroup]]) {
  const uint hkv = h / (n_head / n_head_kv);
  const device float* qh = q + h * head_dim;
  device float* ph = probs + (size_t) h * n_kv;  // kafa başına ayrı bölge (threadgroup'lar paralel)
  const float scale = 1.0f / sqrt(float(head_dim));

  threadgroup float sh[256];
  threadgroup float mx[1];
  threadgroup float sm[1];
  float local_max = -INFINITY;
  for (uint t = tid; t < n_kv; t += tgsize) {
    const device float* kt = kcache + t * kv_dim + hkv * head_dim;
    float s = 0;
    for (uint i = 0; i < head_dim; i++) s += qh[i] * kt[i];
    local_max = max(local_max, s * scale);
  }
  sh[tid] = local_max;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint st = tgsize / 2; st > 0; st >>= 1) {
    if (tid < st) sh[tid] = max(sh[tid], sh[tid + st]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) mx[0] = sh[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float local_sum = 0;
  for (uint t = tid; t < n_kv; t += tgsize) {
    const device float* kt = kcache + t * kv_dim + hkv * head_dim;
    float s = 0;
    for (uint i = 0; i < head_dim; i++) s += qh[i] * kt[i];
    const float p = exp(s * scale - mx[0]);
    ph[t] = p;
    local_sum += p;
  }
  sh[tid] = local_sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint st = tgsize / 2; st > 0; st >>= 1) {
    if (tid < st) sh[tid] += sh[tid + st];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) sm[0] = sh[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // ağırlıklı v toplamı: kanal başına bir iş parçacığı, olasılıklar yeniden kullanılır
  const float inv_sum = 1.0f / sm[0];
  for (uint i = tid; i < head_dim; i += tgsize) {
    float acc = 0;
    for (uint t = 0; t < n_kv; t++) acc += ph[t] * vcache[t * kv_dim + hkv * head_dim + i];
    out[h * head_dim + i] = acc * inv_sum;
  }
}

// Yönlendirici: logitler -> top-k indeks ve normalize ağırlıklar.
kernel void router_topk(device const float* logits [[buffer(0)]], device uint* idx [[buffer(1)]],
                        device float* w [[buffer(2)]], constant uint& n_expert [[buffer(3)]],
                        constant uint& n_used [[buffer(4)]], uint tid [[thread_position_in_threadgroup]],
                        uint tgsize [[threads_per_threadgroup]]) {
  threadgroup float sh[256];
  float lmax = -INFINITY;
  for (uint e = tid; e < n_expert; e += tgsize) lmax = max(lmax, logits[e]);
  sh[tid] = lmax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tgsize / 2; s > 0; s >>= 1) {
    if (tid < s) sh[tid] = max(sh[tid], sh[tid + s]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float mx = sh[0];
  float lsum = 0;
  for (uint e = tid; e < n_expert; e += tgsize) lsum += exp(logits[e] - mx);
  sh[tid] = lsum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tgsize / 2; s > 0; s >>= 1) {
    if (tid < s) sh[tid] += sh[tid + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float sum = sh[0];
  if (tid != 0) return;
  for (uint s = 0; s < n_used; s++) {
    uint best = 0;
    float bv = -1.0f;
    for (uint e = 0; e < n_expert; e++) {
      const float pe = exp(logits[e] - mx) / sum;
      bool used = false;
      for (uint j = 0; j < s; j++) used = used || idx[j] == e;
      if (!used && pe > bv) { bv = pe; best = e; }
    }
    idx[s] = best;
    w[s] = bv;
  }
  float wsum = 0;
  for (uint s = 0; s < n_used; s++) wsum += w[s];
  for (uint s = 0; s < n_used; s++) w[s] /= wsum;
}

// Uzman seçimi için tip anahtarı; satır nokta çarpımını seçer.
static float rowdot_any(const device uchar* row, uint type, const device float* x, uint n, uint tid, uint tgsize) {
  switch (type) {
    case 0: return rowdot_f32((const device float*)row, x, n, tid, tgsize);
    case 1: return rowdot_f16((const device half*)row, x, n, tid, tgsize);
    case 30: return rowdot_bf16((const device ushort*)row, x, n, tid, tgsize);
    case 8: return rowdot_q8_0((const device block_q8_0*)row, x, n / 32u, tid, tgsize);
    case 12: return rowdot_q4k((const device block_q4_K*)row, x, n / 256u, tid, tgsize);
    case 13: return rowdot_q5k((const device block_q5_K*)row, x, n / 256u, tid, tgsize);
    case 14: return rowdot_q6k((const device block_q6_K*)row, x, n / 256u, tid, tgsize);
    case 23: return rowdot_iq4xs((const device block_iq4_xs*)row, x, n / 256u, tid, tgsize);
    case 20: return rowdot_iq4nl((const device block_iq4_nl*)row, x, n / 32u, tid, tgsize);
  }
  return 0.0f;
}

// MoE kapı+up: ızgara (n_ff, n_used); threadgroup = bir (uzman yuvası, satır).
kernel void moe_gate_up(device const uchar* Wg [[buffer(0)]], device const uchar* Wu [[buffer(1)]],
                        device const float* x [[buffer(2)]], device const uint* idx [[buffer(3)]],
                        device float* h [[buffer(4)]], constant uint& in [[buffer(5)]],
                        constant uint& n_ff [[buffer(6)]], constant uint& etype [[buffer(7)]],
                        constant uint& row_bytes [[buffer(8)]],
                        uint tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_position_in_threadgroup]],
                        uint tgsize [[threads_per_threadgroup]]) {
  const uint j = tg % n_ff, slot = tg / n_ff;
  const uint e = idx[slot];
  const device uchar* rg = Wg + (e * n_ff + j) * row_bytes;
  const device uchar* ru = Wu + (e * n_ff + j) * row_bytes;
  threadgroup float sh[256];
  const float ga = rowdot_any(rg, etype, x, in, tid, tgsize);
  const float g = tg_reduce(sh, ga, tid, tgsize);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float ua = rowdot_any(ru, etype, x, in, tid, tgsize);
  const float u = tg_reduce(sh, ua, tid, tgsize);
  if (tid == 0) h[slot * n_ff + j] = (g / (1.0f + exp(-g))) * u;
}

// MoE aşağı izdüşümü: ızgara (n_embd, n_used).
kernel void moe_down(device const uchar* Wd [[buffer(0)]], device const float* h [[buffer(1)]],
                     device float* part [[buffer(2)]], constant uint& in_h [[buffer(3)]],
                     constant uint& n_embd [[buffer(4)]], constant uint& etype [[buffer(5)]],
                     constant uint& row_bytes [[buffer(6)]], device const uint* idx [[buffer(7)]],
                     uint tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_position_in_threadgroup]],
                     uint tgsize [[threads_per_threadgroup]]) {
  const uint o = tg % n_embd, slot = tg / n_embd;
  const uint e = idx[slot];
  const device uchar* row = Wd + (e * n_embd + o) * row_bytes;
  threadgroup float sh[256];
  const float acc = rowdot_any(row, etype, h + slot * in_h, in_h, tid, tgsize);
  const float r = tg_reduce(sh, acc, tid, tgsize);
  if (tid == 0) part[slot * n_embd + o] = r;
}

// MoE birleştirme: out[i] = sum_slot w[slot] * part[slot][i] + shexp[i]
kernel void moe_combine(device float* out [[buffer(0)]], device const float* part [[buffer(1)]],
                        device const float* w [[buffer(2)]], device const float* shexp [[buffer(3)]],
                        constant uint& n_embd [[buffer(4)]], constant uint& n_used [[buffer(5)]],
                        uint i [[thread_position_in_grid]]) {
  if (i >= n_embd) return;
  float acc = shexp[i];
  for (uint s = 0; s < n_used; s++) acc += w[s] * part[s * n_embd + i];
  out[i] = acc;
}

// x = silu(x * scale)
kernel void silu_scaled(device float* x [[buffer(0)]], constant uint& n [[buffer(1)]],
                        constant float& scale [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= n) return;
  const float v = x[i] * scale;
  x[i] = v / (1.0f + exp(-v));
}

// x *= s
kernel void scale_scalar(device float* x [[buffer(0)]], constant uint& n [[buffer(1)]],
                         constant float& s [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= n) return;
  x[i] *= s;
}

// mixed[i] = ortalama_s gated[s*n_embd + i]
kernel void mean_streams(device const float* gated [[buffer(0)]], device float* mixed [[buffer(1)]],
                         constant uint& n_embd [[buffer(2)]], constant uint& hc [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
  if (i >= n_embd) return;
  float m = 0;
  for (uint s = 0; s < hc; s++) m += gated[s * n_embd + i];
  mixed[i] = m / float(hc);
}

// GDN beta = sigmoid(b), g = ssm_a * softplus(a + dt)
kernel void gdn_beta_alpha(device const float* lo [[buffer(0)]], device const float* ssm_a [[buffer(1)]],
                           device const float* dt [[buffer(2)]], device float* beta [[buffer(3)]],
                           device float* g [[buffer(4)]], constant uint& nv [[buffer(5)]],
                           uint h [[thread_position_in_grid]]) {
  if (h >= nv) return;
  beta[h] = 1.0f / (1.0f + exp(-lo[h]));
  const float a = lo[nv + h] + dt[h];
  const float sp = a > 20.0f ? a : log(1.0f + exp(a));
  g[h] = ssm_a[h] * sp;
}

// PLE kapısı: akış başına nokta çarpım -> işaretli karekök -> sigmoid; gated = value * gate.
kernel void ple_gate(device const float* key [[buffer(0)]], device const float* query [[buffer(1)]],
                     device const float* value [[buffer(2)]], device float* gated [[buffer(3)]],
                     device float* gate [[buffer(4)]], constant uint& n_embd [[buffer(5)]],
                     constant uint& hc [[buffer(6)]], uint tid [[thread_position_in_threadgroup]],
                     uint tgsize [[threads_per_threadgroup]]) {
  threadgroup float sh[256];
  for (uint s = 0; s < hc; s++) {
    float sum = 0;
    for (uint i = tid; i < n_embd; i += tgsize) sum += key[s * n_embd + i] * query[s * n_embd + i];
    sh[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = tgsize / 2; st > 0; st >>= 1) {
      if (tid < st) sh[tid] += sh[tid + st];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float v = sh[0] / sqrt(float(n_embd));
    const float mag = sqrt(max(fabs(v), 1e-6f));
    const float sign = v > 0 ? 1.0f : (v < 0 ? -1.0f : 0.0f);
    const float gt = 1.0f / (1.0f + exp(-sign * mag));
    if (tid == 0) gate[s] = gt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < n_embd; i += tgsize) gated[s * n_embd + i] = value[i] * gt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// q|kapı ayrıştırma: kafa başına [q(hd) | kapı(hd)]
kernel void split_qgate(device const float* qg [[buffer(0)]], device float* q [[buffer(1)]],
                        device float* gate [[buffer(2)]], constant uint& n_head [[buffer(3)]],
                        constant uint& hd [[buffer(4)]], uint tid [[thread_position_in_grid]]) {
  const uint total = n_head * hd;
  if (tid >= total) return;
  const uint h = tid / hd, i = tid % hd;
  q[tid] = qg[h * 2 * hd + i];
  gate[tid] = qg[h * 2 * hd + hd + i];
}

// a *= s[0]
kernel void mul_scalar_buf(device float* a [[buffer(0)]], device const float* s [[buffer(1)]],
                           constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= n) return;
  a[i] *= s[0];
}

// out[i] = sigmoid(a[i]) * b[i]
kernel void sigmoid_mul_out(device float* out [[buffer(0)]], device const float* a [[buffer(1)]],
                            device const float* b [[buffer(2)]], constant uint& n [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
  if (i >= n) return;
  out[i] = (1.0f / (1.0f + exp(-a[i]))) * b[i];
}

// Paylaşılan uzman kapısı: s = sigmoid(w·x); out[i] *= s.
kernel void dot_sigmoid_scale(device const float* w [[buffer(0)]], device const float* x [[buffer(1)]],
                              device float* out [[buffer(2)]], constant uint& n [[buffer(3)]],
                              constant uint& n_out [[buffer(4)]], uint tid [[thread_position_in_threadgroup]],
                              uint tgsize [[threads_per_threadgroup]]) {
  float sum = 0;
  for (uint i = tid; i < n; i += tgsize) sum += w[i] * x[i];
  threadgroup float sh[256];
  sh[tid] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tgsize / 2; s > 0; s >>= 1) {
    if (tid < s) sh[tid] += sh[tid + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float sg = 1.0f / (1.0f + exp(-sh[0]));
  for (uint i = tid; i < n_out; i += tgsize) out[i] *= sg;
}

// İki aralık için kafa başına L2 normalizasyonu: ilk nk kafa q'da, sonraki nk kafa k'da.
kernel void l2_heads2(device float* x [[buffer(0)]], constant uint& head_dim [[buffer(1)]],
                      constant float& eps [[buffer(2)]], constant uint& n_heads [[buffer(3)]],
                      constant uint& k_offset [[buffer(4)]], uint hh [[threadgroup_position_in_grid]],
                      uint tid [[thread_position_in_threadgroup]],
                      uint tgsize [[threads_per_threadgroup]]) {
  const uint head = hh % n_heads;
  const uint off = hh < n_heads ? 0 : k_offset;
  device float* xs = x + off + head * head_dim;
  float sum = 0;
  for (uint i = tid; i < head_dim; i += tgsize) sum += xs[i] * xs[i];
  threadgroup float sh[256];
  sh[tid] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tgsize / 2; s > 0; s >>= 1) {
    if (tid < s) sh[tid] += sh[tid + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float scale = 1.0f / sqrt(max(sh[0], eps));
  for (uint i = tid; i < head_dim; i += tgsize) xs[i] *= scale;
}

// lo[0..lr) yerinde silu(lo/hc); w = 2*sigmoid(lo[lr..lr+hc)/hc)
kernel void hc_lo_post(device float* lo [[buffer(0)]], device float* w [[buffer(1)]],
                       constant uint& lr [[buffer(2)]], constant uint& hc [[buffer(3)]],
                       uint tid [[thread_position_in_threadgroup]],
                       uint tgsize [[threads_per_threadgroup]]) {
  for (uint i = tid; i < lr; i += tgsize) {
    const float v = lo[i] / float(hc);
    lo[i] = v / (1.0f + exp(-v));
  }
  if (tid == 0) {
    for (uint s = 0; s < hc; s++) w[s] = 2.0f / (1.0f + exp(-lo[lr + s] / float(hc)));
  }
}

// mixed[i] = mean_s sigmoid(gate[s*n+i]) * xn[s*n+i]
kernel void sigmoid_mul_mean(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                             device float* out [[buffer(2)]], constant uint& n [[buffer(3)]],
                             constant uint& hc [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  if (i >= n) return;
  float m = 0;
  for (uint s = 0; s < hc; s++) {
    const float av = a[s * n + i];
    m += (1.0f / (1.0f + exp(-av))) * b[s * n + i];
  }
  out[i] = m / float(hc);
}

// Toplu matmul satırı: bir threadgroup bir çıktı satırını T token için hesaplar.
// Ağırlık satırı threadgroup süresince L2'de sıcak kalır; tek dispatch.
kernel void matmul_rows(device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]],
                        device float* Y [[buffer(2)]], constant uint& in [[buffer(3)]],
                        constant uint& out_rows [[buffer(4)]], constant uint& T [[buffer(5)]],
                        constant uint& etype [[buffer(6)]], constant uint& row_bytes [[buffer(7)]],
                        constant uint& x_stride [[buffer(8)]],
                        uint row [[threadgroup_position_in_grid]],
                        uint tid [[thread_position_in_threadgroup]],
                        uint tgsize [[threads_per_threadgroup]]) {
  if (row >= out_rows) return;
  const device uchar* wrow = W + size_t(row) * row_bytes;
  threadgroup float sh[256];
  for (uint t = 0; t < T; t++) {
    const float acc = rowdot_any(wrow, etype, X + size_t(t) * x_stride, in, tid, tgsize);
    const float r = tg_reduce(sh, acc, tid, tgsize);
    if (tid == 0) Y[size_t(t) * out_rows + row] = r;
  }
}

// Toplu matmul satırı (SIMD düzeni): threadgroup 128 = 4 satır; T döngüsü içeride, indirgeme simd_sum.
kernel void matmul_rows_s(device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]],
                          device float* Y [[buffer(2)]], constant uint& in [[buffer(3)]],
                          constant uint& out_rows [[buffer(4)]], constant uint& T [[buffer(5)]],
                          constant uint& etype [[buffer(6)]], constant uint& row_bytes [[buffer(7)]],
                          constant uint& x_stride [[buffer(8)]],
                          uint tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_position_in_threadgroup]]) {
  const uint sg = tid / 32u, lane = tid % 32u;
  const uint row = tg * 4u + sg;
  if (row >= out_rows) return;
  const device uchar* wrow = W + size_t(row) * row_bytes;
  for (uint t = 0; t < T; t++) {
    const float r = simd_sum(rowdot_any(wrow, etype, X + size_t(t) * x_stride, in, lane, 32u));
    if (lane == 0) Y[size_t(t) * out_rows + row] = r;
  }
}

// ---- toplu (prefill) çekirdekleri: token-major [T][dim] ----

// Akış başına RMSNorm, batched: threadgroup = (token, stream)
kernel void rms_grouped_b(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                          device float* out [[buffer(2)]], constant uint& n_embd [[buffer(3)]],
                          constant uint& hc [[buffer(4)]], constant float& eps [[buffer(5)]],
                          constant uint& T [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_position_in_threadgroup]],
                          uint tgsize [[threads_per_threadgroup]]) {
  const uint stream = tg % hc;
  const uint tok = tg / hc;
  const device float* xs = x + (size_t(tok) * hc + stream) * n_embd;
  device float* os = out + (size_t(tok) * hc + stream) * n_embd;
  float sum = 0;
  for (uint i = tid; i < n_embd; i += tgsize) sum += xs[i] * xs[i];
  threadgroup float sh[256];
  sh[tid] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tgsize / 2; s > 0; s >>= 1) {
    if (tid < s) sh[tid] += sh[tid + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float scale = 1.0f / sqrt(sh[0] / float(n_embd) + eps);
  for (uint i = tid; i < n_embd; i += tgsize)
    os[i] = xs[i] * scale * w[stream * n_embd + i];
}

// Kafa başına RMSNorm, batched: threadgroup = (token, head)
kernel void rms_heads_b(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                        device float* out [[buffer(2)]], constant uint& head_dim [[buffer(3)]],
                        constant uint& heads [[buffer(4)]], constant float& eps [[buffer(5)]],
                        uint tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_position_in_threadgroup]],
                        uint tgsize [[threads_per_threadgroup]]) {
  const uint head = tg % heads;
  const uint tok = tg / heads;
  const device float* xs = x + (size_t(tok) * heads + head) * head_dim;
  device float* os = out + (size_t(tok) * heads + head) * head_dim;
  float sum = 0;
  for (uint i = tid; i < head_dim; i += tgsize) sum += xs[i] * xs[i];
  threadgroup float sh[256];
  sh[tid] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tgsize / 2; s > 0; s >>= 1) {
    if (tid < s) sh[tid] += sh[tid + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float scale = 1.0f / sqrt(sh[0] / float(head_dim) + eps);
  for (uint i = tid; i < head_dim; i += tgsize) os[i] = xs[i] * scale * w[i];
}

// L2 norm, batched: threadgroup = ((token*2+range)*heads+head)
kernel void l2_heads_b(device float* x [[buffer(0)]], constant uint& head_dim [[buffer(1)]],
                       constant float& eps [[buffer(2)]], constant uint& heads [[buffer(3)]],
                       constant uint& k_offset [[buffer(4)]], constant uint& token_stride [[buffer(5)]],
                       uint tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_position_in_threadgroup]],
                       uint tgsize [[threads_per_threadgroup]]) {
  const uint tok = tg / (2 * heads);
  const uint rem = tg % (2 * heads);
  const uint range = rem / heads;
  const uint head = rem % heads;
  device float* xs = x + size_t(tok) * token_stride + (range ? k_offset : 0) + head * head_dim;
  float sum = 0;
  for (uint i = tid; i < head_dim; i += tgsize) sum += xs[i] * xs[i];
  threadgroup float sh[256];
  sh[tid] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tgsize / 2; s > 0; s >>= 1) {
    if (tid < s) sh[tid] += sh[tid + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float scale = 1.0f / sqrt(max(sh[0], eps));
  for (uint i = tid; i < head_dim; i += tgsize) xs[i] *= scale;
}

// Kademeli derinlik-bazlı evrişim, batched: her iş parçacığı bir kanal, tokenlar boyunca döner.
// w[c*kern+k]; history [hist][channels] kalıcı; x token adımı in_stride.
kernel void conv_batch(device const float* w [[buffer(0)]], device float* history [[buffer(1)]],
                       device const float* x [[buffer(2)]], device float* out [[buffer(3)]],
                       constant uint& channels [[buffer(4)]], constant uint& kern [[buffer(5)]],
                       constant uint& dil [[buffer(6)]], constant uint& hist [[buffer(7)]],
                       constant uint& T [[buffer(8)]], constant uint& in_stride [[buffer(9)]],
                       constant uint& out_stride [[buffer(10)]], constant uint& do_silu [[buffer(11)]],
                       device float* snap [[buffer(12)]], constant uint& snap_on [[buffer(13)]],
                       uint c [[thread_position_in_grid]]) {
  if (c >= channels) return;
  // yerel kayan geçmiş: hist <= 9
  float hbuf[9];
  for (uint t = 0; t < hist; t++) hbuf[t] = history[t * channels + c];
  for (uint tt = 0; tt < T; tt++) {
    float acc = 0;
    for (uint k = 0; k < kern; k++) {
      const int lag = int((kern - 1 - k) * dil);
      const int pos = int(hist) - lag;
      const float src = pos < int(hist) ? hbuf[pos] : x[size_t(tt) * in_stride + c];
      acc += w[c * kern + k] * src;
    }
    out[size_t(tt) * out_stride + c] = do_silu ? acc / (1.0f + exp(-acc)) : acc;
    for (uint t = 0; t + 1 < hist; t++) hbuf[t] = hbuf[t + 1];
    if (hist > 0) hbuf[hist - 1] = x[size_t(tt) * in_stride + c];
    // token tt sonrası geçmişin kopyası (spekülatif geri alma); düzen [T][hist][channels].
    if (snap_on != 0)
      for (uint t = 0; t < hist; t++) snap[(size_t(tt) * hist + t) * channels + c] = hbuf[t];
  }
  for (uint t = 0; t < hist; t++) history[t * channels + c] = hbuf[t];
}

// GDN yinelemesi, batched: threadgroup = v kafası, tokenlar boyunca döner.
// qkv token adımı = stride; q/k/v sırasıyla 0, key_dim, 2*key_dim ofsetinde.
kernel void gdn_delta_b(device const float* qkv [[buffer(0)]], device const float* g [[buffer(1)]],
                        device const float* beta [[buffer(2)]], device float* state [[buffer(3)]],
                        device float* out [[buffer(4)]], constant uint& kd [[buffer(5)]],
                        constant uint& vd [[buffer(6)]], constant uint& nk [[buffer(7)]],
                        constant uint& nv [[buffer(8)]], constant uint& T [[buffer(9)]],
                        constant uint& stride [[buffer(10)]], constant uint& key_dim [[buffer(11)]],
                        device float* snap [[buffer(12)]], constant uint& snap_on [[buffer(13)]],
                        uint hv [[threadgroup_position_in_grid]],
                        uint tid [[thread_position_in_threadgroup]],
                        uint tgsize [[threads_per_threadgroup]]) {
  const uint hk = hv % nk;
  device float* M = state + size_t(hv) * vd * vd;
  threadgroup float delta[256];
  const float scale = 1.0f / sqrt(float(vd));
  for (uint t = 0; t < T; t++) {
    const device float* base = qkv + size_t(t) * stride;
    const device float* qh = base + hk * kd;
    const device float* kh = base + key_dim + hk * kd;
    const device float* vh = base + 2 * key_dim + hv * vd;
    const float decay = exp(g[size_t(t) * nv + hv]);
    for (uint i = tid; i < vd * vd; i += tgsize) M[i] *= decay;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < vd; j += tgsize) {
      float sum = 0;
      for (uint i = 0; i < vd; i++) sum += M[j * vd + i] * kh[i];
      delta[j] = (vh[j] - sum) * beta[size_t(t) * nv + hv];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < vd; j += tgsize)
      for (uint i = 0; i < vd; i++) M[j * vd + i] += kh[i] * delta[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < vd; j += tgsize) {
      float sum = 0;
      for (uint i = 0; i < vd; i++) sum += M[j * vd + i] * qh[i];
      out[size_t(t) * nv * vd + hv * vd + j] = sum * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // İsteğe bağlı: token t işlendikten sonraki durumun kopyası (spekülatif
    // geri alma için). Varsayılan kapalı; yalnız küçük T'li doğrulamada açılır.
    if (snap_on != 0) {
      device float* S = snap + (size_t(t) * nv + hv) * vd * vd;
      for (uint i = tid; i < vd * vd; i += tgsize) S[i] = M[i];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}


// ---- toplu çekirdekler (devam) ----

// hc_lo_post batched: lo [T][lr+hc]
kernel void hc_lo_post_b(device float* lo [[buffer(0)]], device float* w [[buffer(1)]],
                         constant uint& lr [[buffer(2)]], constant uint& hc [[buffer(3)]],
                         uint idx [[thread_position_in_grid]]) {
  const uint per = lr + hc;
  const uint tok = idx / per;
  const uint j = idx % per;
  if (j < lr) {
    const float v = lo[idx] / float(hc);
    lo[idx] = v / (1.0f + exp(-v));
  } else {
    w[tok * hc + (j - lr)] = 2.0f / (1.0f + exp(-lo[idx] / float(hc)));
  }
}

// sigmoid_mul_mean batched: a/gate [T][hc*n], b/xn [T][hc*n], out [T][n]
kernel void sigmoid_mul_mean_b(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                               device float* out [[buffer(2)]], constant uint& n [[buffer(3)]],
                               constant uint& hc [[buffer(4)]], uint idx [[thread_position_in_grid]]) {
  const uint tok = idx / n;
  const uint i = idx % n;
  float m = 0;
  for (uint s = 0; s < hc; s++) {
    const float av = a[(size_t(tok) * hc + s) * n + i];
    m += (1.0f / (1.0f + exp(-av))) * b[(size_t(tok) * hc + s) * n + i];
  }
  out[idx] = m / float(hc);
}

// hc_scatter batched: res [T][hc*n], block [T][n], w [T][hc]
kernel void hc_scatter_b(device float* res [[buffer(0)]], device const float* block [[buffer(1)]],
                         device const float* w [[buffer(2)]], constant uint& n [[buffer(3)]],
                         constant uint& hc [[buffer(4)]], uint idx [[thread_position_in_grid]]) {
  const uint total = n * hc;
  const uint tok = idx / total;
  const uint rem = idx % total;
  res[idx] += block[size_t(tok) * n + rem % n] * w[size_t(tok) * hc + rem / n];
}

// GDN beta/alfa batched
kernel void gdn_beta_alpha_b(device const float* lo [[buffer(0)]], device const float* ssm_a [[buffer(1)]],
                             device const float* dt [[buffer(2)]], device float* beta [[buffer(3)]],
                             device float* g [[buffer(4)]], constant uint& nv [[buffer(5)]],
                             uint idx [[thread_position_in_grid]]) {
  const uint tok = idx / nv;
  const uint h = idx % nv;
  const device float* lot = lo + size_t(tok) * 2 * nv;
  beta[idx] = 1.0f / (1.0f + exp(-lot[h]));
  const float a = lot[nv + h] + dt[h];
  const float sp = a > 20.0f ? a : log(1.0f + exp(a));
  g[idx] = ssm_a[h] * sp;
}

// GDN kapılı norm batched: threadgroup = (token, vhead)
kernel void gdn_norm_gated_b(device float* x [[buffer(0)]], device const float* z [[buffer(1)]],
                             device const float* w [[buffer(2)]], constant uint& vd [[buffer(3)]],
                             constant uint& nv [[buffer(4)]], constant uint& z_stride [[buffer(5)]],
                             constant uint& z_off [[buffer(6)]], constant float& eps [[buffer(7)]],
                             uint tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_position_in_threadgroup]],
                             uint tgsize [[threads_per_threadgroup]]) {
  const uint hv = tg % nv;
  const uint tok = tg / nv;
  device float* xh = x + (size_t(tok) * nv + hv) * vd;
  float sum = 0;
  for (uint i = tid; i < vd; i += tgsize) sum += xh[i] * xh[i];
  threadgroup float sh[256];
  sh[tid] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tgsize / 2; s > 0; s >>= 1) {
    if (tid < s) sh[tid] += sh[tid + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float scale = 1.0f / sqrt(sh[0] / float(vd) + eps);
  for (uint i = tid; i < vd; i += tgsize) {
    const float zi = 1.0f / (1.0f + exp(-z[size_t(tok) * z_stride + z_off + hv * vd + i]));
    xh[i] = xh[i] * scale * w[i] * zi;
  }
}

// RoPE batched: konum = base + token
kernel void rope_b(device float* x [[buffer(0)]], constant uint& n_heads [[buffer(1)]],
                   constant uint& head_dim [[buffer(2)]], constant uint& n_rot [[buffer(3)]],
                   constant uint& base_pos [[buffer(4)]], constant float& freq_base [[buffer(5)]],
                   constant uint& token_stride [[buffer(6)]], uint idx [[thread_position_in_grid]]) {
  const uint nhalf = n_rot / 2;
  const uint per = n_heads * nhalf;
  const uint tok = idx / per;
  const uint rem = idx % per;
  const uint h = rem / nhalf;
  const uint i = rem % nhalf;
  const float theta = pow(freq_base, -2.0f * float(i) / float(n_rot));
  const float angle = float(base_pos + tok) * theta;
  const float c = cos(angle), s = sin(angle);
  device float* v = x + size_t(tok) * token_stride + h * head_dim;
  const float a = v[i], b = v[i + nhalf];
  v[i] = a * c - b * s;
  v[i + nhalf] = a * s + b * c;
}

// q|kapı ayrıştırma batched
kernel void split_qgate_b(device const float* qg [[buffer(0)]], device float* q [[buffer(1)]],
                          device float* gate [[buffer(2)]], constant uint& n_head [[buffer(3)]],
                          constant uint& hd [[buffer(4)]], uint idx [[thread_position_in_grid]]) {
  const uint total = n_head * hd;
  const uint tok = idx / total;
  const uint rem = idx % total;
  const uint h = rem / hd, i = rem % hd;
  const device float* base = qg + size_t(tok) * 2 * total;
  q[idx] = base[h * 2 * hd + i];
  gate[idx] = base[h * 2 * hd + hd + i];
}

// KV append batched: k/v [T][kv_dim] -> cache[base+t]
kernel void kv_append_b(device const float* k [[buffer(0)]], device const float* v [[buffer(1)]],
                        device float* kcache [[buffer(2)]], device float* vcache [[buffer(3)]],
                        constant uint& kv_dim [[buffer(4)]], constant uint& base_pos [[buffer(5)]],
                        uint idx [[thread_position_in_grid]]) {
  const uint tok = idx / kv_dim;
  const uint i = idx % kv_dim;
  kcache[size_t(base_pos + tok) * kv_dim + i] = k[idx];
  vcache[size_t(base_pos + tok) * kv_dim + i] = v[idx];
}

// Dikkat prefill batched: threadgroup = (token*heads+head); token t, base_pos+t dahil anahtarlara bakar.
kernel void attn_prefill_b(device const float* q [[buffer(0)]], device const float* kcache [[buffer(1)]],
                           device const float* vcache [[buffer(2)]], device float* out [[buffer(3)]],
                           device float* probs [[buffer(9)]],
                           constant uint& head_dim [[buffer(4)]], constant uint& kv_dim [[buffer(5)]],
                           constant uint& n_head [[buffer(6)]], constant uint& n_head_kv [[buffer(7)]],
                           constant uint& base_pos [[buffer(8)]],
                           constant uint& probs_stride [[buffer(10)]],
                           uint tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]],
                           uint tgsize [[threads_per_threadgroup]]) {
  const uint h = tg % n_head;
  const uint tok = tg / n_head;
  const uint n_kv = base_pos + tok + 1;
  const uint hkv = h / (n_head / n_head_kv);
  const device float* qh = q + (size_t(tok) * n_head + h) * head_dim;
  device float* ph = probs + size_t(tg) * probs_stride;
  const float scale = 1.0f / sqrt(float(head_dim));

  threadgroup float sh[256];
  threadgroup float mx[1];
  threadgroup float sm[1];
  float local_max = -INFINITY;
  for (uint t = tid; t < n_kv; t += tgsize) {
    const device float* kt = kcache + t * kv_dim + hkv * head_dim;
    float s = 0;
    for (uint i = 0; i < head_dim; i++) s += qh[i] * kt[i];
    local_max = max(local_max, s * scale);
  }
  sh[tid] = local_max;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint st = tgsize / 2; st > 0; st >>= 1) {
    if (tid < st) sh[tid] = max(sh[tid], sh[tid + st]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) mx[0] = sh[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float local_sum = 0;
  for (uint t = tid; t < n_kv; t += tgsize) {
    const device float* kt = kcache + t * kv_dim + hkv * head_dim;
    float s = 0;
    for (uint i = 0; i < head_dim; i++) s += qh[i] * kt[i];
    const float p = exp(s * scale - mx[0]);
    ph[t] = p;
    local_sum += p;
  }
  sh[tid] = local_sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint st = tgsize / 2; st > 0; st >>= 1) {
    if (tid < st) sh[tid] += sh[tid + st];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) sm[0] = sh[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float inv_sum = 1.0f / sm[0];
  device float* oh = out + (size_t(tok) * n_head + h) * head_dim;
  for (uint i = tid; i < head_dim; i += tgsize) {
    float acc = 0;
    for (uint t = 0; t < n_kv; t++) acc += ph[t] * vcache[t * kv_dim + hkv * head_dim + i];
    oh[i] = acc * inv_sum;
  }
}

// Router batched: threadgroup = token
kernel void router_topk_b(device const float* logits [[buffer(0)]], device uint* idx [[buffer(1)]],
                          device float* w [[buffer(2)]], constant uint& n_expert [[buffer(3)]],
                          constant uint& n_used [[buffer(4)]],
                          uint tok [[threadgroup_position_in_grid]],
                          uint tid [[thread_position_in_threadgroup]],
                          uint tgsize [[threads_per_threadgroup]]) {
  const device float* lg = logits + size_t(tok) * n_expert;
  device uint* ix = idx + size_t(tok) * n_used;
  device float* wt = w + size_t(tok) * n_used;
  threadgroup float sh[256];
  float lmax = -INFINITY;
  for (uint e = tid; e < n_expert; e += tgsize) lmax = max(lmax, lg[e]);
  sh[tid] = lmax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tgsize / 2; s > 0; s >>= 1) {
    if (tid < s) sh[tid] = max(sh[tid], sh[tid + s]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float mx = sh[0];
  float lsum = 0;
  for (uint e = tid; e < n_expert; e += tgsize) lsum += exp(lg[e] - mx);
  sh[tid] = lsum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tgsize / 2; s > 0; s >>= 1) {
    if (tid < s) sh[tid] += sh[tid + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float sum = sh[0];
  if (tid != 0) return;
  for (uint s = 0; s < n_used; s++) {
    uint best = 0;
    float bv = -1.0f;
    for (uint e = 0; e < n_expert; e++) {
      const float pe = exp(lg[e] - mx) / sum;
      bool used = false;
      for (uint j = 0; j < s; j++) used = used || ix[j] == e;
      if (!used && pe > bv) { bv = pe; best = e; }
    }
    ix[s] = best;
    wt[s] = bv;
  }
  float wsum = 0;
  for (uint s = 0; s < n_used; s++) wsum += wt[s];
  for (uint s = 0; s < n_used; s++) wt[s] /= wsum;
}

// MoE gate/up batched (SIMD düzeni): threadgroup 128 = 4 satır; satır indeksi düzleştirilmiş.
kernel void moe_gate_up_bs(device const uchar* Wg [[buffer(0)]], device const uchar* Wu [[buffer(1)]],
                           device const float* x [[buffer(2)]], device const uint* idx [[buffer(3)]],
                           device float* h [[buffer(4)]], constant uint& in [[buffer(5)]],
                           constant uint& n_ff [[buffer(6)]], constant uint& etype [[buffer(7)]],
                           constant uint& row_bytes [[buffer(8)]], constant uint& n_used [[buffer(9)]],
                           constant uint& n_rows [[buffer(10)]],
                           uint tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]]) {
  const uint sg = tid / 32u, lane = tid % 32u;
  const uint rowidx = tg * 4u + sg;
  if (rowidx >= n_rows) return;
  const uint j = rowidx % n_ff;
  const uint tmp = rowidx / n_ff;
  const uint slot = tmp % n_used;
  const uint tok = tmp / n_used;
  const uint e = idx[size_t(tok) * n_used + slot];
  const device uchar* rg = Wg + (size_t(e) * n_ff + j) * row_bytes;
  const device uchar* ru = Wu + (size_t(e) * n_ff + j) * row_bytes;
  const device float* xt = x + size_t(tok) * in;
  const float g = simd_sum(rowdot_any(rg, etype, xt, in, lane, 32u));
  const float u = simd_sum(rowdot_any(ru, etype, xt, in, lane, 32u));
  if (lane == 0) h[((size_t(tok) * n_used + slot) * n_ff) + j] = (g / (1.0f + exp(-g))) * u;
}

// MoE gate/up batched: threadgroup = ((token*used)+slot)*n_ff + j
kernel void moe_gate_up_b(device const uchar* Wg [[buffer(0)]], device const uchar* Wu [[buffer(1)]],
                          device const float* x [[buffer(2)]], device const uint* idx [[buffer(3)]],
                          device float* h [[buffer(4)]], constant uint& in [[buffer(5)]],
                          constant uint& n_ff [[buffer(6)]], constant uint& etype [[buffer(7)]],
                          constant uint& row_bytes [[buffer(8)]], constant uint& n_used [[buffer(9)]],
                          uint tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_position_in_threadgroup]],
                          uint tgsize [[threads_per_threadgroup]]) {
  const uint j = tg % n_ff;
  const uint slot = (tg / n_ff) % n_used;
  const uint tok = tg / (n_ff * n_used);
  const uint e = idx[size_t(tok) * n_used + slot];
  const device uchar* rg = Wg + (size_t(e) * n_ff + j) * row_bytes;
  const device uchar* ru = Wu + (size_t(e) * n_ff + j) * row_bytes;
  const device float* xt = x + size_t(tok) * in;
  threadgroup float sh[256];
  const float ga = rowdot_any(rg, etype, xt, in, tid, tgsize);
  const float g = tg_reduce(sh, ga, tid, tgsize);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float ua = rowdot_any(ru, etype, xt, in, tid, tgsize);
  const float u = tg_reduce(sh, ua, tid, tgsize);
  if (tid == 0) h[((size_t(tok) * n_used + slot) * n_ff) + j] = (g / (1.0f + exp(-g))) * u;
}

// MoE down batched: threadgroup = ((token*used)+slot)*n_embd + o
kernel void moe_down_b(device const uchar* Wd [[buffer(0)]], device const float* h [[buffer(1)]],
                       device float* part [[buffer(2)]], constant uint& in_h [[buffer(3)]],
                       constant uint& n_embd [[buffer(4)]], constant uint& etype [[buffer(5)]],
                       constant uint& row_bytes [[buffer(6)]], device const uint* idx [[buffer(7)]],
                       constant uint& n_used [[buffer(8)]],
                       uint tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_position_in_threadgroup]],
                       uint tgsize [[threads_per_threadgroup]]) {
  const uint o = tg % n_embd;
  const uint slot = (tg / n_embd) % n_used;
  const uint tok = tg / (n_embd * n_used);
  const uint e = idx[size_t(tok) * n_used + slot];
  const device uchar* row = Wd + (size_t(e) * n_embd + o) * row_bytes;
  threadgroup float sh[256];
  const float acc = rowdot_any(row, etype, h + (size_t(tok) * n_used + slot) * in_h, in_h, tid, tgsize);
  const float r = tg_reduce(sh, acc, tid, tgsize);
  if (tid == 0) part[(size_t(tok) * n_used + slot) * n_embd + o] = r;
}

// MoE down batched (SIMD düzeni): düzleştirilmiş satır indeksi.
kernel void moe_down_bs(device const uchar* Wd [[buffer(0)]], device const float* h [[buffer(1)]],
                        device float* part [[buffer(2)]], constant uint& in_h [[buffer(3)]],
                        constant uint& n_embd [[buffer(4)]], constant uint& etype [[buffer(5)]],
                        constant uint& row_bytes [[buffer(6)]], device const uint* idx [[buffer(7)]],
                        constant uint& n_used [[buffer(8)]], constant uint& n_rows [[buffer(9)]],
                        uint tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_position_in_threadgroup]]) {
  const uint sg = tid / 32u, lane = tid % 32u;
  const uint rowidx = tg * 4u + sg;
  if (rowidx >= n_rows) return;
  const uint o = rowidx % n_embd;
  const uint tmp = rowidx / n_embd;
  const uint slot = tmp % n_used;
  const uint tok = tmp / n_used;
  const uint e = idx[size_t(tok) * n_used + slot];
  const device uchar* row = Wd + (size_t(e) * n_embd + o) * row_bytes;
  const float r = simd_sum(rowdot_any(row, etype, h + (size_t(tok) * n_used + slot) * in_h, in_h, lane, 32u));
  if (lane == 0) part[(size_t(tok) * n_used + slot) * n_embd + o] = r;
}

// MoE combine batched
kernel void moe_combine_b(device float* out [[buffer(0)]], device const float* part [[buffer(1)]],
                          device const float* w [[buffer(2)]], device const float* shexp [[buffer(3)]],
                          constant uint& n_embd [[buffer(4)]], constant uint& n_used [[buffer(5)]],
                          uint idx [[thread_position_in_grid]]) {
  const uint tok = idx / n_embd;
  const uint i = idx % n_embd;
  float acc = shexp[idx];
  for (uint s = 0; s < n_used; s++) acc += w[size_t(tok) * n_used + s] * part[(size_t(tok) * n_used + s) * n_embd + i];
  out[idx] = acc;
}

// PLE kapısı batched: threadgroup = token
kernel void ple_gate_b(device const float* key [[buffer(0)]], device const float* query [[buffer(1)]],
                       device const float* value [[buffer(2)]], device float* gated [[buffer(3)]],
                       device float* gate [[buffer(4)]], constant uint& n_embd [[buffer(5)]],
                       constant uint& hc [[buffer(6)]],
                       uint tok [[threadgroup_position_in_grid]],
                       uint tid [[thread_position_in_threadgroup]],
                       uint tgsize [[threads_per_threadgroup]]) {
  threadgroup float sh[256];
  const uint hc_dim = n_embd * hc;
  for (uint s = 0; s < hc; s++) {
    float sum = 0;
    for (uint i = tid; i < n_embd; i += tgsize)
      sum += key[(size_t(tok) * hc + s) * n_embd + i] * query[(size_t(tok) * hc + s) * n_embd + i];
    sh[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = tgsize / 2; st > 0; st >>= 1) {
      if (tid < st) sh[tid] += sh[tid + st];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float v = sh[0] / sqrt(float(n_embd));
    const float mag = sqrt(max(fabs(v), 1e-6f));
    const float sign = v > 0 ? 1.0f : (v < 0 ? -1.0f : 0.0f);
    const float gt = 1.0f / (1.0f + exp(-sign * mag));
    if (tid == 0) gate[size_t(tok) * hc + s] = gt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < n_embd; i += tgsize)
      gated[(size_t(tok) * hc + s) * n_embd + i] = value[size_t(tok) * n_embd + i] * gt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Paylaşılan uzman kapısı batched: threadgroup = token
kernel void dot_sigmoid_scale_b(device const float* w [[buffer(0)]], device const float* x [[buffer(1)]],
                                device float* out [[buffer(2)]], constant uint& n [[buffer(3)]],
                                uint tok [[threadgroup_position_in_grid]],
                                uint tid [[thread_position_in_threadgroup]],
                                uint tgsize [[threads_per_threadgroup]]) {
  float sum = 0;
  for (uint i = tid; i < n; i += tgsize) sum += w[i] * x[size_t(tok) * n + i];
  threadgroup float sh[256];
  sh[tid] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tgsize / 2; s > 0; s >>= 1) {
    if (tid < s) sh[tid] += sh[tid + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float sg = 1.0f / (1.0f + exp(-sh[0]));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device float* ot = out + size_t(tok) * n;
  for (uint i = tid; i < n; i += tgsize) ot[i] *= sg;
}

// Tek eleman çözme (ağırlık satırı önbelleği için).
static float dequant_elem(const device uchar* row, uint type, uint j) {
  switch (type) {
    case 0: return ((const device float*)row)[j];
    case 1: return float(((const device half*)row)[j]);
    case 30: return as_type<float>(uint(((const device ushort*)row)[j]) << 16);
    case 8: {
      const device block_q8_0* b = (const device block_q8_0*)row;
      return float(b[j / 32].d) * float(b[j / 32].qs[j % 32]);
    }
    case 20: {
      const device block_iq4_nl* b = (const device block_iq4_nl*)row;
      const uint within = j % 32;
      const uchar q = b[j / 32].qs[within % 16];
      return float(b[j / 32].d) * float(kvalues_iq4nl[within < 16 ? (q & 0xF) : (q >> 4)]);
    }
    case 12: {
      const device block_q4_K* b = (const device block_q4_K*)row;
      const uint e = j % 256;
      const uint c = e / 64, within = e % 64;
      uchar sc, m;
      get_scale_min_k4(c * 2 + (within >= 32 ? 1u : 0u), b[j / 256].scales, &sc, &m);
      const uchar q = b[j / 256].qs[c * 32 + (within % 32)];
      const float nib = float(within < 32 ? (q & 0xF) : (q >> 4));
      return float(b[j / 256].d) * float(sc) * nib - float(b[j / 256].dmin) * float(m);
    }
    case 13: {
      const device block_q5_K* b = (const device block_q5_K*)row;
      const uint e = j % 256;
      const uint c = e / 64, within = e % 64;
      const uint l = within % 32;
      uchar sc, m;
      const uint sn = c * 2 + (within >= 32 ? 1u : 0u);
      get_scale_min_k4(sn, b[j / 256].scales, &sc, &m);
      const uint shift = c * 2 + (within >= 32 ? 1u : 0u);
      const uchar ql = b[j / 256].qs[c * 32 + l];
      const float nib = float((within < 32 ? (ql & 0xF) : (ql >> 4)) + (((b[j / 256].qh[l] >> shift) & 1) * 16));
      return float(b[j / 256].d) * float(sc) * nib - float(b[j / 256].dmin) * float(m);
    }
    case 14: {
      const device block_q6_K* b = (const device block_q6_K*)row;
      const uint e = j % 256;
      const uint n = e / 128, r = e % 128, l = r % 32, seg = r / 32;
      const device block_q6_K* blk = b + j / 256;
      const uchar qbyte = blk->ql[n * 64 + (seg % 2) * 32 + l];
      const uint nib = seg < 2 ? (qbyte & 0xF) : (qbyte >> 4);
      const float v = float(int(nib | (((blk->qh[n * 32 + l] >> (seg * 2)) & 3) << 4)) - 32);
      return float(blk->d) * float(blk->scales[n * 8 + (l / 16) + seg * 2]) * v;
    }
    case 23: {
      const device block_iq4_xs* b = (const device block_iq4_xs*)row;
      const uint e = j % 256;
      const uint ib = e / 32, within = e % 32;
      const device block_iq4_xs* blk = b + j / 256;
      const int ls = int(((blk->scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((blk->scales_h >> (2 * ib)) & 3) << 4));
      const float dl = float(blk->d) * float(ls - 32);
      const uchar q = blk->qs[ib * 16 + (within % 16)];
      return dl * float(kvalues_iq4nl[within < 16 ? (q & 0xF) : (q >> 4)]);
    }
  }
  return 0.0f;
}

// Toplu matmul v2: ağırlık satırı bir kez çözülür (shared), tokenlar oradan çarpılır.
kernel void matmul_rows_dq(device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]],
                           device float* Y [[buffer(2)]], constant uint& in [[buffer(3)]],
                           constant uint& out_rows [[buffer(4)]], constant uint& T [[buffer(5)]],
                           constant uint& etype [[buffer(6)]], constant uint& row_bytes [[buffer(7)]],
                           constant uint& x_stride [[buffer(8)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]],
                           uint tgsize [[threads_per_threadgroup]]) {
  if (row >= out_rows) return;
  const device uchar* wrow = W + size_t(row) * row_bytes;
  threadgroup float wsh[4096];
  for (uint j = tid; j < in; j += tgsize) wsh[j] = dequant_elem(wrow, etype, j);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float sh[256];
  for (uint t = 0; t < T; t++) {
    const device float* xt = X + size_t(t) * x_stride;
    float acc = 0;
    for (uint j = tid; j < in; j += tgsize) acc += wsh[j] * xt[j];
    const float r = tg_reduce(sh, acc, tid, tgsize);
    if (tid == 0) Y[size_t(t) * out_rows + row] = r;
  }
}

// QSA indexer: ham anahtarı önbelleğe yaz
kernel void idx_append(device const float* k [[buffer(0)]], device float* cache [[buffer(1)]],
                       constant uint& idim [[buffer(2)]], constant uint& pos [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
  if (i >= idim) return;
  cache[size_t(pos) * idim + i] = k[i];
}

// QSA indexer: bir grup anahtarı havuzla (ortalama -> norm -> grup başı RoPE)
kernel void idx_pool_one(device const float* kcache [[buffer(0)]], device float* pool [[buffer(1)]],
                         device const float* gamma [[buffer(2)]], constant uint& idim [[buffer(3)]],
                         constant uint& G [[buffer(4)]], constant uint& group [[buffer(5)]],
                         constant uint& n_rot [[buffer(6)]], constant float& freq_base [[buffer(7)]],
                         constant float& eps [[buffer(8)]],
                         uint tid [[thread_position_in_threadgroup]],
                         uint tgsize [[threads_per_threadgroup]]) {
  threadgroup float acc[128];
  for (uint i = tid; i < idim; i += tgsize) {
    float s = 0;
    for (uint t = 0; t < G; t++) s += kcache[(size_t(group * G + t)) * idim + i];
    acc[i] = s / float(G);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sum = 0;
  for (uint i = tid; i < idim; i += tgsize) sum += acc[i] * acc[i];
  threadgroup float sh[256];
  sh[tid] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tgsize / 2; s > 0; s >>= 1) {
    if (tid < s) sh[tid] += sh[tid + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float scale = 1.0f / sqrt(sh[0] / float(idim) + eps);
  const uint nhalf = n_rot / 2;
  for (uint i = tid; i < idim; i += tgsize) {
    float v = acc[i] * scale * gamma[i];
    if (i < n_rot) {
      const uint pair = i < nhalf ? i : i - nhalf;
      const float theta = pow(freq_base, -2.0f * float(pair) / float(n_rot));
      const float angle = float(group * G) * theta;
      const float c = cos(angle), sn = sin(angle);
      if (i < nhalf) {
        v = v * c - acc[i + nhalf] * scale * gamma[i + nhalf] * sn;
      } else {
        v = acc[i - nhalf] * scale * gamma[i - nhalf] * sn + v * c;
      }
    }
    pool[size_t(group) * idim + i] = v;
  }
}

// QSA indexer puanları: threadgroup = grup
kernel void idx_scores(device const float* q [[buffer(0)]], device const float* pool [[buffer(1)]],
                       device float* scores [[buffer(2)]], constant uint& idim [[buffer(3)]],
                       constant uint& ih [[buffer(4)]], constant uint& ngroups [[buffer(5)]],
                       uint tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_position_in_threadgroup]],
                       uint tgsize [[threads_per_threadgroup]]) {
  for (uint g = tg; g < ngroups; g += 512) {
  float acc = 0;
  for (uint h = 0; h < ih; h++) {
    float d = 0;
    for (uint i = tid; i < idim; i += tgsize)
      d += q[h * idim + i] * pool[size_t(g) * idim + i];
    threadgroup float sh[256];
    sh[tid] = d;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tgsize / 2; s > 0; s >>= 1) {
      if (tid < s) sh[tid] += sh[tid + s];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) acc += max(sh[0], 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) scores[g] = acc / sqrt(float(idim));
  }  // grid-stride döngüsü
}

// QSA indexer seçimi: en iyi keep gruplar + kuyruk -> sel token listesi
kernel void idx_select(device const float* scores [[buffer(0)]], device uint* sel [[buffer(1)]],
                       device float* used [[buffer(2)]], constant uint& ngroups [[buffer(3)]],
                       constant uint& keep [[buffer(4)]], constant uint& G [[buffer(5)]],
                       constant uint& pos [[buffer(6)]],
                       uint tid [[thread_position_in_threadgroup]]) {
  if (tid != 0) return;
  for (uint i = 0; i < ngroups; i++) used[i] = 0.0f;
  uint out = 0;
  for (uint s = 0; s < keep; s++) {
    uint best = 0;
    float bv = -1.0f;
    for (uint g = 0; g < ngroups; g++) {
      if (used[g] == 0.0f && scores[g] > bv) { bv = scores[g]; best = g; }
    }
    used[best] = 1.0f;
    for (uint t = 0; t < G; t++) sel[out++] = best * G + t;
  }
  for (uint t = ngroups * G; t <= pos; t++) sel[out++] = t;
}

// Seyrek dikkat: threadgroup = q kafası; sel listesindeki tokenlara bakar.
kernel void attn_sparse(device const float* q [[buffer(0)]], device const float* kcache [[buffer(1)]],
                        device const float* vcache [[buffer(2)]], device float* out [[buffer(3)]],
                        device float* probs [[buffer(9)]], device const uint* sel [[buffer(10)]],
                        constant uint& head_dim [[buffer(4)]], constant uint& kv_dim [[buffer(5)]],
                        constant uint& n_head [[buffer(6)]], constant uint& n_head_kv [[buffer(7)]],
                        constant uint& n_sel [[buffer(8)]],
                        uint h [[threadgroup_position_in_grid]],
                        uint tid [[thread_position_in_threadgroup]],
                        uint tgsize [[threads_per_threadgroup]]) {
  const uint hkv = h / (n_head / n_head_kv);
  const device float* qh = q + h * head_dim;
  device float* ph = probs + size_t(h) * n_sel;
  const float scale = 1.0f / sqrt(float(head_dim));

  threadgroup float sh[256];
  threadgroup float mx[1];
  threadgroup float sm[1];
  float local_max = -INFINITY;
  for (uint ti = tid; ti < n_sel; ti += tgsize) {
    const device float* kt = kcache + size_t(sel[ti]) * kv_dim + hkv * head_dim;
    float s = 0;
    for (uint i = 0; i < head_dim; i++) s += qh[i] * kt[i];
    local_max = max(local_max, s * scale);
  }
  sh[tid] = local_max;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint st = tgsize / 2; st > 0; st >>= 1) {
    if (tid < st) sh[tid] = max(sh[tid], sh[tid + st]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) mx[0] = sh[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float local_sum = 0;
  for (uint ti = tid; ti < n_sel; ti += tgsize) {
    const device float* kt = kcache + size_t(sel[ti]) * kv_dim + hkv * head_dim;
    float s = 0;
    for (uint i = 0; i < head_dim; i++) s += qh[i] * kt[i];
    const float p = exp(s * scale - mx[0]);
    ph[ti] = p;
    local_sum += p;
  }
  sh[tid] = local_sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint st = tgsize / 2; st > 0; st >>= 1) {
    if (tid < st) sh[tid] += sh[tid + st];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) sm[0] = sh[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float inv_sum = 1.0f / sm[0];
  for (uint i = tid; i < head_dim; i += tgsize) {
    float acc = 0;
    for (uint ti = 0; ti < n_sel; ti++)
      acc += ph[ti] * vcache[size_t(sel[ti]) * kv_dim + hkv * head_dim + i];
    out[h * head_dim + i] = acc * inv_sum;
  }
}

// ---- QSA indexer toplu çekirdekleri ----

kernel void idx_append_b(device const float* k [[buffer(0)]], device float* cache [[buffer(1)]],
                         constant uint& idim [[buffer(2)]], constant uint& base_pos [[buffer(3)]],
                         uint idx [[thread_position_in_grid]]) {
  const uint tok = idx / idim;
  const uint i = idx % idim;
  cache[size_t(base_pos + tok) * idim + i] = k[idx];
}

// threadgroup = (token*max_groups + g); token t için ngroups_t = (base_pos+t+1)/G
kernel void idx_scores_b(device const float* q [[buffer(0)]], device const float* pool [[buffer(1)]],
                         device float* scores [[buffer(2)]], constant uint& idim [[buffer(3)]],
                         constant uint& ih [[buffer(4)]], constant uint& base_pos [[buffer(5)]],
                         constant uint& G [[buffer(6)]], constant uint& max_groups [[buffer(7)]],
                         constant uint& grid_width [[buffer(8)]],
                         constant uint& total_items [[buffer(9)]],
                         uint tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_position_in_threadgroup]],
                         uint tgsize [[threads_per_threadgroup]]) {
  for (uint flat = tg; flat < total_items; flat += grid_width) {
  const uint tok = flat / max_groups;
  const uint g = flat % max_groups;
  const uint ngroups = (base_pos + tok + 1) / G;
  if (g < ngroups) {
  const device float* qt = q + size_t(tok) * ih * idim;
  float acc = 0;
  for (uint h = 0; h < ih; h++) {
    float d = 0;
    for (uint i = tid; i < idim; i += tgsize) d += qt[h * idim + i] * pool[size_t(g) * idim + i];
    threadgroup float sh[256];
    sh[tid] = d;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tgsize / 2; s > 0; s >>= 1) {
      if (tid < s) sh[tid] += sh[tid + s];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) acc += max(sh[0], 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) scores[size_t(tok) * max_groups + g] = acc / sqrt(float(idim));
  }
  }  // grid-stride
}

// threadgroup = token; sel adımı = sel_stride
kernel void idx_select_b(device const float* scores [[buffer(0)]], device uint* sel [[buffer(1)]],
                         device float* used [[buffer(2)]], constant uint& max_groups [[buffer(3)]],
                         constant uint& keep [[buffer(4)]], constant uint& G [[buffer(5)]],
                         constant uint& base_pos [[buffer(6)]], constant uint& sel_stride [[buffer(7)]],
                         uint tok [[threadgroup_position_in_grid]],
                         uint tid [[thread_position_in_threadgroup]]) {
  if (tid != 0) return;
  const uint pos = base_pos + tok;
  const uint ngroups = (pos + 1) / G;
  const uint keep_t = min(keep, ngroups);
  const device float* sc = scores + size_t(tok) * max_groups;
  device float* us = used + size_t(tok) * max_groups;
  device uint* sl = sel + size_t(tok) * sel_stride;
  for (uint i = 0; i < ngroups; i++) us[i] = 0.0f;
  uint out = 0;
  for (uint s = 0; s < keep_t; s++) {
    uint best = 0;
    float bv = -1.0f;
    for (uint g = 0; g < ngroups; g++)
      if (us[g] == 0.0f && sc[g] > bv) { bv = sc[g]; best = g; }
    us[best] = 1.0f;
    for (uint t = 0; t < G; t++) sl[out++] = best * G + t;
  }
  for (uint t = ngroups * G; t <= pos; t++) sl[out++] = t;
}

// Seyrek dikkat toplu: threadgroup = token*heads+head
kernel void attn_sparse_b(device const float* q [[buffer(0)]], device const float* kcache [[buffer(1)]],
                          device const float* vcache [[buffer(2)]], device float* out [[buffer(3)]],
                          device float* probs [[buffer(9)]], device const uint* sel [[buffer(10)]],
                          constant uint& head_dim [[buffer(4)]], constant uint& kv_dim [[buffer(5)]],
                          constant uint& n_head [[buffer(6)]], constant uint& n_head_kv [[buffer(7)]],
                          constant uint& sel_stride [[buffer(8)]],
                          constant uint& base_pos [[buffer(11)]],
                          constant uint& G [[buffer(12)]],
                          constant uint& keep_groups [[buffer(13)]],
                          uint tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_position_in_threadgroup]],
                          uint tgsize [[threads_per_threadgroup]]) {
  const uint h = tg % n_head;
  const uint tok = tg / n_head;
  const uint pos = base_pos + tok;
  const uint ngroups = (pos + 1) / G;
  const uint n_sel = min(keep_groups, ngroups) * G + (pos + 1 - ngroups * G);
  const uint hkv = h / (n_head / n_head_kv);
  const device float* qh = q + (size_t(tok) * n_head + h) * head_dim;
  const device uint* sl = sel + size_t(tok) * sel_stride;
  device float* ph = probs + size_t(tg) * sel_stride;
  const float scale = 1.0f / sqrt(float(head_dim));

  threadgroup float sh[256];
  threadgroup float mx[1];
  threadgroup float sm[1];
  float local_max = -INFINITY;
  for (uint ti = tid; ti < n_sel; ti += tgsize) {
    const device float* kt = kcache + size_t(sl[ti]) * kv_dim + hkv * head_dim;
    float s = 0;
    for (uint i = 0; i < head_dim; i++) s += qh[i] * kt[i];
    local_max = max(local_max, s * scale);
  }
  sh[tid] = local_max;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint st = tgsize / 2; st > 0; st >>= 1) {
    if (tid < st) sh[tid] = max(sh[tid], sh[tid + st]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) mx[0] = sh[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float local_sum = 0;
  for (uint ti = tid; ti < n_sel; ti += tgsize) {
    const device float* kt = kcache + size_t(sl[ti]) * kv_dim + hkv * head_dim;
    float s = 0;
    for (uint i = 0; i < head_dim; i++) s += qh[i] * kt[i];
    const float p = exp(s * scale - mx[0]);
    ph[ti] = p;
    local_sum += p;
  }
  sh[tid] = local_sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint st = tgsize / 2; st > 0; st >>= 1) {
    if (tid < st) sh[tid] += sh[tid + st];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) sm[0] = sh[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float inv_sum = 1.0f / sm[0];
  device float* oh = out + (size_t(tok) * n_head + h) * head_dim;
  for (uint i = tid; i < head_dim; i += tgsize) {
    float acc = 0;
    for (uint ti = 0; ti < n_sel; ti++) acc += ph[ti] * vcache[size_t(sl[ti]) * kv_dim + hkv * head_dim + i];
    oh[i] = acc * inv_sum;
  }
}

// MTP eh girdisi kur: eh[s][0..2048)=e_norm, eh[s][2048..4096)=h_norm[s]
kernel void eh_build(device float* eh [[buffer(0)]], device const float* en [[buffer(1)]],
                     device const float* hn [[buffer(2)]], constant uint& n_embd [[buffer(3)]],
                     constant uint& hc [[buffer(4)]], uint idx [[thread_position_in_grid]]) {
  const uint s = idx / (2 * n_embd);
  const uint j = idx % (2 * n_embd);
  if (s >= hc) return;
  eh[idx] = j < n_embd ? en[j] : hn[s * n_embd + (j - n_embd)];
}

// hc down füzyonu: akış RMS ölçeklerini hesapla + gamma uygula + down matvec.
// Threadgroup = bir çıktı satırı. Desteklenen türler: F32(0), Q8_0(8), Q5_K(13).
kernel void hc_down_rms(device const uchar* W [[buffer(0)]], device const float* res [[buffer(1)]],
                        device const float* gamma [[buffer(2)]], device float* out [[buffer(3)]],
                        constant uint& in [[buffer(4)]], constant uint& n_embd [[buffer(5)]],
                        constant uint& hc [[buffer(6)]], constant uint& etype [[buffer(7)]],
                        constant float& eps [[buffer(8)]],
                        uint row [[threadgroup_position_in_grid]],
                        uint tid [[thread_position_in_threadgroup]],
                        uint tgsize [[threads_per_threadgroup]]) {
  threadgroup float scales[4];
  threadgroup float sh[256];
  // akış ölçekleri
  for (uint s = 0; s < hc; s++) {
    float sum = 0;
    for (uint i = tid; i < n_embd; i += tgsize) {
      const float v = res[s * n_embd + i];
      sum += v * v;
    }
    sh[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = tgsize / 2; st > 0; st >>= 1) {
      if (tid < st) sh[tid] += sh[tid + st];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) scales[s] = 1.0f / sqrt(sh[0] / float(n_embd) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  float acc = 0;
  if (etype == 0) {
    const device float* wrow = (const device float*)W + size_t(row) * in;
    for (uint j = tid; j < in; j += tgsize)
      acc += wrow[j] * res[j] * scales[j / n_embd] * gamma[j];
  } else if (etype == 8) {
    const device block_q8_0* wrow = (const device block_q8_0*)W + size_t(row) * (in / 32);
    for (uint b = tid; b < in / 32; b += tgsize) {
      const float d = float(wrow[b].d);
      const uint base = b * 32;
      float s = 0;
      for (uint i = 0; i < 32; i++) {
        const uint j = base + i;
        s += float(wrow[b].qs[i]) * res[j] * scales[j / n_embd] * gamma[j];
      }
      acc += d * s;
    }
  } else if (etype == 13) {
    const device block_q5_K* wrow = (const device block_q5_K*)W + size_t(row) * (in / 256);
    for (uint st = tid; st < (in / 256) * 8; st += tgsize) {
      const uint b = st / 8, s32 = st % 8, c = s32 / 2, nib = s32 & 1;
      const device block_q5_K* blk = wrow + b;
      uchar sc, m;
      get_scale_min_k4(c * 2 + nib, blk->scales, &sc, &m);
      const float d = float(blk->d) * float(sc);
      const float mn = float(blk->dmin) * float(m);
      const device uchar* ql = blk->qs + c * 32;
      const uint shift = s32;
      float sum2 = 0;
      for (uint l = 0; l < 32; l++) {
        const uint j = b * 256 + s32 * 32 + l;
        const float qv = float((nib ? (ql[l] >> 4) : (ql[l] & 0xF)) + (((blk->qh[l] >> shift) & 1) * 16));
        sum2 += (d * qv - mn) * res[j] * scales[j / n_embd] * gamma[j];
      }
      acc += sum2;
    }
  }

  const float r = tg_reduce(sh, acc, tid, tgsize);
  if (tid == 0) out[row] = r;
}

// up matvec füzyonu: x = silu(lo[0..256)/hc) (adım 260); threadgroup 0 inject_w yazar.
kernel void matvec_up_fused(device const uchar* W [[buffer(0)]], device const float* lo [[buffer(1)]],
                            device float* out [[buffer(2)]], device float* inject_w [[buffer(3)]],
                            constant uint& in [[buffer(4)]], constant uint& n_rows [[buffer(5)]],
                            constant uint& etype [[buffer(6)]], constant uint& row_bytes [[buffer(7)]],
                            constant uint& hc [[buffer(8)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint tgsize [[threads_per_threadgroup]]) {
  if (row == 0 && tid < hc) inject_w[tid] = 2.0f / (1.0f + exp(-lo[in + tid] / float(hc)));
  auto xf = [&](uint j) -> float {
    const float v = lo[j] / float(hc);
    return v / (1.0f + exp(-v));
  };
  float acc = 0;
  if (etype == 0) {
    const device float* wrow = (const device float*)W + size_t(row) * in;
    for (uint j = tid; j < in; j += tgsize) acc += wrow[j] * xf(j);
  } else if (etype == 8) {
    const device block_q8_0* wrow = (const device block_q8_0*)W + size_t(row) * (in / 32);
    for (uint b = tid; b < in / 32; b += tgsize) {
      const float d = float(wrow[b].d);
      float s = 0;
      for (uint i = 0; i < 32; i++) s += float(wrow[b].qs[i]) * xf(b * 32 + i);
      acc += d * s;
    }
  } else if (etype == 13) {
    const device block_q5_K* wrow = (const device block_q5_K*)W + size_t(row) * (in / 256);
    for (uint st = tid; st < (in / 256) * 8; st += tgsize) {
      const uint b = st / 8, s32 = st % 8, c = s32 / 2, nib = s32 & 1;
      const device block_q5_K* blk = wrow + b;
      uchar sc, m;
      get_scale_min_k4(c * 2 + nib, blk->scales, &sc, &m);
      const float d = float(blk->d) * float(sc);
      const float mn = float(blk->dmin) * float(m);
      const device uchar* ql = blk->qs + c * 32;
      const uint shift = s32;
      float sum2 = 0;
      for (uint l = 0; l < 32; l++) {
        const uint j = b * 256 + s32 * 32 + l;
        if (j >= in) continue;
        const float qv = float((nib ? (ql[l] >> 4) : (ql[l] & 0xF)) + (((blk->qh[l] >> shift) & 1) * 16));
        sum2 += (d * qv - mn) * xf(j);
      }
      acc += sum2;
    }
  }
  threadgroup float sh[256];
  const float r = tg_reduce(sh, acc, tid, tgsize);
  if (tid == 0) out[row] = r;
}

// a[i] = silu(a[i]) * b[i]
kernel void silu_mul(device float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                     constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= n) return;
  a[i] = (a[i] / (1.0f + exp(-a[i]))) * b[i];
}

// Kafa başına RMSNorm + RoPE füzyonu (yerinde): threadgroup = kafa.
kernel void rms_rope_heads(device float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                           constant uint& head_dim [[buffer(2)]], constant float& eps [[buffer(3)]],
                           constant uint& n_rot [[buffer(4)]], constant uint& pos [[buffer(5)]],
                           constant float& freq_base [[buffer(6)]],
                           uint head [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]],
                           uint tgsize [[threads_per_threadgroup]]) {
  device float* xs = x + head * head_dim;
  float sum = 0;
  for (uint i = tid; i < head_dim; i += tgsize) sum += xs[i] * xs[i];
  threadgroup float sh[256];
  sh[tid] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tgsize / 2; s > 0; s >>= 1) {
    if (tid < s) sh[tid] += sh[tid + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float scale = 1.0f / sqrt(sh[0] / float(head_dim) + eps);
  const uint nhalf = n_rot / 2;
  threadgroup float nbuf[256];
  for (uint i = tid; i < head_dim; i += tgsize) nbuf[i] = xs[i] * scale * w[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < head_dim; i += tgsize) {
    float v = nbuf[i];
    if (i < n_rot) {
      const uint pair = i < nhalf ? i : i - nhalf;
      const float theta = pow(freq_base, -2.0f * float(pair) / float(n_rot));
      const float angle = float(pos) * theta;
      const float c = cos(angle), sn = sin(angle);
      const float other = nbuf[i < nhalf ? i + nhalf : i - nhalf];
      v = i < nhalf ? (v * c - other * sn) : (other * sn + v * c);
    }
    xs[i] = v;
  }
}

// GDN delta füzyonu (tek token): beta/g, lo + ssm_a + dt'den threadgroup içinde hesaplanır.
kernel void gdn_delta_f(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]],
                        device const float* v [[buffer(2)]], device const float* lo [[buffer(3)]],
                        device const float* ssm_a [[buffer(4)]], device const float* dt [[buffer(5)]],
                        device float* state [[buffer(6)]], device float* out [[buffer(7)]],
                        constant uint& kd [[buffer(8)]], constant uint& vd [[buffer(9)]],
                        constant uint& n_k_heads [[buffer(10)]], constant uint& nv [[buffer(11)]],
                        uint hv [[threadgroup_position_in_grid]],
                        uint tid [[thread_position_in_threadgroup]],
                        uint tgsize [[threads_per_threadgroup]]) {
  const uint hk = hv % n_k_heads;
  const device float* qh = q + hk * kd;
  const device float* kh = k + hk * kd;
  const device float* vh = v + hv * vd;
  device float* M = state + size_t(hv) * vd * vd;

  threadgroup float bg[2];
  if (tid == 0) {
    const float a = lo[nv + hv] + dt[hv];
    const float sp = a > 20.0f ? a : log(1.0f + exp(a));
    bg[0] = 1.0f / (1.0f + exp(-lo[hv]));       // beta
    bg[1] = exp(ssm_a[hv] * sp);                 // decay
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float decay = bg[1];
  const float beta = bg[0];

  for (uint i = tid; i < vd * vd; i += tgsize) M[i] *= decay;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup float delta[256];
  for (uint j = tid; j < vd; j += tgsize) {
    float sum = 0;
    for (uint i = 0; i < vd; i++) sum += M[j * vd + i] * kh[i];
    delta[j] = (vh[j] - sum) * beta;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = tid; j < vd; j += tgsize) {
    const float dj = delta[j];
    for (uint i = 0; i < vd; i++) M[j * vd + i] += kh[i] * dj;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float scale = 1.0f / sqrt(float(vd));
  for (uint j = tid; j < vd; j += tgsize) {
    float sum = 0;
    for (uint i = 0; i < vd; i++) sum += M[j * vd + i] * qh[i];
    out[hv * vd + j] = sum * scale;
  }
}

// KV append + decode dikkat füzyonu: threadgroup önce kendi kafasının KV'sini yazar.
kernel void attn_decode_append(device const float* q [[buffer(0)]], device const float* k_new [[buffer(1)]],
                               device const float* v_new [[buffer(2)]], device float* kcache [[buffer(3)]],
                               device float* vcache [[buffer(4)]], device float* out [[buffer(5)]],
                               device float* probs [[buffer(11)]],
                               constant uint& head_dim [[buffer(6)]], constant uint& kv_dim [[buffer(7)]],
                               constant uint& n_head [[buffer(8)]], constant uint& n_head_kv [[buffer(9)]],
                               constant uint& pos [[buffer(10)]],
                               uint h [[threadgroup_position_in_grid]],
                               uint tid [[thread_position_in_threadgroup]],
                               uint tgsize [[threads_per_threadgroup]]) {
  const uint hkv = h / (n_head / n_head_kv);
  for (uint i = tid; i < head_dim; i += tgsize) {
    kcache[size_t(pos) * kv_dim + hkv * head_dim + i] = k_new[hkv * head_dim + i];
    vcache[size_t(pos) * kv_dim + hkv * head_dim + i] = v_new[hkv * head_dim + i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n_kv = pos + 1;
  const device float* qh = q + h * head_dim;
  device float* ph = probs + size_t(h) * n_kv;
  const float scale = 1.0f / sqrt(float(head_dim));

  threadgroup float sh[256];
  threadgroup float mx[1];
  threadgroup float sm[1];
  float local_max = -INFINITY;
  for (uint t = tid; t < n_kv; t += tgsize) {
    const device float* kt = kcache + t * kv_dim + hkv * head_dim;
    float s = 0;
    for (uint i = 0; i < head_dim; i++) s += qh[i] * kt[i];
    local_max = max(local_max, s * scale);
  }
  sh[tid] = local_max;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint st = tgsize / 2; st > 0; st >>= 1) {
    if (tid < st) sh[tid] = max(sh[tid], sh[tid + st]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) mx[0] = sh[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float local_sum = 0;
  for (uint t = tid; t < n_kv; t += tgsize) {
    const device float* kt = kcache + t * kv_dim + hkv * head_dim;
    float s = 0;
    for (uint i = 0; i < head_dim; i++) s += qh[i] * kt[i];
    const float p = exp(s * scale - mx[0]);
    ph[t] = p;
    local_sum += p;
  }
  sh[tid] = local_sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint st = tgsize / 2; st > 0; st >>= 1) {
    if (tid < st) sh[tid] += sh[tid + st];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) sm[0] = sh[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float inv_sum = 1.0f / sm[0];
  for (uint i = tid; i < head_dim; i += tgsize) {
    float acc = 0;
    for (uint t = 0; t < n_kv; t++) acc += ph[t] * vcache[t * kv_dim + hkv * head_dim + i];
    out[h * head_dim + i] = acc * inv_sum;
  }
}

// GDN çıkışı füzyonu: xhat = RMSNorm(x,vd)*gamma*sigmoid(z) ile ssm_out matvec.
// Threadgroup = çıktı satırı. Türler: F32(0), Q8_0(8).
kernel void matvec_gdnout(device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]],
                          device const float* z [[buffer(2)]], device const float* gamma [[buffer(3)]],
                          device float* out [[buffer(4)]], constant uint& in [[buffer(5)]],
                          constant uint& vd [[buffer(6)]], constant uint& nv [[buffer(7)]],
                          constant uint& etype [[buffer(8)]], constant float& eps [[buffer(9)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint tid [[thread_position_in_threadgroup]],
                          uint tgsize [[threads_per_threadgroup]]) {
  threadgroup float scales[32];
  threadgroup float sh[256];
  for (uint h = 0; h < nv; h++) {
    float sum = 0;
    for (uint i = tid; i < vd; i += tgsize) {
      const float v = x[h * vd + i];
      sum += v * v;
    }
    sh[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tgsize / 2; s > 0; s >>= 1) {
      if (tid < s) sh[tid] += sh[tid + s];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) scales[h] = 1.0f / sqrt(sh[0] / float(vd) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  auto xf = [&](uint j) -> float {
    const uint h = j / vd;
    const float zi = 1.0f / (1.0f + exp(-z[j]));
    return x[j] * scales[h] * gamma[j % vd] * zi;
  };
  float acc = 0;
  if (etype == 0) {
    const device float* wrow = (const device float*)W + size_t(row) * in;
    for (uint j = tid; j < in; j += tgsize) acc += wrow[j] * xf(j);
  } else if (etype == 8) {
    const device block_q8_0* wrow = (const device block_q8_0*)W + size_t(row) * (in / 32);
    for (uint b = tid; b < in / 32; b += tgsize) {
      const float d = float(wrow[b].d);
      float s = 0;
      for (uint i = 0; i < 32; i++) s += float(wrow[b].qs[i]) * xf(b * 32 + i);
      acc += d * s;
    }
  }
  const float r = tg_reduce(sh, acc, tid, tgsize);
  if (tid == 0) out[row] = r;
}

// Paralel top-k seçimi: puanlar shared'e yüklenir, her turda kooperatif maksimum bulunur.
kernel void idx_select_par(device const float* scores [[buffer(0)]], device uint* sel [[buffer(1)]],
                           constant uint& ngroups [[buffer(2)]], constant uint& keep [[buffer(3)]],
                           constant uint& G [[buffer(4)]], constant uint& pos [[buffer(5)]],
                           uint tid [[thread_position_in_threadgroup]],
                           uint tgsize [[threads_per_threadgroup]]) {
  threadgroup float sc[2048];
  threadgroup uint usd[2048];
  for (uint i = tid; i < ngroups; i += tgsize) { sc[i] = scores[i]; usd[i] = 0; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup uint best_g[1];
  threadgroup float best_v[1];
  uint out = 0;
  const uint keep_t = min(keep, ngroups);
  for (uint r = 0; r < keep_t; r++) {
    float loc = -INFINITY;
    uint locg = 0;
    for (uint g = tid; g < ngroups; g += tgsize) {
      if (!usd[g] && sc[g] > loc) { loc = sc[g]; locg = g; }
    }
    threadgroup float shv[256];
    threadgroup uint shg[256];
    shv[tid] = loc; shg[tid] = locg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tgsize / 2; s > 0; s >>= 1) {
      if (tid < s && (shv[tid + s] > shv[tid] || (shv[tid + s] == shv[tid] && shg[tid + s] < shg[tid]))) {
        shv[tid] = shv[tid + s]; shg[tid] = shg[tid + s];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) { best_g[0] = shg[0]; best_v[0] = shv[0]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      usd[best_g[0]] = 1;
      for (uint t = 0; t < G; t++) sel[out + t] = best_g[0] * G + t;
    }
    out += G;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) {
    for (uint t = ngroups * G; t <= pos; t++) sel[out++] = t;
  }
}

// Paralel top-k seçimi, batched: threadgroup = token.
kernel void idx_select_b_par(device const float* scores [[buffer(0)]], device uint* sel [[buffer(1)]],
                             device float* used [[buffer(2)]], constant uint& max_groups [[buffer(3)]],
                             constant uint& keep [[buffer(4)]], constant uint& G [[buffer(5)]],
                             constant uint& base_pos [[buffer(6)]], constant uint& sel_stride [[buffer(7)]],
                             uint tok [[threadgroup_position_in_grid]],
                             uint tid [[thread_position_in_threadgroup]],
                             uint tgsize [[threads_per_threadgroup]]) {
  const uint pos = base_pos + tok;
  const uint ngroups = (pos + 1) / G;
  const device float* sc = scores + size_t(tok) * max_groups;
  device float* us = used + size_t(tok) * max_groups;
  device uint* sl = sel + size_t(tok) * sel_stride;
  const uint keep_t = min(keep, ngroups);
  if (ngroups > 2048) {
    // seri yol (büyük bağlamlarda nadir)
    if (tid != 0) return;
    for (uint i = 0; i < ngroups; i++) us[i] = 0.0f;
    uint out = 0;
    for (uint r = 0; r < keep_t; r++) {
      uint best = 0;
      float bv = -1.0f;
      for (uint g = 0; g < ngroups; g++)
        if (us[g] == 0.0f && sc[g] > bv) { bv = sc[g]; best = g; }
      us[best] = 1.0f;
      for (uint t = 0; t < G; t++) sl[out++] = best * G + t;
    }
    for (uint t = ngroups * G; t <= pos; t++) sl[out++] = t;
    return;
  }
  threadgroup float shs[2048];
  threadgroup uint usd[2048];
  for (uint i = tid; i < ngroups; i += tgsize) { shs[i] = sc[i]; usd[i] = 0; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup uint best_g[1];
  uint out = 0;
  for (uint r = 0; r < keep_t; r++) {
    float loc = -INFINITY;
    uint locg = 0;
    for (uint g = tid; g < ngroups; g += tgsize)
      if (!usd[g] && shs[g] > loc) { loc = shs[g]; locg = g; }
    threadgroup float shv[256];
    threadgroup uint shg[256];
    shv[tid] = loc; shg[tid] = locg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tgsize / 2; s > 0; s >>= 1) {
      if (tid < s && (shv[tid + s] > shv[tid] || (shv[tid + s] == shv[tid] && shg[tid + s] < shg[tid]))) {
        shv[tid] = shv[tid + s]; shg[tid] = shg[tid + s];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) best_g[0] = shg[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      usd[best_g[0]] = 1;
      for (uint t = 0; t < G; t++) sl[out + t] = best_g[0] * G + t;
    }
    out += G;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) {
    for (uint t = ngroups * G; t <= pos; t++) sl[out++] = t;
  }
}

// Paralel top-k seçimi (büyük ngroups): puanlar global bellekten taranır.
kernel void idx_select_par2(device const float* scores [[buffer(0)]], device uint* sel [[buffer(1)]],
                            device float* used [[buffer(2)]], constant uint& ngroups [[buffer(3)]],
                            constant uint& keep [[buffer(4)]], constant uint& G [[buffer(5)]],
                            constant uint& pos [[buffer(6)]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint tgsize [[threads_per_threadgroup]]) {
  if (tid == 0) {
    for (uint i = 0; i < ngroups; i++) used[i] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup uint best_g[1];
  uint out = 0;
  const uint keep_t = min(keep, ngroups);
  for (uint r = 0; r < keep_t; r++) {
    float loc = -INFINITY;
    uint locg = 0;
    for (uint g = tid; g < ngroups; g += tgsize) {
      if (used[g] == 0.0f && scores[g] > loc) { loc = scores[g]; locg = g; }
    }
    threadgroup float shv[256];
    threadgroup uint shg[256];
    shv[tid] = loc; shg[tid] = locg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tgsize / 2; s > 0; s >>= 1) {
      if (tid < s && (shv[tid + s] > shv[tid] || (shv[tid + s] == shv[tid] && shg[tid + s] < shg[tid]))) {
        shv[tid] = shv[tid + s]; shg[tid] = shg[tid + s];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) best_g[0] = shg[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      used[best_g[0]] = 1.0f;
      for (uint t = 0; t < G; t++) sel[out + t] = best_g[0] * G + t;
    }
    out += G;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) {
    for (uint t = ngroups * G; t <= pos; t++) sel[out++] = t;
  }
}
