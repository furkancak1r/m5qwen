// qwen4exp (Qwen3.8-Flash-Next) CPU referans ileri geçişi.
// Matematik, llama.cpp'deki başvuru uygulamasının birebir portudur; hiçbir
// çalışma zamanı bağımlılığı yoktur.
#include "qwen4.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <chrono>
#include <thread>
#include <sys/mman.h>
#include <cstring>
#include <cstdlib>
#include <stdexcept>

#include "gpu.hpp"
#include "gpu_graph.hpp"
#include "gpu_ops.hpp"
#include "ops.hpp"
#include "quant.hpp"

namespace m5qwen {

bool idx_enabled() {
  static const bool off = std::getenv("M5Q_NOIDX") != nullptr;
  return !off;
}

namespace {

void rms_norm_weighted(const float* x, const float* w, float* out, int n, float eps) {
  double sum = 0;
  for (int i = 0; i < n; i++) sum += double(x[i]) * x[i];
  const float scale = 1.0f / std::sqrt(float(sum / n) + eps);
  for (int i = 0; i < n; i++) out[i] = x[i] * scale * w[i];
}

float sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float siluf(float x) { return x / (1.0f + std::exp(-x)); }

// L2 normalizasyonu; ölçeği döner.
float l2_norm_inplace(float* x, int n, float eps) {
  double sum = 0;
  for (int i = 0; i < n; i++) sum += double(x[i]) * x[i];
  const float scale = 1.0f / std::sqrt(std::max(float(sum), eps));
  for (int i = 0; i < n; i++) x[i] *= scale;
  return scale;
}

const float* f32_data(const TensorRef& t) {
  if (t.type() != 0) throw std::runtime_error("f32 bekleniyordu: " + t.name());
  return reinterpret_cast<const float*>(t.data);
}

// Kademeli (dilated) nedensel derinlik-bazlı evrişim, tek adım:
// out[c] = sum_k w[k][c] * padded[hist - (K-1-k)*dil][c]; geçmiş yerinde güncellenir.
void conv_step(const float* w, float* history, int hist, int kern, int dil, int channels,
               const float* x, float* out) {
  auto at = [&](int t) -> const float* { return t < hist ? history + size_t(t) * channels : x; };
  for (int c = 0; c < channels; c++) out[c] = 0;
  for (int k = 0; k < kern; k++) {
    const float* src = at(hist - (kern - 1 - k) * dil);
    for (int c = 0; c < channels; c++) out[c] += w[size_t(c) * kern + k] * src[c];
  }
  if (hist > 0) {
    std::memmove(history, history + channels, size_t(hist - 1) * channels * sizeof(float));
    std::memcpy(history + size_t(hist - 1) * channels, x, size_t(channels) * sizeof(float));
  }
}

std::vector<float> flatten_f32(const TensorRef& t) {
  std::vector<float> out(t.elements());
  const uint64_t rows = t.info->dims.size() > 1 ? t.ne(1) : 1;
  const uint64_t row = t.info->dims.size() > 1 ? t.ne(0) : t.elements();
  for (uint64_t r = 0; r < rows; r++) dequant_row(t, r, out.data() + r * row);
  return out;
}

// [in, ffn, expert] düzenindeki uzman ağırlığının e. dilimi: y[ffn] = W_e x.
void matvec_expert(const TensorRef& w, uint64_t e, const float* x, float* y) {
  if (call_matvec_expert_hook(w, e, x, y)) return;
  const uint64_t in = w.ne(0), ffn = w.ne(1);
  const uint64_t rb = tensor_bytes(w.type(), in);
  const uint8_t* p = w.data + e * ffn * rb;
  for (uint64_t o = 0; o < ffn; o++, p += rb) y[o] = dot_row(p, w.type(), x, int64_t(in));
}

}  // namespace

struct Qwen4Model::Layer {
  bool recurrent = false;
  // hiper bağlantılar
  const TensorRef* hc_attn_norm = nullptr;
  const TensorRef* hc_attn_down_inject = nullptr;
  const TensorRef* hc_attn_up = nullptr;
  const TensorRef* hc_ffn_norm = nullptr;
  const TensorRef* hc_ffn_down_inject = nullptr;
  const TensorRef* hc_ffn_up = nullptr;
  // SSM / delta-net
  const TensorRef* wqkv_gate = nullptr;
  const TensorRef* ssm_beta_alpha = nullptr;
  const TensorRef* ssm_conv1d = nullptr;
  const TensorRef* ssm_dt = nullptr;
  const TensorRef* ssm_a = nullptr;
  const TensorRef* ssm_norm = nullptr;
  const TensorRef* ssm_out = nullptr;
  // tam dikkat
  const TensorRef* wq = nullptr;
  const TensorRef* wk = nullptr;
  const TensorRef* wv = nullptr;
  const TensorRef* wo = nullptr;
  const TensorRef* q_norm = nullptr;
  const TensorRef* k_norm = nullptr;
  const TensorRef* idx_q = nullptr;
  const TensorRef* idx_k = nullptr;
  const TensorRef* idx_qn = nullptr;
  const TensorRef* idx_kn = nullptr;
  // MoE
  const TensorRef* ffn_gate_inp = nullptr;
  const TensorRef* ffn_gate_inp_shexp = nullptr;
  const TensorRef* ffn_gate_exps = nullptr;
  const TensorRef* ffn_up_exps = nullptr;
  const TensorRef* ffn_down_exps = nullptr;
  const TensorRef* ffn_gate_shexp = nullptr;
  const TensorRef* ffn_up_shexp = nullptr;
  const TensorRef* ffn_down_shexp = nullptr;
  // PLE
  const TensorRef* ple_key = nullptr;
  const TensorRef* ple_value = nullptr;
  const TensorRef* ple_norm_key = nullptr;
  const TensorRef* ple_norm_query = nullptr;
  const TensorRef* ple_norm_conv = nullptr;
  const TensorRef* ple_conv1d = nullptr;
  std::vector<float> ple_conv_w;  // [kern][hc_dim], float
};

struct Qwen4Model::Impl {
  TensorStore store;
  ModelConfig cfg;
  uint32_t n_ctx = 0;
  uint32_t n_layer = 0;  // ana model (nextn hariç)
  uint32_t hc = 0, E = 0, hc_dim = 0, hc_lr = 0;
  uint32_t ssm_kd = 0, ssm_vd = 0, ssm_nk = 0, ssm_nv = 0;
  uint32_t n_head = 0, n_head_kv = 0, head_dim = 0, q_dim = 0, kv_dim = 0;
  uint32_t n_expert = 0, n_used = 0, n_ff = 0, n_ff_shexp = 0;
  uint32_t vocab = 0;
  bool gpu_path = false;  // forward_gpu kullan
  bool vgroup = false;   // q/k kafa eşlemesi: gruplu (//) yerine tiled (%)
  bool nople = false;    // PLE'yi kapat (tanı)

  std::vector<Layer> layers;
  std::vector<uint64_t> exp_counts;  // [n_layer][n_expert], CPU yolu
  Layer mtp;  // blk.40 (nextn) katmanı; ana döngüde kullanılmaz
  std::vector<float> h_last;  // son ana katmanın hc artığı (MTP girdisi)
  std::vector<float> mtp_logits;
  std::vector<std::vector<float>> gdn_conv;
  std::vector<std::vector<float>> gdn_s;
  std::vector<std::vector<float>> kv_k, kv_v;
  std::vector<std::vector<float>> idx_kv;  // indexer ham anahtarları [n_ctx][128]
  std::vector<float> ple_conv;
  uint32_t ple_prev[2] = {0, 0};

  // çalışma tamponları
  std::vector<float> res, xn, mixed, inject, inject_post, gate, lo, branch, logits;
  // Son GPU toplu prefill parçasının konum-başına logitleri (T*vocab).
  std::vector<float> batch_logits;
  // Spekülatif doğrulama snapshot'ları (yalnız spec kullanır).
  bool spec_snap_on = false;
  uint32_t spec_snap_T = 0;
  std::vector<GpuBuffer> spec_snap_s, spec_snap_conv;
  GpuBuffer spec_snap_ple;
  GdnSnapshot spec_cpu_snap;
  std::vector<float> qkv, z, beta, alpha, g, qbuf, kbuf, vbuf, attn_out, scores, conv_scratch;
  std::vector<float> ple_emb, ple_key, ple_value, ple_query, ple_gated, ple_norm, conv_out;
  std::vector<float> ffn_h, moe_out, shexp, probs, expert_w;

  // GPU yolu durumu
  struct GpuLayerState {
    GpuBuffer conv, s, kv_k, kv_v;
    GpuBuffer idx_kv, idx_pool;  // QSA indexer ham/ havuzlanmış anahtarlar
  };
  struct GpuState {
    std::unique_ptr<GpuGraph> graph;
    std::vector<GpuLayerState> layers;
    GpuBuffer res, xn, mixed, lo, gate, inject_w, branch, logits;
    GpuBuffer qkv, conv_out, q, z, k, v, o, attn_o, qgate, beta, g;
    GpuBuffer router, idx, w, h, part, shexp1, shexp2, shexp_out, sg, scores;
    GpuBuffer ik, iq, iscores, sel, iused;  // indexer çalışma tamponları
    std::vector<GpuBuffer> sg_w;
    GpuBuffer ple_emb, ple_key, ple_value, ple_query, ple_gated, ple_gatev, ple_norm, ple_convout, ple_convw, ple_conv_hist;
    // toplu prefill tamponları [kChunk][dim]
    GpuBuffer res_b, xn_b, mixed_b, lo_b, lo256_b, ba_b, gate_b, injectw_b, branch_b, logits_b;
    GpuBuffer qkv_b, conv_b, q_b, z_b, k_b, v_b, o_b, attn_o_b, qgate_b, beta_b, g_b;
    GpuBuffer router_b, idx_b, w_b, h_b, part_b, shexp1_b, shexp2_b, shexpout_b;
    GpuBuffer ple_emb_b, ple_key_b, ple_value_b, ple_query_b, ple_gated_b, ple_gatev_b, ple_norm_b,
        ple_convout_b, scores_b;
    GpuBuffer ik_b, iq_b, iscores_b, sel_b, iused_b, sprobs_b;  // toplu indexer
    GpuBuffer mtp_res, mtp_eh, hb;  // MTP taslak durumu
  };
  std::unique_ptr<GpuState> gpu;
  void init_gpu();
  void gpu_reset();
  void hc_mix_b(GpuGraph& G, const TensorRef& w_norm, const TensorRef& w_down_inject,
                const TensorRef& w_up, bool want_inject, uint32_t tokens);
  void prefill_gpu_batched(const std::vector<uint32_t>& chunk, uint32_t start_pos);
  static uint32_t kChunkVal() {
    static uint32_t v = [] {
      const char* e = std::getenv("M5Q_CHUNK");
      uint32_t n = e ? uint32_t(std::atoi(e)) : 32;
      return std::clamp<uint32_t>(n, 1, 128);
    }();
    return v;
  }
  static constexpr uint32_t kChunk = 32;  // (ayrıca kChunkVal eng. ile değişir)
  void mtp_forward_gpu(uint32_t token, uint32_t pos, const float* h_in, float* h_out, float* logits_out);
  void hc_mix_gpu(GpuGraph& G, const GpuBuffer& res_in, const TensorRef& w_norm,
                  const TensorRef& w_down_inject, const TensorRef& w_up, bool want_inject);

  const TensorRef* head_norm = nullptr;
  const TensorRef* head_down = nullptr;
  const TensorRef* head_up = nullptr;
  const TensorRef* out_w = nullptr;
  const TensorRef* tok_embd = nullptr;
  const TensorRef* ple_table = nullptr;

  // ---- hiper bağlantı ----
  void hc_mix(const TensorRef& w_norm, const TensorRef& w_down_inject, const TensorRef& w_up,
              const float* res_in, float* mixed_out, float* inject_out) {
    for (uint32_t s = 0; s < hc; s++)
      rms_norm_weighted(res_in + s * E, f32_data(w_norm) + s * E, xn.data() + s * E, int(E), cfg.rms_eps);
    matvec(w_down_inject, xn.data(), lo.data());  // [hc_lr + hc]
    if (inject_out != nullptr) std::memcpy(inject_out, lo.data() + hc_lr, hc * sizeof(float));
    for (uint32_t i = 0; i < hc_lr; i++) lo[i] = siluf(lo[i] / float(hc));
    matvec(w_up, lo.data(), gate.data());  // [hc_dim]
    for (uint32_t i = 0; i < hc_dim; i++) gate[i] = sigmoidf(gate[i]) * xn[i];
    for (uint32_t i = 0; i < E; i++) {
      float m = gate[i];
      for (uint32_t s = 1; s < hc; s++) m += gate[s * E + i];
      mixed_out[i] = m / float(hc);
    }
  }

  bool w_one = false;

  void hc_combine(float* res_inout, const float* block_out, const float* inject_in) {
    for (uint32_t s = 0; s < hc; s++) {
      const float w = w_one ? 1.0f : 2.0f * sigmoidf(inject_in[s] / float(hc));
      inject_post[s] = w;
      float* r = res_inout + s * E;
      for (uint32_t i = 0; i < E; i++) r[i] += block_out[i] * w;
    }
  }

  // ---- PLE ----
  // Token için n-gram hash satırlarını hesaplar ve geçmişi günceller.
  void ple_rows(uint32_t token, std::vector<uint32_t>& rows) {
    const uint32_t n_heads = (cfg.ple_ngram_size - 1) * cfg.ple_heads_per_ngram;
    const uint32_t per_gram = cfg.ple_heads_per_ngram;
    const uint32_t eos = cfg.ple_eos_token_id;
    rows.resize(n_heads);
    uint32_t ctx[3] = {token, 0, 0};
    const uint32_t prev[2] = {ple_prev[1], ple_prev[0]};  // prev[0]=t-1, prev[1]=t-2
    bool cut = false;
    for (uint32_t s = 1; s < cfg.ple_ngram_size; s++) {
      const uint32_t t = prev[s - 1];
      if (cut || t == eos) cut = true;
      ctx[s] = cut ? eos : t;
    }
    for (uint32_t n = 2; n <= cfg.ple_ngram_size; n++) {
      uint64_t mixed = uint64_t(ctx[0]) * uint64_t(cfg.ple_layer_multipliers[0]);
      for (uint32_t j = 1; j < n; j++) mixed ^= uint64_t(ctx[j]) * uint64_t(cfg.ple_layer_multipliers[j]);
      const uint32_t base = (n - 2) * per_gram;
      for (uint32_t g = 0; g < per_gram; g++) {
        const uint32_t h = base + g;
        rows[h] = uint32_t(mixed % cfg.ple_head_vocab_sizes[h] + cfg.ple_head_offsets[h]);
      }
    }
    ple_prev[0] = ple_prev[1];
    ple_prev[1] = token;
  }

  void ple(const Layer& L, uint32_t token, float* res_io) {
    const char* dump_dir = std::getenv("M5Q_DUMP");
  auto dumpf = [&](const char* tag, const float* p, uint32_t n) {
    if (dump_dir == nullptr) return;
    FILE* f = std::fopen((std::string(dump_dir) + "/" + tag + ".f32").c_str(), "wb");
    if (f != nullptr) { std::fwrite(p, sizeof(float), n, f); std::fclose(f); }
  };
  const uint32_t n_heads = (cfg.ple_ngram_size - 1) * cfg.ple_heads_per_ngram;
    const uint32_t dim = cfg.embed_per_layer_input;

    std::vector<uint32_t> rows;
    ple_rows(token, rows);
    for (uint32_t h = 0; h < n_heads; h++)
      dequant_row(*ple_table, rows[h], ple_emb.data() + size_t(h) * dim);

    if (std::getenv("M5Q_DUMP")) {
      FILE* f = std::fopen((std::string(std::getenv("M5Q_DUMP")) + "/ple_emb.f32").c_str(), "wb");
      std::fwrite(ple_emb.data(), sizeof(float), ple_emb.size(), f); std::fclose(f);
    }
    matvec(*L.ple_key, ple_emb.data(), ple_key.data());
    matvec(*L.ple_value, ple_emb.data(), ple_value.data());

    dumpf("ple_value", ple_value.data(), E);
    for (uint32_t s = 0; s < hc; s++) {
      rms_norm_weighted(ple_key.data() + s * E, f32_data(*L.ple_norm_key) + s * E, ple_key.data() + s * E,
                        int(E), cfg.rms_eps);
      rms_norm_weighted(res_io + s * E, f32_data(*L.ple_norm_query) + s * E, ple_query.data() + s * E,
                        int(E), cfg.rms_eps);
    }
    dumpf("ple_key", ple_key.data(), hc_dim);
    dumpf("ple_query", ple_query.data(), hc_dim);
    for (uint32_t s = 0; s < hc; s++) {
      double sum = 0;
      for (uint32_t i = 0; i < E; i++) sum += double(ple_key[s * E + i]) * ple_query[s * E + i];
      const float v = float(sum) / std::sqrt(float(E));
      const float mag = std::sqrt(std::max(std::fabs(v), 1e-6f));
      const float sign = v > 0 ? 1.0f : (v < 0 ? -1.0f : 0.0f);
      const float gt = sigmoidf(sign * mag);
      for (uint32_t i = 0; i < E; i++) ple_gated[s * E + i] = ple_value[i] * gt;
    }
    for (uint32_t s = 0; s < hc; s++)
      rms_norm_weighted(ple_gated.data() + s * E, f32_data(*L.ple_norm_conv) + s * E, ple_norm.data() + s * E,
                        int(E), cfg.rms_eps);

    conv_step(L.ple_conv_w.data(), ple_conv.data(), int((cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size),
              int(cfg.ple_conv_kernel), int(cfg.ple_ngram_size), int(hc_dim), ple_norm.data(), conv_out.data());
    dumpf("ple_gated", ple_gated.data(), hc_dim);
    dumpf("ple_norm", ple_norm.data(), hc_dim);
    dumpf("ple_conv_raw", conv_out.data(), hc_dim);
    for (uint32_t i = 0; i < hc_dim; i++) res_io[i] += ple_gated[i] + siluf(conv_out[i]);
  }

  // ---- Gated DeltaNet ----
  void gdn(const Layer& L, uint32_t il, const float* x, float* out) {
    const uint32_t kd = ssm_kd, vd = ssm_vd, nk = ssm_nk, nv = ssm_nv;
    const uint32_t key_dim = kd * nk, value_dim = vd * nv;
    const uint32_t conv_channels = key_dim * 2 + value_dim;

    matvec(*L.wqkv_gate, x, qkv.data());
    std::memcpy(z.data(), qkv.data() + conv_channels, value_dim * sizeof(float));

    matvec(*L.ssm_beta_alpha, x, lo.data());  // [2*nv] = beta(nv) + alfa(nv)
    for (uint32_t h = 0; h < nv; h++) {
      beta[h] = sigmoidf(lo[h]);
      const float a = lo[nv + h] + f32_data(*L.ssm_dt)[h];
      const float sp = a > 20.0f ? a : std::log1p(std::exp(a));
      g[h] = f32_data(*L.ssm_a)[h] * sp;
    }

    conv_step(f32_data(*L.ssm_conv1d), gdn_conv[il].data(), int(cfg.ssm_conv_kernel - 1),
              int(cfg.ssm_conv_kernel), 1, int(conv_channels), qkv.data(), conv_scratch.data());
    for (uint32_t i = 0; i < conv_channels; i++) qkv[i] = siluf(conv_scratch[i]);

    std::memcpy(qbuf.data(), qkv.data(), key_dim * sizeof(float));
    std::memcpy(kbuf.data(), qkv.data() + key_dim, key_dim * sizeof(float));
    std::memcpy(vbuf.data(), qkv.data() + 2 * key_dim, value_dim * sizeof(float));
    for (uint32_t h = 0; h < nk; h++) l2_norm_inplace(qbuf.data() + h * kd, int(kd), 1e-6f);
    for (uint32_t h = 0; h < nk; h++) l2_norm_inplace(kbuf.data() + h * kd, int(kd), 1e-6f);

    float* S = gdn_s[il].data();
    const float scale = 1.0f / std::sqrt(float(vd));
    for (uint32_t hv = 0; hv < nv; hv++) {
      const uint32_t hk = vgroup ? hv / (nv / nk) : hv % nk;
      const float* q = qbuf.data() + hk * kd;
      const float* k = kbuf.data() + hk * kd;
      const float* v = vbuf.data() + hv * vd;
      float* M = S + size_t(hv) * vd * vd;
      const float decay = std::exp(g[hv]);
      for (uint32_t i = 0; i < vd * vd; i++) M[i] *= decay;
      float delta[256];
      for (uint32_t j = 0; j < vd; j++) {
        const float* row = M + size_t(j) * vd;
        float sum = 0;
        for (uint32_t i = 0; i < vd; i++) sum += row[i] * k[i];
        delta[j] = (v[j] - sum) * beta[hv];
      }
      for (uint32_t j = 0; j < vd; j++) {
        float* row = M + size_t(j) * vd;
        const float dj = delta[j];
        for (uint32_t i = 0; i < vd; i++) row[i] += k[i] * dj;
      }
      float* oh = attn_out.data() + hv * vd;
      for (uint32_t j = 0; j < vd; j++) {
        const float* row = M + size_t(j) * vd;
        float sum = 0;
        for (uint32_t i = 0; i < vd; i++) sum += row[i] * q[i];
        oh[j] = sum * scale;
      }
    }

    for (uint32_t hv = 0; hv < nv; hv++) {
      float* oh = attn_out.data() + hv * vd;
      rms_norm_weighted(oh, f32_data(*L.ssm_norm), oh, int(vd), cfg.rms_eps);
      for (uint32_t i = 0; i < vd; i++) oh[i] *= sigmoidf(z[hv * vd + i]);
    }
    matvec(*L.ssm_out, attn_out.data(), out);
    if (std::getenv("M5Q_DUMP")) {
      FILE* f = std::fopen((std::string(std::getenv("M5Q_DUMP")) + "/gdn_state_" + std::to_string(il) + ".f32").c_str(), "wb");
      if (f != nullptr) { std::fwrite(gdn_s[il].data(), sizeof(float), gdn_s[il].size(), f); std::fclose(f); }
    }
  }

  // ---- tam dikkat (GQA + q|kapı) ----
  void rope(float* x, uint32_t n_heads_, uint32_t pos) {
    const uint32_t nrot = cfg.rope_dim;
    for (uint32_t h = 0; h < n_heads_; h++) {
      float* v = x + h * head_dim;
      for (uint32_t i = 0; i < nrot / 2; i++) {
        const float theta = std::pow(cfg.rope_freq_base, -2.0f * float(i) / float(nrot));
        const float angle = float(pos) * theta;
        const float c = std::cos(angle), s = std::sin(angle);
        const float a = v[i], b = v[i + nrot / 2];
        v[i] = a * c - b * s;
        v[i + nrot / 2] = a * s + b * c;
      }
    }
  }

  // Verilen kafa boyutuyla RoPE (indexer için).
  void rope_h(float* x, uint32_t heads, uint32_t hd_, uint32_t pos_) {
    const uint32_t nrot = cfg.rope_dim;
    for (uint32_t h = 0; h < heads; h++) {
      float* v = x + h * hd_;
      for (uint32_t i = 0; i < nrot / 2; i++) {
        const float theta = std::pow(cfg.rope_freq_base, -2.0f * float(i) / float(nrot));
        const float angle = float(pos_) * theta;
        const float c = std::cos(angle), sn = std::sin(angle);
        const float a = v[i], b = v[i + nrot / 2];
        v[i] = a * c - b * sn;
        v[i + nrot / 2] = a * sn + b * c;
      }
    }
  }

  void attention(const Layer& L, uint32_t il, uint32_t pos, const float* x, float* out) {
    const uint32_t hd = head_dim;
    const char* dump_dir = std::getenv("M5Q_DUMP");
    auto dumpf = [&](const char* tag, const float* p, uint32_t n) {
      if (dump_dir == nullptr) return;
      FILE* f = std::fopen((std::string(dump_dir) + "/" + tag + ".f32").c_str(), "wb");
      if (f != nullptr) { std::fwrite(p, sizeof(float), n, f); std::fclose(f); }
    };
    // q ve kapı: kafa başına [q(256) | kapı(256)]
    matvec(*L.wq, x, gate.data());  // [2*q_dim]
    for (uint32_t h = 0; h < n_head; h++) {
      std::memcpy(attn_out.data() + h * hd, gate.data() + h * 2 * hd, hd * sizeof(float));
      std::memcpy(z.data() + h * hd, gate.data() + h * 2 * hd + hd, hd * sizeof(float));
    }
    for (uint32_t h = 0; h < n_head; h++)
      rms_norm_weighted(attn_out.data() + h * hd, f32_data(*L.q_norm), attn_out.data() + h * hd, int(hd), cfg.rms_eps);

    dumpf((std::string("attn_q_normed_") + std::to_string(il)).c_str(), attn_out.data(), q_dim);
    dumpf((std::string("attn_z_") + std::to_string(il)).c_str(), z.data(), q_dim);
    matvec(*L.wk, x, kbuf.data());  // [kv_dim]
    matvec(*L.wv, x, vbuf.data());
    for (uint32_t h = 0; h < n_head_kv; h++)
      rms_norm_weighted(kbuf.data() + h * hd, f32_data(*L.k_norm), kbuf.data() + h * hd, int(hd), cfg.rms_eps);

    dumpf((std::string("attn_k_normed_") + std::to_string(il)).c_str(), kbuf.data(), kv_dim);
    dumpf((std::string("attn_v_") + std::to_string(il)).c_str(), vbuf.data(), kv_dim);
    rope(attn_out.data(), n_head, pos);
    rope(kbuf.data(), n_head_kv, pos);
    dumpf((std::string("attn_q_rope_") + std::to_string(il)).c_str(), attn_out.data(), q_dim);
    dumpf((std::string("attn_k_rope_") + std::to_string(il)).c_str(), kbuf.data(), kv_dim);

    float* kc = kv_k[il].data() + size_t(pos) * kv_dim;
    float* vc = kv_v[il].data() + size_t(pos) * kv_dim;
    std::memcpy(kc, kbuf.data(), kv_dim * sizeof(float));
    std::memcpy(vc, vbuf.data(), kv_dim * sizeof(float));

    // QSA indexer: bağlam bütçeyi aşınca yalnız seçili bloklar + kuyruk.
    std::vector<uint32_t> sel;
    const uint32_t G = il < cfg.compress_ratios.size() ? cfg.compress_ratios[il] : 0;
    const bool use_idx = idx_enabled() && L.idx_q != nullptr && G > 0 && cfg.indexer_top_k > 0 &&
                         pos + 1 > cfg.indexer_top_k;
    if (use_idx) {
      const uint32_t idim = cfg.indexer_key_length;
      const uint32_t ih = cfg.indexer_heads;
      std::vector<float> ikraw(idim), iq(size_t(ih) * idim);
      matvec(*L.idx_k, x, ikraw.data());
      std::memcpy(idx_kv[il].data() + size_t(pos) * idim, ikraw.data(), idim * sizeof(float));
      matvec(*L.idx_q, x, iq.data());
      for (uint32_t h = 0; h < ih; h++)
        rms_norm_weighted(iq.data() + h * idim, f32_data(*L.idx_qn), iq.data() + h * idim, int(idim), cfg.rms_eps);
      rope_h(iq.data(), ih, idim, pos);
      const uint32_t ngroups = (pos + 1) / G;
      const uint32_t budget_groups = std::max(1u, cfg.indexer_top_k / G);
      std::vector<float> pooled(size_t(ngroups) * idim);
      std::vector<float> gscore(ngroups, 0.0f);
      for (uint32_t g = 0; g < ngroups; g++) {
        float* pk = pooled.data() + size_t(g) * idim;
        std::fill(pk, pk + idim, 0.0f);
        for (uint32_t t = 0; t < G; t++) {
          const float* src = idx_kv[il].data() + size_t(g * G + t) * idim;
          for (uint32_t i = 0; i < idim; i++) pk[i] += src[i] / float(G);
        }
        rms_norm_weighted(pk, f32_data(*L.idx_kn), pk, int(idim), cfg.rms_eps);
        rope_h(pk, 1, idim, g * G);
        float s = 0;
        for (uint32_t h = 0; h < ih; h++) {
          float d = 0;
          const float* qh = iq.data() + h * idim;
          for (uint32_t i = 0; i < idim; i++) d += qh[i] * pk[i];
          s += d > 0 ? d : 0.0f;
        }
        gscore[g] = s / std::sqrt(float(idim));
      }
      std::vector<uint32_t> gord(ngroups);
      for (uint32_t g = 0; g < ngroups; g++) gord[g] = g;
      const uint32_t keep = std::min(budget_groups, ngroups);
      std::partial_sort(gord.begin(), gord.begin() + long(keep), gord.end(),
                        [&](uint32_t a, uint32_t b) { return gscore[a] > gscore[b]; });
      for (uint32_t k = 0; k < keep; k++)
        for (uint32_t t = 0; t < G; t++) sel.push_back(gord[k] * G + t);
      for (uint32_t t = ngroups * G; t <= pos; t++) sel.push_back(t);
    }

    const float scale = 1.0f / std::sqrt(float(hd));
    for (uint32_t h = 0; h < n_head; h++) {
      const uint32_t hkv = h / (n_head / n_head_kv);
      const float* q = attn_out.data() + h * hd;
      const uint32_t nt = use_idx ? uint32_t(sel.size()) : pos + 1;
      for (uint32_t ti = 0; ti < nt; ti++) {
        const uint32_t t = use_idx ? sel[ti] : ti;
        const float* kt = kv_k[il].data() + size_t(t) * kv_dim + hkv * hd;
        float s = 0;
        for (uint32_t i = 0; i < hd; i++) s += q[i] * kt[i];
        scores[ti] = s * scale;
      }
      softmax_inplace(scores.data(), int(nt));
      float* o = attn_out.data() + h * hd;
      std::fill(o, o + hd, 0.0f);
      for (uint32_t ti = 0; ti < nt; ti++) {
        const uint32_t t = use_idx ? sel[ti] : ti;
        const float p = scores[ti];
        const float* vt = kv_v[il].data() + size_t(t) * kv_dim + hkv * hd;
        for (uint32_t i = 0; i < hd; i++) o[i] += p * vt[i];
      }
    }
    dumpf((std::string("attn_o_pregate_") + std::to_string(il)).c_str(), attn_out.data(), q_dim);
    for (uint32_t h = 0; h < n_head; h++)
      for (uint32_t i = 0; i < hd; i++) attn_out[h * hd + i] *= sigmoidf(z[h * hd + i]);
    dumpf((std::string("attn_o_gated_") + std::to_string(il)).c_str(), attn_out.data(), q_dim);
    matvec(*L.wo, attn_out.data(), out);
  }

  // MTP taslak bloğu: token gömmesi + önceki hc artığı -> bir sonraki token logitleri.
  // h_in (8192) -> h_out (8192) güncellenir; sonuç logits'e yazılır.
  void mtp_forward(uint32_t token, uint32_t pos, const float* h_in, float* h_out, float* logits_out) {
    Layer& L = mtp;
    const uint32_t il = n_layer;
    // e_norm = RMSNorm(emb(token)); h_norm = RMSNorm(h_in) (8192 üzerinden tek norm)
    std::vector<float> en(E), hn(hc_dim);
    dequant_row(*tok_embd, token, en.data());
    rms_norm_weighted(en.data(), f32_data(*store.find("blk.40.nextn.enorm.weight")), en.data(), int(E), cfg.rms_eps);
    rms_norm_weighted(h_in, f32_data(*store.find("blk.40.nextn.hnorm.weight")), hn.data(), int(hc_dim), cfg.rms_eps);
    // akış başına eh_proj([e_norm ; h_norm_s])
    std::vector<float> res(hc_dim), ehin(2 * E);
    std::memcpy(ehin.data(), en.data(), E * sizeof(float));
    for (uint32_t s = 0; s < hc; s++) {
      std::memcpy(ehin.data() + E, hn.data() + s * E, E * sizeof(float));
      matvec(*store.find("blk.40.nextn.eh_proj.weight"), ehin.data(), res.data() + s * E);
    }
    hc_mix(*L.hc_attn_norm, *L.hc_attn_down_inject, *L.hc_attn_up, res.data(), mixed.data(), inject.data());
    attention(L, il, pos, mixed.data(), branch.data());
    hc_combine(res.data(), branch.data(), inject.data());
    hc_mix(*L.hc_ffn_norm, *L.hc_ffn_down_inject, *L.hc_ffn_up, res.data(), mixed.data(), inject.data());
    ffn(L, il, mixed.data(), branch.data());
    hc_combine(res.data(), branch.data(), inject.data());
    std::memcpy(h_out, res.data(), hc_dim * sizeof(float));
    hc_mix(*store.find("blk.40.nextn.hc_head_norm.weight"), *store.find("blk.40.nextn.hc_head_down.weight"),
           *store.find("blk.40.nextn.hc_head_up.weight"), res.data(), mixed.data(), nullptr);
    matvec(*out_w, mixed.data(), logits_out);
  }

  // ---- MoE FFN ----
  void ffn(const Layer& L, uint32_t il, const float* x, float* out) {
    matvec(*L.ffn_gate_inp, x, probs.data());  // [n_expert]
    softmax_inplace(probs.data(), int(n_expert));

    std::vector<uint32_t> idx(n_used);
    for (uint32_t s = 0; s < n_used; s++) {
      uint32_t best = 0;
      float bv = -1.0f;
      for (uint32_t e = 0; e < n_expert; e++) {
        bool used = false;
        for (uint32_t j = 0; j < s; j++) used = used || idx[j] == e;
        if (!used && probs[e] > bv) { bv = probs[e]; best = e; }
      }
      idx[s] = best;
      expert_w[s] = bv;
    }
    float wsum = 0;
    for (uint32_t s = 0; s < n_used; s++) wsum += expert_w[s];
    for (uint32_t s = 0; s < n_used; s++) expert_w[s] /= wsum;

    if (std::getenv("M5Q_DUMP")) {
      auto wr = [&](const char* tag, const float* q, uint32_t n) {
        FILE* f = std::fopen((std::string(std::getenv("M5Q_DUMP")) + "/" + tag + ".f32").c_str(), "wb");
        if (f) { std::fwrite(q, sizeof(float), n, f); std::fclose(f); }
      };
      wr((std::string("moe_probs_") + std::to_string(il)).c_str(), probs.data(), n_expert);
      {
        std::vector<float> idf(idx.begin(), idx.end());
        wr((std::string("moe_idx_") + std::to_string(il)).c_str(), idf.data(), n_used);
      }
      wr((std::string("moe_w_") + std::to_string(il)).c_str(), expert_w.data(), n_used);
    }
    for (uint32_t s2 = 0; s2 < n_used; s2++) exp_counts[size_t(il) * n_expert + idx[s2]]++;
    std::fill(out, out + E, 0.0f);
    std::vector<float> h(n_ff), gate_v(n_ff), up_v(n_ff);
    for (uint32_t s = 0; s < n_used; s++) {
      const uint32_t e = idx[s];
      matvec_expert(*L.ffn_gate_exps, e, x, gate_v.data());
      matvec_expert(*L.ffn_up_exps, e, x, up_v.data());
      for (uint32_t i = 0; i < n_ff; i++) h[i] = siluf(gate_v[i]) * up_v[i];
      matvec_expert(*L.ffn_down_exps, e, h.data(), ffn_h.data());
      if (std::getenv("M5Q_DUMP") && s == 0) {
        auto wr = [&](const char* tag, const float* q, uint32_t n) {
          FILE* f = std::fopen((std::string(std::getenv("M5Q_DUMP")) + "/" + tag + ".f32").c_str(), "wb");
          if (f) { std::fwrite(q, sizeof(float), n, f); std::fclose(f); }
        };
        wr((std::string("moe_e0_gate_") + std::to_string(il)).c_str(), gate_v.data(), n_ff);
        wr((std::string("moe_e0_h_") + std::to_string(il)).c_str(), h.data(), n_ff);
        wr((std::string("moe_e0_down_") + std::to_string(il)).c_str(), ffn_h.data(), E);
      }
      for (uint32_t i = 0; i < E; i++) out[i] += expert_w[s] * ffn_h[i];
    }

    // paylaşılan uzman + sigmoid kapı
    matvec(*L.ffn_gate_shexp, x, shexp.data());
    matvec(*L.ffn_up_shexp, x, gate.data());
    for (uint32_t i = 0; i < n_ff_shexp; i++) shexp[i] = siluf(shexp[i]) * gate[i];
    matvec(*L.ffn_down_shexp, shexp.data(), ffn_h.data());
    const float sg = sigmoidf(dot_f32(x, f32_data(*L.ffn_gate_inp_shexp), int(E)));
    if (std::getenv("M5Q_DUMP")) {
      auto wr = [&](const char* tag, const float* q, uint32_t n) {
        FILE* f = std::fopen((std::string(std::getenv("M5Q_DUMP")) + "/" + tag + ".f32").c_str(), "wb");
        if (f) { std::fwrite(q, sizeof(float), n, f); std::fclose(f); }
      };
      wr((std::string("moe_shexp_down_") + std::to_string(il)).c_str(), ffn_h.data(), E);
    }
    for (uint32_t i = 0; i < E; i++) out[i] += sg * ffn_h[i];
  }
};


namespace {

GpuBuffer fb(size_t n_floats) { return GpuBuffer(n_floats * sizeof(float)); }

}  // namespace

// GPU tamponlarını kur (ilk kullanımda).
void Qwen4Model::Impl::init_gpu() {
  if (gpu) return;
  if (std::getenv("M5Q_WARMTOUCH") != nullptr) {
    if (!gpu_available()) gpu_init(std::getenv("M5Q_METALLIB") ? std::getenv("M5Q_METALLIB") : "build/m5qwen.metallib");
    gpu_warm_touch(store);
  }
  if (!gpu_available()) {
    const char* ml = std::getenv("M5Q_METALLIB");
    gpu_init(ml != nullptr ? ml : "build/m5qwen.metallib");
  }
  gpu = std::make_unique<GpuState>();
  GpuState& g = *gpu;
  g.graph = std::make_unique<GpuGraph>();

  const uint32_t conv_channels = ssm_kd * ssm_nk * 2 + ssm_vd * ssm_nv;
  const uint32_t value_dim = ssm_vd * ssm_nv;
  const uint32_t n_heads = (cfg.ple_ngram_size - 1) * cfg.ple_heads_per_ngram;

  g.res = fb(hc_dim);
  g.xn = fb(hc_dim);
  g.mixed = fb(E);
  g.lo = fb(std::max(hc_lr + hc, 2 * ssm_nv));
  g.gate = fb(hc_dim);
  g.inject_w = fb(hc);
  g.branch = fb(E);
  g.logits = fb(vocab);
  g.qkv = fb(conv_channels + value_dim);
  g.conv_out = fb(conv_channels);
  g.q = fb(q_dim);
  g.z = fb(q_dim);
  g.k = fb(std::max(kv_dim, ssm_nk * ssm_kd));
  g.v = fb(std::max(kv_dim, ssm_nv * ssm_vd));
  g.o = fb(std::max(q_dim, value_dim));
  g.attn_o = fb(q_dim);
  g.qgate = fb(2 * q_dim);
  g.beta = fb(ssm_nv);
  g.g = fb(ssm_nv);
  g.router = fb(n_expert);
  g.idx = fb(n_used);
  g.w = fb(n_used);
  g.h = fb(size_t(n_used) * n_ff);
  g.part = fb(size_t(n_used) * E);
  g.shexp1 = fb(n_ff_shexp);
  g.shexp2 = fb(n_ff_shexp);
  g.shexp_out = fb(E);
  g.sg = fb(1);
  g.sg_w.resize(cfg.block_count);
  for (uint32_t il = 0; il < n_layer; il++) {
    g.sg_w[il] = fb(E);
    std::memcpy(g.sg_w[il].contents(), f32_data(*layers[il].ffn_gate_inp_shexp), E * sizeof(float));
  }
  if (cfg.nextn_layers > 0) {
    g.sg_w[n_layer] = fb(E);
    std::memcpy(g.sg_w[n_layer].contents(), f32_data(*mtp.ffn_gate_inp_shexp), E * sizeof(float));
  }
  g.scores = fb(size_t(n_head) * n_ctx);
  g.ik = fb(cfg.indexer_key_length);
  g.iq = fb(size_t(cfg.indexer_heads) * cfg.indexer_key_length);
  g.iscores = fb(n_ctx / 4 + 64);
  g.sel = GpuBuffer((n_ctx + 64) * sizeof(uint32_t));
  g.iused = fb(n_ctx / 4 + 64);
  g.ple_emb = fb(size_t(n_heads) * cfg.embed_per_layer_input);
  g.ple_key = fb(hc_dim);
  g.ple_value = fb(E);
  g.ple_query = fb(hc_dim);
  g.ple_gated = fb(hc_dim);
  g.ple_gatev = fb(hc);
  g.ple_norm = fb(hc_dim);
  g.ple_convout = fb(hc_dim);
  g.ple_convw = fb(size_t(cfg.ple_conv_kernel) * hc_dim);
  g.ple_conv_hist = fb(size_t(cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size * hc_dim);

  const uint32_t KC = kChunkVal();
  const uint32_t conv_channels_b = ssm_kd * ssm_nk * 2 + ssm_vd * ssm_nv;
  g.res_b = fb(size_t(KC) * hc_dim);
  g.xn_b = fb(size_t(KC) * hc_dim);
  g.mixed_b = fb(size_t(KC) * E);
  g.lo_b = fb(size_t(KC) * (hc_lr + hc));
  g.lo256_b = fb(size_t(KC) * hc_lr);
  g.ba_b = fb(size_t(KC) * 2 * ssm_nv);
  g.gate_b = fb(size_t(KC) * hc_dim);
  g.injectw_b = fb(size_t(KC) * hc);
  g.branch_b = fb(size_t(KC) * E);
  g.logits_b = fb(size_t(KC) * vocab);
  g.qkv_b = fb(size_t(KC) * (conv_channels_b + ssm_vd * ssm_nv));
  g.conv_b = fb(size_t(KC) * conv_channels_b);
  g.q_b = fb(size_t(KC) * q_dim);
  g.z_b = fb(size_t(KC) * q_dim);
  g.k_b = fb(size_t(KC) * kv_dim);
  g.v_b = fb(size_t(KC) * kv_dim);
  g.o_b = fb(size_t(KC) * ssm_nv * ssm_vd);
  g.attn_o_b = fb(size_t(KC) * q_dim);
  g.qgate_b = fb(size_t(KC) * 2 * q_dim);
  g.beta_b = fb(size_t(KC) * ssm_nv);
  g.g_b = fb(size_t(KC) * ssm_nv);
  g.router_b = fb(size_t(KC) * n_expert);
  g.idx_b = fb(size_t(KC) * n_used);
  g.w_b = fb(size_t(KC) * n_used);
  g.h_b = fb(size_t(KC) * n_used * n_ff);
  g.part_b = fb(size_t(KC) * n_used * E);
  g.shexp1_b = fb(size_t(KC) * n_ff_shexp);
  g.shexp2_b = fb(size_t(KC) * n_ff_shexp);
  g.shexpout_b = fb(size_t(KC) * E);
  g.ple_emb_b = fb(size_t(KC) * size_t(n_heads) * cfg.embed_per_layer_input);
  g.ple_key_b = fb(size_t(KC) * hc_dim);
  g.ple_value_b = fb(size_t(KC) * E);
  g.ple_query_b = fb(size_t(KC) * hc_dim);
  g.ple_gated_b = fb(size_t(KC) * hc_dim);
  g.ple_gatev_b = fb(size_t(KC) * hc);
  g.ple_norm_b = fb(size_t(KC) * hc_dim);
  g.ple_convout_b = fb(size_t(KC) * hc_dim);
  g.scores_b = fb(size_t(KC) * n_head * n_ctx);
  g.ik_b = fb(size_t(KC) * cfg.indexer_key_length);
  g.iq_b = fb(size_t(KC) * cfg.indexer_heads * cfg.indexer_key_length);
  g.iscores_b = fb(size_t(KC) * (n_ctx / 4 + 64));
  g.sel_b = GpuBuffer(size_t(KC) * (cfg.indexer_top_k + 8) * sizeof(uint32_t));
  g.iused_b = fb(size_t(KC) * (n_ctx / 4 + 64));
  g.sprobs_b = fb(size_t(KC) * n_head * (cfg.indexer_top_k + 8));
  g.mtp_res = fb(hc_dim);
  g.mtp_eh = fb(2 * hc_dim);
  g.hb = fb(hc_dim);

  // PLE evrişim çekirdeği float olarak
  for (uint32_t il = 0; il < n_layer; il++) {
    if (layers[il].ple_key == nullptr) continue;
    std::memcpy(g.ple_convw.contents(), layers[il].ple_conv_w.data(), layers[il].ple_conv_w.size() * sizeof(float));
  }

  g.layers.resize(cfg.block_count);
  for (uint32_t il = 0; il < cfg.block_count; il++) {
    GpuLayerState& ls = g.layers[il];
    const bool is_recr = il < n_layer ? layers[il].recurrent : false;
    if (is_recr) {
      ls.conv = fb(size_t(cfg.ssm_conv_kernel - 1) * conv_channels);
      ls.s = fb(size_t(ssm_nv) * ssm_vd * ssm_vd);
    } else {
      ls.kv_k = fb(size_t(n_ctx) * kv_dim);
      ls.kv_v = fb(size_t(n_ctx) * kv_dim);
      const TensorRef* iq = il < n_layer ? layers[il].idx_q : mtp.idx_q;
      if (iq != nullptr) {
        ls.idx_kv = fb(size_t(n_ctx) * cfg.indexer_key_length);
        ls.idx_pool = fb(size_t(n_ctx / 4 + 64) * cfg.indexer_key_length);
      }
    }
  }
  gpu_reset();
}

void Qwen4Model::Impl::gpu_reset() {
  if (!gpu) return;
  GpuState& g = *gpu;
  auto zero = [](GpuBuffer& b) { std::memset(b.contents(), 0, b.size()); };
  zero(g.res); zero(g.xn); zero(g.mixed); zero(g.lo); zero(g.gate); zero(g.inject_w); zero(g.branch);
  zero(g.ple_conv_hist);
  for (auto& ls : g.layers) {
    if (ls.conv.handle() != nullptr) zero(ls.conv);
    if (ls.s.handle() != nullptr) zero(ls.s);
    if (ls.kv_k.handle() != nullptr) zero(ls.kv_k);
    if (ls.kv_v.handle() != nullptr) zero(ls.kv_v);
    if (ls.idx_kv.handle() != nullptr) zero(ls.idx_kv);
    if (ls.idx_pool.handle() != nullptr) zero(ls.idx_pool);
  }
  ple_prev[0] = cfg.ple_eos_token_id;
  ple_prev[1] = cfg.ple_eos_token_id;
}

// hc_mix'i GPU'da kodla.
void Qwen4Model::Impl::hc_mix_gpu(GpuGraph& G, const GpuBuffer& res_in, const TensorRef& w_norm,
                                 const TensorRef& w_down_inject, const TensorRef& w_up,
                                 bool want_inject) {
  GpuState& g = *gpu;
  G.rms_grouped(res_in, w_norm, g.xn, E, cfg.rms_eps, hc);
  G.matvec(w_down_inject, g.xn, g.lo);
  const uint32_t utype = w_up.type();
  if (want_inject && (utype == 0 || utype == 8 || utype == 13)) {
    // silu + inject_w, up matvec'in içinde
    G.matvec_up_fused(w_up, g.lo, g.gate, g.inject_w, hc);
  } else {
    if (want_inject) G.hc_lo_post(g.lo, hc_lr, g.inject_w, hc);
    else G.silu_scaled(g.lo, hc_lr, 1.0f / float(hc));
    G.matvec(w_up, g.lo, g.gate);
  }
  G.sigmoid_mul_mean(g.gate, g.xn, g.mixed, E, hc);
}

Qwen4Model::Qwen4Model(const std::vector<std::string>& files, uint32_t ctx_capacity) : impl_(new Impl()) {
  Impl& m = *impl_;
  for (const auto& f : files) m.store.add_file(f);
  cfg_ = ModelConfig::from(*m.store.files().front());
  m.cfg = cfg_;

  m.n_ctx = ctx_capacity;
  m.n_layer = m.cfg.block_count - m.cfg.nextn_layers;
  m.hc = m.cfg.hc_count;
  m.E = m.cfg.embed;
  m.hc_dim = m.hc * m.E;
  m.hc_lr = m.cfg.hc_low_rank;
  m.n_head = m.cfg.n_head;
  m.n_head_kv = m.cfg.n_head_kv;
  m.head_dim = m.cfg.key_length;
  m.q_dim = m.n_head * m.head_dim;
  m.kv_dim = m.n_head_kv * m.head_dim;
  m.ssm_kd = m.cfg.ssm_state_size;
  m.ssm_vd = m.cfg.ssm_state_size;
  m.ssm_nk = m.cfg.ssm_group_count;
  m.ssm_nv = m.cfg.ssm_dt_rank;
  m.n_expert = m.cfg.expert_count;
  m.n_used = m.cfg.expert_used;
  m.n_ff = m.cfg.expert_ffn;
  m.n_ff_shexp = m.cfg.shared_expert_ffn;

  const auto& at = [&](const std::string& n) -> const TensorRef& { return m.store.at(n); };
  m.tok_embd = &at("token_embd.weight");
  m.out_w = &at("output.weight");
  m.head_norm = &at("output_hc_norm.weight");
  m.head_down = &at("output_hc_down.weight");
  m.head_up = &at("output_hc_up.weight");
  m.vocab = uint32_t(m.tok_embd->ne(1));
  m.ple_table = m.store.find("per_layer_token_embd.weight");

  m.layers.resize(m.n_layer);
  m.exp_counts.assign(size_t(m.n_layer) * m.n_expert, 0);
  m.gdn_conv.resize(m.n_layer);
  m.gdn_s.resize(m.n_layer);
  m.kv_k.resize(m.cfg.block_count);
  m.kv_v.resize(m.cfg.block_count);
  m.idx_kv.resize(m.cfg.block_count);

  const uint32_t conv_channels = m.ssm_kd * m.ssm_nk * 2 + m.ssm_vd * m.ssm_nv;
  const bool nolayers = std::getenv("M5Q_NOLAYERS") != nullptr;
  uint32_t max_layer = m.n_layer;
  if (const char* ml = std::getenv("M5Q_MAXLAYER")) max_layer = std::min<uint32_t>(m.n_layer, uint32_t(std::atoi(ml)));
  for (uint32_t il = 0; il < (nolayers ? 0u : max_layer); il++) {
    Layer& L = m.layers[il];
    const std::string p = "blk." + std::to_string(il) + ".";
    L.recurrent = m.cfg.is_recurrent(il);
    L.hc_attn_norm = &at(p + "hc_attn_norm.weight");
    L.hc_attn_down_inject = &at(p + "hc_attn_down_inject.weight");
    L.hc_attn_up = &at(p + "hc_attn_up.weight");
    L.hc_ffn_norm = &at(p + "hc_ffn_norm.weight");
    L.hc_ffn_down_inject = &at(p + "hc_ffn_down_inject.weight");
    L.hc_ffn_up = &at(p + "hc_ffn_up.weight");
    L.ffn_gate_inp = &at(p + "ffn_gate_inp.weight");
    L.ffn_gate_inp_shexp = &at(p + "ffn_gate_inp_shexp.weight");
    L.ffn_gate_exps = &at(p + "ffn_gate_exps.weight");
    L.ffn_up_exps = &at(p + "ffn_up_exps.weight");
    L.ffn_down_exps = &at(p + "ffn_down_exps.weight");
    L.ffn_gate_shexp = &at(p + "ffn_gate_shexp.weight");
    L.ffn_up_shexp = &at(p + "ffn_up_shexp.weight");
    L.ffn_down_shexp = &at(p + "ffn_down_shexp.weight");
    if (L.recurrent) {
      L.wqkv_gate = &at(p + "attn_qkv_gate.weight");
      L.ssm_beta_alpha = &at(p + "ssm_beta_alpha.weight");
      L.ssm_conv1d = &at(p + "ssm_conv1d.weight");
      L.ssm_dt = &at(p + "ssm_dt.bias");
      L.ssm_a = &at(p + "ssm_a");
      L.ssm_norm = &at(p + "ssm_norm.weight");
      L.ssm_out = &at(p + "ssm_out.weight");
      m.gdn_conv[il].assign(size_t(m.cfg.ssm_conv_kernel - 1) * conv_channels, 0.0f);
      m.gdn_s[il].assign(size_t(m.ssm_nv) * m.ssm_vd * m.ssm_vd, 0.0f);
    } else {
      L.wq = &at(p + "attn_q.weight");
      L.wk = &at(p + "attn_k.weight");
      L.wv = &at(p + "attn_v.weight");
      L.wo = &at(p + "attn_output.weight");
      L.q_norm = &at(p + "attn_q_norm.weight");
      L.k_norm = &at(p + "attn_k_norm.weight");
      L.idx_q = m.store.find(p + "indexer.q_proj.weight");
      L.idx_k = m.store.find(p + "indexer.k_proj.weight");
      L.idx_qn = m.store.find(p + "indexer.q_norm.weight");
      L.idx_kn = m.store.find(p + "indexer.k_norm.weight");
      // GPU yolunda CPU KV tamponları kullanılmaz; büyük kapasitede bellek baskısı yaratırlar.
      if (std::getenv("M5Q_GPU") == nullptr) {
        m.kv_k[il].assign(size_t(m.n_ctx) * m.kv_dim, 0.0f);
        m.kv_v[il].assign(size_t(m.n_ctx) * m.kv_dim, 0.0f);
        if (L.idx_q != nullptr)
          m.idx_kv[il].assign(size_t(m.n_ctx) * m.cfg.indexer_key_length, 0.0f);
      }
    }
    if (m.store.find(p + "ple_key.weight") != nullptr) {
      L.ple_key = &at(p + "ple_key.weight");
      L.ple_value = &at(p + "ple_value.weight");
      L.ple_norm_key = &at(p + "ple_norm_key.weight");
      L.ple_norm_query = &at(p + "ple_norm_query.weight");
      L.ple_norm_conv = &at(p + "ple_norm_conv.weight");
      L.ple_conv1d = &at(p + "ple_conv1d.weight");
      L.ple_conv_w = flatten_f32(*L.ple_conv1d);  // [c][k] dosya düzeni
    }
  }

  if (m.cfg.nextn_layers > 0) {
    const uint32_t il = m.n_layer;
    Layer& L = m.mtp;
    const std::string p = "blk." + std::to_string(il) + ".";
    L.recurrent = m.cfg.is_recurrent(il);
    L.hc_attn_norm = &at(p + "hc_attn_norm.weight");
    L.hc_attn_down_inject = &at(p + "hc_attn_down_inject.weight");
    L.hc_attn_up = &at(p + "hc_attn_up.weight");
    L.hc_ffn_norm = &at(p + "hc_ffn_norm.weight");
    L.hc_ffn_down_inject = &at(p + "hc_ffn_down_inject.weight");
    L.hc_ffn_up = &at(p + "hc_ffn_up.weight");
    L.ffn_gate_inp = &at(p + "ffn_gate_inp.weight");
    L.ffn_gate_inp_shexp = &at(p + "ffn_gate_inp_shexp.weight");
    L.ffn_gate_exps = &at(p + "ffn_gate_exps.weight");
    L.ffn_up_exps = &at(p + "ffn_up_exps.weight");
    L.ffn_down_exps = &at(p + "ffn_down_exps.weight");
    L.ffn_gate_shexp = &at(p + "ffn_gate_shexp.weight");
    L.ffn_up_shexp = &at(p + "ffn_up_shexp.weight");
    L.ffn_down_shexp = &at(p + "ffn_down_shexp.weight");
    L.wq = &at(p + "attn_q.weight");
    L.wk = &at(p + "attn_k.weight");
    L.wv = &at(p + "attn_v.weight");
    L.wo = &at(p + "attn_output.weight");
    L.q_norm = &at(p + "attn_q_norm.weight");
    L.k_norm = &at(p + "attn_k_norm.weight");
    L.idx_q = m.store.find(p + "indexer.q_proj.weight");
    L.idx_k = m.store.find(p + "indexer.k_proj.weight");
    L.idx_qn = m.store.find(p + "indexer.q_norm.weight");
    L.idx_kn = m.store.find(p + "indexer.k_norm.weight");
    m.kv_k[il].assign(size_t(m.n_ctx) * m.kv_dim, 0.0f);
    m.kv_v[il].assign(size_t(m.n_ctx) * m.kv_dim, 0.0f);
    if (L.idx_q != nullptr) m.idx_kv[il].assign(size_t(m.n_ctx) * m.cfg.indexer_key_length, 0.0f);
  }
  m.h_last.assign(m.hc_dim, 0.0f);

  // Sıcak uzman sabitleme: istatistik dosyasındaki katman başına en sıcak
  // uzmanların sayfalarını önceden çek (M5Q_HOTEXPERTS=/path/hot.txt).
  if (const char* hf = std::getenv("M5Q_HOTEXPERTS")) {
    FILE* f = std::fopen(hf, "r");
    if (f != nullptr) {
      struct HotE { uint32_t layer, expert; unsigned long long cnt; };
      std::vector<HotE> hot;
      std::vector<unsigned long long> layermax(m.n_layer, 0);
      char line[128];
      while (std::fgets(line, sizeof(line), f) != nullptr) {
        uint32_t layer = 0, expert = 0;
        unsigned long long cnt = 0;
        if (std::sscanf(line, "%u %u %llu", &layer, &expert, &cnt) != 3) continue;
        if (layer >= m.n_layer) continue;
        hot.push_back({layer, expert, cnt});
        layermax[layer] = std::max(layermax[layer], cnt);
      }
      for (const auto& he : hot) {
        const uint32_t layer = he.layer, expert = he.expert;
        if (he.cnt * 2 < layermax[layer]) continue;  // katman maksimumunun yarısından azı sabitlenmez
        Layer& L = m.layers[layer];
        auto pin = [&](const TensorRef& w, uint64_t rows_per_expert) {
          const uint64_t rb = tensor_bytes(w.type(), w.ne(0));
          const void* p = w.data + expert * rows_per_expert * rb;
          ::madvise(const_cast<void*>(p), size_t(rows_per_expert * rb), MADV_WILLNEED);
        };
        pin(*L.ffn_gate_exps, m.n_ff);
        pin(*L.ffn_up_exps, m.n_ff);
        pin(*L.ffn_down_exps, m.E);
      }
      std::fclose(f);
    }
  }

  // Arka plan ön-okuma: tensör sayfalarını asenkron çek (soğuk TTFT azaltır).
  if (std::getenv("M5Q_PREFETCH") != nullptr) {
    std::vector<std::pair<const void*, size_t>> ranges;
    for (const auto& [name, t] : m.store.all())
      ranges.push_back({t.data, size_t(tensor_bytes(t.type(), t.elements()))});
    std::thread([ranges] {
      for (const auto& [ptr, bytes] : ranges) ::madvise(const_cast<void*>(ptr), bytes, MADV_WILLNEED);
    }).detach();
  }

  m.res.assign(m.hc_dim, 0);
  m.xn.assign(m.hc_dim, 0);
  m.mixed.assign(m.E, 0);
  m.inject.assign(m.hc, 0);
  m.inject_post.assign(m.hc, 0);
  m.gate.assign(std::max(m.hc_dim, m.q_dim * 2), 0);
  m.lo.assign(std::max(m.hc_lr + m.hc, 2 * m.ssm_nv), 0);
  m.branch.assign(m.E, 0);
  m.logits.assign(m.vocab, 0);
  m.qkv.assign(conv_channels + m.ssm_nv * m.ssm_vd, 0);
  m.conv_scratch.assign(conv_channels, 0);
  m.z.assign(m.ssm_nv * m.ssm_vd, 0);
  m.beta.assign(m.ssm_nv, 0);
  m.alpha.assign(m.ssm_nv, 0);
  m.g.assign(m.ssm_nv, 0);
  m.qbuf.assign(size_t(m.ssm_nk) * m.ssm_kd, 0);
  m.kbuf.assign(std::max<uint32_t>(m.kv_dim, m.ssm_nk * m.ssm_kd), 0);
  m.vbuf.assign(std::max<uint32_t>(m.kv_dim, m.ssm_nv * m.ssm_vd), 0);
  m.attn_out.assign(std::max(m.q_dim, m.ssm_nv * m.ssm_vd), 0);
  m.scores.assign(m.n_ctx, 0);
  m.ple_emb.assign(size_t((m.cfg.ple_ngram_size - 1) * m.cfg.ple_heads_per_ngram) * m.cfg.embed_per_layer_input, 0);
  m.ple_key.assign(m.hc_dim, 0);
  m.ple_value.assign(m.E, 0);
  m.ple_query.assign(m.hc_dim, 0);
  m.ple_gated.assign(m.hc_dim, 0);
  m.ple_norm.assign(m.hc_dim, 0);
  m.conv_out.assign(m.hc_dim, 0);
  m.ple_conv.assign(size_t(m.cfg.ple_conv_kernel - 1) * m.cfg.ple_ngram_size * m.hc_dim, 0);
  m.ffn_h.assign(std::max(m.E, m.n_ff_shexp), 0);
  m.moe_out.assign(m.E, 0);
  m.shexp.assign(m.n_ff_shexp, 0);
  m.probs.assign(m.n_expert, 0);
  m.expert_w.assign(m.n_used, 0);
  m.ple_prev[0] = m.cfg.ple_eos_token_id;
  m.ple_prev[1] = m.cfg.ple_eos_token_id;
  m.vgroup = std::getenv("M5Q_VGROUP") != nullptr;
  m.gpu_path = std::getenv("M5Q_GPU") != nullptr;
  m.w_one = std::getenv("M5Q_W1") != nullptr;
  m.nople = std::getenv("M5Q_NOPPLE") != nullptr;
}

Qwen4Model::~Qwen4Model() { delete impl_; }

void Qwen4Model::reset() {
  Impl& m = *impl_;
  for (uint32_t il = 0; il < m.n_layer; il++) {
    std::fill(m.gdn_conv[il].begin(), m.gdn_conv[il].end(), 0.0f);
    std::fill(m.gdn_s[il].begin(), m.gdn_s[il].end(), 0.0f);
    std::fill(m.kv_k[il].begin(), m.kv_k[il].end(), 0.0f);
    std::fill(m.kv_v[il].begin(), m.kv_v[il].end(), 0.0f);
    std::fill(m.idx_kv[il].begin(), m.idx_kv[il].end(), 0.0f);
  }
  std::fill(m.ple_conv.begin(), m.ple_conv.end(), 0.0f);
  m.ple_prev[0] = m.cfg.ple_eos_token_id;
  m.ple_prev[1] = m.cfg.ple_eos_token_id;
  if (m.gpu) m.gpu_reset();
}


void Qwen4Model::Impl::hc_mix_b(GpuGraph& G, const TensorRef& w_norm, const TensorRef& w_down_inject,
                                const TensorRef& w_up, bool want_inject, uint32_t T) {
  GpuState& g = *gpu;
  G.rms_grouped_b(g.res_b, w_norm, g.xn_b, E, hc, cfg.rms_eps, T);
  auto mm = [&](const TensorRef& w, const GpuBuffer& x, const GpuBuffer& y, uint32_t xs) {
    // dq yolu ölçüldü: daha yavaş (13.7 vs 22.1 tok/s sıcak). Düz matmul kullanılır.
    G.matmul_s(w, x, y, T, xs);
  };
  if (want_inject) {
    mm(w_down_inject, g.xn_b, g.lo_b, hc_dim);
    G.hc_lo_post_b(g.lo_b, hc_lr, g.injectw_b, hc, T);
    mm(w_up, g.lo_b, g.gate_b, hc_lr + hc);
  } else {
    mm(w_down_inject, g.xn_b, g.lo256_b, hc_dim);
    G.silu_scaled(g.lo256_b, T * hc_lr, 1.0f / float(hc));
    mm(w_up, g.lo256_b, g.gate_b, hc_lr);
  }
  G.sigmoid_mul_mean_b(g.gate_b, g.xn_b, g.mixed_b, E, hc, T);
}

void Qwen4Model::Impl::prefill_gpu_batched(const std::vector<uint32_t>& chunk, uint32_t start_pos) {
  const uint32_t T = uint32_t(chunk.size());
  if (T > kChunkVal()) throw std::runtime_error("prefill_gpu_batched: parça çok büyük");
  if (start_pos + T > n_ctx) throw std::runtime_error("prefill_gpu_batched: bağlam kapasitesi aşıldı");
  init_gpu();
  GpuState& g = *gpu;
  GpuGraph& G = *g.graph;

  // gömmeler (CPU çözümü, token başına)
  {
    std::vector<float> emb(static_cast<size_t>(T) * E);
    for (uint32_t t = 0; t < T; t++) dequant_row(*tok_embd, chunk[t], emb.data() + size_t(t) * E);
    float* res = static_cast<float*>(g.res_b.contents());
    for (uint32_t t = 0; t < T; t++)
      for (uint32_t s = 0; s < hc; s++)
        std::memcpy(res + (size_t(t) * hc + s) * E, emb.data() + size_t(t) * E, E * sizeof(float));
  }

  const uint32_t kd = ssm_kd, vd = ssm_vd, nk = ssm_nk, nv = ssm_nv;
  const uint32_t key_dim = kd * nk, value_dim = vd * nv;
  const uint32_t conv_channels = key_dim * 2 + value_dim;
  const uint32_t n_heads_ple = (cfg.ple_ngram_size - 1) * cfg.ple_heads_per_ngram;

  auto mm = [&](const TensorRef& w, const GpuBuffer& x, const GpuBuffer& y, uint32_t) {
    G.matmul(w, x, y, T);  // dq yolu daha yavaş ölçüldü, bkz. hc_mix_b notu
  };
  auto mm_s = [&](const TensorRef& w, const GpuBuffer& x, const GpuBuffer& y, uint32_t xs) {
    // dq yolu ölçüldü: daha yavaş (13.7 vs 22.1 tok/s sıcak). Düz matmul kullanılır.
    G.matmul_s(w, x, y, T, xs);
  };

  G.begin();
  for (uint32_t il = 0; il < n_layer; il++) {
    Layer& L = layers[il];
    if (L.ple_key != nullptr && !nople) {
      const uint32_t dim = cfg.embed_per_layer_input;
      std::vector<float> pleemb(static_cast<size_t>(T) * n_heads_ple * dim);
      for (uint32_t t = 0; t < T; t++) {
        std::vector<uint32_t> rows;
        ple_rows(chunk[t], rows);
        for (uint32_t h = 0; h < rows.size(); h++)
          dequant_row(*ple_table, rows[h], pleemb.data() + (size_t(t) * n_heads_ple + h) * dim);
      }
      std::memcpy(g.ple_emb_b.contents(), pleemb.data(), pleemb.size() * sizeof(float));
      mm(*L.ple_key, g.ple_emb_b, g.ple_key_b, T);
      mm(*L.ple_value, g.ple_emb_b, g.ple_value_b, T);
      G.rms_grouped_b(g.ple_key_b, *L.ple_norm_key, g.ple_key_b, E, hc, cfg.rms_eps, T);
      G.rms_grouped_b(g.res_b, *L.ple_norm_query, g.ple_query_b, E, hc, cfg.rms_eps, T);
      G.ple_gate_b(g.ple_key_b, g.ple_query_b, g.ple_value_b, g.ple_gated_b, g.ple_gatev_b, E, hc, T);
      G.rms_grouped_b(g.ple_gated_b, *L.ple_norm_conv, g.ple_norm_b, E, hc, cfg.rms_eps, T);
      G.conv_batch_f32(g.ple_convw, g.ple_conv_hist, g.ple_norm_b, g.ple_convout_b, hc_dim,
                       cfg.ple_conv_kernel, cfg.ple_ngram_size,
                       (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size, T, hc_dim, hc_dim, true,
                       (spec_snap_on && T <= spec_snap_T) ? &spec_snap_ple : nullptr);
      G.add(g.res_b, g.ple_gated_b, T * hc_dim);
      G.add(g.res_b, g.ple_convout_b, T * hc_dim);
    }

    hc_mix_b(G, *L.hc_attn_norm, *L.hc_attn_down_inject, *L.hc_attn_up, true, T);
    if (L.recurrent) {
      mm(*L.wqkv_gate, g.mixed_b, g.qkv_b, T);
      mm(*L.ssm_beta_alpha, g.mixed_b, g.ba_b, T);
      G.gdn_beta_alpha_b(g.ba_b, *L.ssm_a, *L.ssm_dt, g.beta_b, g.g_b, nv, T);
      G.conv_batch(*L.ssm_conv1d, g.layers[il].conv, g.qkv_b, g.conv_b, conv_channels,
                   cfg.ssm_conv_kernel, 1, cfg.ssm_conv_kernel - 1, T,
                   conv_channels + value_dim, conv_channels, true,
                   (spec_snap_on && T <= spec_snap_T) ? &spec_snap_conv[il] : nullptr);
      G.l2_heads_b(g.conv_b, kd, 1e-6f, nk, key_dim, conv_channels, T);
      G.gdn_delta_b(g.conv_b, g.g_b, g.beta_b, g.layers[il].s, g.o_b, kd, vd, nk, nv, T,
                    conv_channels, key_dim,
                    (spec_snap_on && T <= spec_snap_T) ? &spec_snap_s[il] : nullptr);
      G.gdn_norm_gated_b(g.o_b, g.qkv_b, *L.ssm_norm, vd, nv, conv_channels + value_dim,
                         conv_channels, cfg.rms_eps, T);
      mm(*L.ssm_out, g.o_b, g.branch_b, T);
    } else {
      mm(*L.wq, g.mixed_b, g.qgate_b, T);
      G.split_qgate_b(g.qgate_b, g.q_b, g.z_b, n_head, head_dim, T);
      G.rms_heads_b(g.q_b, *L.q_norm, g.q_b, head_dim, n_head, cfg.rms_eps, T);
      mm(*L.wk, g.mixed_b, g.k_b, T);
      mm(*L.wv, g.mixed_b, g.v_b, T);
      G.rms_heads_b(g.k_b, *L.k_norm, g.k_b, head_dim, n_head_kv, cfg.rms_eps, T);
      G.rope_b(g.q_b, n_head, head_dim, cfg.rope_dim, start_pos, cfg.rope_freq_base, q_dim, T);
      G.rope_b(g.k_b, n_head_kv, head_dim, cfg.rope_dim, start_pos, cfg.rope_freq_base, kv_dim, T);
      G.kv_append_b(g.k_b, g.v_b, g.layers[il].kv_k, g.layers[il].kv_v, kv_dim, start_pos, T);
      const uint32_t Gsz = il < cfg.compress_ratios.size() ? cfg.compress_ratios[il] : 0;
      const uint32_t idim = cfg.indexer_key_length;
      const uint32_t ih = cfg.indexer_heads;
      if (L.idx_q != nullptr) {
        mm(*L.idx_k, g.mixed_b, g.ik_b, T);
        G.idx_append_b(g.ik_b, g.layers[il].idx_kv, idim, start_pos, T);
        if (Gsz > 0) {
          const uint32_t g0 = start_pos / Gsz;
          const uint32_t g1 = (start_pos + T) / Gsz;
          for (uint32_t gg = g0; gg < g1; gg++)
            G.idx_pool_one(g.layers[il].idx_kv, g.layers[il].idx_pool, *L.idx_kn, idim, Gsz, gg,
                           cfg.rope_dim, cfg.rope_freq_base, cfg.rms_eps);
        }
      }
      const bool use_idx_b = idx_enabled() && L.idx_q != nullptr && Gsz > 0 && cfg.indexer_top_k > 0 &&
                             start_pos + T > cfg.indexer_top_k;
      if (use_idx_b) {
        const uint32_t max_groups = (start_pos + T + Gsz - 1) / Gsz;
        const uint32_t keep_groups = std::max(1u, cfg.indexer_top_k / Gsz);
        const uint32_t sel_stride = cfg.indexer_top_k + Gsz;
        mm(*L.idx_q, g.mixed_b, g.iq_b, T);
        G.rms_heads_b(g.iq_b, *L.idx_qn, g.iq_b, idim, ih, cfg.rms_eps, T);
        G.rope_b(g.iq_b, ih, idim, cfg.rope_dim, start_pos, cfg.rope_freq_base, ih * idim, T);
        G.idx_scores_b(g.iq_b, g.layers[il].idx_pool, g.iscores_b, idim, ih, start_pos, Gsz,
                       max_groups, T);
        G.idx_select_b_par(g.iscores_b, g.sel_b, g.iused_b, max_groups, keep_groups, Gsz,
                           start_pos, sel_stride, T);
        G.attn_sparse_b(g.q_b, g.layers[il].kv_k, g.layers[il].kv_v, g.attn_o_b, g.sprobs_b,
                        g.sel_b, head_dim, kv_dim, n_head, n_head_kv, sel_stride, start_pos, Gsz,
                        keep_groups, T);
      } else {
        G.attn_prefill_b(g.q_b, g.layers[il].kv_k, g.layers[il].kv_v, g.attn_o_b, g.scores_b, head_dim,
                         kv_dim, n_head, n_head_kv, start_pos, start_pos + T, T);
      }
      G.mul_sigmoid(g.attn_o_b, g.z_b, T * q_dim);
      mm(*L.wo, g.attn_o_b, g.branch_b, T);
    }
    G.hc_scatter_b(g.res_b, g.branch_b, g.injectw_b, E, hc, T);

    hc_mix_b(G, *L.hc_ffn_norm, *L.hc_ffn_down_inject, *L.hc_ffn_up, true, T);
    mm(*L.ffn_gate_inp, g.mixed_b, g.router_b, T);
    G.router_topk_b(g.router_b, g.idx_b, g.w_b, n_expert, n_used, T);
    G.moe_gate_up_b(*L.ffn_gate_exps, *L.ffn_up_exps, g.mixed_b, g.idx_b, g.h_b, E, n_ff, n_used, T);
    G.moe_down_b(*L.ffn_down_exps, g.h_b, g.part_b, g.idx_b, n_ff, E, n_used, T);
    mm(*L.ffn_gate_shexp, g.mixed_b, g.shexp1_b, T);
    mm(*L.ffn_up_shexp, g.mixed_b, g.shexp2_b, T);
    G.silu(g.shexp1_b, T * n_ff_shexp);
    G.mul(g.shexp1_b, g.shexp2_b, T * n_ff_shexp);
    mm(*L.ffn_down_shexp, g.shexp1_b, g.shexpout_b, T);
    G.dot_sigmoid_scale_b(g.sg_w[il], g.mixed_b, g.shexpout_b, E, T);
    G.moe_combine_b(g.branch_b, g.part_b, g.w_b, g.shexpout_b, E, n_used, T);
    G.hc_scatter_b(g.res_b, g.branch_b, g.injectw_b, E, hc, T);
  }

  hc_mix_b(G, *head_norm, *head_down, *head_up, false, T);
  mm(*out_w, g.mixed_b, g.logits_b, T);
  auto tb0 = std::chrono::steady_clock::now();
  G.submit();
  if (std::getenv("M5Q_TIME") != nullptr) {
    auto tb1 = std::chrono::steady_clock::now();
    std::fprintf(stderr, "  gpu-batch(T=%u): çalıştırma=%.1fms\n", T,
                 std::chrono::duration<double, std::milli>(tb1 - tb0).count());
  }

  const float* lg = static_cast<const float*>(g.logits_b.contents());
  batch_logits.assign(lg, lg + size_t(T) * vocab);
  std::memcpy(logits.data(), lg + size_t(T - 1) * vocab, vocab * sizeof(float));
  // son token resmi tek-token tamponuna yansıt (hidden()/MTP için)
  std::memcpy(g.res.contents(), static_cast<const float*>(g.res_b.contents()) + size_t(T - 1) * hc_dim,
              hc_dim * sizeof(float));
  std::memcpy(h_last.data(), g.res.contents(), hc_dim * sizeof(float));
}

const std::vector<float>& Qwen4Model::forward(uint32_t token, uint32_t pos) {
  Impl& m = *impl_;
  if (m.gpu_path) return forward_gpu(token, pos);
  if (pos >= m.n_ctx) throw std::runtime_error("forward: bağlam kapasitesi aşıldı");
  if (token >= m.vocab) throw std::runtime_error("forward: token aralık dışı");

  // gömme ve dört akışa kopyalama
  dequant_row(*m.tok_embd, token, m.mixed.data());
  for (uint32_t s = 0; s < m.hc; s++) std::memcpy(m.res.data() + s * m.E, m.mixed.data(), m.E * sizeof(float));

  const bool dbg = std::getenv("M5Q_DEBUG") != nullptr;
  const char* dump_dir = std::getenv("M5Q_DUMP");
  auto dump = [&](const char* tag, const float* p, uint32_t n) {
    if (dump_dir == nullptr) return;
    std::string path = std::string(dump_dir) + "/" + tag + ".f32";
    FILE* f = std::fopen(path.c_str(), "wb");
    if (f != nullptr) { std::fwrite(p, sizeof(float), n, f); std::fclose(f); }
  };
  dump("00_embed", m.res.data(), m.hc_dim);
  auto rms = [](const float* p, uint32_t n) {
    double s = 0;
    for (uint32_t i = 0; i < n; i++) s += double(p[i]) * p[i];
    return float(std::sqrt(s / n));
  };
  const bool nolayers = std::getenv("M5Q_NOLAYERS") != nullptr;
  uint32_t max_layer = m.n_layer;
  if (const char* ml = std::getenv("M5Q_MAXLAYER")) max_layer = std::min<uint32_t>(m.n_layer, uint32_t(std::atoi(ml)));
  for (uint32_t il = 0; il < (nolayers ? 0u : max_layer); il++) {
    Layer& L = m.layers[il];
    if (L.ple_key != nullptr && !m.nople) {
      m.ple(L, token, m.res.data());
      dump("01_ple_res", m.res.data(), m.hc_dim);
      if (dbg) std::fprintf(stderr, "L%u ple rms(res)=%.4f\n", il, rms(m.res.data(), m.hc_dim));
    }

    // dikkat / ssm bloğu
    m.hc_mix(*L.hc_attn_norm, *L.hc_attn_down_inject, *L.hc_attn_up, m.res.data(), m.mixed.data(), m.inject.data());
    dump((std::string("02_attn_mixed_") + std::to_string(il)).c_str(), m.mixed.data(), m.E);
    if (L.recurrent) m.gdn(L, il, m.mixed.data(), m.branch.data());
    else m.attention(L, il, pos, m.mixed.data(), m.branch.data());
    dump((std::string("04_attn_branch_") + std::to_string(il)).c_str(), m.branch.data(), m.E);
    if (dbg) std::fprintf(stderr, "L%u attn rms=%.4f res=%.4f\n", il, rms(m.branch.data(), m.E), rms(m.res.data(), m.hc_dim));
    m.hc_combine(m.res.data(), m.branch.data(), m.inject.data());
    dump((std::string("03_attn_inject_") + std::to_string(il)).c_str(), m.inject_post.data(), m.hc);

    dump((std::string("05_attn_res_") + std::to_string(il)).c_str(), m.res.data(), m.hc_dim);
    // MoE bloğu
    m.hc_mix(*L.hc_ffn_norm, *L.hc_ffn_down_inject, *L.hc_ffn_up, m.res.data(), m.mixed.data(), m.inject.data());
    dump((std::string("06_ffn_mixed_") + std::to_string(il)).c_str(), m.mixed.data(), m.E);
    m.ffn(L, il, m.mixed.data(), m.branch.data());
    dump((std::string("07_ffn_branch_") + std::to_string(il)).c_str(), m.branch.data(), m.E);
    if (dbg) std::fprintf(stderr, "L%u ffn  rms=%.4f res=%.4f\n", il, rms(m.branch.data(), m.E), rms(m.res.data(), m.hc_dim));
    m.hc_combine(m.res.data(), m.branch.data(), m.inject.data());
    dump((std::string("09_ffn_inject_") + std::to_string(il)).c_str(), m.inject_post.data(), m.hc);
    if (dbg) std::fprintf(stderr, "L%u ffn-combine res=%.4f inject=[%.3f %.3f %.3f %.3f]\n", il, rms(m.res.data(), m.hc_dim), m.inject[0], m.inject[1], m.inject[2], m.inject[3]);
    dump((std::string("08_res_") + std::to_string(il)).c_str(), m.res.data(), m.hc_dim);
  }

  std::memcpy(m.h_last.data(), m.res.data(), m.hc_dim * sizeof(float));

  // son karıştırıcı çıkış normalizasyonudur
  m.hc_mix(*m.head_norm, *m.head_down, *m.head_up, m.res.data(), m.mixed.data(), nullptr);
  matvec(*m.out_w, m.mixed.data(), m.logits.data());
  return m.logits;
}

const std::vector<float>& Qwen4Model::prefill(const std::vector<uint32_t>& tokens, uint32_t start_pos) {
  if (impl_->gpu_path && tokens.size() > 1) {
    for (size_t i = 0; i < tokens.size();) {
      const size_t n = std::min<size_t>(Impl::kChunkVal(), tokens.size() - i);
      impl_->prefill_gpu_batched(
          std::vector<uint32_t>(tokens.begin() + long(i), tokens.begin() + long(i + n)),
          start_pos + uint32_t(i));
      i += n;
    }
    return impl_->logits;
  }
  impl_->batch_logits.clear();
  for (size_t i = 0; i < tokens.size(); i++) {
    const auto& lg = forward(tokens[i], start_pos + uint32_t(i));
    impl_->batch_logits.insert(impl_->batch_logits.end(), lg.begin(), lg.end());
  }
  return impl_->logits;
}

const std::vector<float>& Qwen4Model::batch_logits() const { return impl_->batch_logits; }


void Qwen4Model::Impl::mtp_forward_gpu(uint32_t token, uint32_t pos, const float* h_in, float* h_out,
                                       float* logits_out) {
  init_gpu();
  GpuState& g = *gpu;
  GpuGraph& G = *g.graph;
  Layer& L = mtp;
  const uint32_t il = n_layer;

  dequant_row(*tok_embd, token, mixed.data());
  std::memcpy(g.mixed.contents(), mixed.data(), E * sizeof(float));
  std::memcpy(g.hb.contents(), h_in, hc_dim * sizeof(float));

  G.begin();
  G.rms_heads(g.mixed, *store.find("blk.40.nextn.enorm.weight"), g.mixed, E, cfg.rms_eps, 1);
  G.rms_heads(g.hb, *store.find("blk.40.nextn.hnorm.weight"), g.gate, hc_dim, cfg.rms_eps, 1);
  G.eh_build(g.mtp_eh, g.mixed, g.gate, E, hc);
  G.matmul(*store.find("blk.40.nextn.eh_proj.weight"), g.mtp_eh, g.mtp_res, hc);
  hc_mix_gpu(G, g.mtp_res, *L.hc_attn_norm, *L.hc_attn_down_inject, *L.hc_attn_up, true);
  // dikkat (blk.40 tam dikkat)
  G.matvec(*L.wq, g.mixed, g.qgate);
  G.split_qgate(g.qgate, g.q, g.z, n_head, head_dim);
  G.rms_rope_heads(g.q, *L.q_norm, head_dim, cfg.rms_eps, cfg.rope_dim, pos, cfg.rope_freq_base, n_head);
  G.matvec(*L.wk, g.mixed, g.k);
  G.matvec(*L.wv, g.mixed, g.v);
  G.rms_rope_heads(g.k, *L.k_norm, head_dim, cfg.rms_eps, cfg.rope_dim, pos, cfg.rope_freq_base, n_head_kv);
  G.kv_append(g.k, g.v, g.layers[il].kv_k, g.layers[il].kv_v, kv_dim, pos);
  {
    const uint32_t Gsz = il < cfg.compress_ratios.size() ? cfg.compress_ratios[il] : 0;
    const uint32_t idim = cfg.indexer_key_length;
    const bool use_idx = L.idx_q != nullptr && Gsz > 0 && cfg.indexer_top_k > 0 &&
                         pos + 1 > cfg.indexer_top_k;
    if (L.idx_q != nullptr) {
      G.matvec(*L.idx_k, g.mixed, g.ik);
      G.idx_append(g.ik, g.layers[il].idx_kv, idim, pos);
      if (Gsz > 0 && (pos + 1) % Gsz == 0)
        G.idx_pool_one(g.layers[il].idx_kv, g.layers[il].idx_pool, *L.idx_kn, idim, Gsz,
                       (pos + 1) / Gsz - 1, cfg.rope_dim, cfg.rope_freq_base, cfg.rms_eps);
    }
    if (use_idx) {
      const uint32_t ngroups = (pos + 1) / Gsz;
      const uint32_t keep = std::min(std::max(1u, cfg.indexer_top_k / Gsz), ngroups);
      G.matvec(*L.idx_q, g.mixed, g.iq);
      G.rms_rope_heads(g.iq, *L.idx_qn, idim, cfg.rms_eps, cfg.rope_dim, pos, cfg.rope_freq_base,
                       cfg.indexer_heads);
      G.idx_scores(g.iq, g.layers[il].idx_pool, g.iscores, idim, cfg.indexer_heads, ngroups);
      G.idx_select(g.iscores, g.sel, g.iused, ngroups, keep, Gsz, pos);
      const uint32_t n_sel = keep * Gsz + (pos + 1 - ngroups * Gsz);
      G.attn_sparse(g.q, g.layers[il].kv_k, g.layers[il].kv_v, g.attn_o, g.scores, g.sel,
                    head_dim, kv_dim, n_head, n_head_kv, n_sel);
    } else {
      G.attn_decode(g.q, g.layers[il].kv_k, g.layers[il].kv_v, g.attn_o, g.scores, head_dim, kv_dim,
                    n_head, n_head_kv, pos + 1);
    }
  }
  G.mul_sigmoid(g.attn_o, g.z, q_dim);
  G.matvec(*L.wo, g.attn_o, g.branch);
  G.hc_scatter(g.mtp_res, g.branch, g.inject_w, E, hc);
  hc_mix_gpu(G, g.mtp_res, *L.hc_ffn_norm, *L.hc_ffn_down_inject, *L.hc_ffn_up, true);
  G.matvec(*L.ffn_gate_inp, g.mixed, g.router);
  G.router_topk(g.router, g.idx, g.w, n_expert, n_used);
  G.moe_gate_up(*L.ffn_gate_exps, *L.ffn_up_exps, g.mixed, g.idx, g.h, E, n_ff);
  G.moe_down(*L.ffn_down_exps, g.h, g.part, g.idx, n_ff, E);
  G.matvec(*L.ffn_gate_shexp, g.mixed, g.shexp1);
  G.matvec(*L.ffn_up_shexp, g.mixed, g.shexp2);
  G.silu_mul(g.shexp1, g.shexp2, n_ff_shexp);
  G.matvec(*L.ffn_down_shexp, g.shexp1, g.shexp_out);
  G.dot_sigmoid_scale(g.sg_w[il], g.mixed, g.shexp_out, E, E);
  G.moe_combine(g.branch, g.part, g.w, g.shexp_out, E, n_used);
  G.hc_scatter(g.mtp_res, g.branch, g.inject_w, E, hc);
  hc_mix_gpu(G, g.mtp_res, *store.find("blk.40.nextn.hc_head_norm.weight"),
             *store.find("blk.40.nextn.hc_head_down.weight"),
             *store.find("blk.40.nextn.hc_head_up.weight"), false);
  G.matvec(*out_w, g.mixed, g.logits);
  auto tm0 = std::chrono::steady_clock::now();
  G.submit();
  if (std::getenv("M5Q_TIME") != nullptr) {
    auto tm1 = std::chrono::steady_clock::now();
    std::fprintf(stderr, "  gpu-mtp: çalıştırma=%.1fms\n",
                 std::chrono::duration<double, std::milli>(tm1 - tm0).count());
  }

  std::memcpy(h_out, g.mtp_res.contents(), hc_dim * sizeof(float));
  std::memcpy(logits_out, g.logits.contents(), vocab * sizeof(float));
}

std::vector<float> Qwen4Model::hidden() const {
  Impl& m = *impl_;
  if (m.gpu_path && m.gpu) {
    std::vector<float> h(m.hc_dim);
    std::memcpy(h.data(), m.gpu->res.contents(), m.hc_dim * sizeof(float));
    return h;
  }
  return m.h_last;
}

bool Qwen4Model::has_mtp() const { return impl_->cfg.nextn_layers > 0; }

Qwen4Model::GdnSnapshot Qwen4Model::gdn_snapshot() const {
  Impl& m = *impl_;
  GdnSnapshot sn;
  sn.s.resize(m.n_layer);
  sn.conv.resize(m.n_layer);
  if (m.gpu_path && m.gpu) {
    for (uint32_t il = 0; il < m.n_layer; il++) {
      const auto& ls = m.gpu->layers[il];
      if (ls.s.handle() == nullptr) continue;
      const float* sp = static_cast<const float*>(ls.s.contents());
      sn.s[il].assign(sp, sp + ls.s.size() / sizeof(float));
      const float* cp = static_cast<const float*>(ls.conv.contents());
      sn.conv[il].assign(cp, cp + ls.conv.size() / sizeof(float));
    }
    const float* ph = static_cast<const float*>(m.gpu->ple_conv_hist.contents());
    sn.ple_hist.assign(ph, ph + m.gpu->ple_conv_hist.size() / sizeof(float));
  } else {
    sn.s = m.gdn_s;
    sn.conv = m.gdn_conv;
  }
  sn.ple_conv = m.ple_conv;
  sn.ple_prev[0] = m.ple_prev[0];
  sn.ple_prev[1] = m.ple_prev[1];
  return sn;
}

void Qwen4Model::gdn_restore(const GdnSnapshot& snap) {
  Impl& m = *impl_;
  if (m.gpu_path && m.gpu) {
    for (uint32_t il = 0; il < m.n_layer && il < snap.s.size(); il++) {
      auto& ls = m.gpu->layers[il];
      if (ls.s.handle() == nullptr || snap.s[il].empty()) continue;
      std::memcpy(ls.s.contents(), snap.s[il].data(), snap.s[il].size() * sizeof(float));
      std::memcpy(ls.conv.contents(), snap.conv[il].data(), snap.conv[il].size() * sizeof(float));
    }
    if (!snap.ple_hist.empty())
      std::memcpy(m.gpu->ple_conv_hist.contents(), snap.ple_hist.data(),
                  snap.ple_hist.size() * sizeof(float));
  } else {
    m.gdn_s = snap.s;
    m.gdn_conv = snap.conv;
  }
  m.ple_conv = snap.ple_conv;
  m.ple_prev[0] = snap.ple_prev[0];
  m.ple_prev[1] = snap.ple_prev[1];
}

void Qwen4Model::spec_snapshot_begin(uint32_t tokens) {
  Impl& m = *impl_;
  m.spec_snap_T = tokens;
  if (!(m.gpu_path && m.gpu)) {  // CPU: GDN anlık kopyası yeterli
    m.spec_cpu_snap = gdn_snapshot();
    m.spec_snap_on = true;
    return;
  }
  if (m.spec_snap_s.size() != m.n_layer) {
    m.spec_snap_s.resize(m.n_layer);
    m.spec_snap_conv.resize(m.n_layer);
  }
  const uint32_t conv_channels = m.ssm_kd * m.ssm_nk * 2 + m.ssm_vd * m.ssm_nv;
  const uint32_t hist = m.cfg.ssm_conv_kernel > 0 ? m.cfg.ssm_conv_kernel - 1 : 0;
  const uint32_t ple_hist = (m.cfg.ple_conv_kernel - 1) * m.cfg.ple_ngram_size;
  for (uint32_t il = 0; il < m.n_layer; il++) {
    auto& ls = m.gpu->layers[il];
    const size_t ss = size_t(tokens) * m.ssm_nv * m.ssm_vd * m.ssm_vd * sizeof(float);
    if (ls.s.handle() != nullptr && m.spec_snap_s[il].size() != ss) m.spec_snap_s[il] = GpuBuffer(ss);
    const size_t cs = size_t(tokens) * hist * conv_channels * sizeof(float);
    if (ls.conv.handle() != nullptr && m.spec_snap_conv[il].size() != cs)
      m.spec_snap_conv[il] = GpuBuffer(cs);
  }
  const size_t ps = size_t(tokens) * ple_hist * m.hc_dim * sizeof(float);
  if (m.spec_snap_ple.size() != ps) m.spec_snap_ple = GpuBuffer(ps);
  m.spec_snap_on = true;
}

void Qwen4Model::spec_snapshot_restore(uint32_t accepted) {
  Impl& m = *impl_;
  if (!m.spec_snap_on) return;
  if (!(m.gpu_path && m.gpu)) {
    gdn_restore(m.spec_cpu_snap);
    return;
  }
  if (accepted + 1 >= m.spec_snap_T) return;  // son token sonrası = şu anki durum
  const uint32_t conv_channels = m.ssm_kd * m.ssm_nk * 2 + m.ssm_vd * m.ssm_nv;
  const uint32_t hist = m.cfg.ssm_conv_kernel > 0 ? m.cfg.ssm_conv_kernel - 1 : 0;
  const uint32_t ple_hist = (m.cfg.ple_conv_kernel - 1) * m.cfg.ple_ngram_size;
  for (uint32_t il = 0; il < m.n_layer; il++) {
    auto& ls = m.gpu->layers[il];
    if (ls.s.handle() != nullptr) {
      const size_t n = size_t(m.ssm_nv) * m.ssm_vd * m.ssm_vd;
      const float* src = static_cast<const float*>(m.spec_snap_s[il].contents()) + size_t(accepted) * n;
      std::memcpy(ls.s.contents(), src, n * sizeof(float));
    }
    if (ls.conv.handle() != nullptr) {
      const size_t n = size_t(hist) * conv_channels;
      const float* src = static_cast<const float*>(m.spec_snap_conv[il].contents()) + size_t(accepted) * n;
      std::memcpy(ls.conv.contents(), src, n * sizeof(float));
    }
  }
  const size_t pn = size_t(ple_hist) * m.hc_dim;
  const float* psrc = static_cast<const float*>(m.spec_snap_ple.contents()) + size_t(accepted) * pn;
  std::memcpy(m.gpu->ple_conv_hist.contents(), psrc, pn * sizeof(float));
}

void Qwen4Model::spec_snapshot_end() { impl_->spec_snap_on = false; }



const std::vector<float>& Qwen4Model::mtp_step(uint32_t token, uint32_t pos,
                                               const std::vector<float>& h_in,
                                               std::vector<float>& h_out) {
  Impl& m = *impl_;
  if (m.mtp_logits.empty()) m.mtp_logits.assign(m.vocab, 0.0f);
  h_out.assign(m.hc_dim, 0.0f);
  if (m.gpu_path) m.mtp_forward_gpu(token, pos, h_in.data(), h_out.data(), m.mtp_logits.data());
  else m.mtp_forward(token, pos, h_in.data(), h_out.data(), m.mtp_logits.data());
  return m.mtp_logits;
}

const std::vector<float>& Qwen4Model::forward_gpu(uint32_t token, uint32_t pos) {
  Impl& m = *impl_;
  m.batch_logits.clear();  // tek-token forward toplu logitleri geçersiz kılar
  if (pos >= m.n_ctx) throw std::runtime_error("forward_gpu: bağlam kapasitesi aşıldı");
  if (token >= m.vocab) throw std::runtime_error("forward_gpu: token aralık dışı");
  m.init_gpu();
  Impl::GpuState& g = *m.gpu;
  GpuGraph& G = *g.graph;

  // gömme satırı CPU'da çözülür, dört akışa yazılır
  dequant_row(*m.tok_embd, token, m.mixed.data());
  float* res = static_cast<float*>(g.res.contents());
  for (uint32_t s = 0; s < m.hc; s++) std::memcpy(res + s * m.E, m.mixed.data(), m.E * sizeof(float));

  const bool timing = std::getenv("M5Q_TIME") != nullptr;
  const char* dump_dir = std::getenv("M5Q_DUMP");
  auto dump = [&](const char* tag, const GpuBuffer& b, uint32_t n) {
    if (dump_dir == nullptr) return;
    FILE* f = std::fopen((std::string(dump_dir) + "/" + tag + ".f32").c_str(), "wb");
    if (f != nullptr) { std::fwrite(b.contents(), sizeof(float), n, f); std::fclose(f); }
  };
  auto tstart = std::chrono::steady_clock::now();
  uint32_t max_layer = m.n_layer;
  if (const char* ml = std::getenv("M5Q_MAXLAYER")) max_layer = std::min<uint32_t>(m.n_layer, uint32_t(std::atoi(ml)));
  G.begin();
  for (uint32_t il = 0; il < max_layer; il++) {
    Layer& L = m.layers[il];
    if (L.ple_key != nullptr && !m.nople) {
      std::vector<uint32_t> rows;
      m.ple_rows(token, rows);
      float* emb = static_cast<float*>(g.ple_emb.contents());
      const uint32_t dim = m.cfg.embed_per_layer_input;
      for (uint32_t h = 0; h < rows.size(); h++) dequant_row(*m.ple_table, rows[h], emb + size_t(h) * dim);
      G.matvec(*L.ple_key, g.ple_emb, g.ple_key);
      G.matvec(*L.ple_value, g.ple_emb, g.ple_value);
      G.rms_grouped(g.ple_key, *L.ple_norm_key, g.ple_key, m.E, m.cfg.rms_eps, m.hc);
      G.rms_grouped(g.res, *L.ple_norm_query, g.ple_query, m.E, m.cfg.rms_eps, m.hc);
      G.ple_gate(g.ple_key, g.ple_query, g.ple_value, g.ple_gated, g.ple_gatev, m.E, m.hc);
      G.rms_grouped(g.ple_gated, *L.ple_norm_conv, g.ple_norm, m.E, m.cfg.rms_eps, m.hc);
      G.conv_f32(g.ple_convw, g.ple_conv_hist, g.ple_norm, g.ple_convout, m.hc_dim, m.cfg.ple_conv_kernel,
                 m.cfg.ple_ngram_size, (m.cfg.ple_conv_kernel - 1) * m.cfg.ple_ngram_size, true);
      G.add(g.res, g.ple_gated, m.hc_dim);
      G.add(g.res, g.ple_convout, m.hc_dim);
    }

    m.hc_mix_gpu(G, g.res, *L.hc_attn_norm, *L.hc_attn_down_inject, *L.hc_attn_up, true);
    if (L.recurrent) {
      const uint32_t kd = m.ssm_kd, vd = m.ssm_vd, nk = m.ssm_nk, nv = m.ssm_nv;
      const uint32_t key_dim = kd * nk, value_dim = vd * nv;
      const uint32_t conv_channels = key_dim * 2 + value_dim;
      G.matvec(*L.wqkv_gate, g.mixed, g.qkv);
      G.matvec(*L.ssm_beta_alpha, g.mixed, g.lo);  // beta/g, gdn_delta_f içinde hesaplanır
      G.conv(*L.ssm_conv1d, g.layers[il].conv, g.qkv, g.conv_out, conv_channels, m.cfg.ssm_conv_kernel,
             1, m.cfg.ssm_conv_kernel - 1, true);
      G.l2_heads2(g.conv_out, kd, 1e-6f, nk, key_dim);
      G.gdn_delta_f(g.conv_out, 0, key_dim, 2 * key_dim, g.lo, *L.ssm_a, *L.ssm_dt, g.layers[il].s, g.o, kd, vd, nk, nv);
      if (L.ssm_out->type() == 0 || L.ssm_out->type() == 8) {
        G.matvec_gdnout(*L.ssm_out, g.o, g.qkv, conv_channels, *L.ssm_norm, g.branch, vd, nv, m.cfg.rms_eps);
      } else {
        G.gdn_norm_gated(g.o, g.qkv, conv_channels, *L.ssm_norm, vd, m.cfg.rms_eps, nv);
        G.matvec(*L.ssm_out, g.o, g.branch);
      }
    } else {
      G.matvec(*L.wq, g.mixed, g.qgate);
      G.split_qgate(g.qgate, g.q, g.z, m.n_head, m.head_dim);
      G.rms_rope_heads(g.q, *L.q_norm, m.head_dim, m.cfg.rms_eps, m.cfg.rope_dim, pos,
                       m.cfg.rope_freq_base, m.n_head);
      G.matvec(*L.wk, g.mixed, g.k);
      G.matvec(*L.wv, g.mixed, g.v);
      G.rms_rope_heads(g.k, *L.k_norm, m.head_dim, m.cfg.rms_eps, m.cfg.rope_dim, pos,
                       m.cfg.rope_freq_base, m.n_head_kv);
      const uint32_t Gsz = il < m.cfg.compress_ratios.size() ? m.cfg.compress_ratios[il] : 0;
      const uint32_t idim = m.cfg.indexer_key_length;
      const bool use_idx = idx_enabled() && L.idx_q != nullptr && Gsz > 0 && m.cfg.indexer_top_k > 0 &&
                           pos + 1 > m.cfg.indexer_top_k;
      if (L.idx_q != nullptr) {
        G.matvec(*L.idx_k, g.mixed, g.ik);
        G.idx_append(g.ik, g.layers[il].idx_kv, idim, pos);
        if (Gsz > 0 && (pos + 1) % Gsz == 0)
          G.idx_pool_one(g.layers[il].idx_kv, g.layers[il].idx_pool, *L.idx_kn, idim, Gsz,
                         (pos + 1) / Gsz - 1, m.cfg.rope_dim, m.cfg.rope_freq_base, m.cfg.rms_eps);
      }
      if (use_idx) {
        G.kv_append(g.k, g.v, g.layers[il].kv_k, g.layers[il].kv_v, m.kv_dim, pos);
        const uint32_t ngroups = (pos + 1) / Gsz;
        const uint32_t keep = std::min(std::max(1u, m.cfg.indexer_top_k / Gsz), ngroups);
        G.matvec(*L.idx_q, g.mixed, g.iq);
        G.rms_rope_heads(g.iq, *L.idx_qn, idim, m.cfg.rms_eps, m.cfg.rope_dim, pos,
                         m.cfg.rope_freq_base, m.cfg.indexer_heads);
        G.idx_scores(g.iq, g.layers[il].idx_pool, g.iscores, idim, m.cfg.indexer_heads, ngroups);
        if (ngroups <= 2048) G.idx_select_par(g.iscores, g.sel, ngroups, keep, Gsz, pos);
        else G.idx_select_par2(g.iscores, g.sel, g.iused, ngroups, keep, Gsz, pos);
        const uint32_t n_sel = keep * Gsz + (pos + 1 - ngroups * Gsz);
        G.attn_sparse(g.q, g.layers[il].kv_k, g.layers[il].kv_v, g.attn_o, g.scores, g.sel,
                      m.head_dim, m.kv_dim, m.n_head, m.n_head_kv, n_sel);
      } else {
        G.attn_decode_append(g.q, g.k, g.v, g.layers[il].kv_k, g.layers[il].kv_v, g.attn_o,
                             g.scores, m.head_dim, m.kv_dim, m.n_head, m.n_head_kv, pos);
      }
      G.mul_sigmoid(g.attn_o, g.z, m.q_dim);
      G.matvec(*L.wo, g.attn_o, g.branch);
    }
    G.hc_scatter(g.res, g.branch, g.inject_w, m.E, m.hc);

    m.hc_mix_gpu(G, g.res, *L.hc_ffn_norm, *L.hc_ffn_down_inject, *L.hc_ffn_up, true);
    G.matvec(*L.ffn_gate_inp, g.mixed, g.router);
    G.router_topk(g.router, g.idx, g.w, m.n_expert, m.n_used);
    G.moe_gate_up(*L.ffn_gate_exps, *L.ffn_up_exps, g.mixed, g.idx, g.h, m.E, m.n_ff);
    G.moe_down(*L.ffn_down_exps, g.h, g.part, g.idx, m.n_ff, m.E);
    G.matvec(*L.ffn_gate_shexp, g.mixed, g.shexp1);
    G.matvec(*L.ffn_up_shexp, g.mixed, g.shexp2);
    G.silu_mul(g.shexp1, g.shexp2, m.n_ff_shexp);
    G.matvec(*L.ffn_down_shexp, g.shexp1, g.shexp_out);
    GGUFTensorInfo sgi = *L.ffn_gate_inp_shexp->info;
    sgi.dims = {m.E, 1};
    const TensorRef sgw{L.ffn_gate_inp_shexp->file, &sgi, L.ffn_gate_inp_shexp->data};
    G.matvec(sgw, g.mixed, g.sg);
    G.sigmoid(g.sg, 1);
    G.mul_scalar_buf(g.shexp_out, g.sg, m.E);
    G.moe_combine(g.branch, g.part, g.w, g.shexp_out, m.E, m.n_used);
    dump((std::string("g07_ffn_branch_") + std::to_string(il)).c_str(), g.branch, m.E);
    G.hc_scatter(g.res, g.branch, g.inject_w, m.E, m.hc);
    dump((std::string("g08_res_") + std::to_string(il)).c_str(), g.res, m.hc_dim);
  }

  m.hc_mix_gpu(G, g.res, *m.head_norm, *m.head_down, *m.head_up, false);
  G.matvec(*m.out_w, g.mixed, g.logits);
  auto tenc = std::chrono::steady_clock::now();
  G.submit();
  if (timing) {
    auto tend = std::chrono::steady_clock::now();
    std::fprintf(stderr, "  gpu: kodlama=%.1fms çalıştırma=%.1fms\n",
                 std::chrono::duration<double, std::milli>(tenc - tstart).count(),
                 std::chrono::duration<double, std::milli>(tend - tenc).count());
  }

  std::memcpy(m.logits.data(), g.logits.contents(), m.vocab * sizeof(float));
  return m.logits;
}

const std::vector<uint64_t>& Qwen4Model::expert_counts() const { return impl_->exp_counts; }


Qwen4Model::StateSnapshot Qwen4Model::save_state(uint32_t pos) const {
  Impl& m = *impl_;
  if (m.gpu_path && m.gpu) {
    StateSnapshot sn;
    sn.pos = pos;
    sn.valid = true;
    sn.ple_prev[0] = m.ple_prev[0];
    sn.ple_prev[1] = m.ple_prev[1];
    const auto& g = *m.gpu;
    sn.ple_conv.assign(static_cast<const float*>(g.ple_conv_hist.contents()),
                       static_cast<const float*>(g.ple_conv_hist.contents()) + g.ple_conv_hist.size() / sizeof(float));
    const uint32_t nl = m.cfg.block_count;
    sn.gdn_s.assign(m.n_layer, {});
    sn.gdn_conv.assign(m.n_layer, {});
    sn.kv_k.assign(nl, {});
    sn.kv_v.assign(nl, {});
    sn.idx_kv.assign(nl, {});
    sn.idx_pool.assign(nl, {});
    for (uint32_t il = 0; il < nl; il++) {
      const auto& ls = g.layers[il];
      auto grab = [](const GpuBuffer& b, size_t floats) {
        std::vector<float> v(floats);
        if (b.handle() != nullptr && floats > 0)
          std::memcpy(v.data(), b.contents(), floats * sizeof(float));
        return v;
      };
      const size_t kk = size_t(pos) * m.kv_dim;
      if (ls.kv_k.handle() != nullptr) sn.kv_k[il] = grab(ls.kv_k, kk);
      if (ls.kv_v.handle() != nullptr) sn.kv_v[il] = grab(ls.kv_v, kk);
      if (ls.idx_kv.handle() != nullptr)
        sn.idx_kv[il] = grab(ls.idx_kv, size_t(pos) * m.cfg.indexer_key_length);
      if (ls.idx_pool.handle() != nullptr)
        sn.idx_pool[il] = grab(ls.idx_pool, ls.idx_pool.size() / sizeof(float));
      if (il < m.n_layer && ls.s.handle() != nullptr)
        sn.gdn_s[il] = grab(ls.s, ls.s.size() / sizeof(float));
      if (il < m.n_layer && ls.conv.handle() != nullptr)
        sn.gdn_conv[il] = grab(ls.conv, ls.conv.size() / sizeof(float));
    }
    // logits: toplu prefill g.logits'e yazmaz (logits_b kullanır); CPU kopyası her iki yolda da güncel
    sn.logits = m.logits;
    sn.h.assign(static_cast<const float*>(g.res.contents()),
                static_cast<const float*>(g.res.contents()) + m.hc_dim);
    return sn;
  }
  StateSnapshot sn;
  sn.pos = pos;
  sn.valid = true;
  sn.ple_prev[0] = m.ple_prev[0];
  sn.ple_prev[1] = m.ple_prev[1];
  sn.ple_conv = m.ple_conv;
  const uint32_t nl = m.cfg.block_count;
  sn.gdn_s = m.gdn_s;
  sn.gdn_conv = m.gdn_conv;
  sn.kv_k.resize(nl);
  sn.kv_v.resize(nl);
  sn.idx_kv.resize(nl);
  sn.idx_pool.assign(nl, {});  // CPU yolunda havuz yok (her token yeniden hesaplanır)
  for (uint32_t il = 0; il < nl; il++) {
    const size_t kk = size_t(pos) * m.kv_dim;
    if (!m.kv_k[il].empty()) sn.kv_k[il].assign(m.kv_k[il].begin(), m.kv_k[il].begin() + long(kk));
    if (!m.kv_v[il].empty()) sn.kv_v[il].assign(m.kv_v[il].begin(), m.kv_v[il].begin() + long(kk));
    const size_t ik = size_t(pos) * m.cfg.indexer_key_length;
    if (!m.idx_kv[il].empty()) sn.idx_kv[il].assign(m.idx_kv[il].begin(), m.idx_kv[il].begin() + long(ik));
  }
  sn.logits = m.logits;
  sn.h = m.h_last;
  return sn;
}

void Qwen4Model::restore_state(const StateSnapshot& sn) {
  Impl& m = *impl_;
  if (!sn.valid) return;
  if (m.gpu_path) {
    // GPU tamponları ilk forward'dan önce de kurulmalı: yoksa CPU dalına düşülür,
    // sonraki init_gpu() ise GPU KV'yi sıfırlayıp restore edilmiş durumu siler.
    m.init_gpu();
    auto& g = *m.gpu;
    m.ple_prev[0] = sn.ple_prev[0];
    m.ple_prev[1] = sn.ple_prev[1];
    if (g.ple_conv_hist.handle() != nullptr && !sn.ple_conv.empty())
      std::memcpy(g.ple_conv_hist.contents(), sn.ple_conv.data(),
                  std::min(sn.ple_conv.size(), g.ple_conv_hist.size() / sizeof(float)) * sizeof(float));
    for (uint32_t il = 0; il < sn.kv_k.size() && il < g.layers.size(); il++) {
      auto& ls = g.layers[il];
      auto put = [](const GpuBuffer& b, const std::vector<float>& v) {
        if (b.handle() != nullptr && !v.empty())
          std::memcpy(b.contents(), v.data(), std::min(v.size(), b.size() / sizeof(float)) * sizeof(float));
      };
      put(ls.kv_k, sn.kv_k[il]);
      put(ls.kv_v, sn.kv_v[il]);
      put(ls.idx_kv, sn.idx_kv[il]);
      put(ls.idx_pool, sn.idx_pool[il]);
      if (il < m.n_layer) {
        put(ls.s, sn.gdn_s[il]);
        put(ls.conv, sn.gdn_conv[il]);
      }
    }
    // CPU tarafı da tutarlı kalsın
    m.ple_conv = sn.ple_conv;
    if (!sn.logits.empty()) m.logits = sn.logits;
    if (!sn.h.empty()) {
      std::memcpy(g.res.contents(), sn.h.data(), std::min(sn.h.size(), size_t(m.hc_dim)) * sizeof(float));
      m.h_last = sn.h;
    }
    return;
  }
  m.ple_prev[0] = sn.ple_prev[0];
  m.ple_prev[1] = sn.ple_prev[1];
  m.ple_conv = sn.ple_conv;
  if (!sn.logits.empty()) m.logits = sn.logits;
  if (!sn.h.empty()) m.h_last = sn.h;
  m.gdn_s = sn.gdn_s;
  m.gdn_conv = sn.gdn_conv;
  for (uint32_t il = 0; il < sn.kv_k.size() && il < m.kv_k.size(); il++) {
    auto putc = [](std::vector<float>& dst, const std::vector<float>& src) {
      const size_t n = std::min(dst.size(), src.size());
      if (n > 0) std::memcpy(dst.data(), src.data(), n * sizeof(float));
    };
    putc(m.kv_k[il], sn.kv_k[il]);
    putc(m.kv_v[il], sn.kv_v[il]);
    putc(m.idx_kv[il], sn.idx_kv[il]);
  }
}

namespace {

bool wr_u32s(FILE* f, uint32_t v) { return std::fwrite(&v, 4, 1, f) == 1; }
bool rd_u32s(FILE* f, uint32_t& v) { return std::fread(&v, 4, 1, f) == 1; }
bool wr_floats(FILE* f, const float* p, size_t n) { return n == 0 || std::fwrite(p, 4, n, f) == n; }
bool wr_vec_hdr(FILE* f, size_t n) { return wr_u32s(f, uint32_t(n)); }
// GPU tamponundan akışla yaz (katman başına geçici tampon; tam snapshot kopyası yok).
bool wr_gpu_vec(FILE* f, const GpuBuffer& b, size_t floats) {
  if (!wr_vec_hdr(f, floats)) return false;
  if (floats == 0 || b.handle() == nullptr) return true;
  const size_t chunk = 1u << 20;
  std::vector<float> tmp(std::min(chunk, floats));
  for (size_t off = 0; off < floats; off += tmp.size()) {
    const size_t n = std::min(tmp.size(), floats - off);
    std::memcpy(tmp.data(), static_cast<const float*>(b.contents()) + off, n * sizeof(float));
    if (!wr_floats(f, tmp.data(), n)) return false;
  }
  return true;
}
bool wr_mem_vec(FILE* f, const float* p, size_t n) {
  return wr_vec_hdr(f, n) && wr_floats(f, p, n);
}
bool rd_into_temp(FILE* f, std::vector<float>& v) {
  uint32_t n = 0;
  if (!rd_u32s(f, n)) return false;
  v.resize(n);
  return n == 0 || std::fread(v.data(), 4, n, f) == n;
}
void put_gpu(const GpuBuffer& b, const std::vector<float>& v) {
  if (b.handle() != nullptr && !v.empty())
    std::memcpy(b.contents(), v.data(), std::min(v.size(), b.size() / sizeof(float)) * sizeof(float));
}

}  // namespace

// Akışlı snapshot yazımı: save_state()+write_snapshot çiftinin bellek dostu karşılığı.
bool Qwen4Model::save_state_file(const std::string& path, uint32_t pos,
                                 const std::vector<uint32_t>& ids) const {
  Impl& m = *impl_;
  const std::string tmp = path + ".tmp";
  FILE* f = std::fopen(tmp.c_str(), "wb");
  if (f == nullptr) return false;
  bool ok = std::fwrite("M5QPC1", 1, 6, f) == 6;
  ok = ok && wr_u32s(f, pos) && wr_u32s(f, uint32_t(ids.size()));
  for (uint32_t id : ids) ok = ok && wr_u32s(f, id);
  ok = ok && wr_u32s(f, m.ple_prev[0]) && wr_u32s(f, m.ple_prev[1]);
  const uint32_t nl = m.cfg.block_count;
  if (m.gpu_path && m.gpu) {
    const auto& g = *m.gpu;
    // ple_conv
    ok = ok && wr_mem_vec(f, static_cast<const float*>(g.ple_conv_hist.contents()),
                          g.ple_conv_hist.size() / sizeof(float));
    ok = ok && wr_mem_vec(f, m.logits.data(), m.logits.size());
    ok = ok && wr_mem_vec(f, static_cast<const float*>(g.res.contents()), m.hc_dim);
    ok = ok && wr_u32s(f, m.n_layer);
    for (uint32_t il = 0; il < m.n_layer && ok; il++) {
      const auto& ls = g.layers[il];
      ok = ls.s.handle() != nullptr ? wr_gpu_vec(f, ls.s, ls.s.size() / sizeof(float))
                                     : wr_vec_hdr(f, 0);
    }
    for (uint32_t il = 0; il < m.n_layer && ok; il++) {
      const auto& ls = g.layers[il];
      ok = ls.conv.handle() != nullptr ? wr_gpu_vec(f, ls.conv, ls.conv.size() / sizeof(float))
                                        : wr_vec_hdr(f, 0);
    }
    ok = ok && wr_u32s(f, nl);
    const size_t kk = size_t(pos) * m.kv_dim;
    const size_t ik = size_t(pos) * m.cfg.indexer_key_length;
    for (uint32_t il = 0; il < nl && ok; il++) {
      const auto& ls = g.layers[il];
      ok = ls.kv_k.handle() != nullptr ? wr_gpu_vec(f, ls.kv_k, kk) : wr_vec_hdr(f, 0);
      ok = ok && (ls.kv_v.handle() != nullptr ? wr_gpu_vec(f, ls.kv_v, kk) : wr_vec_hdr(f, 0));
      ok = ok && (ls.idx_kv.handle() != nullptr ? wr_gpu_vec(f, ls.idx_kv, ik) : wr_vec_hdr(f, 0));
      ok = ok && (ls.idx_pool.handle() != nullptr
                      ? wr_gpu_vec(f, ls.idx_pool, ls.idx_pool.size() / sizeof(float))
                      : wr_vec_hdr(f, 0));
    }
  } else {
    ok = ok && wr_mem_vec(f, m.ple_conv.data(), m.ple_conv.size());
    ok = ok && wr_mem_vec(f, m.logits.data(), m.logits.size());
    ok = ok && wr_mem_vec(f, m.h_last.data(), m.h_last.size());
    ok = ok && wr_u32s(f, uint32_t(m.gdn_s.size()));
    for (const auto& v : m.gdn_s) ok = ok && wr_mem_vec(f, v.data(), v.size());
    for (const auto& v : m.gdn_conv) ok = ok && wr_mem_vec(f, v.data(), v.size());
    ok = ok && wr_u32s(f, nl);
    const size_t kk = size_t(pos) * m.kv_dim;
    const size_t ik = size_t(pos) * m.cfg.indexer_key_length;
    for (uint32_t il = 0; il < nl && ok; il++) {
      auto wtrunc = [&](const std::vector<float>& v, size_t n) {
        return wr_mem_vec(f, v.data(), std::min(n, v.size()));
      };
      ok = il < m.kv_k.size() && !m.kv_k[il].empty() ? wtrunc(m.kv_k[il], kk) : wr_vec_hdr(f, 0);
      ok = ok && (il < m.kv_v.size() && !m.kv_v[il].empty() ? wtrunc(m.kv_v[il], kk) : wr_vec_hdr(f, 0));
      ok = ok && (il < m.idx_kv.size() && !m.idx_kv[il].empty() ? wtrunc(m.idx_kv[il], ik) : wr_vec_hdr(f, 0));
      ok = ok && wr_vec_hdr(f, 0);  // idx_pool: CPU yolunda yok
    }
  }
  if (std::fclose(f) != 0) ok = false;
  if (!ok) { std::remove(tmp.c_str()); return false; }
  return std::rename(tmp.c_str(), path.c_str()) == 0;
}

// Akışlı snapshot okuma+restore: her tensör geçici tamponda GPU/CPU hedefine kopyalanır.
bool Qwen4Model::restore_state_file(const std::string& path, std::vector<uint32_t>& ids,
                                    uint32_t& pos) {
  Impl& m = *impl_;
  FILE* f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) return false;
  char magic[6];
  uint32_t nids = 0;
  bool ok = std::fread(magic, 1, 6, f) == 6 && std::string(magic, 6) == "M5QPC1" &&
            rd_u32s(f, pos) && rd_u32s(f, nids);
  if (ok) {
    ids.resize(nids);
    for (uint32_t i = 0; i < nids && ok; i++) ok = rd_u32s(f, ids[i]);
  }
  uint32_t ple_prev[2] = {0, 0};
  ok = ok && rd_u32s(f, ple_prev[0]) && rd_u32s(f, ple_prev[1]);
  std::vector<float> ple_conv, logits, h;
  ok = ok && rd_into_temp(f, ple_conv) && rd_into_temp(f, logits) && rd_into_temp(f, h);
  const bool gpu = m.gpu_path;
  if (ok && gpu) m.init_gpu();
  if (ok) {
    m.ple_prev[0] = ple_prev[0];
    m.ple_prev[1] = ple_prev[1];
    m.ple_conv = ple_conv;
    if (!logits.empty()) m.logits = logits;
    if (!h.empty()) m.h_last = h;
  }
  if (ok && gpu) {
    auto& g = *m.gpu;
    if (g.ple_conv_hist.handle() != nullptr && !ple_conv.empty())
      std::memcpy(g.ple_conv_hist.contents(), ple_conv.data(),
                  std::min(ple_conv.size(), g.ple_conv_hist.size() / sizeof(float)) * sizeof(float));
    if (!h.empty())
      std::memcpy(g.res.contents(), h.data(), std::min(h.size(), size_t(m.hc_dim)) * sizeof(float));
  }
  ple_conv.clear(); ple_conv.shrink_to_fit();
  logits.clear(); logits.shrink_to_fit();
  h.clear(); h.shrink_to_fit();
  uint32_t ng = 0;
  ok = ok && rd_u32s(f, ng);
  std::vector<float> tmp;
  for (uint32_t il = 0; il < ng && ok; il++) {
    ok = rd_into_temp(f, tmp);
    if (ok && gpu && il < m.n_layer) put_gpu(m.gpu->layers[il].s, tmp);
    else if (ok && !gpu && il < m.gdn_s.size()) m.gdn_s[il] = tmp;
  }
  for (uint32_t il = 0; il < ng && ok; il++) {
    ok = rd_into_temp(f, tmp);
    if (ok && gpu && il < m.n_layer) put_gpu(m.gpu->layers[il].conv, tmp);
    else if (ok && !gpu && il < m.gdn_conv.size()) m.gdn_conv[il] = tmp;
  }
  uint32_t nkv = 0;
  ok = ok && rd_u32s(f, nkv);
  for (uint32_t il = 0; il < nkv && ok; il++) {
    for (int which = 0; which < 4 && ok; which++) {
      ok = rd_into_temp(f, tmp);
      if (!ok) break;
      if (gpu && il < m.gpu->layers.size()) {
        const auto& ls = m.gpu->layers[il];
        if (which == 0) put_gpu(ls.kv_k, tmp);
        else if (which == 1) put_gpu(ls.kv_v, tmp);
        else if (which == 2) put_gpu(ls.idx_kv, tmp);
        else put_gpu(ls.idx_pool, tmp);
      } else if (!gpu && il < m.kv_k.size()) {
        auto putc = [](std::vector<float>& dst, const std::vector<float>& src) {
          const size_t n = std::min(dst.size(), src.size());
          if (n > 0) std::memcpy(dst.data(), src.data(), n * sizeof(float));
        };
        if (which == 0) putc(m.kv_k[il], tmp);
        else if (which == 1) putc(m.kv_v[il], tmp);
        else if (which == 2) putc(m.idx_kv[il], tmp);
      }
    }
  }
  std::fclose(f);
  return ok;
}

uint32_t Qwen4Model::argmax() const {
  const auto& lg = impl_->logits;
  uint32_t best = 0;
  for (uint32_t i = 1; i < lg.size(); i++)
    if (lg[i] > lg[best]) best = i;
  return best;
}

}  // namespace m5qwen
