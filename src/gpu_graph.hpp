#pragma once
// Metal komut tamponu kodlayıcısı: bir token'ın tüm işlemleri tek tamponda.
#include <cstdint>
#include <memory>

#include "gpu.hpp"
#include "model.hpp"

namespace m5qwen {

// Şimdiye dek oluşan GPU komut tamponu hatalarının sayısı. Hata olan koşuda
// logits bayat kalır; ölçüm geçersiz sayılmalıdır.
int gpu_error_count();

// İşlemleri sırayla kodlar; submit() ile tek seferde çalıştırır.
class GpuGraph {
 public:
  GpuGraph();
  ~GpuGraph();
  GpuGraph(const GpuGraph&) = delete;
  GpuGraph& operator=(const GpuGraph&) = delete;

  // Yeni komut tamponu aç.
  void begin();
  // Kodlananları çalıştır ve bitmesini bekle.
  void submit();

  // ---- matvec ----
  void matvec(const TensorRef& w, const GpuBuffer& x, const GpuBuffer& y);
  // Toplu: X [in][T], Y [out][T]; tek dispatch ile T token.
  void matmul(const TensorRef& w, const GpuBuffer& x, const GpuBuffer& y, uint32_t tokens);
  void matmul_s(const TensorRef& w, const GpuBuffer& x, const GpuBuffer& y, uint32_t tokens,
                uint32_t x_stride);
  // Ağırlık satırını shared'e bir kez çözer (in <= 4096).
  void matmul_dq(const TensorRef& w, const GpuBuffer& x, const GpuBuffer& y, uint32_t tokens,
                 uint32_t x_stride);
  void matvec_expert(const TensorRef& w, uint64_t expert, const GpuBuffer& x, const GpuBuffer& y);

  // ---- normalizasyon ----
  // Akış başına (grup = n_embd) RMSNorm; w[hc*n_embd] gaması ile.
  void rms_grouped(const GpuBuffer& x, const TensorRef& w, const GpuBuffer& y, uint32_t n_embd,
                   float eps, uint32_t streams);
  // Kafa başına RMSNorm; w[head_dim].
  void rms_heads(const GpuBuffer& x, const TensorRef& w, const GpuBuffer& y, uint32_t head_dim,
                 float eps, uint32_t heads);

  // ---- öğe işlemleri ----
  void silu(const GpuBuffer& x, uint32_t n);
  void sigmoid(const GpuBuffer& x, uint32_t n);
  void mul_sigmoid(const GpuBuffer& a, const GpuBuffer& b, uint32_t n);
  void mul(const GpuBuffer& a, const GpuBuffer& b, uint32_t n);
  void add(const GpuBuffer& dst, const GpuBuffer& a, uint32_t n);
  void hc_scatter(const GpuBuffer& res, const GpuBuffer& block, const GpuBuffer& w, uint32_t n_embd,
                  uint32_t hc);
  void inject_weights(const GpuBuffer& lo, uint64_t offset_floats, const GpuBuffer& w, uint32_t hc);
  void l2_heads(const GpuBuffer& x, uint64_t offset_floats, uint32_t head_dim, float eps, uint32_t heads);
  void silu_scaled(const GpuBuffer& x, uint32_t n, float scale);
  void scale_scalar(const GpuBuffer& x, uint32_t n, float s);
  void mean_streams(const GpuBuffer& gated, const GpuBuffer& mixed, uint32_t n_embd, uint32_t hc);
  void gdn_beta_alpha(const GpuBuffer& lo, const TensorRef& ssm_a, const TensorRef& dt, const GpuBuffer& beta, const GpuBuffer& g, uint32_t nv);
  void ple_gate(const GpuBuffer& key, const GpuBuffer& query, const GpuBuffer& value, const GpuBuffer& gated, const GpuBuffer& gate, uint32_t n_embd, uint32_t hc);

  // ---- ssm / evrişim ----
  void conv(const TensorRef& w, const GpuBuffer& history, const GpuBuffer& x, const GpuBuffer& out,
            uint32_t channels, uint32_t kern, uint32_t dil, uint32_t hist, bool do_silu);
  void conv_f32(const GpuBuffer& w, const GpuBuffer& history, const GpuBuffer& x,
                const GpuBuffer& out, uint32_t channels, uint32_t kern, uint32_t dil,
                uint32_t hist, bool do_silu);
  void rope(const GpuBuffer& x, uint32_t heads, uint32_t head_dim, uint32_t n_rot, uint32_t pos,
            float freq_base);
  void gdn_delta(const GpuBuffer& qkv, uint64_t q_off, uint64_t k_off, uint64_t v_off,
                 const GpuBuffer& g, const GpuBuffer& beta, const GpuBuffer& state,
                 const GpuBuffer& out, uint32_t kd, uint32_t vd, uint32_t n_k_heads,
                 uint32_t n_v_heads);
  void gdn_norm_gated(const GpuBuffer& x, const GpuBuffer& z, uint64_t z_off, const TensorRef& w,
                      uint32_t vd, float eps, uint32_t n_v_heads);
  void split_qgate(const GpuBuffer& qg, const GpuBuffer& q, const GpuBuffer& gate, uint32_t n_head,
                   uint32_t hd);
  void sigmoid_mul_out(const GpuBuffer& out, const GpuBuffer& a, const GpuBuffer& b, uint32_t n);
  void hc_lo_post(const GpuBuffer& lo, uint32_t lr, const GpuBuffer& w, uint32_t hc);
  void sigmoid_mul_mean(const GpuBuffer& a, const GpuBuffer& b, const GpuBuffer& out, uint32_t n, uint32_t hc);
  void dot_sigmoid_scale(const GpuBuffer& w, const GpuBuffer& x, const GpuBuffer& out, uint32_t n,
                         uint32_t n_out);
  void l2_heads2(const GpuBuffer& x, uint32_t head_dim, float eps, uint32_t n_heads, uint64_t k_offset);
  void mul_scalar_buf(const GpuBuffer& a, const GpuBuffer& s, uint32_t n);

  // ---- dikkat ----
  void kv_append(const GpuBuffer& k, const GpuBuffer& v, const GpuBuffer& kcache,
                 const GpuBuffer& vcache, uint32_t kv_dim, uint32_t pos);
  void attn_decode(const GpuBuffer& q, const GpuBuffer& kcache, const GpuBuffer& vcache,
                   const GpuBuffer& out, const GpuBuffer& probs, uint32_t head_dim, uint32_t kv_dim,
                   uint32_t n_head, uint32_t n_head_kv, uint32_t n_kv);

  // ---- MoE ----
  void router_topk(const GpuBuffer& logits, const GpuBuffer& idx, const GpuBuffer& w,
                   uint32_t n_expert, uint32_t n_used);
  void moe_gate_up(const TensorRef& wg, const TensorRef& wu, const GpuBuffer& x, const GpuBuffer& idx,
                   const GpuBuffer& h, uint32_t in, uint32_t n_ff);
  void moe_down(const TensorRef& wd, const GpuBuffer& h, const GpuBuffer& part, const GpuBuffer& idx,
                uint32_t in_h, uint32_t n_embd);
  void moe_combine(const GpuBuffer& out, const GpuBuffer& part, const GpuBuffer& w,
                   const GpuBuffer& shexp, uint32_t n_embd, uint32_t n_used);

  // ---- toplu prefill ----
  void rms_grouped_b(const GpuBuffer& x, const TensorRef& w, const GpuBuffer& y, uint32_t n_embd,
                     uint32_t hc, float eps, uint32_t tokens);
  void rms_heads_b(const GpuBuffer& x, const TensorRef& w, const GpuBuffer& y, uint32_t head_dim,
                   uint32_t heads, float eps, uint32_t tokens);
  void l2_heads_b(const GpuBuffer& x, uint32_t head_dim, float eps, uint32_t heads, uint64_t k_offset,
                  uint32_t token_stride, uint32_t tokens);
  // snap verilirse token-başına geçmiş kopyası yazılır ([T][hist][channels] float).
  void conv_batch(const TensorRef& w, const GpuBuffer& history, const GpuBuffer& x, const GpuBuffer& out,
                  uint32_t channels, uint32_t kern, uint32_t dil, uint32_t hist, uint32_t tokens,
                  uint32_t in_stride, uint32_t out_stride, bool do_silu,
                  const GpuBuffer* snap = nullptr);
  void conv_batch_f32(const GpuBuffer& w, const GpuBuffer& history, const GpuBuffer& x,
                      const GpuBuffer& out, uint32_t channels, uint32_t kern, uint32_t dil,
                      uint32_t hist, uint32_t tokens, uint32_t in_stride, uint32_t out_stride,
                      bool do_silu, const GpuBuffer* snap = nullptr);
  void gdn_delta_f(const GpuBuffer& qkv, uint64_t q_off, uint64_t k_off, uint64_t v_off,
                   const GpuBuffer& lo, const TensorRef& ssm_a, const TensorRef& dt,
                   const GpuBuffer& state, const GpuBuffer& out, uint32_t kd, uint32_t vd,
                   uint32_t n_k_heads, uint32_t n_v_heads);
  // snap verilirse token-başına durum kopyası yazılır (spekülatif geri alma);
  // düzen: [T][nv][vd][vd] float.
  void gdn_delta_b(const GpuBuffer& qkv, const GpuBuffer& g, const GpuBuffer& beta,
                   const GpuBuffer& state, const GpuBuffer& out, uint32_t kd, uint32_t vd,
                   uint32_t nk, uint32_t nv, uint32_t tokens, uint32_t stride, uint32_t key_dim,
                   const GpuBuffer* snap = nullptr);
  void gdn_beta_alpha_b(const GpuBuffer& lo, const TensorRef& ssm_a, const TensorRef& dt,
                        const GpuBuffer& beta, const GpuBuffer& g, uint32_t nv, uint32_t tokens);
  void gdn_norm_gated_b(const GpuBuffer& x, const GpuBuffer& z, const TensorRef& w, uint32_t vd,
                        uint32_t nv, uint32_t z_stride, uint64_t z_off, float eps, uint32_t tokens);
  void rope_b(const GpuBuffer& x, uint32_t heads, uint32_t head_dim, uint32_t n_rot, uint32_t base_pos,
              float freq_base, uint32_t token_stride, uint32_t tokens);
  void split_qgate_b(const GpuBuffer& qg, const GpuBuffer& q, const GpuBuffer& gate, uint32_t n_head,
                     uint32_t hd, uint32_t tokens);
  void kv_append_b(const GpuBuffer& k, const GpuBuffer& v, const GpuBuffer& kcache,
                   const GpuBuffer& vcache, uint32_t kv_dim, uint32_t base_pos, uint32_t tokens);
  void attn_prefill_b(const GpuBuffer& q, const GpuBuffer& kcache, const GpuBuffer& vcache,
                      const GpuBuffer& out, const GpuBuffer& probs, uint32_t head_dim, uint32_t kv_dim,
                      uint32_t n_head, uint32_t n_head_kv, uint32_t base_pos, uint32_t probs_stride,
                      uint32_t tokens);
  void router_topk_b(const GpuBuffer& logits, const GpuBuffer& idx, const GpuBuffer& w,
                     uint32_t n_expert, uint32_t n_used, uint32_t tokens);
  void moe_gate_up_b(const TensorRef& wg, const TensorRef& wu, const GpuBuffer& x, const GpuBuffer& idx,
                     const GpuBuffer& h, uint32_t in, uint32_t n_ff, uint32_t n_used, uint32_t tokens);
  void moe_down_b(const TensorRef& wd, const GpuBuffer& h, const GpuBuffer& part, const GpuBuffer& idx,
                  uint32_t in_h, uint32_t n_embd, uint32_t n_used, uint32_t tokens);
  void moe_combine_b(const GpuBuffer& out, const GpuBuffer& part, const GpuBuffer& w,
                     const GpuBuffer& shexp, uint32_t n_embd, uint32_t n_used, uint32_t tokens);
  void ple_gate_b(const GpuBuffer& key, const GpuBuffer& query, const GpuBuffer& value,
                  const GpuBuffer& gated, const GpuBuffer& gate, uint32_t n_embd, uint32_t hc,
                  uint32_t tokens);
  void dot_sigmoid_scale_b(const GpuBuffer& w, const GpuBuffer& x, const GpuBuffer& out, uint32_t n,
                           uint32_t tokens);
  void hc_lo_post_b(const GpuBuffer& lo, uint32_t lr, const GpuBuffer& w, uint32_t hc, uint32_t tokens);
  void sigmoid_mul_mean_b(const GpuBuffer& a, const GpuBuffer& b, const GpuBuffer& out, uint32_t n,
                          uint32_t hc, uint32_t tokens);
  void hc_scatter_b(const GpuBuffer& res, const GpuBuffer& block, const GpuBuffer& w, uint32_t n_embd,
                    uint32_t hc, uint32_t tokens);

  // ---- QSA indexer ----
  void idx_append(const GpuBuffer& k, const GpuBuffer& cache, uint32_t idim, uint32_t pos);
  void idx_pool_one(const GpuBuffer& kcache, const GpuBuffer& pool, const TensorRef& gamma,
                    uint32_t idim, uint32_t group_size, uint32_t group, uint32_t n_rot,
                    float freq_base, float eps);
  void idx_scores(const GpuBuffer& q, const GpuBuffer& pool, const GpuBuffer& scores, uint32_t idim,
                  uint32_t ih, uint32_t ngroups);
  void idx_select_b_par(const GpuBuffer& scores, const GpuBuffer& sel, const GpuBuffer& used,
                        uint32_t max_groups, uint32_t keep, uint32_t group_size, uint32_t base_pos,
                        uint32_t sel_stride, uint32_t tokens);
  void idx_select_par2(const GpuBuffer& scores, const GpuBuffer& sel, const GpuBuffer& used,
                       uint32_t ngroups, uint32_t keep, uint32_t group_size, uint32_t pos);
  void idx_select_par(const GpuBuffer& scores, const GpuBuffer& sel, uint32_t ngroups,
                      uint32_t keep, uint32_t group_size, uint32_t pos);
  void idx_select(const GpuBuffer& scores, const GpuBuffer& sel, const GpuBuffer& used,
                  uint32_t ngroups, uint32_t keep, uint32_t group_size, uint32_t pos);
  void matvec_gdnout(const TensorRef& w, const GpuBuffer& x, const GpuBuffer& z, uint64_t z_off,
                     const TensorRef& gamma, const GpuBuffer& out, uint32_t vd, uint32_t nv,
                     float eps);
  void matvec_up_fused(const TensorRef& w, const GpuBuffer& lo, const GpuBuffer& out,
                       const GpuBuffer& inject_w, uint32_t hc);
  void silu_mul(const GpuBuffer& a, const GpuBuffer& b, uint32_t n);
  void rms_rope_heads(const GpuBuffer& x, const TensorRef& w, uint32_t head_dim, float eps,
                      uint32_t n_rot, uint32_t pos, float freq_base, uint32_t heads);
  void hc_down_rms(const GpuBuffer& res, const TensorRef& gamma, const TensorRef& down,
                   const GpuBuffer& out, uint32_t n_embd, uint32_t hc, float eps);
  void eh_build(const GpuBuffer& eh, const GpuBuffer& en, const GpuBuffer& hn, uint32_t n_embd,
                uint32_t hc);
  void idx_append_b(const GpuBuffer& k, const GpuBuffer& cache, uint32_t idim, uint32_t base_pos,
                    uint32_t tokens);
  void idx_scores_b(const GpuBuffer& q, const GpuBuffer& pool, const GpuBuffer& scores, uint32_t idim,
                    uint32_t ih, uint32_t base_pos, uint32_t group_size, uint32_t max_groups,
                    uint32_t tokens);
  void idx_select_b(const GpuBuffer& scores, const GpuBuffer& sel, const GpuBuffer& used,
                    uint32_t max_groups, uint32_t keep, uint32_t group_size, uint32_t base_pos,
                    uint32_t sel_stride, uint32_t tokens);
  void attn_sparse_b(const GpuBuffer& q, const GpuBuffer& kcache, const GpuBuffer& vcache,
                     const GpuBuffer& out, const GpuBuffer& probs, const GpuBuffer& sel,
                     uint32_t head_dim, uint32_t kv_dim, uint32_t n_head, uint32_t n_head_kv,
                     uint32_t sel_stride, uint32_t base_pos, uint32_t group_size, uint32_t keep_groups,
                     uint32_t tokens);
  void attn_decode_append(const GpuBuffer& q, const GpuBuffer& knew, const GpuBuffer& vnew,
                          const GpuBuffer& kcache, const GpuBuffer& vcache, const GpuBuffer& out,
                          const GpuBuffer& probs, uint32_t head_dim, uint32_t kv_dim, uint32_t n_head,
                          uint32_t n_head_kv, uint32_t pos);
  void attn_sparse(const GpuBuffer& q, const GpuBuffer& kcache, const GpuBuffer& vcache,
                   const GpuBuffer& out, const GpuBuffer& probs, const GpuBuffer& sel,
                   uint32_t head_dim, uint32_t kv_dim, uint32_t n_head, uint32_t n_head_kv,
                   uint32_t n_sel);

 private:
  struct Impl;
  Impl* impl_;
};

}  // namespace m5qwen
