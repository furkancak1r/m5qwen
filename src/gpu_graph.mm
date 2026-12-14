// Metal komut tamponu kodlayıcısı (yalnız resmi Metal API'si).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstring>

#include "gpu_graph.hpp"
#include "gpu_ops.hpp"
#include "quant.hpp"

namespace m5qwen {

struct GpuGraph::Impl {
  id<MTLCommandBuffer> cb = nil;
  id<MTLComputeCommandEncoder> enc = nil;
};

namespace {

id<MTLComputePipelineState> pipe(const char* name) {
  return (__bridge id<MTLComputePipelineState>)Gpu::get().pipeline(name);
}

id<MTLBuffer> buf(const GpuBuffer& b) { return (__bridge id<MTLBuffer>)b.handle(); }

void bind(id<MTLComputeCommandEncoder> enc, const GpuBuffer& b, NSUInteger idx, NSUInteger off = 0) {
  [enc setBuffer:buf(b) offset:off atIndex:idx];
}

void cst(id<MTLComputeCommandEncoder> enc, const void* p, size_t n, NSUInteger idx) {
  [enc setBytes:p length:n atIndex:idx];
}

void dispatch_threads(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p, NSUInteger total,
                      NSUInteger tg) {
  [enc setComputePipelineState:p];
  [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

void dispatch_groups(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p, NSUInteger groups,
                     NSUInteger tg) {
  [enc setComputePipelineState:p];
  [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

const char* matvec_kernel(uint32_t type) {
  switch (type) {
    case 0: return "matvec_f32";
    case 1: return "matvec_f16";
    case 30: return "matvec_bf16";
    case 8: return "matvec_q8_0";
    case 12: return "matvec_q4k";
    case 13: return "matvec_q5k";
    case 14: return "matvec_q6k";
    case 23: return "matvec_iq4xs";
    case 20: return "matvec_iq4nl";
    default: return nullptr;
  }
}

}  // namespace

GpuGraph::GpuGraph() : impl_(new Impl()) {}
GpuGraph::~GpuGraph() { delete impl_; }

void GpuGraph::begin() {
  id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)Gpu::get().queue_handle();
  impl_->cb = [q commandBuffer];
  impl_->enc = [impl_->cb computeCommandEncoder];
}

namespace {
int g_gpu_errors = 0;
}

int gpu_error_count() { return g_gpu_errors; }

void GpuGraph::submit() {
  [impl_->enc endEncoding];
  [impl_->cb commit];
  [impl_->cb waitUntilCompleted];
  // Sessiz GPU hatası ölçümleri bozar (ör. restore sonrası erken çıkan grafik).
  if (impl_->cb.status == MTLCommandBufferStatusError) {
    g_gpu_errors++;
    std::fprintf(stderr, "GPU komut tamponu HATASI: %s\n",
                 impl_->cb.error ? impl_->cb.error.localizedDescription.UTF8String : "?");
  }
  impl_->enc = nil;
  impl_->cb = nil;
}

void GpuGraph::matvec(const TensorRef& w, const GpuBuffer& x, const GpuBuffer& y) {
  const GpuTensor wt = gpu_tensor(w);
  const char* kn = matvec_kernel(w.type());
  if (kn == nullptr) return;
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe(kn)];
  bind(e, *wt.buf, 0, wt.offset);
  bind(e, x, 1);
  bind(e, y, 2);
  uint32_t cols = uint32_t(w.ne(0));
  cst(e, &cols, sizeof(cols), 3);
  uint32_t nrows = uint32_t(w.ne(1));
  cst(e, &nrows, sizeof(nrows), 4);
  [e dispatchThreadgroups:MTLSizeMake((nrows + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void GpuGraph::matmul_s(const TensorRef& w, const GpuBuffer& x, const GpuBuffer& y, uint32_t tokens,
                        uint32_t x_stride) {
  const GpuTensor wt = gpu_tensor(w);
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("matmul_rows_s")];
  bind(e, *wt.buf, 0, wt.offset);
  bind(e, x, 1);
  bind(e, y, 2);
  uint32_t in = uint32_t(w.ne(0));
  uint32_t out = uint32_t(w.ne(1));
  uint32_t etype = w.type();
  uint32_t rb = uint32_t(tensor_bytes(w.type(), in));
  cst(e, &in, sizeof(in), 3);
  cst(e, &out, sizeof(out), 4);
  cst(e, &tokens, sizeof(tokens), 5);
  cst(e, &etype, sizeof(etype), 6);
  cst(e, &rb, sizeof(rb), 7);
  cst(e, &x_stride, sizeof(x_stride), 8);
  [e dispatchThreadgroups:MTLSizeMake((out + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void GpuGraph::matmul_dq(const TensorRef& w, const GpuBuffer& x, const GpuBuffer& y, uint32_t tokens,
                         uint32_t x_stride) {
  const GpuTensor wt = gpu_tensor(w);
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("matmul_rows_dq")];
  bind(e, *wt.buf, 0, wt.offset);
  bind(e, x, 1);
  bind(e, y, 2);
  uint32_t in = uint32_t(w.ne(0));
  uint32_t out = uint32_t(w.ne(1));
  uint32_t etype = w.type();
  uint32_t rb = uint32_t(tensor_bytes(w.type(), in));
  cst(e, &in, sizeof(in), 3);
  cst(e, &out, sizeof(out), 4);
  cst(e, &tokens, sizeof(tokens), 5);
  cst(e, &etype, sizeof(etype), 6);
  cst(e, &rb, sizeof(rb), 7);
  cst(e, &x_stride, sizeof(x_stride), 8);
  [e dispatchThreadgroups:MTLSizeMake(out, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void GpuGraph::matmul(const TensorRef& w, const GpuBuffer& x, const GpuBuffer& y, uint32_t tokens) {
  const GpuTensor wt = gpu_tensor(w);
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("matmul_rows_s")];
  bind(e, *wt.buf, 0, wt.offset);
  bind(e, x, 1);
  bind(e, y, 2);
  uint32_t in = uint32_t(w.ne(0));
  uint32_t out = uint32_t(w.ne(1));
  uint32_t etype = w.type();
  uint32_t rb = uint32_t(tensor_bytes(w.type(), in));
  cst(e, &in, sizeof(in), 3);
  cst(e, &out, sizeof(out), 4);
  cst(e, &tokens, sizeof(tokens), 5);
  cst(e, &etype, sizeof(etype), 6);
  cst(e, &rb, sizeof(rb), 7);
  cst(e, &in, sizeof(in), 8);
  [e dispatchThreadgroups:MTLSizeMake((out + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void GpuGraph::matvec_expert(const TensorRef& w, uint64_t expert, const GpuBuffer& x, const GpuBuffer& y) {
  const GpuTensor wt = gpu_tensor(w);
  const char* kn = matvec_kernel(w.type());
  if (kn == nullptr) return;
  const uint64_t rows = w.ne(1);
  const uint64_t row_bytes = tensor_bytes(w.type(), w.ne(0));
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe(kn)];
  bind(e, *wt.buf, 0, wt.offset + expert * rows * row_bytes);
  bind(e, x, 1);
  bind(e, y, 2);
  uint32_t cols = uint32_t(w.ne(0));
  cst(e, &cols, sizeof(cols), 3);
  uint32_t nrows = uint32_t(rows);
  cst(e, &nrows, sizeof(nrows), 4);
  [e dispatchThreadgroups:MTLSizeMake((nrows + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void GpuGraph::rms_grouped(const GpuBuffer& x, const TensorRef& w, const GpuBuffer& y, uint32_t n_embd,
                           float eps, uint32_t streams) {
  const GpuTensor wt = gpu_tensor(w);
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("rms_norm_grouped")];
  bind(e, x, 0);
  bind(e, *wt.buf, 1, wt.offset);
  bind(e, y, 2);
  cst(e, &n_embd, sizeof(n_embd), 3);
  cst(e, &eps, sizeof(eps), 4);
  [e dispatchThreadgroups:MTLSizeMake(streams, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void GpuGraph::rms_heads(const GpuBuffer& x, const TensorRef& w, const GpuBuffer& y, uint32_t head_dim,
                         float eps, uint32_t heads) {
  const GpuTensor wt = gpu_tensor(w);
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("rms_norm_heads")];
  bind(e, x, 0);
  bind(e, *wt.buf, 1, wt.offset);
  bind(e, y, 2);
  cst(e, &head_dim, sizeof(head_dim), 3);
  cst(e, &eps, sizeof(eps), 4);
  [e dispatchThreadgroups:MTLSizeMake(heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void GpuGraph::l2_heads(const GpuBuffer& x, uint64_t offset_floats, uint32_t head_dim, float eps, uint32_t heads) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("l2_norm_heads")];
  bind(e, x, 0, offset_floats * sizeof(float));
  cst(e, &head_dim, sizeof(head_dim), 1);
  cst(e, &eps, sizeof(eps), 2);
  [e dispatchThreadgroups:MTLSizeMake(heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void GpuGraph::silu(const GpuBuffer& x, uint32_t n) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("silu_inplace")];
  bind(e, x, 0);
  cst(e, &n, sizeof(n), 1);
  dispatch_threads(e, pipe("silu_inplace"), n, 256);
}

void GpuGraph::sigmoid(const GpuBuffer& x, uint32_t n) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("sigmoid_inplace")];
  bind(e, x, 0);
  cst(e, &n, sizeof(n), 1);
  [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void GpuGraph::mul_sigmoid(const GpuBuffer& a, const GpuBuffer& b, uint32_t n) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("mul_sigmoid")];
  bind(e, a, 0);
  bind(e, b, 1);
  cst(e, &n, sizeof(n), 2);
  [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void GpuGraph::mul(const GpuBuffer& a, const GpuBuffer& b, uint32_t n) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("mul_inplace")];
  bind(e, a, 0);
  bind(e, b, 1);
  cst(e, &n, sizeof(n), 2);
  [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void GpuGraph::add(const GpuBuffer& dst, const GpuBuffer& a, uint32_t n) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("add_inplace")];
  bind(e, dst, 0);
  bind(e, a, 1);
  cst(e, &n, sizeof(n), 2);
  [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void GpuGraph::hc_scatter(const GpuBuffer& res, const GpuBuffer& block, const GpuBuffer& w,
                          uint32_t n_embd, uint32_t hc) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("hc_scatter_add")];
  bind(e, res, 0);
  bind(e, block, 1);
  bind(e, w, 2);
  cst(e, &n_embd, sizeof(n_embd), 3);
  cst(e, &hc, sizeof(hc), 4);
  [e dispatchThreads:MTLSizeMake(n_embd * hc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void GpuGraph::inject_weights(const GpuBuffer& lo, uint64_t offset_floats, const GpuBuffer& w, uint32_t hc) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("inject_weights")];
  bind(e, lo, 0, offset_floats * sizeof(float));
  bind(e, w, 1);
  cst(e, &hc, sizeof(hc), 2);
  [e dispatchThreads:MTLSizeMake(hc, 1, 1) threadsPerThreadgroup:MTLSizeMake(hc < 32 ? 32 : hc, 1, 1)];
}

void GpuGraph::conv(const TensorRef& w, const GpuBuffer& history, const GpuBuffer& x,
                    const GpuBuffer& out, uint32_t channels, uint32_t kern, uint32_t dil,
                    uint32_t hist, bool do_silu) {
  const GpuTensor wt = gpu_tensor(w);
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("conv_step")];
  bind(e, *wt.buf, 0, wt.offset);
  bind(e, history, 1);
  bind(e, x, 2);
  bind(e, out, 3);
  cst(e, &channels, sizeof(channels), 4);
  cst(e, &kern, sizeof(kern), 5);
  cst(e, &dil, sizeof(dil), 6);
  cst(e, &hist, sizeof(hist), 7);
  uint32_t silu_flag = do_silu ? 1u : 0u;
  cst(e, &silu_flag, sizeof(silu_flag), 8);
  [e dispatchThreadgroups:MTLSizeMake(channels, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
}

void GpuGraph::conv_f32(const GpuBuffer& w, const GpuBuffer& history, const GpuBuffer& x,
                       const GpuBuffer& out, uint32_t channels, uint32_t kern, uint32_t dil,
                       uint32_t hist, bool do_silu) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("conv_step")];
  bind(e, w, 0);
  bind(e, history, 1);
  bind(e, x, 2);
  bind(e, out, 3);
  cst(e, &channels, sizeof(channels), 4);
  cst(e, &kern, sizeof(kern), 5);
  cst(e, &dil, sizeof(dil), 6);
  cst(e, &hist, sizeof(hist), 7);
  uint32_t silu_flag = do_silu ? 1u : 0u;
  cst(e, &silu_flag, sizeof(silu_flag), 8);
  [e dispatchThreadgroups:MTLSizeMake(channels, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
}

void GpuGraph::rope(const GpuBuffer& x, uint32_t heads, uint32_t head_dim, uint32_t n_rot,
                    uint32_t pos, float freq_base) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("rope")];
  bind(e, x, 0);
  cst(e, &heads, sizeof(heads), 1);
  cst(e, &head_dim, sizeof(head_dim), 2);
  cst(e, &n_rot, sizeof(n_rot), 3);
  cst(e, &pos, sizeof(pos), 4);
  cst(e, &freq_base, sizeof(freq_base), 5);
  [e dispatchThreads:MTLSizeMake(heads * n_rot / 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

void GpuGraph::gdn_delta(const GpuBuffer& qkv, uint64_t q_off, uint64_t k_off, uint64_t v_off,
                         const GpuBuffer& g, const GpuBuffer& beta, const GpuBuffer& state,
                         const GpuBuffer& out, uint32_t kd, uint32_t vd, uint32_t n_k_heads,
                         uint32_t n_v_heads) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("gdn_delta")];
  bind(e, qkv, 0, q_off * sizeof(float));
  bind(e, qkv, 1, k_off * sizeof(float));
  bind(e, qkv, 2, v_off * sizeof(float));
  bind(e, g, 3);
  bind(e, beta, 4);
  bind(e, state, 5);
  bind(e, out, 6);
  cst(e, &kd, sizeof(kd), 7);
  cst(e, &vd, sizeof(vd), 8);
  cst(e, &n_k_heads, sizeof(n_k_heads), 9);
  [e dispatchThreadgroups:MTLSizeMake(n_v_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void GpuGraph::gdn_norm_gated(const GpuBuffer& x, const GpuBuffer& z, uint64_t z_off, const TensorRef& w,
                              uint32_t vd, float eps, uint32_t n_v_heads) {
  const GpuTensor wt = gpu_tensor(w);
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("gdn_norm_gated")];
  bind(e, x, 0);
  bind(e, z, 1, z_off * sizeof(float));
  bind(e, *wt.buf, 2, wt.offset);
  cst(e, &vd, sizeof(vd), 3);
  cst(e, &eps, sizeof(eps), 4);
  [e dispatchThreadgroups:MTLSizeMake(n_v_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void GpuGraph::kv_append(const GpuBuffer& k, const GpuBuffer& v, const GpuBuffer& kcache,
                        const GpuBuffer& vcache, uint32_t kv_dim, uint32_t pos) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("kv_append")];
  bind(e, k, 0);
  bind(e, v, 1);
  bind(e, kcache, 2);
  bind(e, vcache, 3);
  cst(e, &kv_dim, sizeof(kv_dim), 4);
  cst(e, &pos, sizeof(pos), 5);
  [e dispatchThreads:MTLSizeMake(kv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void GpuGraph::attn_decode(const GpuBuffer& q, const GpuBuffer& kcache, const GpuBuffer& vcache,
                           const GpuBuffer& out, const GpuBuffer& probs, uint32_t head_dim,
                           uint32_t kv_dim, uint32_t n_head, uint32_t n_head_kv, uint32_t n_kv) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("attn_decode")];
  bind(e, q, 0);
  bind(e, kcache, 1);
  bind(e, vcache, 2);
  bind(e, out, 3);
  cst(e, &head_dim, sizeof(head_dim), 4);
  cst(e, &kv_dim, sizeof(kv_dim), 5);
  cst(e, &n_head, sizeof(n_head), 6);
  cst(e, &n_head_kv, sizeof(n_head_kv), 7);
  cst(e, &n_kv, sizeof(n_kv), 8);
  bind(e, probs, 9);
  [e dispatchThreadgroups:MTLSizeMake(n_head, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void GpuGraph::router_topk(const GpuBuffer& logits, const GpuBuffer& idx, const GpuBuffer& w,
                           uint32_t n_expert, uint32_t n_used) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("router_topk")];
  bind(e, logits, 0);
  bind(e, idx, 1);
  bind(e, w, 2);
  cst(e, &n_expert, sizeof(n_expert), 3);
  cst(e, &n_used, sizeof(n_used), 4);
  [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void GpuGraph::moe_gate_up(const TensorRef& wg, const TensorRef& wu, const GpuBuffer& x,
                           const GpuBuffer& idx, const GpuBuffer& h, uint32_t in, uint32_t n_ff) {
  const GpuTensor g = gpu_tensor(wg);
  const GpuTensor u = gpu_tensor(wu);
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("moe_gate_up")];
  bind(e, *g.buf, 0, g.offset);
  bind(e, *u.buf, 1, u.offset);
  bind(e, x, 2);
  bind(e, idx, 3);
  bind(e, h, 4);
  cst(e, &in, sizeof(in), 5);
  cst(e, &n_ff, sizeof(n_ff), 6);
  uint32_t etype = wg.type();
  cst(e, &etype, sizeof(etype), 7);
  uint32_t row_bytes = uint32_t(tensor_bytes(wg.type(), in));
  cst(e, &row_bytes, sizeof(row_bytes), 8);
  const uint32_t n_used = uint32_t(h.size() / 4 / n_ff);
  [e dispatchThreadgroups:MTLSizeMake(uint64_t(n_ff) * n_used, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

void GpuGraph::moe_down(const TensorRef& wd, const GpuBuffer& h, const GpuBuffer& part,
                        const GpuBuffer& idx, uint32_t in_h, uint32_t n_embd) {
  const GpuTensor d = gpu_tensor(wd);
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("moe_down")];
  bind(e, *d.buf, 0, d.offset);
  bind(e, h, 1);
  bind(e, part, 2);
  cst(e, &in_h, sizeof(in_h), 3);
  cst(e, &n_embd, sizeof(n_embd), 4);
  uint32_t etype = wd.type();
  cst(e, &etype, sizeof(etype), 5);
  uint32_t row_bytes = uint32_t(tensor_bytes(wd.type(), in_h));
  cst(e, &row_bytes, sizeof(row_bytes), 6);
  bind(e, idx, 7);
  const uint32_t n_used = uint32_t(part.size() / 4 / n_embd);
  [e dispatchThreadgroups:MTLSizeMake(uint64_t(n_embd) * n_used, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

void GpuGraph::moe_combine(const GpuBuffer& out, const GpuBuffer& part, const GpuBuffer& w,
                           const GpuBuffer& shexp, uint32_t n_embd, uint32_t n_used) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("moe_combine")];
  bind(e, out, 0);
  bind(e, part, 1);
  bind(e, w, 2);
  bind(e, shexp, 3);
  cst(e, &n_embd, sizeof(n_embd), 4);
  cst(e, &n_used, sizeof(n_used), 5);
  [e dispatchThreads:MTLSizeMake(n_embd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void GpuGraph::silu_scaled(const GpuBuffer& x, uint32_t n, float scale) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("silu_scaled")];
  bind(e, x, 0);
  cst(e, &n, sizeof(n), 1);
  cst(e, &scale, sizeof(scale), 2);
  [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void GpuGraph::scale_scalar(const GpuBuffer& x, uint32_t n, float s) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("scale_scalar")];
  bind(e, x, 0);
  cst(e, &n, sizeof(n), 1);
  cst(e, &s, sizeof(s), 2);
  [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void GpuGraph::mean_streams(const GpuBuffer& gated, const GpuBuffer& mixed, uint32_t n_embd, uint32_t hc) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("mean_streams")];
  bind(e, gated, 0);
  bind(e, mixed, 1);
  cst(e, &n_embd, sizeof(n_embd), 2);
  cst(e, &hc, sizeof(hc), 3);
  [e dispatchThreads:MTLSizeMake(n_embd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void GpuGraph::gdn_beta_alpha(const GpuBuffer& lo, const TensorRef& ssm_a, const TensorRef& dt,
                             const GpuBuffer& beta, const GpuBuffer& g, uint32_t nv) {
  const GpuTensor at = gpu_tensor(ssm_a);
  const GpuTensor dtb = gpu_tensor(dt);
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("gdn_beta_alpha")];
  bind(e, lo, 0);
  bind(e, *at.buf, 1, at.offset);
  bind(e, *dtb.buf, 2, dtb.offset);
  bind(e, beta, 3);
  bind(e, g, 4);
  cst(e, &nv, sizeof(nv), 5);
  [e dispatchThreads:MTLSizeMake(nv, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

void GpuGraph::ple_gate(const GpuBuffer& key, const GpuBuffer& query, const GpuBuffer& value,
                       const GpuBuffer& gated, const GpuBuffer& gate, uint32_t n_embd, uint32_t hc) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("ple_gate")];
  bind(e, key, 0);
  bind(e, query, 1);
  bind(e, value, 2);
  bind(e, gated, 3);
  bind(e, gate, 4);
  cst(e, &n_embd, sizeof(n_embd), 5);
  cst(e, &hc, sizeof(hc), 6);
  [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void GpuGraph::split_qgate(const GpuBuffer& qg, const GpuBuffer& q, const GpuBuffer& gate,
                           uint32_t n_head, uint32_t hd) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("split_qgate")];
  bind(e, qg, 0);
  bind(e, q, 1);
  bind(e, gate, 2);
  cst(e, &n_head, sizeof(n_head), 3);
  cst(e, &hd, sizeof(hd), 4);
  [e dispatchThreads:MTLSizeMake(n_head * hd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void GpuGraph::mul_scalar_buf(const GpuBuffer& a, const GpuBuffer& s, uint32_t n) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("mul_scalar_buf")];
  bind(e, a, 0);
  bind(e, s, 1);
  cst(e, &n, sizeof(n), 2);
  [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void GpuGraph::sigmoid_mul_out(const GpuBuffer& out, const GpuBuffer& a, const GpuBuffer& b, uint32_t n) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("sigmoid_mul_out")];
  bind(e, out, 0); bind(e, a, 1); bind(e, b, 2);
  cst(e, &n, sizeof(n), 3);
  [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void GpuGraph::dot_sigmoid_scale(const GpuBuffer& w, const GpuBuffer& x, const GpuBuffer& out, uint32_t n,
                                uint32_t n_out) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("dot_sigmoid_scale")];
  bind(e, w, 0); bind(e, x, 1); bind(e, out, 2);
  cst(e, &n, sizeof(n), 3);
  cst(e, &n_out, sizeof(n_out), 4);
  [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void GpuGraph::l2_heads2(const GpuBuffer& x, uint32_t head_dim, float eps, uint32_t n_heads, uint64_t k_offset) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("l2_heads2")];
  bind(e, x, 0);
  cst(e, &head_dim, sizeof(head_dim), 1);
  cst(e, &eps, sizeof(eps), 2);
  cst(e, &n_heads, sizeof(n_heads), 3);
  uint32_t ko = uint32_t(k_offset);
  cst(e, &ko, sizeof(ko), 4);
  [e dispatchThreadgroups:MTLSizeMake(2 * n_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void GpuGraph::hc_lo_post(const GpuBuffer& lo, uint32_t lr, const GpuBuffer& w, uint32_t hc) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("hc_lo_post")];
  bind(e, lo, 0); bind(e, w, 1);
  cst(e, &lr, sizeof(lr), 2);
  cst(e, &hc, sizeof(hc), 3);
  [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void GpuGraph::sigmoid_mul_mean(const GpuBuffer& a, const GpuBuffer& b, const GpuBuffer& out, uint32_t n, uint32_t hc) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("sigmoid_mul_mean")];
  bind(e, a, 0); bind(e, b, 1); bind(e, out, 2);
  cst(e, &n, sizeof(n), 3);
  cst(e, &hc, sizeof(hc), 4);
  [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}


void GpuGraph::rms_grouped_b(const GpuBuffer& x, const TensorRef& w, const GpuBuffer& y, uint32_t n_embd,
                             uint32_t hc, float eps, uint32_t tokens) {
  const GpuTensor wt = gpu_tensor(w);
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("rms_grouped_b")];
  bind(e, x, 0); bind(e, *wt.buf, 1, wt.offset); bind(e, y, 2);
  cst(e, &n_embd, sizeof(n_embd), 3); cst(e, &hc, sizeof(hc), 4);
  cst(e, &eps, sizeof(eps), 5); cst(e, &tokens, sizeof(tokens), 6);
  [e dispatchThreadgroups:MTLSizeMake(uint64_t(tokens) * hc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void GpuGraph::rms_heads_b(const GpuBuffer& x, const TensorRef& w, const GpuBuffer& y, uint32_t head_dim,
                           uint32_t heads, float eps, uint32_t tokens) {
  const GpuTensor wt = gpu_tensor(w);
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("rms_heads_b")];
  bind(e, x, 0); bind(e, *wt.buf, 1, wt.offset); bind(e, y, 2);
  cst(e, &head_dim, sizeof(head_dim), 3); cst(e, &heads, sizeof(heads), 4);
  cst(e, &eps, sizeof(eps), 5);
  [e dispatchThreadgroups:MTLSizeMake(uint64_t(tokens) * heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void GpuGraph::l2_heads_b(const GpuBuffer& x, uint32_t head_dim, float eps, uint32_t heads,
                          uint64_t k_offset, uint32_t token_stride, uint32_t tokens) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("l2_heads_b")];
  bind(e, x, 0);
  cst(e, &head_dim, sizeof(head_dim), 1); cst(e, &eps, sizeof(eps), 2);
  cst(e, &heads, sizeof(heads), 3);
  uint32_t ko = uint32_t(k_offset);
  cst(e, &ko, sizeof(ko), 4); cst(e, &token_stride, sizeof(token_stride), 5);
  [e dispatchThreadgroups:MTLSizeMake(uint64_t(tokens) * 2 * heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void GpuGraph::conv_batch(const TensorRef& w, const GpuBuffer& history, const GpuBuffer& x,
                          const GpuBuffer& out, uint32_t channels, uint32_t kern, uint32_t dil,
                          uint32_t hist, uint32_t tokens, uint32_t in_stride, uint32_t out_stride,
                          bool do_silu, const GpuBuffer* snap) {
  const GpuTensor wt = gpu_tensor(w);
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("conv_batch")];
  bind(e, *wt.buf, 0, wt.offset); bind(e, history, 1); bind(e, x, 2); bind(e, out, 3);
  cst(e, &channels, sizeof(channels), 4); cst(e, &kern, sizeof(kern), 5);
  cst(e, &dil, sizeof(dil), 6); cst(e, &hist, sizeof(hist), 7);
  cst(e, &tokens, sizeof(tokens), 8); cst(e, &in_stride, sizeof(in_stride), 9);
  cst(e, &out_stride, sizeof(out_stride), 10);
  uint32_t sf = do_silu ? 1u : 0u;
  cst(e, &sf, sizeof(sf), 11);
  const uint32_t snap_on = snap != nullptr ? 1u : 0u;
  bind(e, snap != nullptr ? *snap : history, 12);
  cst(e, &snap_on, sizeof(snap_on), 13);
  [e dispatchThreads:MTLSizeMake(channels, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void GpuGraph::conv_batch_f32(const GpuBuffer& w, const GpuBuffer& history, const GpuBuffer& x,
                              const GpuBuffer& out, uint32_t channels, uint32_t kern, uint32_t dil,
                              uint32_t hist, uint32_t tokens, uint32_t in_stride, uint32_t out_stride,
                              bool do_silu, const GpuBuffer* snap) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("conv_batch")];
  bind(e, w, 0); bind(e, history, 1); bind(e, x, 2); bind(e, out, 3);
  cst(e, &channels, sizeof(channels), 4); cst(e, &kern, sizeof(kern), 5);
  cst(e, &dil, sizeof(dil), 6); cst(e, &hist, sizeof(hist), 7);
  cst(e, &tokens, sizeof(tokens), 8); cst(e, &in_stride, sizeof(in_stride), 9);
  cst(e, &out_stride, sizeof(out_stride), 10);
  uint32_t sf = do_silu ? 1u : 0u;
  cst(e, &sf, sizeof(sf), 11);
  const uint32_t snap_on = snap != nullptr ? 1u : 0u;
  bind(e, snap != nullptr ? *snap : history, 12);
  cst(e, &snap_on, sizeof(snap_on), 13);
  [e dispatchThreads:MTLSizeMake(channels, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void GpuGraph::gdn_delta_b(const GpuBuffer& qkv, const GpuBuffer& g, const GpuBuffer& beta,
                           const GpuBuffer& state, const GpuBuffer& out, uint32_t kd, uint32_t vd,
                           uint32_t nk, uint32_t nv, uint32_t tokens, uint32_t stride,
                           uint32_t key_dim, const GpuBuffer* snap) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("gdn_delta_b")];
  bind(e, qkv, 0); bind(e, g, 1); bind(e, beta, 2); bind(e, state, 3); bind(e, out, 4);
  cst(e, &kd, sizeof(kd), 5); cst(e, &vd, sizeof(vd), 6); cst(e, &nk, sizeof(nk), 7);
  cst(e, &nv, sizeof(nv), 8); cst(e, &tokens, sizeof(tokens), 9);
  cst(e, &stride, sizeof(stride), 10); cst(e, &key_dim, sizeof(key_dim), 11);
  const uint32_t snap_on = snap != nullptr ? 1u : 0u;
  // Metal bağlanmayan tampon argümanı tanımsız bırakır: snap yoksa state'i
  // yer tutucu olarak bağla, snap_on=0 çekirdekte erişimi engeller.
  bind(e, snap != nullptr ? *snap : state, 12);
  cst(e, &snap_on, sizeof(snap_on), 13);
  [e dispatchThreadgroups:MTLSizeMake(nv, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void GpuGraph::gdn_beta_alpha_b(const GpuBuffer& lo, const TensorRef& ssm_a, const TensorRef& dt,
                                const GpuBuffer& beta, const GpuBuffer& g, uint32_t nv,
                                uint32_t tokens) {
  const GpuTensor at = gpu_tensor(ssm_a);
  const GpuTensor dtb = gpu_tensor(dt);
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("gdn_beta_alpha_b")];
  bind(e, lo, 0); bind(e, *at.buf, 1, at.offset); bind(e, *dtb.buf, 2, dtb.offset);
  bind(e, beta, 3); bind(e, g, 4);
  cst(e, &nv, sizeof(nv), 5);
  [e dispatchThreads:MTLSizeMake(uint64_t(tokens) * nv, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

void GpuGraph::gdn_norm_gated_b(const GpuBuffer& x, const GpuBuffer& z, const TensorRef& w, uint32_t vd,
                                uint32_t nv, uint32_t z_stride, uint64_t z_off, float eps,
                                uint32_t tokens) {
  const GpuTensor wt = gpu_tensor(w);
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("gdn_norm_gated_b")];
  bind(e, x, 0); bind(e, z, 1); bind(e, *wt.buf, 2, wt.offset);
  cst(e, &vd, sizeof(vd), 3); cst(e, &nv, sizeof(nv), 4);
  cst(e, &z_stride, sizeof(z_stride), 5);
  uint32_t zo = uint32_t(z_off);
  cst(e, &zo, sizeof(zo), 6); cst(e, &eps, sizeof(eps), 7);
  [e dispatchThreadgroups:MTLSizeMake(uint64_t(tokens) * nv, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void GpuGraph::rope_b(const GpuBuffer& x, uint32_t heads, uint32_t head_dim, uint32_t n_rot,
                      uint32_t base_pos, float freq_base, uint32_t token_stride, uint32_t tokens) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("rope_b")];
  bind(e, x, 0);
  cst(e, &heads, sizeof(heads), 1); cst(e, &head_dim, sizeof(head_dim), 2);
  cst(e, &n_rot, sizeof(n_rot), 3); cst(e, &base_pos, sizeof(base_pos), 4);
  cst(e, &freq_base, sizeof(freq_base), 5); cst(e, &token_stride, sizeof(token_stride), 6);
  [e dispatchThreads:MTLSizeMake(uint64_t(tokens) * heads * n_rot / 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

void GpuGraph::split_qgate_b(const GpuBuffer& qg, const GpuBuffer& q, const GpuBuffer& gate,
                             uint32_t n_head, uint32_t hd, uint32_t tokens) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("split_qgate_b")];
  bind(e, qg, 0); bind(e, q, 1); bind(e, gate, 2);
  cst(e, &n_head, sizeof(n_head), 3); cst(e, &hd, sizeof(hd), 4);
  [e dispatchThreads:MTLSizeMake(uint64_t(tokens) * n_head * hd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void GpuGraph::kv_append_b(const GpuBuffer& k, const GpuBuffer& v, const GpuBuffer& kcache,
                           const GpuBuffer& vcache, uint32_t kv_dim, uint32_t base_pos,
                           uint32_t tokens) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("kv_append_b")];
  bind(e, k, 0); bind(e, v, 1); bind(e, kcache, 2); bind(e, vcache, 3);
  cst(e, &kv_dim, sizeof(kv_dim), 4); cst(e, &base_pos, sizeof(base_pos), 5);
  [e dispatchThreads:MTLSizeMake(uint64_t(tokens) * kv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void GpuGraph::attn_prefill_b(const GpuBuffer& q, const GpuBuffer& kcache, const GpuBuffer& vcache,
                              const GpuBuffer& out, const GpuBuffer& probs, uint32_t head_dim,
                              uint32_t kv_dim, uint32_t n_head, uint32_t n_head_kv, uint32_t base_pos,
                              uint32_t probs_stride, uint32_t tokens) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("attn_prefill_b")];
  bind(e, q, 0); bind(e, kcache, 1); bind(e, vcache, 2); bind(e, out, 3);
  cst(e, &head_dim, sizeof(head_dim), 4); cst(e, &kv_dim, sizeof(kv_dim), 5);
  cst(e, &n_head, sizeof(n_head), 6); cst(e, &n_head_kv, sizeof(n_head_kv), 7);
  cst(e, &base_pos, sizeof(base_pos), 8);
  bind(e, probs, 9);
  cst(e, &probs_stride, sizeof(probs_stride), 10);
  [e dispatchThreadgroups:MTLSizeMake(uint64_t(tokens) * n_head, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void GpuGraph::router_topk_b(const GpuBuffer& logits, const GpuBuffer& idx, const GpuBuffer& w,
                             uint32_t n_expert, uint32_t n_used, uint32_t tokens) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("router_topk_b")];
  bind(e, logits, 0); bind(e, idx, 1); bind(e, w, 2);
  cst(e, &n_expert, sizeof(n_expert), 3); cst(e, &n_used, sizeof(n_used), 4);
  [e dispatchThreadgroups:MTLSizeMake(tokens, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void GpuGraph::moe_gate_up_b(const TensorRef& wg, const TensorRef& wu, const GpuBuffer& x,
                             const GpuBuffer& idx, const GpuBuffer& h, uint32_t in, uint32_t n_ff,
                             uint32_t n_used, uint32_t tokens) {
  const GpuTensor g = gpu_tensor(wg);
  const GpuTensor u = gpu_tensor(wu);
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("moe_gate_up_bs")];
  bind(e, *g.buf, 0, g.offset); bind(e, *u.buf, 1, u.offset); bind(e, x, 2); bind(e, idx, 3);
  bind(e, h, 4);
  cst(e, &in, sizeof(in), 5); cst(e, &n_ff, sizeof(n_ff), 6);
  uint32_t etype = wg.type();
  cst(e, &etype, sizeof(etype), 7);
  uint32_t rb = uint32_t(tensor_bytes(wg.type(), in));
  cst(e, &rb, sizeof(rb), 8); cst(e, &n_used, sizeof(n_used), 9);
  const uint32_t n_rows = tokens * n_used * n_ff;
  cst(e, &n_rows, sizeof(n_rows), 10);
  [e dispatchThreadgroups:MTLSizeMake((n_rows + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void GpuGraph::moe_down_b(const TensorRef& wd, const GpuBuffer& h, const GpuBuffer& part,
                          const GpuBuffer& idx, uint32_t in_h, uint32_t n_embd, uint32_t n_used,
                          uint32_t tokens) {
  const GpuTensor d = gpu_tensor(wd);
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("moe_down_bs")];
  bind(e, *d.buf, 0, d.offset); bind(e, h, 1); bind(e, part, 2);
  cst(e, &in_h, sizeof(in_h), 3); cst(e, &n_embd, sizeof(n_embd), 4);
  uint32_t etype = wd.type();
  cst(e, &etype, sizeof(etype), 5);
  uint32_t rb = uint32_t(tensor_bytes(wd.type(), in_h));
  cst(e, &rb, sizeof(rb), 6);
  bind(e, idx, 7); cst(e, &n_used, sizeof(n_used), 8);
  const uint32_t n_rows = tokens * n_used * n_embd;
  cst(e, &n_rows, sizeof(n_rows), 9);
  [e dispatchThreadgroups:MTLSizeMake((n_rows + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void GpuGraph::moe_combine_b(const GpuBuffer& out, const GpuBuffer& part, const GpuBuffer& w,
                             const GpuBuffer& shexp, uint32_t n_embd, uint32_t n_used, uint32_t tokens) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("moe_combine_b")];
  bind(e, out, 0); bind(e, part, 1); bind(e, w, 2); bind(e, shexp, 3);
  cst(e, &n_embd, sizeof(n_embd), 4); cst(e, &n_used, sizeof(n_used), 5);
  [e dispatchThreads:MTLSizeMake(uint64_t(tokens) * n_embd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void GpuGraph::ple_gate_b(const GpuBuffer& key, const GpuBuffer& query, const GpuBuffer& value,
                          const GpuBuffer& gated, const GpuBuffer& gate, uint32_t n_embd, uint32_t hc,
                          uint32_t tokens) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("ple_gate_b")];
  bind(e, key, 0); bind(e, query, 1); bind(e, value, 2); bind(e, gated, 3); bind(e, gate, 4);
  cst(e, &n_embd, sizeof(n_embd), 5); cst(e, &hc, sizeof(hc), 6);
  [e dispatchThreadgroups:MTLSizeMake(tokens, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void GpuGraph::dot_sigmoid_scale_b(const GpuBuffer& w, const GpuBuffer& x, const GpuBuffer& out,
                                   uint32_t n, uint32_t tokens) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("dot_sigmoid_scale_b")];
  bind(e, w, 0); bind(e, x, 1); bind(e, out, 2);
  cst(e, &n, sizeof(n), 3);
  [e dispatchThreadgroups:MTLSizeMake(tokens, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void GpuGraph::hc_lo_post_b(const GpuBuffer& lo, uint32_t lr, const GpuBuffer& w, uint32_t hc,
                            uint32_t tokens) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("hc_lo_post_b")];
  bind(e, lo, 0); bind(e, w, 1);
  cst(e, &lr, sizeof(lr), 2); cst(e, &hc, sizeof(hc), 3);
  [e dispatchThreads:MTLSizeMake(uint64_t(tokens) * (lr + hc), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void GpuGraph::sigmoid_mul_mean_b(const GpuBuffer& a, const GpuBuffer& b, const GpuBuffer& out,
                                  uint32_t n, uint32_t hc, uint32_t tokens) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("sigmoid_mul_mean_b")];
  bind(e, a, 0); bind(e, b, 1); bind(e, out, 2);
  cst(e, &n, sizeof(n), 3); cst(e, &hc, sizeof(hc), 4);
  [e dispatchThreads:MTLSizeMake(uint64_t(tokens) * n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void GpuGraph::hc_scatter_b(const GpuBuffer& res, const GpuBuffer& block, const GpuBuffer& w,
                            uint32_t n_embd, uint32_t hc, uint32_t tokens) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("hc_scatter_b")];
  bind(e, res, 0); bind(e, block, 1); bind(e, w, 2);
  cst(e, &n_embd, sizeof(n_embd), 3); cst(e, &hc, sizeof(hc), 4);
  [e dispatchThreads:MTLSizeMake(uint64_t(tokens) * n_embd * hc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}


void GpuGraph::idx_append(const GpuBuffer& k, const GpuBuffer& cache, uint32_t idim, uint32_t pos) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("idx_append")];
  bind(e, k, 0); bind(e, cache, 1);
  cst(e, &idim, sizeof(idim), 2); cst(e, &pos, sizeof(pos), 3);
  [e dispatchThreads:MTLSizeMake(idim, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void GpuGraph::idx_pool_one(const GpuBuffer& kcache, const GpuBuffer& pool, const TensorRef& gamma,
                            uint32_t idim, uint32_t group_size, uint32_t group, uint32_t n_rot,
                            float freq_base, float eps) {
  const GpuTensor gt = gpu_tensor(gamma);
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("idx_pool_one")];
  bind(e, kcache, 0); bind(e, pool, 1); bind(e, *gt.buf, 2, gt.offset);
  cst(e, &idim, sizeof(idim), 3); cst(e, &group_size, sizeof(group_size), 4);
  cst(e, &group, sizeof(group), 5); cst(e, &n_rot, sizeof(n_rot), 6);
  cst(e, &freq_base, sizeof(freq_base), 7); cst(e, &eps, sizeof(eps), 8);
  [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void GpuGraph::idx_scores(const GpuBuffer& q, const GpuBuffer& pool, const GpuBuffer& scores,
                          uint32_t idim, uint32_t ih, uint32_t ngroups) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("idx_scores")];
  bind(e, q, 0); bind(e, pool, 1); bind(e, scores, 2);
  cst(e, &idim, sizeof(idim), 3); cst(e, &ih, sizeof(ih), 4);
  cst(e, &ngroups, sizeof(ngroups), 5);
  const uint32_t launch = ngroups < 512 ? ngroups : 512;
  [e dispatchThreadgroups:MTLSizeMake(launch, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void GpuGraph::idx_select(const GpuBuffer& scores, const GpuBuffer& sel, const GpuBuffer& used,
                          uint32_t ngroups, uint32_t keep, uint32_t group_size, uint32_t pos) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("idx_select")];
  bind(e, scores, 0); bind(e, sel, 1); bind(e, used, 2);
  cst(e, &ngroups, sizeof(ngroups), 3); cst(e, &keep, sizeof(keep), 4);
  cst(e, &group_size, sizeof(group_size), 5); cst(e, &pos, sizeof(pos), 6);
  [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void GpuGraph::attn_sparse(const GpuBuffer& q, const GpuBuffer& kcache, const GpuBuffer& vcache,
                           const GpuBuffer& out, const GpuBuffer& probs, const GpuBuffer& sel,
                           uint32_t head_dim, uint32_t kv_dim, uint32_t n_head, uint32_t n_head_kv,
                           uint32_t n_sel) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("attn_sparse")];
  bind(e, q, 0); bind(e, kcache, 1); bind(e, vcache, 2); bind(e, out, 3);
  cst(e, &head_dim, sizeof(head_dim), 4); cst(e, &kv_dim, sizeof(kv_dim), 5);
  cst(e, &n_head, sizeof(n_head), 6); cst(e, &n_head_kv, sizeof(n_head_kv), 7);
  cst(e, &n_sel, sizeof(n_sel), 8);
  bind(e, probs, 9);
  bind(e, sel, 10);
  [e dispatchThreadgroups:MTLSizeMake(n_head, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}


void GpuGraph::idx_append_b(const GpuBuffer& k, const GpuBuffer& cache, uint32_t idim,
                            uint32_t base_pos, uint32_t tokens) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("idx_append_b")];
  bind(e, k, 0); bind(e, cache, 1);
  cst(e, &idim, sizeof(idim), 2); cst(e, &base_pos, sizeof(base_pos), 3);
  [e dispatchThreads:MTLSizeMake(uint64_t(tokens) * idim, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void GpuGraph::idx_scores_b(const GpuBuffer& q, const GpuBuffer& pool, const GpuBuffer& scores,
                            uint32_t idim, uint32_t ih, uint32_t base_pos, uint32_t group_size,
                            uint32_t max_groups, uint32_t tokens) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("idx_scores_b")];
  bind(e, q, 0); bind(e, pool, 1); bind(e, scores, 2);
  cst(e, &idim, sizeof(idim), 3); cst(e, &ih, sizeof(ih), 4);
  cst(e, &base_pos, sizeof(base_pos), 5); cst(e, &group_size, sizeof(group_size), 6);
  cst(e, &max_groups, sizeof(max_groups), 7);
  const uint32_t total_items = tokens * max_groups;
  const uint32_t gw = total_items < 512 ? total_items : 512;
  cst(e, &gw, sizeof(gw), 8);
  cst(e, &total_items, sizeof(total_items), 9);
  [e dispatchThreadgroups:MTLSizeMake(gw, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void GpuGraph::idx_select_b(const GpuBuffer& scores, const GpuBuffer& sel, const GpuBuffer& used,
                            uint32_t max_groups, uint32_t keep, uint32_t group_size, uint32_t base_pos,
                            uint32_t sel_stride, uint32_t tokens) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("idx_select_b")];
  bind(e, scores, 0); bind(e, sel, 1); bind(e, used, 2);
  cst(e, &max_groups, sizeof(max_groups), 3); cst(e, &keep, sizeof(keep), 4);
  cst(e, &group_size, sizeof(group_size), 5); cst(e, &base_pos, sizeof(base_pos), 6);
  cst(e, &sel_stride, sizeof(sel_stride), 7);
  [e dispatchThreadgroups:MTLSizeMake(tokens, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void GpuGraph::attn_sparse_b(const GpuBuffer& q, const GpuBuffer& kcache, const GpuBuffer& vcache,
                             const GpuBuffer& out, const GpuBuffer& probs, const GpuBuffer& sel,
                             uint32_t head_dim, uint32_t kv_dim, uint32_t n_head, uint32_t n_head_kv,
                             uint32_t sel_stride, uint32_t base_pos, uint32_t group_size,
                             uint32_t keep_groups, uint32_t tokens) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("attn_sparse_b")];
  bind(e, q, 0); bind(e, kcache, 1); bind(e, vcache, 2); bind(e, out, 3);
  cst(e, &head_dim, sizeof(head_dim), 4); cst(e, &kv_dim, sizeof(kv_dim), 5);
  cst(e, &n_head, sizeof(n_head), 6); cst(e, &n_head_kv, sizeof(n_head_kv), 7);
  cst(e, &sel_stride, sizeof(sel_stride), 8);
  bind(e, probs, 9);
  bind(e, sel, 10);
  cst(e, &base_pos, sizeof(base_pos), 11);
  cst(e, &group_size, sizeof(group_size), 12);
  cst(e, &keep_groups, sizeof(keep_groups), 13);
  [e dispatchThreadgroups:MTLSizeMake(uint64_t(tokens) * n_head, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}


void GpuGraph::eh_build(const GpuBuffer& eh, const GpuBuffer& en, const GpuBuffer& hn, uint32_t n_embd,
                        uint32_t hc) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("eh_build")];
  bind(e, eh, 0); bind(e, en, 1); bind(e, hn, 2);
  cst(e, &n_embd, sizeof(n_embd), 3); cst(e, &hc, sizeof(hc), 4);
  [e dispatchThreads:MTLSizeMake(uint64_t(hc) * 2 * n_embd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}


void GpuGraph::hc_down_rms(const GpuBuffer& res, const TensorRef& gamma, const TensorRef& down,
                           const GpuBuffer& out, uint32_t n_embd, uint32_t hc, float eps) {
  const GpuTensor gt = gpu_tensor(gamma);
  const GpuTensor dt = gpu_tensor(down);
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("hc_down_rms")];
  bind(e, *dt.buf, 0, dt.offset);
  bind(e, res, 1);
  bind(e, *gt.buf, 2, gt.offset);
  bind(e, out, 3);
  uint32_t in = uint32_t(down.ne(0));
  uint32_t etype = down.type();
  cst(e, &in, sizeof(in), 4);
  cst(e, &n_embd, sizeof(n_embd), 5);
  cst(e, &hc, sizeof(hc), 6);
  cst(e, &etype, sizeof(etype), 7);
  cst(e, &eps, sizeof(eps), 8);
  [e dispatchThreadgroups:MTLSizeMake(down.ne(1), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}


void GpuGraph::matvec_up_fused(const TensorRef& w, const GpuBuffer& lo, const GpuBuffer& out,
                              const GpuBuffer& inject_w, uint32_t hc) {
  const GpuTensor wt = gpu_tensor(w);
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("matvec_up_fused")];
  bind(e, *wt.buf, 0, wt.offset);
  bind(e, lo, 1);
  bind(e, out, 2);
  bind(e, inject_w, 3);
  uint32_t in = uint32_t(w.ne(0));
  uint32_t nrows = uint32_t(w.ne(1));
  uint32_t etype = w.type();
  uint32_t rb = uint32_t(tensor_bytes(w.type(), in));
  cst(e, &in, sizeof(in), 4);
  cst(e, &nrows, sizeof(nrows), 5);
  cst(e, &etype, sizeof(etype), 6);
  cst(e, &rb, sizeof(rb), 7);
  cst(e, &hc, sizeof(hc), 8);
  [e dispatchThreadgroups:MTLSizeMake(nrows, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}


void GpuGraph::silu_mul(const GpuBuffer& a, const GpuBuffer& b, uint32_t n) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("silu_mul")];
  bind(e, a, 0); bind(e, b, 1);
  cst(e, &n, sizeof(n), 2);
  [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void GpuGraph::rms_rope_heads(const GpuBuffer& x, const TensorRef& w, uint32_t head_dim, float eps,
                              uint32_t n_rot, uint32_t pos, float freq_base, uint32_t heads) {
  const GpuTensor wt = gpu_tensor(w);
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("rms_rope_heads")];
  bind(e, x, 0);
  bind(e, *wt.buf, 1, wt.offset);
  cst(e, &head_dim, sizeof(head_dim), 2);
  cst(e, &eps, sizeof(eps), 3);
  cst(e, &n_rot, sizeof(n_rot), 4);
  cst(e, &pos, sizeof(pos), 5);
  cst(e, &freq_base, sizeof(freq_base), 6);
  [e dispatchThreadgroups:MTLSizeMake(heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}


void GpuGraph::gdn_delta_f(const GpuBuffer& qkv, uint64_t q_off, uint64_t k_off, uint64_t v_off,
                           const GpuBuffer& lo, const TensorRef& ssm_a, const TensorRef& dt,
                           const GpuBuffer& state, const GpuBuffer& out, uint32_t kd, uint32_t vd,
                           uint32_t n_k_heads, uint32_t n_v_heads) {
  const GpuTensor at = gpu_tensor(ssm_a);
  const GpuTensor dtb = gpu_tensor(dt);
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("gdn_delta_f")];
  bind(e, qkv, 0, q_off * sizeof(float));
  bind(e, qkv, 1, k_off * sizeof(float));
  bind(e, qkv, 2, v_off * sizeof(float));
  bind(e, lo, 3);
  bind(e, *at.buf, 4, at.offset);
  bind(e, *dtb.buf, 5, dtb.offset);
  bind(e, state, 6);
  bind(e, out, 7);
  cst(e, &kd, sizeof(kd), 8);
  cst(e, &vd, sizeof(vd), 9);
  cst(e, &n_k_heads, sizeof(n_k_heads), 10);
  cst(e, &n_v_heads, sizeof(n_v_heads), 11);
  [e dispatchThreadgroups:MTLSizeMake(n_v_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}


void GpuGraph::attn_decode_append(const GpuBuffer& q, const GpuBuffer& knew, const GpuBuffer& vnew,
                                  const GpuBuffer& kcache, const GpuBuffer& vcache, const GpuBuffer& out,
                                  const GpuBuffer& probs, uint32_t head_dim, uint32_t kv_dim,
                                  uint32_t n_head, uint32_t n_head_kv, uint32_t pos) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("attn_decode_append")];
  bind(e, q, 0); bind(e, knew, 1); bind(e, vnew, 2); bind(e, kcache, 3); bind(e, vcache, 4);
  bind(e, out, 5);
  cst(e, &head_dim, sizeof(head_dim), 6);
  cst(e, &kv_dim, sizeof(kv_dim), 7);
  cst(e, &n_head, sizeof(n_head), 8);
  cst(e, &n_head_kv, sizeof(n_head_kv), 9);
  cst(e, &pos, sizeof(pos), 10);
  bind(e, probs, 11);
  [e dispatchThreadgroups:MTLSizeMake(n_head, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}


void GpuGraph::matvec_gdnout(const TensorRef& w, const GpuBuffer& x, const GpuBuffer& z,
                             uint64_t z_off, const TensorRef& gamma, const GpuBuffer& out,
                             uint32_t vd, uint32_t nv, float eps) {
  const GpuTensor wt = gpu_tensor(w);
  const GpuTensor gt = gpu_tensor(gamma);
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("matvec_gdnout")];
  bind(e, *wt.buf, 0, wt.offset);
  bind(e, x, 1);
  bind(e, z, 2, z_off * sizeof(float));
  bind(e, *gt.buf, 3, gt.offset);
  bind(e, out, 4);
  uint32_t in = uint32_t(w.ne(0));
  uint32_t etype = w.type();
  cst(e, &in, sizeof(in), 5);
  cst(e, &vd, sizeof(vd), 6);
  cst(e, &nv, sizeof(nv), 7);
  cst(e, &etype, sizeof(etype), 8);
  cst(e, &eps, sizeof(eps), 9);
  [e dispatchThreadgroups:MTLSizeMake(w.ne(1), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}


void GpuGraph::idx_select_par(const GpuBuffer& scores, const GpuBuffer& sel, uint32_t ngroups,
                              uint32_t keep, uint32_t group_size, uint32_t pos) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("idx_select_par")];
  bind(e, scores, 0); bind(e, sel, 1);
  cst(e, &ngroups, sizeof(ngroups), 2); cst(e, &keep, sizeof(keep), 3);
  cst(e, &group_size, sizeof(group_size), 4); cst(e, &pos, sizeof(pos), 5);
  [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}


void GpuGraph::idx_select_b_par(const GpuBuffer& scores, const GpuBuffer& sel, const GpuBuffer& used,
                                uint32_t max_groups, uint32_t keep, uint32_t group_size,
                                uint32_t base_pos, uint32_t sel_stride, uint32_t tokens) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("idx_select_b_par")];
  bind(e, scores, 0); bind(e, sel, 1); bind(e, used, 2);
  cst(e, &max_groups, sizeof(max_groups), 3); cst(e, &keep, sizeof(keep), 4);
  cst(e, &group_size, sizeof(group_size), 5); cst(e, &base_pos, sizeof(base_pos), 6);
  cst(e, &sel_stride, sizeof(sel_stride), 7);
  [e dispatchThreadgroups:MTLSizeMake(tokens, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}


void GpuGraph::idx_select_par2(const GpuBuffer& scores, const GpuBuffer& sel, const GpuBuffer& used,
                               uint32_t ngroups, uint32_t keep, uint32_t group_size, uint32_t pos) {
  id<MTLComputeCommandEncoder> e = impl_->enc;
  [e setComputePipelineState:pipe("idx_select_par2")];
  bind(e, scores, 0); bind(e, sel, 1); bind(e, used, 2);
  cst(e, &ngroups, sizeof(ngroups), 3); cst(e, &keep, sizeof(keep), 4);
  cst(e, &group_size, sizeof(group_size), 5); cst(e, &pos, sizeof(pos), 6);
  [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

}  // namespace m5qwen
