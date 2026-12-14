// Metal çekirdek dağıtımı: matvec ailesi.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>

#include "gpu.hpp"
#include "gpu_ops.hpp"

namespace m5qwen {

namespace {

bool g_ready = false;

// Boyuta göre paylaşımlı tampon önbelleği (tek iş parçacıklı kullanım).
GpuBuffer& cached_buffer(std::map<size_t, GpuBuffer>& cache, size_t bytes) {
  auto it = cache.find(bytes);
  if (it == cache.end()) it = cache.emplace(bytes, GpuBuffer(bytes)).first;
  return it->second;
}

const char* kernel_for_type(uint32_t type) {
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

// İsteğe bağlı: tüm tensörleri küçük bir graf ile dokunarak GPU sayfa hatalarını
// ilk token öncesine taşı (TTFT ölçümünü kaydırır; toplamı azaltmaz).
void gpu_warm_touch(const TensorStore& store) {
  if (!g_ready) return;
  static std::map<size_t, GpuBuffer> xc, yc;
  auto& xb = cached_buffer(xc, 8192 * sizeof(float));
  std::vector<float> zeros(8192, 0.0f);
  std::memcpy(xb.contents(), zeros.data(), zeros.size() * sizeof(float));
  for (const auto& [name, t] : store.all()) {
    if (t.info->dims.size() < 2) continue;
    // Uzman tensörlerini atla: tamamını dokunmak felaketti (105 sn); yalnız ilk tokenın dokunacağı alt küme ısıtılır.
    if (name.find("_exps") != std::string::npos) continue;
    const char* kn = kernel_for_type(t.type());
    if (kn == nullptr) continue;
    const uint64_t in = t.ne(0);
    if (in > 8192) continue;
    auto& yb = cached_buffer(yc, size_t(t.ne(1)) * sizeof(float));
    const GpuTensor gt = gpu_tensor(t);
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)Gpu::get().queue_handle();
    id<MTLComputePipelineState> pipe = (__bridge id<MTLComputePipelineState>)Gpu::get().pipeline(kn);
    id<MTLBuffer> bufW = (__bridge id<MTLBuffer>)gt.buf->handle();
    id<MTLBuffer> bufX = (__bridge id<MTLBuffer>)xb.handle();
    id<MTLBuffer> bufY = (__bridge id<MTLBuffer>)yb.handle();
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pipe];
      [enc setBuffer:bufW offset:gt.offset atIndex:0];
      [enc setBuffer:bufX offset:0 atIndex:1];
      [enc setBuffer:bufY offset:0 atIndex:2];
      uint32_t cols = uint32_t(in);
      [enc setBytes:&cols length:sizeof(cols) atIndex:3];
      uint32_t nrows = uint32_t(t.ne(1));
      [enc setBytes:&nrows length:sizeof(nrows) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake((nrows + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
    }
  }
}

void gpu_init(const std::string& metallib_path) {
  Gpu::get().load_library(metallib_path);
  // Tüm pipeline'ları önceden derle: ilk token gecikmesini azaltır.
  static const char* kKernels[] = {
      "matvec_f32", "matvec_f16", "matvec_bf16", "matvec_q8_0", "matvec_q4k", "matvec_q5k",
      "matvec_q6k", "matvec_iq4xs", "matvec_iq4nl",
      "silu_inplace", "sigmoid_inplace", "mul_sigmoid", "mul_inplace", "add_inplace",
      "hc_scatter_add", "inject_weights", "rms_norm_grouped", "rms_norm_heads", "l2_norm_heads",
      "conv_step", "rope", "gdn_delta", "gdn_norm_gated", "kv_append", "attn_decode",
      "router_topk", "moe_gate_up", "moe_down", "moe_combine",
      "silu_scaled", "scale_scalar", "mean_streams", "gdn_beta_alpha", "ple_gate",
      "split_qgate", "mul_scalar_buf", "sigmoid_mul_out", "dot_sigmoid_scale", "l2_heads2",
      "hc_lo_post", "sigmoid_mul_mean", "matmul_rows",
      "rms_grouped_b", "rms_heads_b", "l2_heads_b", "conv_batch", "gdn_delta_b",
      "gdn_beta_alpha_b", "gdn_norm_gated_b", "rope_b", "split_qgate_b", "kv_append_b",
      "attn_prefill_b", "matmul_rows_dq", "eh_build", "matvec_up_fused", "silu_mul", "rms_rope_heads", "gdn_delta_f", "attn_decode_append", "matvec_gdnout", "idx_select_par", "idx_select_b_par", "idx_select_par2", "router_topk_b", "moe_gate_up_b", "moe_down_b", "moe_combine_b",
      "ple_gate_b", "idx_append", "idx_append_b", "idx_scores_b", "idx_select_b", "attn_sparse_b", "idx_pool_one", "idx_scores", "idx_select", "attn_sparse", "dot_sigmoid_scale_b", "hc_lo_post_b", "sigmoid_mul_mean_b", "hc_scatter_b",

  };
  for (const char* k : kKernels) {
    try {
      Gpu::get().pipeline(k);
    } catch (...) {
      // Eksik çekirdek ilk kullanımda hata verir; açılışı bloklama.
    }
  }
  g_ready = true;
}

bool gpu_available() { return g_ready; }

bool gpu_matvec_range(const TensorRef& w, uint64_t row0, uint64_t rows, const float* x, float* y) {
  if (!g_ready) return false;
  const char* kname = kernel_for_type(w.type());
  if (kname == nullptr) return false;
  const uint64_t in = w.ne(0), out = rows;

  static std::map<size_t, GpuBuffer> x_cache, y_cache;
  GpuBuffer& xb = cached_buffer(x_cache, in * sizeof(float));
  GpuBuffer& yb = cached_buffer(y_cache, out * sizeof(float));
  std::memcpy(xb.contents(), x, in * sizeof(float));

  const GpuTensor gt = gpu_tensor(w);
  const uint64_t row_bytes = tensor_bytes(w.type(), in);
  id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)Gpu::get().queue_handle();
  id<MTLComputePipelineState> pipe = (__bridge id<MTLComputePipelineState>)Gpu::get().pipeline(kname);
  id<MTLBuffer> bufW = (__bridge id<MTLBuffer>)gt.buf->handle();
  id<MTLBuffer> bufX = (__bridge id<MTLBuffer>)xb.handle();
  id<MTLBuffer> bufY = (__bridge id<MTLBuffer>)yb.handle();

  @autoreleasepool {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pipe];
    [enc setBuffer:bufW offset:gt.offset + row0 * row_bytes atIndex:0];
    [enc setBuffer:bufX offset:0 atIndex:1];
    [enc setBuffer:bufY offset:0 atIndex:2];
    uint32_t cols = uint32_t(in);
    [enc setBytes:&cols length:sizeof(cols) atIndex:3];
    uint32_t nrows = uint32_t(out);
    [enc setBytes:&nrows length:sizeof(nrows) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((nrows + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error != nil) return false;
  }
  std::memcpy(y, yb.contents(), out * sizeof(float));
  if (std::getenv("M5Q_GPU_CHECK") != nullptr) {
    for (uint64_t i = 0; i < out; i++) {
      if (!std::isfinite(y[i])) {
        std::fprintf(stderr, "GPU NaN: %s [%llu x %llu] satır0=%llu i=%llu\n", w.name().c_str(),
                     (unsigned long long)in, (unsigned long long)out, (unsigned long long)row0, (unsigned long long)i);
        break;
      }
    }
  }
  return true;
}

bool gpu_matvec(const TensorRef& w, const float* x, float* y) {
  return gpu_matvec_range(w, 0, w.ne(1), x, y);
}

bool gpu_matvec_expert(const TensorRef& w, uint64_t e, const float* x, float* y) {
  return gpu_matvec_range(w, e * w.ne(1), w.ne(1), x, y);
}

}  // namespace m5qwen
