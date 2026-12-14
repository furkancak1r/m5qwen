#include "model.hpp"

#include <cstdio>
#include <stdexcept>

#include "quant.hpp"

namespace m5qwen {

namespace {

template <typename T>
std::vector<T> array_of(const GGUFValue& v) {
  const auto* arr = std::get_if<GGUFArray>(&v.value);
  if (arr == nullptr) throw std::runtime_error("GGUF: beklenen dizi metadata'sı");
  std::vector<T> out;
  out.reserve(arr->size());
  for (const auto& e : *arr) {
    if (const auto* x = std::get_if<uint32_t>(&e.value)) out.push_back(static_cast<T>(*x));
    else if (const auto* x = std::get_if<int32_t>(&e.value)) out.push_back(static_cast<T>(*x));
    else if (const auto* y = std::get_if<int64_t>(&e.value)) out.push_back(static_cast<T>(*y));
    else if (const auto* z = std::get_if<uint64_t>(&e.value)) out.push_back(static_cast<T>(*z));
    else if (const auto* b = std::get_if<bool>(&e.value)) out.push_back(static_cast<T>(*b));
    else throw std::runtime_error("GGUF: dizi eleman türü desteklenmiyor");
  }
  return out;
}

const GGUFValue& need(const GGUF& g, const std::string& key) {
  const GGUFValue* v = g.find(key);
  if (v == nullptr) throw std::runtime_error("GGUF: eksik metadata anahtarı: " + key);
  return *v;
}

}  // namespace

void TensorStore::add_file(const std::string& path) {
  auto f = std::make_unique<GGUF>(path);
  for (const auto& t : f->tensors()) {
    TensorRef ref{f.get(), &t, f->tensor_ptr(t)};
    auto [it, inserted] = map_.emplace(t.name, ref);
    if (!inserted) throw std::runtime_error("TensorStore: yinelenen tensör adı: " + t.name);
  }
  files_.push_back(std::move(f));
}

const TensorRef* TensorStore::find(const std::string& name) const {
  auto it = map_.find(name);
  return it == map_.end() ? nullptr : &it->second;
}

const TensorRef& TensorStore::at(const std::string& name) const {
  const TensorRef* r = find(name);
  if (r == nullptr) throw std::runtime_error("TensorStore: tensör yok: " + name);
  return *r;
}

ModelConfig ModelConfig::from(const GGUF& g) {
  ModelConfig c;
  c.arch = g.get_string("general.architecture", "qwen4exp");
  c.name = g.get_string("general.name", "");
  const std::string p = c.arch + ".";

  c.block_count = static_cast<uint32_t>(g.get_uint(p + "block_count"));
  c.embed = static_cast<uint32_t>(g.get_uint(p + "embedding_length"));
  c.embed_per_layer_input = static_cast<uint32_t>(g.get_uint(p + "embedding_length_per_layer_input"));
  c.n_head = static_cast<uint32_t>(g.get_uint(p + "attention.head_count"));
  c.n_head_kv = static_cast<uint32_t>(g.get_uint(p + "attention.head_count_kv"));
  c.key_length = static_cast<uint32_t>(g.get_uint(p + "attention.key_length"));
  c.value_length = static_cast<uint32_t>(g.get_uint(p + "attention.value_length"));
  c.rms_eps = std::get<float>(need(g, p + "attention.layer_norm_rms_epsilon").value);
  c.compress_ratios = array_of<uint32_t>(need(g, p + "attention.compress_ratios"));
  c.recurrent_layers = array_of<bool>(need(g, p + "attention.recurrent_layers"));
  c.indexer_heads = static_cast<uint32_t>(g.get_uint(p + "attention.indexer.head_count"));
  c.indexer_key_length = static_cast<uint32_t>(g.get_uint(p + "attention.indexer.key_length"));
  c.indexer_top_k = static_cast<uint32_t>(g.get_uint(p + "attention.indexer.top_k"));
  c.expert_count = static_cast<uint32_t>(g.get_uint(p + "expert_count"));
  c.expert_used = static_cast<uint32_t>(g.get_uint(p + "expert_used_count"));
  c.expert_ffn = static_cast<uint32_t>(g.get_uint(p + "expert_feed_forward_length"));
  c.shared_expert_ffn = static_cast<uint32_t>(g.get_uint(p + "expert_shared_feed_forward_length"));
  c.full_attention_interval = static_cast<uint32_t>(g.get_uint(p + "full_attention_interval"));
  c.hc_count = static_cast<uint32_t>(g.get_uint(p + "hyper_connection.count"));
  c.hc_low_rank = static_cast<uint32_t>(g.get_uint(p + "hyper_connection.low_rank"));
  c.nextn_layers = static_cast<uint32_t>(g.get_uint(p + "nextn_predict_layers"));
  // PLE grubu isteğe bağlıdır: yoksa tüm alanlar sıfır kalır.
  c.ple_conv_kernel = static_cast<uint32_t>(g.get_uint(p + "ple.conv_kernel"));
  c.ple_heads_per_ngram = static_cast<uint32_t>(g.get_uint(p + "ple.heads_per_ngram"));
  c.ple_ngram_size = static_cast<uint32_t>(g.get_uint(p + "ple.ngram_size"));
  c.ple_eos_token_id = static_cast<uint32_t>(g.get_uint(p + "ple.eos_token_id"));
  if (const GGUFValue* v = g.find(p + "ple.head_offsets")) c.ple_head_offsets = array_of<uint32_t>(*v);
  if (const GGUFValue* v = g.find(p + "ple.head_vocab_sizes")) c.ple_head_vocab_sizes = array_of<uint32_t>(*v);
  if (const GGUFValue* v = g.find(p + "ple.layers")) c.ple_layers = array_of<uint32_t>(*v);
  if (const GGUFValue* v = g.find(p + "ple.layer_multipliers")) c.ple_layer_multipliers = array_of<int64_t>(*v);
  c.rope_dim = static_cast<uint32_t>(g.get_uint(p + "rope.dimension_count"));
  c.rope_sections = array_of<uint32_t>(need(g, p + "rope.dimension_sections"));
  c.rope_freq_base = std::get<float>(need(g, p + "rope.freq_base").value);
  c.ssm_conv_kernel = static_cast<uint32_t>(g.get_uint(p + "ssm.conv_kernel"));
  c.ssm_group_count = static_cast<uint32_t>(g.get_uint(p + "ssm.group_count"));
  c.ssm_inner_size = static_cast<uint32_t>(g.get_uint(p + "ssm.inner_size"));
  c.ssm_state_size = static_cast<uint32_t>(g.get_uint(p + "ssm.state_size"));
  c.ssm_dt_rank = static_cast<uint32_t>(g.get_uint(p + "ssm.time_step_rank"));
  c.context_length = static_cast<uint32_t>(g.get_uint(p + "context_length"));
  c.eos_token_id = static_cast<uint32_t>(g.get_uint("tokenizer.ggml.eos_token_id"));

  uint32_t recurrent = 0;
  for (bool b : c.recurrent_layers) recurrent += b;
  if (c.block_count != c.recurrent_layers.size() || c.block_count != c.compress_ratios.size())
    throw std::runtime_error("ModelConfig: katman dizileri block_count ile uyuşmuyor");
  std::printf("katmanlar: %u (yinelenen %u, tam dikkat %u)\n", c.block_count, recurrent,
              c.block_count - recurrent);
  return c;
}

std::string ModelConfig::text() const {
  char buf[2048];
  std::snprintf(buf, sizeof(buf),
                "%s  mimari=%s  katman=%u  gömme=%u  kafa=%u  kv-kafa=%u  anahtar=%u  değer=%u\n"
                "uzman=%u (aktif %u, ffn %u)  paylaşılan ffn=%u  hc=%u (rank %u)  nextn=%u\n"
                "rope=%u bölüm=[%u,%u,%u,%u] taban=%g  ssm: iç=%u durum=%u grup=%u dt=%u conv=%u\n"
                "bağlam=%u  eos=%u  rms-eps=%g",
                name.c_str(), arch.c_str(), block_count, embed, n_head, n_head_kv, key_length,
                value_length, expert_count, expert_used, expert_ffn, shared_expert_ffn, hc_count,
                hc_low_rank, nextn_layers, rope_dim,
                rope_sections.size() > 0 ? rope_sections[0] : 0,
                rope_sections.size() > 1 ? rope_sections[1] : 0,
                rope_sections.size() > 2 ? rope_sections[2] : 0,
                rope_sections.size() > 3 ? rope_sections[3] : 0, rope_freq_base, ssm_inner_size,
                ssm_state_size, ssm_group_count, ssm_dt_rank, ssm_conv_kernel, context_length,
                eos_token_id, rms_eps);
  return buf;
}

}  // namespace m5qwen
