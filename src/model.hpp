#pragma once
// Model altyapısı: çok dosyalı GGUF tensor store ve qwen4exp yapılandırması.
#include <cstdint>
#include <memory>
#include <string>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "gguf.hpp"

namespace m5qwen {

// Bir tensörün hangi dosyada, hangi ofsette olduğunu tutan hafif referans.
struct TensorRef {
  const GGUF* file = nullptr;
  const GGUFTensorInfo* info = nullptr;
  const uint8_t* data = nullptr;  // mmap'lenmiş mutlak işaretçi

  uint32_t type() const { return info->type; }
  uint64_t ne(size_t i) const {
    if (i >= info->dims.size())
      throw std::runtime_error("TensorRef: " + info->name + " yalnız " + std::to_string(info->dims.size()) +
                               " boyutlu, istenen boyut " + std::to_string(i));
    return info->dims[i];
  }
  uint64_t elements() const {
    uint64_t n = 1;
    for (uint64_t d : info->dims) n *= d;
    return n;
  }
  std::string name() const { return info->name; }
  std::vector<uint64_t> dims() const { return info->dims; }
};

// Birden çok GGUF parçasını tek isim alanında birleştirir (split modeller).
class TensorStore {
 public:
  void add_file(const std::string& path);
  const TensorRef* find(const std::string& name) const;
  const TensorRef& at(const std::string& name) const;
  size_t size() const { return map_.size(); }
  const std::unordered_map<std::string, TensorRef>& all() const { return map_; }
  const std::vector<std::unique_ptr<GGUF>>& files() const { return files_; }

 private:
  std::vector<std::unique_ptr<GGUF>> files_;
  std::unordered_map<std::string, TensorRef> map_;
};

// qwen4exp mimari parametreleri (GGUF metadata'sından birebir).
struct ModelConfig {
  uint32_t block_count = 0;
  uint32_t embed = 0;
  uint32_t embed_per_layer_input = 0;
  uint32_t n_head = 0;
  uint32_t n_head_kv = 0;
  uint32_t key_length = 0;
  uint32_t value_length = 0;
  float rms_eps = 0;
  std::vector<uint32_t> compress_ratios;
  std::vector<bool> recurrent_layers;
  uint32_t indexer_heads = 0;
  uint32_t indexer_key_length = 0;
  uint32_t indexer_top_k = 0;
  uint32_t expert_count = 0;
  uint32_t expert_used = 0;
  uint32_t expert_ffn = 0;
  uint32_t shared_expert_ffn = 0;
  uint32_t full_attention_interval = 0;
  uint32_t hc_count = 0;
  uint32_t hc_low_rank = 0;
  uint32_t nextn_layers = 0;
  // PLE
  uint32_t ple_conv_kernel = 0;
  uint32_t ple_heads_per_ngram = 0;
  uint32_t ple_ngram_size = 0;
  uint32_t ple_eos_token_id = 0;
  std::vector<uint32_t> ple_head_offsets;
  std::vector<uint32_t> ple_head_vocab_sizes;
  std::vector<uint32_t> ple_layers;
  std::vector<int64_t> ple_layer_multipliers;
  // RoPE
  uint32_t rope_dim = 0;
  std::vector<uint32_t> rope_sections;
  float rope_freq_base = 0;
  // SSM
  uint32_t ssm_conv_kernel = 0;
  uint32_t ssm_group_count = 0;
  uint32_t ssm_inner_size = 0;
  uint32_t ssm_state_size = 0;
  uint32_t ssm_dt_rank = 0;
  // Genel
  uint32_t context_length = 0;
  uint32_t eos_token_id = 0;
  std::string arch;
  std::string name;

  bool is_recurrent(uint32_t layer) const { return recurrent_layers.at(layer); }
  static ModelConfig from(const GGUF& g);
  std::string text() const;  // insan okur özet
};

}  // namespace m5qwen
