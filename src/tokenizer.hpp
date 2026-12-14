#pragma once
// GGUF metadata'sından GPT-2 tarzı BPE tokenizer.
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "gguf.hpp"

namespace m5qwen {

class Tokenizer {
 public:
  explicit Tokenizer(const GGUF& g);

  // Metni token kimliklerine çevirir (özel token metin içinde aranmaz).
  std::vector<uint32_t> encode(const std::string& text) const;
  // Kimlikleri metne çevirir; özel tokenlar atlanır.
  std::string decode(const std::vector<uint32_t>& ids) const;
  // "<|im_start|>" gibi bir özel tokenın kimliği; yoksa throw.
  uint32_t special(const std::string& token) const;
  uint32_t vocab_size() const { return static_cast<uint32_t>(id_to_token_.size()); }
  bool is_special(uint32_t id) const { return token_type_.at(id) != 1; }
  const std::string& token(uint32_t id) const { return id_to_token_.at(id); }

 private:
  // Bir parçayı BPE birleştirmeleriyle token kimliklerine indirger.
  void bpe(const std::string& piece, std::vector<uint32_t>& out) const;

  std::vector<std::string> id_to_token_;
  std::vector<int> token_type_;
  std::unordered_map<std::string, uint32_t> token_to_id_;
  std::unordered_map<uint64_t, int> merge_rank_;  // (sol<<32|sağ) -> sıra
  uint32_t byte_token_[256] = {};                // bayt -> tek karakterli token
  std::string pre_;
};

// Unicode kategorisi: 0 diğer, 1 harf, 2 sayı, 3 boşluk, 4 satırsonu.
int unicode_category(uint32_t cp);

}  // namespace m5qwen
