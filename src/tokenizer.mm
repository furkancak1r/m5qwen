// GPT-2 bayt düzeyinde BPE tokenizer; Unicode kategorileri resmi Foundation API'siyle.
#include "tokenizer.hpp"

#import <Foundation/Foundation.h>

#include <cstring>
#include <stdexcept>

namespace m5qwen {

namespace {

// GPT-2 bytes_to_unicode: her baytı yazdırılabilir bir kod noktasına eşler.
struct ByteMap {
  uint32_t byte_to_cp[256];
  int cp_to_byte[512];
  ByteMap() {
    // Yazdırılabilir bayt aralıkları kendi kod noktalarını korur (GPT-2 kuralı).
    bool direct[256] = {};
    for (int b = '!'; b <= '~'; b++) direct[b] = true;
    for (int b = 0xA1; b <= 0xAC; b++) direct[b] = true;
    for (int b = 0xAE; b <= 0xFF; b++) direct[b] = true;
    int next = 256;
    for (int b = 0; b < 256; b++) byte_to_cp[b] = direct[b] ? uint32_t(b) : uint32_t(next++);
    for (int i = 0; i < 512; i++) cp_to_byte[i] = -1;
    for (int b = 0; b < 256; b++) cp_to_byte[byte_to_cp[b]] = b;
  }
};

const ByteMap& byte_map() {
  static ByteMap m;
  return m;
}

std::string utf8(uint32_t cp) {
  std::string s;
  if (cp < 0x80) {
    s.push_back(char(cp));
  } else if (cp < 0x800) {
    s.push_back(char(0xC0 | (cp >> 6)));
    s.push_back(char(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    s.push_back(char(0xE0 | (cp >> 12)));
    s.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
    s.push_back(char(0x80 | (cp & 0x3F)));
  } else {
    s.push_back(char(0xF0 | (cp >> 18)));
    s.push_back(char(0x80 | ((cp >> 12) & 0x3F)));
    s.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
    s.push_back(char(0x80 | (cp & 0x3F)));
  }
  return s;
}

struct Cp {
  uint32_t cp;
  size_t begin;
  size_t end;
};

std::vector<Cp> decode_utf8(const std::string& s) {
  std::vector<Cp> out;
  size_t i = 0;
  while (i < s.size()) {
    unsigned char b = static_cast<unsigned char>(s[i]);
    uint32_t cp = b;
    size_t len = 1;
    if (b >= 0xF0 && i + 3 < s.size()) { len = 4; cp = uint32_t(b & 0x07); }
    else if (b >= 0xE0 && i + 2 < s.size()) { len = 3; cp = uint32_t(b & 0x0F); }
    else if (b >= 0xC0 && i + 1 < s.size()) { len = 2; cp = uint32_t(b & 0x1F); }
    else { len = 1; cp = b; }
    if (len > 1) {
      bool ok = true;
      for (size_t k = 1; k < len; k++) {
        unsigned char c = static_cast<unsigned char>(s[i + k]);
        if ((c & 0xC0) != 0x80) { ok = false; break; }
        cp = (cp << 6) | (c & 0x3F);
      }
      if (!ok) { len = 1; cp = b; }
    }
    out.push_back({cp, i, i + len});
    i += len;
  }
  return out;
}

bool is_contraction(const std::vector<Cp>& cps, size_t i, size_t* len) {
  if (cps[i].cp != '\'' || i + 1 >= cps.size()) return false;
  auto lower = [](uint32_t c) { return (c >= 'A' && c <= 'Z') ? c + 32 : c; };
  uint32_t a = lower(cps[i + 1].cp);
  if (a == 's' || a == 't' || a == 'm' || a == 'd') { *len = 2; return true; }
  if (i + 2 < cps.size()) {
    uint32_t b = lower(cps[i + 2].cp);
    if (a == 'r' && b == 'e') { *len = 3; return true; }
    if (a == 'v' && b == 'e') { *len = 3; return true; }
    if (a == 'l' && b == 'l') { *len = 3; return true; }
  }
  return false;
}

}  // namespace

int unicode_category(uint32_t cp) {
  static std::unordered_map<uint32_t, int> cache;
  auto it = cache.find(cp);
  if (it != cache.end()) return it->second;
  int cat = 0;
  if (cp < 128) {
    if (cp == '\r' || cp == '\n') cat = 4;
    else if (cp == ' ' || cp == '\t' || cp == '\v' || cp == '\f') cat = 3;
    else if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) cat = 1;
    else if (cp >= '0' && cp <= '9') cat = 2;
  } else {
    uint32_t le = cp;  // NSUTF32LittleEndianStringEncoding bekler
    NSString* s = [[NSString alloc] initWithBytes:&le length:4 encoding:NSUTF32LittleEndianStringEncoding];
    if (s != nil && s.length > 0) {
      // \s, \p{N}, \p{L}: ICU semantiği için NSRegularExpression kullanılır.
      static NSRegularExpression* re_space = [NSRegularExpression regularExpressionWithPattern:@"^\\s$" options:0 error:nil];
      static NSRegularExpression* re_number = [NSRegularExpression regularExpressionWithPattern:@"^\\p{N}$" options:0 error:nil];
      static NSRegularExpression* re_letter = [NSRegularExpression regularExpressionWithPattern:@"^\\p{L}$" options:0 error:nil];
      NSRange all = NSMakeRange(0, s.length);
      auto matches = [](NSRegularExpression* re, NSString* str, NSRange r) {
        return re != nil && [re firstMatchInString:str options:0 range:r] != nil;
      };
      if (matches(re_space, s, all)) {
        cat = (cp == '\r' || cp == '\n' || cp == 0x2028 || cp == 0x2029 || cp == 0x85) ? 4 : 3;
      } else if (matches(re_number, s, all)) {
        cat = 2;
      } else if (matches(re_letter, s, all)) {
        cat = 1;
      }
    }
  }
  cache.emplace(cp, cat);
  return cat;
}

Tokenizer::Tokenizer(const GGUF& g) {
  pre_ = g.get_string("tokenizer.ggml.pre", "");
  const GGUFValue* tok = g.find("tokenizer.ggml.tokens");
  const GGUFValue* typ = g.find("tokenizer.ggml.token_type");
  const GGUFValue* mrg = g.find("tokenizer.ggml.merges");
  if (tok == nullptr || typ == nullptr) throw std::runtime_error("Tokenizer: tokens/token_type eksik");
  const auto& tokens = std::get<GGUFArray>(tok->value);
  const auto& types = std::get<GGUFArray>(typ->value);
  id_to_token_.reserve(tokens.size());
  token_type_.reserve(tokens.size());
  for (size_t i = 0; i < tokens.size(); i++) {
    const auto& s = std::get<std::string>(tokens[i].value);
    token_to_id_.emplace(s, uint32_t(i));
    id_to_token_.push_back(s);
    int t = 1;
    if (const auto* u = std::get_if<int32_t>(&types[i].value)) t = *u;
    else if (const auto* uu = std::get_if<uint32_t>(&types[i].value)) t = int(*uu);
    token_type_.push_back(t);
  }
  if (mrg != nullptr) {
    const auto& merges = std::get<GGUFArray>(mrg->value);
    int rank = 0;
    for (const auto& m : merges) {
      const std::string& s = std::get<std::string>(m.value);
      size_t sp = s.find(' ');
      if (sp == std::string::npos) { rank++; continue; }
      auto l = token_to_id_.find(s.substr(0, sp));
      auto r = token_to_id_.find(s.substr(sp + 1));
      if (l != token_to_id_.end() && r != token_to_id_.end())
        merge_rank_.emplace((uint64_t(l->second) << 32) | r->second, rank);
      rank++;
    }
  }
  const ByteMap& bm = byte_map();
  for (int b = 0; b < 256; b++) {
    auto it = token_to_id_.find(utf8(bm.byte_to_cp[b]));
    if (it == token_to_id_.end()) throw std::runtime_error("Tokenizer: bayt tokenı eksik");
    byte_token_[b] = it->second;
  }
}

uint32_t Tokenizer::special(const std::string& token) const {
  auto it = token_to_id_.find(token);
  if (it == token_to_id_.end()) throw std::runtime_error("Tokenizer: özel token yok: " + token);
  return it->second;
}

void Tokenizer::bpe(const std::string& piece, std::vector<uint32_t>& out) const {
  std::vector<uint32_t> ids;
  ids.reserve(piece.size());
  for (unsigned char b : piece) ids.push_back(byte_token_[b]);
  while (ids.size() > 1) {
    int best = INT32_MAX;
    size_t best_i = 0;
    for (size_t i = 0; i + 1 < ids.size(); i++) {
      auto it = merge_rank_.find((uint64_t(ids[i]) << 32) | ids[i + 1]);
      if (it != merge_rank_.end() && it->second < best) {
        best = it->second;
        best_i = i;
      }
    }
    if (best == INT32_MAX) break;
    std::string merged = id_to_token_[ids[best_i]] + id_to_token_[ids[best_i + 1]];
    auto it = token_to_id_.find(merged);
    if (it == token_to_id_.end()) break;
    ids[best_i] = it->second;
    ids.erase(ids.begin() + long(best_i) + 1);
  }
  out.insert(out.end(), ids.begin(), ids.end());
}

std::vector<uint32_t> Tokenizer::encode(const std::string& text) const {
  const std::vector<Cp> cps = decode_utf8(text);
  const size_t n = cps.size();
  std::vector<uint32_t> out;
  size_t i = 0;
  auto piece = [&](size_t a, size_t b) { bpe(text.substr(cps[a].begin, cps[b - 1].end - cps[a].begin), out); };
  auto cat = [&](size_t k) { return unicode_category(cps[k].cp); };
  while (i < n) {
    size_t clen = 0;
    if (is_contraction(cps, i, &clen)) {
      piece(i, i + clen);
      i += clen;
      continue;
    }
    const int c = cat(i);
    if (c == 1) {  // harf dizisi
      size_t j = i;
      while (j < n && cat(j) == 1) j++;
      piece(i, j);
      i = j;
      continue;
    }
    if (cps[i].cp != '\r' && cps[i].cp != '\n' && c != 2 && i + 1 < n && cat(i + 1) == 1) {
      // [^\r\n\p{L}\p{N}]? \p{L}+  (önek karakteri + harfler)
      size_t j = i + 1;
      while (j < n && cat(j) == 1) j++;
      piece(i, j);
      i = j;
      continue;
    }
    if (c == 2) {  // tek sayı
      piece(i, i + 1);
      i++;
      continue;
    }
    // ' ?[^\s\p{L}\p{N}]+[\r\n]*'
    {
      size_t j = i;
      if (cps[i].cp == ' ' && i + 1 < n && cat(i + 1) == 0) j = i + 1;
      if (j < n && cat(j) == 0) {
        j++;
        while (j < n && cat(j) == 0) j++;
        while (j < n && (cps[j].cp == '\r' || cps[j].cp == '\n')) j++;
        piece(i, j);
        i = j;
        continue;
      }
    }
    // Boşluk dizisi
    size_t j = i;
    while (j < n && cat(j) >= 3) j++;
    if (j > i) {
      // \s*[\r\n]+ : boşluk dizisinde satırsonu varsa son satırsonuna kadar tüket
      size_t last_nl = i;
      bool has_nl = false;
      for (size_t k = i; k < j; k++)
        if (cat(k) == 4) { last_nl = k; has_nl = true; }
      if (has_nl) {
        piece(i, last_nl + 1);
        i = last_nl + 1;
        continue;
      }
      // \s+(?!\S)
      if (j == n) {
        piece(i, j);
        i = j;
        continue;
      }
      if (j - i > 1) {
        piece(i, j - 1);
        i = j - 1;
        continue;
      }
      // \s+
      piece(i, j);
      i = j;
      continue;
    }
    // Sınıflandırılamayan kod noktası: tek başına
    piece(i, i + 1);
    i++;
  }
  return out;
}

std::string Tokenizer::decode(const std::vector<uint32_t>& ids) const {
  const ByteMap& bm = byte_map();
  std::string out;
  for (uint32_t id : ids) {
    if (id >= id_to_token_.size()) continue;
    if (token_type_[id] != 1) continue;
    for (const Cp& c : decode_utf8(id_to_token_[id])) {
      if (c.cp < 512 && bm.cp_to_byte[c.cp] >= 0) out.push_back(char(bm.cp_to_byte[c.cp]));
    }
  }
  return out;
}

}  // namespace m5qwen
