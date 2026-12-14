#include "gguf.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>

namespace m5qwen {

namespace {
constexpr uint32_t kMagic = 0x46554747;  // "GGUF" little-endian
}

uint64_t tensor_bytes(uint32_t type, uint64_t n) {
  switch (type) {
    case 0: return n * 4;              // F32
    case 1: case 25: return n * 2;     // F16, BF16
    case 2: return (n / 32) * 18;      // Q4_0
    case 3: return (n / 32) * 20;      // Q4_1
    case 6: return (n / 32) * 22;      // Q5_0
    case 7: return (n / 32) * 24;      // Q5_1
    case 8: return (n / 32) * 34;      // Q8_0
    case 10: return (n / 256) * 84;    // Q2_K
    case 11: return (n / 256) * 110;   // Q3_K
    case 12: return (n / 256) * 144;   // Q4_K
    case 13: return (n / 256) * 176;   // Q5_K
    case 14: return (n / 256) * 210;   // Q6_K
    case 20: return (n / 32) * 18;     // IQ4_NL
    case 23: return (n / 256) * 136;   // IQ4_XS
    case 30: return n * 2;            // BF16 (kullanıcı tanımı)
    default: return 0;
  }
}

GGUF::GGUF(const std::string& path) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("GGUF: dosya açılamadı: " + path);
  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    ::close(fd);
    throw std::runtime_error("GGUF: stat hatası: " + path);
  }
  file_size_ = static_cast<uint64_t>(st.st_size);
  map_size_ = static_cast<size_t>(file_size_);
  void* p = ::mmap(nullptr, map_size_, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (p == MAP_FAILED) throw std::runtime_error("GGUF: mmap hatası: " + path);
  base_ = static_cast<const uint8_t*>(p);
  parse();
}

GGUF::~GGUF() {
  if (base_ != nullptr) ::munmap(const_cast<uint8_t*>(base_), map_size_);
}

const GGUFValue* GGUF::find(const std::string& key) const {
  auto it = metadata_.find(key);
  return it == metadata_.end() ? nullptr : &it->second;
}

std::string GGUF::get_string(const std::string& key, const std::string& fallback) const {
  const GGUFValue* v = find(key);
  if (v == nullptr) return fallback;
  if (auto s = std::get_if<std::string>(&v->value)) return *s;
  return fallback;
}

uint64_t GGUF::get_uint(const std::string& key, uint64_t fallback) const {
  const GGUFValue* v = find(key);
  if (v == nullptr) return fallback;
  return std::visit(
      [&](auto&& x) -> uint64_t {
        using T = std::decay_t<decltype(x)>;
        if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) return static_cast<uint64_t>(x);
        if constexpr (std::is_floating_point_v<T>) return static_cast<uint64_t>(x);
        return fallback;
      },
      v->value);
}

template <typename T> T GGUF::read_scalar() {
  if (cursor_ + sizeof(T) > file_size_) throw std::runtime_error("GGUF: beklenmedik dosya sonu");
  T v;
  std::memcpy(&v, base_ + cursor_, sizeof(T));
  cursor_ += sizeof(T);
  return v;
}

uint64_t GGUF::read_u64() { return read_scalar<uint64_t>(); }
uint32_t GGUF::read_u32() { return read_scalar<uint32_t>(); }

std::string GGUF::read_string() {
  uint64_t n = read_u64();
  if (cursor_ + n > file_size_) throw std::runtime_error("GGUF: dize dosya sonunu aşıyor");
  std::string s(reinterpret_cast<const char*>(base_ + cursor_), n);
  cursor_ += n;
  return s;
}

GGUFValue GGUF::read_value(uint32_t type) {
  auto t = static_cast<GGUFType>(type);
  switch (t) {
    case GGUFType::UINT8: return {t, read_scalar<uint8_t>()};
    case GGUFType::INT8: return {t, read_scalar<int8_t>()};
    case GGUFType::UINT16: return {t, read_scalar<uint16_t>()};
    case GGUFType::INT16: return {t, read_scalar<int16_t>()};
    case GGUFType::UINT32: return {t, read_scalar<uint32_t>()};
    case GGUFType::INT32: return {t, read_scalar<int32_t>()};
    case GGUFType::FLOAT32: return {t, read_scalar<float>()};
    case GGUFType::BOOL: return {t, read_scalar<uint8_t>() != 0};
    case GGUFType::STRING: return {t, read_string()};
    case GGUFType::UINT64: return {t, read_scalar<uint64_t>()};
    case GGUFType::INT64: return {t, read_scalar<int64_t>()};
    case GGUFType::FLOAT64: return {t, read_scalar<double>()};
    case GGUFType::ARRAY: {
      uint32_t elem_type = read_u32();
      uint64_t count = read_u64();
      GGUFArray arr;
      arr.reserve(count);
      for (uint64_t i = 0; i < count; i++) arr.push_back(read_value(elem_type));
      return {t, std::move(arr)};
    }
  }
  throw std::runtime_error("GGUF: bilinmeyen metadata türü: " + std::to_string(type));
}

void GGUF::parse() {
  if (read_u32() != kMagic) throw std::runtime_error("GGUF: sihirli sayı hatalı (bu bir GGUF değil)");
  version_ = read_u32();
  if (version_ != 2 && version_ != 3) throw std::runtime_error("GGUF: desteklenmeyen sürüm: " + std::to_string(version_));
  tensor_count_ = read_u64();
  kv_count_ = read_u64();
  for (uint64_t i = 0; i < kv_count_; i++) {
    std::string key = read_string();
    uint32_t type = read_u32();
    metadata_.emplace(std::move(key), read_value(type));
  }
  tensors_.reserve(tensor_count_);
  for (uint64_t i = 0; i < tensor_count_; i++) {
    GGUFTensorInfo t;
    t.name = read_string();
    uint32_t n_dims = read_u32();
    if (n_dims > 8) throw std::runtime_error("GGUF: tensör boyut sayısı çok yüksek");
    t.dims.resize(n_dims);
    for (uint32_t d = 0; d < n_dims; d++) t.dims[d] = read_u64();
    t.type = read_u32();
    t.offset = read_u64();
    tensors_.push_back(std::move(t));
  }
  // Hizalama metadata'da belirtilebilir; varsayılan 32 bayt.
  uint64_t alignment = get_uint("general.alignment", 32);
  if (alignment == 0) alignment = 32;
  data_offset_ = (cursor_ + alignment - 1) / alignment * alignment;
}

std::string GGUF::type_name(GGUFType t) {
  switch (t) {
    case GGUFType::UINT8: return "u8";
    case GGUFType::INT8: return "i8";
    case GGUFType::UINT16: return "u16";
    case GGUFType::INT16: return "i16";
    case GGUFType::UINT32: return "u32";
    case GGUFType::INT32: return "i32";
    case GGUFType::FLOAT32: return "f32";
    case GGUFType::BOOL: return "bool";
    case GGUFType::STRING: return "str";
    case GGUFType::ARRAY: return "arr";
    case GGUFType::UINT64: return "u64";
    case GGUFType::INT64: return "i64";
    case GGUFType::FLOAT64: return "f64";
  }
  return "?";
}

std::string GGUF::tensor_type_name(uint32_t t) {
  switch (t) {
    case 0: return "F32";
    case 1: return "F16";
    case 2: return "Q4_0";
    case 3: return "Q4_1";
    case 6: return "Q5_0";
    case 7: return "Q5_1";
    case 8: return "Q8_0";
    case 9: return "Q8_1";
    case 10: return "Q2_K";
    case 11: return "Q3_K";
    case 12: return "Q4_K";
    case 13: return "Q5_K";
    case 14: return "Q6_K";
    case 15: return "Q8_K";
    case 16: return "IQ2_XXS";
    case 17: return "IQ2_XS";
    case 18: return "IQ3_XXS";
    case 19: return "IQ1_S";
    case 20: return "IQ4_NL";
    case 21: return "IQ3_S";
    case 22: return "IQ2_S";
    case 23: return "IQ4_XS";
    case 24: return "IQ1_M";
    case 25: return "BF16";
    case 30: return "BF16"; case 34: return "TQ1_0";
    case 35: return "TQ2_0";
  }
  return "tip-" + std::to_string(t);
}

}  // namespace m5qwen
