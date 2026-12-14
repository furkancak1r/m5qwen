#pragma once
// GGUF v2/v3 okuyucu: yalnız başlık ve tensör tablosu, veri mmap ile erişilir.
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace m5qwen {

// Bir tensörün bayt boyu (GGML nicemleme türüne göre); bilinmeyen türde 0.
uint64_t tensor_bytes(uint32_t type, uint64_t elements);

enum class GGUFType : uint32_t {
  UINT8 = 0, INT8 = 1, UINT16 = 2, INT16 = 3, UINT32 = 4, INT32 = 5,
  FLOAT32 = 6, BOOL = 7, STRING = 8, ARRAY = 9, UINT64 = 10, INT64 = 11, FLOAT64 = 12,
};

struct GGUFValue;
using GGUFArray = std::vector<GGUFValue>;
using GGUFVariant = std::variant<uint8_t, int8_t, uint16_t, int16_t, uint32_t, int32_t,
                                float, bool, std::string, uint64_t, int64_t, double,
                                GGUFArray>;

struct GGUFValue {
  GGUFType type;
  GGUFVariant value;
};

struct GGUFTensorInfo {
  std::string name;
  std::vector<uint64_t> dims;
  uint32_t type = 0;
  uint64_t offset = 0;  // veri bölümüne göre bağıl
};

class GGUF {
 public:
  // Dosyayı mmap eder; yalnız başlık ve tensör tablosu ayrıştırılır.
  explicit GGUF(const std::string& path);
  ~GGUF();
  GGUF(const GGUF&) = delete;
  GGUF& operator=(const GGUF&) = delete;

  uint32_t version() const { return version_; }
  uint64_t tensor_count() const { return tensor_count_; }
  const std::map<std::string, GGUFValue>& metadata() const { return metadata_; }
  const std::vector<GGUFTensorInfo>& tensors() const { return tensors_; }
  uint64_t data_offset() const { return data_offset_; }
  uint64_t file_size() const { return file_size_; }
  const uint8_t* data() const { return base_; }
  // Bir tensörün dosyadaki mutlak başlangıcı.
  const uint8_t* tensor_ptr(const GGUFTensorInfo& t) const { return base_ + data_offset_ + t.offset; }

  // İsimli metadata; yoksa nullptr.
  const GGUFValue* find(const std::string& key) const;
  std::string get_string(const std::string& key, const std::string& fallback = "") const;
  uint64_t get_uint(const std::string& key, uint64_t fallback = 0) const;

  static std::string type_name(GGUFType t);
  static std::string tensor_type_name(uint32_t t);

 private:
  void parse();
  GGUFValue read_value(uint32_t type);
  std::string read_string();
  uint64_t read_u64();
  uint32_t read_u32();
  template <typename T> T read_scalar();

  const uint8_t* base_ = nullptr;
  size_t map_size_ = 0;
  uint64_t file_size_ = 0;
  uint64_t cursor_ = 0;
  uint32_t version_ = 0;
  uint64_t tensor_count_ = 0;
  uint64_t kv_count_ = 0;
  uint64_t data_offset_ = 0;
  std::map<std::string, GGUFValue> metadata_;
  std::vector<GGUFTensorInfo> tensors_;
};

}  // namespace m5qwen
