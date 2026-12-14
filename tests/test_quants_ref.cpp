// Referans karşılaştırma: gguf Python paketinin dequantize çıktısına karşı
// her tensor formatını doğrular. Veri: tools/gen_quant_ref.py -> build/ref_quants.bin
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

#include "quant.hpp"

using namespace m5qwen;

int main(int argc, char** argv) {
  const char* file = argc > 1 ? argv[1] : "build/ref_quants.bin";
  std::ifstream in(file, std::ios::binary);
  if (!in) {
    std::printf("veri yok: %s (önce tools/gen_quant_ref.py çalıştır)\n", file);
    return 2;
  }
  std::vector<char> data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  size_t pos = 0;
  int total_fail = 0;
  while (pos + 8 <= data.size()) {
    uint32_t type, count;
    std::memcpy(&type, &data[pos], 4);
    std::memcpy(&count, &data[pos + 4], 4);
    pos += 8;
    size_t block_elems = 0;
    size_t block_bytes = 0;
    switch (type) {
      case 0: block_elems = 1; block_bytes = 4; break;
      case 1: block_elems = 1; block_bytes = 2; break;
      case 30: block_elems = 1; block_bytes = 2; break;
      case 8: block_elems = 32; block_bytes = 34; break;
      case 12: block_elems = 256; block_bytes = 144; break;
      case 13: block_elems = 256; block_bytes = 176; break;
      case 14: block_elems = 256; block_bytes = 210; break;
      case 23: block_elems = 256; block_bytes = 136; break;
      default:
        std::printf("bilinmeyen tür %u\n", type);
        return 1;
    }
    size_t raw_bytes = size_t(count) / block_elems * block_bytes;
    const uint8_t* raw = reinterpret_cast<const uint8_t*>(&data[pos]);
    pos += raw_bytes;
    const float* ref = reinterpret_cast<const float*>(&data[pos]);
    size_t ref_bytes = size_t(count) * sizeof(float);
    pos += ref_bytes;
    if (pos > data.size()) {
      std::printf("bozuk veri dosyası\n");
      return 1;
    }

    std::vector<float> out(count);
    switch (type) {
      case 0: std::memcpy(out.data(), raw, size_t(count) * 4); break;
      case 1: {
        const _Float16* h = reinterpret_cast<const _Float16*>(raw);
        for (size_t i = 0; i < count; i++) out[i] = float(h[i]);
        break;
      }
      case 30: {
        const uint16_t* h = reinterpret_cast<const uint16_t*>(raw);
        for (size_t i = 0; i < count; i++) out[i] = bf16_to_float(h[i]);
        break;
      }
      case 8: {
        const block_q8_0* b = reinterpret_cast<const block_q8_0*>(raw);
        for (size_t i = 0; i < count / 32; i++) dequantize_q8_0(b[i], &out[i * 32]);
        break;
      }
      case 12: {
        const block_q4_K* b = reinterpret_cast<const block_q4_K*>(raw);
        for (size_t i = 0; i < count / 256; i++) dequantize_q4_K(b[i], &out[i * 256]);
        break;
      }
      case 13: {
        const block_q5_K* b = reinterpret_cast<const block_q5_K*>(raw);
        for (size_t i = 0; i < count / 256; i++) dequantize_q5_K(b[i], &out[i * 256]);
        break;
      }
      case 14: {
        const block_q6_K* b = reinterpret_cast<const block_q6_K*>(raw);
        for (size_t i = 0; i < count / 256; i++) dequantize_q6_K(b[i], &out[i * 256]);
        break;
      }
      case 23: {
        const block_iq4_xs* b = reinterpret_cast<const block_iq4_xs*>(raw);
        for (size_t i = 0; i < count / 256; i++) dequantize_iq4_xs(b[i], &out[i * 256]);
        break;
      }
    }
    int mismatches = 0;
    size_t first = 0;
    double max_rel = 0;
    for (size_t i = 0; i < count; i++) {
      double denom = std::max(1e-6, double(std::fabs(ref[i])));
      double rel = std::fabs(double(out[i]) - double(ref[i])) / denom;
      if (!(rel <= 1e-5)) {
        if (mismatches == 0) first = i;
        mismatches++;
        max_rel = std::max(max_rel, std::isfinite(rel) ? rel : 1e9);
      }
    }
    std::printf("tür %-2u (%zu eleman): %s", type, count, mismatches == 0 ? "EŞLEŞTİ" : "FARKLI");
    if (mismatches) std::printf("  (%d uyuşmazlık, ilk indeks %zu: cpp=%g ref=%g, en büyük bağıl hata %.2e)", mismatches, first, out[first], ref[first], max_rel);
    std::printf("\n");
    total_fail += mismatches == 0 ? 0 : 1;
  }
  std::printf(total_fail == 0 ? "TÜM FORMATLAR DOĞRULANDI\n" : "%d FORMAT BAŞARISIZ\n", total_fail);
  return total_fail == 0 ? 0 : 1;
}
