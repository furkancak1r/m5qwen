// Q4_K / Q8_0 referans çekirdek testleri: make test
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "quant.hpp"

using namespace m5qwen;

static int g_fail = 0;
#define CHECK(cond, msg)                                     \
  do {                                                       \
    if (!(cond)) {                                           \
      std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, msg); \
      g_fail++;                                              \
    }                                                        \
  } while (0)

int main() {
  // 1) Q4_K yerleşimi: d=1, dmin=0, tüm ölçekler 1, qs=0 => tüm çıktılar 0.
  {
    block_q4_K b{};
    b.d = _Float16(1.0f);
    b.dmin = _Float16(0.0f);
    std::memset(b.scales, 0x01, sizeof(b.scales));  // her 6-bit alan 1
    std::memset(b.qs, 0, sizeof(b.qs));
    float out[kQK_K];
    dequantize_q4_K(b, out);
    bool all_zero = true;
    for (float v : out) all_zero = all_zero && v == 0.0f;
    CHECK(all_zero, "qs=0 iken tüm çıktı 0 olmalı");
  }
  // 2) qs=0xFF, d=1, dmin=0, ölçekler 1 => her değer 15.
  {
    block_q4_K b{};
    b.d = _Float16(1.0f);
    b.dmin = _Float16(0.0f);
    std::memset(b.scales, 0x01, sizeof(b.scales));
    std::memset(b.qs, 0xFF, sizeof(b.qs));
    float out[kQK_K];
    dequantize_q4_K(b, out);
    bool all_15 = true;
    for (float v : out) all_15 = all_15 && v == 15.0f;
    CHECK(all_15, "qs=0xFF iken tüm çıktı 15 olmalı");
  }
  // 3) Yerleşim: qs[0]=0xFF ise y[0]=15 ve y[32]=15 olmalı, y[1]=0.
  {
    block_q4_K b{};
    b.d = _Float16(1.0f);
    b.dmin = _Float16(0.0f);
    std::memset(b.scales, 0x01, sizeof(b.scales));
    b.qs[0] = 0xFF;
    float out[kQK_K];
    dequantize_q4_K(b, out);
    CHECK(out[0] == 15.0f, "alt nibble y[0]");
    CHECK(out[1] == 0.0f, "komşu eleman 0");
    CHECK(out[32] == 15.0f, "üst nibble y[32]");
  }
  // 4) Min terimi: dmin=1, min ölçeği 2, qs=0 => değer -2.
  {
    block_q4_K b{};
    b.d = _Float16(1.0f);
    b.dmin = _Float16(1.0f);
    std::memset(b.scales, 0, sizeof(b.scales));
    b.scales[4] = 2;  // ilk alt blokların min ölçeği
    float out[kQK_K];
    dequantize_q4_K(b, out);
    CHECK(out[0] == -2.0f, "min terimi -2");
  }
  // 5) Nokta çarpım ile açılmış vektör çarpımı aynı olmalı.
  {
    block_q4_K b{};
    b.d = _Float16(0.5f);
    b.dmin = _Float16(0.25f);
    for (int i = 0; i < 12; i++) b.scales[i] = static_cast<uint8_t>(i * 3 + 1);
    for (int i = 0; i < 128; i++) b.qs[i] = static_cast<uint8_t>((i * 37) & 0xFF);
    float y[kQK_K];
    for (int i = 0; i < kQK_K; i++) y[i] = std::sin(float(i) * 0.1f);
    float fused = dot_q4_K_f32(&b, y, kQK_K);
    float out[kQK_K];
    dequantize_q4_K(b, out);
    double ref = 0;
    for (int i = 0; i < kQK_K; i++) ref += double(out[i]) * double(y[i]);
    CHECK(std::fabs(double(fused) - ref) < 1e-3 * std::max(1.0, std::fabs(ref)), "füzyonlu nokta çarpım referansla uyuşmalı");
  }
  // 6) Q8_0.
  {
    block_q8_0 b{};
    b.d = _Float16(0.5f);
    for (int i = 0; i < kQK8_0; i++) b.qs[i] = static_cast<int8_t>(i - 16);
    float out[kQK8_0];
    dequantize_q8_0(b, out);
    bool ok = true;
    for (int i = 0; i < kQK8_0; i++) ok = ok && out[i] == 0.5f * float(i - 16);
    CHECK(ok, "Q8_0 açma");
  }

  if (g_fail == 0) std::printf("TÜM TESTLER GEÇTİ\n");
  else std::printf("%d TEST BAŞARISIZ\n", g_fail);
  return g_fail == 0 ? 0 : 1;
}
