#pragma once
// Apple Silicon donanım durumu: termal baskı, bellek baskısı, swap.
#include <cstdint>
#include <string>

namespace m5qwen {

struct HardwareState {
  int thermal = 0;          // 0 nominal, 1 fair, 2 serious, 3 critical (NSProcessInfo)
  int memory_pressure = 0;  // 1 normal, 2 warning, 4 critical (kern.memorystatus_vm_pressure_level)
  uint64_t swap_used_mb = 0;
  uint64_t free_mb = 0;
  uint64_t wired_mb = 0;
};

// Swift/ObjC köprüsü: .mm dosyasında tanımlı.
HardwareState read_hardware_state();

// Metal cihaz özeti; Metal yoksa açıklayıcı metin.
std::string metal_device_summary();

// Termal veya bellek baskısı yüksekse ya da swap şiştiyse iş yükünü kısmalı.
bool should_throttle(const HardwareState& s);
std::string hardware_state_text(const HardwareState& s);

}  // namespace m5qwen
