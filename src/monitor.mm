// Donanım monitörü ve Metal cihaz araştırması (Objective-C++).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <mach/mach.h>
#include <mach/mach_host.h>
#include <sys/sysctl.h>

#include <sstream>

#include "monitor.hpp"

namespace m5qwen {

HardwareState read_hardware_state() {
  HardwareState s;
  // Termal durum: yalnız resmi Foundation API'si.
  s.thermal = static_cast<int>(NSProcessInfo.processInfo.thermalState);

  // Swap.
  xsw_usage vma{};
  size_t len = sizeof(vma);
  if (sysctlbyname("vm.swapusage", &vma, &len, nullptr, 0) == 0) {
    s.swap_used_mb = vma.xsu_used / 1048576;
  }

  // Bellek baskısı düzeyi: 1 normal, 2 uyarı, 4 kritik.
  int level = 0;
  len = sizeof(level);
  if (sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &len, nullptr, 0) == 0) {
    s.memory_pressure = level;
  }

  // Boş ve wired sayfalar.
  vm_statistics64_data_t vm{};
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
  if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) == KERN_SUCCESS) {
    uint64_t page_size = 0;
    size_t ps = sizeof(page_size);
    if (sysctlbyname("hw.pagesize", &page_size, &ps, nullptr, 0) != 0) page_size = static_cast<uint64_t>(vm_page_size);
    s.free_mb = static_cast<uint64_t>(vm.free_count) * page_size / 1048576;
    s.wired_mb = static_cast<uint64_t>(vm.wire_count) * page_size / 1048576;
  }
  return s;
}

bool should_throttle(const HardwareState& s) {
  // Termal: serious/critical. Bellek: warning/critical. Swap: 4 GB üstü.
  return s.thermal >= 2 || s.memory_pressure >= 2 || s.swap_used_mb > 4096;
}

std::string hardware_state_text(const HardwareState& s) {
  static const char* kThermal[] = {"nominal", "fair", "serious", "critical"};
  std::ostringstream o;
  o << "termal: " << (s.thermal >= 0 && s.thermal <= 3 ? kThermal[s.thermal] : "?")
    << ", bellek baskısı: " << s.memory_pressure
    << ", swap: " << s.swap_used_mb << " MB"
    << ", boş: " << s.free_mb << " MB"
    << ", wired: " << s.wired_mb << " MB"
    << (should_throttle(s) ? "  [KISILMALI]" : "  [uygun]");
  return o.str();
}

std::string metal_device_summary() {
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  if (dev == nil) return "Metal cihazı bulunamadı";
  std::ostringstream o;
  o << "cihaz: " << dev.name.UTF8String << "\n"
    << "birleşik bellek: " << (dev.hasUnifiedMemory ? "evet" : "hayır") << "\n"
    << "önerilen çalışma seti: " << (dev.recommendedMaxWorkingSetSize / 1073741824.0) << " GiB\n"
    << "maks. buffer: " << (dev.maxBufferLength / 1073741824.0) << " GiB\n"
    << "komut kuyruğu: " << ([dev newCommandQueue] != nil ? "açıldı" : "yok") << "\n"
    << "Apple9 ailesi: " << (([dev respondsToSelector:@selector(supportsFamily:)] && [dev supportsFamily:MTLGPUFamilyApple9]) ? "evet" : "hayır");
  return o.str();
}

}  // namespace m5qwen
