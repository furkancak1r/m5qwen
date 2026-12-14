#!/bin/sh
# Tek degiskenli fusion A/B: matvec_gdnout kapali ikili derle.
# Kosul: swap <= 10 GB ve yuk sakin (cagiran tarafindan kontrol edilir).
# Sonuc: build/m5qwen-gdnoutoff (+ build/m5qwen guncel kaynakla yeniden derlenir)
set -eu
cd "$(dirname "$0")/.."
cp src/qwen4.cpp src/qwen4.cpp.bak-abswitch
restore() {
  cp src/qwen4.cpp.bak-abswitch src/qwen4.cpp
}
trap restore EXIT INT TERM
cp alt/qwen4_gdnout_off.cpp src/qwen4.cpp
make -s
mv build/m5qwen build/m5qwen-gdnoutoff
restore
trap - EXIT INT TERM
make -s
echo "hazir: build/m5qwen (guncel) ve build/m5qwen-gdnoutoff"
