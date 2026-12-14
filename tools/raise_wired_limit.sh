#!/bin/bash
# Metal GPU wired bellek limitini yükseltir (93k bağlam decode OOM'unu çözer).
# Root gerekir; bu betik sudo ile çağrılmalı ya da kendisi sudo kullanır.
# Kalıcı çözüm için: ~/ai-models/splash/system/README.md (LaunchDaemon).
set -eu
LIMIT_MB=${1:-30000}
echo "mevcut: $(sysctl -n iogpu.wired_limit_mb) MB (0 = sistem varsayılanı)"
sudo sysctl "iogpu.wired_limit_mb=$LIMIT_MB"
echo "yeni: $(sysctl -n iogpu.wired_limit_mb) MB"
