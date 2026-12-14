#!/bin/bash
# Ardışık A/B cifti: iki ikiliyi donusumlu sirayla bench 256/32 kosar.
# Kullanim: ab_pair.sh <ikiliA> <ikiliB> <cift_sayisi> [logdosyasi]
# Swap >6GB ise kosmadan cikar (kural). Her kosu timeout 115sn.
set -u
A=${1:?ikiliA gerekli}; B=${2:?ikiliB gerekli}; N=${3:-3}
LOG=${4:-/private/var/folders/km/mm56pvpd2x99bntw_gmsjf340000gn/T/opencode/ab.log}
MODEL=~/ai-models/qwen4-35b-a3b-sc117-ud-q4km
swap_gb=$(sysctl -n vm.swapusage | sed 's/,/./g' | sed -n 's/.*used = \([0-9.]*\)M.*/\1/p' | awk '{printf "%.2f", $1/1024}')
awk -v s="$swap_gb" 'BEGIN{exit !(s<=6.0)}' || { echo "swap $swap_gb GB > 6GB, kosu yok"; exit 3; }
{
  echo "== ab_pair $(date +%T) A=$A B=$B cift=$N swap=${swap_gb}GB =="
  for ((i=1;i<=N;i++)); do
    if ((i % 2 == 1)); then order=("$A" "$B"); else order=("$B" "$A"); fi
    for bin in "${order[@]}"; do
      now_gb=$(sysctl -n vm.swapusage | sed 's/,/./g' | sed -n 's/.*used = \([0-9.]*\)M.*/\1/p' | awk '{printf "%.2f", $1/1024}')
      awk -v s="$now_gb" 'BEGIN{exit !(s<=6.0)}' || { echo "DURDU: kosu oncesi swap ${now_gb}GB > 6GB"; exit 4; }
      echo "-- cift$i $bin $(date +%T) swap=${now_gb}GB"
      timeout 115 "$bin" bench "$MODEL" 256 32 --gpu 2>&1 | grep -E "prefill|decode" || echo "kosu-basarisiz/timeout:$bin"
    done
  done
} | tee -a "$LOG"
