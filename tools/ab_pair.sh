#!/bin/bash
# Ardışık A/B çifti: iki varyantı dönüşümlü sırayla bench 256/32 koşar.
# Kullanım: ab_pair.sh <A> <B> <çift_sayısı> [logdosyası]
#   A/B .metallib ise: aynı ikili (build/m5qwen) M5Q_METALLIB ile koşulur
#                      (çekirdek değişiklikleri bu yolla ölçülür).
#   A/B çalıştırılabilir ise: ikililer doğrudan koşulur; DİKKAT ikisi de aynı
#   build/m5qwen.metallib'i kullanır, yani yalnız host kodu farkı ölçülür.
# Swap >6GB ise koşmadan çıkar (kural). Her koşu timeout 115sn.
set -u
A=${1:?A gerekli}; B=${2:?B gerekli}; N=${3:-3}
LOG=${4:-/private/var/folders/km/mm56pvpd2x99bntw_gmsjf340000gn/T/opencode/ab.log}
MODEL=~/ai-models/qwen4-35b-a3b-sc117-ud-q4km
case "$A$B" in
  *.metallib*.metallib)
    MODE=metal; CMD=./build/m5qwen; VARENV=M5Q_METALLIB ;;
  *metallib*)
    echo "A ve B ayni turden olmali (.metallib ya da ikili)"; exit 2 ;;
  *)
    MODE=binary; CMD= ;;
esac
swap_gb=$(sysctl -n vm.swapusage | sed 's/,/./g' | sed -n 's/.*used = \([0-9.]*\)M.*/\1/p' | awk '{printf "%.2f", $1/1024}')
awk -v s="$swap_gb" 'BEGIN{exit !(s<=6.0)}' || { echo "swap $swap_gb GB > 6GB, kosu yok"; exit 3; }
{
  echo "== ab_pair $(date +%T) mod=$MODE A=$A B=$B cift=$N swap=${swap_gb}GB =="
  for ((i=1;i<=N;i++)); do
    if ((i % 2 == 1)); then order=("$A" "$B"); else order=("$B" "$A"); fi
    for v in "${order[@]}"; do
      now_gb=$(sysctl -n vm.swapusage | sed 's/,/./g' | sed -n 's/.*used = \([0-9.]*\)M.*/\1/p' | awk '{printf "%.2f", $1/1024}')
      awk -v s="$now_gb" 'BEGIN{exit !(s<=6.0)}' || { echo "DURDU: kosu oncesi swap ${now_gb}GB > 6GB"; exit 4; }
      echo "-- cift$i $v $(date +%T) swap=${now_gb}GB"
      if [ "$MODE" = metal ]; then
        env M5Q_METALLIB="$v" timeout 115 "$CMD" bench "$MODEL" 256 32 --gpu 2>&1 | grep -E "prefill|decode" || echo "kosu-basarisiz/timeout:$v"
      else
        timeout 115 "$v" bench "$MODEL" 256 32 --gpu 2>&1 | grep -E "prefill|decode" || echo "kosu-basarisiz/timeout:$v"
      fi
    done
  done
} | tee -a "$LOG"
