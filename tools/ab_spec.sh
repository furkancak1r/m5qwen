#!/bin/bash
# Spec A/B: iki ikiliyi dönüşümlü sırayla koşar; çıktı metinlerini karşılaştırır.
# Kullanım: ab_spec.sh <ikiliA> <ikiliB> <çift_sayısı> [max_token]
# Swap >6GB ise koşmadan çıkar (kural). Her koşu timeout 110sn.
set -u
A=${1:?A gerekli}; B=${2:?B gerekli}; N=${3:-3}; MT=${4:-64}
MODEL=~/ai-models/qwen4-35b-a3b-sc117-ud-q4km
PROMPT="The capital of France is"
LOG=${LOG:-/private/var/folders/km/mm56pvpd2x99bntw_gmsjf340000gn/T/opencode/ab_spec.log}
TMPD=$(mktemp -d)
guard() {
  local gb
  gb=$(sysctl -n vm.swapusage | sed 's/,/./g' | sed -n 's/.*used = \([0-9.]*\)M.*/\1/p' | awk '{printf "%.2f", $1/1024}')
  awk -v s="$gb" 'BEGIN{exit !(s<=6.0)}' || { echo "DURDU: swap ${gb}GB > 6GB"; exit 4; }
}
guard
{
  echo "== ab_spec $(date +%T) A=$A B=$B cift=$N mt=$MT =="
  if [ -n "${WARM:-}" ]; then
    # Isınma turu: sayfa-doldurma maliyeti ilk koşuda; ölçüme katma.
    for v in "$A" "$B"; do
      gb=$(sysctl -n vm.swapusage | sed 's/,/./g' | sed -n 's/.*used = \([0-9.]*\)M.*/\1/p' | awk '{printf "%.2f", $1/1024}')
      awk -v s="$gb" 'BEGIN{exit !(s<=6.0)}' || echo "UYARI: swap ${gb}GB > 6GB (isinma icinde)"
      timeout 110 "$v" spec "$MODEL" "$PROMPT" "$MT" --gpu > /dev/null 2>&1
      echo "-- isinma $(basename "$v") $(date +%T)"
    done
  fi
  for ((i=1;i<=N;i++)); do
    guard
    if ((i % 2 == 1)); then order=("$A" "$B"); else order=("$B" "$A"); fi
    for v in "${order[@]}"; do
      # Çift tek ölçüm birimidir: çift başında eşik zorunlu (yukarıda),
      # çift içinde yalnız uyarı - yoksa koşunun kendi baskısı yarıyı keser.
      gb=$(sysctl -n vm.swapusage | sed 's/,/./g' | sed -n 's/.*used = \([0-9.]*\)M.*/\1/p' | awk '{printf "%.2f", $1/1024}')
      awk -v s="$gb" 'BEGIN{exit !(s<=6.0)}' || echo "UYARI: swap ${gb}GB > 6GB (cift icinde, olcum surer)"
      name=$(basename "$v")
      out=$(timeout 110 "$v" spec "$MODEL" "$PROMPT" "$MT" --gpu 2>&1)
      echo "$out" | sed -n '/^---$/,/^---$/p' | sed '1d;$d' > "$TMPD/$name.$i.txt"
      tps=$(echo "$out" | grep -oE '\([0-9.]+ tok/s\)' | tr -d '()')
      acc=$(echo "$out" | grep -oE 'kabul: [0-9]+/[0-9]+')
      echo "-- cift$i $name $(date +%T) $tps $acc"
    done
  done
  echo "== cikti karsilastirmasi =="
  for ((i=1;i<=N;i++)); do
    na=$(basename "$A"); nb=$(basename "$B")
    if cmp -s "$TMPD/$na.$i.txt" "$TMPD/$nb.$i.txt"; then echo "cift$i: cikti AYNI"; else echo "cift$i: CIKTI FARKLI!"; fi
  done
} | tee -a "$LOG"
rm -rf "$TMPD"
