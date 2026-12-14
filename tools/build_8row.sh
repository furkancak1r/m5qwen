#!/bin/sh
# Tek degiskenli matvec deneyi: satir/threadgroup 4->8.
# Kosul: swap <= 6 GB ve yuk sakin (cagiran tarafindan kontrol edilir).
# Sonuc: build/m5qwen-8row (+ build/m5qwen guncel kaynakla yeniden derlenir)
set -eu
cd "$(dirname "$0")/.."
cp kernels/gpu_ops.metal kernels/gpu_ops.metal.bak-8row
cp src/gpu_graph.mm src/gpu_graph.mm.bak-8row
restore() {
  cp kernels/gpu_ops.metal.bak-8row kernels/gpu_ops.metal
  cp src/gpu_graph.mm.bak-8row src/gpu_graph.mm
}
trap restore EXIT INT TERM
cp alt/gpu_ops_8row.metal kernels/gpu_ops.metal
cp alt/gpu_graph_8row.mm src/gpu_graph.mm
make -s metal
make -s
mv build/m5qwen build/m5qwen-8row
restore
trap - EXIT INT TERM
make -s metal
make -s
echo "hazir: build/m5qwen (guncel) ve build/m5qwen-8row"
