"""Minik qwen4exp modelinde motor ile HF referansını aşama aşama karşılaştırır.

Kullanım:
  python3 tools/tiny_check.py            # tam karşılaştırma (venv'de HF çalıştırır)
  python3 tools/tiny_check.py --no-ref   # yalnız motoru çalıştır (HF dökümleri önceki koşudan)
"""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = "/tmp/tinyref"
DUMP = "/tmp/tinydump"
VENV_PY = "/tmp/qwen4ref/bin/python"


def main() -> int:
    if "--no-ref" not in sys.argv:
        r = subprocess.run([VENV_PY, os.path.join(ROOT, "tools/tiny_ref.py"), OUT],
                           cwd=ROOT, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-2000:])
            print(r.stderr[-3000:])
            return 1
    import shutil
    shutil.rmtree(DUMP, ignore_errors=True)
    os.makedirs(DUMP, exist_ok=True)
    ids = open(os.path.join(OUT, "ids.txt")).read().strip().replace(" ", ",")
    r = subprocess.run([os.path.join(ROOT, "build/m5qwen"), "forward-ids", os.path.join(OUT, "tiny.gguf"),
                        ids, os.path.join(OUT, "got_logits.f32")],
                       cwd=ROOT, env={**os.environ, "M5Q_DUMP": DUMP}, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-3000:])
        return 1

    hf = os.path.join(OUT, "hf")
    hc = 4

    def load(p: str) -> np.ndarray:
        return np.fromfile(p, dtype=np.float32)

    def diff(label: str, ref_path: str, mine_path: str, transform=None) -> None:
        if not (os.path.exists(ref_path) and os.path.exists(mine_path)):
            print(f"{label:24s} (eksik dosya, atlandı)")
            return
        a = load(ref_path)
        b = load(mine_path)
        if transform is not None:
            b = transform(b)
        if a.shape != b.shape:
            print(f"{label:24s} BOYUT {a.shape} {b.shape}")
            return
        d = float(np.abs(a - b).max())
        print(f"{label:24s} max|fark|={d:.6f}  ref_rms={float(np.sqrt((a*a).mean())):.5f}  my_rms={float(np.sqrt((b*b).mean())):.5f}")

    diff("gömme", f"{hf}/00_hidden.f32", f"{DUMP}/00_embed.f32")
    diff("ple sonrası res", f"{hf}/01_ple_res.f32", f"{DUMP}/01_ple_res.f32")
    for il in range(4):
        diff(f"L{il} attn mixed", f"{hf}/02_attn_mixed_{il}.f32", f"{DUMP}/02_attn_mixed_{il}.f32")
        diff(f"L{il} attn inject", f"{hf}/03_attn_inject_{il}.f32", f"{DUMP}/03_attn_inject_{il}.f32")
        diff(f"L{il} attn branch", f"{hf}/04_attn_branch_{il}.f32", f"{DUMP}/04_attn_branch_{il}.f32")
        diff(f"L{il} ffn mixed", f"{hf}/06_ffn_mixed_{il}.f32", f"{DUMP}/06_ffn_mixed_{il}.f32")
        diff(f"L{il} ffn branch", f"{hf}/07_ffn_branch_{il}.f32", f"{DUMP}/07_ffn_branch_{il}.f32")
        diff(f"L{il} çıkış", f"{hf}/{il+1:02d}_hidden.f32", f"{DUMP}/08_res_{il}.f32")

    a = load(os.path.join(OUT, "expected_logits.f32"))
    b = load(os.path.join(OUT, "got_logits.f32"))
    print(f"{'LOGITS':24s} max|fark|={float(np.abs(a-b).max()):.6f}  ref_top5={np.argsort(-a)[:5]}  my_top5={np.argsort(-b)[:5]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
