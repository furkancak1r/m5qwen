#!/usr/bin/env python3
"""Her GGML nicemleme türü için gguf.quants.dequantize referans verisi üretir.
Çıktı: build/ref_quants.bin  (u32 type, u32 elem_count, ham baytlar, f32 referans)"""
import struct
import sys
import numpy as np
from gguf import GGMLQuantizationType
from gguf.quants import dequantize

BLOCK = {
    GGMLQuantizationType.F32: (1, 4),
    GGMLQuantizationType.F16: (1, 2),
    GGMLQuantizationType.BF16: (1, 2),
    GGMLQuantizationType.Q8_0: (32, 34),
    GGMLQuantizationType.Q4_K: (256, 144),
    GGMLQuantizationType.Q5_K: (256, 176),
    GGMLQuantizationType.Q6_K: (256, 210),
    GGMLQuantizationType.IQ4_XS: (256, 136),
}
NBLOCKS = 3


def main(path):
    rng = np.random.default_rng(1234)
    out = []
    for qtype, (be, bs) in BLOCK.items():
        raw = rng.integers(0, 256, size=NBLOCKS * bs, dtype=np.uint8)
        if qtype == GGMLQuantizationType.BF16:
            raw = (rng.standard_normal(NBLOCKS * bs // 2).astype(np.float32).view(np.uint16) >> 8).astype(np.uint8)
            raw = raw.repeat(2)  # her bf16 iki bayt: üst bayt tekrarı ile basit desen
        # Yarım duyarlık ölçek alanlarını sonlu değerlerle doldur (NaN/Inf kaçın).
        HALF_OFFSETS = {
            GGMLQuantizationType.Q8_0: [0],
            GGMLQuantizationType.Q4_K: [0, 2],
            GGMLQuantizationType.Q5_K: [0, 2],
            GGMLQuantizationType.Q6_K: [bs - 2],
            GGMLQuantizationType.IQ4_XS: [0],
        }
        for blk in range(NBLOCKS):
            for off in HALF_OFFSETS.get(qtype, []):
                struct.pack_into("<e", raw, blk * bs + off, 0.01)
        # Bazı alanları gerçekçi aralığa çek: F16/BF16 ölçek alanları taşmasın diye ham bırakıldı;
        # doğrulama herhangi bir bit deseniyle aynen çalışır.
        data = raw.astype(np.uint8)
        ref = dequantize(data, qtype).astype(np.float32)
        out.append(struct.pack("<II", int(qtype), ref.size))
        out.append(data.tobytes())
        out.append(ref.tobytes())
        print(f"{qtype.name}: {NBLOCKS} blok, {ref.size} eleman, ilk değer {ref[0]:.5f}")
    with open(path, "wb") as f:
        f.write(b"".join(out))
    print("yazıldı:", path)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "build/ref_quants.bin")
