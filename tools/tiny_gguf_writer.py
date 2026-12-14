"""Minimal GGUF v3 yazıcı (yalnız testler için, saf Python).

Küçük sentetik modelleri m5qwen motoruna beslemek için kullanılır.
"""
from __future__ import annotations

import struct

# GGUF metadata türleri
UINT8, INT8, UINT16, INT16, UINT32, INT32 = 0, 1, 2, 3, 4, 5
FLOAT32, BOOL, STRING, ARRAY, UINT64, INT64, FLOAT64 = 6, 7, 8, 9, 10, 11, 12

# GGML tensor türleri (yalnız F32 gerekli)
GGML_F32 = 0


def _write_string(buf: bytearray, s: str) -> None:
    b = s.encode("utf-8")
    buf += struct.pack("<Q", len(b))
    buf += b


def _write_value(buf: bytearray, v) -> None:
    if isinstance(v, bool):
        buf += struct.pack("<I", BOOL)
        buf += struct.pack("<B", 1 if v else 0)
    elif isinstance(v, int):
        if -2**31 <= v < 2**31:
            buf += struct.pack("<I", UINT32)
            buf += struct.pack("<I", v & 0xFFFFFFFF)
        else:
            buf += struct.pack("<I", UINT64)
            buf += struct.pack("<Q", v & 0xFFFFFFFFFFFFFFFF)
    elif isinstance(v, float):
        buf += struct.pack("<I", FLOAT32)
        buf += struct.pack("<f", v)
    elif isinstance(v, str):
        buf += struct.pack("<I", STRING)
        _write_string(buf, v)
    elif isinstance(v, (list, tuple)):
        buf += struct.pack("<I", ARRAY)
        if len(v) == 0:
            buf += struct.pack("<I", UINT32)
            buf += struct.pack("<Q", 0)
            return
        first = v[0]
        if isinstance(first, bool):
            etype, fmt = BOOL, "<B"
        elif isinstance(first, int):
            # int64 gerekiyorsa INT64 yaz
            if any(x > 2**32 - 1 or x < -(2**31) for x in v):
                etype, fmt = UINT64, "<Q"
            else:
                etype, fmt = UINT32, "<I"
        elif isinstance(first, float):
            etype, fmt = FLOAT32, "<f"
        elif isinstance(first, str):
            etype, fmt = STRING, None
        else:
            raise TypeError(f"desteklenmeyen dizi elemanı: {type(first)}")
        buf += struct.pack("<I", etype)
        buf += struct.pack("<Q", len(v))
        for x in v:
            if etype == STRING:
                _write_string(buf, x)
            elif etype == BOOL:
                buf += struct.pack("<B", 1 if x else 0)
            else:
                buf += struct.pack(fmt, x)


def write_gguf(path: str, metadata: dict, tensors: dict[str, list], shapes: dict[str, tuple]) -> None:
    """tensors: ad -> düz float listesi; shapes: ad -> boyutlar (ne0 önce)."""
    names = list(tensors.keys())
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)
    buf += struct.pack("<Q", len(names))
    buf += struct.pack("<Q", len(metadata))
    for k, v in metadata.items():
        _write_string(buf, k)
        _write_value(buf, v)

    import numpy as np

    offset = 0
    offsets = {}
    for n in names:
        arr = np.asarray(tensors[n], dtype=np.float32)
        offsets[n] = offset
        offset += arr.nbytes
        offset = (offset + 31) // 32 * 32

    for n in names:
        _write_string(buf, n)
        dims = shapes[n]
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<I", GGML_F32)
        buf += struct.pack("<Q", offsets[n])

    # veri bölümüne hizala
    align = 32
    while len(buf) % align != 0:
        buf += b"\x00"

    for n in names:
        arr = np.asarray(tensors[n], dtype=np.float32).tobytes()
        buf += arr
        while len(buf) % align != 0:
            buf += b"\x00"

    with open(path, "wb") as f:
        f.write(buf)
