// GGML nicem blok yapıları ve biçim başına satır nokta çarpımı (ortak).
// Metal çekirdekleri tarafından include edilir.
#pragma once
#include <metal_stdlib>
using namespace metal;

// ---- GGML blok yapıları ----
struct block_q4_K {
  half d;
  half dmin;
  uchar scales[12];
  uchar qs[128];
};
struct block_q5_K {
  half d;
  half dmin;
  uchar scales[12];
  uchar qh[32];
  uchar qs[128];
};
struct block_q6_K {
  uchar ql[128];
  uchar qh[64];
  char scales[16];
  half d;
};
struct block_q8_0 {
  half d;
  char qs[32];
};
struct block_iq4_xs {
  half d;
  ushort scales_h;
  uchar scales_l[4];
  uchar qs[128];
};
struct block_iq4_nl {
  half d;
  uchar qs[16];
};

constant const char kvalues_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// ---- ortak yardımcılar ----
static inline void get_scale_min_k4(uint j, const device uchar* q, thread uchar* d, thread uchar* m) {
  if (j < 4) {
    *d = q[j] & 63;
    *m = q[j + 4] & 63;
  } else {
    *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

// Threadgroup içi toplam indirgemesi; shared en az tgsize elemanlı olmalı.
static inline float tg_reduce(threadgroup float* shared, float acc, uint tid, uint tgsize) {
  shared[tid] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tgsize / 2; s > 0; s >>= 1) {
    if (tid < s) shared[tid] += shared[tid + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  return shared[0];
}


static float rowdot_f32(const device float* row, const device float* x, uint n, uint tid, uint tgsize) {
  float acc = 0;
  const uint nv = n / 4;
  for (uint i = tid; i < nv; i += tgsize) {
    acc += dot(*(const device float4*)(row + i * 4), *(const device float4*)(x + i * 4));
  }
  return acc;
}

static float rowdot_f16(const device half* row, const device float* x, uint n, uint tid, uint tgsize) {
  float acc = 0;
  for (uint i = tid; i < n; i += tgsize) acc += float(row[i]) * x[i];
  return acc;
}

static float rowdot_bf16(const device ushort* row, const device float* x, uint n, uint tid, uint tgsize) {
  float acc = 0;
  for (uint i = tid; i < n; i += tgsize) acc += as_type<float>(uint(row[i]) << 16) * x[i];
  return acc;
}

static float rowdot_q8_0(const device block_q8_0* row, const device float* x, uint nblocks, uint tid, uint tgsize) {
  float acc = 0;
  for (uint b = tid; b < nblocks; b += tgsize) {
    const float d = float(row[b].d);
    const device float* xb = x + b * 32;
    float s = 0;
    for (int i = 0; i < 32; i++) s += float(row[b].qs[i]) * xb[i];
    acc += d * s;
  }
  return acc;
}

static float rowdot_q4k(const device block_q4_K* row, const device float* x, uint nblocks, uint tid, uint tgsize) {
  float acc = 0;
  for (uint st = tid; st < nblocks * 8; st += tgsize) {
    const uint b = st / 8, s = st % 8, c = s / 2, nib = s & 1;
    const device block_q4_K* blk = row + b;
    uchar sc, m;
    get_scale_min_k4(c * 2 + nib, blk->scales, &sc, &m);
    const float d = float(blk->d) * float(sc);
    const float mn = float(blk->dmin) * float(m);
    const device uchar* q = blk->qs + c * 32;
    const device float* xb = x + b * 256 + s * 32;
    const uint nshift = nib * 4u;
    for (uint l = 0; l < 32; l += 4) {
      const float4 xv = *(const device float4*)(xb + l);
      const uchar4 qb = *(const device uchar4*)(q + l);
      float4 qv;
      qv.x = float((qb.x >> nshift) & 0xF);
      qv.y = float((qb.y >> nshift) & 0xF);
      qv.z = float((qb.z >> nshift) & 0xF);
      qv.w = float((qb.w >> nshift) & 0xF);
      acc += dot(d * qv - mn, xv);
    }
  }
  return acc;
}

static float rowdot_q5k(const device block_q5_K* row, const device float* x, uint nblocks, uint tid, uint tgsize) {
  float acc = 0;
  for (uint st = tid; st < nblocks * 8; st += tgsize) {
    const uint b = st / 8, s = st % 8, c = s / 2, nib = s & 1;
    const device block_q5_K* blk = row + b;
    uchar sc, m;
    get_scale_min_k4(c * 2 + nib, blk->scales, &sc, &m);
    const float d = float(blk->d) * float(sc);
    const float mn = float(blk->dmin) * float(m);
    const device uchar* ql = blk->qs + c * 32;
    const device uchar* qh = blk->qh;
    const uint shift = s;  // 32'lik parça indeksi: qh biti
    const device float* xb = x + b * 256 + s * 32;
    const uint nshift = nib * 4u;
    for (uint l = 0; l < 32; l += 4) {
      const float4 xv = *(const device float4*)(xb + l);
      const uchar4 qb = *(const device uchar4*)(ql + l);
      float4 qv;
      qv.x = float(((qb.x >> nshift) & 0xF) + (((qh[l + 0] >> shift) & 1) * 16));
      qv.y = float(((qb.y >> nshift) & 0xF) + (((qh[l + 1] >> shift) & 1) * 16));
      qv.z = float(((qb.z >> nshift) & 0xF) + (((qh[l + 2] >> shift) & 1) * 16));
      qv.w = float(((qb.w >> nshift) & 0xF) + (((qh[l + 3] >> shift) & 1) * 16));
      acc += dot(d * qv - mn, xv);
    }
  }
  return acc;
}

static float rowdot_q6k(const device block_q6_K* row, const device float* x, uint nblocks, uint tid, uint tgsize) {
  float acc = 0;
  for (uint st = tid; st < nblocks * 8; st += tgsize) {
    const uint b = st / 8, s = st % 8;
    const device block_q6_K* blk = row + b;
    const float d = float(blk->d);
    const uint n128 = s / 4, l32 = s % 4;
    const device uchar* ql = blk->ql + n128 * 64;
    const device uchar* qh = blk->qh + n128 * 32;
    const device float* xb = x + b * 256 + s * 32;
    const uint ll = (l32 % 2) * 32;
    const uint sh = l32 * 2;
    const bool hi = l32 >= 2;
    for (uint l = 0; l < 32; l += 4) {
      const float4 xv = *(const device float4*)(xb + l);
      float4 qv;
      qv.x = float(int((hi ? (ql[ll + l + 0] >> 4) : (ql[ll + l + 0] & 0xF)) | (((qh[l + 0] >> sh) & 3) << 4)) - 32);
      qv.y = float(int((hi ? (ql[ll + l + 1] >> 4) : (ql[ll + l + 1] & 0xF)) | (((qh[l + 1] >> sh) & 3) << 4)) - 32);
      qv.z = float(int((hi ? (ql[ll + l + 2] >> 4) : (ql[ll + l + 2] & 0xF)) | (((qh[l + 2] >> sh) & 3) << 4)) - 32);
      qv.w = float(int((hi ? (ql[ll + l + 3] >> 4) : (ql[ll + l + 3] & 0xF)) | (((qh[l + 3] >> sh) & 3) << 4)) - 32);
      const int is = int(n128 * 8 + l32 * 2 + l / 16);
      acc += dot(d * float(blk->scales[is]) * qv, xv);
    }
  }
  return acc;
}

static float rowdot_iq4xs(const device block_iq4_xs* row, const device float* x, uint nblocks, uint tid, uint tgsize) {
  float acc = 0;
  for (uint st = tid; st < nblocks * 8; st += tgsize) {
    const uint b = st / 8, ib = st % 8;
    const device block_iq4_xs* blk = row + b;
    const int ls = int(((blk->scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((blk->scales_h >> (2 * ib)) & 3) << 4));
    const float dl = float(blk->d) * float(ls - 32);
    const device uchar* q = blk->qs + ib * 16;
    const device float* xb = x + b * 256 + ib * 32;
    float sum = 0;
    for (int j = 0; j < 16; j++) {
      sum += float(kvalues_iq4nl[q[j] & 0xF]) * xb[j];
      sum += float(kvalues_iq4nl[q[j] >> 4]) * xb[j + 16];
    }
    acc += dl * sum;
  }
  return acc;
}

static float rowdot_iq4nl(const device block_iq4_nl* row, const device float* x, uint nblocks, uint tid, uint tgsize) {
  float acc = 0;
  for (uint b = tid; b < nblocks; b += tgsize) {
    const device uchar* q = row[b].qs;
    const device float* xb = x + b * 32;
    float s = 0;
    for (int j = 0; j < 16; j++) {
      s += float(kvalues_iq4nl[q[j] & 0xF]) * xb[j];
      s += float(kvalues_iq4nl[q[j] >> 4]) * xb[j + 16];
    }
    acc += float(row[b].d) * s;
  }
  return acc;
}

