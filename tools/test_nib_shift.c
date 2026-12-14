// rowdot_q4k/q5k nibble seçimi: eski ternary vs yeni shift (+uchar4 yükü)
// aritmetik eşdeğerliğini tüm bayt değerleri ve iki nibble için doğrular.
// Metal gerektirmez; CPU'da çalışır.
#include <stdio.h>
#include <stdint.h>
#include <string.h>

typedef unsigned char uchar;
typedef struct { uchar x, y, z, w; } uchar4;

static int fails = 0;

static void check(const char* name, int a, int b) {
  if (a != b) { fails++; printf("FARK %s: %d != %d\n", name, a, b); }
}

int main(void) {
  // 1) Tüm bayt değerleri x her nibble: eski ternary == yeni shift
  for (int v = 0; v < 256; v++) {
    uchar q = (uchar)v;
    for (int nib = 0; nib < 2; nib++) {
      int old = nib ? (q >> 4) : (q & 0xF);
      int nu  = (q >> (nib * 4)) & 0xF;
      check("nibble", old, nu);
    }
  }
  // 2) uchar4 vektör yükü, tek tek bayt erişimiyle aynı
  uchar buf[64];
  for (int i = 0; i < 64; i++) buf[i] = (uchar)((i * 37 + 11) & 0xFF);
  for (int l = 0; l < 64; l += 4) {
    uchar4 qb; memcpy(&qb, buf + l, 4);  // *(const device uchar4*) eşdeğeri
    check("uchar4.x", qb.x, buf[l + 0]);
    check("uchar4.y", qb.y, buf[l + 1]);
    check("uchar4.z", qb.z, buf[l + 2]);
    check("uchar4.w", qb.w, buf[l + 3]);
  }
  // 3) q5k: nibble + qh biti birleşimi eski/yeni aynı (tüm ql/qh baytları,
  //    tüm s (qh bit kaydırması) değerleri)
  for (int ql = 0; ql < 256; ql++) {
    for (int qh = 0; qh < 256; qh++) {
      for (int nib = 0; nib < 2; nib++) {
        for (int shift = 0; shift < 8; shift++) {
          int old = (nib ? (ql >> 4) : (ql & 0xF)) + (((qh >> shift) & 1) * 16);
          int nu  = ((ql >> (nib * 4)) & 0xF) + (((qh >> shift) & 1) * 16);
          check("q5k", old, nu);
        }
      }
    }
  }
  if (fails == 0) printf("nibble shift testi: TAM ESDEĞER (0 fark)\n");
  else printf("nibble shift testi: %d FARK\n", fails);
  return fails ? 1 : 0;
}
