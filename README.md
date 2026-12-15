# m5qwen

Apple M5 (32 GB) için **model-specific** bağımsız LLM çıkarım motoru.
Hedef model: SC117/Qwen4-35B-A3B-abliterated (UD-Q4_K_M GGUF).
Yalnız resmi Apple araç zinciri kullanılır (clang, Metal 4); llama.cpp/MLX/Splash
gibi bir arka uç yoktur (yalnızca referans/karşılaştırma amaçlı).

## Derleme

Gereksinimler: macOS (Metal 4 SDK), Xcode komut satırı araçları.

```sh
make metal   # kernels/*.metal -> build/m5qwen.metallib
make         # build/m5qwen
make test    # nicemleme birim testleri
```

## Komutlar

```sh
m5qwen bench    <model> <prefill> <decode> --gpu   # hız ölçümü
m5qwen run      <model> <prompt> [--gpu] [--pcache]
m5qwen spec     <model> <prompt> <max_token> --gpu  # MTP spekülatif decode
m5qwen benchlong <model> <cache> <hedef_konum> <decode> --gpu
m5qwen snaptest <model> <id,id,...> [--gpu]        # snapshot bit-aynılık testi
m5qwen batchtest <model> <id,...> --gpu            # toplu logit tutarlılığı
m5qwen gdntest  <model> <id,...> --gpu             # GDN snapshot geri yükleme
m5qwen pcache   <model> <cache> <id,...> --gpu     # disk prefix-cache
```

## Mimari (özet)

- `src/gguf.*`: GGUF okuyucu; `src/quant.*`: tüm tensor formatlarının CPU çözümü
- `src/qwen4.*`: model ileri geçişi (CPU referans + Metal GPU yolu), toplu prefill,
  QSA indexer, MTP, snapshot/disk prefix-cache
- `src/gpu_graph.mm`: Metal komut kodlayıcı; `kernels/*.metal`: çekirdekler
- Doğrulama: CPU referansı resmi HF uygulamasıyla birebir (minik modelde
  logits farkı ~1,4e-4); GPU yolu minik modelde CPU ile bit-aynı sınanır.

## Ölçüm metodolojisi

- Çekirdek değişiklikleri `M5Q_METALLIB` ile A/B yapılır (ikili aynı kalır; fark
  yalnız metallib'dedir). `tools/ab_pair.sh` ve `tools/ab_spec.sh` sırayı
  dönüşümlü çevirir, swap > 6 GB'da koşuyu durdurur.
- Her iddia en az iki bağımsız çiftte aynı yönü göstermelidir; gürültü
  aralığındaki kazançlar reddedilir ve değişiklik geri alınır.
- Ilk geçiş sayfa-doldurma maliyeti taşır: uzun koşularda ısınma atılır
  (`WARM=1`), kısa koşu karşılaştırmaları yanıltıcıdır.
- GPU komut tamponu hatası olan koşular geçersizdir (`benchlong` bunu
  `GEÇERSİZ` olarak işaretler); süre kaydedilmez.

## Son sonuçlar (2026-12-15)

- **Kısa/orta bağlam** (temiz koşul, 256 token): decode ~11,5-12,3 tok/s,
  sıcak prefill ~37,6-38,8 tok/s. Sistem yükü/swap altında decode 7-9 tok/s'ye
  düşer (ölçümler baskıya duyarlıdır).
- **Spec (MTP) derinlik-2**: [t, d1] tek batched doğrulama + token-başına
  GDN/PLE snapshot geri alma. Çıktı düz greedy ile birebir (96 token); iki
  bağımsız 256-token çiftinde derinlik-1'e göre +%18 ve +%12,5. Mutlak olarak
  yine düz decode'un altında (~10 vs 11,8 tok/s) → isteğe bağlı özellik.
  T=3 analizi kazançsız bulundu.
- **93k bağlam** (Metal wired limit 30000 MB açıkken, geçerli ilk ölçümler):
  indexer açık 0,5 tok/s, kapalı 0,15 tok/s. 32 GB RAM'de KV sayfa takası
  belirleyici; mlock denemesi daha kötü sonuç verdi ve geri alındı.
- **Korunan optimizasyonlar**: prefill SIMD (`matmul_rows_s`, MoE batched),
  HC füzyonları, matvec füzyonları, QSA paralel seçim.
- **Ölçümle reddedilenler**: rowdot shift+`uchar4`, q8_0 float4, GDN batched
  SIMD, norm/attn/PLE/router SIMD serisi, sıcak-uzman sabitleme (temiz A/B'de
  fark yok).
- **Doğrulama matrisi (hepsi yeşil)**: `make test`, `make test-metal`,
  `snaptest` (GPU bit-aynı), `pcache` 142/1,6447, `batchtest` 4/4,
  `gdntest` bit-aynı.

## Durum

Kısa/orta bağlamda motor sağlıklı ve doğrulanmış durumda; kalan büyük adaylar
donanım/bellek sınırlarına dayanıyor. Ayrıntılı deney kayıtları ve kuyruk yerel
`IMPLEMENTATION_PLAN.md` dosyasında tutulur (depoya dahil değildir).
