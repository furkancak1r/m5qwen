<div align="center">

# m5qwen

**Apple silicon için model-specific, bağımsız LLM çıkarım motoru**

Hedef model: SC117/Qwen4-35B-A3B-abliterated · UD-Q4_K_M · Apple M5 (32 GB)

![platform](https://img.shields.io/badge/platform-macOS%20%7C%20Apple%20silicon-black)
![gpu](https://img.shields.io/badge/GPU-Metal%204-blue)
![lang](https://img.shields.io/badge/C%2B%2B-20-informational)
![backend](https://img.shields.io/badge/backend-ba%C4%9F%C4%B1ms%C4%B1z-success)

Yalnız resmi Apple araç zinciri kullanılır (clang, Metal 4).
llama.cpp/MLX/Splash gibi bir arka uç yoktur — yalnızca referans/karşılaştırma
amaçlı anılır.

</div>

---

## ⚡ Öne çıkanlar

- **Sıfırdan GGUF + Qwen4 mimarisi**: tüm tensor formatları için CPU çözücü ve
  Metal 4 GPU yolu (matvec ailesi, toplu prefill, QSA indexer, MTP).
- **Doğruluk önce**: CPU referansı resmi HF uygulamasıyla birebir
  (minik modelde logits farkı ~1,4e-4); GPU yolu minik modelde CPU ile bit-aynı.
- **Disk prefix-cache**: akışlı snapshot kayıt/geri yükleme (büyük konumlarda
  tam RAM kopyası yok).
- **MTP spekülatif decode**: derinlik-1 ve derinlik-2 (batched doğrulama +
  token-başına GDN/PLE snapshot geri alma).

## 📊 Ölçülen performans

| Koşul | Decode | Sıcak prefill |
|---|---|---|
| Kısa/orta bağlam, temiz (256 token) | **~11,5–12,3 tok/s** | **~37,6–38,8 tok/s** |
| Sistem yükü/swap altında | 7–9 tok/s | 26–31 tok/s |
| Spec derinlik-2 (isteğe bağlı) | ~4–5 tok/s | — |
| 93k bağlam · indexer açık | **0,5 tok/s** | — |
| 93k bağlam · indexer kapalı | 0,15 tok/s | — |

> Uzun bağlam ölçümleri Metal wired limit 30000 MB açıkken alınmış geçerli
> ilk sonuçlardır; 32 GB RAM'de KV sayfa takası belirleyicidir.

## 🛠 Derleme

Gereksinimler: macOS (Metal 4 SDK), Xcode komut satırı araçları.

```sh
make metal   # kernels/*.metal -> build/m5qwen.metallib
make         # build/m5qwen
make test    # nicemleme birim testleri
```

## 💻 Komutlar

| Komut | Açıklama |
|---|---|
| `m5qwen bench <model> <prefill> <decode> --gpu` | hız ölçümü |
| `m5qwen run <model> <prompt> [--gpu] [--pcache]` | üretim |
| `m5qwen spec <model> <prompt> <max_token> --gpu` | MTP spekülatif decode |
| `m5qwen benchlong <model> <cache> <hedef> <decode> --gpu` | uzun bağlam + prefix-cache |
| `m5qwen snaptest <model> <id,...> [--gpu]` | snapshot bit-aynılık testi |
| `m5qwen batchtest <model> <id,...> --gpu` | toplu logit tutarlılığı |
| `m5qwen gdntest <model> <id,...> --gpu` | GDN snapshot geri yükleme |
| `m5qwen pcache <model> <cache> <id,...> --gpu` | disk prefix-cache |

## 🏗 Mimari

| Yol | İçerik |
|---|---|
| `src/gguf.*` | GGUF okuyucu (parçalı dosyalar, metadata, tensor tablosu) |
| `src/quant.*` | tüm tensor formatlarının CPU çözümü |
| `src/qwen4.*` | ileri geçiş (CPU referans + Metal GPU), toplu prefill, QSA indexer, MTP, snapshot/prefix-cache |
| `src/gpu_graph.mm` | Metal komut kodlayıcı |
| `kernels/*.metal` | GPU çekirdekleri (matvec ailesi, MoE, dikkat, indexer) |

## 📏 Ölçüm metodolojisi

- Çekirdek değişiklikleri `M5Q_METALLIB` ile A/B yapılır (ikili aynı kalır; fark
  yalnız metallib'dedir). `tools/ab_pair.sh` ve `tools/ab_spec.sh` sırayı
  dönüşümlü çevirir, swap > 6 GB'da koşuyu durdurur.
- Her iddia en az iki bağımsız çiftte aynı yönü göstermelidir; gürültü
  aralığındaki kazançlar reddedilir ve değişiklik geri alınır.
- İlk geçiş sayfa-doldurma maliyeti taşır: uzun koşularda ısınma atılır
  (`WARM=1`), kısa koşu karşılaştırmaları yanıltıcıdır.
- GPU komut tamponu hatası olan koşular geçersizdir (`benchlong` bunu
  `GEÇERSİZ` olarak işaretler); süre kaydedilmez.

## ✅ Doğrulama matrisi (2026-12-15)

| Kontrol | Sonuç |
|---|---|
| `make test` (nicemleme) | geçti |
| `make test-metal` | geçti (0 başarısız) |
| `snaptest --gpu` | bit-aynı |
| `pcache` (900 token) | argmax 142 / logit 1,6447 |
| `batchtest --gpu` | 4/4 satır tutarlı |
| `gdntest --gpu` | bit-aynı |

## 🧰 Araçlar

| Araç | Amaç |
|---|---|
| `tools/ab_pair.sh` | metallib/ikili A/B (sıra dönüşümlü, swap bekçili) |
| `tools/ab_spec.sh` | spec A/B (çıktı metni karşılaştırmalı) |
| `tools/webgl_nib_bench.html` | in-app tarayıcıda Metal GPU ile nibble A/B |
| `tools/raise_wired_limit.sh` | Metal wired limit yükseltme (93k OOM çözümü, root) |
| `tools/test_nib_shift.c` | nibble shift dönüşümü CPU eşdeğerlik testi |

## ⚠️ Sınırlar

- Uzun bağlam bu donanımda (32 GB) KV sayfa takasıyla sınırlı; KV küçültme
  model kalitesi onayı gerektirir.
- Hız ölçümleri sistem yüküne duyarlıdır; temiz koşul bazları yukarıdadır.

## 📌 Durum

Kısa/orta bağlamda motor sağlıklı ve doğrulanmış durumda; kalan büyük adaylar
donanım/bellek sınırlarına dayanıyor. Ayrıntılı deney kayıtları ve kuyruk yerel
`IMPLEMENTATION_PLAN.md` dosyasında tutulur (depoya dahil değildir).
