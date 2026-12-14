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

## Durum

Geliştirme sürüyor. Ayrıntılı deney kayıtları ve kuyruk yerel `IMPLEMENTATION_PLAN.md`
dosyasında tutulur (depoya dahil değildir).
