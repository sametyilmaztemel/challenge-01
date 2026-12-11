# Ölçümler

Her ölçüm ortamıyla birlikte verilir; ortamlar birbirine eşdeğer **değildir**. Hiçbir satır T3 Gemstone O1
üzerinde ölçülmemiştir (O1 = BLOCKED, `docs/BLOCKERS.md` B1/B2).

Model: repodaki güncel model `tmn-w-375hz-dcyf-sev-v2` (ONNX SHA256 `3f25a9a156d0f52f…`, `model/manifest.json`);
sınıflandırma yolu ilk final model `tmn-w-375hz-dcyf-v1` (ONNX SHA256 `a286798f8013c775…`) ile bit düzeyinde
aynıdır. Aşağıda her satırın hangi sürümle ölçüldüğü yazılıdır. `manifest.extra.git_sha`
ve `arm64_calistir_ozet.json` → `olcum_commit`/`commit` alanları boştur ("unknown"/null); sonuçlar modele
yalnızca `onnx_sha256` ile bağlıdır. `*_meta.json` dosyalarındaki ortam açıklaması (`olcum_ortami`) sonradan
eklenmiştir.

## Doğruluk (test-seti/, 480 pencere; dondurulmuş model, iki backend)

| Ortam | Backend | Macro F1 | Gerçek veri macro F1 | Kaynak |
|---|---|---|---|---|
| ARM64 Neoverse-N1 sunucu, ubuntu:22.04 konteyner, Python 3.10.12, numpy 1.21.5, onnxruntime 1.15.1, resmî `olcum/calistir.py`, internetsiz | CPU FP32 | 0,9500 | 0,9249 | `benchmarks/final_test_2026-12-09/arm64_cpu_calistir_sonuc.json` |
| x86-64 sunucu, ubuntu:22.04 konteyner, TI onnxruntime_tidl 1.15 + tidl_tools 11_00_06_00 | TIDL INT8 **emülasyonu** | 0,9499 | 0,9249 | `benchmarks/final_test_2026-12-09/x86_tidl_emulasyon_sonuc.json` |
| ARM64 sunucu konteyneri, resmî `olcum/calistir.py`, internetsiz (**v2**) | CPU FP32 | 0,9500 (0,949951) | 0,9249 | `benchmarks/final_test_2026-12-10_v2/arm64_cpu_calistir_sonuc.json` |
| x86 TIDL emülasyonu (**v2**) | TIDL INT8 **emülasyonu** | 0,9499 (0,949904) | 0,9249 | `benchmarks/final_test_2026-12-10_v2/x86_tidl_emulasyon_sonuc.json` |
| T3 Gemstone O1 (referans ortam) | TIDL (C7x/MMA) | **kartta ölçülecek** | — | — |

INT8 ↔ FP32: macro F1 farkı ≈0,00005 (0,005 yüzde puanı; hedef ≤ 2 puan); pencere bazında argmax uyumu 0,983
(v1 ve v2'de aynı).

### Hasar şiddeti (v2; `test-seti/` içindeki 320 gerçek örnek, ADR-0008)

| Ortam | Backend | Şiddet macro F1 | Şiddet doğruluğu | Kaynak |
|---|---|---|---|---|
| ARM64 sunucu konteyneri, resmî `calistir.py` | CPU FP32 | 0,802 | 0,834 | `benchmarks/final_test_2026-12-10_v2/arm64_cpu_calistir_sonuc.json` → `ek_metrikler.siddet_*` |
| x86 TIDL emülasyonu | TIDL INT8 emülasyonu | 0,789 | 0,825 | `benchmarks/final_test_2026-12-10_v2/x86_tidl_emulasyon_sonuc.json` |
| T3 Gemstone O1 | TIDL (C7x/MMA) | kartta ölçülecek | — | — |

Şiddette INT8 kaybı 1,3 puandır (sınıflandırmada ≈0,005 puan).

## Gecikme ve kaynak kullanımı (yalnızca model çıkarımı, batch 1, 1 iş parçacığı)

Isınma turları (değerlendirmede 10, `benchmark` komutunda 50) ölçüme katılmaz. `time.perf_counter_ns()` ile
ölçülür; önişleme dahil değildir.

| Ortam | Ölçüm | Ort. (ms) | Medyan | p95 | p99 | Tepe RSS (MB) |
|---|---|---|---|---|---|---|
| Apple M2, macOS, onnxruntime 1.19.2 CPU (`tiny_aero benchmark`, 3000 tur, **v2**; `benchmarks/dogrulama_2026-12-09/gelistirme_makinesi_gecikme.json`) | geliştirme | 0,036 | 0,036 | 0,041 | 0,052 | 54,6 |
| ARM64 sunucu konteyneri, `calistir.py` (480 test penceresi, v1) | resmî betik | 0,092 | 0,085 | 0,111 | 0,187 | 47,3 |
| ARM64 sunucu konteyneri, `calistir.py` (480 test penceresi, **v2**, üç çıkış tek çıkarımda) | resmî betik | 0,103 | 0,097 | 0,124 | 0,145 | 47,4 |
| ARM64 sunucu konteyneri, 20 dk sentetik akış ×3 mod (**v1** model; 450.000 örnek, 14.059 pencere; `benchmarks/dogrulama_2026-12-09/uzun_sureli_akis_arm64.json`) | uzun süreli | 0,126–0,127 | — | 0,145–0,147 | 0,162–0,171 | 45,4 |
| x86 TIDL emülasyonu (480 pencere, v1) | emülasyon | 2,40 | 2,30 | 3,15 | 3,42 | 63,5 |
| x86 TIDL emülasyonu (480 pencere, **v2**) | emülasyon | 2,31 | 2,24 | 2,81 | 3,29 | 63,7 |
| **O1 TIDL** | hedef ≤ 10 ms | kartta ölçülecek | | | | |

x86 emülasyon süreleri C7x hızını göstermez. Uzun süreli testte kuyruk taşması, sıra dışı örnek ya da pencere
sıfırlaması görülmedi (`queue_overflow=0`, `dropped_out_of_order=0`, `window_resets=0`).

## Model boyutu

| Öğe | Değer |
|---|---|
| Öğrenilebilir parametre | v1: 21.219 (hedef ≤ 100K; BN katlandıktan sonra ONNX'te 21.051). **v2: ONNX'te 24.254** (gövde + sınıflandırma başlığı v1 ile aynı + şiddet başlığı) |
| MAC / pencere | v1: 940.320; **v2: 943.488** |
| ONNX FP32 dosyası | v1: 86.462 bayt; **v2: 99.994 bayt** |
| TIDL artefaktları (`subgraph_0_tidl_net.bin` + `subgraph_0_tidl_io_1.bin`) | v1: 1.327.532 + 189.208 bayt; **v2: 1.349.708 + 189.208 bayt** |
| TIDL bölümleme | v1: 1 alt-graf, 11/11 düğüm; **v2: 1 alt-graf, 14/14 düğüm** C7x'te (derleyici raporu, x86) |

## Mühendislik hedefleri ↔ ölçülen

| Hedef | Ölçülen | Durum |
|---|---|---|
| Macro F1 ≥ 0,90 | 0,950 (test, O1 dışı) | karşılandı |
| INT8 kaybı ≤ 2 puan | ≈0,005 yüzde puanı (emülasyon) | karşılandı (kartta doğrulanacak) |
| O1 gecikmesi ≤ 10 ms | — | BLOCKED |
| Parametre ≤ 100K | 24.254 (v2, ONNX) | karşılandı |
| RSS ≤ 256 MB | 45–63,7 MB (O1 dışı) | karşılandı (kartta doğrulanacak) |
| %100 çevrimdışı | resmî betik internetsiz (`unshare --net`) çalıştı | karşılandı (O1 dışı) |
