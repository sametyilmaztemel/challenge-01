# Model kartı: TinyMotionNet-W (`tmn-w-375hz-dcyf-sev-v2`)

| Alan | Değer |
|---|---|
| Sürüm | `tmn-w-375hz-dcyf-sev-v2`: gövde + sınıflandırma başlığı `tmn-w-375hz-dcyf-v1` (deney E08yfw, tohum 2) ile aynı; üstüne dondurulmuş gövdeyle eğitilmiş hasar şiddeti başlığı (mlp32, tohum 3; ADR-0008) |
| ONNX SHA256 | `3f25a9a156d0f52fd25bf34c7dd8467654e366f3574544c1d92228cee5031853` (v1: `a286798f8013c7754d1cd61c8d2c1b0bdd8a5cbdeddaf5e509f59ae4e1089d00`) |
| Görev | 6 eksenli IMU penceresi (375 Hz × 128 örnek) → `normal` / `abnormal_vibration` / `impact_or_shock`; ek olarak hasar şiddeti `yok` / `hafif` / `agir` |
| Mimari | Conv(1×7,24)–MaxPool–Conv(1×5,48)–MaxPool–Conv(1×3,96)–GAP → Gemm(3) (sınıflandırma) ve Gemm(96→32)–ReLU–Gemm(32→3) (şiddet), ReLU; BN katlanmış |
| Çıkışlar | `logits` [1,3], `severity_logits` [1,3], `embedding` [1,96] (GAP çıkışı); tek çıkarım. `logits` v1 ile bit düzeyinde aynı (5.828 doğrulama penceresinde maks. fark 0,0) |
| Boyut | ONNX'te 24.254 parametre (gövde + sınıflandırma: eğitimde 21.219, BN katlandıktan sonra 21.051), 943.488 MAC, ONNX 98 KB (99.994 bayt) |
| Önişleme | İvmede pencere içi ortalama (yerçekimi/eğim) çıkarımı, ardından eğitim kümesinden sabit kanal bazlı normalizasyon. Pencere bazlı genlik normalizasyonu **yoktur**. |
| Çıkış sonrası | Softmax. En yüksek olasılık < 0,5936 ise UNKNOWN (eşik: doğru sınıflanmış doğrulama pencerelerinin 2. yüzdeliği). Kural tabanlı boşta kapısı: ivme AC RMS < 0,0604 m/s² **ve** jiro AC RMS < 0,0205 rad/s → "idle" (eğitimdeki çalışma enerjisinin alt sınırının yarısı). |
| Şiddet son işleme | Softmax; çalışma zamanında 3 s zaman sabitli üstel ortalama (geçerli, boşta olmayan pencereler); yalnızca sınıflandırıcı `abnormal_vibration` derken raporlanır ve `hafif`/`agir` arasından seçilir |
| Hızlandırıcı | TIDL 11_00_06_00 (`c7x_firmware_version` 11_00_00_00) INT8, 64 kalibrasyon karesi, 1 alt-graf, 14/14 düğüm C7x'te (x86 derleyici raporu; gerçek O1'de TIDL günlüğüyle doğrulandı: "Offloaded Nodes - 14, Total Nodes - 14") |
| O1 performansı (gerçek kart, 2026-12-11) | Resmî `calistir.py` TIDL ile çıkarım ort. / p95 1,47 / 1,54 ms, tepe RSS 60,6 MB; model tek başına TIDL 1,37 ms, CPU (Cortex-A53) 1,06 ms. Bu küçük modelde TIDL CPU'dan hızlı değildir (`benchmarks/o1_2026-12-11/`) |

## Kullanım amacı
Pasif durum izleme ve olay kaydı. **Uçuş kontrolü, otonom müdahale ya da güvenlik açısından kritik karar için
kullanılamaz.**

## Eğitim ve değerlendirme verisi
UAV-FD (CC BY 4.0): gerçek altı rotorlu İHA, kırık pervane kanadı arızaları. Uçuş bazlı ayrım
([DATASET_CARD.md](DATASET_CARD.md)). Darbe sınıfı yarı sentetiktir (gerçek pencere + modellenmiş şok).

## Başarım
- Doğrulama (3 tohum ort.): temiz 0,919; ters montaj 0,914; düzlem içi döndürme + ters 0,915; tam 3B rastgele 0,743.
- Test (dondurulmuş model): macro F1 0,950 (ARM64 CPU FP32) / 0,9499 (x86 TIDL INT8 emülasyonu); gerçek veri macro F1 0,925.
  v2 ile yeniden koşuda aynı (0,949951 / 0,949904). **Gerçek O1'de (resmî betik, TIDL, `tidl_aktif=1`):** `basarili`,
  macro F1 0,9499, gerçek veri macro F1 0,9249, aynı kartta TIDL ↔ CPU karar uyumu 0,983
  (`benchmarks/o1_2026-12-11/resmi_calistir/ozet.json`).
- **Genelleme aralığı (test dışı, ADR-0020):** test bölmesinde tek bir görülmemiş motor var. Bir-motor-dışarıda
  çapraz doğrulamada (tek tohum) gerçek veri F1'i resmî tanımla ortanca 0,5624 (0,3742–0,7440), 2 sınıf görünümüyle
  ortanca 0,7399 (0,4807–0,8437). Test değeri 0,9249 aralığın üstünde; **0,925 beklenen genellemeyi iyimser
  gösterir** (`benchmarks/dogrulama_2026-12-12/lomo_cv.json`).
- **Hasar şiddeti:** doğrulama macro F1 0,818 (seçilen tohum; 3 tohum ort. 0,813 ± 0,004; bant enerjisi + lojistik
  regresyon referansı 0,583). Görülmemiş M4 motorunda tek seferlik test 0,801 (n=682; sınıf F1 yok 0,938, hafif
  0,695, ağır 0,770). `test-seti/` gerçek örnekleri (320): 0,802 FP32 / 0,789 TIDL INT8 emülasyonu. INT8
  emülasyonunda `severity_logits` argmax uyumu 0,915 (258 doğrulama penceresi; `logits` 0,992); gerçek O1'de TIDL ile
  0,789. Şiddet uçuş koşullarıyla karışabilir (motor başına birer %5 / %10 uçuşu): negatif kontrolde üç sağlam uçuş
  gömmeden dengeli doğruluk 0,7219 ile ayrılıyor (şans 0,333) ve şiddet başlığının LOMO ortancası 0,5724
  (ADR-0020 (e), `benchmarks/dogrulama_2026-12-12/siddet_kontrolleri.json`). Şiddet iddiası tutucu okunmalıdır.
- Masa vekilleri (sentetik, doğrulama): durağan kart 400/400 `abnormal_vibration` (NORMAL kararı kural tabanlı boşta
  kapısından gelir, `idle`); 30 Hz / 2 m/s² sinüs %100 `impact_or_shock`. Fan demosunda beklenen sınıf garanti
  değildir; planlanan önlem kart üstü ince ayardır ([LIMITATIONS.md](LIMITATIONS.md)).
  Ayrıntı: [BENCHMARKS.md](BENCHMARKS.md), [EXPERIMENTS.md](EXPERIMENTS.md).
- **Olay düzeyi (test uçuşları, tek çalıştırma; ADR-0015/0016):** varsayılan (6, 3) ayarla sağlam uçuşlarda 117,2 s'de
  3 yanlış alarm bölümü (tam Poisson %95 GA 0,62–8,77), başlangıç tespiti 4/4; hafif hasarda 4,7–4,9 s. Oylamalı
  alarm (ADR-0017) seçim verisinde fayda göstermedi, test koşulmadı. Katlar dışında (LOMO modelleri, ADR-0020 (c))
  aynı kural 3,44 dk sağlam akışta 29 yanlış alarm bölümü verdi; kural seçim verisine iyimser ayarlıdır.
- **Dış doğrulama (DronePropA, sıfır atış; ADR-0018, ADR-0019):** filtresiz 1 kHz zincirle pencere AUROC 0,475 / 0,481;
  sensör zinciri eşlenmiş tekrarda da 0,449 (SP2 IMU 1), tüm varyantlarda ≤ 0,60, yani şans düzeyi. **Başka bir
  platformda doğrudan geçersizdir** (`benchmarks/dis_dogrulama_dronepropa.json`, `dis_dogrulama_dronepropa_v2.json`).

## Sınırlamalar ve etik
[LIMITATIONS.md](LIMITATIONS.md). Kişisel veri içermez; konum (GPS) alanları kullanılmadı. Model, eğitildiği
platform türünden (multirotor, ArduPilot IMU zinciri) farklı makinelerde yeniden doğrulanmadan
kullanılmamalıdır.
