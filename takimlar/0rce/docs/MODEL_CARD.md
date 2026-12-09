# Model kartı: TinyMotionNet-W (`tmn-w-375hz-dcyf-v1`)

| Alan | Değer |
|---|---|
| Sürüm | `tmn-w-375hz-dcyf-v1` (deney E08yfw, tohum 2) |
| ONNX SHA256 | `a286798f8013c7754d1cd61c8d2c1b0bdd8a5cbdeddaf5e509f59ae4e1089d00` |
| Görev | 6 eksenli IMU penceresi (375 Hz × 128 örnek) → `normal` / `abnormal_vibration` / `impact_or_shock` |
| Mimari | Conv(1×7,24)–MaxPool–Conv(1×5,48)–MaxPool–Conv(1×3,96)–GAP–Gemm(3), ReLU; BN katlanmış |
| Boyut | 21.219 öğrenilebilir parametre (BN katlandıktan sonra ONNX'te 21.051), 0,94 M MAC, ONNX 86 KB |
| Önişleme | İvmede pencere içi ortalama (yerçekimi/eğim) çıkarımı, ardından eğitim kümesinden sabit kanal bazlı normalizasyon. Pencere bazlı genlik normalizasyonu **yoktur**. |
| Çıkış sonrası | Softmax. En yüksek olasılık < 0,5936 ise UNKNOWN (eşik: doğru sınıflanmış doğrulama pencerelerinin 2. yüzdeliği). Kural tabanlı boşta kapısı: ivme AC RMS < 0,0604 m/s² **ve** jiro AC RMS < 0,0205 rad/s → "idle" (eğitimdeki çalışma enerjisinin alt sınırının yarısı). |
| Hızlandırıcı | TIDL 11_00_06_00 (`c7x_firmware_version` 11_00_00_00) INT8, 64 kalibrasyon karesi, 1 alt-graf, 11/11 düğüm C7x'te (x86 derleyici raporu; kartta doğrulanmadı) |

## Kullanım amacı
Pasif durum izleme ve olay kaydı. **Uçuş kontrolü, otonom müdahale ya da güvenlik açısından kritik karar için
kullanılamaz.**

## Eğitim ve değerlendirme verisi
UAV-FD (CC BY 4.0): gerçek altı rotorlu İHA, kırık pervane kanadı arızaları. Uçuş bazlı ayrım
([DATASET_CARD.md](DATASET_CARD.md)). Darbe sınıfı yarı sentetiktir (gerçek pencere + modellenmiş şok).

## Başarım
- Doğrulama (3 tohum ort.): temiz 0,919; ters montaj 0,914; düzlem içi döndürme + ters 0,915; tam 3B rastgele 0,743.
- Test (dondurulmuş model, O1 dışı): macro F1 0,950 (FP32) / 0,9499 (TIDL INT8 emülasyonu); gerçek veri macro F1 0,925.
- Masa vekilleri (sentetik, doğrulama): durağan kart 400/400 `abnormal_vibration` (NORMAL kararı kural tabanlı boşta
  kapısından gelir, `idle`); 30 Hz / 2 m/s² sinüs %100 `impact_or_shock`. Fan demosunda beklenen sınıf garanti
  değildir; planlanan önlem kart üstü ince ayardır ([LIMITATIONS.md](LIMITATIONS.md)).
  Ayrıntı: [BENCHMARKS.md](BENCHMARKS.md), [EXPERIMENTS.md](EXPERIMENTS.md).

## Sınırlamalar ve etik
[LIMITATIONS.md](LIMITATIONS.md). Kişisel veri içermez; konum (GPS) alanları kullanılmadı. Model, eğitildiği
platform türünden (multirotor, ArduPilot IMU zinciri) farklı makinelerde yeniden doğrulanmadan
kullanılmamalıdır.
