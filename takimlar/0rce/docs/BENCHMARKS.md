# Ölçümler

Her ölçüm ortamıyla birlikte verilir; ortamlar birbirine eşdeğer **değildir**. **O1** yazan satırlar gerçek bir
T3 Gemstone O1 kartında (organizatörün uzaktan erişim laboratuvarı, 2026-12-11; Ubuntu 22.04.5, çekirdek
6.12.24-ti, `t3-gem-o1-edgeai` 11.0-3, ONNX Runtime 1.15.0) ölçüldü; kaynak
[`benchmarks/o1_2026-12-11/`](../benchmarks/o1_2026-12-11/README.md). Diğer satırlar O1 dışıdır.

Model: repodaki güncel model `tmn-w-375hz-dcyf-sev-v2` (ONNX SHA256 `3f25a9a156d0f52f…`, `model/manifest.json`);
sınıflandırma yolu ilk final model `tmn-w-375hz-dcyf-v1` (ONNX SHA256 `a286798f8013c775…`) ile bit düzeyinde
aynıdır. Aşağıda her satırın hangi sürümle ölçüldüğü yazılıdır. `manifest.extra.git_sha`
ve `arm64_calistir_ozet.json` → `olcum_commit`/`commit` alanları boştur ("unknown"/null); sonuçlar modele
yalnızca `onnx_sha256` ile bağlıdır. `*_meta.json` dosyalarındaki ortam açıklaması (`olcum_ortami`) sonradan
eklenmiştir.

## Doğruluk (test-seti/, 480 pencere; dondurulmuş model; O1 dışı ve gerçek O1)

| Ortam | Backend | Macro F1 | Gerçek veri macro F1 | Kaynak |
|---|---|---|---|---|
| ARM64 Neoverse-N1 sunucu, ubuntu:22.04 konteyner, Python 3.10.12, numpy 1.21.5, onnxruntime 1.15.1, resmî `olcum/calistir.py`, internetsiz | CPU FP32 | 0,9500 | 0,9249 | `benchmarks/final_test_2026-12-09/arm64_cpu_calistir_sonuc.json` |
| x86-64 sunucu, ubuntu:22.04 konteyner, TI onnxruntime_tidl 1.15 + tidl_tools 11_00_06_00 | TIDL INT8 **emülasyonu** | 0,9499 | 0,9249 | `benchmarks/final_test_2026-12-09/x86_tidl_emulasyon_sonuc.json` |
| ARM64 sunucu konteyneri, resmî `olcum/calistir.py`, internetsiz (**v2**) | CPU FP32 | 0,9500 (0,949951) | 0,9249 | `benchmarks/final_test_2026-12-10_v2/arm64_cpu_calistir_sonuc.json` |
| x86 TIDL emülasyonu (**v2**) | TIDL INT8 **emülasyonu** | 0,9499 (0,949904) | 0,9249 | `benchmarks/final_test_2026-12-10_v2/x86_tidl_emulasyon_sonuc.json` |
| **T3 Gemstone O1**, resmî `olcum/calistir.py`, internetsiz, `tidl_aktif=1` (**v2**) | TIDL INT8 (C7x/MMA, kartta 1 alt-graf 14/14 düğüm) | **0,9499 (0,949904)**, `basarili` | 0,9249 | `benchmarks/o1_2026-12-11/resmi_calistir/ozet.json` |

INT8 ↔ FP32: macro F1 farkı ≈0,00005 (0,005 yüzde puanı; hedef ≤ 2 puan); pencere bazında argmax uyumu 0,983
(v1 ve v2'de aynı; gerçek O1'de aynı kartta TIDL ↔ CPU uyumu da 0,9833). O1 koşusunda kurulum 3,51 s, çalıştırma
8,81 s (sınırlar 3600 / 1800 s). Resmî betik aynı oturumda düzeltilmiş `remote_session.sh` içinden ikinci kez
çalıştırıldı ve aynı sonucu verdi (`oturum_olcumleri_r2/calistir/ozet.json`). Resmî özet, ölçülen commit'i
`3e12c23` ve `commit_disi_degisiklik: true` olarak kaydeder; yani kartta takım klasöründe commit dışı bir değişiklik
vardı. Değişikliğin ne olduğu dosyada kayıtlı değildir; model SHA256 bağı runtime tarafından denetlenir.

**Genelleme aralığı (test dışı, ADR-0020):** bir-motor-dışarıda çapraz doğrulamada gerçek veri F1'i resmî tanımla
ortanca 0,5624 (0,3742–0,7440), 2 sınıf görünümüyle 0,7399 (0,4807–0,8437); test değeri 0,9249 bu aralığın üstünde
(`benchmarks/dogrulama_2026-12-12/lomo_cv.json`). Testteki pencere düzeyi bootstrap aralıkları (gerçek veri F1
0,9249 [0,8937–0,9529]) bağımlı pencereleri bağımsız saydığı için dardır
(`benchmarks/dogrulama_2026-12-12/guven_araliklari.json`).

### Hasar şiddeti (v2; `test-seti/` içindeki 320 gerçek örnek, ADR-0008)

| Ortam | Backend | Şiddet macro F1 | Şiddet doğruluğu | Kaynak |
|---|---|---|---|---|
| ARM64 sunucu konteyneri, resmî `calistir.py` | CPU FP32 | 0,802 | 0,834 | `benchmarks/final_test_2026-12-10_v2/arm64_cpu_calistir_sonuc.json` → `ek_metrikler.siddet_*` |
| x86 TIDL emülasyonu | TIDL INT8 emülasyonu | 0,789 | 0,825 | `benchmarks/final_test_2026-12-10_v2/x86_tidl_emulasyon_sonuc.json` |
| **T3 Gemstone O1**, resmî `calistir.py` | TIDL INT8 (C7x/MMA) | 0,789 | 0,825 | `benchmarks/o1_2026-12-11/resmi_calistir/ozet.json` |

Şiddette INT8 kaybı 1,3 puandır (sınıflandırmada ≈0,005 puan); gerçek O1'deki değer x86 emülasyonuyla aynıdır.
Şiddet başlığının LOMO ortancası 0,5724'tür (test 0,802 aralığın üst ucunda; `benchmarks/dogrulama_2026-12-12/siddet_kontrolleri.json`).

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
| **O1**, resmî `calistir.py` (480 test penceresi, v2, TIDL; `o1_2026-12-11/resmi_calistir/ozet.json`) | resmî betik, kart | 1,47 | 1,46 | 1,54 | 1,57 | 60,6 |
| **O1**, `tiny_aero benchmark --backend tidl` (2000 tur; `o1_2026-12-11/oturum_olcumleri/benchmark_tidl.txt`) | kart, TIDL | 1,37 | 1,33 | 1,50 | 1,77 | 58,0 |
| **O1**, `tiny_aero benchmark --backend cpu` (2000 tur, Cortex-A53; `benchmark_cpu.txt`) | kart, CPU | 1,06 | 1,04 | 1,20 | 1,29 | 50,1 |
| **O1**, 15 dk canlı izleme, TIDL, gerçek ICM-20948 (10.546 pencere; `o1_2026-12-11/dayaniklilik_15dk/ozet.json`) | kart, uzun süreli | 1,74 | 1,72 | 1,86 | 2,08 | 59,8 |

x86 emülasyon süreleri C7x hızını göstermez. ARM64 uzun süreli testinde kuyruk taşması, sıra dışı örnek ya da pencere
sıfırlaması görülmedi (`queue_overflow=0`, `dropped_out_of_order=0`, `window_resets=0`).

**Gerçek O1'de TIDL ↔ CPU (dürüst bulgu).** Bu kadar küçük bir modelde hızlandırıcı CPU'dan hızlı değildir
(1,37 ↔ 1,06 ms); TIDL'e veri aktarma ve çağrı maliyeti hesaplamanın kendisinden büyüktür. CPU yükü de azalmaz:
30 s canlı izlemede süreç TIDL ile tek çekirdeğin %44,1'ini, CPU arka ucuyla %40,9'unu kullandı (kart 4 çekirdekli;
`o1_2026-12-11/cpu_kullanimi.json`). Hedef (≤ 10 ms) iki arka uçta da karşılanır. TIDL, yarışmanın hızlandırıcı
koşulu ve daha büyük modellere ölçeklenebilirlik için kullanılır; hız ya da CPU kazancı iddia edilmez.

**15 dakikalık O1 dayanıklılık testi.** 907,5 s, 337.568 örnek, etkin örnekleme hızı 372,0 Hz (beklenen 375; ~%0,8
örnek kaçtı). Dakika başına çıkarım ortalaması 1,73–1,75 ms (ısınma ya da kayma yok), uçtan uca p95 15,5 ms, RSS
sabit 59,8 MB, yanlış anomali alarmı 0. **255 pencere (%2,4) `timestamp_gap` ile geçersiz**; 54 kısa SENSOR_INVALID
bölümü. Neden: sürücü sensörü donanım FIFO'su olmadan zamanlayıcıyla yokluyor; düzeltme (FIFO ile okuma) yapılmadı
([LIMITATIONS.md](LIMITATIONS.md)).

## Tüm işlem hattı, pencere başına (aşama profili; `python -m tiny_aero profile`, 1950 pencere, sentetik akış)

| Ortam | Toplam ort. (ms) | p99 | Çıkarım aşaması ort. | En pahalı aşamalar | Kaynak |
|---|---|---|---|---|---|
| Geliştirme makinesi (Apple M2), CPU | 0,42 | 0,46 | 0,038 | — | `dogrulama_2026-12-09/asama_gecikme_profili_gelistirme.json` |
| ARM64 sunucu konteyneri, CPU | 1,48 | 3,43 | 0,152 | yenilik 0,30, spektrum 0,27 | `dogrulama_2026-12-09/asama_gecikme_profili_arm64.json` |
| **O1, TIDL** | 13,3 | 14,6 | 1,70 | yenilik 2,8, spektrum 2,5, doğrulama 1,9 | `o1_2026-12-11/oturum_olcumleri/profile_tidl.json` |
| **O1, CPU** | 13,0 | 17,5 | 1,40 | yenilik 2,8, spektrum 2,5, doğrulama 1,9 | `o1_2026-12-11/oturum_olcumleri/profile_cpu.json` |

Pencere bütçesi 85,3 ms (adım 32 / 375 Hz); O1'de tüm hat bütçenin ~%16'sını kullanır.

## Model boyutu

| Öğe | Değer |
|---|---|
| Öğrenilebilir parametre | v1: 21.219 (hedef ≤ 100K; BN katlandıktan sonra ONNX'te 21.051). **v2: ONNX'te 24.254** (gövde + sınıflandırma başlığı v1 ile aynı + şiddet başlığı) |
| MAC / pencere | v1: 940.320; **v2: 943.488** |
| ONNX FP32 dosyası | v1: 86.462 bayt; **v2: 99.994 bayt** |
| TIDL artefaktları (`subgraph_0_tidl_net.bin` + `subgraph_0_tidl_io_1.bin`) | v1: 1.327.532 + 189.208 bayt; **v2: 1.349.708 + 189.208 bayt** |
| TIDL bölümleme | v1: 1 alt-graf, 11/11 düğüm; **v2: 1 alt-graf, 14/14 düğüm** C7x'te (derleyici raporu, x86; v2 gerçek O1'de TIDL günlüğüyle doğrulandı) |

## Mühendislik hedefleri ↔ ölçülen

| Hedef | Ölçülen | Durum |
|---|---|---|
| Macro F1 ≥ 0,90 | 0,950 (test, ARM64 CPU) / 0,9499 (test, **O1 TIDL**) | karşılandı (tek test motoru; LOMO aralığı daha düşük, yukarıda) |
| INT8 kaybı ≤ 2 puan | ≈0,005 yüzde puanı (emülasyon); O1'de macro F1 0,9499 ↔ CPU FP32 0,9500, karar uyumu 0,983 | karşılandı (O1'de) |
| O1 gecikmesi ≤ 10 ms | 1,47 ms (resmî betik, TIDL); 1,06 ms (CPU) | karşılandı (O1'de) |
| Parametre ≤ 100K | 24.254 (v2, ONNX) | karşılandı |
| RSS ≤ 256 MB | 60,6 MB (O1, resmî betik); 15 dk canlıda 59,8 MB | karşılandı (O1'de) |
| %100 çevrimdışı | resmî betik internetsiz çalıştı (ARM64 konteyner ve O1, `internetsiz: true`) | karşılandı (O1'de) |
