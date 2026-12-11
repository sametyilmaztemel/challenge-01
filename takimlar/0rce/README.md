# Tiny-Aero Edge AI

Tiny-Aero, internet gerektirmeyen bir sistem sağlığı izleme uygulamasıdır. T3 Gemstone O1'in kart üstü
ICM-20948 IMU'sundan gelen 6 eksenli ivme ve açısal hız verisini tamamen kart üzerinde işler.

- Sıfırdan eğitilmiş küçük bir zamansal CNN (TinyMotionNet, ONNX'te 24 bin parametre) her pencereyi
  **normal / anormal mekanik titreşim / darbe** olarak sınıflandırır ve titreşim varsa aynı çıkarımda
  **hasar şiddetini** (yok / hafif / ağır) tahmin eder.
- Modelin üzerinde **sağlık skoru, açıklanabilir alarm, bilinmeyen örüntü tespiti, sensör sağlığı, canlı
  spektrogram ve "öğren ve izle"** (makinenin kendi normalini etiketsiz öğrenip sapmayı izleme) katmanları çalışır.

## Bir bakışta

**Test seti (480 pencere, dondurulmuş v2 model):** gerçek veri macro F1 **0,925** · 3 sınıf macro F1 0,950 (darbe sınıfı yarı sentetik, üst sınır) · hasar şiddeti macro F1 0,789 (TIDL) / 0,802 (CPU). **Gerçek T3 Gemstone O1'de, resmî `calistir.py` ile TIDL etkin (`tidl_aktif=1`):** `basarili`, macro F1 0,9499, gerçek veri macro F1 0,9249, aynı kartta TIDL ↔ CPU karar uyumu 0,983, model çıkarımı ort. / p95 1,47 / 1,54 ms ([O1 kaynak](benchmarks/o1_2026-12-11/README.md), [O1 dışı kaynak](benchmarks/final_test_2026-12-10_v2/)).

> **Genelleme çekincesi (0,925'i okurken):** bu sayı tek bir görülmemiş motora (M4) ait. Test verisine dokunmadan yapılan
> bir-motor-dışarıda çapraz doğrulamada (LOMO, tek tohum) gerçek veri F1'i resmî tanımla ortanca **0,56 (0,37–0,74)**,
> 2 sınıf görünümüyle ortanca **0,74 (0,48–0,84)**. 0,925 bu aralığın üstünde: test motoru elverişli, başlık sayısı
> beklenen genellemeyi iyimser gösteriyor ([ADR-0020](docs/adr/0020-in-domain-statistical-rigour.md),
> [`lomo_cv.json`](benchmarks/dogrulama_2026-12-12/lomo_cv.json)).

| Gerçek O1'de ölçüldü (2026-12-11, uzaktan erişim kartı) | O1 dışında kanıtlandı (ARM64 / x86 sunucu) | Yalnızca emülasyon / simülasyon ya da hâlâ bekliyor |
|---|---|---|
| Resmî `calistir.py` TIDL ile `basarili` (kurulum 3,5 s, çalıştırma 8,8 s); kartta 1 alt-graf 14/14 düğüm hızlandırıcıda; numpy 1.26.4 mevcut; canlı ICM-20948 `/dev/spidev0.3` 375,0 Hz, 3 s'de 0 kayıp; öz-test tepkisi gürültünün yüzlerce katı; demo provası (öz-test + TIDL); servis + MAVLink 60 s; 15 dk TIDL dayanıklılık testi | Ön kayıtlı test değerlendirmeleri (CPU FP32); 20 dk sentetik akış; otomatik testler; LOMO ve OOF alarm çalışmaları (ADR-0020) | Fiziksel titreşim/darbe (kart uzakta); gerçek bir İHA; demo videosu (henüz çekilmedi); donanım FIFO'lu okuma düzeltmesi (yapılmadı) |

**O1'deki dürüst bulgular:** (a) bu küçük modelde TIDL CPU'dan **hızlı değil** (çıkarım 1,37 ms TIDL ↔ 1,06 ms CPU) ve CPU
yükünü de azaltmıyor (süreç tek çekirdeğin %44,1'i ↔ %40,9'u); (b) 15 dakikalık testte pencerelerin **%2,4'ü**
yoklamalı (FIFO'suz) okumadaki zaman boşlukları yüzünden geçersiz sayıldı; yanlış anomali alarmı 0 ([ayrıntı](benchmarks/o1_2026-12-11/README.md)).

**En önemli 3 sınırlama:** (1) başka bir drone'a eğitimsiz aktarımda sınıflandırıcı şans düzeyinde (AUROC 0,48); sensör zinciri eşlenerek tekrarlandı (ADR-0019), sonuç değişmedi (≤ 0,60); (2) tek motor testi iyimser: LOMO ortancası 0,56–0,74 (yukarıdaki çekince); (3) darbe sınıfı yarı sentetik ve hareketsiz kartta NORMAL kararı modelden değil, kural tabanlı boşta kapısından gelir.

[Teknik rapor (PDF)](docs/TEKNIK_RAPOR.pdf) · [Sınırlamalar](docs/LIMITATIONS.md) · [Deneyler ve test erişim kaydı](docs/EXPERIMENTS.md) · [Ham kanıt dizini](benchmarks/README.md) · Durum ve engeller: [docs/BLOCKERS.md](docs/BLOCKERS.md)

## Problem ve kullanım senaryosu

İnsansız hava araçlarında, robotlarda ve döner makinelerde pervane/rotor hasarı, dengesizlik ve darbeler
önce titreşim örüntüsünde görünür. Tiny-Aero bu örüntüyü **pasif olarak** izler. Kontrol komutu üretmez,
aktüatör sürmez; yalnızca anomali olasılığı, olay durumu (NORMAL / SUSPECTED_ANOMALY / ANOMALY /
SENSOR_INVALID / UNKNOWN / DEGRADED) ve yapılandırılmış olay kaydı üretir.

Sınıflandırıcı yalnızca bir İHA'nın (UAV-FD) uçuş verisiyle eğitilmiştir. Başka bir platformda, O1'in kendi
ICM-20948'i dahil, doğrudan güvenilir değildir; o platformda "öğren ve izle" ile ya da etiketli veriyle uyarlama
gerekir (aşağıda "Genelleme").

Uçta çalışmanın gerekçesi:
- **Gecikme:** 375 Hz akışta her 85 ms'de bir pencere değerlendirilir. Buluta gidip gelme ağ koşuluna bağlıdır
  ve bu bütçeyi garanti edemez; bağlantı yoksa hiç çalışmaz.
- **Bağlantı:** Sahadaki araç ya da makinede sürekli internet yoktur. Sistem kurulumdan sonra tamamen çevrimdışıdır.
- **Bant genişliği ve gizlilik:** Ham 375 Hz × 6 kanal veri dışarı gönderilmez; yalnızca olaylar kaydedilir.
- **Kaynak:** Model 98 KB'lık bir ONNX dosyası. Grafiğin tamamı (14/14 düğüm) tek bir TIDL alt-grafı olarak
  C7x/MMA'ya atanır; bu, gerçek O1'de de doğrulandı (TIDL günlüğü: "Offloaded Nodes - 14, Total Nodes - 14";
  `benchmarks/o1_2026-12-11/resmi_calistir/0rce/calistirma.log`). Önişleme, durum makinesi ve sağlık katmanları CPU'dadır.

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A / J722S).
- **Sensör:** Kart üstü **InvenSense ICM-20948** 9 eksenli IMU; ivmeölçer ve jiroskop kullanılır. Bağlantı
  SPI, kullanıcı alanından `/dev/spidev0.3` (SPI mode 3, ≤ 7 MHz). Harici çevre birimi gerekmez.
- **Sensör ayarı:** ±8 g, ±2000 °/s, ODR = 1125/(1+2) = **375 Hz**. DLPF ivmede 23,9 Hz, jiroskopta 51,2 Hz;
  bu bantlar eğitim verisindeki uçuş kontrolcüsü filtrelerine (20 Hz / 46 Hz) yakın seçilmiştir; filtre
  türleri farklıdır. Modelin dayandığı ~100 Hz bileşeni her iki zincirde de durdurma bandındadır. Kartta 375,0 Hz
  örnekleme ölçüldü, ama kart hareketsiz olduğu için filtrenin titreşimdeki etkisi kartta doğrulanmadı; öykünmede
  mevcut DLPF ayarı gerçek veri F1'ini yaklaşık 0,10 düşürüyor (ADR-0020 (f); [docs/SENSOR_INTEGRATION.md](docs/SENSOR_INTEGRATION.md)). `live` komutu ODR bölücüsünü
  `manifest.sample_rate_hz` değerinden türetir.
- **Montaj varsayımı:** Kart düz durur. Düzlem içindeki açı serbesttir, kart ters de takılabilir (ADR-0007).
- **Demo düzeneği:** Takımın kendi kartı yok; demo organizatörün uzaktan erişim kartında yapılır (ilk oturum
  2026-12-11'de yapıldı). Karta dokunulamadığı için uyarım kart üstü IMU'nun öz-testiyle ya da etiketli yazılım
  enjeksiyonuyla verilir ([ADR-0013](docs/adr/0013-remote-board-demo.md), [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md) §0).
  Kartta ölçülen öz-test tepkisi güçlü (ivme ~437–533 mg, jiroskop 111–151 dps; gürültünün yüzlerce katı). Kart
  temin edilirse fan/masa akışı da hazırdır (aynı belge, §2–§4).

![Düzenek](docs/duzenek.svg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# 1) Kurulum ve değerlendirme (repo kök dizininden)
# requirements.txt ve apt.txt bilerek boştur: çalışma zamanı yalnızca Python 3.10 standart kütüphanesi,
# numpy ve referans ortamdaki TI onnxruntime'ı (TIDLExecutionProvider) kullanır. pip ile onnxruntime
# kurmak TI paketini gölgeleyeceği için yapılmaz (docs/adr/0001). kurulum.sh numpy/onnxruntime'ı denetler;
# numpy yoksa yalnızca takımın sanal ortamına 'numpy<2' kurar. Model ve TIDL artefaktları repodadır.
git clone https://github.com/sametyilmaztemel/challenge-01.git && cd challenge-01
python3 olcum/kontrol.py --takim 0rce
sudo python3 olcum/calistir.py --takim 0rce        # test-seti/ ile resmî değerlendirme (degerlendir.sh)
```

```bash
# 2) Uygulamayı çalıştırma (kart üstü IMU ile canlı izleme; hızlandırıcı root ister).
# Önce root kabuğu açın (sudo -i), sonra aşağıdakileri o kabukta çalıştırın:
source /opt/t3-edgeai-env
cd challenge-01/takimlar/0rce
PYTHONPATH=src python3 -m tiny_aero info                                # TIDLExecutionProvider listede mi?
PYTHONPATH=src python3 -m tiny_aero live --backend tidl --log /tmp/canli.jsonl
#   isteğe bağlı çevrimdışı pano: PYTHONPATH=src python3 -m tiny_aero.dashboard --log /tmp/canli.jsonl
#   tek komutla canlı izleme + pano: bash scripts/demo.sh (docs/DEMO_GUIDE.md)
#   tüm kart doğrulama ölçümleri: bash scripts/board_day.sh → benchmarks/o1_<tarih>/ (ADR-0012)
#   uzaktan erişim kartında demo: bash scripts/demo_remote.sh + (2. terminal) bash scripts/stimulus.sh square 8
#   uzaktan oturum (randevulu; /home kalıcı, paketler her oturumda silinir): bash scripts/remote_session.sh → ölçüm + demo provası + sonuç paketi
# Öğren ve izle (ADR-0009): makine normal çalışırken öğren, sonra tabanla canlı izle. Uzaktan demoda kart
# hareketsiz olduğu için 30 s ve --ignore-idle-gate kullanılır (demo_remote.sh bunu kendisi yapar).
PYTHONPATH=src python3 -m tiny_aero learn --seconds 60 --backend tidl          # → device_baseline.json
PYTHONPATH=src python3 -m tiny_aero live --backend tidl --baseline device_baseline.json --log /tmp/canli.jsonl
```

```bash
# 3) Kart olmadan (geliştirme makinesi, Linux/macOS, Python 3.10): CPU ile aynı değerlendirme.
#    Jüri yolu değildir; sonuç CPU FP32'dir ve sonuc.json'da tidl_aktif=0 yazar.
python3.10 -m venv /tmp/ta && /tmp/ta/bin/pip install "numpy<2" onnxruntime
cd challenge-01/takimlar/0rce && mkdir -p /tmp/ta-out
PATH=/tmp/ta/bin:$PATH TAKIM_DIZINI=$PWD TEST_SETI=$PWD/test-seti CIKTI_DIZINI=/tmp/ta-out bash degerlendir.sh
cat /tmp/ta-out/sonuc.json
```

Diğer komutlar (kart dışında `--backend cpu` ekleyin): `replay --input test-seti/ornekler/ornek_0001.csv`
(kayıtlı veri; CSV biçimi `t,ax,ay,az,gx,gy,gz`, SI birimleri), `record --out kayit.csv --label normal`
(kart üstü ham kayıt), `benchmark --backend tidl` (gecikme ölçümü). Canlı kaynak her zaman `icm20948-spi`,
kayıt oynatma `csv-replay:<dosya>` olarak etiketlenir; ikisi asla karıştırılmaz. Pano yalnızca `icm20948`
ile başlayan kaynağı CANLI gösterir (izin listesi); oynatma ve sentetik akış hiçbir zaman CANLI görünmez.
`learn` çok sessiz makinelerde boşta kapısına takılırsa `--ignore-idle-gate` ile çalıştırılabilir.

**Backend politikası (ADR-0005):** `degerlendir.sh` önce TIDL'yi dener. TIDL kullanılamazsa, örneğin artefakt
ya da firmware uyumsuzluğunda, CPU'ya geçer. Bu geçiş stderr'e, `sonuc_meta.json`'a ve
`ek_metrikler.tidl_aktif=0` alanına açıkça yazılır; sessiz geri dönüş yoktur. Yalnızca TIDL ile çalıştırmak
için: `TINY_AERO_BACKEND=tidl`. TIDL etkin olduğunda aynı pencereler FP32 CPU ile de çalıştırılır ve uyum
oranı (`tidl_cpu_argmax_uyumu`) raporlanır. Bu oran INT8 çıktısının FP32 referansla tutarlılığını gösterir.
Hızlandırıcı kullanımının kanıtı gerçek O1'de alındı (2026-12-11): resmî betikte `ek_metrikler.tidl_aktif=1`,
oturum sağlayıcıları `['TIDLExecutionProvider', 'CPUExecutionProvider']` ve TIDL günlüğünde "Offloaded Nodes - 14,
Total Nodes - 14" (`benchmarks/o1_2026-12-11/resmi_calistir/`). (`tidl_cpu_max_logit_farki`
INT8 ile FP32 arasındaki farkı gösterir; x86 emülasyonunda da sıfırdan büyüktür, tek başına C7x kanıtı değildir.)

## Model

- **Mimari:** TinyMotionNet-W. Giriş NCHW `[1, 6, 1, 128]` (6 eksen × 128 örnek = 375 Hz'de 0,341 s).
  Katmanlar: Conv(1×7, 24) → ReLU → MaxPool(1×2) → Conv(1×5, 48) → ReLU → MaxPool(1×2) → Conv(1×3, 96) →
  ReLU → GlobalAveragePool → Gemm(3). BatchNorm dışa aktarımda Conv'a katlanmıştır. Gövde + sınıflandırma
  başlığı: **21.219 öğrenilebilir parametre** (eğitimde; BN katlandıktan sonra ONNX'te 21.051).
- **Çok çıkışlı ONNX (`tmn-w-375hz-dcyf-sev-v2`, ADR-0008):** dondurulmuş gövdenin (GAP çıkışı, 96 boyut)
  üstüne ayrı bir hasar şiddeti başlığı eklendi: Gemm(96→32)–ReLU–Gemm(32→3). Tek çıkarım üç çıkış verir:
  `logits` (sınıflandırma), `severity_logits` (yok / hafif / ağır) ve `embedding` (96 boyut). ONNX'te toplam
  **24.254 parametre**, **0,94 M MAC** (943.488). Sınıflandırma yolu v1 ile **bit düzeyinde aynıdır**: 5.828
  doğrulama penceresinin tamamında `logits` maks. mutlak farkı 0,0 (`model/manifest.json` → `extra`).
- **Model biçimi:** ONNX (opset 11, statik şekil, batch 1) + TIDL INT8 artefaktları.
- **Model dosyaları:** [`model/tinymotionnet.onnx`](model/tinymotionnet.onnx) (98 KB),
  [`model/tidl/`](model/tidl/) (1,5 MB), [`model/manifest.json`](model/manifest.json) (normalizasyon
  istatistikleri, sınıflar, eşikler, SHA256 bağları), `model/ood.json` ve `model/health_calibration.json`
  (sağlık katmanı kalibrasyonu; birincil metriği etkilemez). Repo dışında dosya yoktur.
- **Görev türü:** Çok değişkenli zaman serisi sınıflandırma. Sınıflar `normal`, `abnormal_vibration`,
  `impact_or_shock`. Sensör arızaları (donma, doyma, zaman damgası boşluğu) modelden bağımsız, kural tabanlı
  bir doğrulayıcıyla tespit edilir ve model başarımına katılmaz.
- **Başarım metriği ve gerekçesi:** **Macro F1** (sonuçlar görülmeden önce seçildi). Her sınıfın F1'i eşit
  ağırlıkla ortalanır; böylece gerçek kullanımda azınlıkta olan anomali sınıfları normal sınıf kadar sayılır ve
  her sınıfta hem kaçırılan anomali (duyarlılık) hem yanlış alarm (kesinlik) cezalandırılır. Yalnızca doğruluk
  (accuracy) yüksek sınıf payını ödüllendirip azınlık sınıftaki hatayı gizlerdi. Kaçırılan anomalinin maliyeti
  ayrıca `ek_metrikler.anomaly_recall` ve `false_positive_rate` ile raporlanır. Darbe sınıfı yarı sentetik
  olduğu için **gerçek veri macro F1** (normal ↔ titreşim, `ek_metrikler.gercek_veri_macro_f1`) ana sonuçla
  yan yana verilir.
- **Eğitim verisi:** UAV-FD (Baldini vd., ICUAS 2023; Zenodo, CC BY 4.0). Gerçek altı rotorlu İHA, ArduPilot,
  18 uçuş: 6 hatasız, 12 tanesi bir motorda %5/%10 kırık pervane kanadıyla. IMU ≈387 Hz, havadaki bölüm ESC
  devrinden seçildi, 375 Hz'e anti-alias filtreli yeniden örneklendi, 128 örneklik pencerelere bölündü.
  Etiketler uçuş düzeyindedir. **Bölme uçuş bazlıdır:** eğitim = 3 hatasız uçuş + M1, M2, M5, M6 motorları;
  doğrulama = 1 hatasız uçuş + M3; test = 2 hatasız uçuş + M4. Hiçbir uçuş iki kümede birden yoktur.
  375 Hz'de 14.010 eğitim penceresi (+ eğitimde üretilen 7.003 darbe), 5.828 doğrulama, 1.022 test penceresi.
  Ayrıntı: [docs/DATASET_CARD.md](docs/DATASET_CARD.md).
- **Test verisi:** [`test-seti/`](test-seti/README.md): yalnızca test uçuşlarından 480 pencere (sınıf başına 160).
  Her dosya 128 satırlık bir CSV'dir (`t,ax,ay,az,gx,gy,gz`, SI birimleri). `etiketler.csv` sınıfı, kaynak
  uçuşu, kaynak türünü (`uavfd-gercek` / `uavfd-gercek+sentetik-darbe`) ve SHA256'yı içerir. Örnekler, model
  eğitilmeden önce sabitlenen tohumlarla rastgele seçildi. Biçim, resmî sınıflandırma ve regresyon
  biçimlerinin birleşimidir (ADR-0002).
- **Eğitim süreci:** PyTorch 2.5 (yalnızca eğitimde), Apple M2 CPU ve x86 sunucuda bir CPU konteyneri.
  AdamW + OneCycle, sınıf ağırlıklı kayıp, erken durdurma. Model seçimi yalnızca doğrulama verisiyle yapıldı.
  Artırımlar: ivmede pencere içi DC (yerçekimi) çıkarımı, düzlem içi döndürme / ters çevirme, ölçek, gürültü.
  Darbe pencereleri yarım sinüs şok modeliyle üretilip kart üstü filtre bantlarıyla süzüldü. Her
  konfigürasyon 3 tohumla koşturuldu (seçilen yapılandırmada tohum başına ≈5 dk CPU eğitimi). Seçim kuralı sonuçlardan önce yazıldı (ADR-0006/0007). Betikler
  [`training/`](training/) altında; yeniden üretim: [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).
- **Hızlandırıcıya derleme:** TI edgeai-tidl-tools **11_00_06_00** (x86-64 ubuntu:22.04 konteyneri),
  `TIDLCompilationProvider`, INT8, eğitim kümesinden 64 kalibrasyon penceresi,
  `advanced_options:c7x_firmware_version=11_00_00_00` (forum /t/984 önerisi)
  ([training/tidl/](training/tidl/README.md)). Artefakt hash'leri ONNX'e bağlıdır; uyuşmazsa runtime TIDL'yi
  reddeder.
- **Hızlandırıcıda / CPU'da çalışan kısım:**

  | Nerede (derleyici raporu; kartta TIDL günlüğüyle doğrulandı: 1 alt-graf, 14/14 düğüm) | Ne |
  |---|---|
  | C7x/MMA (TIDL, 1 alt-graf) | ONNX grafiğinin **14/14 düğümü**: 3× Conv(+ReLU füzyonu), 2× MaxPool, GlobalAveragePool, Flatten, sınıflandırma Gemm(96→3), şiddet başlığı Gemm(96→32)–ReLU–Gemm(32→3); `embedding` çıkışı da aynı alt-graftan gelir |
  | ARM Cortex-A53 CPU | SPI sensör okuma (ayrı iş parçacığı), halka tampon/pencereleme, kural tabanlı doğrulayıcı, ivme DC çıkarımı + normalizasyon, softmax, UNKNOWN eşiği ve boşta kapısı, olay durum makinesi, şiddet yumuşatma, sağlık/bilinmeyen örüntü katmanları, cihaz tabanı ("öğren ve izle") skoru, spektrum hesabı, JSONL kayıt |

  **Gerçek O1'de ölçülen (2026-12-11, [`benchmarks/o1_2026-12-11/`](benchmarks/o1_2026-12-11/README.md)):**

  | Ölçü (O1, model tek başına, 2000 tekrar, 1 iş parçacığı) | TIDL (C7x/MMA) | CPU (Cortex-A53) |
  |---|---|---|
  | Çıkarım ortalama / p99 | 1,37 / 1,77 ms | 1,06 / 1,29 ms |
  | Tepe RSS | 58,0 MB | 50,1 MB |
  | Tüm işlem hattı, pencere başına (aşama profili) | 13,3 ms | 13,0 ms |
  | Süreç CPU kullanımı, 30 s canlı (tek çekirdeğin yüzdesi) | %44,1 | %40,9 |

  **Dürüst bulgu:** bu kadar küçük bir modelde (ONNX'te ≈24 bin parametre, tek pencere) hızlandırıcı CPU'dan hızlı değil
  ve CPU yükünü de azaltmıyor; TIDL'e veri aktarma ve çağrı maliyeti hesaplamanın kendisinden büyük, yükün çoğu
  sensör okuma ve izleme katmanlarından geliyor. Hedef (≤ 10 ms) iki arka uçta da rahatça karşılanıyor; tüm işlem
  hattı 85,3 ms'lik pencere bütçesinin ~%16'sını kullanıyor. TIDL, yarışmanın hızlandırıcı kullanımı koşulu ve
  daha büyük modellere ölçeklenebilirlik için kullanılıyor; hız ya da CPU kazancı iddia edilmiyor.
  Aynı kartta TIDL INT8 ↔ CPU FP32 karar uyumu 0,983 (resmî betik, 480 pencere).

  **Önemli sınırlama:** Sentetik "masada duran kart" vekilinde model tek başına pencereleri titreşim olarak
  sınıflar. Hareketsiz kartta NORMAL kararı modelden değil, kural tabanlı boşta kapısından gelir ve çıktıda
  `idle` olarak ayrıca etiketlenir ([docs/LIMITATIONS.md](docs/LIMITATIONS.md)). Uzaktan demonun ana sinyalinin
  sınıflandırıcı değil "öğren ve izle" olmasının nedeni budur (aşağıda "Demo videosu"). Uzak kartın ortamındaki
  titreşim (fan, raf) boşta kapısının eşiğini aşarsa hareketsiz kartta bile sınıflandırıcı yolu anomali
  gösterebilir. Uzak kartın masasında bu olmadı: 25 s canlı izlemede 234 pencerenin tamamı, 15 dakikalık testte
  tüm geçerli pencereler "boşta" oldu (`benchmarks/o1_2026-12-11/`). Sentetik marj haritası (ADR-0020 (g)):
  boşta kapısı 25–35 Hz'de 0,15–0,2 m/s² genlikte bozuluyor.
- **Hazır model kullanıldıysa:** Kullanılmadı; model sıfırdan eğitildi.

## Sonuçlar

Resmî betikle (`olcum/calistir.py`) `test-seti/` üzerinde, teslim edilen v2 modeliyle elde edilen sonuçlar.
Test seti, model seçimi tamamlanıp model dondurulduktan sonra değerlendirildi (aynı dondurulmuş model; O1 dışında
iki ortam, 2026-12-11'den itibaren gerçek O1); test sonucu hiçbir seçim ya da eşik kararında kullanılmadı. Test verisine yapılan **tüm** erişimler
(dondurmadan önceki E03 uyumluluk denemesi dahil) tarihleriyle [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)
erişim kaydındadır. Çıktılar: [`benchmarks/final_test_2026-12-10_v2/`](benchmarks/final_test_2026-12-10_v2/)
(ilk final koşusu, v1: [`benchmarks/final_test_2026-12-09/`](benchmarks/final_test_2026-12-09/); ortam
açıklaması `olcum_ortami` alanı sonradan eklenmiştir).

| | ARM64 sunucu, Ubuntu 22.04 konteyner, resmî `calistir.py`, internetsiz, CPU FP32 | x86 sunucu, TI TIDL 11_00_06_00 **emülasyonu**, INT8 | **T3 Gemstone O1**, resmî `calistir.py`, internetsiz, **TIDL (C7x/MMA) INT8**, `tidl_aktif=1` |
|---|---|---|---|
| **Gerçek veri macro F1** (normal ↔ titreşim; yalnızca gerçek uçuş verisi) | **0,9249** | **0,9249** | **0,9249** |
| Macro F1 (3 sınıf; resmî `metrik_degeri`; darbe yarı sentetik) | **0,9500** | **0,9499** | **0,9499** (`basarili`) |
| Hasar şiddeti macro F1 (yok / hafif / ağır; 320 gerçek örnek) | 0,802 | 0,789 | 0,789 |
| Hasar şiddeti doğruluk (320 gerçek örnek) | 0,834 | 0,825 | 0,825 |
| FPS (yalnızca model çıkarımı) | 7600 | 422 (emülasyon süresi; C7x hızı değildir) | 539 |
| Gecikme ortalama / p95 (ms; yalnızca model çıkarımı) | 0,103 / 0,124 | 2,31 / 2,81 (emülasyon süresi; C7x hızı değildir) | 1,47 / 1,54 |
| Tepe bellek (RSS) | 47,4 MB | 63,7 MB | 60,6 MB |

O1 sütununun kaynağı: [`benchmarks/o1_2026-12-11/resmi_calistir/ozet.json`](benchmarks/o1_2026-12-11/resmi_calistir/ozet.json)
(uzaktan erişim kartı, Ubuntu 22.04.5, `t3-gem-o1-edgeai` 11.0-3; aynı kartta TIDL ↔ CPU karar uyumu 0,983). O1'deki
sınıflandırma sonucu x86 emülasyonununkiyle aynıdır (0,949904). O1'deki gecikme ARM64 sunucudaki 0,103 ms'den
yüksektir; ARM64 sunucu çekirdeği kartın Cortex-A53 çekirdeğinden güçlüdür ve O1'de CPU arka ucuyla da model tek
başına 1,06 ms sürer (yukarıda "Hızlandırıcıda / CPU'da çalışan kısım").

**Genelleme çekincesi.** Testte tek bir görülmemiş motor (M4) var. Test verisine dokunmadan, her seferinde bir
motoru (ve bir sağlam uçuşu) dışarıda bırakan çapraz doğrulama (LOMO, ADR-0020, tek tohum) gerçek veri F1'i için
resmî tanımla (ön kayıtlı birincil ölçü) ortanca 0,5624 (0,3742–0,7440), 2 sınıf görünümüyle ortanca 0,7399 (0,4807–0,8437) verdi. Test değeri
0,9249 bu aralığın üstünde; yani test motoru elverişli ve 0,925 beklenen genellemeyi iyimser gösteriyor. Hatanın
bir kısmı motordan değil uçuştan geliyor: NO_FAULT1 sağlam uçuşu, dışarıda bırakıldığı iki katta da yalnızca
~%45 doğru sınıflandı. Tohum değişkenliği ölçülmedi ([`benchmarks/dogrulama_2026-12-12/lomo_cv.json`](benchmarks/dogrulama_2026-12-12/lomo_cv.json)).

- **Belirsizlik:** 3 sınıf doğruluk 456/480 = 0,950 (Wilson %95 GA 0,927–0,966); titreşim duyarlılığı 143/160
  (0,836–0,933). Pencere düzeyi bootstrap: 3 sınıf F1 0,9500 [0,9292–0,9682], gerçek veri F1 0,9249 [0,8937–0,9529].
  Pencereler örtüşür ve yalnızca 4 test uçuşundan gelir; bu aralıklar iyimserdir (dar). Gerçekçi belirsizlik için
  yukarıdaki LOMO aralığına bakılmalıdır ([`benchmarks/guven_araliklari.json`](benchmarks/guven_araliklari.json),
  [`benchmarks/dogrulama_2026-12-12/guven_araliklari.json`](benchmarks/dogrulama_2026-12-12/guven_araliklari.json)).

- Sınıf bazında F1 (CPU): normal 0,927, titreşim 0,923, darbe 1,000. Karışıklık matrisi: normal 153/7/0,
  titreşim 17/143/0, darbe 0/0/160.
- **Darbe sınıfı hakkında:** test darbeleri, eğitimdekiyle aynı yarım sinüs şok üretecinden (farklı parametre
  aralıklarıyla) gelir; 160 test darbesinin 66'sı aynı gerçek taban pencereyi paylaşır. Bu yüzden darbe F1'i
  (1,000) bir üst sınırdır ve gerçek dünyada darbe tespitinin kanıtı sayılmamalıdır. Gerçek veri başarımı
  **0,925**'tir.
- **FP32 ↔ INT8:** macro F1 farkı ≈0,00005 (0,005 yüzde puanı); pencere bazında argmax uyumu 0,983. 8-bit kuantalama başarımı korudu.
- **v2 (çok çıkışlı) model:** resmî betik 2026-12-10'da v2 ile yeniden çalıştırıldı (ARM64 CPU `basarili`).
  Sınıflandırma sonucu değişmedi (macro F1 0,949951 CPU / 0,949904 TIDL emülasyonu). Tablodaki FPS ve gecikme
  bu v2 koşusundandır (üç çıkış tek çıkarımda); yalnız sınıflandırma çıkışlı v1 aynı ortamda 8614 FPS,
  0,092 / 0,111 ms vermişti (`final_test_2026-12-09/arm64_cpu_calistir_sonuc.json`). Şiddet etiketleri `etiketler.csv` →
  `grup` sütunundaki uçuş kimliğinden türetilir; yarı sentetik darbe örnekleri şiddete katılmaz. Şiddette
  INT8 kaybı sınıflandırmadan büyüktür (0,802 → 0,789; [docs/LIMITATIONS.md](docs/LIMITATIONS.md)).
- **Kaynak kullanımı (ARM64 CPU, 1 iş parçacığı):** tepe RSS 45–47 MB. 20 dakikalık sentetik akış (v1 model;
  450.000 örnek, 14.059 pencere) üç modda koşturuldu; bellek sabit kaldı, örnek kaybı ya da kuyruk taşması olmadı
  ([`benchmarks/dogrulama_2026-12-09/uzun_sureli_akis_arm64.json`](benchmarks/dogrulama_2026-12-09/uzun_sureli_akis_arm64.json)).
- **Gerçek O1'de 15 dakikalık dayanıklılık testi (TIDL, gerçek ICM-20948, kart hareketsiz):** 10.546 pencere,
  etkin örnekleme hızı 372,0 Hz (beklenen 375), çıkarım her dakikada 1,73–1,75 ms (ısınma ya da kayma yok), tepe
  RSS 59,8 MB (sabit), yanlış anomali alarmı 0. **Pencerelerin %2,4'ü (255) `timestamp_gap` ile geçersiz sayıldı:**
  sürücü sensörü donanım FIFO'su olmadan zamanlayıcıyla yokluyor; Linux süreci kısa süre beklettiğinde örnek
  kaçıyor ve sistem tasarlandığı gibi alarm yerine SENSOR_INVALID'e geçiyor. Bu kayıp, sentetik kaynakla yapılan
  kart dışı testlerde görülemezdi. Düzeltme (ICM-20948 FIFO ile okuma) yapılmadı
  ([`benchmarks/o1_2026-12-11/dayaniklilik_15dk/`](benchmarks/o1_2026-12-11/README.md)).

### Bilimsel bulgular (doğrulama verisi; ayrıntı ve komutlar [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md))

Ham çıktılar: [`benchmarks/dogrulama_2026-12-09/`](benchmarks/dogrulama_2026-12-09/README.md).

| Soru | Bulgu |
|---|---|
| Örnekleme hızı | 100 Hz'de val macro F1 0,686 ± 0,004, 375 Hz'de 0,982 ± 0,004 (E03 yapılandırması). Rotorun 1× bileşeni ≈100–108 Hz'dedir (ESC ≈6000–6500 rpm); 100 Hz'de (Nyquist 50 Hz) kaybolur. |
| Küçük CNN ↔ klasik yöntemler | TinyMotionNet 0,98 (E03, yönelim artırımsız) / 0,919 (seçilen E08yfw, montaja dayanıklı model) ↔ en iyi klasik (RandomForest, 6 eksen × 14 = 84 öznitelik) 0,847; eşik kuralları ≤ 0,652; IsolationForest ikili 0,30 |
| Çok eksen ↔ alt kümeler | RandomForest ile: 6 eksen 0,847 > yalnız ivme 0,826 > tek eksen 0,766 > yalnız jiroskop 0,728 |
| Uçuş bazlı ↔ rastgele pencere bölme | Rastgele bölme başarımı şişiriyor (ikili görev, test dışı 14 uçuşta 5 katlı çapraz doğrulama, havuzlanmış katlar dışı tahmin): RF 0,946 → 0,641, küçük CNN (8-16-32) 0,959 → 0,775. Bu yüzden tüm sonuçlar uçuş bazlı ayrımla raporlanır. |
| Yönelim dayanıklılığı | İlk model (E03) temiz 0,98 iken ters montajda 0,17'ye düşüyordu. Seçilen model temiz 0,919 / ters 0,914 / düzlem içi + ters 0,915 (3 tohum). Düz montajda daha yüksek skorlu E05dc (0,987) önceden yazılan dayanıklılık kuralını geçemediği için seçilmedi. |

### Sistem sağlığı katmanı (model üzerinde, CPU'da; O1'de çalıştı, doğruluk ölçümleri O1 dışında)

Model her pencereye bir sınıf verir. `src/tiny_aero/monitor.py` bunu bir izleme ürününe çevirir; çalışma zamanı
ve doğrulama aynı kodu kullanır. Sayılar çoğunlukla doğrulama verisinden, gerçek uçuş akışlarından ve
sentetik senaryolardan gelir. **İstisnalar** (bu ve sonraki tabloda): olay düzeyi satırı (ADR-0015/0016) ve öğren-izle testi
(ADR-0009) gerçek test uçuşlarında ön kayıtlı tek çalıştırmadır; her erişim
[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) erişim kaydındadır.

| Katman | Ne yapar | Doğrulama sonucu |
|---|---|---|
| Olay durum makinesi | Histerezisli NORMAL / SUSPECTED_ANOMALY / ANOMALY / SENSOR_INVALID / UNKNOWN / DEGRADED. Varsayılan: ANOMALY'ye girmek için 6 ardışık pencere, çıkmak için 3 (ADR-0016) | Güncel varsayılanın olay düzeyi sonuçları bir alt satırdadır. (Geçmiş: önceki 2 pencerelik ayar sağlam doğrulama uçuşunda 43 s'de 1 yanlış alarm epizodu vermişti; `izleme_gercek_ucus_akislari.json`) |
| Olay düzeyi (ADR-0015/0016, gerçek test uçuşları, tek çalıştırma) | Sahada önemli olan: sağlam makinede yanlış alarm sıklığı, arıza başlangıcının tespit süresi. Alarm kalıcılığı (ANOMALY için 6 ardışık pencere) yalnızca eğitim/doğrulamayla seçildi | Eski ayar (2 pencere): tespit 4/4, ≤0,52 s ama sağlam uçuşlarda 117 s'de 8 yanlış alarm. **Yeni varsayılan:** 3 yanlış alarm (%1,1 süre; tam Poisson %95 GA 0,62–8,77 olay, yani saatte ≈19–269), tespit 4/4; ağır hasarda 0,66–0,77 s, hafif hasarda 4,7–4,9 s. Takas açıkça raporlanır |
| Olay düzeyi, katlar dışı (ADR-0020 (c), LOMO modelleri, test kullanılmadı, tek tohum) | Aynı (6, 3) kuralı, modelin eğitimde görmediği uçuşlarda | **29 yanlış alarm bölümü** / 3,44 dk sağlam akış (saatte 506; seçim verisinde 0). Bu, ADR-0016 seçim yanlılığının doğrudan ölçüsü. 58 adayın hiçbiri sıfır bölüm bütçesini sağlamadı; varsayılan değişmedi. Kanıt biriktiren EWMA (λ 0,1) 3 bölüm / 0,54 s ile daha iyi bir takas gösterdi ama yalnızca 3,44 dakikaya dayanır ([`alarm_oof_secim.json`](benchmarks/dogrulama_2026-12-12/alarm_oof_secim.json)) |
| Sağlık skoru (0–100) ve sağlık uyarısı | Zamana dayalı, aykırıya dayanıklı sürekli şiddet göstergesi + eğilim (puan/dk); kademeli düşüşte "sağlık uyarısı" | Eşikler yalnızca eğitim uçuşlarından; sağlam doğrulama uçuşunda yanlış uyarı 0. Sentetik kademeli bozulmada uyarı ilk alarmdan **sonra** geldi (geçişteki ilk ANOMALY 92,07 s, arıza karışımı %26,7; uyarı 94,89 s; geçiş başlamadan önce 24,49 s'de bir yanlış alarm epizodu da var); öncü süre iddia edilmez |
| Açıklanabilir alarm | Alarm anında: kararın en duyarlı olduğu sensör/eksen, model hangi frekans bandına dayanıyor, olay pencerenin neresinde; Türkçe tek cümle | Model, doğru tahmin edilen titreşim pencerelerinin %62,8'inde (1711/2726) ve normal pencerelerin %76,2'sinde (642/843) en çok 95–140 Hz'e (rotor bandı) dayanıyor; bu arızaya özgü bir imza değildir. Sentetik enjekte darbelerde (n=600) yön sinyal enerjisiyle %99,2, model örtmesiyle %40,3 doğru (şans %33) |
| Bilinmeyen örüntü | Modelin eğitimde görmediği örüntüler (bant enerjilerinde Mahalanobis + 4 pencere doğrulaması) | Sentetik gürültü patlamalarının %99,6'sı, tek eksen donmasının %76'sı yakalanıyor. CNN'in "normal" sandığı gürültü patlamalarının %98,8'i işaretleniyor |
| Sensör sağlığı | Donma, doyma, zaman boşluğu, geçersiz değer (kural); boştayken jiroskop sapma/kayma izleme | Sentetik bozulmalarda tüm sensör grubunun donması, doyma ve zaman boşluğu %100; tek eksen donmasını kural yakalamıyor (bilinmeyen örüntü katmanı %76). Jiroskop sapma/kayması sentetik testlerde %5 hata payıyla ölçülüyor |

### Genelleme

**Aynı İHA, görülmemiş motorlar (ADR-0020, LOMO, test kullanılmadı):** yukarıdaki "Genelleme çekincesi"; gerçek
veri F1 ortancası resmî tanımla 0,56, 2 sınıf görünümüyle 0,74. Hasar şiddeti başlığında LOMO ortancası 0,5724
(test 0,802 aralığın üst ucunda); şiddet başlığı uçuş kimliğinden ayrıştırılamadı (negatif kontrol: üç sağlam uçuş
gömmeden dengeli doğruluk 0,7219 ile ayrılıyor, şans 0,333; [`siddet_kontrolleri.json`](benchmarks/dogrulama_2026-12-12/siddet_kontrolleri.json)).

**İyileştirme denemesi (ADR-0021, ön kayıtlı, test kullanılmadı):** uçuş başına AdaBN, uçuş düzeyi artırım ve mixup
denendi; LOMO 2 sınıf ortancası 0,7399 → 0,3189 / 0,7342 / 0,7329. Üçü de önceden yazılan kuralı (+0,05) geçemedi, jüri
modeli değişmedi. Uçuş düzeyi artırım en kötü iki katı iyileştirdi (0,48 → 0,65, 0,56 → 0,62) ama ortancayı yükseltmedi
([`docs/adr/0021-generalisation-lomo.md`](docs/adr/0021-generalisation-lomo.md)).

**Başka bir drone (DronePropA, Quanser QDrone 2; ADR-0018 ve ADR-0019):** ön kayıtlı protokollerle, hiç eğitim ya da
ayar yapılmadan.
- İlk deney (ADR-0018; drone 1, hız SP1, 60 dosya): sınıflandırıcının pencere AUROC değeri 0,475 / 0,481 (IMU 1 /
  IMU 2), yani şans düzeyi; sağlam pencerelerin %57–72'si anomali sayıldı. Bu deneyde 1 kHz sinyal filtresiz
  zincirle 375 Hz'e indirilmişti (eğitimdeki uçuş kontrolcüsü süzgeci uygulanmadı).
- **Sensör zinciri eşlenmiş tekrar (ADR-0019; hız SP2 onay seti ve SP1):** eşlenmiş zincirde ivme AC RMS oranı
  UAV-FD'ye göre 0,78–0,90 × (ham zincirde 7–15 ×), yani girdi genliği eşlendi. Sınıflandırıcı yine başarısız:
  SP2 IMU 1 eşlenmiş zincir AUROC **0,449**; AdaBN tarzı yeniden standartlaştırmayla en fazla 0,580; tüm
  varyantlarda ≤ 0,60. **"Platform sınırı" yargısı korunuyor:** başarısızlık yalnızca eşlenmemiş zincirden gelmiyor.
- "Öğren ve izle" (etiketsiz, yeni platformda öğrenir): SP2'de pencere AUROC 0,74–0,90, SP1'de 0,58–0,66. SP2'deki
  yükseliş etiketsiz uyarlamanın kanıtı **sayılmaz**: değiştirilmemiş yöntem de SP2'de 0,846 veriyor, aynı yöntem
  SP1'de kuralı geçemiyor ve SP2'de arıza/oturum karışıklığı dışlanamıyor. Sabit eşikte arıza yakalama düşük (≤ %29).

İhtiyatlı okuma: sınıflandırıcı başka bir platforma taşınamaz; yeni platformda o platformun verisiyle uyarlama
gerekir. Kaynak: [`benchmarks/dis_dogrulama_dronepropa.json`](benchmarks/dis_dogrulama_dronepropa.json),
[`benchmarks/dis_dogrulama_dronepropa_v2.json`](benchmarks/dis_dogrulama_dronepropa_v2.json),
[ADR-0018](docs/adr/0018-external-validation-dronepropa.md), [ADR-0019](docs/adr/0019-external-validation-matched-chain.md).
Veri: DronePropA, CC BY 4.0 (atıf: "Takım ve lisans").

### Teşhis ve uyarlama (v2; ADR-0008 / ADR-0009, protokoller sonuçlardan önce yazıldı)

| Yetenek | Ne yapar | Doğrulama sonucu |
|---|---|---|
| Hasar şiddeti | Aynı çıkarımın `severity_logits` çıkışı: yok / hafif (%5 kanat hasarı) / ağır (%10). Çalışma zamanında 3 s zaman sabitiyle yumuşatılır ve yalnızca sınıflandırıcı `abnormal_vibration` derken raporlanır | Başlık türü doğrulamada seçildi (mlp32, val macro F1 0,818; bant enerjisi + lojistik regresyon referansı 0,583). Hiç görülmemiş M4 motorunda tek seferlik ön kayıtlı test: macro F1 **0,801** (n=682 gerçek pencere). `test-seti/` gerçek örnekleri: 0,802 CPU / 0,789 TIDL INT8 emülasyonu |
| Öğren ve izle (cihaz tabanı) | `learn` makinenin kendi normalini etiketsiz öğrenir (32 bant enerjisi özniteliği, Ledoit-Wolf kovaryans, Mahalanobis skoru, eşik = 99,5. yüzdelik × 1,5); `live --baseline` sapmayı `DEVICE_ANOMALY` epizotları olarak kaydeder (4 ardışık pencere). Sınıflandırıcının kararını değiştirmez | Öznitelik türü yalnızca eğitim uçuşlarında seçildi (bant enerjisi). Test (bir kez): diğer sağlam uçuşta yanlış alarm 0, pencere AUROC 0,937; sabit eşikte M4 arızalı uçuşlarda alarm süresi düşük (%5,8 / %2,4). Sentetik masa senaryosunda (60 s öğrenme) ×3 + 2× harmonik dengesizlik 5/5 tohumda 0,39 s'de, ×1,5 5/5'te yakalandı; ×1,25 yakalanmadı; değişiklik öncesi 10 dk'da yanlış alarm 0. **Oturumlar arası (ADR-0020 (c2), test dışı):** mevcut ×1,5 eşiği başka bir sağlam uçuşta 8,29 dk'da 22 yanlış alarm verdi; bütçeyi sağlayan ×2,0'da arızalı uçuşlarda alarm süresi 0,05'e düşüyor; kanıt biriktiren CUSUM aynı bütçede 0,27 (öneri, çalışma zamanı değişmedi). **Gerçek O1'de:** dinlenmede öğrenilen tabanla öz-test uyarımı 0,60–0,92 s'de yakalandı, dinlenmede yanlış cihaz-anomalisi bölümü 0 (sınıflandırıcı etiketi ise dinlenme pencerelerinin 105/530'unda `abnormal_vibration`; bu yüzden demo sinyali öğren-izle) |
| Güven kalibrasyonu | Sıcaklık ölçekleme (doğrulamada uyduruldu; ADR-0010). "%90 emin" çıktısının gerçekten ~%90 doğru olup olmadığını ölçer | Model az emin çıktı (T = 0,671). `test-seti/` ECE 0,061 → 0,016; sınıf kararları değişmez. Çalışma zamanı kararları kalibrasyonsuz olasılıkla doğrulandığı için şimdilik çevrimdışı analiz; `degerlendir.sh` ECE/Brier'i raporlar |
| Arızalı motorun konumu (araştırma) | "Hangi motor?" sorusu; yönü koruyan ayrı CNN, sabit montaj varsayımı (ADR-0011) | Şiddetler arası iki katta macro F1 0,703 / 0,420 (ort. 0,561; şans 0,20); önceden konan 0,6 eşiğinin altında, **ürüne eklenmedi** |
| Aşama aşama gecikme profili | `python -m tiny_aero profile --backend cpu`: ön işleme, çıkarım, sağlık, yenilik, spektrum, açıklama süreleri ayrı ayrı | Pencere başına **tüm boru hattı** 0,42 ms (geliştirme makinesi) / 1,48 ms (ARM64 sunucu) / **13,3 ms (gerçek O1, TIDL; CPU arka ucuyla 13,0 ms)**. Bütçe 85,3 ms. O1'de en pahalı aşamalar model değil izleme katmanları: yenilik 2,8 ms, spektrum 2,5 ms, doğrulama 1,9 ms, çıkarım 1,7 ms ([`profile_tidl.json`](benchmarks/o1_2026-12-11/oturum_olcumleri/profile_tidl.json)) |
| Canlı spektrogram | Pencere başına ivme ve jiroskop güç spektrumu (DC çıkarılmış, Hann, 48 bant, 0–187,5 Hz), en fazla 4 Hz'de `spectrum` kaydı; yalnızca gösterim, karar vermez | Birim testleri (sinüs doğru bantta); O1'de aşama profilinde ve canlı izlemede çalıştı (pencere başına 2,5 ms); gösterimin doğruluğu kartta ayrıca denetlenmedi |

### Ürün modu (ADR-0014; ARM64 konteynerde doğrulandı; servis + MAVLink gerçek O1'de 60 s denendi, systemd kartta kurulmadı)

| Yetenek | Ne yapar | Doğrulama |
|---|---|---|
| Gözetimsiz servis | `python -m tiny_aero serve --config deploy/config.example.json`: JSON yapılandırma, boyutla döndürülen kayıtlar, sensör/veri yolu hatasından artan beklemeyle kendiliğinden toparlanma, atomik `status.json`, SIGTERM ile temiz kapanış; systemd birimi `deploy/` altında (yalnızca kendi kartında) | Simüle veri yolu hatasında 1 yeniden başlatma ve yeni çalışma; döndürmede bozuk satır yok; ARM64'te SIGTERM → çıkış kodu 0 |
| MAVLink telemetrisi | İsteğe bağlı, pasif MAVLink v2 (HEARTBEAT 1 Hz, `TA_HLTH`/`TA_PANOM`/`TA_STATE`/`TA_DEV`/`TA_SEV` değerleri, durum değişiminde STATUSTEXT); yalnızca giden UDP, yalnızca standart kütüphane | pymavlink 2.4.50 ile bayt bayt aynı çerçeveler; servisten UDP üzerinden uçtan uca çözümleme; ARM64'te 15 s'de 15 HEARTBEAT. **Gerçek O1'de (TIDL, 60 s):** 679 pencere, yeniden başlama 0; yerel UDP alıcısı 1195 MAVLink v2 çerçevesi aldı, gönderim hatası 0 ([`servis_mavlink/`](benchmarks/o1_2026-12-11/README.md)). Uçuş kontrolcüsü ya da yer istasyonuyla denenmedi |
| Kalite kapısı | `bash scripts/quality_gate.sh`: test, lint, kabuk/JSON, resmî kontrol, gizlilik/sır taraması, model SHA256 bütünlüğü | Her commit öncesi |

Çevrimdışı pano (`python -m tiny_aero.dashboard`) bu katmanları gösterir ("Hasar şiddeti", "Öğren ve izle" ve
spektrogram kartları dahil); jüri değerlendirmesi panoya bağlı değildir.

Hızlandırıcılı ve yalnız CPU çalışmanın kart üzerindeki karşılaştırması yukarıda, "Hızlandırıcıda / CPU'da çalışan
kısım" altındadır (TIDL bu modelde hız ya da CPU kazancı sağlamıyor). Tüm ölçümler: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Demo videosu

Henüz çekilmedi. Bağlantı burada ve başvuru formunda paylaşılacak (30–90 s, tek çekim, kurgusuz). Çekimin
yapılacağı uzaktan erişim kartında ilk oturum 2026-12-11'de yapıldı; tüm demo akışı orada prova edildi (aşağıda).

**Nerede:** Takımın kendi kartı yok. Demo, organizatörün uzaktan erişim kartında çekilecek. Forumdaki resmî
geliştirici cevabı (2026-12-10, [/t/1049](https://community.t3gemstone.org/t/1049)): "Uzaktan erişimle demo
videosu çekmeye ilişkin herhangi bir kısıt bulunmamaktadır." Resmî "Uzaktan Erişim" ve "Katılım" sayfaları ise
demonun takımın kendi düzeneğiyle yapılacağını yazıyor ve bu cevap henüz SSS'ye eklenmedi. Takımın 2026-12-11
tarihli ek sorusu yanıt bekliyor. Takımın kararı: demo yanıttan bağımsız olarak uzaktan erişim kartında çekilir;
videonun açıklamasında ve ekranda bunun organizatörün uzaktan erişim kartı olduğu (/t/1049) ve uyarımın yapay
(sensör öz-testi) olduğu açıkça yazılır ([docs/BLOCKERS.md](docs/BLOCKERS.md) B9). Uzaktan erişim 2026-12-11'deki ilk
oturumla sağlandı (B1 kapandı); Edge AI paketi oturumda kuruldu ve kart bir kez yeniden başlatıldı. Oturum kuralları (randevu, `/home` kalıcılığı, kayıt) ve
organizatörün finalist takımlara O1 kartı verileceği bildirimi [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md) içindedir.

**Nasıl:** Uzaktaki karta dokunulamadığı için uyarım, kart üstü ICM-20948'in kendi **öz-testi** ile yapılır.
Sensör ölçüm elemanını kendisi saptırır; kart hareket etmez ve bu bir mekanik arıza değildir. Yedek olarak gerçek
akışa etiketli yazılım enjeksiyonu yapılabilir. İkisi de panoda büyük bir bantla adlandırılır
([ADR-0013](docs/adr/0013-remote-board-demo.md), [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md) §0).

**Video neyi gösterir, neyi göstermez:**
- Gösterir: gerçek ICM-20948 verisinin O1 üzerinde, TIDL hızlandırıcısında gerçek zamanlı işlendiğini (kimlik
  satırları, `TIDLExecutionProvider`, veri tazeliği); kartın dinlenme normalinden sapmanın "öğren ve izle"
  katmanınca saniyenin altında yakalanıp uyarım kapanınca sona erdiğini.
- Göstermez: gerçek mekanik arıza teşhisini. Öz-test sırasında sınıflandırıcının verdiği etiket bir İHA arızası
  teşhisi olarak yorumlanmamalıdır. Sınıflandırıcının başarımı yukarıdaki test seti sonuçlarıdır.
- **Gerçek O1'de ölçülen (2026-12-11):** öz-test tepkisi ivmede 442,8 / 436,8 / 532,5 mg (x / y / z), jiroskopta
  111,2 / 130,8 / 150,7 dps; gürültü std ~1,2 mg ve ~0,09 dps, yani tepki gürültünün yüzlerce katı (kart dışı
  simülasyonun varsayılan 100 mg'ı gerçeğin ~4–5 katı altındaydı). Bu yüzden yazılım enjeksiyonu yedeğine gerek
  kalmadı. TIDL + öz-test provasında cihaz anomalisi 8 Hz kare dalgada 0,92 s'de, 3 Hz'de 0,60 s'de yakalandı ve
  uyarım kapanınca 0,63 / 0,88 s'de bitti; dinlenmede yanlış cihaz-anomalisi bölümü 0 (sınıflandırıcı etiketi ise dinlenme pencerelerinin 105/530'unda `abnormal_vibration`; bu yüzden demo sinyali öğren-izle). 50 ms'lik tek darbe, 6 ardışık pencere
  isteyen alarm kuralı (ADR-0016) yüzünden beklendiği gibi yakalanmadı. `demo_remote.sh` panoyla denendi: kaynak
  `icm20948-spi+selftest`, CANLI, uyarım açılınca "CİHAZ ANOMALİSİ"
  ([`benchmarks/o1_2026-12-11/`](benchmarks/o1_2026-12-11/README.md) §5–§6).
- Henüz bilinmeyen: kartı gösteren bir kamera olup olmadığı. Fiziksel titreşim ya da darbe uzaktan verilemez.

**Test verisinin avantaj sağlamadığının kanıtı:**
- Bölme uçuş bazlıdır: test uçuşları (NO_FAULT5, NO_FAULT6, M4 motoru) eğitimde ve doğrulamada hiç yoktur;
  bölme hash'leri `model/manifest.json` → `extra.dataset_sha256`'dadır.
- Test örnekleri model eğitilmeden önce sabitlenmiş tohumlarla seçildi; seçim kuralları sonuçlardan önce
  yazıldı (ADR-0006/0007).
- Test verisine yapılan her erişim tarihiyle kayıtlıdır: dondurmadan önceki tek erişim (elenmiş E03 modeli,
  uyumluluk denemesi) ve sonraki ön kayıtlı tek çalıştırmalar (final, şiddet, cihaz tabanı, olay düzeyi, alarm
  kalıcılığı) ile dondurulmuş modelin gerçek O1'de resmî betikle çalıştırılması. ADR-0019 ve ADR-0020 test
  verisine dokunmadı. Hiçbiri model ya da eşik seçiminde kullanılmadı ([docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)
  erişim kaydı).
- Videodaki canlı sensör akışı modelin hiç görmediği yeni veridir.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. Geliştiricinin aynı adı taşıyan önceki kişisel "Tiny-Aero" çalışması yalnızca
kavramsal referans olarak kullanıldı; kod, model ya da veri alınmadı.

**Özgün katkılar** (literatürde ilk olma iddiası yoktur; bu projede tasarlanıp ölçülenler):
- Kart üstü IMU için 375 Hz'de çalışan, tamamı (14/14 düğüm) TIDL'ye derlenen küçük bir CNN ve aynı çıkarımda
  ek maliyetsiz **hasar şiddeti** başlığı (ADR-0008).
- **Uçuş bazlı ayrımın** pencere bazlı ayrıma göre başarımı ne kadar şişirdiğinin deneyle gösterilmesi
  (0,946 → 0,641 RF; 0,959 → 0,775 CNN).
- Montaja dayanıklılığın önceden yazılmış bir kuralla model seçimine katılması (ADR-0007).
- Makinenin normalini etiketsiz öğrenen **"öğren ve izle"** katmanı (ADR-0009) ve modelin üzerinde sağlık,
  açıklama, bilinmeyen örüntü katmanları; hepsinin doğrulama protokolleri sonuçlardan önce yazıldı.
- Kartı olmayan bir katılımcı için uzaktan erişim kartında dürüst bir demo: sensörün **kendi öz-testiyle**
  uyarım, kod düzeyinde zorunlu etiketleme ve otomatik prova (ADR-0013).
- Başarısız ya da eşik altı kalan ön kayıtlı denemelerin de raporlanması: arızalı motor konumu (ADR-0011, eşik
  altı), "n pencerenin k'sı" oylamalı alarm (ADR-0017, fayda yok, test koşulmadı), alarm kalıcılığı takası
  (ADR-0016, hafif hasarda 4,7–4,9 s gecikme), başka bir drone'a sıfır atış aktarım (ADR-0018 ve zinciri eşlenmiş
  ADR-0019, şans düzeyi), test başlığının bir-motor-dışarıda aralığın üstünde kalması ve (6, 3) alarm kuralının
  katlar dışında saatte yüzlerce yanlış alarm vermesi (ADR-0020).
- Gerçek O1'deki olumsuz bulguların da raporlanması: bu küçük modelde TIDL CPU'dan hızlı değil ve CPU yükünü
  azaltmıyor; yoklamalı okuma 15 dakikada pencerelerin %2,4'ünü geçersiz kılıyor.

## Kullanılan yapay zekâ araçları

Geliştirmede **Claude (Anthropic), Claude Code** kodlama ve araştırma asistanı olarak kullanıldı: kod yazımı,
deneylerin düzenlenmesi ve koşturulması, kod incelemesi ve dokümantasyon. Raporlanan tüm sayılar gerçekten
çalıştırılmış betiklerin çıktılarından gelir: final test [`benchmarks/final_test_2026-12-09/`](benchmarks/final_test_2026-12-09/)
ve v2 yeniden koşusu [`benchmarks/final_test_2026-12-10_v2/`](benchmarks/final_test_2026-12-10_v2/),
doğrulama tarafı [`benchmarks/dogrulama_2026-12-09/`](benchmarks/dogrulama_2026-12-09/README.md) (yerel `runs/`
klasöründen `training/collect_results.py` ile toplanmış özetler) ve [`benchmarks/dogrulama_2026-12-12/`](benchmarks/dogrulama_2026-12-12/README.md),
gerçek O1 ölçümleri [`benchmarks/o1_2026-12-11/`](benchmarks/o1_2026-12-11/README.md), ayrıntı `docs/EXPERIMENTS.md`.

## Takım ve lisans

- **Takım:** 0rce
- **Takım Kaptanı:** sametyilmaztemel
- **Üyeler:** sametyilmaztemel
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  UAV-FD veri seti (A. Baldini, L. D'Alleva, R. Felicetti, F. Ferracuti, A. Freddi, A. Monteriù, ICUAS 2023;
  doi:10.5281/zenodo.7648996, **CC BY 4.0**; `test-seti/` bu veriden türetilmiştir ve CC BY 4.0'a tabidir) ·
  ONNX Runtime (MIT) · NumPy (BSD-3) · PyTorch (BSD-3, yalnızca eğitim) · scikit-learn ve SciPy (BSD-3,
  yalnızca eğitim/baseline) · ONNX (Apache-2.0, yalnızca dışa aktarma/derleme) · TI edgeai-tidl-tools (TI Text File
  License; yalnızca TI cihazlarında kullanım) ve tidl_tools ikilileri (TI lisansı); ikisi de yalnızca derlemede ·
  t3gemstone/examples `imu` (Apache-2.0, yalnızca register dizisi referansı; kod kopyalanmadı) ·
  DronePropA veri seti (Ismail, Elshaar, Abdallah, Quan; Data in Brief 60 (2025) 111589;
  doi:10.17632/ftdyxrr3c5.1, **CC BY 4.0**; yalnızca sıfır atış dış doğrulama için, repoda kopyası yok).
  Ayrıntı: [docs/THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md).

### Belgeler

[Mimari](docs/ARCHITECTURE.md) · [Uyumluluk matrisi](docs/COMPETITION_COMPLIANCE.md) ·
[Veri kartı](docs/DATASET_CARD.md) · [Model kartı](docs/MODEL_CARD.md) · [Deneyler](docs/EXPERIMENTS.md) ·
[Ölçümler](docs/BENCHMARKS.md) · [Yeniden üretim](docs/REPRODUCIBILITY.md) ·
[O1'e dağıtım](docs/GEMSTONE_DEPLOYMENT.md) · [Sensör](docs/SENSOR_INTEGRATION.md) · [Testler](docs/TESTING.md) ·
[Sınırlamalar](docs/LIMITATIONS.md) · [Güvenlik](docs/SECURITY.md) · [Demo](docs/DEMO_GUIDE.md) ·
[Teslim listesi](docs/SUBMISSION_CHECKLIST.md) · [Engeller](docs/BLOCKERS.md) · [ADR](docs/adr/README.md) ·
[**Teknik rapor (PDF)**](docs/TEKNIK_RAPOR.pdf)
