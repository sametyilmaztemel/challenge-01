# Tiny-Aero Edge AI

Tiny-Aero, internet gerektirmeyen bir sistem sağlığı izleme uygulamasıdır. T3 Gemstone O1'in kart üstü
ICM-20948 IMU'sundan gelen 6 eksenli ivme ve açısal hız verisini tamamen kart üzerinde işler.

- Sıfırdan eğitilmiş küçük bir zamansal CNN (TinyMotionNet, ONNX'te 24 bin parametre) her pencereyi
  **normal / anormal mekanik titreşim / darbe** olarak sınıflandırır ve titreşim varsa aynı çıkarımda
  **hasar şiddetini** (yok / hafif / ağır) tahmin eder.
- Modelin üzerinde **sağlık skoru, açıklanabilir alarm, bilinmeyen örüntü tespiti, sensör sağlığı, canlı
  spektrogram ve "öğren ve izle"** (makinenin kendi normalini etiketsiz öğrenip sapmayı izleme) katmanları çalışır.

## Bir bakışta

**Test seti (480 pencere, dondurulmuş v2 model, O1 dışı):** gerçek veri macro F1 **0,925** · 3 sınıf macro F1 0,950 (darbe sınıfı yarı sentetik, üst sınır) · INT8 emülasyonu ↔ FP32 karar uyumu 0,983 · hasar şiddeti macro F1 0,802 ([kaynak](benchmarks/final_test_2026-12-10_v2/)).

| Kanıtlandı (ARM64 / x86 sunucu) | Yalnızca emülasyon ya da simülasyon | Kartta bekliyor (O1) |
|---|---|---|
| Resmî `calistir.py` ARM64'te `basarili`; CPU model çıkarımı 0,103 ms; 20 dk akış testi; otomatik testler | TIDL 14/14 düğüm (x86 derleyici raporu) ve INT8 uyumu; uzaktan öz-test demo akışı | TIDL'nin kartta çalışması ve C7x gecikmesi; `basarili` ve numpy; canlı IMU, `/dev/spidev0.3`, root; öz-test büyüklüğü; demo videosu |

**En önemli 3 sınırlama:** (1) başka bir drone'a eğitimsiz aktarım şans düzeyinde (AUROC 0,48); bu deney eğitimdeki sensör zincirine değil filtresiz 1 kHz zincire dayanıyordu, eşlenmiş yeniden test (ADR-0019) planlanıyor; (2) darbe sınıfı yarı sentetik; (3) hareketsiz kartta NORMAL kararı modelden değil, kural tabanlı boşta kapısından gelir.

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
- **Kaynak:** Model 98 KB'lık bir ONNX dosyası. x86 derleyici raporuna göre (TIDL 11_00_06_00) grafiğin
  tamamı (14/14 düğüm) tek bir TIDL alt-grafı olarak C7x/MMA'ya atanır; kart üstünde henüz çalıştırılmadı.
  Önişleme, durum makinesi ve sağlık katmanları CPU'dadır.

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A / J722S).
- **Sensör:** Kart üstü **InvenSense ICM-20948** 9 eksenli IMU; ivmeölçer ve jiroskop kullanılır. Bağlantı
  SPI, kullanıcı alanından `/dev/spidev0.3` (SPI mode 3, ≤ 7 MHz). Harici çevre birimi gerekmez.
- **Sensör ayarı:** ±8 g, ±2000 °/s, ODR = 1125/(1+2) = **375 Hz**. DLPF ivmede 23,9 Hz, jiroskopta 51,2 Hz;
  bu bantlar eğitim verisindeki uçuş kontrolcüsü filtrelerine (20 Hz / 46 Hz) yakın seçilmiştir; filtre
  türleri farklıdır. Modelin dayandığı ~100 Hz bileşeni her iki zincirde de durdurma bandındadır; kartta
  doğrulanmadı ([docs/SENSOR_INTEGRATION.md](docs/SENSOR_INTEGRATION.md)). `live` komutu ODR bölücüsünü
  `manifest.sample_rate_hz` değerinden türetir.
- **Montaj varsayımı:** Kart düz durur. Düzlem içindeki açı serbesttir, kart ters de takılabilir (ADR-0007).
- **Demo düzeneği:** Takımın kendi kartı yok; demo organizatörün uzaktan erişim kartında yapılacak. Karta
  dokunulamadığı için uyarım kart üstü IMU'nun öz-testiyle ya da etiketli yazılım enjeksiyonuyla verilir
  ([ADR-0013](docs/adr/0013-remote-board-demo.md), [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md) §0). Kartın fiziksel
  yerleşimi (kamera olup olmadığı dahil) ilk oturumda öğrenilecek. Kart temin edilirse fan/masa akışı da hazırdır
  (aynı belge, §2–§4).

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
Hızlandırıcı kullanımının kanıtı kartta alınacaktır: `sonuc_meta.json` → `backend.session_providers` içinde
`TIDLExecutionProvider`, `ek_metrikler.tidl_aktif=1` ve 14/14 düğümlü `allowedNode.txt`. (`tidl_cpu_max_logit_farki`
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

  | Nerede (derleyici raporuna göre; kartta doğrulanmadı) | Ne |
  |---|---|
  | C7x/MMA (TIDL, 1 alt-graf) | ONNX grafiğinin **14/14 düğümü**: 3× Conv(+ReLU füzyonu), 2× MaxPool, GlobalAveragePool, Flatten, sınıflandırma Gemm(96→3), şiddet başlığı Gemm(96→32)–ReLU–Gemm(32→3); `embedding` çıkışı da aynı alt-graftan gelir |
  | ARM Cortex-A53 CPU | SPI sensör okuma (ayrı iş parçacığı), halka tampon/pencereleme, kural tabanlı doğrulayıcı, ivme DC çıkarımı + normalizasyon, softmax, UNKNOWN eşiği ve boşta kapısı, olay durum makinesi, şiddet yumuşatma, sağlık/bilinmeyen örüntü katmanları, cihaz tabanı ("öğren ve izle") skoru, spektrum hesabı, JSONL kayıt |

  Kart üzerindeki gerçek bölümleme ve gecikme henüz ölçülmedi (kart erişimi bekleniyor).

  **Önemli sınırlama:** Sentetik "masada duran kart" vekilinde model tek başına pencereleri titreşim olarak
  sınıflar. Hareketsiz kartta NORMAL kararı modelden değil, kural tabanlı boşta kapısından gelir ve çıktıda
  `idle` olarak ayrıca etiketlenir ([docs/LIMITATIONS.md](docs/LIMITATIONS.md)). Uzaktan demonun ana sinyalinin
  sınıflandırıcı değil "öğren ve izle" olmasının nedeni budur (aşağıda "Demo videosu"). Uzak kartın ortamındaki
  titreşim (fan, raf) boşta kapısının eşiğini aşarsa hareketsiz kartta bile sınıflandırıcı yolu anomali
  gösterebilir; bu marj kartta henüz ölçülmedi.
- **Hazır model kullanıldıysa:** Kullanılmadı; model sıfırdan eğitildi.

## Sonuçlar

Resmî betikle (`olcum/calistir.py`) `test-seti/` üzerinde, teslim edilen v2 modeliyle elde edilen sonuçlar.
Test seti, model seçimi tamamlanıp model dondurulduktan sonra değerlendirildi (aynı dondurulmuş model, iki
backend); test sonucu hiçbir seçim ya da eşik kararında kullanılmadı. Test verisine yapılan **tüm** erişimler
(dondurmadan önceki E03 uyumluluk denemesi dahil) tarihleriyle [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)
erişim kaydındadır. Çıktılar: [`benchmarks/final_test_2026-12-10_v2/`](benchmarks/final_test_2026-12-10_v2/)
(ilk final koşusu, v1: [`benchmarks/final_test_2026-12-09/`](benchmarks/final_test_2026-12-09/); ortam
açıklaması `olcum_ortami` alanı sonradan eklenmiştir).

| | ARM64 sunucu, Ubuntu 22.04 konteyner, resmî `calistir.py`, internetsiz, CPU FP32 | x86 sunucu, TI TIDL 11_00_06_00 **emülasyonu**, INT8 | **T3 Gemstone O1** |
|---|---|---|---|
| **Gerçek veri macro F1** (normal ↔ titreşim; yalnızca gerçek uçuş verisi) | **0,9249** | **0,9249** | kartta ölçülecek |
| Macro F1 (3 sınıf; resmî `metrik_degeri`; darbe yarı sentetik) | **0,9500** | **0,9499** | kartta ölçülecek |
| Hasar şiddeti macro F1 (yok / hafif / ağır; 320 gerçek örnek) | 0,802 | 0,789 | kartta ölçülecek |
| Hasar şiddeti doğruluk (320 gerçek örnek) | 0,834 | 0,825 | kartta ölçülecek |
| FPS (yalnızca model çıkarımı) | 7600 | 422 (emülasyon süresi; C7x hızı değildir) | kartta ölçülecek |
| Gecikme ortalama / p95 (ms; yalnızca model çıkarımı) | 0,103 / 0,124 | 2,31 / 2,81 (emülasyon süresi; C7x hızı değildir) | kartta ölçülecek |

- **Belirsizlik:** 3 sınıf doğruluk 456/480 = 0,950 (Wilson %95 GA 0,927–0,966); titreşim duyarlılığı 143/160
  (0,836–0,933). Pencereler örtüşür ve yalnızca 4 test uçuşundan gelir; gerçek belirsizlik bundan geniştir
  ([`benchmarks/guven_araliklari.json`](benchmarks/guven_araliklari.json)).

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

### Bilimsel bulgular (doğrulama verisi; ayrıntı ve komutlar [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md))

Ham çıktılar: [`benchmarks/dogrulama_2026-12-09/`](benchmarks/dogrulama_2026-12-09/README.md).

| Soru | Bulgu |
|---|---|
| Örnekleme hızı | 100 Hz'de val macro F1 0,686 ± 0,004, 375 Hz'de 0,982 ± 0,004 (E03 yapılandırması). Rotorun 1× bileşeni ≈100–108 Hz'dedir (ESC ≈6000–6500 rpm); 100 Hz'de (Nyquist 50 Hz) kaybolur. |
| Küçük CNN ↔ klasik yöntemler | TinyMotionNet 0,98 (E03, yönelim artırımsız) / 0,919 (seçilen E08yfw, montaja dayanıklı model) ↔ en iyi klasik (RandomForest, 6 eksen × 14 = 84 öznitelik) 0,847; eşik kuralları ≤ 0,652; IsolationForest ikili 0,30 |
| Çok eksen ↔ alt kümeler | RandomForest ile: 6 eksen 0,847 > yalnız ivme 0,826 > tek eksen 0,766 > yalnız jiroskop 0,728 |
| Uçuş bazlı ↔ rastgele pencere bölme | Rastgele bölme başarımı şişiriyor (ikili görev, test dışı 14 uçuşta 5 katlı çapraz doğrulama, havuzlanmış katlar dışı tahmin): RF 0,946 → 0,641, küçük CNN (8-16-32) 0,959 → 0,775. Bu yüzden tüm sonuçlar uçuş bazlı ayrımla raporlanır. |
| Yönelim dayanıklılığı | İlk model (E03) temiz 0,98 iken ters montajda 0,17'ye düşüyordu. Seçilen model temiz 0,919 / ters 0,914 / düzlem içi + ters 0,915 (3 tohum). Düz montajda daha yüksek skorlu E05dc (0,987) önceden yazılan dayanıklılık kuralını geçemediği için seçilmedi. |

### Sistem sağlığı katmanı (model üzerinde; kartta CPU'da çalışacak, doğrulama O1 dışında yapıldı)

Model her pencereye bir sınıf verir. `src/tiny_aero/monitor.py` bunu bir izleme ürününe çevirir; çalışma zamanı
ve doğrulama aynı kodu kullanır. Sayılar çoğunlukla doğrulama verisinden, gerçek uçuş akışlarından ve
sentetik senaryolardan gelir. **İstisnalar** (bu ve sonraki tabloda): olay düzeyi satırı (ADR-0015/0016) ve öğren-izle testi
(ADR-0009) gerçek test uçuşlarında ön kayıtlı tek çalıştırmadır; her erişim
[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) erişim kaydındadır.

| Katman | Ne yapar | Doğrulama sonucu |
|---|---|---|
| Olay durum makinesi | Histerezisli NORMAL / SUSPECTED_ANOMALY / ANOMALY / SENSOR_INVALID / UNKNOWN / DEGRADED. Varsayılan: ANOMALY'ye girmek için 6 ardışık pencere, çıkmak için 3 (ADR-0016) | Güncel varsayılanın olay düzeyi sonuçları bir alt satırdadır. (Geçmiş: önceki 2 pencerelik ayar sağlam doğrulama uçuşunda 43 s'de 1 yanlış alarm epizodu vermişti; `izleme_gercek_ucus_akislari.json`) |
| Olay düzeyi (ADR-0015/0016, gerçek test uçuşları, tek çalıştırma) | Sahada önemli olan: sağlam makinede yanlış alarm sıklığı, arıza başlangıcının tespit süresi. Alarm kalıcılığı (ANOMALY için 6 ardışık pencere) yalnızca eğitim/doğrulamayla seçildi | Eski ayar (2 pencere): tespit 4/4, ≤0,52 s ama sağlam uçuşlarda 117 s'de 8 yanlış alarm. **Yeni varsayılan:** 3 yanlış alarm (%1,1 süre; tam Poisson %95 GA 0,62–8,77 olay, yani saatte ≈19–269), tespit 4/4; ağır hasarda 0,66–0,77 s, hafif hasarda 4,7–4,9 s. Takas açıkça raporlanır |
| Sağlık skoru (0–100) ve sağlık uyarısı | Zamana dayalı, aykırıya dayanıklı sürekli şiddet göstergesi + eğilim (puan/dk); kademeli düşüşte "sağlık uyarısı" | Eşikler yalnızca eğitim uçuşlarından; sağlam doğrulama uçuşunda yanlış uyarı 0. Sentetik kademeli bozulmada uyarı ilk alarmdan **sonra** geldi (geçişteki ilk ANOMALY 92,07 s, arıza karışımı %26,7; uyarı 94,89 s; geçiş başlamadan önce 24,49 s'de bir yanlış alarm epizodu da var); öncü süre iddia edilmez |
| Açıklanabilir alarm | Alarm anında: kararın en duyarlı olduğu sensör/eksen, model hangi frekans bandına dayanıyor, olay pencerenin neresinde; Türkçe tek cümle | Model, doğru tahmin edilen titreşim pencerelerinin %62,8'inde (1711/2726) ve normal pencerelerin %76,2'sinde (642/843) en çok 95–140 Hz'e (rotor bandı) dayanıyor; bu arızaya özgü bir imza değildir. Sentetik enjekte darbelerde (n=600) yön sinyal enerjisiyle %99,2, model örtmesiyle %40,3 doğru (şans %33) |
| Bilinmeyen örüntü | Modelin eğitimde görmediği örüntüler (bant enerjilerinde Mahalanobis + 4 pencere doğrulaması) | Sentetik gürültü patlamalarının %99,6'sı, tek eksen donmasının %76'sı yakalanıyor. CNN'in "normal" sandığı gürültü patlamalarının %98,8'i işaretleniyor |
| Sensör sağlığı | Donma, doyma, zaman boşluğu, geçersiz değer (kural); boştayken jiroskop sapma/kayma izleme | Sentetik bozulmalarda tüm sensör grubunun donması, doyma ve zaman boşluğu %100; tek eksen donmasını kural yakalamıyor (bilinmeyen örüntü katmanı %76). Jiroskop sapma/kayması sentetik testlerde %5 hata payıyla ölçülüyor |

### Genelleme: başka bir drone'da dış doğrulama (ADR-0018)

Ön kayıtlı protokolle, hiç eğitim ya da ayar yapılmadan başka bir dört rotorlu araçta (DronePropA, Quanser
QDrone 2; kenar kesiği, çatlak, yüzey kesiği; drone 1, hız SP1, 60 uçuş dosyası) çalıştırıldı:
- sınıflandırıcının pencere AUROC değeri 0,475 / 0,481 (IMU 1 / IMU 2), yani şans düzeyi; sağlam pencerelerin
  %57–72'si anomali sayıldı;
- etiketsiz "öğren ve izle" katmanının AUROC değeri 0,58–0,59 (şansın biraz üstünde, zayıf).

**Çekince:** Bu deneyde DronePropA'nın 1 kHz IMU sinyali yalnızca kenar örtüşmesi süzgeciyle 375 Hz'e indirildi.
Eğitim verisindeki uçuş kontrolcüsü alçak geçiren süzgeci (ivme 20 Hz, jiroskop 46 Hz) ya da kartın DLPF'si
uygulanmadı. Yani model eğitim ve dağıtım zincirine değil, **filtresiz 1 kHz zincire** bakıyordu; sonuç "platform
farkı" ile "girdi zinciri farkı"nı ayıramaz. Sensör zinciri eşlenmiş bir yeniden test
(ADR-0019) **planlanıyor**; ön kaydı henüz repoda yok, sonucu yok. O zamana kadar ihtiyatlı okuma şudur: model başka bir
platforma doğrudan taşınamaz, yeni platformda uyarlama gerekir. Kaynak:
[`benchmarks/dis_dogrulama_dronepropa.json`](benchmarks/dis_dogrulama_dronepropa.json),
[ADR-0018](docs/adr/0018-external-validation-dronepropa.md). Veri: DronePropA, CC BY 4.0 (atıf: "Takım ve lisans").

### Teşhis ve uyarlama (v2; ADR-0008 / ADR-0009, protokoller sonuçlardan önce yazıldı)

| Yetenek | Ne yapar | Doğrulama sonucu |
|---|---|---|
| Hasar şiddeti | Aynı çıkarımın `severity_logits` çıkışı: yok / hafif (%5 kanat hasarı) / ağır (%10). Çalışma zamanında 3 s zaman sabitiyle yumuşatılır ve yalnızca sınıflandırıcı `abnormal_vibration` derken raporlanır | Başlık türü doğrulamada seçildi (mlp32, val macro F1 0,818; bant enerjisi + lojistik regresyon referansı 0,583). Hiç görülmemiş M4 motorunda tek seferlik ön kayıtlı test: macro F1 **0,801** (n=682 gerçek pencere). `test-seti/` gerçek örnekleri: 0,802 CPU / 0,789 TIDL INT8 emülasyonu |
| Öğren ve izle (cihaz tabanı) | `learn` makinenin kendi normalini etiketsiz öğrenir (32 bant enerjisi özniteliği, Ledoit-Wolf kovaryans, Mahalanobis skoru, eşik = 99,5. yüzdelik × 1,5); `live --baseline` sapmayı `DEVICE_ANOMALY` epizotları olarak kaydeder (4 ardışık pencere). Sınıflandırıcının kararını değiştirmez | Öznitelik türü yalnızca eğitim uçuşlarında seçildi (bant enerjisi). Test (bir kez): diğer sağlam uçuşta yanlış alarm 0, pencere AUROC 0,937; sabit eşikte M4 arızalı uçuşlarda alarm süresi düşük (%5,8 / %2,4). Sentetik masa senaryosunda (60 s öğrenme) ×3 + 2× harmonik dengesizlik 5/5 tohumda 0,39 s'de, ×1,5 5/5'te yakalandı; ×1,25 yakalanmadı; değişiklik öncesi 10 dk'da yanlış alarm 0 |
| Güven kalibrasyonu | Sıcaklık ölçekleme (doğrulamada uyduruldu; ADR-0010). "%90 emin" çıktısının gerçekten ~%90 doğru olup olmadığını ölçer | Model az emin çıktı (T = 0,671). `test-seti/` ECE 0,061 → 0,016; sınıf kararları değişmez. Çalışma zamanı kararları kalibrasyonsuz olasılıkla doğrulandığı için şimdilik çevrimdışı analiz; `degerlendir.sh` ECE/Brier'i raporlar |
| Arızalı motorun konumu (araştırma) | "Hangi motor?" sorusu; yönü koruyan ayrı CNN, sabit montaj varsayımı (ADR-0011) | Şiddetler arası iki katta macro F1 0,703 / 0,420 (ort. 0,561; şans 0,20); önceden konan 0,6 eşiğinin altında, **ürüne eklenmedi** |
| Aşama aşama gecikme profili | `python -m tiny_aero profile --backend cpu`: ön işleme, çıkarım, sağlık, yenilik, spektrum, açıklama süreleri ayrı ayrı | Pencere başına **tüm boru hattı** 0,42 ms (geliştirme makinesi) / 1,48 ms (ARM64 sunucu); "Sonuçlar" tablosundaki 0,103 ms yalnızca model çıkarımıdır. Bütçe 85,3 ms. Kartta TIDL ile ölçülecek |
| Canlı spektrogram | Pencere başına ivme ve jiroskop güç spektrumu (DC çıkarılmış, Hann, 48 bant, 0–187,5 Hz), en fazla 4 Hz'de `spectrum` kaydı; yalnızca gösterim, karar vermez | Birim testleri (sinüs doğru bantta); kartta doğrulanmadı |

### Ürün modu (ADR-0014; ARM64 konteynerde doğrulandı, kartta denenmedi)

| Yetenek | Ne yapar | Doğrulama |
|---|---|---|
| Gözetimsiz servis | `python -m tiny_aero serve --config deploy/config.example.json`: JSON yapılandırma, boyutla döndürülen kayıtlar, sensör/veri yolu hatasından artan beklemeyle kendiliğinden toparlanma, atomik `status.json`, SIGTERM ile temiz kapanış; systemd birimi `deploy/` altında (yalnızca kendi kartında) | Simüle veri yolu hatasında 1 yeniden başlatma ve yeni çalışma; döndürmede bozuk satır yok; ARM64'te SIGTERM → çıkış kodu 0 |
| MAVLink telemetrisi | İsteğe bağlı, pasif MAVLink v2 (HEARTBEAT 1 Hz, `TA_HLTH`/`TA_PANOM`/`TA_STATE`/`TA_DEV`/`TA_SEV` değerleri, durum değişiminde STATUSTEXT); yalnızca giden UDP, yalnızca standart kütüphane | pymavlink 2.4.50 ile bayt bayt aynı çerçeveler; servisten UDP üzerinden uçtan uca çözümleme; ARM64'te 15 s'de 15 HEARTBEAT |
| Kalite kapısı | `bash scripts/quality_gate.sh`: test, lint, kabuk/JSON, resmî kontrol, gizlilik/sır taraması, model SHA256 bütünlüğü | Her commit öncesi |

Çevrimdışı pano (`python -m tiny_aero.dashboard`) bu katmanları gösterir ("Hasar şiddeti", "Öğren ve izle" ve
spektrogram kartları dahil); jüri değerlendirmesi panoya bağlı değildir.

Hızlandırıcılı ve yalnız CPU çalışmanın kart üzerindeki karşılaştırması (hız kazanımı, doğruluk farkı) kart
erişimiyle birlikte eklenecektir. Ölçüm kategorileri: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Demo videosu

Henüz çekilmedi. Bağlantı burada ve başvuru formunda paylaşılacak (30–90 s, tek çekim, kurgusuz).

**Nerede:** Takımın kendi kartı yok. Demo, organizatörün uzaktan erişim kartında çekilecek. Forumdaki resmî
geliştirici cevabı (2026-12-10, [/t/1049](https://community.t3gemstone.org/t/1049)): "Uzaktan erişimle demo
videosu çekmeye ilişkin herhangi bir kısıt bulunmamaktadır." Resmî "Uzaktan Erişim" ve "Katılım" sayfaları ise
demonun takımın kendi düzeneğiyle yapılacağını yazıyor ve bu cevap henüz SSS'ye eklenmedi. Takımın 2026-12-11
tarihli ek sorusu yanıt bekliyor. Takımın kararı: demo yanıttan bağımsız olarak uzaktan erişim kartında çekilir;
videonun açıklamasında ve ekranda bunun organizatörün uzaktan erişim kartı olduğu (/t/1049) ve uyarımın yapay
(sensör öz-testi) olduğu açıkça yazılır ([docs/BLOCKERS.md](docs/BLOCKERS.md) B9). Erişim sistemi 2026-12-11'de
açıldı; hesap onayı ve randevu bekleniyor (B1). Oturum kuralları (randevu, `/home` kalıcılığı, kayıt) ve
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
- Henüz bilinmeyen: öz-test tepkisinin büyüklüğü (veri sayfası değer vermiyor; ilk oturumda ölçülecek) ve kartı
  gösteren bir kamera olup olmadığı. Akış şu an yalnızca simülasyonda denendi
  (`benchmarks/dogrulama_2026-12-09/uzaktan_demo_simulasyon.json`).

**Test verisinin avantaj sağlamadığının kanıtı:**
- Bölme uçuş bazlıdır: test uçuşları (NO_FAULT5, NO_FAULT6, M4 motoru) eğitimde ve doğrulamada hiç yoktur;
  bölme hash'leri `model/manifest.json` → `extra.dataset_sha256`'dadır.
- Test örnekleri model eğitilmeden önce sabitlenmiş tohumlarla seçildi; seçim kuralları sonuçlardan önce
  yazıldı (ADR-0006/0007).
- Test verisine yapılan her erişim tarihiyle kayıtlıdır: dondurmadan önceki tek erişim (elenmiş E03 modeli,
  uyumluluk denemesi) ve sonraki ön kayıtlı tek çalıştırmalar (final, şiddet, cihaz tabanı, olay düzeyi, alarm
  kalıcılığı). Hiçbiri model ya da eşik seçiminde kullanılmadı ([docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)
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
  (ADR-0016, hafif hasarda 4,7–4,9 s gecikme) ve başka bir drone'a sıfır atış aktarım (ADR-0018, şans düzeyi).

## Kullanılan yapay zekâ araçları

Geliştirmede **Claude (Anthropic), Claude Code** kodlama ve araştırma asistanı olarak kullanıldı: kod yazımı,
deneylerin düzenlenmesi ve koşturulması, kod incelemesi ve dokümantasyon. Raporlanan tüm sayılar gerçekten
çalıştırılmış betiklerin çıktılarından gelir: final test [`benchmarks/final_test_2026-12-09/`](benchmarks/final_test_2026-12-09/)
ve v2 yeniden koşusu [`benchmarks/final_test_2026-12-10_v2/`](benchmarks/final_test_2026-12-10_v2/),
doğrulama tarafı [`benchmarks/dogrulama_2026-12-09/`](benchmarks/dogrulama_2026-12-09/README.md) (yerel `runs/`
klasöründen `training/collect_results.py` ile toplanmış özetler), ayrıntı `docs/EXPERIMENTS.md`.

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
