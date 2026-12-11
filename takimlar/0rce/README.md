# Tiny-Aero Edge AI

T3 Gemstone O1'in kart üstü ICM-20948 IMU'sundan gelen 6 eksenli ivme/açısal hız verisini, tamamen kart
üzerinde çalışmak üzere tasarlanmış ve sıfırdan eğitilmiş küçük bir zamansal CNN (TinyMotionNet, ONNX'te 24 bin
parametre) ile **normal / anormal mekanik titreşim / darbe** olarak sınıflandıran, titreşim varsa **hasar şiddetini**
(yok / hafif / ağır) aynı çıkarımda tahmin eden ve bunun üzerine sürekli **sağlık skoru, açıklanabilir alarm,
bilinmeyen örüntü tespiti, sensör sağlığı, canlı spektrogram ve "öğren ve izle"** (makinenin kendi normalini
etiketsiz öğrenip ondan sapmayı izleme) katmanları ekleyen, internet gerektirmeyen sistem sağlığı izleme
uygulaması.

> **Durum:** Yazılım hazır. Gerçek O1 üzerinde doğrulama ve demo videosu donanım erişimi bekliyor
> ([docs/BLOCKERS.md](docs/BLOCKERS.md)). Aşağıdaki sonuçlar O1 dışındaki ortamlarda ölçülmüştür ve her
> tabloda ortam açıkça yazılmıştır.

## Problem ve kullanım senaryosu

İnsansız hava araçlarında, robotlarda ve döner makinelerde pervane/rotor hasarı, dengesizlik ve darbeler
önce titreşim örüntüsünde görünür. Tiny-Aero bu örüntüyü **pasif olarak** izler. Kontrol komutu üretmez,
aktüatör sürmez; yalnızca anomali olasılığı, olay durumu (NORMAL / SUSPECTED_ANOMALY / ANOMALY /
SENSOR_INVALID / UNKNOWN / DEGRADED) ve yapılandırılmış olay kaydı üretir.

Uçta çalışmanın gerekçesi:
- **Gecikme:** 375 Hz akışta her 85 ms'de bir pencere değerlendirilir. Buluta gidip gelme bu döngüye sığmaz.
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
- **Demo düzeneği:** Uzaktan erişim kartı masada hareketsiz durur; karta dokunulamaz. Uyarım kart üstü IMU'nun
  öz-testiyle ya da etiketli yazılım enjeksiyonuyla yapılır ([ADR-0013](docs/adr/0013-remote-board-demo.md),
  [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md) §0). Kendi kartı olan bir kurulum için fan/masa akışı aynı belgenin
  §2–§4 bölümlerindedir.

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum (requirements.txt, apt.txt, varsa model dosyalarının indirilmesi ve kurulum.sh)
# requirements.txt ve apt.txt bilerek boştur: çalışma zamanı yalnızca Python 3.10 standart kütüphanesi,
# numpy ve referans ortamdaki TI onnxruntime'ı (TIDLExecutionProvider) kullanır. pip ile onnxruntime
# kurmak TI paketini gölgeleyeceği için yapılmaz (docs/adr/0001). Model ve TIDL artefaktları repodadır.
# (numpy'nin referans imajda bulunduğu kartta doğrulanacak; docs/BLOCKERS.md B4)
git clone https://github.com/sametyilmaztemel/challenge-01.git && cd challenge-01
python3 olcum/kontrol.py --takim 0rce

# Uygulamayı çalıştırma (kart üstü IMU ile canlı izleme; hızlandırıcı root ister)
sudo su
source /opt/t3-edgeai-env
cd takimlar/0rce
PYTHONPATH=src python3 -m tiny_aero info                                # TIDLExecutionProvider listede mi?
PYTHONPATH=src python3 -m tiny_aero live --backend tidl --log /tmp/canli.jsonl
#   isteğe bağlı çevrimdışı pano: PYTHONPATH=src python3 -m tiny_aero.dashboard --log /tmp/canli.jsonl
#   tek komutla canlı izleme + pano: sudo bash scripts/demo.sh (docs/DEMO_GUIDE.md)
#   tüm kart doğrulama ölçümleri tek komutla: sudo bash scripts/board_day.sh → benchmarks/o1_<tarih>/ (ADR-0012)
#   uzaktan erişim kartında demo: sudo bash scripts/demo_remote.sh + bash scripts/stimulus.sh square 8 (ADR-0013)
#   uzaktan oturum (1 saat, temiz imaj): sudo bash scripts/remote_session.sh → ölçüm + demo provası + sonuç paketi
# Öğren ve izle (ADR-0009): makine normal çalışırken 60 s öğren, sonra tabanla canlı izle
PYTHONPATH=src python3 -m tiny_aero learn --seconds 60 --backend tidl          # → device_baseline.json
PYTHONPATH=src python3 -m tiny_aero live --backend tidl --baseline device_baseline.json --log /tmp/canli.jsonl

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim 0rce
```

Diğer komutlar: `replay --input kayit.csv` (kayıtlı veri), `record --out kayit.csv --label normal`
(kart üstü ham kayıt), `benchmark --backend tidl` (gecikme ölçümü). Canlı kaynak her zaman `icm20948-spi`,
kayıt oynatma `csv-replay:<dosya>` olarak etiketlenir; ikisi asla karıştırılmaz. Pano yalnızca `icm20948`
ile başlayan kaynağı CANLI gösterir (izin listesi); oynatma ve sentetik akış hiçbir zaman CANLI görünmez.
`learn` çok sessiz makinelerde boşta kapısına takılırsa `--ignore-idle-gate` ile çalıştırılabilir.

**Backend politikası (ADR-0005):** `degerlendir.sh` önce TIDL'yi dener. TIDL kullanılamazsa, örneğin artefakt
ya da firmware uyumsuzluğunda, CPU'ya geçer. Bu geçiş stderr'e, `sonuc_meta.json`'a ve
`ek_metrikler.tidl_aktif=0` alanına açıkça yazılır; sessiz geri dönüş yoktur. Yalnızca TIDL ile çalıştırmak
için: `TINY_AERO_BACKEND=tidl`. TIDL etkin olduğunda aynı pencereler FP32 CPU ile de çalıştırılır ve uyum
oranı (`tidl_cpu_argmax_uyumu`) raporlanır. Bu oran INT8 çıktısının FP32 referansla tutarlılığını gösterir.
Hızlandırıcı kullanımının kanıtı: `sonuc_meta.json` → `backend.session_providers` içinde
`TIDLExecutionProvider`, 14/14 düğümlü `allowedNode.txt` ve sıfırdan büyük `tidl_cpu_max_logit_farki`.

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
- **Başarım metriği ve gerekçesi:** **Macro F1.** Anomali sınıflarının her biri, normal sınıfla aynı ağırlıkta
  sayılır. Gerçek kullanımda anomaliler azınlıktadır ve kaçırılan bir anomali (false negative) yanlış alarmdan
  pahalıdır; yalnızca doğruluk (accuracy) yüksek sınıf payını ödüllendirip azınlık sınıftaki hatayı gizler.
  Darbe sınıfı yarı sentetik olduğu için `ek_metrikler.gercek_veri_macro_f1`, yalnızca gerçek veride
  (normal ↔ titreşim) ayrıca raporlanır. Balanced accuracy, anomali duyarlılığı ve yanlış alarm oranı da
  `ek_metrikler` içindedir.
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

  Kart üzerindeki gerçek bölümleme ve gecikme henüz ölçülmedi (BLOCKED). Sentetik "masada duran kart"
  vekilinde model tek başına pencereleri titreşim olarak sınıflar; durağan durumda NORMAL kararı modelden
  değil kural tabanlı boşta kapısından gelir ve çıktıda `idle` olarak ayrıca etiketlenir
  ([docs/LIMITATIONS.md](docs/LIMITATIONS.md)).
- **Hazır model kullanıldıysa:** Kullanılmadı; model sıfırdan eğitildi.

## Sonuçlar

Resmî betikle (`olcum/calistir.py`) `test-seti/` üzerinde elde edilen sonuçlar. Test seti, model seçimi
tamamlanıp model dondurulduktan sonra değerlendirildi (aynı dondurulmuş model, iki backend); test sonucu
hiçbir seçim ya da eşik kararında kullanılmadı. Öncesindeki tek erişim (seçilmemiş E03 modeli, uyumluluk
denemesi) [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) erişim kaydındadır. Çıktılar
[`benchmarks/final_test_2026-12-09/`](benchmarks/final_test_2026-12-09/) (ortam açıklaması `olcum_ortami`
alanı sonradan eklenmiştir). Şiddet satırları ve v2 yeniden koşusu:
[`benchmarks/final_test_2026-12-10_v2/`](benchmarks/final_test_2026-12-10_v2/).

| | ARM64 sunucu, Ubuntu 22.04 konteyner, resmî `calistir.py`, internetsiz, CPU FP32 | x86 sunucu, TI TIDL 11_00_06_00 **emülasyonu**, INT8 | **T3 Gemstone O1** |
|---|---|---|---|
| Macro F1 (3 sınıf) | **0,9500** | **0,9499** | kartta ölçülecek |
| Gerçek veri macro F1 (normal ↔ titreşim) | 0,9249 | 0,9249 | kartta ölçülecek |
| Hasar şiddeti macro F1 (yok / hafif / ağır; 320 gerçek örnek, v2) | 0,802 | 0,789 | kartta ölçülecek |
| Hasar şiddeti doğruluk (320 gerçek örnek, v2) | 0,834 | 0,825 | kartta ölçülecek |
| FPS | 8614 | (emülasyon, anlamsız) | kartta ölçülecek |
| Gecikme ortalama / p95 (ms) | 0,092 / 0,111 | (emülasyon, anlamsız) | kartta ölçülecek |

- Sınıf bazında F1 (CPU): normal 0,927, titreşim 0,923, darbe 1,000. Karışıklık matrisi: normal 153/7/0,
  titreşim 17/143/0, darbe 0/0/160.
- **FP32 ↔ INT8:** macro F1 farkı ≈0,00005 (0,005 yüzde puanı); pencere bazında argmax uyumu 0,983. 8-bit kuantalama başarımı korudu.
- **v2 (çok çıkışlı) model:** resmî betik 2026-12-10'da v2 ile yeniden çalıştırıldı (ARM64 CPU `basarili`).
  Sınıflandırma sonucu değişmedi (macro F1 0,949951 CPU / 0,949904 TIDL emülasyonu); üç çıkışın tek çıkarımda
  hesaplandığı bu koşuda FPS 7662, gecikme ort. / p95 0,102 / 0,124 ms. Şiddet etiketleri `etiketler.csv` →
  `grup` sütunundaki uçuş kimliğinden türetilir; yarı sentetik darbe örnekleri şiddete katılmaz. Şiddette
  INT8 kaybı sınıflandırmadan büyüktür (0,802 → 0,789; [docs/LIMITATIONS.md](docs/LIMITATIONS.md)).
- **Kaynak kullanımı (ARM64 CPU, 1 iş parçacığı):** tepe RSS 45–47 MB. 20 dakikalık sentetik akış (450.000
  örnek, 14.059 pencere) üç modda koşturuldu; bellek sabit kaldı, örnek kaybı ya da kuyruk taşması olmadı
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
ve doğrulama aynı kodu kullanır. Tüm sayılar doğrulama verisinden ve gerçek uçuş akışlarından gelir
([docs/EXPERIMENTS.md](docs/EXPERIMENTS.md#sistem-sağlığı-katmanı-test-seti-kullanılmadı)).

| Katman | Ne yapar | Doğrulama sonucu |
|---|---|---|
| Olay durum makinesi | Histerezisli NORMAL / ŞÜPHELİ / ANOMALİ / SENSÖR GEÇERSİZ / BİLİNMEYEN | Arızalı doğrulama uçuşlarında akış başlar başlamaz (ilk 2 pencere, 0,42 s) ANOMALY; arıza uçuş boyunca mevcut olduğundan bu bir tespit gecikmesi değildir. Sağlam doğrulama uçuşunda 43 s'de 1 yanlış alarm epizodu |
| Sağlık skoru (0–100) ve sağlık uyarısı | Zamana dayalı, aykırıya dayanıklı sürekli şiddet göstergesi + eğilim (puan/dk); kademeli düşüşte "sağlık uyarısı" | Eşikler yalnızca eğitim uçuşlarından; sağlam doğrulama uçuşunda yanlış uyarı 0. Sentetik kademeli bozulmada uyarı ilk alarmdan **sonra** geldi (ilk ANOMALY 92,07 s, arıza karışımı %26,7; uyarı 94,89 s); öncü süre iddia edilmez |
| Açıklanabilir alarm | Alarm anında: kararın en duyarlı olduğu sensör/eksen, model hangi frekans bandına dayanıyor, olay pencerenin neresinde; Türkçe tek cümle | Model, doğru tahmin edilen titreşim pencerelerinin %62,8'inde (1711/2726) ve normal pencerelerin %76,2'sinde (642/843) en çok 95–140 Hz'e (rotor bandı) dayanıyor; bu arızaya özgü bir imza değildir. Sentetik enjekte darbelerde (n=600) yön sinyal enerjisiyle %99,2, model örtmesiyle %40,3 doğru (şans %33) |
| Bilinmeyen örüntü | Modelin eğitimde görmediği örüntüler (bant enerjilerinde Mahalanobis + 4 pencere doğrulaması) | Sentetik gürültü patlamalarının %99,6'sı, tek eksen donmasının %76'sı yakalanıyor. CNN'in "normal" sandığı gürültü patlamalarının %98,8'i işaretleniyor |
| Sensör sağlığı | Donma, doyma, zaman boşluğu, geçersiz değer (kural); boştayken jiroskop sapma/kayma izleme | Sentetik bozulmalarda tüm sensör grubunun donması, doyma ve zaman boşluğu %100; tek eksen donmasını kural yakalamıyor (bilinmeyen örüntü katmanı %76). Jiroskop sapma/kayması sentetik testlerde %5 hata payıyla ölçülüyor |

### Teşhis ve uyarlama (v2; ADR-0008 / ADR-0009, protokoller sonuçlardan önce yazıldı)

| Yetenek | Ne yapar | Doğrulama sonucu |
|---|---|---|
| Hasar şiddeti | Aynı çıkarımın `severity_logits` çıkışı: yok / hafif (%5 kanat hasarı) / ağır (%10). Çalışma zamanında 3 s zaman sabitiyle yumuşatılır ve yalnızca sınıflandırıcı `abnormal_vibration` derken raporlanır | Başlık türü doğrulamada seçildi (mlp32, val macro F1 0,818; bant enerjisi + lojistik regresyon referansı 0,583). Hiç görülmemiş M4 motorunda tek seferlik ön kayıtlı test: macro F1 **0,801** (n=682 gerçek pencere). `test-seti/` gerçek örnekleri: 0,802 CPU / 0,789 TIDL INT8 emülasyonu |
| Öğren ve izle (cihaz tabanı) | `learn` makinenin kendi normalini etiketsiz öğrenir (32 bant enerjisi özniteliği, Ledoit-Wolf kovaryans, Mahalanobis skoru, eşik = 99,5. yüzdelik × 1,5); `live --baseline` sapmayı `DEVICE_ANOMALY` epizotları olarak kaydeder (4 ardışık pencere). Sınıflandırıcının kararını değiştirmez | Öznitelik türü yalnızca eğitim uçuşlarında seçildi (bant enerjisi). Test (bir kez): diğer sağlam uçuşta yanlış alarm 0, pencere AUROC 0,937; sabit eşikte M4 arızalı uçuşlarda alarm süresi düşük (%5,8 / %2,4). Sentetik masa senaryosunda (60 s öğrenme) ×3 + 2× harmonik dengesizlik 5/5 tohumda 0,39 s'de, ×1,5 5/5'te yakalandı; ×1,25 yakalanmadı; değişiklik öncesi 10 dk'da yanlış alarm 0 |
| Güven kalibrasyonu | Sıcaklık ölçekleme (doğrulamada uyduruldu; ADR-0010). "%90 emin" çıktısının gerçekten ~%90 doğru olup olmadığını ölçer | Model az emin çıktı (T = 0,671). `test-seti/` ECE 0,061 → 0,016; sınıf kararları değişmez. Çalışma zamanı kararları kalibrasyonsuz olasılıkla doğrulandığı için şimdilik çevrimdışı analiz; `degerlendir.sh` ECE/Brier'i raporlar |
| Arızalı motorun konumu (araştırma) | "Hangi motor?" sorusu; yönü koruyan ayrı CNN, sabit montaj varsayımı (ADR-0011) | Şiddetler arası iki katta macro F1 0,703 / 0,420 (ort. 0,561; şans 0,20); önceden konan 0,6 eşiğinin altında, **ürüne eklenmedi** |
| Aşama aşama gecikme profili | `python -m tiny_aero profile`: ön işleme, çıkarım, sağlık, yenilik, spektrum, açıklama süreleri ayrı ayrı | Pencere başına toplam 0,42 ms (geliştirme makinesi) / 1,48 ms (ARM64 sunucu); bütçe 85,3 ms. Kartta TIDL ile ölçülecek |
| Canlı spektrogram | Pencere başına ivme ve jiroskop güç spektrumu (DC çıkarılmış, Hann, 48 bant, 0–187,5 Hz), en fazla 4 Hz'de `spectrum` kaydı; yalnızca gösterim, karar vermez | Birim testleri (sinüs doğru bantta); kartta doğrulanmadı |

Çevrimdışı pano (`python -m tiny_aero.dashboard`) bu katmanları gösterir ("Hasar şiddeti", "Öğren ve izle" ve
spektrogram kartları dahil); jüri değerlendirmesi panoya bağlı değildir.

Hızlandırıcılı ve yalnız CPU çalışmanın kart üzerindeki karşılaştırması (hız kazanımı, doğruluk farkı) kart
erişimiyle birlikte eklenecektir. Ölçüm kategorileri: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Demo videosu

Henüz çekilmedi. Bağlantı burada ve başvuru formunda paylaşılacak.

Takımın kendi kartı yok. Demo, organizatörün ücretsiz uzaktan erişim kartında çekilecek; forumdaki resmî cevaba
göre bunun bir kısıtı yok ([/t/1049](https://community.t3gemstone.org/t/1049)). Resmî "Uzaktan Erişim" ve
"Katılım" sayfaları ise hâlâ demonun takımın kendi düzeneğiyle çekileceğini yazıyor ve forum cevabı henüz SSS'ye
eklenmedi; organizatörden yazılı teyit istenecek ([docs/BLOCKERS.md](docs/BLOCKERS.md) B9). Uzaktaki karta dokunulamadığı
için uyarım, kart üstü ICM-20948'in kendi **öz-testi** ile yapılır: sensör ölçüm elemanını kendisi saptırır,
kart hareket etmez. Yedek olarak gerçek akışa etiketli yazılım enjeksiyonu yapılabilir. İkisi de panoda büyük
bir bantla adlandırılır ve fiziksel arıza diye sunulmaz ([ADR-0013](docs/adr/0013-remote-board-demo.md)).
Demonun ana sinyali, kartın dinlenme normalinden sapmayı izleyen "öğren ve izle" katmanıdır. Çekim planı:
[docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md) §0. Test setindeki uçuş verileri eğitimde kullanılmamıştır.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. Aynı temadaki daha önceki kişisel bir çalışma yalnızca kavramsal
referans olarak kullanıldı; kod, model ya da veri alınmadı.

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
  t3gemstone/examples `imu` (Apache-2.0, yalnızca register dizisi referansı; kod kopyalanmadı).
  Ayrıntı: [docs/THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md).

### Belgeler

[Mimari](docs/ARCHITECTURE.md) · [Uyumluluk matrisi](docs/COMPETITION_COMPLIANCE.md) ·
[Veri kartı](docs/DATASET_CARD.md) · [Model kartı](docs/MODEL_CARD.md) · [Deneyler](docs/EXPERIMENTS.md) ·
[Ölçümler](docs/BENCHMARKS.md) · [Yeniden üretim](docs/REPRODUCIBILITY.md) ·
[O1'e dağıtım](docs/GEMSTONE_DEPLOYMENT.md) · [Sensör](docs/SENSOR_INTEGRATION.md) · [Testler](docs/TESTING.md) ·
[Sınırlamalar](docs/LIMITATIONS.md) · [Güvenlik](docs/SECURITY.md) · [Demo](docs/DEMO_GUIDE.md) ·
[Teslim listesi](docs/SUBMISSION_CHECKLIST.md) · [Engeller](docs/BLOCKERS.md) · [ADR](docs/adr/README.md)
