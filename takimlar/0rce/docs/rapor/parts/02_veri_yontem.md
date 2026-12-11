## 2. Veri ve deney düzeni

### 2.1 UAV-FD veri seti

Eğitim ve değerlendirme verisi, gerçek bir hexarotor ve ArduPilot uçuş yazılımıyla toplanmış UAV-FD (UAV Fault Dataset) veri setinden türetilmiştir (Baldini vd., ICUAS 2023; Zenodo doi:10.5281/zenodo.7648996; lisans CC BY 4.0) (`docs/DATASET_CARD.md` §1). Veri setinde 18 uçuş vardır: altı arızasız uçuş (`NO_FAULT1`–`NO_FAULT6`) ve m numaralı motorda %5 ya da %10 kırık pervane kanadı içeren on iki arızalı uçuş (`FAULT_M{1..6}_{5,10}`). Kullanılan kanallar IMU ivmesi (`AccX/Y/Z`, m/s²) ve açısal hızıdır (`GyrX/Y/Z`, rad/s); ESC `RPM` yalnızca havada olma tespiti için okunur. IMU mesajları yaklaşık 387 Hz'de ve düzensiz zaman damgasıyla kaydedilmiştir; kayıt öncesinde ArduPilot alçak geçiren süzgeçleri (ivme 20 Hz, jiroskop 46 Hz) uygulanmıştır (`docs/DATASET_CARD.md` §1).

Üç sınıf kullanılır: `normal` (arızasız uçuşun havadaki bölümü), `abnormal_vibration` (kırık kanadın yarattığı titreşim; uçuş düzeyinde etiket) ve `impact_or_shock`. İlk iki sınıf gerçek veridir; darbe sınıfı **yarı sentetiktir** (§2.2). Sensör ve veri arızaları (donma, doyma, zaman boşluğu vb.) model sınıfı değildir; kural tabanlı doğrulayıcı tarafından ayrı raporlanır ve birincil metriğe katılmaz (`docs/DATASET_CARD.md` §2).

Ön işleme `training/prepare_data.py` ile deterministiktir (`docs/DATASET_CARD.md` §4):

1. Altı motorun RPM medyanı 3000'i aştığı ilk ve son örnekten içeri doğru ±3 s kırpılarak havadaki bölüm alınır.
2. 50 ms'den uzun zaman boşluklarında kayıt parçalara bölünür; pencereler boşluk üzerinden dikilmez.
3. Kenar örtüşmesini önlemek için önce 0,45 × hedef hız kesimli 31 dokulu FIR süzgeç, ardından düzgün ızgaraya doğrusal enterpolasyon uygulanır; seçilen hedef hız 375 Hz'dir (§2.4).
4. Veri, kanal sırası `ax, ay, az, gx, gy, gz` olan 128 örneklik pencerelere (375 Hz'de 0,341 s) bölünür. Normalizasyon istatistikleri yalnızca train bölmesinden hesaplanır.

### 2.2 Uçuş düzeyinde ayrım ve sızıntı önleme

Ayrım pencere düzeyinde değil **uçuş düzeyindedir** ve herhangi bir model eğitilmeden önce yapılandırma dosyasında sabitlenmiştir (`training/configs/dataset.json`, `_comment`; 375 Hz varyantı aynı ayrımı ve tohumları kullanır, `training/configs/dataset_375hz.json`). Tek revizyon (`_revision_1`, 2026-12-09) da eğitimden önce, yalnızca test penceresi sayısını artırmak için yapılmıştır; NO_FAULT5 teste, NO_FAULT4 doğrulamaya alınmıştır (`docs/DATASET_CARD.md` §3.1). Test motoru (M4) eğitimde ve doğrulamada hiç görülmez.

| Bölme | Uçuşlar | IMU | normal | titreşim | darbe | Toplam | x+y SHA256 (ilk 16) |
|---|---|---|---|---|---|---|---|
| train (diskte) | NO_FAULT1–3; FAULT_M1, M2, M5, M6 (%5, %10) | 0, 1, 2 | 3273 | 10737 | 0 | 14010 | `b4da604961015db9` |
| train (eğitimde) | aynı | 0, 1, 2 | 3273 | 10737 | 7003 | 21013 | — |
| val | NO_FAULT4; FAULT_M3 (%5, %10) | 0, 1, 2 | 954 | 2932 | 1942 | 5828 | `1852b97012096466` |
| test (tam bölme) | NO_FAULT5, NO_FAULT6; FAULT_M4 (%5, %10) | yalnızca 0 | 342 | 340 | 340 | 1022 | `5066c6e4b0a4d4a3` |
| `test-seti/` (repoda) | test bölmesinden | yalnızca 0 | 160 | 160 | 160 | 480 | dosya başına `etiketler.csv` |

*Tablo kaynakları: pencere sayıları `docs/DATASET_CARD.md` §5 (375 Hz); hash'ler `docs/REPRODUCIBILITY.md` §2 (train/val ayrıca `model/manifest.json` → `extra.dataset_sha256`; test hash'i manifestte yoktur). Train/val stride 64, test stride 128 (`training/configs/dataset_375hz.json`).*

Repodaki `test-seti/`, tam test bölmesinden sınıf başına 160 örnek olacak biçimde sabit tohumla (`test_subsample` 303) rastgele seçilmiştir; iyi tahmin edilen örnekler seçilmemiştir (`docs/adr/0002-test-set-format.md`). Her örneğin kaynak uçuşu (`grup`), kaynak türü ve SHA256 değeri `test-seti/etiketler.csv` içindedir; uçuş dağılımı fault-m4-10 131, no-fault6 126, fault-m4-5 114, no-fault5 109'dur (`docs/DATASET_CARD.md` §5). Test uçuşlarının train/val kümesiyle kesişiminin boş olduğu ve 480 dosyanın hash'lerinin tuttuğu bir betikle denetlenir (`docs/DATASET_CARD.md` §3).

Diğer sızıntı önlemleri (`docs/DATASET_CARD.md` §3): bir uçuşun bütün IMU örnekleri aynı bölmededir ve bölmeler arası kesişim `prepare_data.py` ile `train.py` içinde `assert` ile denetlenir; model seçimi yalnızca doğrulama macro F1 ile yapılır ve `train.py` test bölmesini yüklemez. Test setine yapılan erişimler bir dürüstlük günlüğünde kayıt altına alınmıştır (`docs/EXPERIMENTS.md`, "Test seti erişim kaydı").

**Yarı sentetik darbe.** `inject_impact` fonksiyonu 1 kHz'de yarım sinüs darbe (3–25 ms, 1,5–8 g, rastgele yön), isteğe bağlı sönümlü 15–40 Hz yapısal salınım ve bağlı jiroskop tepkisi (0,3–3 rad/s) üretir; sinyal kayıttaki kart üstü süzgeçleri taklit edecek şekilde süzülüp hedef hızda örneklenerek gerçek bir pencereye eklenir (`docs/DATASET_CARD.md` §4.4). Darbe pencereleri yalnızca aynı bölmenin gerçek pencerelerinden üretilir: train darbeleri eğitim başında train pencerelerinden (havuz tohumu `seed + 1000`), val ve test darbeleri sırasıyla tohum 101 ve 202 ile kendi bölmelerinden. Bu nedenle eğitimde görülen darbeler ile test darbeleri aynı üreteçten gelir, ancak hiçbir taban penceresini paylaşmaz. Test setinde 160 darbe örneğinin 66'sının taban penceresi, sette gerçek (normal/titreşim) örnek olarak da yer alır; 480 örnekte 414 ayrı taban penceresi vardır (`docs/DATASET_CARD.md` §4.4). Bu tekrar test bölmesinin içinde kalır, fakat darbe sınıfının sonucu iyimser olabilir; gerçek çarpışma kayıtlarına genelleme kanıtlanmamıştır (`docs/DATASET_CARD.md` §8).

### 2.3 Metrikler ve macro F1 seçimi

Birincil metrik **macro F1**'dir. Train bölmesinde titreşim pencereleri normalin yaklaşık 3,3 katıdır (`docs/DATASET_CARD.md` §5); doğruluk ya da ağırlıklı F1 çoğunluk sınıfını öne çıkarabilir. Macro F1 her sınıfa eşit ağırlık verdiği için normal ↔ titreşim ayrımındaki zayıflığı gizlemez. Eğitimde ayrıca sınıf ağırlıklı çapraz entropi kullanılır.

Darbe sınıfı yarı sentetik olduğu için yalnızca gerçek sınıflar (normal ve titreşim, 320 örnek) üzerinden **gerçek veri macro F1** ayrıca raporlanır. Ek metrikler resmî `sonuc.json` dosyasına yazılır (`benchmarks/final_test_2026-12-10_v2/arm64_cpu_calistir_sonuc.json` → `ek_metrikler`):

| Metrik | Tanım | Değer (test, ARM64 sunucu, CPU FP32; O1 değil) |
|---|---|---|
| Macro F1 | Üç sınıf F1 ortalaması | 0,950 |
| Gerçek veri macro F1 | Yalnızca normal ve titreşim örnekleri | 0,925 |
| Anomali duyarlılığı | Titreşim + darbe örneklerinden anomali olarak tahmin edilenlerin oranı | 0,947 |
| Yanlış alarm oranı (FPR) | Normal örneklerden anomali olarak tahmin edilenlerin oranı | 0,044 |
| ECE | Beklenen kalibrasyon hatası (ham → sıcaklık ölçekli) | 0,061 → 0,016 |

Sıcaklık ölçeklemesinin parametresi (T = 0,671) yalnızca doğrulama bölmesinde uydurulmuştur; sınıf kararlarını değiştirmez (`docs/EXPERIMENTS.md`, "Güven kalibrasyonu"). Bu bölümdeki test değerleri yöntem tanımı için örnek olarak verilmiştir; sonuçların ayrıntılı tartışması ilgili bölümdedir. Bu tablodaki değerler O1 dışındadır; aynı metrikler gerçek O1'de TIDL ile de ölçülmüştür (Bölüm 4.1, 4.8).

### 2.4 Örnekleme hızı seçimi (100 Hz ve 375 Hz)

Örnekleme hızı, aynı uçuş ayrımı, tohum ve TinyMotionNet yapılandırmasıyla (E03) yalnızca **doğrulama** bölmesinde karşılaştırılmıştır. Üç tohum ortalamasıyla val macro F1 100 Hz'de 0,686 ± 0,004, 375 Hz'de 0,982 ± 0,004'tür (`docs/EXPERIMENTS.md`, E-RATE; `benchmarks/dogrulama_2026-12-09/deneyler_dogrulama_ozeti.json`). En büyük fark normal sınıfındadır: tek tohumda (seed 1) normal F1 100 Hz'de 0,316, 375 Hz'de 0,957; titreşim F1 sırasıyla 0,751 ve 0,986'dır (`docs/DATASET_CARD.md` §6).

Olası açıklama fizikseldir: rotorun 1× frekansı yaklaşık 100–108 Hz'dir (ESC ≈ 6000–6500 rpm) ve kırık kanadın yarattığı dengesizlik bu bileşeni değiştirir; 100 Hz örneklemede Nyquist sınırı 50 Hz olduğundan bu bileşen kenar örtüşmesi önleyici süzgeçle bastırılır (`docs/EXPERIMENTS.md`, E-RATE). Bu bir hipotezdir; ayrıca ablasyonla kanıtlanmamıştır.

375 Hz'in ikinci gerekçesi donanım uyumudur: ICM-20948, DLPF etkinken `ODR = 1125 / (1 + div)` ile çalışır ve `div = 2` için tam olarak 375 Hz verir; böylece kart üstü sensör, eğitim hızıyla yeniden örnekleme gerekmeden okunabilir (`docs/SENSOR_INTEGRATION.md`). Bu yapılandırma gerçek O1'de çalıştırılmış ve 375,0 Hz ölçülmüştür (`benchmarks/o1_2026-12-11/imu_ilk_okuma.txt`). Seçim 375 Hz'dir ve `test-seti/` bu yapılandırmayla üretilmiştir (`docs/DATASET_CARD.md` §6). Şekil 1, 100 Hz CNN'i (R100) 375 Hz CNN varyantları ve RandomForest ile aynı doğrulama bölmesinde karşılaştırır.

![Doğrulama bölmesinde yöntemlerin macro F1 karşılaştırması](rapor/yontem_karsilastirma.png)

*Şekil 1: Doğrulama macro F1 değerleri: 100 Hz CNN (R100), RandomForest (84 öznitelik) ve 375 Hz TinyMotionNet varyantları (E03, E04, E08yfw); CNN'ler 3 tohum ortalaması, yalnızca doğrulama bölmesi (`benchmarks/dogrulama_2026-12-09/deneyler_dogrulama_ozeti.json`, `hipotezler_h2_h5.json`).*
