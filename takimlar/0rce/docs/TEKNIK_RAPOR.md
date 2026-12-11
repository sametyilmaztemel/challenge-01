<div class="baslik">

# Tiny-Aero Edge AI: Teknik Rapor

<div class="alt">T3 Gemstone Challenge 2026, Edge AI — Takım 0rce. Belge sürümü: kaynak bölümleri değiştiren son commit a73cdf4; derleme tarihi 2026-12-12.</div>

</div>

<div class="not">Gerçek T3 Gemstone O1 ölçümleri (2026-12-11, uzaktan erişim kartı) yalnızca "O1" diye belirtilen tablo ve bölümlerdedir (benchmarks/o1_2026-12-11/); diğer tüm sonuçlar O1 dışındadır (ARM64 sunucu konteyneri, x86 TIDL emülasyonu, simülasyon). Ölçüm ortamı her tabloda ve figürde yazılıdır. Her sayının kaynağı repodaki ham dosyadır.</div>

## 1. Özet ve giriş

**Özet.** Bu çalışma, T3 Gemstone O1 (TI AM67A) kartının üzerindeki ICM-20948 IMU'sundan gelen 6 eksenli ivme ve
açısal hız verisinde mekanik titreşim ve darbe anomalilerini tamamen kart üzerinde tespit etmeyi amaçlar. Sistem
pasiftir: kontrol komutu üretmez, yalnızca olay durumu ve kayıt üretir. Yöntem olarak 375 Hz'de 128 örneklik
pencereler üzerinde çalışan, sıfırdan eğitilmiş küçük bir zamansal CNN (TinyMotionNet, ONNX'te 24.254 parametre;
`model/manifest.json`) kullanılmış ve TIDL derleyicisiyle INT8'e derlenmiştir. Modelin üzerinde sağlık skoru,
açıklama, bilinmeyen örüntü ve "öğren ve izle" katmanları çalışır. Eğitim ve değerlendirme, gerçek altı rotorlu
İHA uçuşlarından oluşan UAV-FD veri setinde uçuş bazlı bölmeyle yapılmıştır; darbe pencereleri ise gerçek
pencerelere modellenmiş şok eklenerek üretilmiştir (yarı sentetik). Dondurulmuş model test setinde, ARM64
sunucuda CPU FP32 ile 3 sınıflı macro F1 0,950 vermiştir (`benchmarks/final_test_2026-12-10_v2/arm64_cpu_calistir_sonuc.json`).
Darbe sınıfı yarı sentetik olduğundan, yalnızca gerçek uçuş verisinden oluşan normal ↔ titreşim alt kümesindeki
macro F1 0,925 ana sonuçla birlikte ve öncelikli olarak raporlanır (aynı dosya). x86 TIDL INT8 emülasyonunda macro F1 0,9499 ve
FP32 ile argmax uyumu 0,983'tür (`benchmarks/final_test_2026-12-10_v2/x86_tidl_emulasyon_sonuc.json`).
Sistem 2026-12-11'de organizatörün uzaktan erişim laboratuvarındaki **gerçek bir O1 kartında** çalıştırılmıştır:
resmî `olcum/calistir.py` TIDL etkin (`tidl_aktif` 1) olarak `basarili` vermiş, macro F1 0,9499, gerçek veri macro
F1 0,9249, model çıkarımı ortalama 1,47 ms olmuştur (`benchmarks/o1_2026-12-11/resmi_calistir/ozet.json`). Kartta
iki olumsuz bulgu da ölçülmüştür: bu küçük modelde TIDL, CPU'dan hızlı değildir (1,37 ↔ 1,06 ms) ve 15 dakikalık
testte yoklamalı sensör okuması pencerelerin %2,4'ünü geçersiz kılmıştır (Bölüm 4.8). Test başlığı tek bir
görülmemiş motora dayanır; test verisine dokunmadan yapılan bir-motor-dışarıda çapraz doğrulamada gerçek veri F1
ortancası resmî tanımla 0,56, 2 sınıf görünümüyle 0,74'tür, yani 0,925 beklenen genellemeyi iyimser gösterir
(ADR-0020, Bölüm 4.9). Başka bir dört rotorlu araçta (DronePropA) hiç eğitim yapılmadan yapılan ön kayıtlı dış
doğrulamada sınıflandırıcı şans düzeyinde kalmıştır (pencere AUROC 0,475 / 0,481); sensör zinciri eşlenerek
tekrarlandığında da sonuç değişmemiştir (0,449; ADR-0018, ADR-0019, Bölüm 4.7).

### 1.1 Problem ve motivasyon

İnsansız hava araçlarında, robotlarda ve döner makinelerde pervane ya da rotor hasarı, dengesizlik ve darbeler
çoğunlukla önce titreşim örüntüsünde görünür (`README.md`, "Problem ve kullanım senaryosu"). Bu örüntüyü sürekli
izlemek için kartın kendi üzerindeki ICM-20948 IMU'su kullanılır; harici çevre birimi gerekmez (`README.md`,
"Donanım düzeneği").

Bu projede izleme **pasif** olarak tanımlanmıştır: sistem aktüatör sürmez, araç kontrolüne müdahale etmez;
yalnızca anomali olasılığı, olay durumu (NORMAL / SUSPECTED_ANOMALY / ANOMALY / SENSOR_INVALID / UNKNOWN /
DEGRADED) ve yapılandırılmış olay kaydı üretir (`README.md`). Model kartına göre sistem uçuş kontrolü,
otonom müdahale ya da güvenlik açısından kritik kararlar için kullanılamaz (`docs/MODEL_CARD.md`, "Kullanım amacı").

Hesaplamanın uçta, yani kart üzerinde yapılmasının gerekçeleri şunlardır (`README.md`):

| Gerekçe | Açıklama |
|---|---|
| Gecikme | 375 Hz akışta her 85 ms'de bir pencere değerlendirilir; buluta gidiş-dönüş bu bütçeyi garanti edemez. |
| Bağlantı | Sahadaki araçta sürekli internet yoktur; sistem kurulumdan sonra çevrimdışı çalışır. |
| Bant genişliği ve gizlilik | Ham 375 Hz × 6 kanal veri dışarı gönderilmez, yalnızca olaylar kaydedilir. |
| Kaynak | Model 98 KB'lık bir ONNX dosyasıdır; 14/14 düğüm TIDL'ye atanır (derleyici raporu, `benchmarks/dogrulama_2026-12-09/tidl_karisik_hassasiyet.json`; gerçek O1'de TIDL günlüğüyle doğrulandı, `benchmarks/o1_2026-12-11/resmi_calistir/0rce/calistirma.log`). |

Örnekleme hızının seçimi de problemle doğrudan ilişkilidir: rotorun 1× bileşeni yaklaşık 100–108 Hz'dedir ve
100 Hz örneklemede kaybolur. Doğrulama verisinde (E03 yapılandırması) macro F1 100 Hz'de 0,686, 375 Hz'de
0,982'dir (`docs/EXPERIMENTS.md`, E-RATE).

### 1.2 Katkılar

Aşağıdaki katkılar bu projede tasarlanıp ölçülmüştür; literatürde ilk olma iddiası yoktur (`README.md`, "Özgün
katkılar").

1. Kart üstü IMU için 375 Hz'de çalışan, derleyici raporuna göre tamamı (14/14 düğüm) TIDL'ye derlenen küçük bir
   CNN ve aynı çıkarımda ek maliyetsiz bir hasar şiddeti başlığı (yok / hafif / ağır). Şiddet başlığı, hiç
   görülmemiş M4 motorunda tek seferlik testte macro F1 0,801 vermiştir (`docs/adr/0008-damage-severity-head.md`,
   `benchmarks/dogrulama_2026-12-09/hasar_siddeti_test_tek_sefer.json`).
2. Uçuş bazlı bölmenin, rastgele pencere bölmesine göre başarımın ne kadar şiştiğini gösteren deney: RandomForest
   0,946 → 0,641, küçük CNN 0,959 → 0,775 (ikili görev, test dışı 14 uçuşta 5 katlı çapraz doğrulama, havuzlanmış katlar dışı tahmin;
   `benchmarks/dogrulama_2026-12-09/hipotezler_h2_h5.json`).
3. Montaja dayanıklılığın önceden yazılmış bir kuralla model seçimine katılması. Seçilen yapılandırma
   (E08yfw) 3 tohum ortalamasıyla temiz 0,919 / ters montaj 0,914 / düzlem içi döndürme + ters 0,915 doğrulama
   macro F1 vermiştir; düz montajda daha yüksek skorlu aday (E05dc, 0,987) kuralı geçemediği için seçilmemiştir
   (`docs/EXPERIMENTS.md`, "Final model seçimi"; `docs/adr/0007-mounting-constrained-robustness.md`,
   `benchmarks/dogrulama_2026-12-09/dayaniklilik.json`).
4. Makinenin normalini etiketsiz öğrenen "öğren ve izle" katmanı ve modelin üzerinde sağlık, açıklama ve
   bilinmeyen örüntü katmanları; hepsinin doğrulama protokolleri sonuçlardan önce yazılmıştır (ADR-0009'daki
   sonradan yapılan seçim kuralı değişikliği için bkz. Bölüm 1.3)
   (`docs/adr/0009-device-baseline-learning.md`, `benchmarks/dogrulama_2026-12-09/ogren_izle_cihaz_tabani.json`).
5. Kartı olmayan bir katılımcı için uzaktan erişim kartında dürüst bir demo tasarımı: sensörün kendi öz-testiyle
   uyarım, kod düzeyinde zorunlu etiketleme ve otomatik prova. Akış gerçek O1'de prova edilmiştir: öz-test tepkisi
   ivmede ~437–533 mg, cihaz anomalisi 0,60–0,92 s'de yakalanmış, dinlenmede yanlış cihaz-anomalisi bölümü 0'dır
   (`docs/adr/0013-remote-board-demo.md`, `benchmarks/o1_2026-12-11/oturum_olcumleri/rehearsal_ozet.json`).
6. Başarısız ya da eşik altı kalan ön kayıtlı denemelerin de raporlanması: arızalı motor konumu araştırması
   ortalama macro F1 0,561 ile önceden konan 0,6 eşiğinin altında kalmış ve ürüne eklenmemiştir
   (`docs/adr/0011-fault-isolation-research.md`, `benchmarks/dogrulama_2026-12-09/ariza_izolasyonu.json`);
   "n pencerenin k'sı" oylamalı alarm seçim verisinde fayda göstermemiş, kural gereği test koşulmamıştır
   (ADR-0017, `alarm_oylama_secim.json`); başka bir drone'a sıfır atış aktarım, sensör zinciri eşlendiğinde de
   şans düzeyinde kalmıştır (ADR-0018, ADR-0019, Bölüm 4.7); test başlığı bir-motor-dışarıda aralığın üstündedir
   ve alarm kuralı katlar dışında çok yanlış alarm verir (ADR-0020, Bölüm 4.9); gerçek O1'de TIDL bu modelde hız
   kazancı sağlamaz (Bölüm 4.8).

### 1.3 Kapsam ve dürüstlük ilkeleri

**Ön kayıtlı protokoller.** Model seçim kuralı (ADR-0006), montaja göre kısıtlı dayanıklılık şartı (ADR-0007),
hasar şiddeti başlığı (ADR-0008), cihaz tabanı (ADR-0009), güven kalibrasyonu (ADR-0010), arıza izolasyonu
araştırması (ADR-0011), olay düzeyi değerlendirme (ADR-0015), alarm kalıcılığı (ADR-0016), oylamalı alarm
(ADR-0017), dış doğrulama (ADR-0018, ADR-0019) ve alan içi istatistiksel sağlamlık (ADR-0020) ilgili deneylerin
sonuçları görülmeden yazılmıştır; her belge bunu tarihiyle belirtir
(`docs/adr/`). ADR-0009'un seçim kuralı, eğitim (ve doğrulama) sonuçları görüldükten sonra ama hiçbir gömme (embedding)
test koşusundan önce değiştirilmiştir; değişiklik belgede açıkça kayıtlıdır
(`docs/adr/0009-device-baseline-learning.md`). Kart günü uyarlaması (ADR-0012) jüri modelini dondurur ve uyarlanmış bir demo modelinin test
setinde değerlendirilmesini yasaklar. Uzaktan demo kararı (ADR-0013) uyarımın fiziksel olmadığını ve her zaman
etiketlenmesi gerektiğini tanımlar.

**Testin bir kez kullanılması.** Model seçimi ve eşikler yalnızca eğitim/doğrulama verisiyle belirlenmiştir.
Test seti, model dondurulduktan sonra değerlendirilmiştir ve sonucu hiçbir seçim ya da eşik kararında
kullanılmamıştır. Test verisine yapılan tüm erişimler tarihleriyle erişim kaydında tutulur
(`docs/EXPERIMENTS.md`, "Test seti erişim kaydı"):

| Tarih | Erişim | Not |
|---|---|---|
| 2026-12-09 | Seçilmemiş, önceden elenmiş E03 modeli; resmî betik uyumluluk denemesi (macro F1 0,9459) | Dondurmadan önceki tek erişim; hiçbir kararda kullanılmadı |
| 2026-12-09 | Final v1 model, resmî betik (ARM64 CPU, x86 TIDL emülasyonu) | Ön kayıtlı final değerlendirme |
| 2026-12-10 | Hasar şiddeti başlığı, test uçuşları (ADR-0008) | Tek sefer |
| 2026-12-10 | Cihaz tabanı ("öğren ve izle"), test uçuşları (ADR-0009) | Tek sefer |
| 2026-12-10 | v2 model, resmî betik; güven kalibrasyonu yalnızca raporlama (ADR-0010) | Sınıflandırma v1 ile aynı |
| 2026-12-11 | Olay düzeyi (ADR-0015) ve alarm kalıcılığı (ADR-0016), test uçuşları | Her biri tek çalıştırma |
| 2026-12-11 | Dondurulmuş v2 model, gerçek O1'de resmî betik (TIDL) | Jüri yolunun kartta doğrulanması; ilk deneme betik yolu hatasıyla sonuç üretmedi, sonraki iki koşu aynı sonuç |

ADR-0017 ve ADR-0020 test verisine dokunmamıştır; ADR-0018 ve ADR-0019 UAV-FD test uçuşlarını kullanmaz.

**Ayrımlar.** Raporda doğrulama ve test sonuçları, gerçek ve yarı sentetik (darbe) veriler, simülasyon ve
ölçüm, ARM64 sunucu / x86 emülasyonu ve O1 kartı her yerde ayrı belirtilir. Darbe sınıfının test F1'i (1,000)
aynı şok üretecinden gelen örneklere dayandığı için bir üst sınır olarak okunmalıdır; 160 test darbesinin 66'sı
aynı gerçek taban pencereyi paylaşır (`README.md`, "Sonuçlar").

**Gerçek O1'de doğrulananlar ve doğrulanmayanlar.** 2026-12-11 oturumunda (uzaktan erişim kartı, kart masada
hareketsiz) TIDL bölümlemesi (14/14 düğüm), C7x ve CPU gecikmesi, resmî `calistir.py`'nin `basarili` vermesi, numpy
varlığı, `/dev/spidev0.3` ve root erişimi, ICM-20948 öz-test tepkisinin büyüklüğü, servis + MAVLink ve 15 dakikalık
dayanıklılık ölçülmüştür (`benchmarks/o1_2026-12-11/`). Hâlâ doğrulanmayanlar (`docs/LIMITATIONS.md`, madde 1, 3,
8 ve 28):

- sensör filtrelerinin titreşim altındaki gerçek davranışı (kart hareketsizdi; yalnızca öykünme, Bölüm 4.9);
- fiziksel titreşim ya da darbe, gerçek bir İHA üzerinde çalışma;
- donanım FIFO'lu okuma düzeltmesi (yapılmadı);
- demo videosu (henüz çekilmemiştir).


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


## 3. Model, eğitim ve hızlandırıcıya derleme

### 3.1 TinyMotionNet-W mimarisi

Model, 375 Hz'de 128 örneklik 6 eksenli IMU penceresini (`[1,6,1,128]`, zaman ekseni W) girdi olarak alan küçük bir zamansal evrişimli ağdır. Mimari, TIDL 11.00 operatör kısıtlarına (eşit stride, desteklenen havuzlama, statik şekil, opset 11) göre seçilmiştir (`docs/adr/0003-tidl-friendly-architecture.md`).

| Blok | Katman | Çıkış kanalı |
|---|---|---|
| 1 | Conv (1×7) + ReLU, MaxPool (1,2) | 24 |
| 2 | Conv (1×5) + ReLU, MaxPool (1,2) | 48 |
| 3 | Conv (1×3) + ReLU, GlobalAveragePool | 96 |
| Sınıflandırma başlığı | Gemm (96→3) → `logits` | 3 |
| Şiddet başlığı (v2) | Gemm (96→32) – ReLU – Gemm (32→3) → `severity_logits` | 3 |
| Gömme çıkışı (v2) | GAP çıkışı → `embedding` | 96 |

BatchNorm dışa aktarımda evrişimlere katlanır. Gövde ve sınıflandırma başlığı eğitimde 21.219 öğrenilebilir parametredir; şiddet başlığı eklenmiş v2 ONNX dosyası 24.254 parametre ve pencere başına 943.488 MAC içerir (`model/manifest.json` → `extra.params`, `extra.params_onnx_after_bn_fold`, `extra.macs`). Üç çıkış tek çıkarımda üretilir. v2'nin `logits` çıkışı ilk final model v1 ile 5.828 doğrulama penceresinde bit düzeyinde aynıdır (maks. fark 0,0; `model/manifest.json` → `extra.classification_logits_identical_to`).

### 3.2 Eğitim

Eğitim PyTorch ile CPU'da, deterministik ayarlarla yapılmıştır (`docs/REPRODUCIBILITY.md`). Ortak yapılandırma: AdamW (lr 0,003, ağırlık azaltma 0,01), OneCycle öğrenme oranı, en fazla 60 epoch, erken durdurma sabrı 15, sınıf ağırlıklı çapraz entropi, etiket yumuşatma 0,05, batch 256 (`training/configs/tinymotionnet.json`, `training/train.py`). Darbe sınıfı yarı sentetiktir: gerçek uçuş penceresine modellenmiş şok eklenir (`docs/MODEL_CARD.md`).

Seçilen konfigürasyon (E08yfw) şu önişleme ve artırımları kullanır (`benchmarks/dogrulama_2026-12-09/deneyler_dogrulama_ozeti.json`):

- **İvmede pencere içi DC çıkarımı:** yerçekimi ve eğim bileşeni kaldırılır; ardından eğitim kümesinden sabit kanal bazlı normalizasyon uygulanır.
- **Yaw/ters döndürme artırımı:** düzlem içi rastgele açı ve 180° ters montaj; ayrıca genlik ölçekleme (±%10) ve gürültü (σ 0,02) artırımı (`training/train.py`, `training/run_experiments.py`).
- **Genişlik:** 24-48-96 kanal, dropout 0,1.

Her aday 3 tohumla (1, 2, 3) eğitilmiştir. Seçim kuralı sonuçlar görülmeden yazılmıştır: ADR-0006 (2026-12-09, E05dc/E07dc sonuçlarından önce) ve uygunluk şartını değiştiren ADR-0007 (E08yf/E08yfw sonuçlarından önce). Kural: yalnızca train/validation kullanılır; uygunluk şartı yaw/ters ve ters montajda tohum ortalaması macro F1 ≥ 0,90'dır; uygunlar arasında en yüksek ortalama doğrulama F1'i seçilir; seçilen konfigürasyonun en iyi tohumu paketlenir ve test seti bu karardan sonra bir kez değerlendirilir (`docs/adr/0006-model-selection-rule.md`, `docs/adr/0007-mounting-constrained-robustness.md`). Test setine yapılan tüm erişimler `docs/EXPERIMENTS.md` erişim kaydında listelenmiştir.

### 3.3 Montaj dayanıklılığı ve E08yfw'nin seçilmesi

İlk model E03, düz montajda yüksek doğrulama skoru verirken sensör ters monte edildiğinde macro F1 0,167'ye, rastgele 3B döndürmede 0,217'ye düşmüştür (tohum 1; `benchmarks/dogrulama_2026-12-09/dayaniklilik.json`). Eğitim verisi İHA gövde çerçevesindedir, kart ise farklı yönelimde monte edilecektir; bu nedenle yalnızca temiz doğrulama skoru seçim ölçütü olarak yetersiz bulunmuştur.

3 tohum ortalamaları (yalnızca doğrulama; `docs/EXPERIMENTS.md` "Final model seçimi"):

| Aday | Temiz | Ters montaj | Yaw/ters | Rastgele SO(3) | Uygun |
|---|---|---|---|---|---|
| E05dc | 0,987 | 0,626 | 0,721 | 0,692 | hayır |
| E08yf | 0,892 | 0,882 | 0,889 | 0,760 | hayır |
| E08yfw | 0,919 | 0,914 | 0,915 | 0,743 | evet |

Kurala uyan tek aday E08yfw'dir; tohum 2 (doğrulama macro F1 0,928) paketlenmiştir (`model/manifest.json` → `extra.val_macro_f1`). Bunun bedeli açıktır: düz montajda en yüksek doğrulama skoru E05dc'dedir (0,987) ve test seti de düz montaj koşulundadır. Tam 3B döndürme dayanıklılığı (0,743) seçim şartı değildir; demo düzeneği "kart düz, düzlem içi açı serbest" varsayımına uymalıdır (ADR-0007). Ayrıca E08yfw'nin üç tohumu da masada duran kart vekil verisini (sentetik) 400/400 titreşim olarak sınıflar (`benchmarks/dogrulama_2026-12-09/dayaniklilik.json`); durağan kartta NORMAL kararı modelden değil kural tabanlı boşta kapısından gelir (`docs/EXPERIMENTS.md`).

![Montaj dayanıklılığı: düz ve ters montajda doğrulama macro F1](rapor/dayaniklilik.png)
*Şekil 2: E03, E05dc ve seçilen E08yfw için düz ve ters montajda doğrulama macro F1 (tohum ortalaması: E05dc ve E08yfw için 3, E03 için 2 tohum; kaynak `benchmarks/dogrulama_2026-12-09/dayaniklilik.json`).*

### 3.4 TIDL derlemesi

Derleme yalnızca x86-64 üzerinde, ağ erişimi kapalı Docker konteynerinde edgeai-tidl-tools `11_00_06_00` ile yapılmıştır; kartta derleme yoktur (`docs/GEMSTONE_DEPLOYMENT.md` §2). Ayarlar: INT8 (`tensor_bits` 8), `accuracy_level` 1, `c7x_firmware_version` 11_00_00_00, 64 kalibrasyon karesi ve 5 kalibrasyon iterasyonu (`model/manifest.json` → `extra.tidl.options`). Kalibrasyon pencereleri yalnızca train bölmesinden, çalışma zamanıyla aynı DC çıkarımı ve normalizasyonla üretilmiştir (mevcut 120 pencereden 64'ü kullanıldı; `model/manifest.json` → `extra.tidl.calibration`, `docs/GEMSTONE_DEPLOYMENT.md` §2).

Derleyici raporuna göre modelin tamamı tek alt-grafta hızlandırıcıya devredilmiştir: 14/14 düğüm, CPU'da kalan düğüm yok (`model/manifest.json` → `extra.tidl.nodes_delegated`, `not_delegated_nodes`). Bu bölümleme gerçek O1'de de doğrulanmıştır: resmî betiğin TIDL günlüğü "Offloaded Nodes - 14, Total Nodes - 14" yazar ve oturum sağlayıcıları `TIDLExecutionProvider`, `CPUExecutionProvider`'dır (`benchmarks/o1_2026-12-11/resmi_calistir/0rce/calistirma.log`). Kartta ölçülen hız ve CPU yükü Bölüm 4.8'dedir: bu küçük modelde TIDL, CPU'dan hızlı değildir.

| İşlem | Çalıştığı yer (derleyici raporu) |
|---|---|
| Conv ×3 (+ReLU), MaxPool ×2, GlobalAveragePool, Flatten | C7x/MMA |
| Gemm 96→3 (`logits`) | C7x/MMA |
| Gemm 96→32, Relu, Gemm 32→3 (`severity_logits`) | C7x/MMA |
| `embedding` (GAP çıkışı) | C7x/MMA, aynı alt-graftan çıkış |
| DC çıkarımı, normalizasyon, softmax, UNKNOWN eşiği, boşta kapısı, durum makinesi, şiddet yumuşatma, cihaz tabanı skoru | ARM CPU |

Kaynak: `docs/GEMSTONE_DEPLOYMENT.md` §5. Gemm'in CPU'ya alındığı yedek derleme (10/11 düğüm, v1) emülasyonda argmax uyumunu iyileştirmediği (her iki durumda 0,992) ve tek alt-graf korunmak istendiği için kullanılmamıştır (`docs/EXPERIMENTS.md` "TIDL derlemesi").

### 3.5 Kuantalama paritesi

INT8 etkisi TI'nin x86 emülasyonuyla, CPU FP32 çıktısına karşı ölçülmüştür. `test-seti/` satırındaki FP32 değeri ARM64 sunucuda CPU arka ucuyla (TIDL etkin değil), INT8 değeri x86 konteynerinde TIDL emülasyonuyla elde edilmiştir (`benchmarks/final_test_2026-12-10_v2/arm64_cpu_calistir_meta.json`, `x86_tidl_emulasyon_meta.json`). Tablonun ilk satırları O1 dışıdır; son satır gerçek O1'de, aynı kartta TIDL INT8 ile CPU FP32 karşılaştırmasıdır.

| Karşılaştırma | Veri | Sonuç | Kaynak |
|---|---|---|---|
| Sınıflandırma macro F1, FP32 (ARM64 CPU) / INT8 (x86 emülasyonu) | `test-seti/`, 480 pencere | 0,949951 / 0,949904 (fark ≈0,00005) | `benchmarks/final_test_2026-12-10_v2/arm64_cpu_calistir_sonuc.json`, `x86_tidl_emulasyon_sonuc.json` |
| `logits` argmax uyumu | `test-seti/`, 480 pencere | 0,983 | `benchmarks/final_test_2026-12-10_v2/x86_tidl_emulasyon_meta.json` → `tidl_cpu_agreement` |
| `logits` argmax uyumu | 258 doğrulama penceresi | 0,992 | `benchmarks/dogrulama_2026-12-09/tidl_karisik_hassasiyet.json` |
| `severity_logits` argmax uyumu | 258 doğrulama penceresi (172 gerçek) | 0,915 (gerçek pencerelerde 0,936) | aynı dosya, "int8 (deployed)" |
| `embedding` kosinüs benzerliği | 258 doğrulama penceresi | 0,974 | aynı dosya |
| **Gerçek O1:** `logits` argmax uyumu, TIDL INT8 (C7x) ↔ CPU FP32, aynı kart | `test-seti/`, 480 pencere | 0,9833 (en büyük logit farkı 3,03); macro F1 0,9499, şiddet macro F1 0,789 | `benchmarks/o1_2026-12-11/resmi_calistir/ozet.json` |

258 doğrulama penceresi sınıf başına 86 pencereden oluşur; darbe pencereleri yarı sentetiktir (`tidl_karisik_hassasiyet.json` → `description`). Büyük logit farkları darbe pencerelerinde görülür (normalize girişte 20–100σ); TIDL çıktısında bir logit doyar, ancak sınıf kararını nadiren etkiler (`docs/EXPERIMENTS.md`). Şiddet başlığında INT8 kaybı daha belirgindir: `test-seti/` gerçek örneklerinde şiddet macro F1 0,802 (FP32) → 0,789 (INT8 emülasyonu) (`docs/BENCHMARKS.md`). Karma hassasiyet denemeleri (yalnız şiddet başlığı veya şiddet başlığıyla birlikte gövdenin son katmanları 16 bit) 172 gerçek pencerenin en fazla 2'sinin kararını değiştirdiği ve C7x gecikmesini artırabileceği için INT8 korunmuştur (`tidl_karisik_hassasiyet.json` → `variants`, `decision`).

### 3.6 Güven kalibrasyonu

Protokol, sonuçlar görülmeden ADR-0010'da sabitlenmiştir: sıcaklık ölçekleme (`softmax(z/T)`), T yalnızca doğrulama bölmesinde NLL en küçük olacak şekilde bulunur, ECE 15 eşit genişlikte kutuyla hesaplanır ve doğrulamada ECE düşmezse T = 1 bırakılır (`docs/adr/0010-confidence-calibration.md`). Sıcaklık ölçekleme argmax'ı değiştirmediği için sınıf kararları ve macro F1 aynı kalır.

| Başlık | T | ECE doğrulama (önce → sonra) | ECE `test-seti/` (önce → sonra) |
|---|---|---|---|
| Sınıflandırma | 0,671 | 0,0434 → 0,0077 | 0,0611 → 0,0163 (480 örnek) |
| Şiddet | 0,971 | 0,0383 → 0,0345 | 0,0394 → 0,0321 (320 gerçek örnek) |

Kaynak: `benchmarks/dogrulama_2026-12-09/guven_kalibrasyonu.json`. T < 1 olması, modelin sınıflandırmada **az emin** olduğunu gösterir. Doğrulama değerleri uydurma kümesine aittir ve iyimserdir; test değeri ayrı raporlanmıştır. Şiddet başlığındaki değişiklik gürültü düzeyindedir. T, CPU FP32 logitlerinden uydurulmuştur. Gerçek O1'de TIDL INT8 çıktılarında (resmî betik, `test-seti/`) ECE 0,0640 → 0,0223'tür; T, TIDL çıktılarında ayrıca uydurulmamıştır (`benchmarks/o1_2026-12-11/resmi_calistir/ozet.json`). Çalışma zamanı kararları (UNKNOWN eşiği 0,5936, sağlık skoru) T = 1 ile doğrulandığından değiştirilmemiştir; kalibrasyon şu an çevrimdışı analizdir ve kalibre eşik (0,6566) yalnızca `model/manifest.json` → `calibration` alanında tutulur.

![Sınıflandırma başlığı için güvenilirlik diyagramı](kalibrasyon_guvenilirlik.png)
*Şekil 3: Sıcaklık ölçekleme öncesi ve sonrası güvenilirlik diyagramı (kaynak `benchmarks/dogrulama_2026-12-09/guven_kalibrasyonu.json`).*


## 4. Sonuçlar ve bilimsel bulgular

Gerçek T3 Gemstone O1 kartında ölçülen sayılar yalnızca 4.1'deki O1 sütununda ve 4.8'dedir; bunlar
2026-12-11'de organizatörün uzaktan erişim kartında alınmıştır (`benchmarks/o1_2026-12-11/`). Diğer tüm sayılar O1
dışıdır. 4.1 model dondurulduktan sonra test verisinden, 4.2–4.3 doğrulama bölmesinden gelir; 4.4–4.6'da her
sayının hangi bölmeden geldiği ayrıca belirtilmiştir. 4.7, UAV-FD dışındaki bir veri setinde (DronePropA) yapılan
sıfır atış dış doğrulamadır; 4.9, test verisine dokunmadan yapılan alan içi istatistiksel sağlamlık çalışmasıdır.

### 4.1 Final test sonuçları

Dondurulmuş model (`tmn-w-375hz-dcyf-sev-v2`, `model/manifest.json`) resmî `olcum/calistir.py` ile `test-seti/`
üzerindeki 480 pencerede değerlendirildi. Sınıflandırma yolu ilk final model v1 ile bit düzeyinde aynıdır
(`docs/BENCHMARKS.md`).

| Metrik | ARM64 sunucu, CPU FP32 | x86 TIDL INT8 emülasyonu | O1 (TIDL, C7x/MMA) |
|---|---|---|---|
| Gerçek veri macro F1 (320 örnek; normal ↔ titreşim) | 0,925 | 0,925 | 0,925 (0,924856) |
| 3 sınıf macro F1 (darbe yarı sentetik) | 0,950 (0,949951) | 0,950 (0,949904) | 0,950 (0,949904), `basarili` |
| F1 normal / titreşim / darbe | 0,927 / 0,923 / 1,000 | 0,928 / 0,922 / 1,000 | 0,928 / 0,922 / 1,000 |
| Şiddet macro F1 / doğruluk (320 gerçek örnek) | 0,802 / 0,834 | 0,789 / 0,825 | 0,789 / 0,825 |
| Yalnızca model çıkarımı: FPS | 7599,6 | 422,2 (emülasyon süresi; C7x hızı değildir) | 538,7 |
| Yalnızca model çıkarımı: ort. / p95 gecikme (ms) | 0,103 / 0,124 | 2,31 / 2,81 (emülasyon süresi; C7x hızı değildir) | 1,47 / 1,54 (hedef ≤ 10 ms) |
| `tidl_aktif`; TIDL ↔ CPU argmax uyumu | 0; — | 1; 0,983 | 1; 0,983 (aynı kartta) |

Kaynak: `benchmarks/final_test_2026-12-10_v2/arm64_cpu_calistir_sonuc.json`,
`benchmarks/final_test_2026-12-10_v2/x86_tidl_emulasyon_sonuc.json`, O1:
`benchmarks/o1_2026-12-11/resmi_calistir/ozet.json` (internetsiz; kurulum 3,51 s, çalıştırma 8,81 s). Gecikme ve FPS önişlemeyi içermez; batch 1,
tek iş parçacığıdır. x86 emülasyon süresi C7x hızını göstermez (`docs/BENCHMARKS.md`).

**Belirsizlik.** Wilson %95 güven aralıkları: 3 sınıf doğruluk 456/480 = 0,950 (0,927–0,966); sınıf duyarlılıkları
normal 153/160 (0,912–0,979), titreşim 143/160 (0,836–0,933), darbe 160/160 (0,977–1,000)
(`benchmarks/guven_araliklari.json`, `python -m training.confidence_intervals`). Pencereler örtüşür (adım 32 / 128)
ve yalnızca 4 test uçuşundan gelir; bu aralıklar bağımsız örnek varsayar ve gerçek belirsizliği olduğundan dar
gösterir. Gerçekçi belirsizlik için bir-motor-dışarıda aralığına bakılmalıdır: gerçek veri F1 ortancası resmî
tanımla 0,5624 (0,3742–0,7440); test değeri bu aralığın üstündedir (Bölüm 4.9).

INT8 emülasyonu ile FP32 arasındaki macro F1 farkı yaklaşık 0,00005'tir; pencere bazında karar uyumu 0,983'tür
(`tidl_cpu_argmax_uyumu`, `x86_tidl_emulasyon_sonuc.json`). Bu, H3 hipotezini (INT8 kuantalama başarımı korur)
emülasyon düzeyinde ve gerçek O1'de destekler (kartta macro F1 0,949904, aynı kartta CPU ile karar uyumu 0,983). Şiddet başlığında INT8 kaybı daha büyüktür (1,3 puan,
`docs/BENCHMARKS.md`).

![Test karışıklık matrisi](rapor/karisiklik_matrisi.png)

*Şekil 4: Test seti karışıklık matrisi (ARM64 CPU FP32). Satırlar gerçek sınıf: normal 153/7/0, titreşim 17/143/0, darbe 0/0/160 (`docs/EXPERIMENTS.md`).*

Hataların tamamı normal ile titreşim arasındadır; baskın hata, titreşim penceresinin normal sayılmasıdır
(titreşim duyarlılığı 0,894, `recall_abnormal_vibration`).

**Darbe F1 değeri 1,000 neden bir üst sınırdır?** Darbe sınıfı yarı sentetiktir: gerçek uçuş penceresine modellenmiş
yarım sinüs şok (1,5–8 g, 3–25 ms) eklenerek üretilmiştir (`docs/DATASET_CARD.md` §4.4). Eğitim ve test darbeleri aynı
üreteçten gelir; bu nedenle model üretecin imzasını tanıyor olabilir. Ayrıca test setindeki 160 darbe örneğinin
66'sının taban penceresi sette gerçek örnek olarak da yer alır (`docs/DATASET_CARD.md`). Gerçek çarpışma kayıtlarına
genelleme kanıtlanmamıştır (`docs/LIMITATIONS.md` md. 2). Bu yüzden 3 sınıf macro F1 (0,950) iyimser bir değerdir;
gerçek verideki başarımı yalnızca 0,925 olan gerçek veri macro F1'i gösterir.

### 4.2 Hipotezler

**H1 (küçük CNN klasik yöntemleri geçer): destekleniyor.** Doğrulamada en iyi klasik yöntem RandomForest (6 eksen,
84 öznitelik) 0,847 macro F1 verdi (`benchmarks/dogrulama_2026-12-09/hipotezler_h2_h5.json`; büyüklükler eklenmiş
112 öznitelikle 0,835); lojistik regresyon 0,812, eşik kuralları ≤ 0,652
(`benchmarks/dogrulama_2026-12-09/klasik_yontemler.json`). TinyMotionNet (E03) 0,982, montaja dayanıklı seçilen
E08yfw 0,919'dur (`deneyler_dogrulama_ozeti.json`, `docs/EXPERIMENTS.md`). Fark
esas olarak normal ↔ titreşim ayrımından gelir.

**H2 (çok eksen alt kümelerden iyidir): destekleniyor (RandomForest ile).** 6 eksen 0,847 > yalnız ivme 0,826 >
tek eksen 0,766 > yalnız jiroskop 0,728 ≈ büyüklükler 0,729 (`benchmarks/dogrulama_2026-12-09/hipotezler_h2_h5.json`).

**H5 (rastgele pencere bölmesi başarımı şişirir): destekleniyor.** Test dışı 14 uçuşta, ikili görevde, 5 katlı çapraz
doğrulama ile (katlar dışı tahminler birleştirilerek hesaplanan macro F1) RandomForest 0,946 → 0,641, küçük CNN
(8-16-32) 0,959 → 0,775 düştü (`hipotezler_h2_h5.json`). Bu bulgu, tüm
deneylerde uçuş bazlı bölme kullanılmasının gerekçesidir.

![Rastgele ve uçuş bazlı bölme](rapor/h5_bolme.png)

*Şekil 5: Rastgele pencere bölmesi ile uçuş bazlı bölmenin karşılaştırılması (H5; doğrulama, test dışı uçuşlar).*

*(Yöntem karşılaştırmasının figürü için bkz. Şekil 1.)*

### 4.3 Ablasyonlar

Tümü doğrulama macro F1, 3 tohum ortalaması ± standart sapma
(`benchmarks/dogrulama_2026-12-09/deneyler_dogrulama_ozeti.json`).

| Deney | Değişiklik | Val macro F1 |
|---|---|---|
| R100 | TinyMotionNet, 100 Hz | 0,686 ± 0,004 |
| E02 | 2 katmanlı hafif CNN | 0,946 ± 0,006 |
| E03 | TinyMotionNet 16-32-64, 375 Hz | 0,982 ± 0,004 |
| E03np | Havuzlamasız (tek tohum) | 0,975 |
| E04 | Dar ağ 8-16-32 (2.723 parametre) | 0,967 ± 0,007 |
| E05dc | İvmede pencere içi DC çıkarımı | 0,987 ± 0,002 |
| E06 | Artırımsız | 0,979 ± 0,003 |
| E07 | Tam SO(3) döndürme artırımı | 0,747 ± 0,028 |
| E07dc | DC çıkarımı + SO(3) | 0,855 ± 0,023 |
| E08yf | DC çıkarımı + yaw/ters artırımı | 0,892 ± 0,012 |
| E08yfw | E08yf, geniş ağ 24-48-96 (seçilen) | 0,919 ± 0,009 |

İki bulgu öne çıkar. Birincisi, örnekleme hızı belirleyicidir: rotorun 1× bileşeni ≈100–108 Hz'dedir ve 100 Hz'de
(Nyquist 50 Hz) kaybolur (`docs/EXPERIMENTS.md`). İkincisi, dar ağ (E04) E03 parametrelerinin yaklaşık dörtte biriyle (2.723 / 9.795, `deneyler_dogrulama_ozeti.json`)
E03'e 1,5 puan yakındır; kapasite darboğaz değildir. Montaj dayanıklılığı için yapılan artırımlar düz montaj
skorunu düşürür; E08yfw, ADR-0007 uygunluk şartı gereği (ters montaj ve yaw/ters altında macro F1 ≥ 0,90; 3 tohum
ortalaması) düz montajda daha yüksek olan E05dc yerine seçildi. E08yfw bu koşullarda 0,914 / 0,915, E05dc ise
0,626 / 0,721 verdi (`docs/adr/0007-mounting-constrained-robustness.md`, `docs/EXPERIMENTS.md`).

### 4.4 Hasar şiddeti başlığı (ADR-0008)

Dondurulmuş gövdenin 96 boyutlu çıkışı üzerine ayrı bir şiddet başlığı (yok / hafif / ağır) eğitildi. Doğrulamada
mlp32 0,813 ± 0,004, doğrusal başlık 0,812 ± 0,002, bant enerjisi + lojistik regresyon tabanı 0,583 verdi
(`benchmarks/dogrulama_2026-12-09/hasar_siddeti_secim.json`). Ön kayıtlı tek seferlik test (M4 + NO_FAULT5/6,
n = 682) sonucu macro F1 **0,801**, doğruluk 0,834'tür
(`benchmarks/dogrulama_2026-12-09/hasar_siddeti_test_tek_sefer.json`). Baskın hata, ağır hasarın hafif
sayılmasıdır (187 ağır örneğin 60'ı); FAULT_M4_10 uçuşunda doğruluk 0,679'a düşer (Wilson %95 GA 0,609–0,742;
FAULT_M4_5 0,804, 0,734–0,859; `benchmarks/guven_araliklari.json`). Şiddet etiketleri uçuş
kimliğinden türetildiği için başlık, hasar düzeyiyle birlikte uçuşa özgü koşulları da öğreniyor olabilir.

### 4.5 Olay düzeyinde değerlendirme ve alarm kalıcılığı (ADR-0015, ADR-0016)

Pencere düzeyindeki 0,950, sahadaki yanlış alarm sıklığını göstermez. Önceden yazılmış protokolle dondurulmuş
izleyici gerçek test uçuşlarında tek sefer çalıştırıldı. Arıza başlangıcı, aynı bölmeden sağlam ve arızalı iki
gerçek uçuşun 0,2 s çapraz geçişle eklenmesiyle oluşturuldu; geçiş yapaydır
(`benchmarks/dogrulama_2026-12-09/olay_duzeyi_test.json`).

| Ölçü (test uçuşları, O1 değil) | Eski ayar (giriş 2 pencere) | Yeni varsayılan (giriş 6 pencere) |
|---|---|---|
| Sağlam uçuşlarda yanlış alarm bölümü (117,2 s) | 8 (tam Poisson %95 GA 3,45–15,76) | 3 (0,62–8,77; saatte ≈19–269) |
| Sağlam uçuşta ANOMALY'de geçen süre | %3,3–3,6 | %1,1 |
| Arızalı uçuşlarda 2 s sonrası ANOMALY oranı | 0,896 / 0,996 | 0,803 / 0,990 |
| Eklenmiş başlangıç tespiti | 4/4, 0,32–0,52 s | 4/4; %10 hasar 0,66–0,77 s, %5 hasar 4,70–4,93 s |

Yeni ayar yalnızca eğitim ve doğrulama uçuşlarıyla, önceden yazılmış kuralla seçildi ve test çalıştırılmadan
önce varsayılan yapıldı (`alarm_kaliciligi_secim.json`; seçim verisinde ortanca gecikme 0,80 s). Testte
yanlış alarm yaklaşık %60 azaldı, ancak hafif hasarda tespit belirgin biçimde gecikti. Seçim verisindeki gecikme
teste tam taşınmadı (ortanca 2,74 s ↔ 0,80 s). Bu bir genelleme açığı olarak raporlanır
(`alarm_kaliciligi_test.json`).

Aralıklı kararları biriktirmek için önceden kaydedilen "n pencerenin k'sı" oylama kuralı (ADR-0017) eğitim ve
doğrulamada mevcut kuraldan iyi çıkmadı: hızlı adaylar yanlış alarm üretti, diğerleri eşit kaldı. Kural gereği
test çalıştırılmadı (`alarm_oylama_secim.json`). Hafif hasardaki gecikmeyi azaltmak, aralıklı karar üreten ek
veri gerektirir. Katlar dışında (modelin eğitimde görmediği uçuşlarda) aynı (6, 3) kuralı 3,44 dakikalık sağlam
akışta 29 yanlış alarm bölümü vermiştir; seçim verisindeki 0 bölüm iyimserdir (Bölüm 4.9).

### 4.6 Olumsuz ve eşik altı sonuçlar

- **Arızalı motorun konumu (ADR-0011): eşik altı.** Şiddetler arası iki katlı protokolde CNN ortalaması 0,561,
  lojistik regresyon 0,527'dir; ön kayıtlı eşik 0,6, şans düzeyi 0,20 (`benchmarks/dogrulama_2026-12-09/ariza_izolasyonu.json`).
  Kural gereği ürüne eklenmedi, sınırlama olarak raporlanır.
- **Erken uyarı öncü süre sağlamadı.** Sentetik kademeli bozulma vekilinde (bozulma 60 s'de başlar) bozulma
  başladıktan sonraki ilk ANOMALY 92,07 s'de, sağlık uyarısı 94,89 s'de geldi; yani uyarı alarmdan sonradır (`benchmarks/dogrulama_2026-12-09/izleme_gercek_ucus_akislari.json`).
  Veri setinde gerçek kademeli bozulma uçuşu yoktur.
- **Karışık hassasiyet anlamlı kazanç getirmedi.** x86 emülasyonunda, 172 gerçek doğrulama penceresinde CPU FP32
  ile şiddet argmax uyumu INT8 0,936, şiddet katmanları 16-bit 0,942, gövdenin son katmanlarıyla 16-bit 0,948'dir;
  fark en fazla 2 penceredir.
  INT8 korundu (`benchmarks/dogrulama_2026-12-09/tidl_karisik_hassasiyet.json`).
- **Masa ortamına aktarım.** Seçilen model sentetik "masada duran kart" vekilinin 400/400 penceresini titreşim
  olarak sınıflar; durağan durumda NORMAL kararı kural tabanlı boşta kapısından gelir
  (`benchmarks/dogrulama_2026-12-09/dayaniklilik.json`, `docs/LIMITATIONS.md` md. 3).
- **Oylamalı alarm fayda sağlamadı (ADR-0017).** Bkz. 4.5; test koşulmadı.
- **Başka bir drone'a sıfır atış aktarım başarısız (ADR-0018, ADR-0019).** Sınıflandırıcı şans düzeyinde (pencere AUROC
  0,475 / 0,481; sensör zinciri eşlendiğinde 0,449); ayrıntı 4.7'dedir.
- **Gerçek O1'de TIDL hız ya da CPU kazancı sağlamadı.** Ayrıntı 4.8'dedir.
- **Test başlığı LOMO aralığının üstünde; OOF'ta bütçeye uyan alarm kuralı yok (ADR-0020).** Ayrıntı 4.9'dadır.

### 4.7 Dış doğrulama: DronePropA (ADR-0018, sıfır atış)

Protokol veri indirilmeden önce yazıldı (`docs/adr/0018-external-validation-dronepropa.md`). Dondurulmuş model
ve izleme katmanları, hiçbir eğitim ya da ayar yapılmadan başka bir dört rotorlu araçta (Quanser QDrone 2;
kenar kesiği, çatlak ve yüzey kesiği arızaları, 3 şiddet) çalıştırıldı. Alt küme: drone 1, hız SP1, 5 yörünge,
60 dosya; CPU FP32. Veri: DronePropA, CC BY 4.0 (Kaynakça 6). Bu bir O1 ölçümü değildir ve UAV-FD test
uçuşlarını kullanmaz.

| Ölçü | IMU 1 | IMU 2 |
|---|---|---|
| Sınıflandırıcı, pencere AUROC (sağlam ↔ arızalı) | 0,475 | 0,481 |
| Sınıflandırıcı, dosya AUROC | 0,511 | 0,329 |
| Sağlam pencerelerde anomali kararı (pencere havuzlu) | 0,725 | 0,573 |
| Sağlam uçuşlarda ANOMALY bölümü (919 s) | 15 | 15 |
| Öğren ve izle, havuzlanmış AUROC (skor/eşik) | 0,591 | 0,579 |

Kaynak: `benchmarks/dis_dogrulama_dronepropa.json` (ilk çalıştırma ekrana yazdırma satırında çöktü, sonuç
görülmeden düzeltilip `--after-crash` ile yeniden çalıştırıldı; dosyada kayıtlıdır).

Sınıflandırıcı bu araçta şans düzeyindedir ve sağlam uçuşun büyük kısmını anomali sayar. Etiketsiz "öğren ve
izle" katmanı şansın biraz üstündedir ama zayıftır.

**Çekince ve sensör zinciri eşlenmiş tekrar (ADR-0019).** İlk deneyde DronePropA'nın 1 kHz IMU sinyali yalnızca
kenar örtüşmesi süzgeciyle 375 Hz'e indirilmişti; eğitim verisindeki uçuş kontrolcüsü süzgeci (ivme 20 Hz,
jiroskop 46 Hz) uygulanmamıştı. Bu yüzden sonuç platform farkını girdi zinciri farkından ayıramıyordu. Ayrı bir ön
kayıtla (SP2 verisi indirilmeden önce commit edildi) deney, eğitim zinciriyle eşlenmiş girdiyle, hiç dokunulmamış
SP2 onay setinde (60 dosya) ve ikincil olarak SP1'de tek sefer tekrarlandı
(`docs/adr/0019-external-validation-matched-chain.md`, `benchmarks/dis_dogrulama_dronepropa_v2.json`).

| Ölçü (pencere AUROC; CPU FP32, O1 değil) | SP2 IMU 1 | SP2 IMU 2 | SP1 IMU 1 |
|---|---|---|---|
| İvme AC RMS / UAV-FD sağlam: ham → eşlenmiş zincir | 8,41 × → 0,90 × | 15,22 × → 0,78 × | 7,29 × → 0,80 × |
| Sınıflandırıcı, eşlenmiş zincir (A2) | **0,449** | 0,409 | 0,433 |
| Sınıflandırıcı, AdaBN tarzı yeniden standartlaştırma (A3, ham) | 0,580 | 0,591 | 0,478 |
| Öğren ve izle, doğal hız + harmonik, çok tekrardan (B5) | 0,894 | 0,812 | 0,643 |
| Öğren ve izle, değiştirilmemiş ADR-0018 yöntemi (B1) | 0,846 | 0,777 | 0,591 |

Girdi genliği UAV-FD düzeyine indirildiğinde de sınıflandırıcı şans düzeyindedir ve sağlam pencerelerin 0,969'unu
anomali sayar. Önceden yazılan kurala göre **"platform sınırı" yargısı savunulabilir:** başarısızlık yalnızca
eşlenmemiş zincirden gelmez. "Öğren ve izle" SP2'de 0,74–0,90 AUROC verir ve ön kayıtlı S2 kuralını geçer, ama bu
etiketsiz uyarlamanın kanıtı sayılmaz: değiştirilmemiş yöntem de SP2'de 0,846 verir, aynı yöntem SP1'de kuralı
geçemez (0,643) ve SP2'de arızalı uçuşların sağlam tekrarlardan farklı oturumda kaydedilmiş olması dışlanamaz.
Sabit eşikte arıza yakalama düşüktür (≤ %29). Sonuç: model ve izleme katmanları başka bir platforma doğrudan
taşınamaz; yeni bir platformda o platformun verisiyle uyarlama gerekir (ADR-0012 araçları).

### 4.8 Gerçek O1 kartında ölçümler (2026-12-11)

Ölçümler organizatörün uzaktan erişim laboratuvarındaki bir T3 Gemstone O1 kartında (TI AM67A / J722S; Ubuntu
22.04.5, çekirdek 6.12.24-ti, `t3-gem-o1-edgeai` 11.0-3, ONNX Runtime 1.15.0) yapılmıştır. Edge AI paketi kartta
yoktu; oturumda `apt` ile kuruldu ve kart bir kez yeniden başlatıldı. Kart masada hareketsizdi; uzakta olduğu için
fiziksel uyarım verilemedi. Jüri modeli değiştirilmedi. Kaynak: `benchmarks/o1_2026-12-11/README.md`.

| Ölçüm | TIDL (C7x/MMA) | CPU (Cortex-A53, 1 iş parçacığı) | Kaynak |
|---|---|---|---|
| Model tek başına, ort. / p99 (2000 tekrar) | 1,37 / 1,77 ms | 1,06 / 1,29 ms | `oturum_olcumleri/benchmark_*.txt` |
| Tepe RSS (model tek başına) | 58,0 MB | 50,1 MB | aynı |
| Tüm işlem hattı, pencere başına (aşama profili) | 13,3 ms | 13,0 ms | `oturum_olcumleri/profile_*.json` |
| Süreç CPU kullanımı, 30 s canlı (tek çekirdeğin yüzdesi) | %44,1 | %40,9 | `cpu_kullanimi.json` |

**Dürüst bulgu: bu modelde hızlandırıcı kazanç sağlamaz.** ≈24 bin parametrelik (ONNX), tek pencerelik bir modelde
TIDL'e veri aktarma ve çağrı maliyeti hesaplamanın kendisinden büyüktür; TIDL, CPU'dan hızlı değildir ve CPU yükünü
de azaltmaz. Tüm hattın büyük kısmı modelden değil izleme katmanlarından gelir (TIDL profilinde yenilik denetimi
2,8 ms, spektrum 2,5 ms, doğrulama 1,9 ms, çıkarım 1,7 ms). Gecikme hedefi (≤ 10 ms) iki arka uçta da karşılanır;
tüm hat 85,3 ms'lik pencere bütçesinin ~%16'sını kullanır. TIDL, yarışmanın hızlandırıcı koşulu ve daha büyük
modellere ölçeklenebilirlik için kullanılır; hız ya da CPU kazancı iddia edilmez.

| Ölçüm (gerçek O1, TIDL) | Sonuç | Kaynak |
|---|---|---|
| Gerçek ICM-20948, 3 s ham okuma | 1125 örnek, 375,0 Hz, 0 kayıp, 0 okuma hatası; örnek aralığı medyan 2,67 ms, en çok 3,78 ms; `az` = −9,71 m/s² (eğitimle aynı işaret) | `imu_ilk_okuma.txt` |
| 25 s canlı izleme | 234/234 pencere "boşta", alarm 0, 374,8 Hz, uçtan uca p95 10,8 ms, RSS 58,4 MB | `oturum_olcumleri/live_rest_ozet.json` |
| Öz-test tepkisi (x / y / z) | İvme 442,8 / 436,8 / 532,5 mg (gürültü ~1,2 mg); jiroskop 111,2 / 130,8 / 150,7 dps (gürültü ~0,09 dps) | `oturum_olcumleri/selftest.json` |
| Demo provası (öz-test uyarımı) | Cihaz anomalisi 8 Hz kare dalgada 0,92 s, 3 Hz'de 0,60 s; kapanınca 0,63 / 0,88 s'de bitti; 50 ms darbe yakalanmadı (6 pencere kuralı); dinlenmede yanlış cihaz-anomalisi bölümü 0; sınıflandırıcı etiketi dinlenme pencerelerinin 105/530'unda `abnormal_vibration` | `oturum_olcumleri/rehearsal_ozet.json` |
| Servis + MAVLink, 60 s | 679 pencere, yeniden başlama 0, sağlık 100; yerel UDP alıcısı 1195 MAVLink v2 çerçevesi (HEARTBEAT 58), gönderim hatası 0 | `servis_mavlink/` |
| 15 dk dayanıklılık | 10.546 pencere; etkin 372,0 Hz; çıkarım dakika başına 1,73–1,75 ms; RSS sabit 59,8 MB; yanlış anomali alarmı 0; **255 pencere (%2,4) `timestamp_gap`** | `dayaniklilik_15dk/ozet.json` |

Öz-test tepkisi kart dışı simülasyonun varsayılan değerinin (100 mg) yaklaşık 4–5 katıdır; demo, yazılım enjeksiyonu
yerine sensörün kendi öz-testiyle yapılabilir. 15 dakikalık testte geçersiz pencerelerin tamamı zaman damgası
boşluğundandır: sürücü sensörü donanım FIFO'su olmadan zamanlayıcıyla yoklar, Linux süreci kısa süre beklettiğinde
örnekler kaçar. Doğrulayıcı bu pencereleri doğru biçimde geçersiz sayar ve sistem alarm yerine SENSOR_INVALID'e
geçer; ancak bu kayıp, sentetik kaynakla yapılan kart dışı uzun süreli testlerde görülemezdi. Düzeltme (FIFO ile
okuma) yapılmamıştır. Oturumda ayrıca oturum betiğinin resmî betik çıktısını takım klasörünün içine yazdığı bir hata
bulundu ve düzeltildi; düzeltilmiş betik aynı oturumda `basarili` verdi.

### 4.9 Alan içi istatistiksel sağlamlık (ADR-0020; test verisine dokunulmadı)

Protokol sonuçlardan önce yazıldı (`docs/adr/0020-in-domain-statistical-rigour.md`); test uçuşları ve `test-seti/`
hiçbir analizde yüklenmedi, çalışma zamanı varsayılanları değişmedi. Bütçe kuralı gereği yalnızca tohum 1 koştu;
tohum değişkenliği ölçülmedi. Kaynak: `benchmarks/dogrulama_2026-12-12/`.

**(a) Bir-motor-dışarıda çapraz doğrulama (LOMO).** Her katta bir motorun iki arızalı uçuşu ve bir sağlam uçuş
dışarıda bırakıldı (`lomo_cv.json`).

| Dışarıdaki kat | Gerçek veri F1, resmî | Gerçek veri F1, 2 sınıf [uçuş bloğu %95] | 3 sınıf F1 |
|---|---|---|---|
| M1 + NO_FAULT1 | 0,4807 | 0,4807 [0,4288–0,5272] | 0,6530 |
| M2 + NO_FAULT2 | 0,3742 | 0,5613 [0,5164–0,6097] | 0,7055 |
| M3 + NO_FAULT4 | 0,5624 | 0,8437 [0,7983–0,8831] | 0,8944 |
| M5 + NO_FAULT3 | 0,7440 | 0,7440 [0,7222–0,7629] | 0,8279 |
| M6 + NO_FAULT1 | 0,7399 | 0,7399 [0,6712–0,7969] | 0,8263 |

Resmî tanımla ortanca 0,5624 (0,3742–0,7440), 2 sınıf görünümüyle ortanca 0,7399 (0,4807–0,8437). Resmî tanımda tek
bir gerçek pencere "darbe" denirse ortalamaya 0 değerli bir darbe F1'i girer; bu yüzden 2 sınıf görünümü de verilir.
**Test değeri 0,9249 iki görünümde de aralığın üstündedir:** test motoru M4 elverişli görünür ve başlık sayısı
beklenen genellemeyi iyimser gösterir. Uçuştan uçuşa değişkenlik de büyüktür: NO_FAULT1, dışarıda bırakıldığı iki
katta da yalnızca ~%45 doğru sınıflanmıştır.

**(b–g) Diğer analizler.**

- **Kesin aralıklar** (`guven_araliklari.json`, yeniden çalıştırma yok): testte (6, 3) kuralıyla 3 yanlış alarm
  bölümü, saatte 92,2 [19,0–269,3]; pencere bootstrap gerçek veri F1 0,9249 [0,8937–0,9529], bağımlı pencereler
  bağımsız sayıldığı için iyimser (dar).
- **Katlar dışı alarm kuralı** (`alarm_oof_secim.json`): 3,44 dk sağlam akışta mevcut (6, 3) kuralı 29 yanlış alarm
  bölümü verir (saatte 506,3); seçim verisinde 0'dı. Fark, ADR-0016 seçim yanlılığının doğrudan ölçüsüdür. 58 adayın
  hiçbiri sıfır bölüm bütçesini sağlamadı; varsayılan değişmedi. Kanıt biriktiren EWMA (λ 0,1) 3 bölüm ve 0,54 s
  ortanca gecikmeyle daha iyi bir takas gösterir, ama yalnızca 3,44 dakikaya dayanır.
- **Öğren-izle eşiği** (`ogren_izle_esik.json`): mevcut ×1,5 eşiği oturumlar arasında 8,29 dakikada 22 yanlış alarm
  verir; bütçeye uyan ×2,0 arızalı alarm oranını 0,3866'dan 0,0529'a düşürür. CUSUM aynı bütçede 0,2739 verir
  (öneri; çalışma zamanı değişmedi).
- **Darbe stres testi** (`darbe_stres.json`, doğrulama pencereleri): eğitimde olmayan kısa biçimlerde tespit
  0,9675–1,0; uzun tümsekte (40–100 ms) 0,88; jiroskop tepkisi genlikle ölçeklenince %50 tespit 0,683 g. Gerçek
  pencerelerde yanlış "darbe" normal 0/954, titreşim 2/2932.
- **Şiddet karıştırıcıları** (`siddet_kontrolleri.json`): üç sağlam uçuş gömmeden dengeli doğruluk 0,7219 ile ayrılır
  (şans 0,333); şiddet başlığı uçuş kimliğinden ayrıştırılamadı. LOMO şiddet ortancası 0,5724; test 0,802 üst uçta.
- **DLPF öykünmesi** (`dlpf_taramasi.json`, kart ölçümü değil): eğitim süzgeci yerine mevcut DLPF ayarı konunca gerçek
  veri F1 0,8938 → 0,7900; daha dar ayarlar (DLPFCFG 4–6) 0,46–0,62. Kartta titreşim altında karşılaştırılmalıdır.
- **Boşta kapısı marjı** (`bosta_kapisi_marj.json`, sentetik): sınıflandırıcı tek başına tüm hücrelerde %100 titreşim
  der; boşta kapısı 25–35 Hz'de 0,15–0,2 m/s² genlikte bozulur. Gerçek O1'nin masasında bozulmadı (Bölüm 4.8).

### 4.10 Genelleme iyileştirme denemesi (ADR-0021; ön kayıtlı, test verisine dokunulmadı)

Aynı beş LOMO katında üç aday önceden kaydedildi: (A) uçuş başına etiketsiz BatchNorm uyarlaması (AdaBN), (B) uçuş
düzeyi artırım (kazanç, zaman ölçekleme, bant sınırlı gürültü), (C) mixup. Karar kuralı: gerçek veri F1 (2 sınıf)
ortancasında en az +0,05, hiçbir katta 0,05'ten fazla düşüş yok, alan içi 3 sınıf F1'de en çok 0,01 düşüş.

| Kat | Taban | (A) AdaBN | (B) artırım | (C) mixup |
|---|---|---|---|---|
| M1 | 0,4807 | 0,3189 | 0,6531 | 0,4940 |
| M2 | 0,5613 | 0,2815 | 0,6170 | 0,5165 |
| M3 | 0,8437 | 0,4245 | 0,8342 | 0,8294 |
| M5 | 0,7440 | 0,2960 | 0,7342 | 0,7631 |
| M6 | 0,7399 | 0,3507 | 0,7707 | 0,7329 |
| **Ortanca** | **0,7399** | 0,3189 | 0,7342 | 0,7329 |

Üç aday da kuralı geçemedi; jüri modeli değişmedi. (B) en kötü iki katı belirgin iyileştirdi ama ortancayı
yükseltmedi. AdaBN her katta zarar verdi; keşif amaçlı bir kontrol, BatchNorm istatistikleri eğitim uçuşlarından
yeniden kestirildiğinde de aynı düşüşü gösterdi. Tek tohum (`benchmarks/dogrulama_2026-12-13/genelleme_lomo.json`).


## 5. İzleme sistemi, ürün modu ve uzaktan demo

Katmanların doğruluk sayıları doğrulama verisinden, gerçek uçuş akışlarının yeniden oynatılmasından, sentetik
senaryolardan, geliştirme makinesinden ya da ARM64 sunucu konteynerinden gelir; her birinin türü yanında
belirtilmiştir. Gerçek O1'de ölçülenler (gecikme profili, servis + MAVLink, uzaktan demo provası) açıkça "O1"
olarak işaretlenmiştir (kaynak `benchmarks/o1_2026-12-11/`).

### 5.1 Boru hattı mimarisi

Model her 128 örneklik pencereye (adım 32, 375 Hz) bir sınıf verir; `src/tiny_aero/monitor.py` bu çıktıyı bir
izleme sistemine çevirir. Çalışma zamanı ve doğrulama aynı `Monitor` sınıfını kullanır (`docs/ARCHITECTURE.md` §2).

1. **Sensör iş parçacığı:** ICM-20948 `/dev/spidev0.3` üzerinden okunur; örnekler sınırlı halka tampona girer.
2. **Doğrulayıcı (kural, model dışı):** donma, geçersiz değer, zaman boşluğu ve sıra dışı zaman damgası
   pencereyi geçersiz kılar; doyma ve aşırı zaman sapması yalnızca yumuşak bulgu olarak kaydedilir
   (`docs/ARCHITECTURE.md` §1). Bu bulgular model doğruluğuna sayılmaz.
3. **Boşta kapısı:** geçerli ve durağan pencereye `idle` etiketi verilir; bu bir model kararı değildir.
4. **Çıkarım:** tek çıkarımda sınıf, şiddet ve gömme çıkışları; düşük güvende `unknown`.
5. **Durum makinesi (histerezis):** NORMAL / SUSPECTED_ANOMALY / ANOMALY / SENSOR_INVALID / UNKNOWN / DEGRADED;
   girişte art arda 6 (ADR-0016; önceden 2), çıkışta 3 pencere (`docs/ARCHITECTURE.md` §4).
6. **CPU katmanları:** sağlık skoru (0–100) ve eğilim, alarm anında açıklama, bilinmeyen örüntü (bant
   enerjilerinde Mahalanobis), 3 s zaman sabitli şiddet yumuşatma ve isteğe bağlı "öğren ve izle" cihaz tabanı.

Yalnızca çıkarım C7x/MMA üzerinde TIDL ile çalışır (gerçek O1'de 14/14 düğüm doğrulandı); geri kalan her şey ARM
CPU'dadır (Şekil 6).

![Kart üzerindeki iş bölümü ve uzaktan demo düzeneği](duzenek.svg)

*Şekil 6: Planlanan düzenek: ICM-20948 → SPI → ARM CPU (okuma, doğrulama, izleme katmanları) ve C7x/MMA (TIDL
çıkarımı); geliştirici bilgisayarı yalnızca SSH, pano görüntüsü ve ekran kaydı için kullanılır; çıkarım orada yapılmaz. Bu düzen 2026-12-11'de uzaktan erişim kartında çalıştırıldı.*

### 5.2 Katmanların doğrulama sonuçları

Aşağıdaki sonuçların hiçbiri test setini kullanmaz; tek istisna, açıkça belirtilen cihaz tabanı testidir.

| Katman | Sonuç | Veri türü |
|---|---|---|
| Durum makinesi | Varsayılan: ANOMALY'ye giriş 6, çıkış 3 ardışık pencere (ADR-0016). Bu ayarın olay düzeyi sonuçları (test uçuşları, tek çalıştırma) Bölüm 4.5'tedir. Geçmiş: önceki 2 pencerelik ayar sağlam doğrulama uçuşunda 43 s'de 1 yanlış alarm epizodu vermişti (`benchmarks/dogrulama_2026-12-09/izleme_gercek_ucus_akislari.json`) | Gerçek uçuş, doğrulama (geçmiş ayar) |
| Sağlık uyarısı | Sağlam doğrulama uçuşunda yanlış uyarı 0. Kademeli bozulmada uyarı (94,89 s) ilk ANOMALY'den (92,07 s) sonra geldi; öncü süre iddia edilmez (aynı dosya) | Gerçek uçuş (doğrulama) + sentetik karışım |
| Açıklama | Doğru tahmin edilen titreşim pencerelerinin %62,8'inde (1711/2726) en çok 95–140 Hz bandı öne çıkıyor; ancak normal pencerelerin de %76,2'sinde (642/843) aynı bant öne çıkıyor. Bu bant rotor bandıdır, arızaya özgü bir imza değildir. Enjekte darbelerde (n=600) yön, sinyal enerjisiyle %99,2, model örtmesiyle %40,3 doğru (şans %33) (`benchmarks/dogrulama_2026-12-09/aciklanabilirlik.json`) | Doğrulama + sentetik |
| Bilinmeyen örüntü | Gürültü patlamalarının %99,6'sı, tek eksen donmasının %76'sı yakalandı; CNN'in "normal" dediği gürültü patlamalarının %98,8'i işaretlendi (`benchmarks/dogrulama_2026-12-09/bilinmeyen_oruntu.json`) | Sentetik |
| Öğren ve izle | Öznitelik türü yalnızca eğitim uçuşlarındaki sonuçlara göre seçildi (seçim kuralı eğitim/doğrulama sonuçları görüldükten sonra, test çalıştırılmadan önce değiştirildi). **Test (bir kez):** diğer sağlam uçuşta yanlış alarm 0, pencere AUROC 0,937; sabit eşikte M4 arızalı uçuşlarda alarm süresi düşük (%5,8 / %2,4) (`benchmarks/dogrulama_2026-12-09/ogren_izle_cihaz_tabani.json`) | Gerçek uçuş, test |

Açıklama katmanındaki %76,2 bulgusu bilinçli olarak raporlanmıştır: modelin 95–140 Hz'e dayanması, arızayı
o banttaki bir imzadan tanıdığı anlamına gelmez. Cihaz tabanı katmanında ise AUROC yüksek olmasına karşın
sabit eşik M4 arızalarında kısa alarm süresi veriyor; katman sınıflandırıcının kararını değiştirmez, yalnızca
`DEVICE_ANOMALY` epizotları kaydeder (README, "Teşhis ve uyarlama").

### 5.3 Gecikme profili

![ARM64 aşama gecikmeleri](rapor/gecikme_profili.png)

*Şekil 7: Pencere başına aşama gecikmeleri, ARM64 Neoverse-N1 sunucu konteyneri, CPU, tek iş parçacığı,
sentetik akış (O1 kartı değildir).*

`python -m tiny_aero profile` ile 1950 pencerede ölçülen **tüm boru hattı** ortalaması 1,48 ms, p99'u 3,43 ms'dir;
pencere bütçesi 85,3 ms (adım 32 / 375 Hz) olduğundan pay yaklaşık 24,9 kattır
(`benchmarks/dogrulama_2026-12-09/asama_gecikme_profili_arm64.json`). En pahalı aşamalar bilinmeyen örüntü
(0,30 ms) ve spektrumdur (0,27 ms); çıkarım aşaması 0,15 ms'dir. Açıklama yalnızca alarm girişinde çalışır
(ortalama 3,96 ms) ve toplama dahil değildir.

Resmî `calistir.py` ile raporlanan 0,103 ms ortalama ise **yalnızca model çıkarımıdır**
(`benchmarks/final_test_2026-12-10_v2/arm64_cpu_calistir_sonuc.json`). İki sayı arasındaki fark ön işleme,
doğrulama, izleme katmanları ve spektrumdan kaynaklanır; model süresi tüm hattın küçük bir parçasıdır.
Geliştirme makinesinde tüm hat 0,42 ms'dir (`benchmarks/dogrulama_2026-12-09/asama_gecikme_profili_gelistirme.json`).

**Gerçek O1'de** aynı profil (1950 pencere) TIDL ile pencere başına 13,3 ms (p99 14,6 ms), CPU arka ucuyla 13,0 ms
verir; bütçenin ~%16'sıdır. Kartın Cortex-A53 çekirdekleri ARM64 sunucudan belirgin biçimde yavaştır ve en pahalı
aşamalar yine izleme katmanlarıdır: yenilik denetimi 2,8 ms, spektrum 2,5 ms, doğrulama 1,9 ms, çıkarım 1,7 ms
(`benchmarks/o1_2026-12-11/oturum_olcumleri/profile_tidl.json`, `profile_cpu.json`). Model süresi tüm hattın
küçük bir parçası olduğundan hızlandırıcı tüm hattı kısaltmaz (Bölüm 4.8).

### 5.4 Ürün modu (ADR-0014)

`live` komutu bir demo aracıdır; gözetimsiz çalışma için `python -m tiny_aero serve --config <json>` eklendi
(`docs/adr/0014-service-mode.md`):

- **Yapılandırma ve kayıt:** katı tür denetimli JSON; JSONL kayıtları boyutla döndürülür.
- **Kendiliğinden toparlanma:** sensör/veri yolu hatasında artan bekleme ile yeniden açılış; `max_restarts`
  aşılırsa çıkış kodu 1 ve systemd devralır. Kesinti sırasında durum `RESTARTING` olarak raporlanır.
- **`status.json`:** atomik yazılır; durum, sağlık, çalışma süresi, yeniden başlatma sayısı, son hata.
- **systemd birimi:** `Restart=on-failure`, `NoNewPrivileges`; yalnızca takımın kendi kartına kurulur, paylaşılan
  uzaktan erişim kartlarına kurulmaz.
- **Pasif MAVLink v2:** yalnızca giden UDP, standart kütüphane; HEARTBEAT 1 Hz, `TA_HLTH`/`TA_PANOM`/`TA_STATE`/
  `TA_DEV`/`TA_SEV` değerleri, durum değişiminde STATUSTEXT. Komut göndermez. Çerçeveler pymavlink 2.4.50 ile
  bayt bayt aynıdır (`tests/test_mavlink.py`, 26 test).
- **Kalite kapısı:** `scripts/quality_gate.sh` test, lint, JSON/kabuk, resmî kontrol, sır taraması ve model
  SHA256 bütünlüğünü denetler.

ARM64 Ubuntu 22.04 konteynerinde simüle IMU ile 15 s'lik kuru çalıştırmada 15 HEARTBEAT, 171 NAMED_VALUE_FLOAT
ve 1 STATUSTEXT üretildi; SIGTERM ile çıkış kodu 0, son `status.json` STOPPED idi (`docs/adr/0014-service-mode.md`,
Doğrulama). Birim testlerinde simüle veri yolu hatasından sonra 1 yeniden başlatma ile toparlanma doğrulanır
(`tests/test_service.py`). **Gerçek O1'de** servis TIDL ile 60 s çalıştı: 679 pencere, yeniden başlama 0, sağlık
skoru 100; yerel UDP alıcısı 1195 MAVLink v2 çerçevesi aldı (HEARTBEAT 58, NAMED_VALUE_FLOAT 1131, STATUSTEXT 6),
gönderim hatası 0 (`benchmarks/o1_2026-12-11/servis_mavlink/`). systemd birimi paylaşılan karta kurulmadı; servis
gerçek bir uçuş kontrolcüsü ya da yer istasyonuyla denenmemiştir.

### 5.5 Uzaktan kart demosu (ADR-0013)

Takımın kendi kartı yoktur; demo organizatörün uzaktan erişim kartında çekilecektir. Forumdaki resmî geliştirici
cevabı (2026-12-10, /t/1049): "Uzaktan erişimle demo videosu çekmeye ilişkin herhangi bir kısıt
bulunmamaktadır." "Uzaktan Erişim" ve "Katılım" sayfaları ise hâlâ takımın kendi düzeneğini anar; takımın ek
sorusu yanıt bekler. Takım, yanıttan bağımsız olarak demoyu uzaktan erişim kartında çekmeye ve bunu videoda
açıkça belirtmeye karar vermiştir (`docs/BLOCKERS.md` B9). Uzaktan erişimle ilk oturum 2026-12-11'de yapılmış ve
akışın tamamı kartta prova edilmiştir; video kaydı henüz yapılmamıştır (B5). Organizatör, finalist takımlara O1 kartı verileceğini bildirmiştir
(`docs/DEMO_GUIDE.md`).

Uzaktaki karta dokunulamadığı için uyarım, ICM-20948'in kendi **öz-testi** ile yapılır: sensör ölçüm
elemanını kendisi saptırır; kart hareket etmez ve bu mekanik bir arıza değildir. Yedek, gerçek akışa etiketli
yazılım enjeksiyonudur. Etiketleme kod düzeyinde zorunludur (kaynak kimliği `+selftest`/`+inject`, `stimulus`
kaydı, panoda bant). Ana demo sinyali "öğren ve izle"dir; öz-test sırasında sınıflandırıcı etiketi arıza teşhisi
olarak yorumlanmamalıdır.

![Uzaktan demo simülasyonu](rapor/uzaktan_demo_simulasyon.png)

*Şekil 8: SİMÜLASYON (kart ölçümü değil): gerçek sürücü kodu simüle ICM-20948'e karşı çalıştırıldı; öz-test
büyüklükleri varsayımdır (2–400 mg).*

Simülasyonda kare dalga uyarımlarında cihaz anomalisi 0,33–0,46 s'de yakalandı; 50 ms darbe yalnızca ≥25 mg
varsayımında algılandı; dinlenmede yanlış bölüm 0 oldu (`benchmarks/dogrulama_2026-12-09/uzaktan_demo_simulasyon.json`).
Oturum betikleri ARM64 konteynerde kuru çalıştırmayla (simüle IMU, varsayılan öz-test 100 mg) gerçek zamanda
uçtan uca denendi: gecikmeler 0,30 / 0,33 / 0,32 s, dinlenmede yanlış bölüm 0
(`benchmarks/dogrulama_2026-12-09/uzaktan_oturum_kuru_calistirma.json`). Bu sonuçlar boru hattının mantığını
sınar, sensörün gerçek tepkisini değil.

**Gerçek O1'de** öz-test tepkisi ivmede 442,8 / 436,8 / 532,5 mg, jiroskopta 111,2 / 130,8 / 150,7 dps ölçüldü;
gürültünün yüzlerce katıdır ve simülasyonun varsayılan değerinin (100 mg) ~4–5 katıdır, bu yüzden yedek akışa gerek
kalmadı. TIDL + öz-test provasında cihaz anomalisi 8 Hz kare dalgada 0,92 s, 3 Hz'de 0,60 s'de yakalandı ve uyarım
kapanınca 0,63 / 0,88 s'de bitti; dinlenmede yanlış cihaz-anomalisi bölümü 0'dır (sınıflandırıcı etiketi ise dinlenme
pencerelerinin 105/530'unda `abnormal_vibration`; bu yüzden demo sinyali öğren-izledir). 50 ms'lik tek darbe, 6 ardışık pencere isteyen
alarm kuralı yüzünden beklendiği gibi alarm üretmedi. Kartta gecikmeler simülasyondakinden (0,30–0,46 s) uzundur
(`benchmarks/o1_2026-12-11/oturum_olcumleri/selftest.json`, `rehearsal_ozet.json`).


## 6. Sınırlamalar, yeniden üretim ve sonuç

### 6.1 Sınırlamalar

Aşağıdaki liste bir özettir; tam liste, ayrıntı ve kanıt dosyaları `docs/LIMITATIONS.md` dosyasındadır.

**Donanım ve ölçüm ortamı**

- **Gerçek O1 doğrulaması kısmi.** 2026-12-11'de uzaktan erişim kartında resmî betik (TIDL, `basarili`), gecikme, canlı ICM-20948, öz-test, demo provası, servis + MAVLink ve 15 dakikalık dayanıklılık ölçüldü (Bölüm 4.8). Kart hareketsiz ve uzaktaydı: fiziksel titreşim/darbe, gerçek bir İHA ve 15 dakikadan uzun ısınma doğrulanmadı; demo videosu henüz çekilmedi (`docs/BLOCKERS.md` B5). Eğitim, doğrulama ve izleme katmanlarının doğruluk sayıları O1 dışındadır (`docs/LIMITATIONS.md` md. 1).
- **TIDL bu modelde kazanç sağlamıyor.** Gerçek O1'de model TIDL ile 1,37 ms, CPU ile 1,06 ms; süreç CPU kullanımı %44,1 ↔ %40,9 (md. 29).
- **Yoklamalı sensör okuması zaman boşlukları üretiyor.** 15 dakikalık O1 testinde pencerelerin %2,4'ü `timestamp_gap` ile geçersiz; sistem doğru biçimde SENSOR_INVALID'e geçti, ama bu sürelerde izleme kördür. Donanım FIFO'lu okuma yapılmadı (md. 28).
- **INT8 kaybı.** TIDL emülasyonunda uç darbe pencerelerinde bir logit yaklaşık −3,25'te doyuyor; sınıf kararını nadiren etkiliyor (test argmax uyumu 0,983) (`docs/LIMITATIONS.md`, md. 6). Şiddet başlığında kayıp daha büyük: test şiddet macro F1 0,802 (CPU FP32) → 0,789 (INT8 emülasyonu) (`benchmarks/final_test_2026-12-10_v2/arm64_cpu_calistir_sonuc.json`, `x86_tidl_emulasyon_sonuc.json`); gerçek O1'de TIDL ile de 0,789.
- **Sensör okuma ve sensör zinciri.** Sürücü FIFO yerine 375 Hz'de yoklama yapar. Eğitim verisi ArduPilot'un filtrelediği IMU'dan, kart verisi ICM-20948 DLPF'sinden geçer; modelin en çok dayandığı ~100 Hz bileşeni iki zincirde de durdurma bandındadır. Bu, kart üstündeki en büyük alan farkı riskidir ve kartta titreşim altında doğrulanmadı; öykünmede mevcut DLPF ayarı gerçek veri F1'ini 0,8938'den 0,7900'a düşürüyor (Bölüm 4.9; `docs/LIMITATIONS.md`, md. 7–8).

**Veri ve genelleme**

- **Başka bir drone'a genelleme gösterilemedi (en önemli sınırlama).** Hiç eğitim yapılmadan başka bir dört rotorlu araçta (DronePropA, QDrone 2) sınıflandırıcı şans düzeyinde kaldı (pencere AUROC 0,475 / 0,481), sağlam pencerelerin %57–72'sini anomali saydı. Sensör zinciri eşlenmiş tekrarda (ADR-0019) da sonuç değişmedi (0,449; tüm varyantlarda ≤ 0,60). "Öğren ve izle" SP2'de 0,74–0,90 verdi ama karıştırıcı nedeniyle aktarılabilirlik kanıtı sayılmaz (`benchmarks/dis_dogrulama_dronepropa.json`, `dis_dogrulama_dronepropa_v2.json`, `docs/LIMITATIONS.md` md. 26). Yeni bir platformda uyarlama gerekir.
- **Test başlığı tek motora dayanıyor ve iyimser.** Bir-motor-dışarıda çapraz doğrulamada gerçek veri F1 ortancası resmî tanımla 0,5624 (0,3742–0,7440), 2 sınıf görünümüyle 0,7399; test değeri 0,9249 bu aralığın üstünde. Yalnızca tohum 1 koştu; tohum değişkenliği ölçülmedi (Bölüm 4.9; md. 27, 31).

- **Alan farkı (İHA → masa).** Model uçan bir hexarotorun titreşimiyle eğitildi. Sentetik "masada duran kart" vekilinde seçilen model pencerelerin 400/400'ünü `abnormal_vibration` olarak sınıflıyor; durağan durumda NORMAL kararı modelden değil, kural tabanlı boşta kapısından (`idle`) gelir. 30 Hz / 2 m/s² sinüs vekili %100 `impact_or_shock` sınıflanıyor (`benchmarks/dogrulama_2026-12-09/dayaniklilik.json`, `bilinmeyen_oruntu.json`). Masadaki bir fanın hangi sınıfı alacağı kartta ölçülmeden bilinemez.
- **Darbe sınıfı yarı sentetik.** Gerçek pencerelere modellenmiş şok eklenerek üretildi ve kolay ayırt ediliyor (test F1 1,0). Bu yüzden yalnızca gerçek pencerelerden hesaplanan macro F1 ayrıca verilir: 0,925 (CPU FP32), 3 sınıflı 0,950'ye karşı (`benchmarks/final_test_2026-12-10_v2/arm64_cpu_calistir_sonuc.json`).
- **Tek veri seti, tek platform, küçük veri.** Tüm etiketli veri UAV-FD'nin 18 uçuşundan gelir; doğrulama ve test birkaç uçuştan oluşur, güven aralıkları geniştir (`docs/DATASET_CARD.md`; `docs/LIMITATIONS.md`, md. 5). Örnek: sağlam test uçuşlarında 117,2 s'de 3 yanlış alarm için tam Poisson %95 aralığı 0,62–8,77 olaydır (`benchmarks/guven_araliklari.json`).
- **Montaj varsayımı.** Dayanıklılık düz montaj için sağlandı; tam 3B rastgele yönelimde doğrulama F1 0,743'e düşer (`docs/LIMITATIONS.md`, md. 4).
- **Şiddet uçuş koşullarıyla karışabilir.** Her motor ve hasar düzeyi için tek uçuş vardır; görülmemiş M4 motorunda %10 hasarlı pencerelerin %32'si (60/187) `hafif` sayıldı. Negatif kontrolde üç sağlam uçuş gömmeden dengeli doğruluk 0,7219 ile ayrılıyor (şans 0,333); şiddet LOMO ortancası 0,5724 (`docs/LIMITATIONS.md`, md. 17).

**İzleme katmanları ve demo**

- **Olay düzeyinde yanlış alarm ve gecikme takası (ADR-0016).** Varsayılan ayarla sağlam test uçuşlarında 117 s'de hâlâ 3 yanlış alarm bölümü var; kalıcılık artırıldığı için hafif hasarda tespit 4,7–4,9 s'ye uzadı ve seçim verisindeki gecikme teste tam taşınmadı (md. 25; Bölüm 4.5). Modelin görmediği uçuşlarda (katlar dışı) aynı kural 3,44 dakikada 29 yanlış alarm bölümü verdi ve bütçeye uyan aday bulunamadı (md. 30; Bölüm 4.9).
- **Sağlık uyarısı öncü süre sağlamıyor.** Sentetik kademeli bozulmada sağlık uyarısı (94,89 s) sınıflandırıcı alarmından (92,07 s) sonra geliyor; "erken uyarı" iddiası yoktur (md. 11).
- **Cihaz tabanı.** Bir uçuştan öğrenilen taban sağlam ikinci uçuşta 5,1 epizot/dk yanlış alarm verdi; sabit eşik tutucu olduğundan M4 arızalı test uçuşlarında alarm süresi yalnızca %5,8 ve %2,4. Oturumlar arası mevcut ×1,5 eşiği 8,29 dakikada 22 yanlış alarm verir; CUSUM aynı bütçede daha duyarlıdır (öneri) (md. 19–20).
- **Açıklamalar ve bilinmeyen örüntü dedektörü sınırlı.** Frekans açıklaması rotor bandına (95–140 Hz) dayanır ve bu bant normal pencerelerde de baskındır (%76,2); açıklama fiziksel neden değil model duyarlılığı bildirir. Dedektör küçük tek öznitelik kaymalarına duyarsızdır (md. 12–13).
- **Güven kalibrasyonu çevrimdışı.** Sıcaklık CPU FP32 logitlerinde uyduruldu; gerçek O1'de TIDL çıktılarında ECE 0,0640 → 0,0223 (md. 22).
- **Uzaktan demo uyarımı fiziksel değil.** Demo, IMU öz-test uyarımı ya da etiketli yazılım enjeksiyonu kullanır; bu, mekanik arıza tespitinin kanıtı değildir. Öz-test tepkisi gerçek O1'de güçlü ölçüldü (ivme ~437–533 mg); `rapor/uzaktan_demo_simulasyon.png` ise bir ölçüm değil simülasyondur (md. 24; `docs/adr/0013-remote-board-demo.md`).
- **Kapsam dışı ve izlenebilirlik.** Arızalı motor konumu (araştırmada ortalama macro F1 0,56), barometre/pusula füzyonu ve dijital ikiz üründe yok. `run.json` dosyalarında `git_sha` "unknown"dır; sonuçlar modele ONNX SHA256 ile bağlıdır (md. 15–16, 23).

### 6.2 Yeniden üretim

Komutlar `takimlar/0rce/` içinden çalıştırılır; ayrıntılı sıra `docs/REPRODUCIBILITY.md` dosyasındadır. Eğitim ortamı Python 3.10, torch 2.5.1, numpy 1.26.4, onnx 1.16.2, onnxruntime 1.19.2'dir.

| Adım | Komut | Beklenen / not |
|---|---|---|
| Resmî biçim denetimi | `python3 olcum/kontrol.py --takim 0rce` (repo kökünden) | Teslim yapısı geçerli |
| Resmî değerlendirme | `sudo python3 olcum/calistir.py --takim 0rce` | Gerçek O1'de `basarili`, macro F1 0,9499 (TIDL, `tidl_aktif` 1); O1 dışı ARM64'te 0,9500 (CPU FP32), x86'da 0,9499 (TIDL INT8 emülasyonu) |
| Kart ölçümleri | `bash scripts/remote_session.sh` (içinde `scripts/board_day.sh`) | `benchmarks/o1_<tarih>/`; ilk oturum `benchmarks/o1_2026-12-11/` |
| Yerel kalite kapısı | `bash scripts/quality_gate.sh` | pytest, ruff, kabuk sözdizimi, JSON geçerliliği, `kontrol.py`, gizlilik taraması, manifest ↔ ONNX SHA256 |
| Testler | `python -m pytest -q tests` | Tümü geçer; güncel sayı `docs/TESTING.md` |
| Veri hazırlama | `python -m training.prepare_data --config training/configs/dataset_375hz.json [--export-test-set]` | Sabit tohumlar |
| Deney ve seçim | `training.run_experiments --seeds 1,2,3`, `training.robustness`, `training.baselines`, `training.hypotheses`, `training.collect_results` | Seçim kuralı ADR-0006/0007 |
| Paketleme, şiddet başlığı | `training.package_model`, `training.severity select` / `test` | `test` yalnızca bir kez çalışır |
| TIDL derleme | `training/tidl/run_on_host.sh`, `training.tidl.install_artifacts` | edgeai-tidl-tools 11_00_06_00 (x86 Docker) |
| Sağlık katmanı | `training.fit_ood`, `training.validate_monitor`, `training.validate_explain`, `training.validate_baseline` | Test seti kullanılmaz |
| Rapor şekilleri | `python -m training.make_report_figures` | Şekiller yalnızca repodaki kanıt dosyalarından üretilir |

**Veri bütünlüğü.** Ham UAV-FD dosyaları Zenodo kaydı 7648996'dan indirilir ve MD5'leri kayıt meta verisiyle karşılaştırılır. Hazırlanan bölmelerin x+y SHA256 özetleri `dataset_manifest.json` içindedir: train 14.010 pencere (`b4da604961015db9…`), doğrulama 5.828 (`1852b97012096466…`), test 1.022 (`5066c6e4b0a4d4a3…`). `test-seti/` 480 dosyadır ve her dosyanın SHA256'sı `test-seti/etiketler.csv` içindedir. Beklenen model özetleri: v1 ONNX `a286798f8013c775…` (11/11 düğüm hızlandırıcıda), v2 ONNX `3f25a9a156d0f52f…` (14/14 düğüm; x86 derleyici raporu) (`docs/REPRODUCIBILITY.md`).

**Yeniden eğitim için gerekenler.** UAV-FD ham verisi (repoda değil; `~/code/tiny-aero-data/` altında tutulur), PyTorch kurulu bir Python 3.10 ortamı ve TIDL derlemesi için x86-64 Docker sunucusu. Eğitim CPU'da deterministik ayarlarla yapılır; farklı donanım veya iş parçacığı sayısında küçük sayısal farklar oluşabilir.

### 6.3 Sonuç ve gelecek çalışmalar

Tiny-Aero, ICM-20948 IMU penceresinden normal, anormal titreşim ve darbe/şok sınıflarını ayıran, TIDL için derlenmiş küçük bir CNN (TinyMotionNet) ile bunun etrafındaki izleme katmanlarını ve ürün modunu bir araya getirir. Ön kayıtlı test setinde 3 sınıflı macro F1 0,950, yalnızca gerçek pencerelerde 0,925'tir (ARM64 CPU FP32; `benchmarks/final_test_2026-12-10_v2/arm64_cpu_calistir_sonuc.json`). TIDL INT8 emülasyonu aynı sonucu 0,9499 ile verir (`benchmarks/final_test_2026-12-10_v2/x86_tidl_emulasyon_sonuc.json`). Gerçek O1'de resmî betik TIDL etkin olarak `basarili` vermiş ve aynı sonucu (0,9499) 1,47 ms ortalama çıkarımla üretmiştir (`benchmarks/o1_2026-12-11/resmi_calistir/ozet.json`); bu küçük modelde hızlandırıcı CPU'ya göre hız ya da CPU kazancı sağlamamış, yoklamalı sensör okuması 15 dakikada pencerelerin %2,4'ünü geçersiz kılmıştır. Test başlığı tek bir görülmemiş motora dayanır ve bir-motor-dışarıda aralığının (gerçek veri F1 ortancası 0,56–0,74) üstündedir; beklenen genelleme daha düşüktür (ADR-0020). Başka bir drone'da sıfır atış dış doğrulama, sensör zinciri eşlendiğinde de başarısız oldu (ADR-0018, ADR-0019); sistem şu haliyle eğitildiği platforma özgüdür.

Öncelik sırasıyla gelecek çalışmalar:

1. **Kart üstü sensör okumasının düzeltilmesi ve fiziksel doğrulama.** ICM-20948 donanım FIFO'su ile okuma ve 15 dakikalık testin kartta yinelenmesi; titreşim altında DLPF 23,9 Hz ile atlatma + yazılım FIR süzgecinin karşılaştırılması; gerekirse kart kayıtlarıyla başlık uyarlaması (ADR-0012; uyarlanmış model yalnızca demoda kullanılır).
2. **Genelleme.** ADR-0020'nin tohum 2 ve 3 koşuları; yeni platformda az etiketli veriyle uyarlama; kanıt biriktiren alarm kuralları (EWMA/CUSUM) için daha uzun sağlam akış verisi.
3. **Gerçek arıza kayıtları.** Yarı sentetik darbe yerine gerçek darbe ve kademeli bozulma kayıtları; şiddet başlığı için her hasar düzeyinde birden çok uçuş.
4. **Yerel (native) çalışma zamanı.** Python yoklama döngüsü yerine FIFO/kesme tabanlı okuma ve C/C++ çalışma zamanı ile zamanlama belirsizliğinin azaltılması.
5. **Çoklu sensör füzyonu.** Barometre, pusula ve motor telemetrisi; ancak etiketli veri ve kart doğrulaması olduğunda.

### 6.4 Kaynakça

1. A. Baldini, L. D'Alleva, R. Felicetti, F. Ferracuti, A. Freddi, A. Monteriù, "UAV-FD: a dataset for actuator fault detection in multirotor drones", *2023 International Conference on Unmanned Aircraft Systems (ICUAS)*, doi:10.1109/ICUAS57906.2023.10156060. Veri: Zenodo, doi:[10.5281/zenodo.7648996](https://doi.org/10.5281/zenodo.7648996), CC BY 4.0.
2. TDK InvenSense, *ICM-20948 World's Lowest Power 9-Axis MEMS MotionTracking Device*, veri sayfası DS-000189.
3. Texas Instruments, *edgeai-tidl-tools*, sürüm 11_00_06_00, https://github.com/TexasInstruments/edgeai-tidl-tools.
4. MAVLink Development Team, *MAVLink Developer Guide / Common Message Set (MAVLink v2)*, https://mavlink.io.
5. ONNX Runtime Developers, *ONNX Runtime*, https://onnxruntime.ai (TIDLExecutionProvider için TI'ın `onnxruntime_tidl` dağıtımı).
6. Ismail, Elshaar, Abdallah, Quan, "Motion Trajectories Dataset for Commercial Drones with Defective Propellers" (DronePropA), *Data in Brief* 60 (2025) 111589. Veri: Mendeley Data, doi:[10.17632/ftdyxrr3c5.1](https://doi.org/10.17632/ftdyxrr3c5.1), CC BY 4.0. Yalnızca sıfır atış dış doğrulamada kullanıldı (ADR-0018); repoda kopyası yoktur.


