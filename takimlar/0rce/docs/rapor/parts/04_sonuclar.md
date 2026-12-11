## 4. Sonuçlar ve bilimsel bulgular

Bu bölümdeki sayıların hiçbiri T3 Gemstone O1 kartında ölçülmemiştir. Kart üstü çalıştırma donanım erişimi
beklemektedir (`docs/BLOCKERS.md`). 4.1 model dondurulduktan sonra test verisinden, 4.2–4.3 doğrulama bölmesinden
gelir; 4.4–4.6'da her sayının hangi bölmeden geldiği ayrıca belirtilmiştir. 4.7, UAV-FD dışındaki bir veri setinde
(DronePropA) yapılan sıfır atış dış doğrulamadır.

### 4.1 Final test sonuçları

Dondurulmuş model (`tmn-w-375hz-dcyf-sev-v2`, `model/manifest.json`) resmî `olcum/calistir.py` ile `test-seti/`
üzerindeki 480 pencerede değerlendirildi. Sınıflandırma yolu ilk final model v1 ile bit düzeyinde aynıdır
(`docs/BENCHMARKS.md`).

| Metrik | ARM64 sunucu, CPU FP32 | x86 TIDL INT8 emülasyonu | O1 (TIDL, C7x/MMA) |
|---|---|---|---|
| Gerçek veri macro F1 (320 örnek; normal ↔ titreşim) | 0,925 | 0,925 | kartta ölçülecek |
| 3 sınıf macro F1 (darbe yarı sentetik) | 0,950 (0,949951) | 0,950 (0,949904) | kartta ölçülecek |
| F1 normal / titreşim / darbe | 0,927 / 0,923 / 1,000 | 0,928 / 0,922 / 1,000 | kartta ölçülecek |
| Şiddet macro F1 / doğruluk (320 gerçek örnek) | 0,802 / 0,834 | 0,789 / 0,825 | kartta ölçülecek |
| Yalnızca model çıkarımı: FPS | 7599,6 | 422,2 (emülasyon süresi; C7x hızı değildir) | kartta ölçülecek |
| Yalnızca model çıkarımı: ort. / p95 gecikme (ms) | 0,103 / 0,124 | 2,31 / 2,81 (emülasyon süresi; C7x hızı değildir) | kartta ölçülecek (hedef ≤ 10 ms) |

Kaynak: `benchmarks/final_test_2026-12-10_v2/arm64_cpu_calistir_sonuc.json`,
`benchmarks/final_test_2026-12-10_v2/x86_tidl_emulasyon_sonuc.json`. Gecikme ve FPS önişlemeyi içermez; batch 1,
tek iş parçacığıdır. x86 emülasyon süresi C7x hızını göstermez (`docs/BENCHMARKS.md`).

**Belirsizlik.** Wilson %95 güven aralıkları: 3 sınıf doğruluk 456/480 = 0,950 (0,927–0,966); sınıf duyarlılıkları
normal 153/160 (0,912–0,979), titreşim 143/160 (0,836–0,933), darbe 160/160 (0,977–1,000)
(`benchmarks/guven_araliklari.json`, `python -m training.confidence_intervals`). Pencereler örtüşür (adım 32 / 128)
ve yalnızca 4 test uçuşundan gelir; bu aralıklar bağımsız örnek varsayar ve gerçek belirsizliği olduğundan dar
gösterir.

INT8 emülasyonu ile FP32 arasındaki macro F1 farkı yaklaşık 0,00005'tir; pencere bazında karar uyumu 0,983'tür
(`tidl_cpu_argmax_uyumu`, `x86_tidl_emulasyon_sonuc.json`). Bu, H3 hipotezini (INT8 kuantalama başarımı korur)
emülasyon düzeyinde destekler; kartta doğrulanmamıştır. Şiddet başlığında INT8 kaybı daha büyüktür (1,3 puan,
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
veri gerektirir.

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
- **Başka bir drone'a sıfır atış aktarım başarısız (ADR-0018).** Sınıflandırıcı şans düzeyinde (pencere AUROC
  0,475 / 0,481); ayrıntı ve önemli çekince 4.7'dedir (`benchmarks/dis_dogrulama_dronepropa.json`).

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

**Çekince: girdi zinciri eşlenmedi.** DronePropA'nın 1 kHz IMU sinyali yalnızca kenar örtüşmesi süzgeciyle
375 Hz'e indirildi. Eğitim verisindeki uçuş kontrolcüsü alçak geçiren süzgeci (ivme 20 Hz, jiroskop 46 Hz;
`docs/LIMITATIONS.md` md. 8) ya da kartın DLPF'si uygulanmadı. Model, eğitim ve dağıtım zinciri yerine **filtresiz
1 kHz zincirle** beslendi. Bu yüzden sonuç, platform farkını girdi zinciri farkından ayıramaz. Sensör zinciri
eşlenmiş, ön kayıtlı yeniden test (ADR-0019, daha önce kullanılmamış veriyle) devam ediyor; sonucu bu raporda
yoktur. O zamana kadar ihtiyatlı sonuç şudur: model ve izleme katmanları başka bir platforma doğrudan
taşınamaz; yeni bir platformda o platformun verisiyle uyarlama gerekir (ADR-0012 araçları).
