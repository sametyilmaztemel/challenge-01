# ADR-0020: Test verisine dokunmadan alan içi istatistiksel sağlamlık (ön kayıt)

- Durum: Kabul, **hiçbir analiz çalıştırılmadan önce yazıldı** (2026-12-11). Bu dosyadaki "Karar" bölümü
  sonuçlar görüldükten sonra değiştirilmez; sapma olursa "Sonuç" bölümünde gerekçesiyle yazılır.
- İlgili: [ADR-0006](0006-model-selection-rule.md)/[0007](0007-mounting-constrained-robustness.md) (E08yfw tarifi),
  [ADR-0008](0008-damage-severity-head.md) (şiddet başlığı), [ADR-0009](0009-device-baseline-learning.md) (öğren ve izle),
  [ADR-0015](0015-event-level-evaluation.md)/[0016](0016-alarm-persistence.md)/[0017](0017-alarm-voting.md) (olay düzeyi,
  alarm kuralları), [ADR-0013](0013-remote-board-demo.md) (uzaktan demo).
- Sonuç dosyaları: `benchmarks/dogrulama_2026-12-12/` (her JSON `git_commit` alanı taşır).

## Bağlam

Başlıktaki test sonucu (gerçek veri macro F1 0,9249) tek bir test motoruna (M4) ve dört uçuşa dayanır; güven
aralığı yoktur. Alarm kalıcılığı (ADR-0016/0017) modelin eğitildiği uçuşlarda seçildi; bu, kısa kalıcılığı
kayırır. Darbe sınıfı eğitimde kullanılan üreteçle değerlendirilir (F1 = 1,0 büyük ölçüde üreteç
tekrarıdır). Şiddet başlığı uçuş kimliğini öğreniyor olabilir. ICM-20948 DLPF ayarının ve hareketsiz kartta
boşta kapısının etkisi ölçülmemiştir. Bu ADR, bu soruları **test uçuşlarına (NO_FAULT5, NO_FAULT6,
FAULT_M4_5, FAULT_M4_10) ve `test-seti/`'ne hiç dokunmadan** cevaplamak için analizleri ve karar kurallarını
önceden sabitler.

## Genel kurallar

- **Test kullanımı: yok.** Hiçbir betik test uçuşlarını ya da `test-seti/`'ni yüklemez; betikler yüklenen
  uçuş listesinde test uçuşu varsa hata verir. Test için yalnızca daha önce commit edilmiş özet sayılar
  (`benchmarks/final_test_*`, `benchmarks/dogrulama_2026-12-09/*_test*.json`) okunur (analiz b).
- **SCI-09 (test uçuşlarında IMU_1/IMU_2 tekrar denetimi): atlanır.** Bu paket teste erişmez.
- **Jüri modeli dondurulmuştur.** `model/`, `test-seti/`, `degerlendir.sh` değişmez. Çalışma zamanı
  varsayılanları (`EventConfig`, öğren-izle eşiği) bu çalışmada **değiştirilmez**; sonuçlar öneri olarak
  raporlanır, benimsenmesi ayrı bir karardır.
- **Veri:** UAV-FD işlenmiş 375 Hz pencereleri (`processed/uavfd_375hz_w128`, adım 64, IMU 0–2) ve ham
  `.mat` dosyalarından kurulan sürekli akışlar (IMU 0, en uzun havadaki bölüm, adım 32; ADR-0015 ile aynı).
- **Tekrar üretilebilirlik:** tüm rastgele tohumlar aşağıda sabittir; her JSON `git_commit`, veri hash'leri
  ve kullanılan uçuş listesini içerir.
- **Hesap bütçesi (çalıştırmadan önce):** E08yfw tarifinde 60 dönemlik bir eğitim, mevcut kayıtlara göre bu
  makinede (Apple M2, 2 iş parçacığı) yaklaşık 5 dk sürer (`runs/E08yfw_s*/run.json`, `train_seconds`
  ≈ 292–297 s). 5 kat × 3 tohum = 15 eğitim; 4 paralel işle tahmini ≈ 25–35 dk. **Üç tohum kullanılır.**
  Geri çekilme kuralı: ilk dört eğitimin ortalaması 15 dk'yı aşarsa yalnızca tohum 1 tamamlanır ve bu
  durum "Sonuç" bölümünde yazılır.

## Karar (protokol, değiştirilmez)

### (a) Bir-motor-dışarıda çapraz doğrulama (LOMO), SCI-03

- **Katlar:** test dışı 5 motor M1, M2, M3, M5, M6. Her katta dışarıda tutulan uçuşlar: o motorun %5 ve %10
  uçuşu + bir sağlam uçuş. Sağlam eşleme sabittir: M1 → NO_FAULT1, M2 → NO_FAULT2, **M3 → NO_FAULT4**
  (orijinal doğrulama bölmesi), M5 → NO_FAULT3, M6 → NO_FAULT1 (dört sağlam uçuş beş kata yetmediği için
  NO_FAULT1 iki katta dışarıda kalır).
- **Eğitim kümesi:** kalan 11 test dışı uçuşun (3 sağlam + 8 arızalı) gerçek pencereleri; sıra
  `prepare_data.FLIGHTS` sırasıdır. M3 katı, orijinal eğitim/doğrulama bölmesinin birebir aynısıdır
  (tekrar üretim denetimi: bu katın held-out'ta seçilen F1'i `runs/E08yfw_s{1,2,3}` doğrulama F1'leriyle
  karşılaştırılır).
- **Dışarıda tutulan kümeye darbe:** dışarıdaki gerçek pencerelerden `inject_impact` ile, tohum 101 ve
  `impact_fraction` 0,3333 (orijinal doğrulama kurgusu). M3 katında orijinal `val.npz` olduğu gibi kullanılır.
- **Tarif:** E08yfw, `training/train.py` değiştirilmeden (60 dönem, AdamW + OneCycle, sınıf ağırlıklı kayıp,
  ivme DC çıkarımı, yaw/ters çevirme döndürmesi, ölçek 0,1, gürültü 0,02, genişlik 24-48-96). Normalizasyon
  katın eğitim kümesinden. Tohumlar 1, 2, 3.
- **Kontrol noktası:** birincil = **son dönem** (dışarıdaki veriye hiç bakılmaz). İkincil = dışarıdaki kümede
  en iyi dönem (orijinal tarifin doğrulama seçimi; iyimserdir, yalnızca karşılaştırma için).
  `train.py`'ye yalnızca son dönemi de kaydeden bir seçenek (`--save-last`) eklenir; eğitim davranışı değişmez.
- **Birincil ölçü:** dışarıdaki gerçek pencerelerde **gerçek veri macro F1** (`metrics.classification_report`,
  resmî değerlendirmedeki tanımın aynısı). İkincil: 3 sınıf macro F1 (eklenmiş darbelerle), uçuş başına
  doğruluk (Wilson %95).
- **Dağılım:** 15 değer (5 motor × 3 tohum): ortanca, en küçük–en büyük; motor başına tohum ortalaması;
  ayrıca tüm katların birleştirilmiş katlar-dışı (OOF) tahminleriyle havuzlanmış F1.
- **Uçuş bloğu bootstrap:** blok = (uçuş, ⌊t0 / 5 s⌋), aynı zamandaki tüm IMU pencereleri aynı blokta.
  Her uçuşun blokları kendi içinde yerine koyarak örneklenir (sınıf dengesi korunur), 2000 tekrar, tohum
  20261212, yüzdelik %95 aralık. Kat×tohum başına ve havuzlanmış OOF için.
- **Yorum kuralı:** test değeri 0,9249 LOMO [en küçük, en büyük] aralığındaysa "test, beklenen dağılımla
  tutarlı"; en büyüğün üstündeyse "test motoru elverişli, test iyimser olabilir"; en küçüğün altındaysa
  "test kötümser". Belgelerde test sayısının yanına LOMO ortancası ve aralığı "beklenen genelleme" olarak
  yazılır (bütünleştirme WP-1'e aittir).

### (b) Mevcut sayılar için kesin aralıklar (yeniden çalıştırma yok), SCI-03

Yalnızca commit edilmiş dosyalardan:
- **Poisson kesin (Garwood) %95:** yanlış alarm bölümleri, ADR-0015 testi (8 / 117,2 s) ve ADR-0016 testi
  (3 / 117,2 s); saat başına dönüşüm. Öğren-izle test bölümleri (`ogren_izle_cihaz_tabani.json`).
- **Wilson %95:** test sınıf duyarlılıkları (normal, titreşim, darbe), şiddet testinde uçuş başına doğruluk,
  başlangıç tespiti 4/4.
- **F1 için bootstrap:** test pencere tahminleri commit edilmediği ve test yeniden çalıştırılmayacağı için
  uçuş bloğu bootstrap'i testte **yapılamaz**. Bunun yerine karışıklık matrisi commit edilmiş yüzdelerden
  yeniden kurulur (yeniden hesaplanan ölçüler commit edilmiş değerlerle 1e-6 içinde eşleşmezse "kurulamadı"
  yazılır) ve pencere düzeyinde (iid, çok terimli) bootstrap uygulanır (2000 tekrar, tohum 20261212). Bu
  aralık, uçuş içi bağımlılığı yok saydığı için **iyimser (dar)** olarak etiketlenir; uçuş bloğu bootstrap'i
  (a)'daki LOMO sonuçlarında verilir. Şiddet macro F1 için commit edilmiş karışıklık matrisi kullanılır.

### (c) Katlar-dışı (OOF) alarm kuralı seçimi, SCI-04

- **Akışlar:** her katta, o katın son dönem modeliyle (tohum başına ayrı) sürekli akış pencere
  olasılıkları: dışarıdaki sağlam akış (5 akış; NO_FAULT1 iki farklı katın modeliyle), dışarıdaki arızalı
  akışlar (10), ADR-0015 eklenmiş başlangıç akışları sağlam(k) → Mk_5 ve sağlam(k) → Mk_10 (10; %60 / %20 /
  0,2 s / 10 s kuralı).
- **Pencere kararı:** argmax sınıfı; durum makinesi çalışma zamanının `EventStateMachine`'idir. Bilinen
  basitleştirme: UNKNOWN eşiği ve boşta kapısı uygulanmaz (havadaki uçuşta boşta kapısı devreye girmez;
  UNKNOWN eşiği kata özgü değildir).
- **Adaylar:**
  - ardışık (ADR-0016 ızgarası): `enter` ∈ {2, 3, 4, 6, 8, 12} × `exit` ∈ {3, 6};
  - oylama (ADR-0017 ızgarası): (k, n) ∈ {(4,6), (4,8), (5,8), (6,8), (6,10), (8,12), (6,12), (9,12)}, `exit` 3;
  - **CUSUM**, z_t = logit(1 − P(normal)), [−6, 6] aralığına kırpılmış:
    S_t = min(2h, max(0, S_{t−1} + z_t − κ)); S_t ≥ h olunca ANOMALY, S_t = 0 olunca çıkış;
    κ ∈ {0, 1, 2}, h ∈ {2, 4, 8, 12, 16, 24};
  - **EWMA**: E_t = λ z_t + (1 − λ) E_{t−1} (E_0 = z_0); E_t ≥ c olunca ANOMALY, E_t < c − 2 olunca çıkış;
    λ ∈ {0,05, 0,1, 0,2, 0,3, 0,5}, c ∈ {−1, 0, 1, 2}.
- **Ölçüler (3 tohum havuzlanmış):** sağlam akışlarda ANOMALY bölümü sayısı ve saat başına; arızalı akışlarda
  2 s sonrası ANOMALY oranı; eklenmiş başlangıç tespiti (≤ 10 s) ve gecikme (ortanca, en kötü).
- **Sabit yanlış alarm bütçesi:** 10 dakikada en fazla 1 bölüm; izin verilen bölüm = ⌊havuzlanmış sağlam
  dakika / 10⌋.
- **Kısıtlar:** bütçe; tüm eklenmiş başlangıçlar 10 s içinde tespit; arızalı ANOMALY oranı ortalaması ≥ 0,85.
- **Amaç:** kısıtları sağlayanlardan **ortanca OOF gecikmesi** en küçük olan; eşitlikte en kötü gecikme, sonra
  aile sırası (ardışık < oylama < EWMA < CUSUM), sonra ızgaradaki sıra.
- **Hiçbiri sağlamazsa:** öneri yapılmaz; yanlış alarm × ortanca gecikme Pareto cephesi raporlanır.
- **Varsayılan değişmez, test çalıştırılmaz.** Mevcut (6, 3)'ün OOF değerleri, ADR-0016 eğitim+doğrulama
  değerleriyle (ortanca 0,80 s) yan yana verilir: bu, seçim yanlılığının doğrudan ölçüsüdür.

### (c2) Öğren ve izle eşiği, alan içi (SCI-08)

- Öznitelik `bands`, çalışma zamanı `BaselineLearner` (20 s öğrenme, %99,5 yüzdelik, k = 4), boşta kapısı.
  `src/tiny_aero/baseline.py` değiştirilmez; yeni kural kodu ayrı modüldedir.
- **Bir-sağlam-uçuş-dışarıda:** NO_FAULT1–4 içinden sıralı çiftler (A, B), A ≠ B (12 çift): A'nın ilk 20
  s'sinden öğren, B'nin tüm akışını skorla. Çarpan ızgarası m ∈ {1, 1,25, 1,5, 2, 2,5, 3, 4, 5, 6, 8, 10}.
  Seçim: havuzlanmış bölüm sayısı ⌊toplam dakika / 10⌋'u aşmayan **en küçük** m.
- **Tespit:** her A için seçilen m ve mevcut m = 1,5 ile test dışı 10 arızalı uçuşta alarm süresi oranı ve
  ilk bölüm zamanı; eşikten bağımsız pencere AUROC.
- **Çok oturumlu öğrenme:** sırasız çiftler {A, B} (6): iki uçuşun ilk 20'şer s'si birlikte öğrenilir; kalan
  iki sağlam uçuşta yanlış alarm, arızalılarda tespit; çarpan aynı kuralla seçilir.
- **CUSUM (Mahalanobis):** z = ln(skor / q99,5), S = max(0, S + z − κ), S ≥ h olunca alarm, S = 0 olunca
  çıkış; κ ∈ {0,5, 1, 1,5}, h ∈ {2, 5, 10, 20}. Aynı yanlış alarm bütçesiyle (bir-dışarıda çiftleri) uygun
  olanlardan arızalı alarm süresi oranı ortalaması en yüksek olan seçilir.

### (d) Darbe stres testi (yalnızca doğrulama pencereleri), SCI-05

- Taban: doğrulama bölmesinin gerçek pencereleri (NO_FAULT4, M3_5, M3_10). Model: dondurulmuş jüri ONNX'i,
  CPU FP32. Hücre başına 400 pencere, aile başına sabit tohum (3000 + aile sırası).
- **Aileler** (hepsi aynı 1 kHz simülasyon ve 20 Hz / 46 Hz süzgeç zincirinden geçer, yön ve başlangıç
  `inject_impact` ile aynı dağılımdan):
  1. Referans: `inject_impact` olduğu gibi (1,5–8 g, yarım sinüs).
  2. **Genlik taraması:** aynı yarım sinüs, genlik sabit {0,2, 0,3, 0,5, 0,75, 1, 1,25, 1,5, 2, 3} g.
  3. Eğitimde hiç kullanılmamış biçimler (genlik 1,5–8 g): testere dişi (tepe sonda, 5–25 ms), üçgen (5–25 ms),
     çift vuruş (iki yarım sinüs, 20–80 ms ara, ikincisi 0,5–1 ×), uzun tümsek (yarım sinüs 40–100 ms),
     sönümlü çok kipli çınlama (2–3 kip, 15–80 Hz, τ 20–150 ms, darbesiz), asimetrik darbe (yükselme 1–3 ms,
     üstel sönüm τ 5–30 ms).
- **Ölçüler:** `impact_or_shock` tespit oranı ve herhangi bir anomali oranı (Wilson %95); genlik taraması için
  %50 tespit genliği (doğrusal ara değerleme); eklemesiz gerçek titreşim ve normal pencerelerde yanlış
  "darbe" oranı.
- **Yorum kuralı:** bir aile ≥ 0,90 tespit ediliyorsa sınıf o biçime genelleşiyor; < 0,50 ise darbe F1 = 1,0
  o biçim için üretece özgüdür. Arada "kısmi".

### (e) Şiddet karıştırıcı kontrolleri, SCI-06

1. **Negatif kontrol:** dondurulmuş jüri ONNX'inin `embedding` çıkışı, NO_FAULT1/2/3'ün (üç sağlam uçuş)
   gerçek pencereleri. Etiket = uçuş kimliği. Her uçuş kendi içinde zamana göre bölünür: ilk %70 eğitim, son
   %30 değerlendirme; sınırdan 1 s içindeki pencereler atılır. Şiddet başlığıyla aynı mimari (96→32→ReLU→3),
   AdamW 1e-3, ağırlık çürümesi 1e-2, 30 dönem, sınıf ağırlıklı, son dönem; tohumlar 1, 2, 3. Ölçü: dengeli
   doğruluk (şans 1/3).
   **Karar kuralı:** ≥ 0,80 ise "gömme uçuş kimliğini güçlü kodluyor; şiddet iddiası karıştırıcıyı dışlayamaz,
   tutucu kalır"; ≤ 0,50 ise "uçuş kimliği zayıf kodlanıyor; karıştırıcı daha az olası"; arada "belirsiz".
2. **Doğrulama uçuşu başına analiz:** jüri şiddet başlığının NO_FAULT4, M3_5, M3_10 gerçek pencerelerinde uçuş
   başına doğruluğu (Wilson) ve uçuşun üç zaman dilimine göre kararlılığı.
3. **ESC ortak değişkenleri:** test dışı 10 arızalı uçuşun gerçek pencereleri; yanıt d = şiddet logiti
   (ağır) − (hafif); açıklayıcılar: gerçek şiddet (%10 göstergesi), standartlaştırılmış ortalama RPM, toplam
   akım, ortalama gerilim, motorlar arası RPM yayılımı, motor sabit etkileri. Şiddet katsayısı ortak
   değişkenli ve ortak değişkensiz verilir (en küçük kareler). Pencere düzeyi standart hatalar iyimserdir
   (uçuş başına iki uçuş, bağımlı pencereler); yalnızca katsayı ve R² raporlanır. Eğitim uçuşları başlığın
   eğitim verisidir (örneklem içi); bu not edilir.
4. **LOMO şiddet:** (a)'daki her kat×tohum son dönem gövdesine aynı başlık (mlp32), katın eğitim uçuşlarıyla,
   30 dönem, son dönem (seçim yok), tohum = gövde tohumu. Dışarıdaki uçuşlarda şiddet macro F1 dağılımı; test
   0,802 ile karşılaştırılır.

### (f) DLPF taraması (doğrulama pencereleri), SCI-10 kart dışı kısmı

- Doğrulama bölmesinin tüm pencereleri (gerçek + eklenmiş darbe), dondurulmuş jüri ONNX'i, CPU.
- **Zincir:** 375 Hz → 1125 Hz çok fazlı yukarı örnekleme; 1125 Hz'de ICM-20948 veri sayfası beyaz gürültüsü
  (ivme 230 µg/√Hz, jiroskop 0,015 °/s/√Hz) eklenir; DLPF, 3 dB bant genişliğinde 2. derece Butterworth ile
  yaklaşıklanır (yonga süzgecinin türü bilinmiyor); 3'te 1 seyreltme (ODR 375 Hz); ±8 g / ±2000 °/s LSB
  nicemleme. Gürültü tohumu 7.
- **Ayarlar:** DLPFCFG 0–7 her iki sensörde aynı indeks (ivme 246 / 246 / 111,4 / 50,4 / 23,9 / 11,5 / 5,7 /
  473 Hz; jiroskop 196,6 / 151,8 / 119,5 / 51,2 / 23,9 / 11,6 / 5,7 / 361,4 Hz), mevcut ayar (ivme 23,9 Hz /
  jiroskop 51,2 Hz), **1125 Hz atlatma** (DLPF yok) iki biçimde: (i) süzgeçsiz 3'te 1 seyreltme, (ii) yazılımda
  kenar örtüşmesi önleyici FIR ile seyreltme. Referans: zincirsiz özgün pencereler.
- **Ölçüler:** 3 sınıf ve gerçek veri macro F1, sınıf duyarlılıkları.
- **Yorum kuralı:** gerçek veri F1 referanstan > 0,05 düşüyorsa ayar "riskli".
- **Bilinen sınır:** UAV-FD zaten 20 Hz / 46 Hz'de süzülmüştür; daha geniş ayarlar verilerde bulunmayan yüksek
  frekans içeriğini ekleyemez. Tarama yalnızca ek zayıflatmayı, faz etkisini ve gürültüyü ölçer.

### (g) Boşta kapısı ↔ sınıflandırıcı marj haritası, SCI-07 kart dışı kısmı

- Sentetik hareketsiz kart: yerçekimi +z, ICM-20948 gürültüsü, mevcut DLPF (23,9 / 51,2 Hz, 2. derece
  Butterworth yaklaşımı), 375 Hz. Üstüne raf fanı titreşimi: frekans f ∈ {25, 30, 35, 40, 45, 50, 55, 60} Hz,
  DLPF öncesi ivme genliği a ∈ {0, 0,01, 0,02, 0,03, 0,05, 0,075, 0,1, 0,15, 0,2} m/s² (düzlem içi rastgele
  yön), jiroskop eşleşmesi a × 0,0167 rad/s / (m/s²) (`validate_baseline.desk_stream` oranı). Hücre başına
  25 s akış, adım 32, tohum = hücre sırası.
- **Ölçüler:** boşta kapısının (manifest değerleri) pencere oranı; boşta olmayan pencerelerde sınıflandırıcı
  dağılımı; beklenen durum.
- **Beklenen sonuç tablosu kuralı:** boşta oranı ≥ 0,95 → "NORMAL (boşta)"; değilse boşta olmayan pencerelerin
  ≥ %50'si anomali sınıfı → "ANOMALY riski"; diğerleri "karışık". Her frekans için kapının bozulduğu en küçük
  genlik. Bu tablo, uzaktan oturumdan **önce** yazılan beklenti olarak kullanılır.

## Sonuç

(Analizler çalıştırıldıktan sonra doldurulacak.)
