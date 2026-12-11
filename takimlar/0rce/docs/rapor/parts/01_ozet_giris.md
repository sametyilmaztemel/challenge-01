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
