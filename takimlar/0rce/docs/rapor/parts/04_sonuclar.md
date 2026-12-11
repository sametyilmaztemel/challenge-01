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
