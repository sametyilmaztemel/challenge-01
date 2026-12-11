# Bilinen sınırlamalar

1. **Gerçek O1 doğrulaması kısmi.** 2026-12-11'de organizatörün uzaktan erişim kartında resmî `calistir.py`
   (TIDL, `basarili`, macro F1 0,9499), TIDL ve CPU gecikmesi, canlı ICM-20948 okuma, öz-test tepkisi, demo provası,
   servis + MAVLink ve 15 dakikalık dayanıklılık testi ölçüldü ([`benchmarks/o1_2026-12-11/`](../benchmarks/o1_2026-12-11/README.md)).
   Kart masada hareketsizdi ve uzaktaydı: **fiziksel titreşim ya da darbe, gerçek bir İHA üzerinde çalışma ve
   15 dakikadan uzun ısınma etkisi kartta doğrulanmadı**; demo videosu henüz çekilmedi ([BLOCKERS.md](BLOCKERS.md)).
   Doğruluk ve izleme katmanlarının sayıları (test seti dışındakiler) O1 dışı ortamlardandır. Edge AI paketi
   kartta hazır değildi; oturumda `apt` ile kuruldu ve kart bir kez yeniden başlatıldı.
2. **Darbe sınıfı yarı sentetik.** Gerçek pencerelere modellenmiş şok eklenerek üretildi; ayırt edilmesi kolay
   (F1 ≈ 1,0) ve 3 sınıflı macro F1'i yukarı çeker. Bu yüzden `gercek_veri_macro_f1` ayrıca raporlanır. Stres testi
   (ADR-0020 (d), doğrulama pencereleri) sınıfın eğitimde görülmeyen kısa darbe biçimlerine genelleştiğini gösterdi
   (testere dişi, üçgen, çift vuruş, asimetrik ≥ 0,995), ama uzun tümsekte (40–100 ms) tespit 0,88'e iner ve
   jiroskop tepkisi genlikle ölçeklenirse %50 tespit noktası 0,683 g'dir. Tüm biçimler aynı süzgeç zincirinden
   geçti; gerçek vuruş kayıtlarıyla doğrulama yoktur (`benchmarks/dogrulama_2026-12-12/darbe_stres.json`).
3. **Alan farkı (İHA → masa).** Model uçan bir İHA'nın titreşimiyle eğitildi. Masada duran kart eğitim
   dağılımının dışında kalır: sentetik "masada duran kart" vekilinde seçilen model (E08yfw, üç tohum) pencerelerin
   400/400'ünü `abnormal_vibration` olarak sınıflıyor. Durağan durumda NORMAL kararı modelden değil, kural tabanlı
   boşta kapısından gelir (çıktıda `idle` etiketi). 30 Hz / 2 m/s² sinüs vekili %100 `impact_or_shock` olarak
   sınıflanıyor; bu yüzden masaya yerleştirilmiş bir fanın titreşimine verilecek sınıf garanti değildir ve kartta
   ölçülmeden bilinemez (`benchmarks/dogrulama_2026-12-09/dayaniklilik.json`, `bilinmeyen_oruntu.json`).
   Sentetik marj haritası (ADR-0020 (g)) bunu doğruladı: sınıflandırıcı fan genliği 0 dahil tüm hücrelerde
   pencerelerin %100'ünü titreşim diyor; boşta kapısı 25–35 Hz'de 0,15–0,2 m/s² genlikte bozuluyor
   (`benchmarks/dogrulama_2026-12-12/bosta_kapisi_marj.json`). Gerçek O1'nin masasında boşta kapısı bozulmadı:
   25 s canlı izlemede 234/234 pencere ve 15 dakikada tüm geçerli pencereler "boşta" (`benchmarks/o1_2026-12-11/`).
   Planlanan önlem kart üstü kayıtlarla başlık uyarlamasıdır (`tiny_aero record`, `training/device_update.py`,
   [ADR-0012](adr/0012-board-day-adaptation.md)); bu kayıtlar `test-seti/`'ne konmaz ve uyarlanmış model yalnızca
   demoda kullanılır (jüri modeli değişmez). Uyarlama UAV doğrulama başarısını sentetik denemede 0,928 → 0,906
   düşürdü; gerçek kayıtlarla etkisi kartta ölçülecek.
4. **Montaj varsayımı.** Dayanıklılık düz montaj (düzlem içi açı serbest, ters olabilir) için sağlandı. Tam 3B
   rastgele yönelimde doğrulama F1 0,743'tür.
5. **Küçük veri.** Uçuş başına yaklaşık 1 dakikalık havada kalma süresi var; doğrulama = 1 hatasız uçuş +
   1 motorun 2 uçuşu, test = 2 hatasız uçuş + 1 motorun 2 uçuşu. Güven aralıkları geniştir.
6. **TIDL INT8 logit doygunluğu.** Uç darbe pencerelerinde (normalize girişte 20–100σ) TIDL çıktısında bir logit
   yaklaşık −3,25'te doyuyor. Bu durum INT16'da ve kırpma ayarı kapatıldığında da sürüyor. Sınıf kararını nadiren
   etkiliyor (test argmax uyumu 0,983, F1 farkı ≈0,00005, yani 0,005 yüzde puanı). Gerçek O1'de de aynı kartta TIDL
   ↔ CPU argmax uyumu 0,9833, en büyük logit farkı 3,03 (`benchmarks/o1_2026-12-11/resmi_calistir/ozet.json`).
7. **Sensör okuma.** Sürücü FIFO ya da veri-hazır kesmesi yerine 375 Hz'de yoklama yapar. Okuma ayrı iş
   parçacığında, sınırlı kuyrukla yapılır. Gerçek O1'deki etkisi ölçüldü: md. 28.
8. **Sensör zinciri farkı.** Eğitim verisi ArduPilot'un filtrelediği IMU loglarından geliyor (ivme 20 Hz, jiro
   46 Hz); kartta ICM-20948 DLPF'si (ivme 23,9 Hz, jiro 51,2 Hz) yakın bant genişliğine ayarlandı ama filtre
   türleri farklıdır. Modelin en çok dayandığı ~100 Hz bileşeni her iki zincirde de durdurma bandındadır, yani
   filtrenin bu banttan ne kadar sızdırdığına bağlıdır. Bu, kart üstündeki en büyük alan farkı riskidir ve kartta
   doğrulanmadı (kart hareketsizdi). DLPF öykünmesi (ADR-0020 (f), doğrulama pencereleri; kart ölçümü değildir)
   riski sayısallaştırır: eğitim süzgecinin yerine mevcut DLPF ayarı (23,9 / 51,2 Hz) konunca gerçek veri F1'i
   0,8938'den 0,7900'a iner; daha dar ayarlar (DLPFCFG 4–6) 0,46–0,62'ye düşürür. Kartta DLPF 23,9 Hz ile atlatma
   + yazılım FIR karşılaştırılmalıdır (`benchmarks/dogrulama_2026-12-12/dlpf_taramasi.json`).
9. **Test seti erişim kaydı.** Bir uyumluluk denemesi sırasında, seçilmemiş E03 modeli test setinde bir kez
   çalıştırıldı ([EXPERIMENTS.md](EXPERIMENTS.md)). Bu sonuç hiçbir kararda kullanılmadı.
10. **Sensör arızaları modelde yok.** Donma, doyma ve zaman boşlukları kural tabanlı doğrulayıcıyla bulunur ve
    model başarımına katılmaz.
11. **Sağlık uyarısı öncü süre sağlamıyor.** Elimizdeki veride gerçek kademeli bozulma yok. Sentetik vekilde
    sınıflandırıcı arızayı %26,7 karışımda yakalıyor (92,07 s); sağlık uyarısı (kademeli düşüş) 94,89 s'de, yani
    alarmdan sonra geliyor. Sağlık indeksi şiddet/eğilim göstergesi olarak sunulur; "erken uyarı" iddiası yoktur.
12. **Açıklamalar sınırlı.** Eksen payları zayıflatma/kaldırma altında tutarlı, ama permütasyon ve gürültü
    testleriyle doğrulanmadı; darbe yönünde model örtmesi zayıf (%40), sinyal kanıtı güçlü (%99, sentetik
    darbelerde). Frekans açıklaması modelin rotor bandına (95–140 Hz) dayandığını gösterir; bu bant normal
    pencerelerde de baskındır (%76,2), dolayısıyla arızaya özgü bir imza değildir. Açıklama cümlesi fiziksel neden
    değil model duyarlılığı bildirir.
13. **Bilinmeyen örüntü dedektörü** küçük tek öznitelik kaymalarına (ör. jiroskop sapması, zayıf 30 Hz sinüs)
    duyarsız; eşik eğitim dağılımına göre seçildi ve yeni bir platformda yeniden fit edilmelidir.
14. **Jiro sapması** ilk 10 s boşta dönemindeki değere göre izlenir; kartta kalibrasyon doğrulanmadı.
15. **Kapsam dışı bırakılanlar.** Barometre/pusula füzyonu ve ArduPilot/JSBSim dijital ikizi bu teslimde yok:
    etiketli veri ve kart doğrulaması olmadan eklemek doğrulanamaz iddia olurdu.
16. **Kaynak izlenebilirliği.** `run.json` dosyalarında ve `manifest.extra` içinde `git_sha` "unknown"dır;
    sonuçlar modele yalnızca `onnx_sha256` (ve kontrol noktası SHA256'sı) ile bağlıdır.
17. **Hasar şiddeti uçuş koşullarıyla karışabilir.** Her motor için yalnızca bir %5 ve bir %10 uçuşu var; başlık
    hasar düzeyi yerine uçuşa özgü koşulları (batarya, rüzgâr) da öğrenmiş olabilir. Görülmemiş M4 motorunda
    FAULT_M4_10 pencerelerinin %32'si (60/187) `hafif` sayıldı (uçuş doğruluğu 0,679); baskın hata ağırın hafif
    sayılmasıdır. Şiddet yalnızca bu iki hasar düzeyi ve bu İHA için anlamlıdır; başka makinede kalibre değildir.
   Karıştırıcı kontrolleri (ADR-0020 (e)) bu riski doğruladı: negatif kontrolde üç sağlam uçuş, gömmeden dengeli
   doğruluk 0,7219 ile ayrılıyor (şans 0,333), yani gömme uçuş koşullarını belirgin biçimde kodluyor. Şiddet
   başlığının LOMO ortancası 0,5724 (0,3317–0,8272); test 0,802 bu aralığın üst ucunda
   (`benchmarks/dogrulama_2026-12-12/siddet_kontrolleri.json`).
18. **Şiddette INT8 kaybı daha büyük.** x86 emülasyonunda `severity_logits` argmax uyumu 0,915 (`logits` 0,992);
    `test-seti/` şiddet macro F1'i 0,802 (FP32) → 0,789 (INT8 emülasyonu). Gerçek O1'de TIDL ile de 0,789 (doğruluk
    0,825; `benchmarks/o1_2026-12-11/resmi_calistir/ozet.json`).
19. **Cihaz tabanı uçuşlar arasında yanlış alarm verebilir.** Eğitim uçuşlarında NO_FAULT1'den öğrenilen taban,
    sağlam NO_FAULT2'de 5,1 epizot/dk (zamanın %5,6'sı) alarm verdi. Taban öğrenildiği koşula (yük, hız, montaj)
    bağlıdır; koşul değişince yeniden `learn` gerekir. Kartın elle oynatılması (sentetik 30° eğme) eğilme
    sırasında bir epizot üretir.
20. **Cihaz tabanının sabit eşikte duyarlılığı düşük olabilir.** Testte M4 arızalı uçuşlarında alarm süresi %5,8
    (%5 hasar) ve %2,4 (%10 hasar); pencere AUROC'u 0,937 olsa da sabit eşik (99,5. yüzdelik × 1,5) yanlış alarmı
    düşük tutmak için tutucudur. Sentetik masa senaryosunda 1× genliğin ×1,25 artışı yakalanmadı. Oturumlar arası
   eşik çalışması (ADR-0020 (c2), test dışı uçuşlar) iki yönü birden gösterdi: mevcut ×1,5 eşiği başka bir sağlam
   uçuşta 8,29 dakikada 22 yanlış alarm veriyor; yanlış alarm bütçesini sağlayan ×2,0'da arızalı uçuşlarda ortalama
   alarm süresi oranı 0,0529'a iniyor. Kanıt biriktiren CUSUM aynı bütçede 0,2739 veriyor; bu bir öneridir, çalışma
   zamanı değişmedi (`benchmarks/dogrulama_2026-12-12/ogren_izle_esik.json`).
21. **Boşta kapısı ve çok sessiz makineler.** `learn` ve cihaz tabanı izlemesi boşta kapısının altındaki
    pencereleri atlar (ivme AC RMS < 0,0604 m/s² ve jiro AC RMS < 0,0205 rad/s). Titreşimi bu düzeyin altında
    kalan bir makinede öğrenme bitmez; `--ignore-idle-gate` ile öğrenilebilir ama bu durum doğrulanmadı.
22. **Güven kalibrasyonu çevrimdışı.** Sıcaklık CPU FP32 logitlerinden doğrulamada uyduruldu; çalışma zamanı
    kararları kalibrasyonsuz olasılıklarla doğrulandığı için T=1 kullanıyor. Gerçek O1'de TIDL INT8 çıktılarında
    (resmî betik, `test-seti/`) ECE 0,0640 → 0,0223 (CPU'dan uydurulan T ile); TIDL çıktılarında T ayrıca
    uydurulmadı (`benchmarks/o1_2026-12-11/resmi_calistir/ozet.json`).
23. **Arızalı motor konumu üründe yok.** Araştırmada şiddetler arası macro F1 0,42–0,70 (ort. 0,56); eşik 0,6
    altında. Sabit montaj gerektirir ve masa demosuna aktarılamaz.
24. **Uzaktan demo uyarımı fiziksel değil.** Uzaktaki karta dokunulamadığı için demo, IMU'nun öz-test
   uyarımını (ölçüm elemanını elektrostatik saptırma; kart hareket etmez) ya da etiketli yazılım enjeksiyonunu
   kullanır ([ADR-0013](adr/0013-remote-board-demo.md)). Bu, mekanik arıza tespitinin kanıtı değildir.
   Öz-test tepkisi gerçek O1'de ölçüldü ve güçlü: ivmede ~437–533 mg, jiroskopta 111–151 dps, gürültünün yüzlerce
   katı; TIDL + öz-test provasında cihaz anomalisi 0,60–0,92 s'de yakalandı, dinlenmede yanlış cihaz-anomalisi bölümü 0;
   sınıflandırıcı etiketi ise dinlenme pencerelerinin 105/530'unda `abnormal_vibration` idi
   (`benchmarks/o1_2026-12-11/oturum_olcumleri/selftest.json`, `rehearsal_ozet.json`). Uyarım yine de mekanik değildir
   ve sınıflandırıcının bu sırada verdiği etiket teşhis sayılmaz. Uzaktan demonun kurallara uygunluğu forumda
   (/t/1049) destekleniyor ama belgelerle çelişiyor ve SSS'ye girmedi.
25. **Olay düzeyinde yanlış alarm ve gecikme takası.** Sağlam test uçuşlarında (117 s) varsayılan ayarla hâlâ 3 yanlış
   alarm bölümü var (eski ayarla 8). Kalıcılık artırıldığı için hafif hasarda (%5) tespit 4,7–4,9 s'ye uzadı.
   Eğitim/doğrulamada seçilen ayarın test gecikmesi seçim verisindekinden kötü (ortanca 2,74 s ↔ 0,80 s). Uçuşlar
   kısa olduğundan saat başı oranlar geniş belirsizlik taşır ([ADR-0015](adr/0015-event-level-evaluation.md),
   [ADR-0016](adr/0016-alarm-persistence.md)). Modelin görmediği uçuşlarda aynı kural çok daha fazla yanlış alarm
   veriyor: md. 30.
26. **Başka bir araca genelleme yok (dış doğrulama).** Hiç eğitim yapılmadan başka bir dört rotorlu araçta (DronePropA,
   QDrone 2, CC BY 4.0) sınıflandırıcı şans düzeyinde kaldı (pencere AUROC 0,475 / 0,481). Sağlam uçuşun çoğunu
   anomali saydı. Etiketsiz "öğren ve izle" katmanı da zayıf kaldı (AUROC 0,58–0,59). Yeni bir platform için o
   platformdan veriyle uyarlama gerekir ([ADR-0018](adr/0018-external-validation-dronepropa.md)). **Çekince:** bu
   deneyde DronePropA'nın 1 kHz sinyali yalnızca kenar örtüşmesi süzgeciyle 375 Hz'e indirildi; eğitim verisindeki
   uçuş kontrolcüsü süzgeci (ivme 20 Hz, jiroskop 46 Hz; md. 8) ya da kartın DLPF'si uygulanmadı. Model eğitim ve
   dağıtım zincirine değil, filtresiz 1 kHz zincire bakıyordu. **Zinciri eşlenmiş tekrar (ADR-0019, SP2 onay seti
   ve SP1) bu çekinceyi kapattı:** girdi genliği eşlendiğinde (ivme AC RMS oranı 0,78–0,90 ×) sınıflandırıcı AUROC'u
   0,449 (SP2 IMU 1), tüm varyantlarda ≤ 0,60; "platform sınırı" yargısı korunuyor. Öğren ve izle SP2'de 0,74–0,90,
   SP1'de 0,58–0,66 verdi; arıza/oturum karışıklığı dışlanamadığı için bu, aktarılabilirliğin kanıtı değildir ve sabit
   eşikte arıza yakalama düşüktür (≤ %29) ([ADR-0019](adr/0019-external-validation-matched-chain.md),
   `benchmarks/dis_dogrulama_dronepropa_v2.json`).
27. **Test başlığı tek motora dayanıyor ve iyimser (LOMO).** Test bölmesinde tek bir görülmemiş motor (M4) var.
   Test verisine dokunmadan yapılan bir-motor-dışarıda çapraz doğrulamada (ADR-0020 (a), 5 kat, tek tohum) gerçek veri
   F1'i resmî tanımla ortanca 0,5624 (0,3742–0,7440), 2 sınıf görünümüyle ortanca 0,7399 (0,4807–0,8437); havuzlanmış
   OOF resmî tanımla 0,4585 [0,4466–0,6959]. Test değeri 0,9249 aralığın üstünde: test motoru elverişli, 0,925
   beklenen genellemeyi iyimser gösterir. Uçuştan uçuşa değişkenlik motordan motora değişkenlik kadar büyük
   (NO_FAULT1 iki katta da ~%45 doğru). Ön kayıtlı üç iyileştirme denemesi (ADR-0021: AdaBN, uçuş düzeyi artırım, mixup) bu aralığı
   yükseltmedi (2 sınıf ortanca 0,3189 / 0,7342 / 0,7329; hepsi olumsuz). Testteki pencere düzeyi bootstrap aralıkları (gerçek veri F1 [0,8937–0,9529])
   bağımlı pencereleri bağımsız saydığı için dardır (`benchmarks/dogrulama_2026-12-12/lomo_cv.json`,
   `guven_araliklari.json`).
28. **Gerçek O1'de yoklamalı okuma zaman boşlukları üretiyor.** 15 dakikalık TIDL testinde (kart hareketsiz) etkin
   örnekleme hızı 372,0 Hz (beklenen 375, ~%0,8 örnek kaçtı) ve pencerelerin **%2,4'ü (255) `timestamp_gap`** ile
   geçersiz sayıldı; 54 kısa SENSOR_INVALID bölümü (her biri ~4 pencere, aralar 2,7–55 s). Sürücü sensörü donanım
   FIFO'su olmadan zamanlayıcıyla yokluyor; Linux süreci kısa süre beklettiğinde örnek kaçıyor. Güvenlik mantığı
   tasarlandığı gibi çalıştı (alarm yerine "sensör verisi geçersiz", yanlış anomali alarmı 0), ama bu sürelerde izleme
   kör kalır. Kart dışındaki uzun süreli akış testi (ARM64, 3 × 20 dk) sentetik kaynakla yapıldığı için bu kayıp orada
   görülemezdi. Düzeltme
   (ICM-20948 donanım FIFO'su ile okuma) yapılmadı ve kartta yeniden ölçülmedi
   (`benchmarks/o1_2026-12-11/dayaniklilik_15dk/`).
29. **Bu küçük modelde TIDL CPU'dan hızlı değil ve CPU'yu boşaltmıyor.** Gerçek O1'de model tek başına TIDL ile
   1,37 ms, Cortex-A53 CPU ile 1,06 ms (2000 tekrar); 30 s canlı izlemede süreç TIDL ile tek çekirdeğin %44,1'ini, CPU
   arka ucuyla %40,9'unu kullandı. TIDL'e veri aktarma ve çağrı maliyeti ≈24 bin parametrelik (ONNX) modelin hesabından
   büyük; yükün çoğu sensör okuma ve izleme katmanlarından geliyor (tüm hat pencere başına 13,3 ms, çıkarım 1,7 ms).
   TIDL hızlandırıcı koşulu ve ölçeklenebilirlik için kullanılır; hız ya da CPU kazancı iddia edilmez
   (`benchmarks/o1_2026-12-11/oturum_olcumleri/benchmark_*.txt`, `cpu_kullanimi.json`).
30. **Alarm kuralı modelin görmediği uçuşlarda çok yanlış alarm veriyor (OOF).** ADR-0016'nın (6, 3) kuralı LOMO
   modelleriyle katlar dışında (ADR-0020 (c), 3,44 dk sağlam akış) 29 yanlış alarm bölümü verdi (saatte 506; sayım %95
   [19,42–41,65]); seçim verisinde 0'dı. Bu, ADR-0016 seçim yanlılığının doğrudan ölçüsüdür. 58 adaydan hiçbiri sıfır
   bölüm bütçesini sağlamadı; ön kayıt gereği varsayılan değişmedi. Kanıt biriktiren EWMA/CUSUM ailesi daha iyi bir
   takas gösterdi (ör. EWMA λ 0,1: 3 bölüm, ortanca 0,54 s), ama bu yalnızca 3,44 dakikaya ve tek tohuma dayanır
   (`benchmarks/dogrulama_2026-12-12/alarm_oof_secim.json`).
31. **Tohum değişkenliği ölçülmedi (ADR-0020).** Ön kayıt LOMO, OOF alarm ve LOMO şiddet için 3 tohum istiyordu;
   makine paylaşıldığı için bütçe kuralı gereği yalnızca tohum 1 koştu. Bu analizlerin aralıkları yalnızca katlar
   arası değişkenliği gösterir.

