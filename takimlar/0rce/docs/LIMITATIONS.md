# Bilinen sınırlamalar

1. **Gerçek O1 doğrulaması yok.** Kart üstü TIDL çalıştırma, C7x gecikmesi, IMU canlı okuma ve demo videosu
   donanım erişimi bekliyor ([BLOCKERS.md](BLOCKERS.md)). Tüm sayılar O1 dışı ortamlardandır.
2. **Darbe sınıfı yarı sentetik.** Gerçek pencerelere modellenmiş şok eklenerek üretildi; ayırt edilmesi kolay
   (F1 ≈ 1,0) ve 3 sınıflı macro F1'i yukarı çeker. Bu yüzden `gercek_veri_macro_f1` ayrıca raporlanır.
3. **Alan farkı (İHA → masa).** Model uçan bir İHA'nın titreşimiyle eğitildi. Masada duran kart eğitim
   dağılımının dışında kalır: sentetik "masada duran kart" vekilinde seçilen model (E08yfw, üç tohum) pencerelerin
   400/400'ünü `abnormal_vibration` olarak sınıflıyor. Durağan durumda NORMAL kararı modelden değil, kural tabanlı
   boşta kapısından gelir (çıktıda `idle` etiketi). 30 Hz / 2 m/s² sinüs vekili %100 `impact_or_shock` olarak
   sınıflanıyor; bu yüzden masaya yerleştirilmiş bir fanın titreşimine verilecek sınıf garanti değildir ve kartta
   ölçülmeden bilinemez (`benchmarks/dogrulama_2026-12-09/dayaniklilik.json`, `bilinmeyen_oruntu.json`).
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
   etkiliyor (test argmax uyumu 0,983, F1 farkı ≈0,00005, yani 0,005 yüzde puanı).
7. **Sensör okuma.** Sürücü FIFO ya da veri-hazır kesmesi yerine 375 Hz'de yoklama yapar. Saat kayması
   nedeniyle seyrek tekrar veya atlanan örnek olabilir. Okuma ayrı iş parçacığında, sınırlı kuyrukla yapılır.
8. **Sensör zinciri farkı.** Eğitim verisi ArduPilot'un filtrelediği IMU loglarından geliyor (ivme 20 Hz, jiro
   46 Hz); kartta ICM-20948 DLPF'si (ivme 23,9 Hz, jiro 51,2 Hz) yakın bant genişliğine ayarlandı ama filtre
   türleri farklıdır. Modelin en çok dayandığı ~100 Hz bileşeni her iki zincirde de durdurma bandındadır, yani
   filtrenin bu banttan ne kadar sızdırdığına bağlıdır. Bu, kart üstündeki en büyük alan farkı riskidir ve kartta
   doğrulanmadı.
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
18. **Şiddette INT8 kaybı daha büyük.** x86 emülasyonunda `severity_logits` argmax uyumu 0,915 (`logits` 0,992);
    `test-seti/` şiddet macro F1'i 0,802 (FP32) → 0,789 (INT8 emülasyonu). Kartta ölçülmedi.
19. **Cihaz tabanı uçuşlar arasında yanlış alarm verebilir.** Eğitim uçuşlarında NO_FAULT1'den öğrenilen taban,
    sağlam NO_FAULT2'de 5,1 epizot/dk (zamanın %5,6'sı) alarm verdi. Taban öğrenildiği koşula (yük, hız, montaj)
    bağlıdır; koşul değişince yeniden `learn` gerekir. Kartın elle oynatılması (sentetik 30° eğme) eğilme
    sırasında bir epizot üretir.
20. **Cihaz tabanının sabit eşikte duyarlılığı düşük olabilir.** Testte M4 arızalı uçuşlarında alarm süresi %5,8
    (%5 hasar) ve %2,4 (%10 hasar); pencere AUROC'u 0,937 olsa da sabit eşik (99,5. yüzdelik × 1,5) yanlış alarmı
    düşük tutmak için tutucudur. Sentetik masa senaryosunda 1× genliğin ×1,25 artışı yakalanmadı.
21. **Boşta kapısı ve çok sessiz makineler.** `learn` ve cihaz tabanı izlemesi boşta kapısının altındaki
    pencereleri atlar (ivme AC RMS < 0,0604 m/s² ve jiro AC RMS < 0,0205 rad/s). Titreşimi bu düzeyin altında
    kalan bir makinede öğrenme bitmez; `--ignore-idle-gate` ile öğrenilebilir ama bu durum doğrulanmadı.
22. **Güven kalibrasyonu çevrimdışı.** Sıcaklık CPU FP32 logitlerinden doğrulamada uyduruldu; çalışma zamanı
    kararları kalibrasyonsuz olasılıklarla doğrulandığı için T=1 kullanıyor. TIDL INT8 çıktılarında kalibrasyon
    ölçülmedi.
23. **Arızalı motor konumu üründe yok.** Araştırmada şiddetler arası macro F1 0,42–0,70 (ort. 0,56); eşik 0,6
    altında. Sabit montaj gerektirir ve masa demosuna aktarılamaz.
24. **Uzaktan demo uyarımı fiziksel değil.** Uzaktaki karta dokunulamadığı için demo, IMU'nun öz-test
   uyarımını (ölçüm elemanını elektrostatik saptırma; kart hareket etmez) ya da etiketli yazılım enjeksiyonunu
   kullanır ([ADR-0013](adr/0013-remote-board-demo.md)). Bu, mekanik arıza tespitinin kanıtı değildir.
   Öz-test tepkisinin büyüklüğü veri sayfasında verilmiyor ve kartta ölçülmedi. Simülasyon sonuçları varsayılan
   büyüklüklere dayanıyor. Uzaktan demonun kurallara uygunluğu forumda (/t/1049) destekleniyor ama belgelerle
   çelişiyor ve SSS'ye girmedi.
25. **Olay düzeyinde yanlış alarm ve gecikme takası.** Sağlam test uçuşlarında (117 s) varsayılan ayarla hâlâ 3 yanlış
   alarm bölümü var (eski ayarla 8). Kalıcılık artırıldığı için hafif hasarda (%5) tespit 4,7–4,9 s'ye uzadı.
   Eğitim/doğrulamada seçilen ayarın test gecikmesi seçim verisindekinden kötü (ortanca 2,74 s ↔ 0,80 s). Uçuşlar
   kısa olduğundan saat başı oranlar geniş belirsizlik taşır ([ADR-0015](adr/0015-event-level-evaluation.md),
   [ADR-0016](adr/0016-alarm-persistence.md)).
26. **Başka bir araca genelleme yok (dış doğrulama).** Hiç eğitim yapılmadan başka bir dört rotorlu araçta (DronePropA,
   QDrone 2, CC BY 4.0) sınıflandırıcı şans düzeyinde kaldı (pencere AUROC 0,475 / 0,481). Sağlam uçuşun çoğunu
   anomali saydı. Etiketsiz "öğren ve izle" katmanı da zayıf kaldı (AUROC 0,58–0,59). Yeni bir platform için o
   platformdan veriyle uyarlama gerekir ([ADR-0018](adr/0018-external-validation-dronepropa.md)). **Çekince:** bu
   deneyde DronePropA'nın 1 kHz sinyali yalnızca kenar örtüşmesi süzgeciyle 375 Hz'e indirildi; eğitim verisindeki
   uçuş kontrolcüsü süzgeci (ivme 20 Hz, jiroskop 46 Hz; md. 8) ya da kartın DLPF'si uygulanmadı. Model eğitim ve
   dağıtım zincirine değil, filtresiz 1 kHz zincire bakıyordu; sonuç platform farkını girdi zinciri farkından
   ayıramaz. Zinciri eşlenmiş yeniden test (ADR-0019) planlanıyor; ön kaydı henüz yok.

