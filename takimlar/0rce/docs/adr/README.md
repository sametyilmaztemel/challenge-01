# Mimari Karar Kayıtları (ADR)

Her karar: bağlam → karar → gerekçe → sonuçlar. Kararlar geri alınabilir; değişirse yeni ADR açılır.

| No | Karar | Durum |
|---|---|---|
| [0001](0001-runtime-python-numpy-ort.md) | Kart üzerinde runtime: Python 3.10 + numpy + sistemdeki onnxruntime; `requirements.txt` boş | Kabul |
| [0002](0002-test-set-format.md) | Test seti biçimi: `ornekler/*.csv` pencereleri + `etiketler.csv` + `siniflar.txt` | Kabul |
| [0003](0003-tidl-friendly-architecture.md) | TinyMotionNet: NCHW `[1,6,1,128]`, Conv(1×k); havuzlama TIDL derleme sonucuna göre seçilir | Kabul (x86 derleyici raporu: 11/11 düğüm C7x, MaxPool(1,2) kabul edildi; v2'de 14/14; kartta doğrulanmadı) |
| [0004](0004-dataset-and-taxonomy.md) | Veri: UAV-FD (CC BY 4.0), uçuş bazlı ayrım; sınıflar normal / anormal titreşim / darbe | Kabul |
| [0005](0005-backend-policy.md) | Backend politikası: TIDL öncelikli, CPU'ya geçiş yalnızca açık bayrakla ve raporlanarak | Kabul |
| [0006](0006-model-selection-rule.md) | Final model seçim kuralı (sonuçlardan önce sabitlendi) | Değiştirildi (0007) |
| [0007](0007-mounting-constrained-robustness.md) | Montaja göre kısıtlı dayanıklılık şartı | Kabul |
| [0008](0008-damage-severity-head.md) | Hasar şiddeti başlığı (ön kayıt) | Kabul, uygulandı (`tmn-w-375hz-dcyf-sev-v2`; test macro F1 0,801; sapmalar ADR'nin "Sonuç" bölümünde) |
| [0009](0009-device-baseline-learning.md) | "Öğren ve izle": etiketsiz cihaz tabanı (ön kayıt) | Kabul, uygulandı (bands öznitelikleri; seçim kuralı değiştirildi, ayrıntı "Sonuç" bölümünde) |
| [0010](0010-confidence-calibration.md) | Güven kalibrasyonu (ön kayıt) | Kabul, uygulandı (çevrimdışı analiz) |
| [0011](0011-fault-isolation-research.md) | Arızalı motorun konumu, araştırma (ön kayıt) | Tamamlandı: eşik altı, sınırlama |
| [0012](0012-board-day-adaptation.md) | Kart günü uyarlaması: jüri modeli / demo modeli ayrımı | Kabul, uygulandı (araçlar; gerçek kart kaydı yok) |
| [0013](0013-remote-board-demo.md) | Uzaktan erişim kartında demo: öz-test uyarımı, etiketli enjeksiyon | Kabul, uygulandı (simülasyon; kartta ölçülmedi) |
| [0014](0014-service-mode.md) | Ürün modu: servis, MAVLink telemetrisi, kalite kapısı | Kabul, uygulandı (ARM64 konteynerde; kartta denenmedi) |
| [0015](0015-event-level-evaluation.md) | Olay düzeyinde değerlendirme (ön kayıt) | Tamamlandı: test 117 s'de 8 yanlış alarm, tespit 4/4 |
| [0016](0016-alarm-persistence.md) | Alarm kalıcılığı seçimi (ön kayıt) | Tamamlandı: varsayılan 6 pencere; test yanlış alarm 3, hafif hasarda tespit 4,7–4,9 s |
| [0017](0017-alarm-voting.md) | "n pencerenin k'sı" oylamalı alarm kuralı (ön kayıt) | Tamamlandı: seçim verisinde üstünlük yok, mevcut kural kaldı, test çalıştırılmadı |
| [0018](0018-external-validation-dronepropa.md) | Dış doğrulama: DronePropA (ön kayıt) | Tamamlandı: sıfır atış başarısız (AUROC ≈ 0,48) |
| [0019](0019-external-validation-matched-chain.md) | Dış doğrulama: eşlenmiş sensör zinciri ve etiketsiz uyarlama, DronePropA SP2 (ön kayıt) | Tamamlandı: eşlenmiş zincirde sınıflandırıcı yine şans düzeyinde (AUROC 0,45); öğren ve izle SP2'de 0,89, SP1'de 0,64, oturum karışıklığı dışlanamadı |
| [0020](0020-in-domain-statistical-rigour.md) | Test dışı istatistiksel sağlamlık: LOMO, OOF alarm seçimi, darbe stres, şiddet kontrolleri, DLPF, boşta marjı (ön kayıt) | Tamamlandı (tek tohum): test 0,9249 LOMO aralığının üstünde (resmî tanım 0,37–0,74; 2 sınıf görünümü, ön kayıtsız, 0,48–0,84); OOF'ta (6, 3) bütçeyi aşıyor, varsayılan değişmedi; test kullanılmadı |
