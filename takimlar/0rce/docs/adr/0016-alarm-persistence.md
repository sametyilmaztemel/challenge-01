# ADR-0016: Alarm kalıcılığı (giriş/çıkış pencere sayısı) seçimi (ön kayıt)

- Durum: Kabul, **sonuçlardan önce yazıldı** (2026-12-11). Seçim yalnızca eğitim ve doğrulama uçuşlarıyla
  yapılır. Test bir kez, yalnızca raporlama için çalıştırılır.
- İlgili: [ADR-0015](0015-event-level-evaluation.md) (aynı ölçüler ve akış kurgusu)

## Bağlam

ADR-0015 test sonucuna göre başlangıç tespiti hızlı (≤0,52 s), ama sağlam uçuşlarda yanlış alarm çok
(117 s'de 8 bölüm). Olay durum makinesi şu an 2 ardışık anomali penceresinde (0,17 s) ANOMALY'ye giriyor,
3 normal pencerede çıkıyor. Bu değerler ölçülerek seçilmedi; varsayılan olarak kondu. Daha uzun kalıcılık
yanlış alarmı azaltır, tespiti geciktirir. Bu takas ölçülerek seçilecek.

**Test sonucuna bakılarak seçim yapılmaz.** ADR-0015 test sonucu yalnızca sorunun varlığını gösterdi;
aşağıdaki seçim kuralı test verisine dokunmaz.

## Karar (protokol, değiştirilmez)

- **Aday ızgarası:** `enter_count` ∈ {2, 3, 4, 6, 8, 12}, `exit_count` ∈ {3, 6}; toplam 12 aday. Diğer her şey
  ADR-0015'teki gibidir: dondurulmuş model, CPU, adım 32, IMU 0, sağlık kalibrasyonu.
- **Seçim verisi:** yalnızca eğitim ve doğrulama uçuşları.
  - Sağlam: NO_FAULT1–4.
  - Arızalı: M1, M2, M3, M5, M6 motorları; %5 ve %10 hasar.
  - Eklenmiş başlangıç (ADR-0015 kurgusu: %60 / %20 / 0,2 s / 10 s): her bölmede kendi içinde, her sağlam ×
    her arızalı. Eğitimde 3 × 8 = 24, doğrulamada 1 × 2 = 2 akış.
- **Kısıtlar:**
  1. Eklenmiş başlangıçların tamamı 10 s içinde tespit edilir.
  2. Ortanca tespit gecikmesi ≤ 1,5 s.
  3. Arızalı uçuşlarda 2 s sonrası ANOMALY oranının ortalaması ≥ 0,85.
- **Amaç:** kısıtları sağlayan adaylar arasında, sağlam uçuşlarda saat başına yanlış alarm bölümü en düşük olan.
  - Eşitlikte önce daha küçük `enter_count` (hızlı tespit), sonra daha küçük `exit_count` seçilir.
  - Hiçbir aday kısıtları sağlamazsa mevcut (2, 3) korunur.
- **Bilinen yanlılık:** model eğitim uçuşlarına uyduğu için eğitim uçuşlarındaki yanlış alarm oranı iyimserdir;
  bu, daha kısa kalıcılığı kayırabilir. Doğrulama sonuçları ayrıca raporlanır.
- **Ürün varsayılanı:** seçilen değerler, **test sonucundan bağımsız olarak** çalışma zamanının yeni
  varsayılanı olur (`EventConfig`). Karar eğitim ve doğrulamaya dayanır; test yalnızca raporlar.
- **Test bir kez:** `training/alarm_persistence.py test`, ADR-0015 protokolüyle (test uçuşları, aynı M1–M3)
  yalnızca seçilen aday için çalışır ve sonuç dosyası varsa yeniden çalışmayı reddeder. Eski (2, 3) test
  sonucu ADR-0015'tedir; iki sonuç yan yana raporlanır.
- **Jüri değerlendirmesi değişmez:** `sonuc.json` pencere düzeyindedir; durum makinesi resmî metriği
  etkilemez.

## Sonuç

(Ölçümden sonra eklenecek.)
