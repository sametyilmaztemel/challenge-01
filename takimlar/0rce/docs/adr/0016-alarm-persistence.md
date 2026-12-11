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

## Sonuç (2026-12-11)

**Seçim** (yalnızca eğitim ve doğrulama; `benchmarks/dogrulama_2026-12-09/alarm_kaliciligi_secim.json`):
- 12 adayın hepsi kısıtları sağladı.
- Yanlış alarm, `enter_count` 2'de 3 bölümdü (65,1/sa); 6 ve üstünde 0 oldu.
- Kural, 0 yanlış alarmlılar arasından en küçük `enter_count`'u ve `exit_count`'u seçti: **(6, 3)**.
- Eğitim ve doğrulamada bu adayla tespit 26/26 akışta gerçekleşti; ortanca gecikme 0,80 s, en kötüsü 1,90 s;
  arızalı uçuşlarda ANOMALY oranı 0,934.
- Bu değer, test çalıştırılmadan önce çalışma zamanının yeni varsayılanı oldu (`src/tiny_aero/events.py`).

**Test** (tek çalıştırma; `benchmarks/dogrulama_2026-12-09/alarm_kaliciligi_test.json`; O1 ölçümü değildir):

| Ölçü | (2, 3), ADR-0015 | **(6, 3)** |
|---|---|---|
| Sağlam uçuşlarda yanlış alarm bölümü (117,2 s) | 8 | **3** (NO_FAULT5 2, NO_FAULT6 1) |
| Saat başına | 245,7 | **92,2** |
| Sağlam uçuşta ANOMALY'de geçen süre | %3,3–3,6 | **%1,1** |
| Arızalı uçuşlarda 2 s sonrası ANOMALY oranı | 0,896 / 0,996 | 0,803 / 0,990 |
| Başlangıç tespiti | 4/4, 0,32–0,52 s | 4/4; M4_10: 0,66 / 0,77 s; **M4_5: 4,70 / 4,93 s** |

**Yorum:**
- Yanlış alarm yaklaşık %60 azaldı.
- Bedeli tespit gecikmesidir, özellikle hafif hasarda (%5, M4_5). Bu uçuşta model kararları aralıklı olduğundan
  6 ardışık anomali penceresi geç birikiyor.
- Test ortancası (2,74 s), eğitim ve doğrulamadaki 0,80 s'den belirgin biçimde kötüdür. Seçim verisindeki
  iyimser sonuç (model eğitim uçuşlarına uyar) teste tam taşınmadı; bu bir genelleme açığıdır.
- Sağlam uçuşlarda hâlâ yanlış alarm vardır.
- Ürün varsayılanı ön kayıt gereği (6, 3) olarak kalır. Daha hızlı tespit isteyen bir kurulum `EventConfig` ile
  (2, 3)'e dönebilir. Takası iki tablo birlikte gösterir.
- Kartta ve gerçek makinede "öğren ve izle" katmanı ayrı bir doğrulama sunar; bu değerlendirmeye katılmadı.
