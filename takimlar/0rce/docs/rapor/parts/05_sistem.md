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
