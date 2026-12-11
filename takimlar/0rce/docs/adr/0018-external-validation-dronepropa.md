# ADR-0018: Dış doğrulama, DronePropA (ön kayıt)

- Durum: Kabul, **sonuçlardan önce ve veri indirilmeden önce yazıldı** (2026-12-11).
- Veri: DronePropA, *Motion Trajectories Dataset for Commercial Drones with Defective Propellers*
  (Ismail, Elshaar, Abdallah, Quan; Data in Brief 60 (2025) 111589; doi:10.17632/ftdyxrr3c5.1; **CC BY 4.0**).
  - Platform: Quanser QDrone 2 dört rotorlu araç, kapalı alan.
  - Sensör: 2 × IIM-42652 IMU; 1 kHz kayıt; ivme m/s², jiroskop rad/s.
  - Arızalar: yalnızca drone 1'de. Kenar kesiği, çatlak ve yüzey kesiği; her biri 3 şiddet düzeyinde.
  - Uçuşlar: 5 yörünge, 2 hız.

## Amaç

Model yalnızca UAV-FD ile (ArduPilot altı rotorlu araç, uçuş kontrolcüsü IMU'su, kırık kanat) eğitildi.
Bu çalışma iki soruyu cevaplar:
1. Hiç görmediği başka bir araçta ve başka arıza türlerinde, **hiç eğitim yapmadan** ne olur?
2. Etiketsiz "öğren ve izle" katmanı yeni bir makineye ne kadar iyi uyum sağlar?

Hiçbir model, eşik ya da parametre bu verilerle ayarlanmaz.

## Karar (protokol, değiştirilmez)

**Alt küme (indirme öncesi sabit):**
- Drone 1 (D1), hız SP1, beş yörüngenin tamamı (t1–t5).
- Sağlam (F0): 5 yörünge × 3 tekrar = 15 dosya.
- Arızalı (F1–F3 × SV1–SV3): bulunan tüm D1/SP1 dosyaları.
- D2/D3 dosyaları kullanılmaz: arızalar yalnızca D1'de olduğundan, D2/D3 kullanılırsa model arıza yerine gövde
  farkını ayırabilir.
- Dosyalar zip'ten HTTP Range ile tek tek alınır; her üyenin CRC32 değeri doğrulanır.

**Ön işleme (model çıktısına bakılmadan sabitlenir):**
- IMU birim 1 kullanılır: jiroskop satır 27–29, ivme satır 30–32. Birim 2 (satır 33–38) yalnızca tekrar
  ölçümü olarak raporlanır.
- Havadaki bölüm, yükseklik satırının (46) yerden 0,2 m üstünde olduğu en uzun kesintisiz bölümdür; iki uçtan
  1'er s kırpılır.
- 1 kHz'den 375 Hz'e kenar örtüşmesi önleyici süzgeçle yeniden örnekleme yapılır (`resample_uniform`, UAV-FD
  ile aynı).
- Eksen eşlemesi: DronePropA ve UAV-FD'de z ekseni yerçekimi yönündedir. Durağan ortalama işaretine göre z
  işareti UAV-FD ile hizalanır. Ham sinyal denetiminde UAV-FD'de `az ≈ −9,78`, DronePropA'da `az ≈ +9,9 m/s²`
  bulundu. Bu nedenle x ekseni etrafında 180° dönüş uygulanır: ivme ve jiroskopta (x, −y, −z). Model
  çalıştırılmadan önce düzeltildi; ilk taslak işareti ters çeviriyordu. Düzlem içi eksenler olduğu gibi kullanılır (model düzlem içi dönmeye ve ters
  montaja dayanıklı eğitildi, ADR-0007).
- Bu adımların doğruluğu, yalnızca ham sinyal istatistiklerine (zaman adımı, yerçekimi ekseni, süre) bakılarak
  denetlenir. Model çıktısına bakılmaz.

**Ölçüler:**
- **A. Sıfır atış sınıflandırıcı** (dondurulmuş `model/`, CPU FP32, adım 32):
  - pencere skoru = 1 − P(normal);
  - pencere ve dosya düzeyinde (dosya skoru = pencere skorlarının ortancası) sağlam ↔ arızalı AUROC;
  - arıza türü ve şiddet başına AUROC;
  - argmax ile ikili duyarlılık ve yanlış alarm oranı;
  - olay düzeyi: varsayılan `EventConfig` (6, 3) ile sağlam dosyalarda ANOMALY bölümü sayısı, arızalı
    dosyalarda ANOMALY'de geçen süre oranı.
- **B. Öğren ve izle (etiketsiz uyarlama):**
  - Her yörünge için sağlam tekrar R1'in havadaki bölümünden cihaz tabanı öğrenilir (`bands`, mevcut eşik
    kuralı, `learned_with_idle=False`).
  - Aynı yörüngenin sağlam R2–R3 dosyalarında ve tüm arızalı dosyalarında skorlanır.
  - Ölçüler: pencere düzeyinde AUROC (taban skoru), sağlam tekrarlarda zaman oranı olarak yanlış alarm,
    arızalılarda alarm süresi oranı.
- **Tekrar ölçümü:** A ve B, IMU birim 2 ile de çalıştırılır.
- **Raporlama:**
  - Tüm sonuçlar, hiçbir çalıştırma atılmadan raporlanır.
  - Bu çalışma model seçimi yapmadığı için "test bir kez" kuralı yerine **tek çalıştırma kuralı** uygulanır:
    betik sonuç dosyası varsa yeniden çalışmayı reddeder.
  - Ön işleme hatası bulunursa düzeltme ve yeniden çalıştırma kayda geçirilerek yapılır.

**Bilinen riskler (önceden):**
- QDrone 2'nin rotor/kanat geçiş frekansı bilinmiyor; bir kısmı 375 Hz'in Nyquist sınırının (187,5 Hz)
  üstünde kalabilir, arıza enerjisi kaybolabilir.
- Uçuşlar manevralıdır, UAV-FD ise büyük ölçüde havada asılı kalmadır.
- Arızaların uçuşu bozmayacak düzeyde olduğu yazarlarca belirtilir.
- Bu nedenlerle düşük sıfır atış başarımı beklenebilir. Sonuç ne olursa olsun raporlanır.

## Çalıştırma öncesi düzeltmeler (bağımsız inceleme; model çalıştırılmadan, yalnızca ham sinyale bakılarak)

- **Havadaki bölüm:** t3 ve t4 yörüngelerinde araç, zeminden yaklaşık 0,19–0,20 m yükseklikte düz bir bacak
  uçuyor. Tek eşikli kural (zemin + 0,2 m) bu uçuşu parçalıyordu: t4'te yaklaşık 36 s uçuşun yalnızca 10,4 s'si
  kullanılıyordu. Kural **histerezisli** yapıldı: zemin + 0,2 m üstünde havaya girilir, zemin + 0,1 m altına
  inene kadar havada sayılır. Uçlarda 1 s kırpma aynen korundu.
- **Skor çözünürlüğü:** pencere skoru, kayıt için 4 ondalığa yuvarlanmış olasılıktan değil, modelin
  yuvarlanmamış çıktısından hesaplanır.
- **Öğren ve izle:** öğrenmede ve skorlamada, çalışma zamanındaki gibi geçersiz ve boşta pencereler atlanır.
  Ek olarak yörünge başına AUROC ve farklı tabanları karşılaştırılabilir kılmak için skor/eşik oranı üzerinden
  havuzlanmış AUROC raporlanır.
- **Argmax ölçüleri:** hem dosya ağırlıklı hem pencere havuzlanmış verilir.
- **Bütünlük:** 60 dosyanın tamamı ve indirme manifestindeki CRC32 değerleri doğrulanmadan çalışma başlamaz.
  Çökmüş bir çalışma iz bırakır; yeniden çalıştırma yalnızca `--after-crash` ile yapılır ve sonuçta kayıtlıdır.

## Sonuç (2026-12-11): sıfır atış dış doğrulama BAŞARISIZ

Kaynak: `benchmarks/dis_dogrulama_dronepropa.json` (60 dosya, D1/SP1).
- İlk çalıştırma, IMU 1 hesaplandıktan sonra **ekrana yazdırma satırında** çöktü: yeniden adlandırılmış bir anahtar
  kullanılıyordu. Hiçbir sonuç yazdırılmadı ya da görülmedi.
- Satır düzeltildi ve `--after-crash` ile ikinci kez çalıştırıldı; bu durum sonuç dosyasında kayıtlıdır
  (`after_crash_rerun: true`).

| Ölçü | IMU 1 | IMU 2 |
|---|---|---|
| A. Sınıflandırıcı, pencere AUROC (sağlam ↔ arızalı) | 0,475 | 0,481 |
| A. Dosya AUROC | 0,511 | 0,329 |
| A. Arıza türü AUROC (F1 / F2 / F3) | 0,43 / 0,55 / 0,44 | 0,45 / 0,51 / 0,49 |
| A. Sağlam pencerelerde anomali kararı (pencere havuzlu) | 0,725 | 0,573 |
| A. Olay düzeyi: sağlam uçuşta ANOMALY bölümü (919 s) | 15 | 15 |
| B. Öğren ve izle, havuzlanmış AUROC (skor/eşik) | 0,591 | 0,579 |
| B. Yörünge başına AUROC | 0,57–0,63 | 0,47–0,64 |

**Yorum:**
- UAV-FD'de eğitilen sınıflandırıcı, başka bir araçta (QDrone 2) ve başka arıza türlerinde **şans
  düzeyindedir**. Sağlam uçuşun büyük kısmını da anomali sayar: alan kayması modeli bozuyor.
- Olası nedenler (önceden yazılan riskler):
  - farklı rotor/kanat geçiş frekansı ve 375 Hz örneklemenin bunu kırpması;
  - manevralı uçuş;
  - farklı gövde ve IMU yerleşimi;
  - farklı arıza türleri (kenar kesiği, çatlak, yüzey kesiği; UAV-FD'de kırık kanat).
- Etiketsiz "öğren ve izle" katmanı şans üstünde ama zayıftır (AUROC 0,58–0,59). Sabit eşikte arızalı
  uçuşlarda neredeyse hiç alarm üretmez: bu arızalar, aracın kendi tekrarlar arası değişkenliği içinde kalıyor.
- **Sonuç:** model ve izleme katmanları başka bir platforma doğrudan taşınamaz. Yeni bir makine ya da araç için
  o platformdan etiketli veriyle uyarlama gerekir (ADR-0012 araçları). Bu, projenin en önemli genelleme
  sınırlamasıdır ve README'de açıkça yazılıdır.
