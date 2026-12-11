# ADR-0015: Olay düzeyinde değerlendirme (ön kayıt)

- Durum: Kabul, **sonuçlardan önce yazıldı** (2026-12-11). Sonuç bölümü ölçümden sonra eklenecek; protokol
  değiştirilmeyecek.
- İlgili: [ADR-0006](0006-model-selection-rule.md), [ADR-0007](0007-mounting-constrained-robustness.md),
  `training/validate_monitor.py`

## Bağlam

Test seti sonuçları pencere düzeyindedir (480 bağımsız pencere). Sahada önemli olan ise olay düzeyidir:
- Sağlam çalışan makinede saatte kaç yanlış alarm çıkıyor?
- Arıza sürerken alarm ne kadar kesintisiz kalıyor?
- Arıza başladıktan ne kadar sonra alarm geliyor?

UAV-FD'de arıza her uçuşun başından sonuna kadar vardır, yani gerçek bir "arıza başlangıcı" anı yoktur. Bu
yüzden tespit gecikmesi, aynı bölmeden iki gerçek uçuşun eklenmesiyle ölçülür. İki parçanın sinyali de gerçektir,
yalnızca geçiş anı yapaydır.

## Karar (protokol, değiştirilmez)

- **Model ve yapılandırma:** dondurulmuş `model/` (`tmn-w-375hz-dcyf-sev-v2`), CPU FP32, çalışma zamanının
  varsayılanları:
  - adım 32, 375 Hz, IMU 0;
  - havadaki en uzun kesintisiz bölüm;
  - `Monitor` içinde durum makinesi histerezisi (girişte 2, çıkışta 3 pencere);
  - `model/health_calibration.json`.
- **Alarm tanımı:** durum makinesinin `ANOMALY` durumuna girişi bir alarm bölümüdür. `SUSPECTED_ANOMALY`
  ayrıca sayılır ama alarm değildir. Cihaz tabanı ("öğren ve izle") bu değerlendirmeye katılmaz.
- **M1, sağlam uçuşlar** (test: NO_FAULT5, NO_FAULT6):
  - ANOMALY bölümü sayısı ve saat başına oranı;
  - ANOMALY'de geçen süre oranı;
  - SUSPECTED bölüm sayısı.
  - Uçuşlar kısa olduğu için saat başı oran, ham sayı ve süreyle birlikte verilir; tek başına yorumlanmaz.
- **M2, arızalı uçuşlar** (test: FAULT_M4_5, FAULT_M4_10):
  - ilk 2 s sonrasında pencerelerin ANOMALY'de olma oranı (olay düzeyi duyarlılık);
  - ANOMALY bölüm sayısı (parçalanma);
  - ANOMALY dışında kalan en uzun kesintisiz süre.
- **M3, eklenmiş başlangıç** (test: 2 sağlam × 2 arızalı = 4 akış). Her akış şöyle kurulur:
  - sağlam uçuşun ilk %60'ı, ardından arızalı uçuşun %20 noktasından sonuna kadarki bölümü;
  - geçişte 0,2 s doğrusal çapraz geçiş (6 kanalın tümü); zaman ekseni kesintisiz.
  - Ölçülenler:
    - tespit gecikmesi: geçişten sonraki ilk ANOMALY girişi eksi geçiş anı;
    - 10 s içinde ANOMALY yoksa "kaçırıldı";
    - geçişten önceki yanlış alarm bölümleri.
- **Doğrulama önce:** betik önce doğrulama bölmesinde çalıştırılır: NO_FAULT4, FAULT_M3_5, FAULT_M3_10; M3'te
  2 akış. Bu adım yalnızca betiğin doğru çalıştığını görmek içindir; protokol parametreleri (%60, %20, 0,2 s,
  10 s, 2 s) **bu belgeyle sabittir** ve doğrulama sonucuna göre değiştirilmez.
- **Test bir kez:** `training/event_eval.py --split test` sonucu yazdıktan sonra yeniden çalışmayı reddeder.
  Test sonucu hiçbir model, eşik ya da protokol kararında kullanılmaz.

## Uygulama ayrıntıları (bağımsız inceleme sonrası, test çalıştırılmadan önce, 2026-12-11)

Test çalıştırılmadan önce yapılan bağımsız incelemenin önerileri uygulandı. Protokol parametreleri değişmedi.
- **M3:** geçiş anında alarm zaten etkinse (sağlam bölümdeki bir yanlış alarm sürüyorsa) sonuç "kaçırıldı"
  sayılmaz. Gecikme 0 olarak, `alarm_active_at_splice=true` işaretiyle raporlanır. Bu, protokoldeki
  "10 s içinde ANOMALY yoksa kaçırıldı" tanımının birebir karşılığıdır.
- **M2:** 2 s'lik atlama, ilk pencerenin sonundan değil akışın başından sayılır. En uzun boşluk, ilk
  ANOMALY-dışı pencereden bir sonraki ANOMALY penceresine kadar ölçülür; akış sonunda açık kalan boşluk
  "sansürlü" diye işaretlenir. Bölüm sayısı hem tamamı için hem 2 s sonrası için verilir.
- **M1:** tüm SUSPECTED girişlerine ek olarak, ANOMALY'ye yükselmeyenlerin sayısı da verilir.
- Tanımlar sonuç dosyasında `definitions` alanına yazılır.

## Sonuç

(Ölçümden sonra eklenecek.)
