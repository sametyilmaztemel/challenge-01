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

## Sonuç (test, tek çalıştırma, 2026-12-11)

Kaynak: `benchmarks/dogrulama_2026-12-09/olay_duzeyi_test.json`. Gerçek UAV-FD uçuşlarının yeniden oynatılmasıdır;
O1 ölçümü değildir. M3'teki geçişler yapaydır.

| Ölçü | Doğrulama (protokol denemesi) | **Test** |
|---|---|---|
| M1 yanlış alarm bölümü (sağlam uçuş süresi) | 1 (43,1 s) | **8** (117,2 s: NO_FAULT5 3, NO_FAULT6 5) |
| M1 saat başına yanlış alarm | 83,5 | **245,7** |
| M1 ANOMALY'de geçen süre oranı | %1,4 | **%3,6 / %3,3** |
| M2 2 s sonrası ANOMALY oranı (arızalı) | 0,893 / 1,000 | **0,896 / 0,996** |
| M2 en uzun alarmsız boşluk | 2,82 s / 0 s | **2,56 s / 0,26 s** |
| M3 başlangıç tespiti | 2/2 (0,46 / 0,20 s) | **4/4 (0,52 / 0,43 / 0,49 / 0,32 s)** |

Not: Bu sonuçlar o tarihteki çalışma zamanı varsayılanıyla (giriş 2 / çıkış 3) üretildi. Varsayılan ADR-0016'da
değiştiği için betik bu yapılandırmayı açıkça sabitler (`training/event_eval.py` → `ADR15_EVENT_CFG`). Doğrulama
sonucu yeniden çalıştırmayla birebir yeniden üretildi.

**Yorum:**
- Arıza başlangıcı her akışta yarım saniye içinde yakalanıyor ve arıza sürerken alarm büyük ölçüde kesintisiz
  kalıyor.
- Buna karşılık sağlam uçuşlardaki yanlış alarm oranı bir ürün için **yüksektir**. Pencere düzeyindeki 0,950
  macro F1, olay düzeyindeki bu sorunu göstermez: sağlam bir penceredeki birkaç ardışık hatalı karar
  (girişte 2 pencere, 0,17 s) bir alarm bölümü açmaya yetiyor.
- Uçuşlar kısa olduğu için saat başı oranın güven aralığı geniştir; ham sayılar yukarıdadır.
- Bu sonuç hiçbir eşik ya da model kararında kullanılmadı. Alarm kalıcılığının eğitim ve doğrulama verisiyle
  ayarlanması ayrı bir ön kayıtlı çalışmadır ([ADR-0016](0016-alarm-persistence.md)). Sonuç: varsayılan (6, 3) oldu;
  testte yanlış alarm 8 → 3, buna karşılık hafif hasarda tespit 4,7–4,9 s'ye uzadı.
