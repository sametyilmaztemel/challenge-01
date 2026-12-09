# Deney günlüğü

Tüm sayılar **doğrulama** split'inden (NO_FAULT4 + 3. motor uçuşları) hesaplanmıştır; aksi belirtilmedikçe test
seti kullanılmamıştır. Ham çıktılar: `runs/<deney>_s<tohum>/run.json`, `runs/summary.json`,
`runs/baselines/*.json`, `runs/robustness.json` (git dışı; komutlarla yeniden üretilebilir).

## Test seti erişim kaydı (dürüstlük günlüğü)

| Tarih | Ne oldu | Etki |
|---|---|---|
| 2026-12-09 | Bağımsız kod inceleme ajanı, `degerlendir.sh` / `olcum/calistir.py` uyumluluğunu sınamak için E03_s1 modelini `test-seti/` üzerinde çalıştırdı ve test macro F1 = 0,9459 (CPU) gördü. | E03, test sonucundan önce ADR-0006 dayanıklılık şartıyla zaten elenmişti (ters montaj 0,167, rastgele rotasyon 0,217). Bu sayı model seçiminde, eşik ayarında ya da herhangi bir kararda kullanılmadı. Final aday seçildikten sonra test seti **bir kez** değerlendirilecek. |

## Örnekleme hızı (E-RATE)
| Konfigürasyon | Val macro F1 (3 tohum) |
|---|---|
| TinyMotionNet, 100 Hz (R100) | 0,686 ± 0,004 |
| TinyMotionNet, 375 Hz (E03) | 0,982 ± 0,004 |

Neden: kırık kanadın 1× rotor frekansı ≈100–108 Hz (ESC ≈6000–6500 rpm). 100 Hz'de Nyquist 50 Hz; imza
kayboluyor. Kart üstü ICM-20948, 1125/(1+2) = 375 Hz ile birebir aynı hızda okunabiliyor.

## Mimari ve eğitim ablasyonları (375 Hz)
| Deney | Açıklama | Val macro F1 |
|---|---|---|
| E02 | 2 katmanlı hafif CNN | 0,946 ± 0,006 |
| E03 | TinyMotionNet 16-32-64, MaxPool | 0,982 ± 0,004 |
| E03np | Havuzlamasız (tek tohum) | 0,975 |
| E06 | Artırımsız | 0,979 ± 0,003 |
| E04, E07 | Dar ağ; tam SO(3) artırımı | çalışıyor |

## Klasik yöntemler (E01) ve hipotezler
- **H1:** En iyi klasik model (RandomForest, 6 eksen öznitelik) 3 sınıf val macro F1 0,847; LR 0,812; eşik
  kuralları ≤ 0,652; IsolationForest ikili 0,30. TinyMotionNet 0,98. Fark normal ↔ titreşim ayrımından geliyor.
- **H2:** 6 eksen birlikte (0,847) > yalnız ivme (0,826) > tek eksen (0,766) > yalnız jiro (0,728) ≈ büyüklükler (0,729).
- **H5:** Rastgele pencere ayrımı başarımı şişiriyor: RF 0,946 → uçuş bazlı 0,641; CNN 0,959 → 0,775 (ikili,
  havuzlanmış OOF). Grup katlarının sınıf dağılımı dengesiz; fold ortalaması değil OOF raporlanmalı.

## Dayanıklılık (yalnızca doğrulama; `training/robustness.py`)
| Aday | Temiz | Ters montaj | Rastgele SO(3) | Masada duran kart vekili | Masa darbesi vekili |
|---|---|---|---|---|---|
| E03_s1 | 0,980 | 0,167 | 0,217 | %100 darbe (yanlış) | %100 |
| E05dc_s1 (ivme DC çıkarımı) | 0,989 | 0,623 | 0,691 | 399/400 normal | %99 |
| E07dc_s1 (DC + SO(3)) | 0,830 | 0,826 | 0,852 | 400/400 titreşim (yanlış) | %99 |

Kural: ADR-0006 → ADR-0007 (montaja göre kısıtlı şart; E08yf/E08yfw sonuçlarından önce yazıldı).

## Final model seçimi (ADR-0007; test setinden önce)

3 tohum ortalamaları (yalnızca doğrulama):

| Aday | Temiz | Ters montaj | Yaw/ters | Rastgele SO(3) | Uygun? |
|---|---|---|---|---|---|
| E05dc | 0,987 | 0,626 | 0,721 | 0,692 | hayır |
| E08yf | 0,892 | 0,882 | 0,889 | 0,760 | hayır |
| **E08yfw** | **0,919** | **0,914** | **0,915** | 0,743 | **evet** |

Seçilen: **E08yfw tohum 2** (doğrulama F1 0,928) → `model/` (`tmn-w-375hz-dcyf-v1`, 21.219 parametre,
0,94 M MAC, ONNX 86 KB). Not: düz montajda (test seti koşulu) en yüksek doğrulama skoru E05dc'dedir; kural gereği
montaja dayanıklı aday seçildi.

## TIDL derlemesi (edgeai-tidl-tools 11_00_06_00, c7x_firmware 11_00_00_00, x86 konteyner)

258 doğrulama penceresinde x86 TIDL emülasyonu ↔ CPU FP32:

| Varyant | C7x düğüm | Argmax uyumu | Maks. logit farkı | Ort. fark |
|---|---|---|---|---|
| INT8, 64 kalibrasyon karesi (**seçilen**) | 11/11 | 0,992 | 2,05 | 0,239 |
| INT8, Gemm CPU'da | 10/11 | 0,992 | 1,63 | 0,234 |
| INT16 | 11/11 | 0,992 | 2,05 | 0,227 |
| INT8, kırpma kapalı | 11/11 | 0,992 | 2,05 | 0,239 |
| INT8, 120 kare / 10 iterasyon | 11/11 | 0,965 | 2,05 | 0,287 |

Teşhis: büyük farklar darbe pencerelerinde (normalize girişte 20–100σ); TIDL çıktısında bir logit −3,25'te
doyuyor. INT16 ve kırpma ayarı bunu değiştirmiyor; sınıf kararını nadiren etkiliyor. Kart üstünde doğrulanmadı.

## Final test değerlendirmesi (tek sefer; model commit'i dondurulduktan sonra)

| Ortam | Backend | Macro F1 (3 sınıf) | Gerçek veri macro F1 | Normal F1 | Titreşim F1 | Darbe F1 | Ham çıktı |
|---|---|---|---|---|---|---|---|
| ARM64 sunucu, ubuntu:22.04, resmî `calistir.py`, internetsiz | CPU FP32 (açık geri dönüş, `tidl_aktif=0`) | **0,9500** | 0,9249 | 0,927 | 0,923 | 1,000 | `benchmarks/final_test_2026-12-09/arm64_cpu_*` |
| x86 sunucu, TI tidl_tools 11_00_06_00 emülasyonu | TIDL INT8 (`tidl_aktif=1`) | **0,9499** | 0,9249 | 0,928 | 0,922 | 1,000 | `benchmarks/final_test_2026-12-09/x86_tidl_*` |

- Karışıklık matrisi (CPU): normal 153/7/0, titreşim 17/143/0, darbe 0/0/160.
- INT8 ↔ FP32: macro F1 farkı ≈0,00005 (0,949951 − 0,949904); pencere bazında argmax uyumu 0,983 (H3 destekleniyor).
- Bu ölçümlerin hiçbiri O1 üzerinde değildir; kart üstü TIDL çalıştırma BLOCKED (B1/B2).

## Sistem sağlığı katmanı (test seti kullanılmadı)

Kodlar: `src/tiny_aero/monitor.py`, `health.py`, `explain.py`, `ood.py`. Çalışma zamanı ile doğrulama aynı
`Monitor` sınıfını kullanır. Doğrulama betikleri: `training/validate_monitor.py`, `training/validate_explain.py`,
`training/fit_ood.py`.

### Gerçek uçuş akışlarında uçtan uca (IMU 0, 375 Hz, adım 32; eşikler yalnızca eğitim sağlıklı uçuşlarından)
Kalibrasyon (`model/health_calibration.json`): `warn_level` 72,66, `slope_k` 10, `slope_h_max` 82,66.

| Küme | Uçuş | Süre (s) | Ort. P(normal) | ANOMALY'de geçen süre | ANOMALY epizodu/dk | İlk ANOMALY (s) | Erken uyarı | Yeni örüntü epizodu/dk |
|---|---|---|---|---|---|---|---|---|
| val | NO_FAULT4 (sağlam) | 43,1 | 0,89 | %1,4 | 1,39 | 24,5 | 0 | 0 |
| val | FAULT_M3_5 | 42,7 | 0,20 | %88,8 | 11,2 | 0,42 | 0 | 1,40 |
| val | FAULT_M3_10 | 57,3 | 0,05 | %99,9 | 1,05 | 0,42 | 0 | 0 |
| train | NO_FAULT1–3 (sağlam) | 35–47 | 0,88–0,96 | %0–1,8 | 0–2,56 | — / 0,42 | 0 | 0–1,69 |
| train | 8 arızalı uçuş | 36–101 | 0,03–0,37 | %76–100 | 0,6–20,6 | 0,42–0,85 | 0–1 | 0 |

- Arızalı doğrulama uçuşlarında alarm ilk 0,42 s içinde geliyor. Sağlam doğrulama uçuşunda 43 s'de 1 yanlış alarm
  epizodu var (1,39/dk).
- **Erken uyarı (kademeli kötüleşme vekili, SENTETİK):** Sağlam bir doğrulama uçuşunun titreşim bileşeni,
  60–180 s arasında arızalı uçuşunkine doğru karıştırıldı. İlk gerçek ANOMALY 92,1 s'de geldi (arıza karışımı
  %26,7). EARLY_WARNING 94,9 s'de geldi, yani alarmdan sonra. Bu veride sağlık indeksi ayrı bir öncü süre
  kazandırmıyor; değeri sürekli şiddet/eğilim göstergesi olması (geçişte 8 kez açılıp kapanan pencere alarmını
  tek eğriye çeviriyor). Veri setinde gerçek kademeli bozulma uçuşu yoktur.

### Açıklanabilir alarm (`training/validate_explain.py`, doğrulama verisi)
- Eksen örtme, sinyali zayıflatan/kaldıran işlemlerle tutarlı: en çok katkı veren ekseni yarıya indirmek ya da
  ~94–105 Hz'i süzmek, rastgele bir ekseni değiştirmekten daha fazla olasılık düşürüyor (%75,5'inde; n=2932).
  Zaman permütasyonu ve gürültüyle değiştirme bunu doğrulamıyor. Bu yüzden "kanıtlanmış sadakat" değil,
  "zayıflatma/kaldırma altında tutarlı" diye raporlanır.
- Darbe yönü için model değil sinyal kanıtı kullanılır: en yüksek enerjili ivme ekseni = gerçek darbe yönü
  %99,2 (n=600; şans %33). Yalnızca model örtmesiyle bu oran %40,3'tür.
- Frekans: bant-durdurma örtmesiyle, titreşim alarmlarında modelin en çok dayandığı bant %64 (176/275)
  95–140 Hz, %21 50–95 Hz, %13 25–50 Hz. Bu, kırık kanadın ≈100–108 Hz'lik 1× rotor imzasıyla tutarlı.
  Açıklama başına 27 ek çıkarım; yalnızca alarm girişlerinde çalışır.

### Bilinmeyen örüntü (`training/fit_ood.py`; eğitimden fit, doğrulamada raporlama)
- 32 öznitelik (6 eksen × 5 bant log enerji + 2 AC RMS), sınıf ortalamaları + ortak Ledoit-Wolf kovaryansı,
  eşik = eğitim skorlarının 99,5. yüzdeliği. Pencere bazında yanlış "yeni" oranı: val normal %1,15, val titreşim
  %2,18. Çalışma zamanında 4 ardışık pencere şartı (debounce) var; gerçek doğrulama akışlarında sağlam uçuşta
  0 epizod.
- Sentetik "görülmemiş" ailelerden: gürültü patlamaları %99,6, tek eksen donması %76,2, 30 Hz/0,5 m/s² zayıf
  sinüs %27,6 yakalandı. Gürültü patlamalarının %33'ünü CNN emin biçimde "normal" diyordu; OOD bunların %98,8'ini
  yakaladı. Jiroskop sapması tek pencerede görünmüyor (%0,6); bunu sağlık katmanındaki sapma izleyicisi yapar.
