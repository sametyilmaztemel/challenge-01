# Deney günlüğü

Tüm sayılar **doğrulama** split'inden (NO_FAULT4 + 3. motor uçuşları) hesaplanmıştır; aksi belirtilmedikçe test
seti kullanılmamıştır. Ham çıktılar repoda: [`benchmarks/dogrulama_2026-12-09/`](../benchmarks/dogrulama_2026-12-09/README.md)
(yerel `runs/` klasöründen `python -m training.collect_results` ile toplanır; `runs/` git dışıdır):

| Dosya | İçerik |
|---|---|
| `deneyler_dogrulama_ozeti.json` | Her deney ve tohum için doğrulama macro F1, sınıf F1, parametre/MAC, yapılandırma |
| `dayaniklilik.json` | Ters montaj, rastgele SO(3), yaw/ters, masa vekilleri (`training/robustness.py`) |
| `klasik_yontemler.json`, `hipotezler_h2_h5.json` | Klasik yöntemler (E01), eksen alt kümeleri, rastgele ↔ uçuş bazlı bölme |
| `izleme_gercek_ucus_akislari.json` | Olay durum makinesi, sağlık skoru, sentetik kademeli bozulma vekili |
| `aciklanabilirlik.json`, `bilinmeyen_oruntu.json` | Açıklama doğrulaması, bilinmeyen örüntü dedektörü |
| `uzun_sureli_akis_arm64.json`, `gelistirme_makinesi_gecikme.json` | 20 dk akış testi, geliştirme makinesi gecikmesi |

Bu belgedeki "H" etiketleri çalışma hipotezlerinin kısa adlarıdır: H1 küçük CNN klasik yöntemleri geçer,
H2 çok eksen alt kümelerden iyidir, H3 INT8 kuantalama başarımı korur, H5 rastgele pencere bölmesi başarımı
şişirir. Numaralar sürekli değildir; yalnızca bu dördü raporlanır.

## Test seti erişim kaydı (dürüstlük günlüğü)

| Tarih | Ne oldu | Etki |
|---|---|---|
| 2026-12-09 | Bağımsız kod inceleme ajanı, `degerlendir.sh` / `olcum/calistir.py` uyumluluğunu sınamak için E03_s1 modelini `test-seti/` üzerinde çalıştırdı ve test macro F1 = 0,9459 (CPU) gördü. | E03, test sonucundan önce ADR-0006 dayanıklılık şartıyla zaten elenmişti (ters montaj 0,167, rastgele rotasyon 0,217). Bu sayı model seçiminde, eşik ayarında ya da herhangi bir kararda kullanılmadı. Final aday seçildikten sonra test seti değerlendirildi (aşağıda). |

## Örnekleme hızı (E-RATE)
| Konfigürasyon | Val macro F1 (3 tohum) |
|---|---|
| TinyMotionNet, 100 Hz (R100) | 0,686 ± 0,004 |
| TinyMotionNet, 375 Hz (E03) | 0,982 ± 0,004 |

Neden: rotorun 1× frekansı ≈100–108 Hz (ESC ≈6000–6500 rpm); kırık kanadın yarattığı dengesizlik bu
bileşeni değiştirir. 100 Hz'de Nyquist 50 Hz; bileşen kayboluyor. Kart üstü ICM-20948, 1125/(1+2) = 375 Hz ile birebir aynı hızda okunabiliyor.

## Mimari ve eğitim ablasyonları (375 Hz)
| Deney | Açıklama | Val macro F1 |
|---|---|---|
| E02 | 2 katmanlı hafif CNN | 0,946 ± 0,006 |
| E03 | TinyMotionNet 16-32-64, MaxPool | 0,982 ± 0,004 |
| E03np | Havuzlamasız (tek tohum) | 0,975 |
| E04 | Dar ağ (8-16-32; 2.723 parametre, 0,13 M MAC) | 0,967 ± 0,007 (ilk deneme klasör yeniden adlandırması sırasında yarıda kaldı; yeniden çalıştırıldı) |
| E05dc | İvmede pencere içi DC çıkarımı | 0,987 ± 0,002 |
| E06 | Artırımsız | 0,979 ± 0,003 |
| E07 | Tam SO(3) döndürme artırımı | 0,747 ± 0,028 |
| E07dc | DC çıkarımı + tam SO(3) artırımı | 0,855 ± 0,023 |
| E08yf | DC çıkarımı + yaw/ters artırımı | 0,892 ± 0,012 |
| E08yfw | E08yf, geniş ağ (24-48-96) | 0,919 ± 0,009 |

Kaynak: `deneyler_dogrulama_ozeti.json` (3 tohum ortalaması ± standart sapma).

## Klasik yöntemler (E01) ve hipotezler
- **H1:** En iyi klasik model (RandomForest, 6 eksen × 14 = 84 öznitelik) 3 sınıf val macro F1 0,847
  (büyüklükler eklenmiş 112 öznitelikle 0,835); LR 0,812; eşik kuralları ≤ 0,652; IsolationForest ikili 0,30.
  TinyMotionNet 0,98 (E03, yönelim artırımsız); seçilen montaja dayanıklı E08yfw 0,919. Fark normal ↔ titreşim
  ayrımından geliyor.
- **H2 (RandomForest ile):** 6 eksen birlikte (0,847) > yalnız ivme (0,826) > tek eksen (0,766) > yalnız jiro
  (0,728) ≈ büyüklükler (0,729).
- **H5:** Rastgele pencere ayrımı başarımı şişiriyor: RF 0,946 → uçuş bazlı 0,641; küçük CNN (8-16-32) 0,959 →
  0,775 (ikili görev, test dışı 14 uçuşta 5 katlı çapraz doğrulama, havuzlanmış katlar dışı tahmin). Grup
  katlarının sınıf dağılımı dengesiz; fold ortalaması değil OOF raporlanmalı.

## Dayanıklılık (yalnızca doğrulama; `training/robustness.py`)
| Aday | Temiz | Ters montaj | Rastgele SO(3) | Masada duran kart vekili | Masa darbesi vekili |
|---|---|---|---|---|---|
| E03_s1 | 0,980 | 0,167 | 0,217 | %100 darbe (yanlış) | %100 |
| E05dc_s1 (ivme DC çıkarımı) | 0,989 | 0,623 | 0,691 | 400/400 normal (eşik sonrası %57 normal, %43 UNKNOWN) | %100 |
| E07dc_s1 (DC + SO(3)) | 0,830 | 0,826 | 0,852 | 400/400 titreşim (yanlış) | %99 |
| **E08yfw_s2 (seçilen)** | 0,928 | 0,926 | 0,711 | 400/400 titreşim (model tek başına yanlış; kural tabanlı boşta kapısı `idle` olarak işaretler) | %100 |

E08yfw'nin üç tohumu da masa vekilini 400/400 titreşim olarak sınıflar. Durağan kartta NORMAL kararı
modelden değil, kural tabanlı boşta kapısından gelir; fan denemesinde beklenen sınıf garanti değildir
(30 Hz / 2 m/s² sinüs vekili %100 `impact_or_shock` olarak sınıflanıyor, `bilinmeyen_oruntu.json`). Planlanan
önlem kart üstü kayıtlarla ince ayardır (`tiny_aero record` + `training/finetune_device.py`).

Kural: ADR-0006 → ADR-0007 (montaja göre kısıtlı şart; E08yf/E08yfw sonuçlarından önce yazıldı).

## Final model seçimi (ADR-0007; test setinden önce)

3 tohum ortalamaları (yalnızca doğrulama):

| Aday | Temiz | Ters montaj | Yaw/ters | Rastgele SO(3) | Uygun? |
|---|---|---|---|---|---|
| E05dc | 0,987 | 0,626 | 0,721 | 0,692 | hayır |
| E08yf | 0,892 | 0,882 | 0,889 | 0,760 | hayır |
| **E08yfw** | **0,919** | **0,914** | **0,915** | 0,743 | **evet** |

Seçilen: **E08yfw tohum 2** (doğrulama F1 0,928) → `model/` (`tmn-w-375hz-dcyf-v1`, 21.219 öğrenilebilir
parametre; BN katlandıktan sonra ONNX'te 21.051; 0,94 M MAC, ONNX 86 KB). Not: düz montajda (test seti koşulu) en yüksek doğrulama skoru E05dc'dedir; kural gereği
montaja dayanıklı aday seçildi.

## TIDL derlemesi (edgeai-tidl-tools 11_00_06_00, c7x_firmware 11_00_00_00, x86 konteyner)

258 doğrulama penceresinde x86 TIDL emülasyonu ↔ CPU FP32 (manifestteki `final_full_test.npy` adı,
`run_on_host.sh`'ın emülasyon girdisine verdiği kopya adıdır; içerik `val_emul_258.npy` doğrulama pencereleridir,
test seti değildir):

| Varyant | C7x düğüm | Argmax uyumu | Maks. logit farkı | Ort. fark |
|---|---|---|---|---|
| INT8, 64 kalibrasyon karesi (**seçilen**) | 11/11 | 0,992 | 2,05 | 0,239 |
| INT8, Gemm CPU'da | 10/11 | 0,992 | 1,63 | 0,234 |
| INT16 | 11/11 | 0,992 | 2,05 | 0,227 |
| INT8, kırpma kapalı | 11/11 | 0,992 | 2,05 | 0,239 |
| INT8, 120 kare / 10 iterasyon | 11/11 | 0,965 | 2,05 | 0,287 |

Teşhis: büyük farklar darbe pencerelerinde (normalize girişte 20–100σ); TIDL çıktısında bir logit −3,25'te
doyuyor. INT16 ve kırpma ayarı bunu değiştirmiyor; sınıf kararını nadiren etkiliyor. Gemm CPU'ya alınmadı
(argmax uyumu aynı; tek alt-graf korunur). Bölümleme x86 derleyici raporundandır; kart üstünde doğrulanmadı.

## Final test değerlendirmesi (model dondurulduktan sonra; aynı model, iki backend)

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

| Küme | Uçuş | Süre (s) | Ort. P(normal) | ANOMALY'de geçen süre | ANOMALY epizodu/dk | İlk ANOMALY (s) | Sağlık uyarısı | Yeni örüntü epizodu/dk |
|---|---|---|---|---|---|---|---|---|
| val | NO_FAULT4 (sağlam) | 43,1 | 0,89 | %1,4 | 1,39 | 24,5 | 0 | 0 |
| val | FAULT_M3_5 | 42,7 | 0,20 | %88,8 | 11,2 | 0,42 | 0 | 1,40 |
| val | FAULT_M3_10 | 57,3 | 0,05 | %99,9 | 1,05 | 0,42 | 0 | 0 |
| train | NO_FAULT1–3 (sağlam) | 35–47 | 0,88–0,96 | %0–1,8 | 0–2,56 | — / 0,42 | 0 | 0–1,69 |
| train | 8 arızalı uçuş | 36–101 | 0,03–0,37 | %76–100 | 0,6–20,6 | 0,42–0,85 | 0–1 | 0 |

- Arızalı doğrulama uçuşlarında akış başlar başlamaz (ilk 2 pencere, 0,42 s) ANOMALY. 0,42 s mümkün olan en
  erken karardır: ≈ (128 + 32) / 375 s (iki pencere, adım 32; `persist_count` 2). Arıza uçuş boyunca mevcut olduğundan bu bir tespit
  gecikmesi değildir; sağlam eğitim uçuşu NO_FAULT3 de 0,42 s'de alarm veriyor. Sağlam doğrulama uçuşunda 43 s'de
  1 yanlış alarm epizodu var (24,49 s; 1,39/dk).
- **Sağlık uyarısı (kademeli düşüş; kademeli kötüleşme vekili, SENTETİK):** Sağlam bir doğrulama uçuşunun
  titreşim bileşeni, 60–180 s arasında arızalı uçuşunkine doğru karıştırıldı. Geçişteki ilk ANOMALY 92,07 s'de
  geldi (arıza karışımı %26,7). Sağlık uyarısı (`EARLY_WARNING` kaydı) 94,89 s'de geldi, yani alarmdan sonra;
  öncü süre iddia edilmez. Değeri sürekli şiddet/eğilim göstergesi olmasıdır: geçişte 7 kez açılıp kapanan
  pencere alarmını tek eğriye çeviriyor (vekildeki 8 ANOMALY epizodunun ilki, 24,49 s'de, geçiş başlamadan
  önceki yanlış alarmdır). Veri setinde gerçek kademeli bozulma uçuşu yoktur.

### Açıklanabilir alarm (`training/validate_explain.py`, doğrulama verisi)
- Eksen örtme, sinyali zayıflatan/kaldıran işlemlerle tutarlı: en çok katkı veren ekseni yarıya indirmek ya da
  4 noktalı hareketli ortalama alçak geçiren süzgeç (−3 dB ≈ 43 Hz, 93,75 Hz'de sıfır) uygulamak, rastgele bir
  ekseni değiştirmekten daha fazla olasılık düşürüyor (%75,5'inde; n=2932).
  Zaman permütasyonu ve gürültüyle değiştirme bunu doğrulamıyor. Bu yüzden "kanıtlanmış sadakat" değil,
  "zayıflatma/kaldırma altında tutarlı" diye raporlanır.
- Darbe yönü için model değil sinyal kanıtı kullanılır: sentetik enjekte darbelerde (n=600, bilinen eksen,
  1,5–8 g) en yüksek enerjili ivme ekseni = gerçek darbe yönü %99,2 (şans %33). Yalnızca model örtmesiyle bu
  oran %40,3'tür.
- Frekans (bant-durdurma örtmesi, doğru tahmin edilen pencereler): modelin en çok dayandığı bant titreşim
  pencerelerinde %62,8 (1711/2726) 95–140 Hz, %24,0 (653) 50–95 Hz, %11,6 (317) 25–50 Hz; normal pencerelerde de
  %76,2 (642/843) 95–140 Hz. Model genel olarak rotor bandına bakıyor; bu, arızaya özgü bir imzanın kanıtı
  değildir (`aciklanabilirlik.json` → `frequency_attribution_band_stop`).
- Açıklama başına 27 çıkarım (1 temel + 6 eksen + 2 sensör grubu + 5 bant + 13 zaman); yalnızca alarm
  girişlerinde çalışır. Geliştirme makinesi CPU'sunda açıklama başına ortalama 1,22 ms (O1 değil).
  Çalışma zamanı özeti "Alarm kararı en çok {eksen} eksenine duyarlı (…); model en çok X–Y Hz bandına
  dayanıyor." biçimindedir: fiziksel neden değil, model duyarlılığı bildirir.

### Bilinmeyen örüntü (`training/fit_ood.py`; eğitimden fit, doğrulamada raporlama)
- 32 öznitelik (6 eksen × 5 bant log enerji + 2 AC RMS), sınıf ortalamaları + ortak Ledoit-Wolf kovaryansı,
  eşik = eğitim skorlarının 99,5. yüzdeliği. Pencere bazında yanlış "yeni" oranı: val normal %1,15, val titreşim
  %2,18. Çalışma zamanında 4 ardışık pencere şartı (debounce) var; gerçek doğrulama akışlarında sağlam uçuşta
  0 epizod.
- Sentetik "görülmemiş" ailelerden: gürültü patlamaları %99,6, tek eksen donması %76,2, 30 Hz/0,5 m/s² zayıf
  sinüs %27,6 yakalandı. Gürültü patlamalarının %33'ünü CNN emin biçimde "normal" diyordu; OOD bunların %98,8'ini
  yakaladı. Jiroskop sapması tek pencerede görünmüyor (%0,6); bunu sağlık katmanındaki sapma izleyicisi yapar.
