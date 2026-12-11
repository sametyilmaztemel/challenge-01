# Deney günlüğü

Sayılar aksi belirtilmedikçe **doğrulama** split'inden (NO_FAULT4 + 3. motor uçuşları) hesaplanmıştır. Test
uçuşlarını ya da `test-seti/`'ni kullanan her çalıştırma aşağıdaki erişim kaydında tarihiyle listelenir ve dosya
adında `test` geçer. Tam dosya dizini: [`benchmarks/README.md`](../benchmarks/README.md). Ham çıktılar repoda: [`benchmarks/dogrulama_2026-12-09/`](../benchmarks/dogrulama_2026-12-09/README.md)
(yerel `runs/` klasöründen `python -m training.collect_results` ile toplanır; `runs/` git dışıdır):

| Dosya | İçerik |
|---|---|
| `deneyler_dogrulama_ozeti.json` | Her deney ve tohum için doğrulama macro F1, sınıf F1, parametre/MAC, yapılandırma |
| `dayaniklilik.json` | Ters montaj, rastgele SO(3), yaw/ters, masa vekilleri (`training/robustness.py`) |
| `klasik_yontemler.json`, `hipotezler_h2_h5.json` | Klasik yöntemler (E01), eksen alt kümeleri, rastgele ↔ uçuş bazlı bölme |
| `izleme_gercek_ucus_akislari.json` | Olay durum makinesi, sağlık skoru, sentetik kademeli bozulma vekili |
| `aciklanabilirlik.json`, `bilinmeyen_oruntu.json` | Açıklama doğrulaması, bilinmeyen örüntü dedektörü |
| `uzun_sureli_akis_arm64.json`, `gelistirme_makinesi_gecikme.json` | 20 dk akış testi, geliştirme makinesi gecikmesi |
| `hasar_siddeti_secim.json`, `hasar_siddeti_test_tek_sefer.json` | Hasar şiddeti başlığı: doğrulamada seçim, tek seferlik test (ADR-0008) |
| `ogren_izle_cihaz_tabani.json` | Öğren ve izle: öznitelik seçimi, doğrulama, sentetik masa senaryosu, tek seferlik test (ADR-0009) |

Bu belgedeki "H" etiketleri çalışma hipotezlerinin kısa adlarıdır: H1 küçük CNN klasik yöntemleri geçer,
H2 çok eksen alt kümelerden iyidir, H3 INT8 kuantalama başarımı korur, H5 rastgele pencere bölmesi başarımı
şişirir. Numaralar sürekli değildir; yalnızca bu dördü raporlanır.

## Test seti erişim kaydı (dürüstlük günlüğü)

| Tarih | Ne oldu | Etki |
|---|---|---|
| 2026-12-09 | Bağımsız kod inceleme ajanı, `degerlendir.sh` / `olcum/calistir.py` uyumluluğunu sınamak için E03_s1 modelini `test-seti/` üzerinde çalıştırdı ve test macro F1 = 0,9459 (CPU) gördü. | E03, test sonucundan önce ADR-0006 dayanıklılık şartıyla zaten elenmişti (ters montaj 0,167, rastgele rotasyon 0,217). Bu sayı model seçiminde, eşik ayarında ya da herhangi bir kararda kullanılmadı. Final aday seçildikten sonra test seti değerlendirildi (aşağıda). |
| 2026-12-09 | Final model (`tmn-w-375hz-dcyf-v1`) seçilip dondurulduktan sonra resmî betikle `test-seti/` üzerinde değerlendirildi (ARM64 CPU FP32, x86 TIDL INT8 emülasyonu; `benchmarks/final_test_2026-12-09/`). | Ön kayıtlı final değerlendirme (ADR-0006); sonuç ne olursa olsun raporlandı, hiçbir seçimde kullanılmadı. |
| 2026-12-10 | Hasar şiddeti başlığı seçilip dondurulduktan sonra test bölmesinde (M4 + NO_FAULT5/6) bir kez değerlendirildi (`training/severity.py test`, ikinci koşuyu reddeder). | Ön kayıtlı (ADR-0008 md. 5); sonuç hiçbir seçimde kullanılmadı. |
| 2026-12-10 | Cihaz tabanı, öznitelik türü ve tüm ayarlar sabitlendikten sonra test uçuşlarında yalnızca `bands` için bir kez değerlendirildi. | Ön kayıtlı (ADR-0009 md. 4); seçim kuralındaki değişiklik testten önce yapıldı (ADR-0009 "Sonuç"). |
| 2026-12-10 | v2 modeli (`tmn-w-375hz-dcyf-sev-v2`) resmî betikle `test-seti/` üzerinde çalıştırıldı (ARM64 CPU, x86 TIDL emülasyonu). | Sınıflandırma çıktısı v1 ile bit düzeyinde aynı; şiddet metriği ön kayıtlı ek metriktir (ADR-0008 md. 5). |
| 2026-12-10 | Güven kalibrasyonu (ADR-0010): sıcaklık T ve eşik doğrulamada sabitlendikten sonra `training.calibrate` ECE/Brier'i `test-seti/` üzerinde yalnızca raporlama için hesapladı (`guven_kalibrasyonu.json` → `test_seti`). | Ön kayıtlı (ADR-0010 md. 4); sınıf kararları değişmez, test hiçbir seçimde kullanılmadı. Aynı ölçüler v2 resmî koşusunda da `ek_metrikler.ece*` olarak çıkar. |
| 2026-12-11 | Olay düzeyi değerlendirme (ADR-0015): dondurulmuş izleyici test uçuşlarında (NO_FAULT5/6, FAULT_M4_5/10 ve bunların eklenmiş başlangıçları) bir kez çalıştırıldı (`olay_duzeyi_test.json`; betik ikinci koşuyu reddeder). | Ön kayıtlı, sonuçtan önce yazıldı; hiçbir seçimde kullanılmadı. Gösterdiği yüksek yanlış alarm, ayrı bir ön kayıtlı çalışmayı (ADR-0016) başlattı; o çalışmanın seçimi yalnızca eğitim/doğrulama uçuşlarıyla yapıldı. |
| 2026-12-11 | Alarm kalıcılığı (ADR-0016): eğitim/doğrulamada seçilen (6, 3) ayarı test uçuşlarında bir kez çalıştırıldı (`alarm_kaliciligi_test.json`). | Ön kayıtlı; ayar testten önce varsayılan yapılmıştı; test sonucu ayarı değiştirmedi. |
| 2026-12-11 | "n pencerenin k'sı" oylama (ADR-0017). | **Test kullanılmadı:** ön kayıtlı kural gereği seçim verisinde fayda görülmediği için test koşulmadı (`alarm_oylama_secim.json`). |

Türetilmiş istatistikler (ör. güven aralıkları, `benchmarks/guven_araliklari.json`) yalnızca
yukarıdaki koşuların repoya yazılmış sayılarından hesaplanır; yeni erişim değildir. Dış doğrulama (ADR-0018)
UAV-FD test uçuşlarını kullanmaz.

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

- (Bu bölümdeki sayılar ADR-0016 öncesindeki 2 pencerelik giriş ayarıyladır.) Arızalı doğrulama uçuşlarında akış başlar başlamaz (ilk 2 pencere, 0,42 s) ANOMALY. 0,42 s mümkün olan en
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

## Hasar şiddeti başlığı (ADR-0008; `training/severity.py`)

Dondurulmuş E08yfw tohum 2 gövdesinin GAP çıkışı (96 boyut) üzerinde ayrı bir başlık; etiketler uçuş kimliğinden
(yok = NO_FAULT*, hafif = FAULT_M*_5, ağır = FAULT_M*_10), yalnızca gerçek pencereler. Eğitim 14.010 gerçek
pencere (3.273 / 4.197 / 6.540), doğrulama 3.886 (954 / 1.639 / 1.293). AdamW lr 1e-3, en fazla 30 epoch,
sınıf ağırlıklı kayıp, artırım yaw/ters + ölçek + gürültü. Ham çıktı: `hasar_siddeti_secim.json`.

| Aday (doğrulama macro F1) | Tohum 1 | Tohum 2 | Tohum 3 | Ort. ± std |
|---|---|---|---|---|
| linear, Gemm(96→3) | 0,811 | 0,814 | 0,812 | 0,812 ± 0,002 |
| **mlp32**, Gemm(96→32)–ReLU–Gemm(32→3) | 0,811 | 0,811 | **0,818** | 0,813 ± 0,004 |
| Bant enerjisi (32) + lojistik regresyon (C doğrulamada seçildi: 0,1) | — | — | — | 0,583 |

Seçilen mlp32 tohum 3, doğrulamada uçuş bazında doğruluk: NO_FAULT4 0,827, FAULT_M3_5 0,802, FAULT_M3_10 0,821.
İki başlık arasındaki fark tohumlar arası sapmanın altındadır.

**Tek seferlik test** (`hasar_siddeti_test_tek_sefer.json`; M4 + NO_FAULT5/6, n = 682):

| | yok | hafif | ağır |
|---|---|---|---|
| Gerçek yok (342) | 319 | 18 | 5 |
| Gerçek hafif (153) | 19 | 123 | 11 |
| Gerçek ağır (187) | 0 | 60 | 127 |

Macro F1 0,801, doğruluk 0,834, dengeli doğruluk 0,805. Uçuş bazında doğruluk: NO_FAULT5 0,950, NO_FAULT6 0,918,
FAULT_M4_5 0,804, FAULT_M4_10 0,679. Ağır hasarın hafif sayılması baskın hata türüdür.

**`test-seti/` (320 gerçek örnek; `benchmarks/final_test_2026-12-10_v2/`):**

| Ortam | Şiddet macro F1 | Doğruluk | F1 yok / hafif / ağır |
|---|---|---|---|
| ARM64 CPU FP32, resmî `calistir.py` | 0,802 | 0,834 | 0,937 / 0,715 / 0,755 |
| x86 TIDL INT8 emülasyonu | 0,789 | 0,825 | 0,935 / 0,686 / 0,747 |

INT8 paritesi (x86 emülasyonu, 258 doğrulama penceresi; `benchmarks/dogrulama_2026-12-09/tidl_karisik_hassasiyet.json`, "int8 (deployed)"):
`logits` argmax uyumu 0,992, `severity_logits` argmax uyumu 0,915, `embedding` kosinüsü 0,974.

## Öğren ve izle: cihaz tabanı (ADR-0009; `training/validate_baseline.py`)

Gerçek sürekli uçuş akışları (IMU 0, 375 Hz, adım 32); her bölmede bir sağlam uçuşun ilk 20 s'si öğrenilir.
Eşik = öğrenme skorlarının 99,5. yüzdeliği × 1,5; epizot için 4 ardışık pencere. Ham çıktı:
`ogren_izle_cihaz_tabani.json`.

**Öznitelik seçimi (yalnızca eğitim; NO_FAULT1'den öğren):**

| Uçuş | bands alarm süresi | bands epizot/dk | embedding alarm süresi | embedding epizot/dk |
|---|---|---|---|---|
| NO_FAULT1 kalanı (sağlam) | %0 | 0 | %0 | 0 |
| NO_FAULT2 (sağlam) | %5,6 | 5,1 | %96,4 | 6,8 |
| NO_FAULT3 (sağlam) | %0,9 | 1,3 | %48,8 | 26,8 |
| 8 arızalı uçuş | %0–99,8 | 0–15,7 | %32,6–99,8 | 0,6–17,2 |
| AUROC (959 sağlam ↔ 6.100 arızalı pencere) | 0,688 | | 0,722 | |

Değiştirilmiş kural (alarm süresi ≤ %10 şartı, ardından AUROC) bands'i seçti; değişikliğin zamanı ve gerekçesi
ADR-0009 "Sonuç" bölümündedir.

**Doğrulama ve test:**

| Bölme | Tür | Sağlam: epizot/dk | %5 hasar: alarm süresi | %10 hasar: alarm süresi | AUROC |
|---|---|---|---|---|---|
| val (NO_FAULT4'ten öğren) | bands | kalan 0 | M3_5 %22,7 | M3_10 %99,6 | 0,992 |
| val | embedding | kalan 0 | M3_5 %87,8 | M3_10 %99,6 | 0,993 |
| **test** (NO_FAULT5'ten öğren, bir kez) | bands | kalan 0, NO_FAULT6 0 | M4_5 %5,8 (ilk epizot 15,3 s) | M4_10 %2,4 (ilk epizot 30,4 s) | 0,937 |

Doğrulamada başka sağlam uçuş olmadığı için val AUROC'u yalnızca öğrenilen uçuşun kalanıyla hesaplanır;
eğitim ve test AUROC'larıyla karşılaştırılamaz.

**Sentetik masa senaryosu (SENTETİK; 40 Hz dengeli fan, 60 s öğrenme, değişiklik 180 s'de, 5 tohum):**

| Dengesizlik | bands | embedding |
|---|---|---|
| 1× ×3 + 2× harmonik | 5/5, 0,39 s | 5/5, 0,31 s |
| 1× ×2 | 5/5, 0,39 s | 5/5, 0,31 s |
| 1× ×1,5 | 5/5, medyan 0,48 s (en kötü 6,2 s) | 5/5, 0,31 s |
| 1× ×1,25 | 0/5 | 5/5, medyan 0,48 s |
| Değişiklik öncesi yanlış alarm (toplam 10 dk) | 0 | 0 |
| Kart 30° eğilip tutuluyor (arızasız) | eğilme sırasında 1 epizot, sonra 0 (5/5) | aynı (5/5) |

Masa senaryosunda embedding daha duyarlıdır; uçuşlar arası sağlam uçuşlarda ise yanlış alarmı kabul edilemez
düzeydedir. Varsayılan `bands`; `learn --features embedding` seçeneği kodda durur ama doğrulanmış varsayılan değildir.

## Güven kalibrasyonu (ADR-0010)
Sıcaklık ölçekleme doğrulamada uyduruldu: sınıflandırma T = 0,671 (model az emin), şiddet T = 0,971. ECE
(sınıflandırma) doğrulama 0,0434 → 0,0077, `test-seti/` 0,0611 → 0,0163; şiddette önemli değişiklik yok. Sınıf
kararları değişmez. Ayrıntı ve uygulama kapsamı: [adr/0010](adr/0010-confidence-calibration.md#sonuç-2026-12-10).

## Arızalı motorun konumu (ADR-0011, araştırma)
Şiddetler arası iki katlı protokol, resmî test uçuşları hariç 5 motor: CNN 0,703 / 0,420 (ort. 0,561), lojistik
regresyon 0,520 / 0,533 (ort. 0,527); şans 0,20, eşik 0,6 → sınırlama. Ayrıntı:
[adr/0011](adr/0011-fault-isolation-research.md#sonuç-2026-12-10).

## TIDL karışık hassasiyet (şiddet başlığı)
258 doğrulama penceresinde, x86 emülasyonu: gerçek pencerelerde şiddet argmax uyumu INT8 0,936; şiddet katmanları
16-bit 0,942; gövdenin son katmanlarıyla birlikte 16-bit 0,948 (172 pencerede en fazla 2 pencere fark). INT8 korundu.
Kayıp esas olarak gövde kuantalamasından geliyor. Ham çıktı:
[`tidl_karisik_hassasiyet.json`](../benchmarks/dogrulama_2026-12-09/tidl_karisik_hassasiyet.json).

## Aşama aşama gecikme profili (`python -m tiny_aero profile`)
Sentetik akış, 2000 pencere, ısınma hariç, CPU, 1 iş parçacığı (O1 değil):

| Ortam | Toplam/pencere ort. (ms) | p99 | Çıkarım ort. | Açıklama (alarm girişi) | Bütçe payı (p99) |
|---|---|---|---|---|---|
| Geliştirme makinesi (Apple M2, boşta) | 0,42 | 0,46 | 0,038 | 1,25 | ×185 |
| ARM64 sunucu konteyneri | 1,48 | 3,43 | 0,152 | 3,96 | ×25 |

Bütçe 32/375 s = 85,3 ms. JSONL yazımı ve şiddet EWMA'sı sayılmaz; yenilik skoru her pencerede hesaplanır
(çalışma zamanında kapılı), yani toplam temkinlidir. Ham çıktılar: `asama_gecikme_profili_*.json`.

## Kart günü uyarlaması (ADR-0012; sentetik masa kayıtları, boru hattı denemesi)

`training/device_update.py`, 6 sentetik fan kaydı (6 × 30 s, 48–52 Hz; **gerçek kart kaydı değil**).
İnce ayarsız macro F1 0,00; başlık uyarlaması LORO 1,00; şiddet/gömme çıkışı farkı 0. Tekrar verisi
taraması (yalnızca UAV doğrulama; test seti okunmadı):

| Kayıp payı w | Pencere/sınıf | UAV doğrulama sonrası (önce 0,928) | Sentetik LORO |
|---|---|---|---|
| 0,5 | 200 | 0,878 | 1,000 |
| **0,5** | **600** | **0,906** (seçilen) | **1,000** |
| 0,7 | 600 | 0,914 | 0,994 |
| 0,85 | 600 | 0,919 | 0,961 |

Aday model TIDL 11_00_06_00 ile derlendi: 1 alt çizge, 14/14 düğüm; x86 emülasyonu ↔ CPU karar uyumu
64/64. Kaynak: `benchmarks/dogrulama_2026-12-09/kart_uyarlama_sentetik.json`.

## Uzaktan demo simülasyonu (ADR-0013; simülasyon, kart ölçümü değil)

`training/simulate_remote_demo.py`: gerçek sürücü kodu, simüle ICM-20948 (dinlenme gürültüsü + öz-test bitleri,
DLPF köşesinde birinci dereceden yanıt), dağıtılan ONNX (CPU). Öz-test büyüklüğü varsayımdır (2–400 mg).
Tüm büyüklüklerde dinlenmede yanlış cihaz bölümü 0, uyarım kapanınca bölüm kapanıyor; cihaz anomalisi 8 Hz kare
dalgada 0,33–0,41 s, 3 Hz'de 0,38–0,46 s, 50 ms darbede ≥25 mg için 0,35 s (2–10 mg'da yok). Sınıflandırıcı
(8 Hz kare dalga) 10–50 mg'da çoğunlukla `abnormal_vibration`, ≥100 mg'da `impact_or_shock` diyor; 3 Hz'de 100 mg'da
çoğunluk `unknown` (83/129), ≥200 mg'da `impact_or_shock`; 50 ms darbede birkaç pencere `abnormal_vibration`
ya da `impact_or_shock`; öz-test İHA arızası olmadığı
için bu etiket teşhis sayılmaz. Kaynak: `benchmarks/dogrulama_2026-12-09/uzaktan_demo_simulasyon.json`.

## Olay düzeyinde değerlendirme ve alarm kalıcılığı (ADR-0015, ADR-0016; gerçek test uçuşları, tek çalıştırma, O1 değil)

Pencere düzeyindeki test başarımı (macro F1 0,950) sahadaki yanlış alarm sıklığını göstermez. Önceden yazılmış
protokolle dondurulmuş izleyici test uçuşlarında bir kez çalıştırıldı:
- Eski varsayılan (ANOMALY'ye girmek için 2 pencere): başlangıç tespiti 4/4, 0,32–0,52 s; ancak sağlam
  uçuşlarda 117 s'de 8 yanlış alarm bölümü.
- Kalıcılık, yalnızca eğitim ve doğrulama uçuşlarıyla ve önceden yazılmış kuralla 6 pencereye çıkarıldı
  (yeni varsayılan).
- Testte yeni varsayılanla yanlış alarm 3 bölüm (%1,1 süre). Tespit 4/4, ancak hafif hasarda (M4_5) 4,7–4,9 s
  sürdü.

Ayrıntı: `benchmarks/dogrulama_2026-12-09/olay_duzeyi_{val,test}.json`, `alarm_kaliciligi_{secim,test}.json`.
- "n pencerenin k'sı" oylama kuralı (ADR-0017) eğitim ve doğrulamada mevcut ardışık kuraldan iyi çıkmadı.
  Hızlı adaylar yanlış alarm üretti; diğerleri eşit kaldı. Önceden yazılmış eşitlik kuralı mevcut kuralı seçti,
  test çalıştırılmadı (`alarm_oylama_secim.json`).

## Dış doğrulama: DronePropA (ADR-0018; sıfır atış, başarısız)

Başka bir dört rotorlu araçta (QDrone 2; kenar kesiği, çatlak, yüzey kesiği; 60 uçuş) hiç eğitim yapılmadan:
- sınıflandırıcının pencere AUROC değeri 0,475 / 0,481, yani şans düzeyi;
- sağlam pencerelerin %57–72'si anomali sayıldı;
- öğren ve izle katmanının AUROC değeri 0,58–0,59.

Model başka bir platforma doğrudan taşınamıyor. **Çekince:** DronePropA'nın 1 kHz sinyali yalnızca kenar
örtüşmesi süzgeciyle 375 Hz'e indirildi; eğitim verisindeki uçuş kontrolcüsü süzgeci (ivme 20 Hz, jiroskop 46 Hz)
ya da kartın DLPF'si uygulanmadı. Model, eğitim/dağıtım zinciri yerine filtresiz 1 kHz zincirle beslendi; bu
yüzden sonuç platform farkını girdi zinciri farkından ayıramaz. Sensör zinciri eşlenmiş yeniden test
(ADR-0019) planlanıyor; ön kaydı henüz yok. Kaynak: [`benchmarks/dis_dogrulama_dronepropa.json`](../benchmarks/dis_dogrulama_dronepropa.json).

