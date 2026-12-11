## 6. Sınırlamalar, yeniden üretim ve sonuç

### 6.1 Sınırlamalar

Aşağıdaki liste bir özettir; tam liste, ayrıntı ve kanıt dosyaları `docs/LIMITATIONS.md` dosyasındadır.

**Donanım ve ölçüm ortamı**

- **Gerçek O1 doğrulaması kısmi.** 2026-12-11'de uzaktan erişim kartında resmî betik (TIDL, `basarili`), gecikme, canlı ICM-20948, öz-test, demo provası, servis + MAVLink ve 15 dakikalık dayanıklılık ölçüldü (Bölüm 4.8). Kart hareketsiz ve uzaktaydı: fiziksel titreşim/darbe, gerçek bir İHA ve 15 dakikadan uzun ısınma doğrulanmadı; demo videosu henüz çekilmedi (`docs/BLOCKERS.md` B5). Eğitim, doğrulama ve izleme katmanlarının doğruluk sayıları O1 dışındadır (`docs/LIMITATIONS.md` md. 1).
- **TIDL bu modelde kazanç sağlamıyor.** Gerçek O1'de model TIDL ile 1,37 ms, CPU ile 1,06 ms; süreç CPU kullanımı %44,1 ↔ %40,9 (md. 29).
- **Yoklamalı sensör okuması zaman boşlukları üretiyor.** 15 dakikalık O1 testinde pencerelerin %2,4'ü `timestamp_gap` ile geçersiz; sistem doğru biçimde SENSOR_INVALID'e geçti, ama bu sürelerde izleme kördür. Donanım FIFO'lu okuma yapılmadı (md. 28).
- **INT8 kaybı.** TIDL emülasyonunda uç darbe pencerelerinde bir logit yaklaşık −3,25'te doyuyor; sınıf kararını nadiren etkiliyor (test argmax uyumu 0,983) (`docs/LIMITATIONS.md`, md. 6). Şiddet başlığında kayıp daha büyük: test şiddet macro F1 0,802 (CPU FP32) → 0,789 (INT8 emülasyonu) (`benchmarks/final_test_2026-12-10_v2/arm64_cpu_calistir_sonuc.json`, `x86_tidl_emulasyon_sonuc.json`); gerçek O1'de TIDL ile de 0,789.
- **Sensör okuma ve sensör zinciri.** Sürücü FIFO yerine 375 Hz'de yoklama yapar. Eğitim verisi ArduPilot'un filtrelediği IMU'dan, kart verisi ICM-20948 DLPF'sinden geçer; modelin en çok dayandığı ~100 Hz bileşeni iki zincirde de durdurma bandındadır. Bu, kart üstündeki en büyük alan farkı riskidir ve kartta titreşim altında doğrulanmadı; öykünmede mevcut DLPF ayarı gerçek veri F1'ini 0,8938'den 0,7900'a düşürüyor (Bölüm 4.9; `docs/LIMITATIONS.md`, md. 7–8).

**Veri ve genelleme**

- **Başka bir drone'a genelleme gösterilemedi (en önemli sınırlama).** Hiç eğitim yapılmadan başka bir dört rotorlu araçta (DronePropA, QDrone 2) sınıflandırıcı şans düzeyinde kaldı (pencere AUROC 0,475 / 0,481), sağlam pencerelerin %57–72'sini anomali saydı. Sensör zinciri eşlenmiş tekrarda (ADR-0019) da sonuç değişmedi (0,449; tüm varyantlarda ≤ 0,60). "Öğren ve izle" SP2'de 0,74–0,90 verdi ama karıştırıcı nedeniyle aktarılabilirlik kanıtı sayılmaz (`benchmarks/dis_dogrulama_dronepropa.json`, `dis_dogrulama_dronepropa_v2.json`, `docs/LIMITATIONS.md` md. 26). Yeni bir platformda uyarlama gerekir.
- **Test başlığı tek motora dayanıyor ve iyimser.** Bir-motor-dışarıda çapraz doğrulamada gerçek veri F1 ortancası resmî tanımla 0,5624 (0,3742–0,7440), 2 sınıf görünümüyle 0,7399; test değeri 0,9249 bu aralığın üstünde. Yalnızca tohum 1 koştu; tohum değişkenliği ölçülmedi (Bölüm 4.9; md. 27, 31).

- **Alan farkı (İHA → masa).** Model uçan bir hexarotorun titreşimiyle eğitildi. Sentetik "masada duran kart" vekilinde seçilen model pencerelerin 400/400'ünü `abnormal_vibration` olarak sınıflıyor; durağan durumda NORMAL kararı modelden değil, kural tabanlı boşta kapısından (`idle`) gelir. 30 Hz / 2 m/s² sinüs vekili %100 `impact_or_shock` sınıflanıyor (`benchmarks/dogrulama_2026-12-09/dayaniklilik.json`, `bilinmeyen_oruntu.json`). Masadaki bir fanın hangi sınıfı alacağı kartta ölçülmeden bilinemez.
- **Darbe sınıfı yarı sentetik.** Gerçek pencerelere modellenmiş şok eklenerek üretildi ve kolay ayırt ediliyor (test F1 1,0). Bu yüzden yalnızca gerçek pencerelerden hesaplanan macro F1 ayrıca verilir: 0,925 (CPU FP32), 3 sınıflı 0,950'ye karşı (`benchmarks/final_test_2026-12-10_v2/arm64_cpu_calistir_sonuc.json`).
- **Tek veri seti, tek platform, küçük veri.** Tüm etiketli veri UAV-FD'nin 18 uçuşundan gelir; doğrulama ve test birkaç uçuştan oluşur, güven aralıkları geniştir (`docs/DATASET_CARD.md`; `docs/LIMITATIONS.md`, md. 5). Örnek: sağlam test uçuşlarında 117,2 s'de 3 yanlış alarm için tam Poisson %95 aralığı 0,62–8,77 olaydır (`benchmarks/guven_araliklari.json`).
- **Montaj varsayımı.** Dayanıklılık düz montaj için sağlandı; tam 3B rastgele yönelimde doğrulama F1 0,743'e düşer (`docs/LIMITATIONS.md`, md. 4).
- **Şiddet uçuş koşullarıyla karışabilir.** Her motor ve hasar düzeyi için tek uçuş vardır; görülmemiş M4 motorunda %10 hasarlı pencerelerin %32'si (60/187) `hafif` sayıldı. Negatif kontrolde üç sağlam uçuş gömmeden dengeli doğruluk 0,7219 ile ayrılıyor (şans 0,333); şiddet LOMO ortancası 0,5724 (`docs/LIMITATIONS.md`, md. 17).

**İzleme katmanları ve demo**

- **Olay düzeyinde yanlış alarm ve gecikme takası (ADR-0016).** Varsayılan ayarla sağlam test uçuşlarında 117 s'de hâlâ 3 yanlış alarm bölümü var; kalıcılık artırıldığı için hafif hasarda tespit 4,7–4,9 s'ye uzadı ve seçim verisindeki gecikme teste tam taşınmadı (md. 25; Bölüm 4.5). Modelin görmediği uçuşlarda (katlar dışı) aynı kural 3,44 dakikada 29 yanlış alarm bölümü verdi ve bütçeye uyan aday bulunamadı (md. 30; Bölüm 4.9).
- **Sağlık uyarısı öncü süre sağlamıyor.** Sentetik kademeli bozulmada sağlık uyarısı (94,89 s) sınıflandırıcı alarmından (92,07 s) sonra geliyor; "erken uyarı" iddiası yoktur (md. 11).
- **Cihaz tabanı.** Bir uçuştan öğrenilen taban sağlam ikinci uçuşta 5,1 epizot/dk yanlış alarm verdi; sabit eşik tutucu olduğundan M4 arızalı test uçuşlarında alarm süresi yalnızca %5,8 ve %2,4. Oturumlar arası mevcut ×1,5 eşiği 8,29 dakikada 22 yanlış alarm verir; CUSUM aynı bütçede daha duyarlıdır (öneri) (md. 19–20).
- **Açıklamalar ve bilinmeyen örüntü dedektörü sınırlı.** Frekans açıklaması rotor bandına (95–140 Hz) dayanır ve bu bant normal pencerelerde de baskındır (%76,2); açıklama fiziksel neden değil model duyarlılığı bildirir. Dedektör küçük tek öznitelik kaymalarına duyarsızdır (md. 12–13).
- **Güven kalibrasyonu çevrimdışı.** Sıcaklık CPU FP32 logitlerinde uyduruldu; gerçek O1'de TIDL çıktılarında ECE 0,0640 → 0,0223 (md. 22).
- **Uzaktan demo uyarımı fiziksel değil.** Demo, IMU öz-test uyarımı ya da etiketli yazılım enjeksiyonu kullanır; bu, mekanik arıza tespitinin kanıtı değildir. Öz-test tepkisi gerçek O1'de güçlü ölçüldü (ivme ~437–533 mg); `rapor/uzaktan_demo_simulasyon.png` ise bir ölçüm değil simülasyondur (md. 24; `docs/adr/0013-remote-board-demo.md`).
- **Kapsam dışı ve izlenebilirlik.** Arızalı motor konumu (araştırmada ortalama macro F1 0,56), barometre/pusula füzyonu ve dijital ikiz üründe yok. `run.json` dosyalarında `git_sha` "unknown"dır; sonuçlar modele ONNX SHA256 ile bağlıdır (md. 15–16, 23).

### 6.2 Yeniden üretim

Komutlar `takimlar/0rce/` içinden çalıştırılır; ayrıntılı sıra `docs/REPRODUCIBILITY.md` dosyasındadır. Eğitim ortamı Python 3.10, torch 2.5.1, numpy 1.26.4, onnx 1.16.2, onnxruntime 1.19.2'dir.

| Adım | Komut | Beklenen / not |
|---|---|---|
| Resmî biçim denetimi | `python3 olcum/kontrol.py --takim 0rce` (repo kökünden) | Teslim yapısı geçerli |
| Resmî değerlendirme | `sudo python3 olcum/calistir.py --takim 0rce` | Gerçek O1'de `basarili`, macro F1 0,9499 (TIDL, `tidl_aktif` 1); O1 dışı ARM64'te 0,9500 (CPU FP32), x86'da 0,9499 (TIDL INT8 emülasyonu) |
| Kart ölçümleri | `bash scripts/remote_session.sh` (içinde `scripts/board_day.sh`) | `benchmarks/o1_<tarih>/`; ilk oturum `benchmarks/o1_2026-12-11/` |
| Yerel kalite kapısı | `bash scripts/quality_gate.sh` | pytest, ruff, kabuk sözdizimi, JSON geçerliliği, `kontrol.py`, gizlilik taraması, manifest ↔ ONNX SHA256 |
| Testler | `python -m pytest -q tests` | Tümü geçer; güncel sayı `docs/TESTING.md` |
| Veri hazırlama | `python -m training.prepare_data --config training/configs/dataset_375hz.json [--export-test-set]` | Sabit tohumlar |
| Deney ve seçim | `training.run_experiments --seeds 1,2,3`, `training.robustness`, `training.baselines`, `training.hypotheses`, `training.collect_results` | Seçim kuralı ADR-0006/0007 |
| Paketleme, şiddet başlığı | `training.package_model`, `training.severity select` / `test` | `test` yalnızca bir kez çalışır |
| TIDL derleme | `training/tidl/run_on_host.sh`, `training.tidl.install_artifacts` | edgeai-tidl-tools 11_00_06_00 (x86 Docker) |
| Sağlık katmanı | `training.fit_ood`, `training.validate_monitor`, `training.validate_explain`, `training.validate_baseline` | Test seti kullanılmaz |
| Rapor şekilleri | `python -m training.make_report_figures` | Şekiller yalnızca repodaki kanıt dosyalarından üretilir |

**Veri bütünlüğü.** Ham UAV-FD dosyaları Zenodo kaydı 7648996'dan indirilir ve MD5'leri kayıt meta verisiyle karşılaştırılır. Hazırlanan bölmelerin x+y SHA256 özetleri `dataset_manifest.json` içindedir: train 14.010 pencere (`b4da604961015db9…`), doğrulama 5.828 (`1852b97012096466…`), test 1.022 (`5066c6e4b0a4d4a3…`). `test-seti/` 480 dosyadır ve her dosyanın SHA256'sı `test-seti/etiketler.csv` içindedir. Beklenen model özetleri: v1 ONNX `a286798f8013c775…` (11/11 düğüm hızlandırıcıda), v2 ONNX `3f25a9a156d0f52f…` (14/14 düğüm; x86 derleyici raporu) (`docs/REPRODUCIBILITY.md`).

**Yeniden eğitim için gerekenler.** UAV-FD ham verisi (repoda değil; `~/code/tiny-aero-data/` altında tutulur), PyTorch kurulu bir Python 3.10 ortamı ve TIDL derlemesi için x86-64 Docker sunucusu. Eğitim CPU'da deterministik ayarlarla yapılır; farklı donanım veya iş parçacığı sayısında küçük sayısal farklar oluşabilir.

### 6.3 Sonuç ve gelecek çalışmalar

Tiny-Aero, ICM-20948 IMU penceresinden normal, anormal titreşim ve darbe/şok sınıflarını ayıran, TIDL için derlenmiş küçük bir CNN (TinyMotionNet) ile bunun etrafındaki izleme katmanlarını ve ürün modunu bir araya getirir. Ön kayıtlı test setinde 3 sınıflı macro F1 0,950, yalnızca gerçek pencerelerde 0,925'tir (ARM64 CPU FP32; `benchmarks/final_test_2026-12-10_v2/arm64_cpu_calistir_sonuc.json`). TIDL INT8 emülasyonu aynı sonucu 0,9499 ile verir (`benchmarks/final_test_2026-12-10_v2/x86_tidl_emulasyon_sonuc.json`). Gerçek O1'de resmî betik TIDL etkin olarak `basarili` vermiş ve aynı sonucu (0,9499) 1,47 ms ortalama çıkarımla üretmiştir (`benchmarks/o1_2026-12-11/resmi_calistir/ozet.json`); bu küçük modelde hızlandırıcı CPU'ya göre hız ya da CPU kazancı sağlamamış, yoklamalı sensör okuması 15 dakikada pencerelerin %2,4'ünü geçersiz kılmıştır. Test başlığı tek bir görülmemiş motora dayanır ve bir-motor-dışarıda aralığının (gerçek veri F1 ortancası 0,56–0,74) üstündedir; beklenen genelleme daha düşüktür (ADR-0020). Başka bir drone'da sıfır atış dış doğrulama, sensör zinciri eşlendiğinde de başarısız oldu (ADR-0018, ADR-0019); sistem şu haliyle eğitildiği platforma özgüdür.

Öncelik sırasıyla gelecek çalışmalar:

1. **Kart üstü sensör okumasının düzeltilmesi ve fiziksel doğrulama.** ICM-20948 donanım FIFO'su ile okuma ve 15 dakikalık testin kartta yinelenmesi; titreşim altında DLPF 23,9 Hz ile atlatma + yazılım FIR süzgecinin karşılaştırılması; gerekirse kart kayıtlarıyla başlık uyarlaması (ADR-0012; uyarlanmış model yalnızca demoda kullanılır).
2. **Genelleme.** ADR-0020'nin tohum 2 ve 3 koşuları; yeni platformda az etiketli veriyle uyarlama; kanıt biriktiren alarm kuralları (EWMA/CUSUM) için daha uzun sağlam akış verisi.
3. **Gerçek arıza kayıtları.** Yarı sentetik darbe yerine gerçek darbe ve kademeli bozulma kayıtları; şiddet başlığı için her hasar düzeyinde birden çok uçuş.
4. **Yerel (native) çalışma zamanı.** Python yoklama döngüsü yerine FIFO/kesme tabanlı okuma ve C/C++ çalışma zamanı ile zamanlama belirsizliğinin azaltılması.
5. **Çoklu sensör füzyonu.** Barometre, pusula ve motor telemetrisi; ancak etiketli veri ve kart doğrulaması olduğunda.

### 6.4 Kaynakça

1. A. Baldini, L. D'Alleva, R. Felicetti, F. Ferracuti, A. Freddi, A. Monteriù, "UAV-FD: a dataset for actuator fault detection in multirotor drones", *2023 International Conference on Unmanned Aircraft Systems (ICUAS)*, doi:10.1109/ICUAS57906.2023.10156060. Veri: Zenodo, doi:[10.5281/zenodo.7648996](https://doi.org/10.5281/zenodo.7648996), CC BY 4.0.
2. TDK InvenSense, *ICM-20948 World's Lowest Power 9-Axis MEMS MotionTracking Device*, veri sayfası DS-000189.
3. Texas Instruments, *edgeai-tidl-tools*, sürüm 11_00_06_00, https://github.com/TexasInstruments/edgeai-tidl-tools.
4. MAVLink Development Team, *MAVLink Developer Guide / Common Message Set (MAVLink v2)*, https://mavlink.io.
5. ONNX Runtime Developers, *ONNX Runtime*, https://onnxruntime.ai (TIDLExecutionProvider için TI'ın `onnxruntime_tidl` dağıtımı).
6. Ismail, Elshaar, Abdallah, Quan, "Motion Trajectories Dataset for Commercial Drones with Defective Propellers" (DronePropA), *Data in Brief* 60 (2025) 111589. Veri: Mendeley Data, doi:[10.17632/ftdyxrr3c5.1](https://doi.org/10.17632/ftdyxrr3c5.1), CC BY 4.0. Yalnızca sıfır atış dış doğrulamada kullanıldı (ADR-0018); repoda kopyası yoktur.
