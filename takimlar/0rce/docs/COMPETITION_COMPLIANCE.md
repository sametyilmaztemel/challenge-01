# Yarışma uyumluluk matrisi

Son güncelleme: 2026-12-09. Kaynaklar: şartname (PDF metni, md. 1–9), docs.t3gemstone.org yarışma sayfaları
(`task`, `evaluation`, `participation`, `ethics`, `test-set-formats`, `remote-access`, `getting-started`),
forum Edge AI kategorisi (/t/984, /t/991; SSS gönderisi 2026-12-09 itibarıyla yok), `olcum/kontrol.py`,
`olcum/calistir.py`.

Durum anahtarı: **KARŞILANDI** (kanıtı bu repoda, komutla doğrulanabilir) · **KISMEN** (yazılım tarafı hazır,
eksik adım var) · **BLOCKED** (gerçek T3 Gemstone O1 erişimi olmadan doğrulanamaz; `docs/BLOCKERS.md` B1) ·
**AÇIK** (yapılacak iş, engel yok).

Komutlar aksi belirtilmedikçe repo kök dizininden çalıştırılır. `PY` geliştirme sanal ortamının Python'udur
(Python 3.10 + numpy, torch, scikit-learn, scipy).

## 1. Donanım ve çıkarım ortamı

| No | Kaynak | Hüküm | Teknik karşılığı | İlgili dosya | Kabul testi | Durum | Engel |
|---|---|---|---|---|---|---|---|
| 1 | Şartname md. 1, md. 4 "Değerlendirme Ortamı" | Çözüm T3 Gemstone O1 (T3-GEM-O1) üzerinde çalışır | Runtime Python 3.10 + numpy + sistemdeki TI onnxruntime (ADR-0001) | `src/tiny_aero/`, `docs/adr/0001-runtime-python-numpy-ort.md` | Kartta: `sudo python3 olcum/calistir.py --takim 0rce` → `basarili` | BLOCKED | B1: kart / uzaktan erişim yok |
| 2 | Şartname md. 1, md. 4 "Proje Kapsamı" | En az bir çevre birimi veya kart üstü sensörden veri alınır | Kart üstü ICM-20948 (SPI, `/dev/spidev0.3`), saf Python spidev sürücüsü | `src/tiny_aero/sensors/icm20948_spi.py`, `docs/SENSOR_INTEGRATION.md` | Kartta: `cd takimlar/0rce && sudo PYTHONPATH=src python3 -m tiny_aero live --backend tidl --seconds 30`; masaüstünde sahte yazmaç haritasıyla: `PY -m pytest takimlar/0rce/tests/test_sensors.py -q` (2026-12-09: 51 passed) | BLOCKED | B3 (sürücü ve örnekleme hızı eşlemesi hazır, bkz. No 34) |
| 3 | Şartname md. 4 | Çıkarımın tamamı yalnızca O1 üzerinde yapılır | ONNX Runtime oturumu yerel süreçte açılır; TIDL EP + CPU EP | `src/tiny_aero/inference.py` | Kartta `sonuc_meta.json` → `backend.active` ve `session_providers` incelenir | BLOCKED | B1, B2 |
| 4 | Şartname md. 1, md. 4 | Çıkarımda harici hızlandırıcı, uzak sunucu, bulut kullanılamaz | `src/` içinde ağ kitaplığı yok; `calistir.py` `degerlendir.sh`'ı `unshare --net` ile ağsız çalıştırır | `src/tiny_aero/`, `degerlendir.sh` | `grep -rnE "import (socket\|urllib\|requests\|http)\|from (urllib\|http\|requests)" takimlar/0rce/src/` → eşleşme yok (2026-12-09: çıkış kodu 1, eşleşme yok) | KARŞILANDI (kod) / kartta BLOCKED | B1 |
| 5 | Şartname md. 4, md. 6 | Kurulumdan sonra internetsiz çalışır | `requirements.txt` ve `apt.txt` boş (yalnızca yorum); model ve TIDL artefaktları repoda (`model/`); `kurulum.sh` yok | `requirements.txt`, `apt.txt`, `model/` | Kartta `--internet-acik` vermeden: `sudo python3 olcum/calistir.py --takim 0rce` | KARŞILANDI (repo) / kartta BLOCKED | B1 (kartta internetsiz çalıştırma) |
| 6 | Şartname md. 4 "Referans Ortam" | Referans: Minimal v2026.1 (Ubuntu 22.04) + `t3-gem-o1-edgeai` 11.0 | Kod Python 3.10 / numpy 1.21 uyumlu; ARM64 `ubuntu:22.04` konteynerinde deneme | `scripts/arm64/`, `docs/INFRASTRUCTURE.md` | Kartta `source /opt/t3-edgeai-env && python3 -c "import onnxruntime as o; print(o.get_available_providers())"` → `TIDLExecutionProvider` içerir | BLOCKED | B1, B4 (numpy varlığı doğrulanmadı) |
| 7 | Forum /t/984 | Derleme: edgeai-tidl-tools `11_00_06_00` ve `advanced_options:c7x_firmware_version=11_00_00_00` önerilir | Derleme konteyneri `11_00_06_00` kullanır; `advanced_options:c7x_firmware_version=11_00_00_00` verilir (`model/manifest.json` → `extra.tidl.options`) | `training/tidl/Dockerfile`, `training/tidl/compile_tidl.py` | `grep -n "TIDL_REL\|c7x_firmware_version" takimlar/0rce/training/tidl/*` → `11_00_06_00` ve seçenek görünür (2026-12-09: görünür) | KARŞILANDI | — |
| 8 | Şartname md. 4 "Eğitim ve Model Seçimi" | Hızlandırıcıda çalışan kısım ve CPU'da kalan katmanlar belirtilir | `compile_tidl.py` alt-graf sayısı, devredilen/CPU'da kalan düğümleri `compile_report.json`'a yazar; özet `model/manifest.json` → `extra.tidl`; README "Hızlandırıcıda / CPU'da çalışan kısım" tablosu | `training/tidl/compile_tidl.py`, `docs/adr/0003-tidl-friendly-architecture.md`, `docs/adr/0005-backend-policy.md` | Derleyici raporu: 1 alt-graf, 14/14 düğüm C7x'te (x86; v2, şiddet başlığı ve `embedding` çıkışı dahil); kartta `sonuc.json` → `ek_metrikler.tidl_aktif == 1` | KARŞILANDI (derleyici raporu: 1 alt-graf, 14/14 düğüm) / BLOCKED (kart) | B2 |
| 9 | Şartname md. 4 | Çıkarım kodu gerçek zamanlı, gerçek çevre koşullarında çalıştırılabilir | `live` komutu: sensör → pencere → doğrulayıcı → model → olay durum makinesi → JSONL | `src/tiny_aero/runtime.py`, `src/tiny_aero/cli.py` | Kartta 30 sn canlı çalıştırma; `summary` satırında `e2e_p95_ms` < pencere adımı süresi | BLOCKED | B3 |

## 2. Repo, lisans ve dokümantasyon

| No | Kaynak | Hüküm | Teknik karşılığı | İlgili dosya | Kabul testi | Durum | Engel |
|---|---|---|---|---|---|---|---|
| 10 | Şartname md. 3, md. 4 "Referans GitHub Reposu" | `github.com/t3gemstone/challenge-01` fork edilerek çalışılır | Fork oluşturuldu; `upstream` uzak deposu resmî repo | — | `gh repo view --json parent -q .parent.nameWithOwner` → `t3gemstone/challenge-01` | KARŞILANDI | — |
| 11 | README (kök) "Katılım" adım 2; `kontrol.py` `degisen_takimlar` | Takımlar yalnızca kendi klasöründe değişiklik yapar | Tüm değişiklikler `takimlar/0rce/` altında | — | `git diff --name-only main...HEAD \| grep -v '^takimlar/0rce/'` → boş (2026-12-09: boş) | KARŞILANDI | — |
| 12 | Şartname md. 3 | Tüm çalışmalar (kod, veri, doküman) açık kaynak, herkese açık | Fork teslimden önce public olmalı | — | `gh repo view --json visibility -q .visibility` → `PUBLIC` | AÇIK | Takım Kaptanı kararı |
| 13 | Şartname md. 3; `kontrol.py` `lisansi_denetle` (satır 163–172) | Lisans referans repodaki MIT; yalnızca Copyright satırı değişebilir | `LICENSE` gövdesi şablonla aynı | `LICENSE` | `python3 olcum/kontrol.py --takim 0rce` → LICENSE için HATA yok, `[takım adı]` uyarısı yok (2026-12-09: yok) | KARŞILANDI | — (Copyright satırı takım adı 0rce ile dolduruldu) |
| 14 | Şartname md. 3, md. 4 | Üçüncü taraf model, veri seti, kütüphane lisansları **README'de** belirtilir | Ayrıntılı liste `docs/THIRD_PARTY_NOTICES.md` | `docs/THIRD_PARTY_NOTICES.md`, `README.md` | README "Takım ve lisans" → "Üçüncü taraf..." satırı doldurulmuş ve THIRD_PARTY_NOTICES'a bağlanmış | KARŞILANDI | — |
| 15 | `kontrol.py` `modeli_denetle` (satır 201–233); şartname md. 5 "Teslim Edilecekler" | `model/` altında model dosyası ya da HF/Kaggle `indir.txt` bulunur | FP32 ONNX + `manifest.json` + TIDL artefaktları doğrudan `model/` altında (`tmn-w-375hz-dcyf-sev-v2`; sınıflandırma yolu `tmn-w-375hz-dcyf-v1` ile bit düzeyinde aynı) | `model/`, `training/package_model.py` | `python3 olcum/kontrol.py --takim 0rce` → `model` HATA'sı yok | KARŞILANDI | — (2026-12-10: `kontrol.py` → `0rce: uygun`) |
| 16 | Şartname md. 4 | Repo dışı model yalnızca HuggingFace veya Kaggle'da barındırılabilir | Repo dışı barındırma planlanmıyor; gerekirse `model/indir.txt` (https + SHA256) | `model/indir.txt.ornek` | `kontrol.py` → `indir.txt` hatası yok | KARŞILANDI | — (repo dışı barındırma yok) |
| 17 | Şartname md. 3 | Dokümantasyon Türkçe | ADR, BLOCKERS, docs/*.md Türkçe; kod yorumları İngilizce (dokümantasyon değil) | `docs/`, `README.md` | README şablon başlıkları Türkçe doldurulmuş | KARŞILANDI | — |
| 18 | Şablon README; şartname md. 5 | Kurulum ve çalıştırma adımları, metrik ve gerekçesi, sonuçlar README'de | README başlıkları | `README.md` | `python3 olcum/kontrol.py --takim 0rce` → README yer tutucu uyarısı yok (2026-12-09: yok) | KARŞILANDI | — |
| 19 | Şartname md. 4 "Eğitim ve Model Seçimi" | Veri setinin niteliği (kaynak, boyut, içerik, etiketleme) belirtilir | Veri kartı | `docs/DATASET_CARD.md` | README "Eğitim verisi" satırı veri kartına bağlı; pencere sayıları README'de | KARŞILANDI | — |
| 20 | Şartname md. 4 | Hazır model kullanıldıysa kaynak ve lisans | Hazır model yok; TinyMotionNet sıfırdan eğitildi | `training/tinymotionnet.py` | README "Hazır model kullanıldıysa: Kullanılmadı" | KARŞILANDI | — |
| 21 | `kontrol.py` `bagimliliklari_denetle` | `requirements.txt` `==`, `apt.txt` `=sürüm` ile sabitlenir | Her iki dosya boş | `requirements.txt`, `apt.txt` | `kontrol.py` → bağımlılık hatası yok | KARŞILANDI | — |
| 22 | `kontrol.py` `dosyalari_tara` (BUYUK_DOSYA 50 MB) | 50 MB üstü dosya uyarısı, GitHub 100 MB sınırı | Model ONNX'te 24.254 parametre (v2); ONNX 98 KB, TIDL artefaktları 1,5 MB | — | `find takimlar/0rce -size +50M` → boş | KARŞILANDI | — |
| 23 | README (kök) "Katılım" adım 3; BLOCKERS B8 | Fork'ta GitHub Actions (`takim-kontrolu.yml`) etkin | Actions sekmesinden bir kez etkinleştirme | — | Fork'ta son push için "Takım klasörü kontrolü" iş akışı yeşil | AÇIK | Takım Kaptanı |
| 24 | BLOCKERS B7 | Jüri fork'un varsayılan dalını klonlar | Geliştirme `tiny-aero/dev`; teslimden önce `main`'e birleştirilir | — | `git ls-remote origin main` commit'i = teslim commit'i | AÇIK | — |

## 3. Test verisi, metrik ve değerlendirme betiği

| No | Kaynak | Hüküm | Teknik karşılığı | İlgili dosya | Kabul testi | Durum | Engel |
|---|---|---|---|---|---|---|---|
| 25 | Şartname md. 5; `calistir.py` `ZORUNLU_DOSYALAR` (satır 33) | Test verisi repoda `test-seti/` altında | 480 pencere CSV + `etiketler.csv` + `siniflar.txt` + `kaynak_bilgisi.json` (ADR-0002) | `test-seti/` | `git ls-files takimlar/0rce/test-seti \| wc -l` ≥ 483 (2026-12-09: 484) | KARŞILANDI | — |
| 26 | `test-set-formats` "Ortak kurallar"; `kontrol.py` `TEST_SETI_SINIRI` (satır 47) | En fazla 500 örnek önerilir | 480 örnek (160/sınıf) | `test-seti/ornekler/` | `ls takimlar/0rce/test-seti/ornekler \| wc -l` → 480 | KARŞILANDI | — |
| 27 | `test-set-formats`; `kontrol.py` `TEST_DOSYA_ADI` (satır 30) | Dosya adlarında yalnızca küçük harf, rakam, `-`, `_`; UTF-8; ondalık ayırıcı nokta; `siniflar.txt` 0'dan başlayan sıra | `ornek_0001.csv` … ; `siniflar.txt`: normal, abnormal_vibration, impact_or_shock | `test-seti/` | `kontrol.py` → `test-seti` uyarısı yok (2026-12-09: yok) | KARŞILANDI | — |
| 28 | `test-set-formats` "Diğer" | Biçim README'de açıklanır | ADR-0002 | `docs/adr/0002-test-set-format.md`, `test-seti/README.md` | README "Test verisi" satırı ve `test-seti/README.md` biçimi anlatır | KARŞILANDI | — |
| 29 | Şartname md. 5; kök README "Eğitimde kullanılan veri buraya konmaz" | Eğitim/test ayrımı; test verisi avantaj yaratmaz | Uçuş bazlı ayrım, eğitimden önce sabitlenmiş (`_comment`, `_revision_1`); test uçuşları NO_FAULT5/6 + FAULT_M4_*; `train.py` test bölmesini yüklemez; seçim yalnızca doğrulamada | `training/configs/dataset.json`, `training/prepare_data.py`, `training/train.py`, `docs/DATASET_CARD.md` | `PY` ile `etiketler.csv` `grup` sütunu ∩ train/val uçuşları = ∅ (2026-12-09: ∅); 480/480 SHA256 eşleşti | KARŞILANDI | — |
| 30 | Şartname md. 5 | Test seti, seçilen modelin örnekleme hızıyla aynı ön işlemden geçmeli | Repodaki test seti **375 Hz** (480/480 satır); seçilen model 375 Hz | `test-seti/etiketler.csv` (`ornekleme_hz`), `model/manifest.json` | `manifest.json.sample_rate_hz` == `etiketler.csv` `ornekleme_hz` | KARŞILANDI | 2026-12-09: `sample_rate_hz` 375.0 == `ornekleme_hz` 375 |
| 31 | Şartname md. 5 | Metrik ve neden uygun olduğu bildirilir | Birincil: `macro_f1` (3 dengeli sınıf, hiçbir sınıfın göz ardı edilmemesi); ek: balanced accuracy, anomali precision/recall, FPR/FNR, gecikme | `src/tiny_aero/evaluate.py`, `src/tiny_aero/metrics.py` | README "Başarım metriği ve gerekçesi" dolu | KARŞILANDI | — |
| 32 | `olcum/README.md` "degerlendir.sh"; `calistir.py` `sonucu_dogrula` (satır 257–282) | `sonuc.json`: `metrik_adi` (metin), `metrik_degeri` (sayı) zorunlu; `fps`, `gecikme_ort_ms`, `gecikme_p95_ms`, `ornek_sayisi` sayı; `ek_metrikler` ad→sayı | `evaluate.py` tüm alanları sayı olarak yazar | `src/tiny_aero/evaluate.py`, `degerlendir.sh` | `PY -m pytest takimlar/0rce/tests/test_core.py -q -k evaluate_end_to_end`; üretilen dosya için `cd olcum && python3 -c "import calistir,pathlib,sys; print(calistir.sonucu_dogrula(pathlib.Path(sys.argv[1])))" <cikti>/sonuc.json` | KARŞILANDI | — (2026-12-09: final model çıktısı `benchmarks/final_test_2026-12-09/arm64_cpu_calistir_sonuc.json` resmî `calistir.py` ile `basarili`) |
| 33 | `calistir.py` `--zaman-asimi` 1800 sn, `--kurulum-zaman-asimi` 3600 sn (satır 532–535) | `degerlendir.sh` 1800 sn, her kurulum adımı 3600 sn içinde biter | 480 pencere, batch 1; kurulumda indirme yok | `degerlendir.sh` | Kartta `sonuclar/<tarih-saat>/ozet.csv` → `calistirma_sn` < 1800, `kurulum_sn` < 3600 | BLOCKED | B1 (ARM64 konteyner süreleri O1 için kanıt değildir) |
| 34 | Şartname md. 4 (gerçek zamanlı); ADR-0003 | Canlı sensör verisi modelin eğitildiği örnekleme hızı ve filtreyle gelmeli | Sürücü varsayılanı bölücü 2 → 375 Hz, ACCEL_DLPFCFG 4 (23,9 Hz), GYRO_DLPFCFG 3 (51,2 Hz); `cmd_live` bölücüyü `manifest.sample_rate_hz` değerinden türetir ve %1'den büyük farkta uyarı basar | `src/tiny_aero/sensors/icm20948_spi.py`, `src/tiny_aero/cli.py` | `live` başlangıç satırı `@ 375.0 Hz` göstermeli ve `manifest.sample_rate_hz` ile eşleşmeli; masaüstünde `tests/test_sensors.py` | KARŞILANDI (kod) / kartta BLOCKED | B3; filtre türü farkı riski: `docs/LIMITATIONS.md` md. 8 |
| 35 | `kontrol.py` (tüm denetimler); şartname md. 4 adım 6 | `kontrol.py` hatasız geçer | — | Takım klasörü | `python3 olcum/kontrol.py --takim 0rce; echo $?` → 0 | KARŞILANDI | — (2026-12-09: `0rce: uygun`, çıkış kodu 0) |
| 36 | Şartname md. 4 adım 7–8; `olcum/README.md` | `calistir.py` `basarili` döner | — | Takım klasörü | `sudo python3 olcum/calistir.py --takim 0rce` → `basarili` | BLOCKED | B1 |

## 4. Etik, gizlilik, güvenlik

| No | Kaynak | Hüküm | Teknik karşılığı | İlgili dosya | Kabul testi | Durum | Engel |
|---|---|---|---|---|---|---|---|
| 37 | Şartname md. 8; şablon README yorumu | Repoda kişisel veri, ad-soyad, kişiyi tanımlayabilecek bilgi yok | UAV-FD yalnızca İHA telemetrisi; takım üyeleri README'de yalnızca GitHub kullanıcı adıyla anılır | Tüm takım klasörü | `git grep -nIiE "<ad>\|<soyad>\|/ho[m]e/\|/U[s]ers/" -- takimlar/0rce` → yalnızca `training/collect_results.py` içindeki maskeleme deseni (2026-12-09: kişi adı ve ev dizini yolu bulunmadı) | KARŞILANDI | — (2026-12-09: `scripts/arm64/` jenerik `arm64-host` kullanıyor). Not: git commit yazar meta verisi geliştiricinin GitHub hesabına bağlı kimliktir (noreply e-posta); kural dosya içeriğine yöneliktir ve dosyalarda kişi adı yoktur |
| 38 | Şartname md. 8; `kontrol.py` `GIZLI_BILGILER` (satır 35–42) | Parola, API anahtarı, erişim belirteci yok | ssh hedefleri ortam değişkeniyle verilir (`TIDL_HOST`, `ARM64_HOST`) | `training/tidl/run_on_host.sh`, `scripts/arm64/` | `kontrol.py` → "gizli bilgi" HATA'sı yok (2026-12-09: yok) | KARŞILANDI | — |
| 39 | Şartname md. 4 "Uzaktan Erişim" | Uzaktan erişim bağlantı bilgileri repoya eklenemez; kartın imajı/overlay'i değiştirilemez | Uzak kart bilgisi repoda tutulmaz; uzak kartta yalnızca `calistir.py` ve `live` | `docs/INFRASTRUCTURE.md` | Elle inceleme | KARŞILANDI (politika) | Erişim henüz yok (B1) |
| 40 | Şartname md. 8 | Veri setleri hukuka uygun, lisansa uygun | UAV-FD CC BY 4.0; atıf ve yapılan değişiklikler belirtildi | `docs/DATASET_CARD.md`, `docs/THIRD_PARTY_NOTICES.md` | Elle inceleme | KARŞILANDI | — |
| 41 | Şartname md. 8 | Zararlı kod yok; donanım güvenliği | Sürücü yalnızca IMU yazmaçlarına yazar; manyetometreye dokunmaz | `src/tiny_aero/sensors/icm20948_spi.py` | Kod incelemesi | KARŞILANDI | — |

## 5. Teslim ve katılım (takım/kaptan eylemi)

| No | Kaynak | Hüküm | Teknik karşılığı | İlgili dosya | Kabul testi | Durum | Engel |
|---|---|---|---|---|---|---|---|
| 42 | Şartname md. 5 "Demo videosu" | 30–90 sn, kesintisiz, kurgusuz, gerçek O1 üzerinde gerçek zamanlı canlı çalışma; kart ve düzenek görünür; YouTube (liste dışı/herkese açık) | Uzaktan erişim kartında canlı IMU + TIDL; uyarım: kart üstü IMU öz-testi (birincil) ya da etiketli yazılım enjeksiyonu (yedek); ana sinyal öğren-izle ([ADR-0013](adr/0013-remote-board-demo.md)) | `docs/DEMO_GUIDE.md`, `scripts/demo_remote.sh`, `scripts/stimulus.sh` | Video süresi 30–90 sn, tek çekim; bağlantı README "Demo videosu" ve formda | BLOCKED (uzaktan erişim oturumu) | Forum /t/1049, resmî geliştirici cevabı (2026-12-10), aynen: "Uzaktan erişimle demo videosu çekmeye ilişkin herhangi bir kısıt bulunmamaktadır." Uzaktan Erişim/Katılım sayfaları hâlâ "kendi düzenek" diyor ve cevap henüz SSS'de değil; 2026-12-11 ek soru gönderildi. Takım kararı: demo uzaktan kartta çekilir, video açıklaması ve ekranda bu açıkça yazılır (BLOCKERS B9) |
| 43 | Şartname md. 5 | Video, test verisinin başarımda avantaj yaratmadığını göstermeli | Canlı veri test setinde olmayan kayıttır; video sırasında `live` ile yeni veri | — | Videoda canlı kaynak etiketi görünür | BLOCKED | No 42 |
| 44 | Şartname md. 2, md. 5 | Teslim başvuru formuyla tek adımda, 20 Aralık 2026 23.59 TSİ | Fork bağlantısı + video bağlantısı | — | Form onayı | AÇIK | Takım Kaptanı |
| 45 | Şartname md. 3 | Tüm katılımcılar T3 Gemstone Forum üyesi; profil bağlantısı formda | — | — | — | AÇIK | Her üye |
| 46 | Şartname md. 3 | Bir kişi yalnızca tek takımda; 2–5 kişi ya da bireysel; Takım Kaptanı belirlenir | — | — | Beyan | AÇIK | Takım |
| 47 | Şartname md. 3 | 18 yaş altı için Veli Onay Formu; lise takımı için danışman | — | — | README "Danışman" alanı | AÇIK | Takım |
| 48 | Şartname md. 3 | Yapay zekâ araçları kullanılabilir | README "Kullanılan yapay zekâ araçları" doldurulur | `README.md` | README alanı dolu | KARŞILANDI | — |

## 6. Özet: teslimden önce kapanması gerekenler

Açık kalanlar:

1. Kart erişimi (B1) sonrası `calistir.py`, canlı IMU, süre ölçümü, demo videosu → No 1–3, 6, 9, 33, 36, 42, 43.
2. Kaptan eylemleri: public fork, Actions, `main` birleştirme, form, forum → No 12, 23, 24, 44–47.
