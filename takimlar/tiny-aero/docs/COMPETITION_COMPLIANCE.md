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
| 1 | Şartname md. 1, md. 4 "Değerlendirme Ortamı" | Çözüm T3 Gemstone O1 (T3-GEM-O1) üzerinde çalışır | Runtime Python 3.10 + numpy + sistemdeki TI onnxruntime (ADR-0001) | `src/tiny_aero/`, `docs/adr/0001-runtime-python-numpy-ort.md` | Kartta: `sudo python3 olcum/calistir.py --takim tiny-aero` → `basarili` | BLOCKED | B1: kart / uzaktan erişim yok |
| 2 | Şartname md. 1, md. 4 "Proje Kapsamı" | En az bir çevre birimi veya kart üstü sensörden veri alınır | Kart üstü ICM-20948 (SPI, `/dev/spidev0.3`), saf Python spidev sürücüsü | `src/tiny_aero/sensors/icm20948_spi.py`, `docs/SENSOR_INTEGRATION.md` | Kartta: `cd takimlar/tiny-aero && sudo PYTHONPATH=src python3 -m tiny_aero live --backend tidl --seconds 30`; masaüstünde sahte yazmaç haritasıyla: `PY -m pytest takimlar/tiny-aero/tests/test_sensors.py -q` (2026-12-09: 50 passed) | BLOCKED | B3; ayrıca canlı akış örnekleme hızı modelle eşleşmiyor (bkz. No 34) |
| 3 | Şartname md. 4 | Çıkarımın tamamı yalnızca O1 üzerinde yapılır | ONNX Runtime oturumu yerel süreçte açılır; TIDL EP + CPU EP | `src/tiny_aero/inference.py` | Kartta `sonuc_meta.json` → `backend.active` ve `session_providers` incelenir | BLOCKED | B1, B2 |
| 4 | Şartname md. 1, md. 4 | Çıkarımda harici hızlandırıcı, uzak sunucu, bulut kullanılamaz | `src/` içinde ağ kitaplığı yok; `calistir.py` `degerlendir.sh`'ı `unshare --net` ile ağsız çalıştırır | `src/tiny_aero/`, `degerlendir.sh` | `grep -rnE "import (socket\|urllib\|requests\|http)\|from (urllib\|http\|requests)" takimlar/tiny-aero/src/` → eşleşme yok (2026-12-09: çıkış kodu 1, eşleşme yok) | KARŞILANDI (kod) / kartta BLOCKED | B1 |
| 5 | Şartname md. 4, md. 6 | Kurulumdan sonra internetsiz çalışır | `requirements.txt` ve `apt.txt` boş (yalnızca yorum); model dosyaları repoda tutulacak; `kurulum.sh` yok | `requirements.txt`, `apt.txt`, `model/` | Kartta `--internet-acik` vermeden: `sudo python3 olcum/calistir.py --takim tiny-aero` | KISMEN | `model/` henüz boş (No 15); kart B1 |
| 6 | Şartname md. 4 "Referans Ortam" | Referans: Minimal v2026.1 (Ubuntu 22.04) + `t3-gem-o1-edgeai` 11.0 | Kod Python 3.10 / numpy 1.21 uyumlu; ARM64 `ubuntu:22.04` konteynerinde deneme | `scripts/arm64/`, `docs/INFRASTRUCTURE.md` | Kartta `source /opt/t3-edgeai-env && python3 -c "import onnxruntime as o; print(o.get_available_providers())"` → `TIDLExecutionProvider` içerir | BLOCKED | B1, B4 (numpy varlığı doğrulanmadı) |
| 7 | Forum /t/984 | Derleme: edgeai-tidl-tools `11_00_06_00` ve `advanced_options:c7x_firmware_version=11_00_00_00` önerilir | Derleme konteyneri şu an `11_00_08_00` kullanıyor; `c7x_firmware_version` seçeneği verilmiyor | `training/tidl/Dockerfile`, `training/tidl/compile_tidl.py` | `grep -n "TIDL_REL\|c7x_firmware_version" takimlar/tiny-aero/training/tidl/*` → `11_00_06_00` ve seçenek görünmeli | AÇIK | Yok (değişiklik gerekli) |
| 8 | Şartname md. 4 "Eğitim ve Model Seçimi" | Hızlandırıcıda çalışan kısım ve CPU'da kalan katmanlar belirtilir | `compile_tidl.py` alt-graf sayısı, devredilen/CPU'da kalan düğümleri `compile_report.json`'a yazar; çalışma zamanında `ek_metrikler.tidl_aktif` | `training/tidl/compile_tidl.py`, `docs/adr/0003-tidl-friendly-architecture.md`, `docs/adr/0005-backend-policy.md` | Eğitilmiş model için `compile_report.json` üretilip README "Model" başlığına tablo olarak işlenir; kartta `sonuc.json` → `ek_metrikler.tidl_aktif == 1` | AÇIK (derleme) / BLOCKED (kart) | ADR-0003 deneyi sürüyor; B2 |
| 9 | Şartname md. 4 | Çıkarım kodu gerçek zamanlı, gerçek çevre koşullarında çalıştırılabilir | `live` komutu: sensör → pencere → doğrulayıcı → model → olay durum makinesi → JSONL | `src/tiny_aero/runtime.py`, `src/tiny_aero/cli.py` | Kartta 30 sn canlı çalıştırma; `summary` satırında `e2e_p95_ms` < pencere adımı süresi | BLOCKED | B3 + No 34 |

## 2. Repo, lisans ve dokümantasyon

| No | Kaynak | Hüküm | Teknik karşılığı | İlgili dosya | Kabul testi | Durum | Engel |
|---|---|---|---|---|---|---|---|
| 10 | Şartname md. 3, md. 4 "Referans GitHub Reposu" | `github.com/t3gemstone/challenge-01` fork edilerek çalışılır | Fork oluşturuldu; `upstream` uzak deposu resmî repo | — | `gh repo view --json parent -q .parent.nameWithOwner` → `t3gemstone/challenge-01` | KARŞILANDI | — |
| 11 | README (kök) "Katılım" adım 2; `kontrol.py` `degisen_takimlar` | Takımlar yalnızca kendi klasöründe değişiklik yapar | Tüm değişiklikler `takimlar/tiny-aero/` altında | — | `git diff --name-only main...HEAD \| grep -v '^takimlar/tiny-aero/'` → boş (2026-12-09: boş) | KARŞILANDI | — |
| 12 | Şartname md. 3 | Tüm çalışmalar (kod, veri, doküman) açık kaynak, herkese açık | Fork teslimden önce public olmalı | — | `gh repo view --json visibility -q .visibility` → `PUBLIC` | AÇIK | Takım Kaptanı kararı |
| 13 | Şartname md. 3; `kontrol.py` `lisansi_denetle` (satır 163–172) | Lisans referans repodaki MIT; yalnızca Copyright satırı değişebilir | `LICENSE` gövdesi şablonla aynı | `LICENSE` | `python3 olcum/kontrol.py --takim tiny-aero` → LICENSE için HATA yok, `[takım adı]` uyarısı yok | KISMEN | Copyright satırında `[takım adı]` doldurulmamış (kişi adı değil, takım adı yazılmalı) |
| 14 | Şartname md. 3, md. 4 | Üçüncü taraf model, veri seti, kütüphane lisansları **README'de** belirtilir | Ayrıntılı liste `docs/THIRD_PARTY_NOTICES.md` | `docs/THIRD_PARTY_NOTICES.md`, `README.md` | README "Takım ve lisans" → "Üçüncü taraf..." satırı doldurulmuş ve THIRD_PARTY_NOTICES'a bağlanmış | AÇIK | README hâlâ şablon |
| 15 | `kontrol.py` `modeli_denetle` (satır 201–233); şartname md. 5 "Teslim Edilecekler" | `model/` altında model dosyası ya da HF/Kaggle `indir.txt` bulunur | Plan: FP32 ONNX + `manifest.json` + TIDL artefaktları doğrudan `model/` altında (küçük model) | `model/`, `training/package_model.py` | `python3 olcum/kontrol.py --takim tiny-aero` → `model` HATA'sı yok | AÇIK | Eğitilmiş model seçilmedi (2026-12-09 çıktısında tek HATA bu) |
| 16 | Şartname md. 4 | Repo dışı model yalnızca HuggingFace veya Kaggle'da barındırılabilir | Repo dışı barındırma planlanmıyor; gerekirse `model/indir.txt` (https + SHA256) | `model/indir.txt.ornek` | `kontrol.py` → `indir.txt` hatası yok | KARŞILANDI (plan) | — |
| 17 | Şartname md. 3 | Dokümantasyon Türkçe | ADR, BLOCKERS, docs/*.md Türkçe; kod yorumları İngilizce (dokümantasyon değil) | `docs/`, `README.md` | README şablon başlıkları Türkçe doldurulmuş | KISMEN | README şablon |
| 18 | Şablon README; şartname md. 5 | Kurulum ve çalıştırma adımları, metrik ve gerekçesi, sonuçlar README'de | README başlıkları | `README.md` | `python3 olcum/kontrol.py --takim tiny-aero` → README yer tutucu uyarısı yok | AÇIK | 31 README uyarısı (2026-12-09) |
| 19 | Şartname md. 4 "Eğitim ve Model Seçimi" | Veri setinin niteliği (kaynak, boyut, içerik, etiketleme) belirtilir | Veri kartı | `docs/DATASET_CARD.md` | README "Eğitim verisi" satırı veri kartına bağlanır | KISMEN | README bağlantısı |
| 20 | Şartname md. 4 | Hazır model kullanıldıysa kaynak ve lisans | Hazır model yok; TinyMotionNet sıfırdan eğitiliyor | `training/tinymotionnet.py` | README "Hazır model kullanıldıysa: Kullanılmadı" | KARŞILANDI (README'ye yazılacak) | — |
| 21 | `kontrol.py` `bagimliliklari_denetle` | `requirements.txt` `==`, `apt.txt` `=sürüm` ile sabitlenir | Her iki dosya boş | `requirements.txt`, `apt.txt` | `kontrol.py` → bağımlılık hatası yok | KARŞILANDI | — |
| 22 | `kontrol.py` `dosyalari_tara` (BUYUK_DOSYA 50 MB) | 50 MB üstü dosya uyarısı, GitHub 100 MB sınırı | Model ~10K parametre | — | `find takimlar/tiny-aero -size +50M` → boş | KARŞILANDI | — |
| 23 | README (kök) "Katılım" adım 3; BLOCKERS B8 | Fork'ta GitHub Actions (`takim-kontrolu.yml`) etkin | Actions sekmesinden bir kez etkinleştirme | — | Fork'ta son push için "Takım klasörü kontrolü" iş akışı yeşil | AÇIK | Takım Kaptanı |
| 24 | BLOCKERS B7 | Jüri fork'un varsayılan dalını klonlar | Geliştirme `tiny-aero/dev`; teslimden önce `main`'e birleştirilir | — | `git ls-remote origin main` commit'i = teslim commit'i | AÇIK | — |

## 3. Test verisi, metrik ve değerlendirme betiği

| No | Kaynak | Hüküm | Teknik karşılığı | İlgili dosya | Kabul testi | Durum | Engel |
|---|---|---|---|---|---|---|---|
| 25 | Şartname md. 5; `calistir.py` `ZORUNLU_DOSYALAR` (satır 33) | Test verisi repoda `test-seti/` altında | 480 pencere CSV + `etiketler.csv` + `siniflar.txt` + `kaynak_bilgisi.json` (ADR-0002) | `test-seti/` | `git ls-files takimlar/tiny-aero/test-seti \| wc -l` ≥ 483 | KISMEN | 2026-12-09: dosyalar diskte var ama **commit edilmemiş** (`git ls-files` yalnızca `test-seti/README.md`) |
| 26 | `test-set-formats` "Ortak kurallar"; `kontrol.py` `TEST_SETI_SINIRI` (satır 47) | En fazla 500 örnek önerilir | 480 örnek (160/sınıf) | `test-seti/ornekler/` | `ls takimlar/tiny-aero/test-seti/ornekler \| wc -l` → 480 | KARŞILANDI | — |
| 27 | `test-set-formats`; `kontrol.py` `TEST_DOSYA_ADI` (satır 30) | Dosya adlarında yalnızca küçük harf, rakam, `-`, `_`; UTF-8; ondalık ayırıcı nokta; `siniflar.txt` 0'dan başlayan sıra | `ornek_0001.csv` … ; `siniflar.txt`: normal, abnormal_vibration, impact_or_shock | `test-seti/` | `kontrol.py` → `test-seti` uyarısı yok (2026-12-09: yok) | KARŞILANDI | — |
| 28 | `test-set-formats` "Diğer" | Biçim README'de açıklanır | ADR-0002 | `docs/adr/0002-test-set-format.md`, `test-seti/README.md` | README "Test verisi" satırı biçimi anlatır | KISMEN | README ve `test-seti/README.md` hâlâ şablon |
| 29 | Şartname md. 5; kök README "Eğitimde kullanılan veri buraya konmaz" | Eğitim/test ayrımı; test verisi avantaj yaratmaz | Uçuş bazlı ayrım, eğitimden önce sabitlenmiş (`_comment`, `_revision_1`); test uçuşları NO_FAULT5/6 + FAULT_M4_*; `train.py` test bölmesini yüklemez; seçim yalnızca doğrulamada | `training/configs/dataset.json`, `training/prepare_data.py`, `training/train.py`, `docs/DATASET_CARD.md` | `PY` ile `etiketler.csv` `grup` sütunu ∩ train/val uçuşları = ∅ (2026-12-09: ∅); 480/480 SHA256 eşleşti | KARŞILANDI | — |
| 30 | Şartname md. 5 | Test seti, seçilen modelin örnekleme hızıyla aynı ön işlemden geçmeli | Repodaki test seti **100 Hz**; doğrulamada 375 Hz belirgin şekilde daha iyi | `test-seti/etiketler.csv` (`ornekleme_hz`) | `manifest.json.sample_rate_hz` == `etiketler.csv` `ornekleme_hz` | AÇIK | 375 Hz seçilirse `python -m training.prepare_data --config training/configs/dataset_375hz.json --export-test-set` ile aynı tohumlarla yeniden üretilmeli (veri kartı §7) |
| 31 | Şartname md. 5 | Metrik ve neden uygun olduğu bildirilir | Birincil: `macro_f1` (3 dengeli sınıf, hiçbir sınıfın göz ardı edilmemesi); ek: balanced accuracy, anomali precision/recall, FPR/FNR, gecikme | `src/tiny_aero/evaluate.py`, `src/tiny_aero/metrics.py` | README "Başarım metriği ve gerekçesi" dolu | KISMEN | README |
| 32 | `olcum/README.md` "degerlendir.sh"; `calistir.py` `sonucu_dogrula` (satır 257–282) | `sonuc.json`: `metrik_adi` (metin), `metrik_degeri` (sayı) zorunlu; `fps`, `gecikme_ort_ms`, `gecikme_p95_ms`, `ornek_sayisi` sayı; `ek_metrikler` ad→sayı | `evaluate.py` tüm alanları sayı olarak yazar | `src/tiny_aero/evaluate.py`, `degerlendir.sh` | `PY -m pytest takimlar/tiny-aero/tests/test_core.py -q -k evaluate_end_to_end`; üretilen dosya için `cd olcum && python3 -c "import calistir,pathlib,sys; print(calistir.sonucu_dogrula(pathlib.Path(sys.argv[1])))" <cikti>/sonuc.json` | KISMEN | Gerçek modelle `sonucu_dogrula` henüz çalıştırılmadı (model yok) |
| 33 | `calistir.py` `--zaman-asimi` 1800 sn, `--kurulum-zaman-asimi` 3600 sn (satır 532–535) | `degerlendir.sh` 1800 sn, her kurulum adımı 3600 sn içinde biter | 480 pencere, batch 1; kurulumda indirme yok | `degerlendir.sh` | Kartta `sonuclar/<tarih-saat>/ozet.csv` → `calistirma_sn` < 1800, `kurulum_sn` < 3600 | BLOCKED | B1 (ARM64 konteyner süreleri O1 için kanıt değildir) |
| 34 | Şartname md. 4 (gerçek zamanlı); ADR-0003 | Canlı sensör verisi modelin eğitildiği örnekleme hızı ve filtreyle gelmeli | Önerilen yapılandırma `docs/SENSOR_INTEGRATION.md`: bölücü 2 → 375 Hz, ACCEL_DLPFCFG 4, GYRO_DLPFCFG 3 | `src/tiny_aero/sensors/icm20948_spi.py`, `src/tiny_aero/cli.py` | `live` başlangıç satırı `@ 375.0 Hz` göstermeli ve `manifest.sample_rate_hz` ile eşleşmeli | AÇIK | `Icm20948Config` varsayılanı `sample_rate_div=10` (102,27 Hz), `accel_dlpf=3`; `cmd_live` yapılandırmayı manifestten almıyor |
| 35 | `kontrol.py` (tüm denetimler); şartname md. 4 adım 6 | `kontrol.py` hatasız geçer | — | Takım klasörü | `python3 olcum/kontrol.py --takim tiny-aero; echo $?` → 0 | AÇIK | 2026-12-09: 1 HATA (`model`), 32 uyarı (README/LICENSE) |
| 36 | Şartname md. 4 adım 7–8; `olcum/README.md` | `calistir.py` `basarili` döner | — | Takım klasörü | `sudo python3 olcum/calistir.py --takim tiny-aero` → `basarili` | BLOCKED | B1 |

## 4. Etik, gizlilik, güvenlik

| No | Kaynak | Hüküm | Teknik karşılığı | İlgili dosya | Kabul testi | Durum | Engel |
|---|---|---|---|---|---|---|---|
| 37 | Şartname md. 8; şablon README yorumu | Repoda kişisel veri, ad-soyad, kişiyi tanımlayabilecek bilgi yok | UAV-FD yalnızca İHA telemetrisi; takım üyeleri README'de yalnızca GitHub kullanıcı adıyla anılır | Tüm takım klasörü | `grep -rIniE "<ad>\|<soyad>\|/home/\|/Users/" takimlar/tiny-aero` → boş (2026-12-09: kişi adı ve ev dizini yolu bulunmadı) | KISMEN | `scripts/arm64/README.md` ve `scripts/arm64/run_arm64_validation.sh` içinde bir sunucu takma adı (ssh alias) geçiyor; jenerik ada çevrilmeli |
| 38 | Şartname md. 8; `kontrol.py` `GIZLI_BILGILER` (satır 35–42) | Parola, API anahtarı, erişim belirteci yok | ssh hedefleri ortam değişkeniyle verilir (`TIDL_HOST`, `ARM64_HOST`) | `training/tidl/run_on_host.sh`, `scripts/arm64/` | `kontrol.py` → "gizli bilgi" HATA'sı yok (2026-12-09: yok) | KARŞILANDI | — |
| 39 | Şartname md. 4 "Uzaktan Erişim" | Uzaktan erişim bağlantı bilgileri repoya eklenemez; kartın imajı/overlay'i değiştirilemez | Uzak kart bilgisi repoda tutulmaz; uzak kartta yalnızca `calistir.py` ve `live` | `docs/INFRASTRUCTURE.md` | Elle inceleme | KARŞILANDI (politika) | Erişim henüz yok (B1) |
| 40 | Şartname md. 8 | Veri setleri hukuka uygun, lisansa uygun | UAV-FD CC BY 4.0; atıf ve yapılan değişiklikler belirtildi | `docs/DATASET_CARD.md`, `docs/THIRD_PARTY_NOTICES.md` | Elle inceleme | KARŞILANDI | — |
| 41 | Şartname md. 8 | Zararlı kod yok; donanım güvenliği | Sürücü yalnızca IMU yazmaçlarına yazar; manyetometreye dokunmaz | `src/tiny_aero/sensors/icm20948_spi.py` | Kod incelemesi | KARŞILANDI | — |

## 5. Teslim ve katılım (takım/kaptan eylemi)

| No | Kaynak | Hüküm | Teknik karşılığı | İlgili dosya | Kabul testi | Durum | Engel |
|---|---|---|---|---|---|---|---|
| 42 | Şartname md. 5 "Demo videosu" | 30–90 sn, kesintisiz, kurgusuz, gerçek O1 üzerinde gerçek zamanlı canlı çalışma; kart ve düzenek görünür; YouTube (liste dışı/herkese açık) | Kart üstü IMU'ya elle titreşim/darbe; ekranda `live` çıktısı (`source=icm20948-spi`, `backend=tidl`) | (planlanan `docs/DEMO_GUIDE.md`) | Video süresi 30–90 sn, tek çekim; bağlantı README "Demo videosu" ve formda | BLOCKED | Kendi kartı gerekir (uzaktan kartla demo yapılamaz, şartname md. 4) |
| 43 | Şartname md. 5 | Video, test verisinin başarımda avantaj yaratmadığını göstermeli | Canlı veri test setinde olmayan kayıttır; video sırasında `live` ile yeni veri | — | Videoda canlı kaynak etiketi görünür | BLOCKED | No 42 |
| 44 | Şartname md. 2, md. 5 | Teslim başvuru formuyla tek adımda, 20 Aralık 2026 23.59 TSİ | Fork bağlantısı + video bağlantısı | — | Form onayı | AÇIK | Takım Kaptanı |
| 45 | Şartname md. 3 | Tüm katılımcılar T3 Gemstone Forum üyesi; profil bağlantısı formda | — | — | — | AÇIK | Her üye |
| 46 | Şartname md. 3 | Bir kişi yalnızca tek takımda; 2–5 kişi ya da bireysel; Takım Kaptanı belirlenir | — | — | Beyan | AÇIK | Takım |
| 47 | Şartname md. 3 | 18 yaş altı için Veli Onay Formu; lise takımı için danışman | — | — | README "Danışman" alanı | AÇIK | Takım |
| 48 | Şartname md. 3 | Yapay zekâ araçları kullanılabilir | README "Kullanılan yapay zekâ araçları" doldurulur | `README.md` | README alanı dolu | AÇIK | README |

## 6. Özet: teslimden önce kapanması gerekenler

1. Model seçimi (100/375 Hz deney sonucu), `model/` paketleme → No 15, 30, 35.
2. `test-seti/` dosyalarının commit edilmesi; 375 Hz seçilirse aynı tohumlarla yeniden dışa aktarım → No 25, 30.
3. Canlı sensör yapılandırmasının manifestle eşlenmesi (ODR, DLPF) → No 34.
4. TIDL araç sürümü forum önerisine çekilip (`11_00_06_00`, `c7x_firmware_version=11_00_00_00`) yeniden derleme, katman dağılım tablosu → No 7, 8.
5. README'nin doldurulması (metrik gerekçesi, lisanslar, katman dağılımı, sonuçlar), LICENSE Copyright satırı → No 13, 14, 17–19, 28, 31.
6. `scripts/arm64/` içindeki sunucu takma adının jenerikleştirilmesi → No 37.
7. Kart erişimi (B1) sonrası: `calistir.py`, canlı IMU, süre ölçümü, demo videosu → No 1–3, 6, 9, 33, 36, 42.
8. Kaptan eylemleri: public fork, Actions, `main` birleştirme, form, forum → No 12, 23, 24, 44–47.
