# Testler

Son güncelleme: 2026-12-11. İlgili: [`ARCHITECTURE.md`](ARCHITECTURE.md), [`SECURITY.md`](SECURITY.md),
[`INFRASTRUCTURE.md`](INFRASTRUCTURE.md).

## 1. Çalıştırma

Takım klasöründen, geliştirme sanal ortamıyla (Python 3.10 + numpy, onnxruntime, torch, scipy, scikit-learn):

```bash
python -m pytest tests -q                       # tümü
python -m pytest tests/test_core.py -q -k evaluate_end_to_end
```

`tests/conftest.py`, `src/` ve takım kökünü `sys.path`'e ekler; kurulum gerekmez. `torch`/`onnxruntime`
yoksa ONNX gerektiren testler, `scipy` yoksa `test_data_pipeline.py` atlanır (`pytest.importorskip`).

2026-12-12 çıktısı (bu belge yazılırken, geliştirme iş istasyonunda, `python -m pytest -q tests`; tek komutluk tüm denetimler: `bash scripts/quality_gate.sh`):

| Dosya | Sonuç |
|---|---|
| `tests/test_baseline.py` | 12 passed |
| `tests/test_baselines.py` | 14 passed |
| `tests/test_calibration.py` | 9 passed |
| `tests/test_cli_dryrun.py` | 46 passed |
| `tests/test_collect_results.py` | 1 passed |
| `tests/test_confidence_intervals.py` | 3 passed |
| `tests/test_core.py` | 28 passed |
| `tests/test_dashboard.py` | 27 passed |
| `tests/test_data_pipeline.py` | 6 passed |
| `tests/test_device_update.py` | 7 passed |
| `tests/test_event_eval.py` | 5 passed |
| `tests/test_explain.py` | 10 passed |
| `tests/test_external_v2.py` | 17 passed |
| `tests/test_fault_isolation.py` | 9 passed |
| `tests/test_fetch_dronepropa_inflate.py` | 3 passed |
| `tests/test_health.py` | 12 passed |
| `tests/test_mavlink.py` | 26 passed |
| `tests/test_monitor.py` | 6 passed |
| `tests/test_ood.py` | 7 passed |
| `tests/test_profiler.py` | 5 passed |
| `tests/test_quality_gate.py` | 3 passed |
| `tests/test_remote_session.py` | 22 passed |
| `tests/test_rigour.py` | 9 passed |
| `tests/test_sensors.py` | 84 passed |
| `tests/test_service.py` | 28 passed |
| `tests/test_severity.py` | 6 passed |
| `tests/test_spectrum.py` | 4 passed |
| `tests/test_stimulus.py` | 16 passed |
| **Toplam** (`pytest tests -q`) | **425 passed** |

## 2. Envanter

### `tests/test_core.py` — runtime çekirdeği ve değerlendirme

| Alan | Testler | Kapsam |
|---|---|---|
| CSV | `test_csv_roundtrip`, `test_csv_rejects_malformed`, `test_csv_nan_is_parsed_and_flagged`, `test_write_refuses_nonfinite` | Başlık/sütun/sayı denetimi, NaN'ın okunup doğrulayıcıda işaretlenmesi, sonlu olmayan değer yazmayı reddetme |
| Doğrulayıcı | `test_validator_clean_window_ok`, `test_validator_detects_issues`, `test_validator_jitter` | Temiz pencere, sert/yumuşak bulgular, zaman damgası titreşimi |
| Ön işleme | `test_tensor_layout_and_fixed_normalization`, `test_fit_window_and_sliding`, `test_resample_downsample_antialias`, `test_resample_handles_unsorted_and_duplicates`, `test_stream_windower` | NCHW düzeni, sabit normalizasyon, kırpma/doldurma, kenar örtüşmesi önleyici süzgeç, halka tampon ve boşlukta sıfırlama |
| Metrikler | `test_metrics_known_values`, `test_metrics_against_sklearn`, `test_latency_summary` | Elle hesaplanmış değerler ve scikit-learn ile karşılaştırma |
| Olaylar | `test_event_hysteresis`, `test_event_invalid_unknown_degraded`, `test_unknown_and_degraded_do_not_clear_alarm`, `test_jsonl_logger_strict_json` | Giriş/çıkış histerezisi, `SENSOR_INVALID`, `UNKNOWN`, `DEGRADED`; `UNKNOWN`/`DEGRADED` alarmı temizlemez; JSONL kayıtları katı JSON |
| Boşta kapısı | `test_idle_gate` | Durağan pencerede kural tabanlı `idle` kararı |
| Sözleşme | `test_manifest_validation` | `ModelManifest` alan doğrulaması |
| Backend | `test_backend_policy` | TIDL yokken `tidl` ve bayraksız `auto` hata verir; `auto + allow_cpu_fallback` CPU'ya geçer ve nedeni kaydeder; ONNX değişince SHA256 hatası |
| Uçtan uca | `test_evaluate_end_to_end` | Yer tutucu ONNX ile `sonuc.json` şeması (tüm alanlar sayı), `tahminler.csv`, `sonuc_meta.json`, `tidl_aktif=0`; değiştirilmiş örnekte checksum hatası |
| Güvenlik | `test_evaluate_rejects_path_traversal` | `etiketler.csv` içinde `../../etc/passwd` reddedilir |

### `tests/test_sensors.py` — sensör sağlayıcıları (donanımsız)

ICM-20948, yazmaç düzeyinde sahte bir çip (`FakeIcm20948`) ve sahte saatle (`FakeClock`) değiştirilir.

| Alan | Kapsam |
|---|---|
| spidev ABI | ioctl numaraları Linux başlıklarıyla, `spi_ioc_transfer` yapı düzeni, hatalı parametre reddi |
| Başlatma | Başlatma sırası, FS/DLPF bitleri, bayat banka kurtarma, `WHO_AM_I` hatasında taşıyıcının kapatılması, yapılandırma doğrulama ve ODR |
| Veri | Büyük-endian ayrıştırma (negatif değerler dahil), birim dönüşümü, ivme/jiroskop duyarlılıkları, doyma ve ölü veri yolu işaretleri |
| Zamanlama | Mutlak son tarihli zamanlama (sapma birikmez), gecikme sayaçları, okuma hataları ve ardışık hata sınırında `SensorError` |
| Yaşam döngüsü | `stop`/`close`, sahip olunan taşıyıcının kapatılması, soyut sınıf, `stop()`'un beklemeyi kesmesi, yeniden açmada durum sıfırlama |
| CSV oynatma | Sıra/değerler, gerçek zamanlı hız, artmayan zaman damgalarının atlanması, hatalı dosya |
| Sentetik | Determinizm, `is_live=False`, rest/vibration/impact/freeze/saturation/dropout/bias modları, durdurma, gerçek zamanlı tempo |
| CLI | `test_cli_record_with_fake_bus`: `record` alt komutu sahte veri yoluyla CSV + JSON yazar |

### `tests/test_data_pipeline.py` — veri hazırlama

`test_impact_injection_deterministic_and_bounded`, `test_biquad_dc_gain_and_attenuation`,
`test_contiguous_segments`, `test_committed_test_set_has_no_train_flights` (repodaki `test-seti/` grupları
yalnızca test uçuşlarıdır ve örnek sayısı ≤ 500).

### `tests/test_baselines.py` — klasik öznitelikler

Öznitelik şekli ve sonluluk, hatalı şekil reddi, sinüs için RMS/tepe-tepe/tepe faktörü, Gauss için basıklık,
bant enerjisinin doğru bantta olması, büyüklük kanalları, eşik kuralının üç seviyeyi ayırması.

### `tests/test_dashboard.py` — isteğe bağlı pano

Durum ve sayfa sunumu, sınırlı pencere belleği, yol geçişi ve izin verilmeyen HTTP yöntemleri, kayıt
dosyasının kesilmesi, eksik dosya ve bozuk satırlar, sağlık/açıklama/bilinmeyen örüntü kayıtlarının sunulması
(`test_health_records`), spektrogram kayıtları (`test_spectrogram_records`), şiddet ve cihaz tabanı kayıtları
(`test_severity_and_device_records`), şiddetin son pencereden alınması, son pencerede şiddet yoksa temizlenmesi
(`test_severity_latest_window_and_clear`).

### `tests/test_explain.py` — alarm açıklaması

Çıktı anahtarları ve JSON uyumluluğu, eksen paylarının toplamı 1, hedef sınıf seçimi, determinizm ve girdinin
değiştirilmemesi, Türkçe özet cümlesi, 104 Hz sinüste spektrum bandı, düşük frekans bandı ve kenarlar, çıkarım
bütçesi (sahte modelde tam 1 + 6 + 2 + 5 + 13 = 27 çağrı), olasılık düşüşü yokken özet, gerçek modelle bütçe ve
determinizm.

### `tests/test_health.py` — sağlık skoru ve sağlık uyarısı

Kararlı normal akışta yüksek skor ve uyarı yok; **yapay** kademeli rampada uyarının ortalama P(normal) 0,5'in
altına inmeden gelmesi (yalnızca birim simülasyonu; gerçek veriden türetilmiş sentetik vekilde uyarı ilk alarmdan
sonra geldi, [`EXPERIMENTS.md`](EXPERIMENTS.md)); seviye kuralının tek başına çalışması; tek anomali penceresinin
uyarı vermemesi; geçersiz pencerelerin sensör sağlığını düşürüp sağlık skorunu etkilememesi; boşta pencerelerin
skoru koruması; jiroskop sapması yokken bayrak olmaması, basamak sapma ve doğrusal kaymanın %5 içinde ölçülmesi;
10⁵ güncellemede sınırlı bellek; pencere hızından bağımsız zaman tabanlı EWMA; histerezisli temizleme.

### `tests/test_monitor.py` — `Monitor` tümleşik akışı

Bilinmeyen örüntü 4 pencere doğrulaması (debounce), alarm girişinde açıklama ve sağlık kaydı, durağan pencerenin
`idle` olarak etiketlenmesi, şiddetin yalnızca titreşim sırasında raporlanması
(`test_severity_only_reported_during_vibration`), `test-seti/` `grup` sütunundan şiddet etiketi
(`test_evaluate_severity_labels`), `learn` komutu ve cihaz tabanı katmanı (`test_learn_cli_and_device_layer`).

### `tests/test_baseline.py` — öğren ve izle (cihaz tabanı)

Ledoit-Wolf kestiriminin scikit-learn ile aynı sonucu vermesi (üç boyut), eşik kuralı (yüzdelik × çarpan),
JSON gidiş-dönüş, `bands` öznitelik fonksiyonu, embedding tabanının öznitelik fonksiyonu istemesi, 4 pencere
debounce'u, öğrenicinin süreyi biriktirip boşta/geçersiz pencereleri atlaması, sabit özniteliklerde çökmeme,
ham pencerelerle izleme.

### `tests/test_severity.py` — hasar şiddeti başlığı

Uçuş kimliğinden etiket eşlemesi, darbe pencerelerinin şiddetten çıkarılması, gövde ve sınıflandırma başlığının
dondurulması, çok çıkışlı ONNX dışa aktarımı ve `logits` özdeşlik denetimi (farkı yakalaması dahil), aday
paketin üç çıkışı ve manifesti.

### `tests/test_spectrum.py` — pano spektrumu

Sinüsün doğru bantta tepe vermesi, JSON uyumluluğu ve DC çıkarımı, sentetik titreşimde baskın frekans,
hesaplamanın ucuz olması (pencere başına < 2 ms sınırı).

### `tests/test_device_update.py` — kart günü araçları
- `device_update`: yalnızca başlık eğitilir; şiddet/gömme çıkışı dağıtılan modelle aynı; aday manifestte TIDL
  ve sıcaklık temizlenir, yan dosyalar yeni ONNX'e bağlanır; `model/` üzerine yazma ve geçersiz ağırlık reddedilir.
- `scripts/live_summary.py`: canlı olmayan kaynak veya dinlenmede yüksek alarm oranı → çıkış kodu 3.
- `board_day.sh`, `demo.sh` sözdizimi.

### `tests/test_stimulus.py` — uzaktan demo uyarımı (ADR-0013)
- Kontrol dosyası sözdizimi, kare dalga/darbe zamanlaması, 120 s güvenlik kapanışı, geçersiz komutun yok sayılması.
- Öz-test bitleri doğru yazmaçlara yazılır, diğer bitler korunur, kapanışta temizlenir; kaynak kimliği `+selftest`.
- Yazılım enjeksiyonu sinyal ekler ve `injected` olarak işaretlenir; `run_stream` komutları (her geçişi değil) kaydeder.
- Pano uyarım bandı verisi; simüle edilmiş kartla uçtan uca: uyarımda cihaz anomalisi, dinlenmede sessiz, bölüm kapanır.

### `tests/test_remote_session.py` — uzaktan oturum araçları
- `rehearsal_summary.py`, simüle kartla gerçek bir prova kaydında: kare dalgada cihaz anomalisi < 1 s, uyarım
  kapanınca bölüm biter, dinlenmede yanlış bölüm yok; elle kurulmuş kayıtta yanlış bölüm yakalanır.
- `unpack_results.sh`: geçerli paket açılır; `..`, mutlak yol, beklenmeyen klasör ve bozuk kopya (sha256) reddedilir.

### `tests/test_ood.py` — bilinmeyen örüntü dedektörü

Öznitelik şekli ve sonluluk, yerçekimi/eğimden bağımsız ivme bantları, sınıf ortalamasına yakın pencerede düşük
uzak pencerede yüksek skor, JSON gidiş-dönüş, ONNX SHA256 bağı, repodaki `model/ood.json`'un repodaki modele bağlı
olması, numpy AUROC hesabı.

### Diğer test dosyaları (2026-12-11'de eklenenler)

| Dosya | Kapsam |
|---|---|
| `tests/test_cli_dryrun.py` | Simüle çiple (`TINY_AERO_DRY_RUN=1`) CLI demo/ürün yolları: `live --stimulus selftest`, `serve --max-seconds`, öz-test kararı, kimlik kaydı, sensör sayaçları, çökmede özet, ortak pencere geçerlilik kuralı, argüman doğrulama, sahte TIDL artefakt denetimi. Resmî test setini okumaz |
| `tests/test_external_v2.py` | ADR-0019: eşlenmiş sensör zinciri, bölüm/çalışma noktası mantığı, `bands_native` öznitelikleri, girdi yeniden standartlaştırma, gerçek veri olmadan sentetik uçtan uca deneme |
| `tests/test_rigour.py` | ADR-0020 yardımcıları: kesin aralıklar (Poisson, Wilson, Clopper-Pearson), macro F1 anlamı ve 2 sınıf görünümü, blok bootstrap, alarm dedektörleri, stres üreteçleri |
| `tests/test_fetch_dronepropa_inflate.py` | DronePropA indiricisinde sınırlı ZIP açma (ağ yok) |
| `tests/test_quality_gate.py` | `scripts/quality_gate.sh` gizlilik taramasının hedef yolu ve desenleri |
| `tests/test_collect_results.py` | `training.collect_results` koşu başına kod sürümünü özete taşır |

## 3. Ek doğrulamalar (pytest dışı)

| Doğrulama | Komut / dosya | Ne kanıtlar | Ne kanıtlamaz |
|---|---|---|---|
| Uzun süreli akış | `python -m tiny_aero synth --mode <mod> --seconds 1200 --backend cpu` (ARM64 konteyner) → `benchmarks/dogrulama_2026-12-09/uzun_sureli_akis_arm64.json` | 450.000 örnekte sabit bellek, kuyruk taşması / sıra dışı örnek / pencere sıfırlaması yok | Kart üstü davranış, sıcaklık |
| ARM64 konteyner | `scripts/arm64/run_arm64_validation.sh <cikti> -- python3 scripts/arm64/smoke_test.py /models/model.onnx --json /out/sonuc.json` | Ubuntu 22.04 + Python 3.10 + apt numpy 1.21.5 + onnxruntime 1.15.1 (aarch64) ile içe aktarma ve çıkarım; TIDL yokken `tidl` ve bayraksız `auto`'nun hata vermesi; `auto + fallback`'in CPU'ya geçişi | O1 hızı, C7x, TIDL; gecikme değerleri kart sonucu değildir |
| Ağsız mod | Aynı betik `--cap-sys-admin` ile `unshare --net ...` | `degerlendir.sh`'ın ağ olmadan çalışabilmesi | — |
| TIDL derleme | `training/tidl/run_on_host.sh` → `compile_report.json` | Alt graf sayısı, devredilen düğümler | Kart üstü doğruluk ve hız |
| TIDL emülasyonu | `training/tidl/emulate_compare.py` → `emulate_report.json` | INT8/16 nicemleme farkı, argmax uyumu (x86 emülasyon) | C7x gecikmesi |
| Şablon uyumu | `python3 olcum/kontrol.py --takim 0rce` | Klasör yapısı, lisans, gizli bilgi taraması | Çalışma zamanı |
| **Gerçek O1 oturumu** (2026-12-11, uzaktan erişim kartı) | `scripts/remote_session.sh` / `scripts/board_day.sh` → [`benchmarks/o1_2026-12-11/`](../benchmarks/o1_2026-12-11/README.md) | Resmî `calistir.py` TIDL ile `basarili`; gerçek `TIDLExecutionProvider` oturumu (14/14 düğüm); ICM-20948 375,0 Hz; öz-test tepkisi; demo provası; servis + MAVLink 60 s; 15 dk TIDL dayanıklılık (RSS sabit, yanlış alarm 0, %2,4 zaman boşluğu) | Fiziksel titreşim/darbe, gerçek İHA, 15 dakikadan uzun sıcaklık davranışı |

## 4. Test edilmeyenler

- **Gerçek donanımda kısmen:** pytest O1 üzerinde çalıştırılmadı; kart doğrulaması yukarıdaki O1 oturumu
  ölçümleriyle yapıldı. Kartta doğrulanmayanlar: DLPF'nin titreşim altındaki etkisi (kart hareketsizdi), eksen
  yönünün hareketle doğrulanması, donanım FIFO'lu okuma (yapılmadı; yoklamalı okuma 15 dakikada pencerelerin %2,4'ünü
  geçersiz kıldı, [`LIMITATIONS.md`](LIMITATIONS.md) md. 28).
- Birim testlerinde gerçek `TIDLExecutionProvider` yoktur (yalnızca sağlayıcının yokluğu ve sahte artefaktlar
  denenir); gerçek oturum yalnızca O1 oturumunda çalıştı.
- 15 dakikadan uzun canlı çalışmada bellek ve sıcaklık davranışı (15 dakikada RSS sabit 59,8 MB, çıkarım süresinde kayma yok).
- Masadaki gerçek titreşim/darbe kaynaklarına model tepkisi ([`DEMO_GUIDE.md`](DEMO_GUIDE.md) §4). Sentetik
  vekillerde seçilen model durağan kartı titreşim sayar (NORMAL boşta kapısından gelir) ve 30 Hz / 2 m/s² sinüsü
  darbe sayar ([`LIMITATIONS.md`](LIMITATIONS.md) md. 3).
- `learn` + `live --baseline` akışının gerçek bir fanda davranışı (öğrenmenin boşta kapısını geçmesi, bantlı
  kanatta `DEVICE_ANOMALY`); yalnızca sentetik masa senaryosu ve UAV-FD uçuşlarıyla doğrulandı
  ([`EXPERIMENTS.md`](EXPERIMENTS.md)).
