# Testler

Son güncelleme: 2026-12-09. İlgili: [`ARCHITECTURE.md`](ARCHITECTURE.md), [`SECURITY.md`](SECURITY.md),
[`INFRASTRUCTURE.md`](INFRASTRUCTURE.md).

## 1. Çalıştırma

Takım klasöründen, geliştirme sanal ortamıyla (Python 3.10 + numpy, onnxruntime, torch, scipy, scikit-learn):

```bash
python -m pytest tests -q                       # tümü
python -m pytest tests/test_core.py -q -k evaluate_end_to_end
```

`tests/conftest.py`, `src/` ve takım kökünü `sys.path`'e ekler; kurulum gerekmez. `torch`/`onnxruntime`
yoksa ONNX gerektiren testler, `scipy` yoksa `test_data_pipeline.py` atlanır (`pytest.importorskip`).

2026-12-09 çıktısı (bu belge yazılırken, geliştirme iş istasyonunda):

| Dosya | Sonuç |
|---|---|
| `tests/test_baselines.py` | 14 passed |
| `tests/test_core.py` | 25 passed |
| `tests/test_dashboard.py` | 5 passed |
| `tests/test_data_pipeline.py` | 4 passed |
| `tests/test_sensors.py` | 51 passed |
| **Toplam** (`pytest tests -q`) | **99 passed** |

## 2. Envanter

### `tests/test_core.py` — runtime çekirdeği ve değerlendirme

| Alan | Testler | Kapsam |
|---|---|---|
| CSV | `test_csv_roundtrip`, `test_csv_rejects_malformed`, `test_csv_nan_is_parsed_and_flagged`, `test_write_refuses_nonfinite` | Başlık/sütun/sayı denetimi, NaN'ın okunup doğrulayıcıda işaretlenmesi, sonlu olmayan değer yazmayı reddetme |
| Doğrulayıcı | `test_validator_clean_window_ok`, `test_validator_detects_issues`, `test_validator_jitter` | Temiz pencere, sert/yumuşak bulgular, zaman damgası titreşimi |
| Ön işleme | `test_tensor_layout_and_fixed_normalization`, `test_fit_window_and_sliding`, `test_resample_downsample_antialias`, `test_resample_handles_unsorted_and_duplicates`, `test_stream_windower` | NCHW düzeni, sabit normalizasyon, kırpma/doldurma, kenar örtüşmesi önleyici süzgeç, halka tampon ve boşlukta sıfırlama |
| Metrikler | `test_metrics_known_values`, `test_metrics_against_sklearn`, `test_latency_summary` | Elle hesaplanmış değerler ve scikit-learn ile karşılaştırma |
| Olaylar | `test_event_hysteresis`, `test_event_invalid_unknown_degraded` | Giriş/çıkış histerezisi, `SENSOR_INVALID`, `UNKNOWN`, `DEGRADED` |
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
dosyasının kesilmesi, eksik dosya ve bozuk satırlar.

## 3. Ek doğrulamalar (pytest dışı)

| Doğrulama | Komut / dosya | Ne kanıtlar | Ne kanıtlamaz |
|---|---|---|---|
| ARM64 konteyner | `scripts/arm64/run_arm64_validation.sh <cikti> -- python3 scripts/arm64/smoke_test.py /models/model.onnx --json /out/sonuc.json` | Ubuntu 22.04 + Python 3.10 + apt numpy 1.21.5 + onnxruntime 1.15.1 (aarch64) ile içe aktarma ve çıkarım; TIDL yokken `tidl` ve bayraksız `auto`'nun hata vermesi; `auto + fallback`'in CPU'ya geçişi | O1 hızı, C7x, TIDL; gecikme değerleri kart sonucu değildir |
| Ağsız mod | Aynı betik `--cap-sys-admin` ile `unshare --net ...` | `degerlendir.sh`'ın ağ olmadan çalışabilmesi | — |
| TIDL derleme | `training/tidl/run_on_host.sh` → `compile_report.json` | Alt graf sayısı, devredilen düğümler | Kart üstü doğruluk ve hız |
| TIDL emülasyonu | `training/tidl/emulate_compare.py` → `emulate_report.json` | INT8/16 nicemleme farkı, argmax uyumu (x86 emülasyon) | C7x gecikmesi |
| Şablon uyumu | `python3 olcum/kontrol.py --takim tiny-aero` | Klasör yapısı, lisans, gizli bilgi taraması | Çalışma zamanı |

## 4. Test edilmeyenler

- **Gerçek donanım:** O1 üzerinde hiçbir test çalışmadı (BLOCKERS B1). TIDL çıkarımı, C7x gecikmesi,
  `calistir.py` süresi, gerçek ICM-20948 (SPI zamanlaması, ODR düzenliliği, eksen yönü, DLPF etkisi,
  `/dev/spidev0.3` izinleri) doğrulanmadı.
- Gerçek `TIDLExecutionProvider` ile `OnnxModel` oturumu (testlerde yalnızca sağlayıcının yokluğu denenir).
- Eğitilmiş final modelin test seti sonucu: ADR-0006 gereği seçimden sonra bir kez değerlendirilecek.
- Uzun süreli canlı çalışmada bellek ve sıcaklık davranışı.
- Masadaki gerçek titreşim/darbe kaynaklarına model tepkisi ([`DEMO_GUIDE.md`](DEMO_GUIDE.md) §4).
