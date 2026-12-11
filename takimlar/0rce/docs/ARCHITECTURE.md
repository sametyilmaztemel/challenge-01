# Mimari

Son güncelleme: 2026-12-10. Bu belge kodun bugünkü hâlini anlatır; alan adları doğrudan kaynak koddan
alınmıştır. Kart üzerinde henüz hiçbir şey çalıştırılmadı ([`BLOCKERS.md`](BLOCKERS.md) B1).

İlgili belgeler: [`GEMSTONE_DEPLOYMENT.md`](GEMSTONE_DEPLOYMENT.md) (kart kurulumu ve derleme),
[`SENSOR_INTEGRATION.md`](SENSOR_INTEGRATION.md) (ICM-20948), [`SECURITY.md`](SECURITY.md),
[`TESTING.md`](TESTING.md), [ADR dizini](adr/README.md).

## 1. Veri akışı

```
 Sensör kaynakları (SensorProvider alt sınıfları)
 ┌─────────────────────────┬───────────────────────────┬──────────────────────────┐
 │ Icm20948Provider        │ CsvReplayProvider         │ SyntheticProvider        │
 │ /dev/spidev0.3, 375 Hz  │ kayıtlı CSV               │ deterministik test akışı │
 │ is_live=True            │ is_live=False             │ is_live=False            │
 │ source="icm20948-spi"   │ source="csv-replay:<ad>"  │ source="synthetic:<mod>" │
 └────────────┬────────────┴─────────────┬─────────────┴────────────┬─────────────┘
              └──────────── SensorSample (SI birimleri) ────────────┘
                                         │
                                         ▼
 StreamWindower  ── sınırlı halka tampon (deque, maxlen=window=128); her stride=32 örnekte pencere;
   │                sıra dışı/yinelenen zaman damgası → dropped; 5×periyottan büyük boşluk → tampon sıfırlanır
   ▼ (t[128], x[128,6])
 validate_window ── kural tabanlı doğrulayıcı (model dışı): bad_shape, non_finite, impossible_value,
   │                frozen_accel/gyro, out_of_order_or_duplicate, timestamp_gap  → ok=False (sert)
   │                saturation, excessive_jitter                               → bulgu (yumuşak)
   ▼
 to_input_tensor ── NaN/Inf → 0; manifest.accel_dc_removal ise ivmeden pencere ortalaması çıkarılır;
   │                sabit train istatistikleriyle (norm_mean/norm_std) normalizasyon; NCHW [1,6,1,128]
   ▼
 OnnxModel.outputs ── ONNX Runtime; TIDLExecutionProvider (C7x) ya da CPUExecutionProvider; tek çıkarım
   │                    → logits, severity_logits, embedding → softmax (numpy, CPU)
   ▼
 Karar ── argmax; max olasılık < manifest.unknown_threshold ise predicted="unknown";
   │       kural tabanlı boşta kapısı (geçerli ve durağan pencere) → predicted="idle" (model kararı değil)
   │
   ▼ WindowResult
 EventStateMachine ── INITIALIZING / NORMAL / SUSPECTED_ANOMALY / ANOMALY / SENSOR_INVALID /
   │                  UNKNOWN / DEGRADED; histerezis enter_count=6 (ADR-0016), exit_count=3, invalid_count=2
   ▼
 Monitor katmanları (CPU) ── şiddet yumuşatma, sağlık, bilinmeyen örüntü, açıklama, cihaz tabanı (--baseline)
   │                          + en fazla 4 Hz'de window_spectrum (yalnızca gösterim)
   ▼
 Çıktılar ── JsonlLogger (kind=window|event|health|spectrum|device|… |summary) → dosya ya da stdout
             CLI durum satırı (stderr) · isteğe bağlı yerel pano: python -m tiny_aero.dashboard --log <jsonl>
```

Çevrimdışı değerlendirme (`evaluate`) aynı ön işleme ve modeli kullanır ama akış yerine
`test-seti/ornekler/*.csv` pencerelerini okur, olay durum makinesini kullanmaz ve `sonuc.json` yazar (§3.3).

Tasarım kuralları (`src/tiny_aero/preprocessing.py` başlığı):

- Normalizasyon yalnızca train bölmesinden hesaplanan sabit kanal istatistikleriyle yapılır; pencere başına
  normalizasyon yoktur (titreşim genliğini siler). İvme DC çıkarımı normalizasyon değildir: yalnızca
  yerçekimi/eğim bileşenini kaldırır, genliği korur.
- Doğrulayıcı bulguları model doğruluğu olarak sayılmaz; ayrı raporlanır.
- Kaynak her kayıtta yazılır: canlı, oynatma ve sentetik veri birbirine karıştırılamaz.

## 2. Modül haritası

| Dosya | Sorumluluk |
|---|---|
| `src/tiny_aero/contracts.py` | `SensorSample`, `ModelManifest`, kanal sırası `CHANNELS`, geçerlilik bitleri |
| `src/tiny_aero/sensors/base.py` | `SensorProvider` soyut sınıfı (open/close/stop, `SensorStats`) |
| `src/tiny_aero/sensors/icm20948_spi.py` | Saf Python spidev ICM-20948 sürücüsü (**donanımda test edilmedi**) |
| `src/tiny_aero/sensors/csv_replay.py` | CSV oynatma (`realtime`, `speed`) |
| `src/tiny_aero/sensors/synthetic.py` | Deterministik sentetik akış (rest, vibration, impact, freeze, saturation, dropout, bias) |
| `src/tiny_aero/io_csv.py` | Güvenli CSV okuma/yazma (`t,ax,ay,az,gx,gy,gz`) |
| `src/tiny_aero/preprocessing.py` | Yeniden örnekleme, doğrulayıcı, DC çıkarımı, tensör, `StreamWindower` |
| `src/tiny_aero/inference.py` | `OnnxModel`, backend politikası, SHA256 doğrulaması, softmax |
| `src/tiny_aero/events.py` | `WindowResult`, `Event`, `EventStateMachine`, `JsonlLogger` |
| `src/tiny_aero/runtime.py` | `run_stream` döngüsü, `RuntimeStats`, `StopFlag` (SIGINT/SIGTERM) |
| `src/tiny_aero/evaluate.py` | `test-seti/` değerlendirmesi → `sonuc.json`, `sonuc_meta.json`, `tahminler.csv` |
| `src/tiny_aero/metrics.py` | Karışıklık matrisi, macro F1, anomali precision/recall, gecikme özeti (saf numpy) |
| `src/tiny_aero/monitor.py` | `Monitor`: model + boşta kapısı + durum makinesi + sağlık + bilinmeyen örüntü + açıklama (çalışma zamanı ve doğrulama aynı sınıfı kullanır) |
| `src/tiny_aero/health.py` | `HealthTracker`: sağlık skoru, eğilim, sağlık uyarısı (kademeli düşüş), jiroskop sapma/kayma |
| `src/tiny_aero/explain.py` | `explain_window`: alarm açıklaması (eksen/sensör/bant/zaman örtmesi + sinyal kanıtı; 27 çıkarım) |
| `src/tiny_aero/ood.py` | `NoveltyDetector`, `NoveltyMonitor`: bant enerjilerinde Mahalanobis bilinmeyen örüntü dedektörü |
| `src/tiny_aero/baseline.py` | "Öğren ve izle" (ADR-0009): `BaselineLearner`, `DeviceBaseline` (Ledoit-Wolf, Mahalanobis, `device_baseline.json`), `DeviceAnomalyMonitor` (`DEVICE_ANOMALY` epizotları) |
| `src/tiny_aero/spectrum.py` | `window_spectrum`: pano spektrogramı için pencere başına ivme/jiro güç spektrumu (48 bant, log10); karar için kullanılmaz |
| `src/tiny_aero/cli.py` | `evaluate`, `replay`, `live`, `synth`, `record`, `learn`, `serve`, `selftest`, `profile`, `benchmark`, `info` alt komutları; `replay`/`live`/`synth` için `--baseline` |
| `src/tiny_aero/service.py` | `serve` (ADR-0014): JSON yapılandırma, JSONL döndürme, sensör hatasından otomatik toparlanma, atomik `status.json`, temiz kapanış |
| `src/tiny_aero/mavlink_out.py` | İsteğe bağlı, pasif MAVLink v2 telemetrisi (HEARTBEAT, NAMED_VALUE_FLOAT, STATUSTEXT; yalnızca giden UDP; standart kütüphane) |
| `src/tiny_aero/stimulus.py` | Uzaktan demo uyarımı (ADR-0013): kontrol dosyası, öz-test zamanlaması, etiketli yazılım enjeksiyonu |
| `src/tiny_aero/sensors/sim_icm20948.py` | ICM-20948 yazmaç simülatörü (testler ve `dryrun-sim:` etiketli kuru çalıştırma) |
| `deploy/` | Servis yapılandırma örneği, systemd birimi, kurulum betiği (yalnızca kendi kartında) |
| `src/tiny_aero/dashboard/` | İsteğe bağlı, salt okunur yerel pano (stdlib HTTP, yalnızca loopback); "Hasar şiddeti", "Öğren ve izle" ve spektrogram kartları; yalnızca `icm20948` ile başlayan kaynak CANLI gösterilir (izin listesi); değerlendirmede kullanılmaz |
| `degerlendir.sh` | `olcum/calistir.py` giriş noktası → `python3 -m tiny_aero evaluate` |
| `training/` | Veri hazırlama, eğitim, ONNX dışa aktarma, paketleme, ince ayar (yalnızca geliştirme makinesi) |
| `training/tidl/` | x86_64 TIDL derlemesi ve host emülasyonu (Docker) |
| `scripts/arm64/` | ARM64 konteynerde Python 3.10 / numpy 1.21 uyumluluk denemesi |

Kart üzerinde çalışan kod yalnızca Python standart kütüphanesi, numpy ve sistemdeki onnxruntime kullanır
([ADR-0001](adr/0001-runtime-python-numpy-ort.md)).

## 3. Veri sözleşmeleri

### 3.1 `SensorSample` (`contracts.py`)

| Alan | Tür | Anlam |
|---|---|---|
| `t_mono` | float | Monotonik zaman damgası (s) |
| `source` | str | `icm20948-spi`, `csv-replay:<dosya>`, `synthetic:<mod>` |
| `seq` | int | Sağlayıcının sıra numarası |
| `ax, ay, az` | float | İvme, m/s² |
| `gx, gy, gz` | float | Açısal hız, rad/s |
| `valid` | int | Bit maskesi: `VALID_ACCEL=0x1`, `VALID_GYRO=0x2`, `VALID_ALL=0x3` |
| `meta` | dict \| None | Ör. `temp_c`, `saturated`, `bus_suspect`, `replay`, `synthetic` |

### 3.2 `ModelManifest` (`model/manifest.json`)

| Alan | Varsayılan | Anlam |
|---|---|---|
| `model_version` | — | Sürüm adı |
| `onnx_file` | — | Yalın dosya adı (dizin içeremez) |
| `onnx_sha256` | — | Yüklemede doğrulanır |
| `classes` | — | Sınıf adları, model çıktı sırası |
| `sample_rate_hz`, `window` | — | Ör. 375 Hz, 128 örnek |
| `channels` | — | Tam olarak `ax, ay, az, gx, gy, gz` |
| `norm_mean`, `norm_std` | — | 6'şar değer, train bölmesinden; `std > 0` |
| `input_name` | `imu` | ONNX giriş adı |
| `input_shape` | `[1, 6, 1, 128]` | `[1, 6, 1, window]` olmak zorunda |
| `tidl_artifacts_dir` | `tidl` | `model/` altına göreli; dışarı çıkamaz |
| `unknown_threshold` | 0.0 | Doğrulamada seçilir; altındaki max-softmax → `unknown` |
| `normal_class` | `normal` | Durum makinesi ve ikili anomali metrikleri için |
| `accel_dc_removal` | False | Pencere başına ivme ortalaması çıkarımı |
| `extra` | `{}` | Deney kimliği, tohum, parametre/MAC, doğrulama F1, parite hatası vb. (`training/package_model.py`); v2'de `outputs`, `severity` (sınıflar, başlık, seçim sonuçları), `embedding_dim`, `params_onnx_after_bn_fold`, `tidl` |

Bilinmeyen anahtar içeren manifest reddedilir (`ModelManifest.load`).

### 3.3 Değerlendirme çıktıları (`evaluate.py`)

**`sonuc.json`** (resmî şema, tüm sayısal alanlar sayı):

| Alan | İçerik |
|---|---|
| `metrik_adi` | `"macro_f1"` |
| `metrik_degeri` | Kapalı küme argmax tahminlerinden macro F1 |
| `fps` | Örnek sayısı / çıkarım duvar saati süresi |
| `gecikme_ort_ms`, `gecikme_p95_ms` | Yalnızca model çıkarımı, batch 1, ısınma (10 pencere) sonrası |
| `ornek_sayisi` | Pencere sayısı |
| `ek_metrikler` | `accuracy`, `balanced_accuracy`, `weighted_f1`, `macro_precision`, `macro_recall`, `anomaly_precision`, `anomaly_recall`, `false_positive_rate`, `false_negative_rate`, `gecikme_p99_ms`, `gecikme_medyan_ms`, `peak_rss_mb`, `tidl_aktif` (1/0), `gecersiz_pencere_orani`, `bilinmeyen_orani`, `siddet_macro_f1`, `siddet_dogruluk`, `siddet_ornek_sayisi` (model `severity_logits` veriyorsa; yalnızca gerçek örnekler, etiket `grup` sütunundan), sınıf başına `f1_<sınıf>` ve `recall_<sınıf>` |

**`sonuc_meta.json`:** `tiny_aero_version`, `model_version`, `onnx_sha256`, `classes`, `backend`
(`BackendInfo`: `requested`, `active`, `session_providers`, `available_providers`, `fallback_reason`,
`onnxruntime_version`, `extra`), `severity` (şiddet karışıklık matrisi ve sınıf başına metrikler), `confusion_matrix`,
`per_class`, `latency`, `platform`, `note`.

**`tahminler.csv`:** `dosya_adi,gercek,tahmin,guven,gecerli,dogrulayici_bulgulari`.

### 3.4 JSONL kayıtları (`runtime.py`, `events.py`)

Her satır bir JSON nesnesidir; `kind` alanı türü verir.

| `kind` | Alanlar |
|---|---|
| `window` | `t_mono`, `source`, `predicted` (sınıf, `unknown` ya da `idle`), `confidence`, `probs` (sınıf→olasılık), `valid`, `issues`, `latency_ms` (yalnızca çıkarım), `backend`, `model_version`, `severity` (yalnızca `predicted == "abnormal_vibration"` iken: `class`, `p_window`, `p_smoothed`; aksi hâlde `null`) |
| `spectrum` | `t_mono`, `freq_edges` (49 kenar, Hz), `accel`, `gyro` (48 bant log10 güç), `dominant_hz_accel`, `dominant_hz_gyro`, `fs_hz`; en fazla 4 Hz (0,25 s'de bir) |
| `device` | `--baseline` verildiyse: `t_mono`, `state` (`DEVICE_ANOMALY` / `DEVICE_ANOMALY_END`); başlangıç kaydında ayrıca `feature_kind`, `score`, `threshold`, `top_features` |
| `health` | Saniyede bir `Monitor.snapshot()`: durum, sağlık skoru, eğilim; v2'de `severity` ve (taban varsa) `device_baseline` |
| `event` | `t_mono`, `t_wall`, `state`, `previous`, `label` (yalnızca ANOMALY/SUSPECTED_ANOMALY), `confidence`, `reason` |
| `summary` | `samples`, `windows`, `invalid_windows`, `peak_rss_mb`, `elapsed_s`, `infer_mean_ms`, `infer_p95_ms`, `infer_p99_ms`, `e2e_mean_ms`, `e2e_p95_ms`, `e2e_p99_ms` (yalnızca canlı/gerçek zamanlı), `dropped_out_of_order`, `window_resets`, `backend`, `model_version` |

`--log` verilmezse JSONL stdout'a, insan okunur durum satırı stderr'e yazılır.

## 4. Olay durum makinesi (`events.py`)

| Koşul (öncelik sırasıyla) | Sonuç |
|---|---|
| `valid=False` art arda `invalid_count` (2) kez | `SENSOR_INVALID` (model çıktısına güvenilmez) |
| `latency_ms > latency_budget_ms` | `DEGRADED`; bütçe = stride / örnekleme hızı (375 Hz, stride 32 → 85,3 ms, hesap) |
| `predicted == "unknown"` | `UNKNOWN` |
| `normal` | `NORMAL`; `ANOMALY`'den çıkış için art arda `exit_count` (3) normal pencere |
| Anomali sınıfı | 1. pencere `SUSPECTED_ANOMALY`, art arda `enter_count` (6; ADR-0016, önceden 2) → `ANOMALY` |

## 5. Backend politikası ([ADR-0005](adr/0005-backend-policy.md))

| `--backend` | Davranış |
|---|---|
| `tidl` | `TIDLExecutionProvider` yoksa, `model/tidl/` içinde `*.bin` yoksa ya da oturum TIDL'yi etkinleştirmezse `BackendUnavailable` ile durur |
| `cpu` | `CPUExecutionProvider` (geliştirme/referans) |
| `auto` | TIDL denenir; CPU'ya yalnızca `--allow-cpu-fallback` ile geçilir, neden stderr'e, `sonuc_meta.json` → `backend.fallback_reason`'a ve `ek_metrikler.tidl_aktif=0`'a yazılır |

`degerlendir.sh` varsayılanı `auto + --allow-cpu-fallback`; `TINY_AERO_BACKEND=tidl` ile katı mod.

## 6. Nerede ne çalışır (C7x ve ARM CPU)

| Aşama | İşlemci | Not |
|---|---|---|
| SPI okuma, `StreamWindower`, doğrulayıcı | ARM Cortex-A53 (CPU, Python) | |
| DC çıkarımı, normalizasyon, NCHW dönüşümü | CPU (numpy) | Model grafiğinin dışında |
| Conv(1×7)→ReLU→MaxPool(1,2) → Conv(1×5)→ReLU→MaxPool(1,2) → Conv(1×3)→ReLU → GAP → Flatten | **C7x/MMA** (TIDL alt grafı) | v1 derlemesinde (11_00_06_00) 11/11, v2'de 14/14 düğüm tek alt grafta (x86 derleyici raporu; gerçek O1'de TIDL günlüğüyle doğrulandı) |
| Gemm (96→3, sınıflandırma başı) | **C7x/MMA** | Aynı alt grafta; `--deny-op Gemm` yalnızca yedek seçenek ([`GEMSTONE_DEPLOYMENT.md`](GEMSTONE_DEPLOYMENT.md) §5) |
| Gemm (96→32) → ReLU → Gemm (32→3) (şiddet başı); `embedding` çıkışı (GAP) | **C7x/MMA** | v2: aynı alt grafta, toplam 14/14 düğüm (x86 derleyici raporu; gerçek O1'de doğrulandı) |
| softmax, `unknown` eşiği, boşta kapısı, `EventStateMachine`, sağlık katmanı, şiddet yumuşatma, cihaz tabanı skoru, spektrum, JSONL | CPU | |

Seçilen model TinyMotionNet-W (`training/tinymotionnet.py`; gövde `tmn-w-375hz-dcyf-v1`, repodaki paket
`tmn-w-375hz-dcyf-sev-v2`): girdi `[1,6,1,128]`, genişlikler 24-48-96, çekirdekler 7/5/3; BatchNorm dışa
aktarımda Conv'a katlanır, opset 11, statik şekil. Gövde + sınıflandırma 21.219 öğrenilebilir parametre (BN
katlandıktan sonra ONNX'te 21.051), 940.320 MAC; şiddet başlığıyla v2 ONNX'te 24.254 parametre, 943.488 MAC
(`model/manifest.json` → `extra`). Ablasyonlarda kullanılan standart varyant (16-32-64) 9795 parametredir.

## 7. Bellek ve sonlandırma

- Tüm akış tamponları sınırlıdır: `StreamWindower` (128 örnek), `RuntimeStats.infer_ms`/`e2e_ms`
  (10 000 değer), pano (`max_windows`, varsayılan 600).
- `StopFlag` SIGINT/SIGTERM'de döngüyü durdurur; sağlayıcılar `with` bloğuyla kapatılır, son olarak
  `summary` kaydı yazılır.

## Sistem sağlığı katmanı (`src/tiny_aero/monitor.py`)

`Monitor.process(t, x, rapor, kaynak)` her pencere için sırayla şunları çalıştırır: model (TIDL/CPU) → boşta
kapısı → olay durum makinesi → `HealthTracker` (sağlık skoru, eğilim, sağlık uyarısı (kademeli düşüş), jiroskop sapması) →
`NoveltyDetector` + `NoveltyMonitor` (bilinmeyen örüntü; geçerli, boşta olmayan ve darbe dışı pencerelerde) →
alarm girişinde `explain_window` → şiddet yumuşatma (`severity_logits` softmax'ı, 3 s zaman sabitli üstel
ortalama; yalnızca geçerli ve boşta olmayan pencerelerde güncellenir, yalnızca `abnormal_vibration` iken
raporlanır) → isteğe bağlı `DeviceAnomalyMonitor` (`--baseline`; bands özniteliklerinde Mahalanobis skoru,
4 ardışık pencereyle `DEVICE_ANOMALY`; sınıflandırıcının kararını değiştirmez). `run_stream` ayrıca 0,25 s'de
bir `spectrum` kaydı yazar. Çıktılar JSONL'e yazılır: `window`, `event`, `explanation`,
`health_event`, `novelty`, `device`, `spectrum`, saniyede bir `health` anlık görüntüsü ve `summary`. Bu katmanların hepsi ARM CPU'da
çalışır; yalnızca CNN hızlandırıcıdadır (derleyici raporuna göre). Açıklama, alarm girişinde 27 çıkarım yapar
(1 + 6 + 2 + 5 bant + 13 zaman). Kalibrasyon dosyaları:
`model/health_calibration.json` (eğitim uçuşları) ve `model/ood.json` (eğitim pencereleri, ONNX SHA256'ya bağlı).
