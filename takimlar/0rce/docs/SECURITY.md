# Güvenlik

Son güncelleme: 2026-12-11. Kapsam: kartta çalışan kod (`src/tiny_aero/`, `degerlendir.sh`), eğitim ve
derleme betikleri (`training/`), yardımcı betikler (`scripts/`). İlgili: [`ARCHITECTURE.md`](ARCHITECTURE.md),
[`TESTING.md`](TESTING.md), [`COMPETITION_COMPLIANCE.md`](COMPETITION_COMPLIANCE.md) §4.

## 1. Tehdit modeli (kısa)

| Girdi | Güvenilirlik | Risk |
|---|---|---|
| `test-seti/` (CSV, `etiketler.csv`, `siniflar.txt`) | Repoda, ama değerlendirme ortamında değiştirilmiş olabilir | Bozuk/dev dosya, yol geçişi, etiket kurcalama |
| `model/` (manifest, ONNX, TIDL artefaktları) | Repoda | Değiştirilmiş model, artefakt dizininin dışarı işaret etmesi |
| Canlı sensör (`/dev/spidev0.3`) | Fiziksel | Bozuk/ölü veri yolu, doyma, zaman boşluğu |
| Oynatılan CSV | Kullanıcı verisi | Bozuk biçim, aşırı boyut |
| Eğitim checkpoint'leri (`runs/*/best.pt`) | Yalnızca takımın kendi ürettiği | Pickle ile kod çalıştırma |
| Ham UAV-FD `.mat` dosyaları (Zenodo) | Dış kaynak, geliştirme makinesi | Bozuk/değiştirilmiş veri; `prepare_data` boyut + MD5 + SHA256 denetler (`training/configs/uavfd_files.json`) |
| DronePropA alt kümesi (Mendeley Data, ZIP aralık indirmesi) | Dış kaynak, geliştirme makinesi | Bozuk/şişirilmiş sıkıştırılmış akış; boyut sınırlı açma + CRC32 (§6) |

## 2. Girdi doğrulama ve boyut sınırları

| Denetim | Yer | Davranış |
|---|---|---|
| CSV boyutu | `io_csv.py`, `MAX_CSV_BYTES` | 64 MiB üstü dosya reddedilir |
| CSV satır sayısı | `read_imu_csv(max_rows=2_000_000)` | Aşılırsa `CsvFormatError` |
| CSV biçimi | `read_imu_csv` | Başlık tam olarak `t,ax,ay,az,gx,gy,gz`; sütun sayısı ve sayısal değer satır satır denetlenir |
| Sonlu olmayan değer | `validate_window` (`non_finite`), `to_input_tensor` öncesi `np.nan_to_num` | Pencere geçersiz işaretlenir; modele NaN/Inf girmez |
| Fiziksel olmayan değer | `ValidatorConfig.accel_impossible`, `gyro_impossible` | `impossible_value` → sert bulgu |
| Pencere şekli | `validate_window` | `[N,6]` değilse `bad_shape` |
| Etiket aralığı | `load_test_set` | `sinif_no` 0..C−1 dışında → `TestSetError` |
| Sınıf ve hız eşleşmesi | `evaluate` | `siniflar.txt` ≠ manifest sınıfları ya da `ornekleme_hz` ≠ `sample_rate_hz` → hata |
| Test örneği bütünlüğü | `evaluate(verify_checksums=True)` | `etiketler.csv` → `sha256` uyuşmazsa `TestSetError` (yalnızca `--no-checksum` ile kapatılır) |
| Manifest | `ModelManifest.load` / `validate` | Bilinmeyen anahtar, yanlış kanal sırası, `std ≤ 0`, şekil uyuşmazlığı reddedilir |
| SPI parametreleri | `Icm20948Provider` | `speed_hz` (0, 7 MHz] dışında `ValueError`; ardışık 10 okuma hatasında `SensorError` |

## 3. Yol geçişi korumaları

- `etiketler.csv` → `dosya_adi` yalın dosya adı olmalı (`Path(name).name == name`, boş/`.`/`..` değil);
  çözümlenmiş yol `ornekler/` altında kalmalı (`is_relative_to`). Test: `test_evaluate_rejects_path_traversal`.
- `manifest.onnx_file` yalın dosya adı olmalı (`ModelManifest.validate`).
- `manifest.tidl_artifacts_dir` çözümlendikten sonra `model/` altında kalmalı; değilse `ModelIntegrityError`
  (`inference.py`, `_tidl_session`).
- Pano yalnızca sabit yolları sunar (`/`, `/index.html`, `/api/state`, `/api/stream`); diğer her yol 404,
  `GET` dışı yöntemler 405 (`dashboard/server.py`). Test: `test_traversal_and_methods`.

## 4. Model bütünlüğü

- `OnnxModel` ONNX dosyasının SHA256'sını `manifest.onnx_sha256` ile karşılaştırır; uyuşmazlıkta oturum
  açılmadan `ModelIntegrityError` (test: `test_backend_policy`).
- Paketleme (`training/package_model.py`) ONNX'i yazdıktan sonra PyTorch ile parite denetler
  (`max_abs > 1e-4` → durur) ve özeti manifeste yazar.
- TIDL artefaktları `compile_report.json` içinde SHA256'larıyla ve kaynak ONNX özetiyle (`onnx_sha256`)
  kaydedilir; karta kopyalamadan önce manifestle eşleştirilir ([`GEMSTONE_DEPLOYMENT.md`](GEMSTONE_DEPLOYMENT.md) §2).
- Derleme imajı `ubuntu:22.04` özetine (digest) sabitlenir; TI wheel'i ve `tidl_tools.tar.gz` SHA256 ile
  doğrulanır (`training/tidl/Dockerfile`).

## 5. Seri hâle getirme (pickle)

- Kartta çalışan kod pickle kullanmaz: girdiler CSV, JSON ve ONNX'tir.
- `np.load(..., allow_pickle=False)`: `training/train.py`, `training/baselines.py`
  (`training/package_model.py` numpy varsayılanına, yani `allow_pickle=False`'a dayanır).
- `torch.load(..., weights_only=False)` yalnızca **takımın kendi ürettiği** checkpoint'ler için, yalnızca
  geliştirme makinesinde kullanılır. Tam liste (`grep -rn "weights_only=False" training src scripts`,
  2026-12-11): `training/train.py:200`, `training/package_model.py:38`, `training/robustness.py:38`,
  `training/export_onnx.py:83`, `training/finetune_device.py:105`, `training/severity.py:118` ve `:398`
  (`chosen_head.pt`), `training/device_update.py:58` ve `:62` (taban + baş checkpoint'i). `src/` ve
  `scripts/` içinde `torch.load` yoktur. Güvenilmeyen kaynaktan gelen `.pt` dosyası bu betiklere verilmez;
  `*.pt` repoya girmez (`.gitignore`).

## 6. Ağ

- Çıkarım sırasında ağ kullanılmaz. Değerlendirme kodu (`evaluate`, `inference`, `runtime`, `sensors`) ağ
  kitaplığı içe aktarmaz; `olcum/calistir.py` `degerlendir.sh`'ı `unshare --net` ile ağsız çalıştırır.
- Ağ bileşenleri isteğe bağlı pano ve (aşağıda) MAVLink telemetrisidir. Pano (`src/tiny_aero/dashboard/`, `http.server`): varsayılan olarak
  yalnızca loopback arayüzüne bağlanır, salt okunurdur, tek statik sayfa sunar, `Content-Security-Policy` ve
  `X-Content-Type-Options: nosniff` başlıkları gönderir; değerlendirme boru hattında kullanılmaz.
  Uzaktan izleme SSH tüneliyle yapılır (`ssh -L 8765:127.0.0.1:8765`); pano bu yüzden tünel dostu ve sınırlıdır:
  her isteğin soket zaman aşımı 10 s; sayfa `/api/state`'i zincirleme `setTimeout` ile sorar (aynı anda tek
  istek, takılan istek 8 s'de iptal); `/api/state` geçmişi kırpar (en çok 150 pencere, 60 spektrum karesi, 150
  sağlık noktası, 40 durum geçişi, sağlık/örüntü/cihaz olaylarından toplamda en yeni 40 satır, yalnızca sayfanın
  okuduğu alanlar, neden metni ≤120 karakter) ve istemci izin verirse gzip ile sıkıştırılır; `/api/stream` (SSE) en
  çok 2 eşzamanlı akış ve akış başına 300 s ile sınırlıdır (fazlası 503). Sayfa dış kaynak (CDN, yazı tipi)
  yüklemez. Testler: `test_payload_small_for_120s_synthetic_log` (120 s sentetik günlükte bir güncelleme
  < 60 KB), `test_payload_small_with_every_list_at_cap` (her liste dolu, uzun kayıtlar), `test_payload_small_for_real_board_log`,
  `test_timeouts_and_stream_caps`, `test_stream_ends_after_max_duration`, `test_only_onboard_sensor_is_live`,
  `test_finished_or_stale_board_log_is_not_live`, `test_real_board_log_replay_not_live` (bitmiş ya da bayat kart
  kaydı `LIVE` görünmez).
- İsteğe bağlı MAVLink telemetrisi (`mavlink_out.py`, varsayılan kapalı) yalnızca yapılandırılmış tek hedefe
  **giden** UDP paketi gönderir, hiçbir paket dinlemez ve hiçbir komut göndermez (pasif). Servis panosu da
  yapılandırma düzeyinde loopback dışına açılamaz (`service.load_config` reddeder).
- systemd birimi `NoNewPrivileges`, `ProtectHome=read-only`, `PrivateTmp` ile çalışır; TIDL root gerektirdiği
  için kullanıcı root'tur. Kaynak sınırı ve dosya sistemi kısıtı henüz yoktur: hizmetteki bir hata `/` altında
  her yere yazabilir. Önerilen sertleştirme (kartta denenmedi, bu yüzden birimde yorum satırı olarak duruyor):
  `ProtectSystem=strict` + `ReadWritePaths=/var/log/tiny-aero`, `RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6`,
  `ProtectKernelTunables=yes`, `ProtectKernelModules=yes`, `LockPersonality=yes`, `MemoryMax=512M`.
  Etkinleştirmeden önce kartta TIDL'in hangi `/dev` düğümlerine ve yazılabilir yollara ihtiyaç duyduğu
  (ör. `dma_heap`, `rpmsg`) denetlenmelidir; `DevicePolicy` ancak bundan sonra eklenir.
- Dış veri indiricisi `training/external/fetch_dronepropa.py` yalnızca geliştirme makinesinde, elle çalıştırılır;
  sabit tek uç noktaya (Mendeley Data, ADR-0018) HTTPS ile bağlanır, ZIP'in yalnızca ön kayıtlı üyelerini HTTP
  aralık istekleriyle alır. Her üye `zlib.decompressobj(...).decompress(veri, usize+1)` ile **boyut sınırlı**
  açılır, sonra boyut ve CRC32 merkezî dizindeki değerlerle karşılaştırılır; uyuşmazlıkta dosya yazılmaz. Dosya
  adı `Path(name).name` ile yalınlaştırılır ve çıktı repo dışındaki veri klasörüne yazılır. Kart kodu bu modülü
  içe aktarmaz.
- `requirements.txt` boştur; kurulumda paket indirilmez ([ADR-0001](adr/0001-runtime-python-numpy-ort.md)).
- Geliştirme konteynerleri ağsız çalışır: TIDL derleme/emülasyon `--network=none`, ARM64 doğrulama
  `--network none` ve repo salt okunur bağlanır.

## 7. Gizli bilgi ve kişisel veri

- `scripts/quality_gate.sh` takım klasöründeki izlenen ve izlenmeyen (`.gitignore` dışı) dosyaları ev dizini
  yolları, RFC 1918 özel IP'ler, CGNAT 100.64/10, `*.ts.net` adları, e-posta adresleri (yalnızca
  düzenleyicinin herkese açık destek adresi ve GitHub noreply adresleri hariç) ve anahtar/belirteç kalıpları için
  tarar. Tarama, depo köküne göre göreli yolu (`takimlar/0rce`) kullanır ve yol hiçbir dosyayla eşleşmezse hata
  verir (öz-denetim). 2026-12-11'e kadar kapı yalnızca klasör adını (`0rce`) kullandığı için bu tarama ve
  ortak-yazar denetimi hiçbir dosyaya/commit'e bakmıyordu; düzeltildi, `tests/test_quality_gate.py` bunu sınar.
  Testlerde örnek adres olarak TEST-NET (RFC 5737, `192.0.2.x`) kullanılır.
- Commit üst verisi: önceki commit'lerin yazar alanında gerçek ad bulunur (dosyalarda yoktur). Gelecek
  commit'ler için depo yerelinde `git config user.name <takma ad>` ayarı önerilir; yayımlanmış geçmişin yeniden
  yazılması depo sahibinin kararıdır ve yarışma için gerekli değildir.
- `python3 olcum/kontrol.py --takim 0rce` her dosyada GitHub/HuggingFace belirteci, AWS anahtarı,
  `sk-` önekli API anahtarı, Kaggle anahtarı ve özel anahtar bloklarını tarar (`GIZLI_BILGILER`); aynı
  denetim fork'ta GitHub Actions ile her commit'te çalışır.
- Uzak makineler betiklere ortam değişkeniyle verilen ssh takma adlarıyla bildirilir (`TIDL_HOST`,
  `ARM64_HOST`); ana makine adı, adres, kullanıcı adı repoda tutulmaz ([`INFRASTRUCTURE.md`](INFRASTRUCTURE.md)).
- Uzaktan erişim bağlantı bilgileri repoya eklenmez (şartname md. 4). Veri yalnızca İHA telemetrisidir;
  kişisel veri içermez.

## 8. Sinyaller, kaynaklar ve donanım

- `StopFlag` SIGINT ve SIGTERM'i yakalar; akış döngüsü bir sonraki örnekte durur, sağlayıcı `with` bloğuyla
  kapatılır, `summary` kaydı yazılır. Sağlayıcıların beklemeleri `stop_event.wait` ile kesilebilir.
- Bellek sınırlıdır: `StreamWindower` 128 örnek, `RuntimeStats` gecikme geçmişi 10 000 değer, pano
  `max_windows` (600) ve 1 MiB satır sınırı.
- ICM-20948 sürücüsü yalnızca IMU yazmaçlarına yazar; manyetometreye (yardımcı I2C) dokunmaz.
- TIDL root yetkisi ister (`olcum/README.md`); root kabuk yalnızca değerlendirme ve canlı çalıştırma için
  açılır, kart sistem paketleri değiştirilmez.

## 9. Bilinen açıklar

- `--no-checksum` test seti bütünlük denetimini kapatır; yalnızca geliştirme içindir, `degerlendir.sh`
  kullanmaz.
- `SensorSample.valid` bitleri pencere doğrulayıcısında kullanılmıyor; doyma pencere düzeyinde eşikle
  ayrıca tespit ediliyor (`ValidatorConfig.accel_limit`).
- Kart üzerinde izinler (`/dev/spidev0.3`) ve root gereksinimi doğrulanmadı ([`SENSOR_INTEGRATION.md`](SENSOR_INTEGRATION.md) S5).
