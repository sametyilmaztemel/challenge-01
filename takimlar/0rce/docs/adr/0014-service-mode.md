# ADR-0014: Ürün modu: sürekli çalışan servis, MAVLink telemetrisi, kalite kapısı

- Durum: Kabul, uygulandı (geliştirme makinesi ve ARM64 konteynerde doğrulandı; kartta çalıştırılmadı)
- Tarih: 2026-12-11
- İlgili: [ADR-0001](0001-runtime-python-numpy-ort.md), [ADR-0005](0005-backend-policy.md),
  [ADR-0013](0013-remote-board-demo.md)

## Bağlam

`live` komutu bir demo ve doğrulama aracıdır. Bir makinede ya da araçta haftalarca gözetimsiz çalışacak bir
ürün daha fazlasını ister:
- açılışta kendiliğinden başlama;
- sınırlı disk kullanımı;
- sensör ya da veri yolu hatasından sonra kendini toparlama;
- izlenebilir durum bilgisi;
- uçuş kontrolcüsü ve yer istasyonu gibi araç sistemleriyle konuşabilme.

Bunların hiçbiri jüri değerlendirmesini (`degerlendir.sh`, `model/`) etkilememelidir.

## Karar

1. **`python -m tiny_aero serve --config <json>`** (`src/tiny_aero/service.py`). `live` ile aynı boru hattını
   kullanır, üstüne şunları ekler:
   - **Yapılandırma:** JSON biçiminde (yalnızca standart kütüphane, [`deploy/config.example.json`](../../deploy/config.example.json)).
     Bilinmeyen anahtarlar ve yanlış türler açık hata verir; pano yalnızca loopback adresinde açılabilir.
   - **Kayıt döndürme:** JSONL boyutla döndürülür (`log_max_mb`, `log_keep`). Pano döndürmeyi inode
     değişikliğinden fark eder.
   - **Otomatik toparlanma:** sensör ya da veri yolu hatası çalışmayı bitirir ve `service`/`run_error` kaydı
     yazılır; sensör ve model artan bekleme süreleriyle (`restart_backoff_s`) yeniden açılır. 60 s'den uzun
     sağlıklı bir çalışma bekleme süresini sıfırlar. `max_restarts` sınırına ulaşılırsa çıkış kodu 1 olur ve
     systemd devralır.
   - **`status.json`:** atomik yazılır; durum, sağlık, çalışma süresi, yeniden başlatma sayısı, arka uç, son
     hata içerir.
   - **Kapanış:** SIGTERM/SIGINT ile temiz kapanır (çıkış kodu 0, `stop` kaydı).
   - **Boşta penceresi:** kural tabanlı boşta kapısının ürettiği `idle` pencereleri, durum ve telemetride
     "anomali olasılığı 0" olarak raporlanır. Sınıflandırıcının hareketsiz karttaki ham olasılığı dışarı
     sızmaz (LIMITATIONS, madde 3).
2. **systemd** ([`deploy/tiny-aero.service`](../../deploy/tiny-aero.service),
   [`deploy/install_service.sh`](../../deploy/install_service.sh)):
   - `Restart=on-failure`, `NoNewPrivileges`, `ProtectHome=read-only`, `PrivateTmp`.
   - TIDL root ister; satıcı ortam dosyası `bash -c` içinde yüklenir.
   - **Yalnızca kendi kartında kurulur.** Organizatörün paylaşılan uzaktan erişim kartlarında sistem
     değişikliği yasaktır.
3. **MAVLink v2 telemetrisi** ([`src/tiny_aero/mavlink_out.py`](../../src/tiny_aero/mavlink_out.py),
   isteğe bağlı, varsayılan kapalı). Yalnızca standart kütüphane ve yalnızca giden UDP kullanır; yalnızca
   yapılandırılmış hedefe gönderir. Pasiftir: hiçbir komut göndermez.
   - HEARTBEAT 1 Hz (`MAV_TYPE_ONBOARD_CONTROLLER`; ANOMALY'de `MAV_STATE_CRITICAL`).
   - NAMED_VALUE_FLOAT en fazla `rate_hz`: `TA_HLTH`, `TA_PANOM`, `TA_STATE`, `TA_DEV`, `TA_SEV`.
   - STATUSTEXT yalnızca durum değiştiğinde.
   - Çerçeveler pymavlink 2.4.50 ile **bayt bayt aynı**dır (yalnızca test bağımlılığı). Gerçek UDP üzerinden
     pymavlink ile çözümlenerek test edildi.
4. **Yerel kalite kapısı** ([`scripts/quality_gate.sh`](../../scripts/quality_gate.sh)). Kök dizindeki resmî
   iş akışlarına dokunmamak gerektiği için denetimler takım klasöründe çalışır:
   - pytest, ruff;
   - kabuk sözdizimi, JSON geçerliliği;
   - resmî `kontrol.py`;
   - gizlilik ve sır taraması (ev dizini yolları, özel IP'ler, anahtar/token kalıpları);
   - model bütünlüğü (manifest ↔ ONNX ↔ TIDL SHA256);
   - commit mesajlarında ortak-yazar satırı.

## Doğrulama

- `tests/test_service.py` (22):
  - yapılandırma doğrulaması;
  - döndürmede satırların bozulmaması;
  - simüle veri yolu hatasından sonra kendiliğinden toparlanma (1 yeniden başlatma, ardından yeni çalışma);
  - `max_restarts` sonrası çıkış kodu 1;
  - boşta penceresinde anomali olasılığının 0 olması;
  - servisten MAVLink'e UDP üzerinden uçtan uca test (pymavlink çözümlemesi).
- `tests/test_mavlink.py` (26): bayt düzeyinde eşlik, CRC, kırpma, hız sınırı, durum mesajları, hata sayımı.
- ARM64 Ubuntu 22.04 / Python 3.10 konteyneri, kuru çalıştırma (simüle IMU, CPU), 15 s:
  - 15 HEARTBEAT (1 Hz), 171 NAMED_VALUE_FLOAT, 1 STATUSTEXT;
  - pano kaynağı CANLI göstermedi (`dryrun-sim:`);
  - SIGTERM ile çıkış kodu 0 ve son `status.json` → `STOPPED`.

## Bağımsız inceleme sonrası düzeltmeler (2026-12-11)

İnceleme 21 gerçek sorun doğruladı; hepsi düzeltildi ve teste bağlandı:
- **Kapanış:** SIGTERM, hiç pencere tamamlanmasa bile (takılan sensör iş parçacığı) uygulanır. Ayrı bir izleyici
  iş parçacığı kaynağı durdurur ve `run_stream` her örnekte durma bayrağını denetler.
- **Kayıt hatası:** disk dolu ya da salt okunur bağlama servisi düşürmez. Kayıt yazıcısı hata fırlatmaz,
  kaybolan kayıtları sayar ve dosyayı yeniden açar.
- **Yapılandırma:** katı tür denetimi var (bool/int/str ayrımı, aralıklar). MAVLink hedefi IP olmalıdır
  (çalışma anında DNS sorgusu yapılmaz). Taban dosyası mevcut olmalıdır.
- **Kesinti sırasında durum:** servis düzeyindeki durum `RESTARTING` olarak raporlanır (olay durum
  makinesinin `DEGRADED` durumuyla karışmaz). Eski sağlık ve olasılık değerleri temizlenir. Bekleme süresince
  `status.json` ve MAVLink heartbeat'i güncel kalır; `status.json` MAVLink gönderim ve hata sayaçlarını içerir.
- **MAVLink:**
  - STATUSTEXT 2 s'de en fazla bir kez gönderilir ve titreşen durumlar birleştirilir; yükselişler (ANOMALY,
    SENSOR_INVALID, RESTARTING, STOPPED) beklemeden gider.
  - `TA_SEV` ve `TA_DEV` için "yok" değeri −1 olarak açıkça gönderilir (yer istasyonu son değeri tutar).
  - SENSOR_INVALID, DEGRADED ve RESTARTING heartbeat'te `MAV_STATE_CRITICAL` olarak bildirilir.
  - Kesinti ve kapanış, pencere akmadığı durumda da duyurulur.
- **Pano:** kayıt döndürüldüğünde eski dosyanın son satırları okunur, görünüm sıfırlanmaz.
- **systemd:** yapılandırma hatası (çıkış kodu 2) ya da vazgeçme (çıkış kodu 1) durumunda yeniden başlatmaz.
  Yollar `Environment=` üzerinden tırnaklı aktarılır; desteklenmeyen karakter içeren yollar reddedilir.
  Yeniden kurulum değişiklikleri hemen uygular.
- **Kalite kapısı:** henüz commit'lenmemiş dosyaları da tarar; git yoksa grep'e döner ve git hatalarını
  "temiz" diye saymaz.

## Ek: canlılık zamanlayıcısı, modelin tek açılışı, sensör sayaçları (WP-4, 2026-12-11)

- **Canlılık zamanlayıcısı:** ayrı bir iş parçacığı `status.json` dosyasını her `status_every_s` saniyede
  yazar; pencere tamamlanmasa da (boşluklar pencereleyiciyi sıfırlıyorsa ya da sensör iş parçacığı takılmışsa)
  dosya güncel kalır. `status.json` son pencereden bu yana geçen süreyi `last_window_age_s` alanında ve
  `stalled` bayrağını içerir. Süre `stall_after_s` değerini (varsayılan 5 s) aşınca durum `STALLED` olur,
  günlüğe `stalled` kaydı düşer ve MAVLink'e bildirilir (`MAV_STATE_CRITICAL`). Süre `stall_restart_s`
  değerini (varsayılan 30 s; 0 = hiçbir zaman) aşarsa sensör çalıştırması durdurulur ve olağan yeniden
  başlatma/bekleme yolu sensörü yeniden açar. Pencereler yeniden gelince `recovered` kaydı yazılır.
- **Model bir kez açılır:** model (TIDL yoklaması ve oturumu) yeniden başlatma döngüsünün dışında bir kez
  açılır; sensör ya da veri yolu hatasında aynı model kullanılmaya devam eder. Yalnızca modelin kendisi hata
  verdiğinde eski oturum açıkça bırakılır (`gc.collect()`) ve model yeniden açılır (`run_error` kaydında
  `model_reopen`). Açılıştan önce durum `OPENING_MODEL` olarak yazılır; uzun bir soğuk TIDL yoklaması
  sırasında da `status.json` güncellenir.
- **Yoklama zaman aşımı:** `probe_timeout_s` anahtarı (varsayılan 180 s) servisin TIDL yoklama süresidir;
  `--probe-timeout` ile de verilebilir. Diğer komutlarda `--probe-timeout` varsayılanı 20 s'dir. İki istisna
  vardır: `serve` (180 s, soğuk açılışta güvenilir yeniden başlatma için) ve jüri yolu `evaluate`
  (180 s, değerlendirme davranışı değişmesin diye).
- **Sensör sayaçları:** `sensor_stats` (`samples`, `dropped`, `read_errors`, `late`, `duplicates`,
  `queue_overflow`) her `health` kaydında, `summary` kaydında ve `status.json` içinde yer alır.
  `duplicates`, sürücünün `INT_STATUS_1` veri-hazır bitini okuyup yeni veri gelmemişse ya da veri bloğu bir
  öncekinin aynısıysa saydığı bayat okumalardır. Bu okuma kartta henüz denenmedi; yalnızca saat kayması
  simülasyonunda (çip 374 Hz, yoklama 375 Hz) sıfırdan büyük sayıldığı test edildi.
- **Kimlik kaydı:** günlüklerde makine adı yazılmaz; yalnızca adın kısa SHA-256 özeti (`host_id`) yazılır.

## Sınırlamalar

- Servis, systemd birimi ve MAVLink gerçek O1'de, gerçek bir uçuş kontrolcüsü ya da yer istasyonuyla
  denenmedi. QGroundControl ve Mission Planner'daki görünüm doğrulanmadı.
- MAVLink'i bir uçuş kontrolcüsüne seri hatla iletmek (MAVLink yönlendirici, yardımcı bilgisayar portu) bu
  kapsamın dışındadır.
