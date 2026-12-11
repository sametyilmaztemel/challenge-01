# T3 Gemstone O1 üzerinde kurulum ve çalıştırma

Son güncelleme: 2026-12-11.

> **Durum: GERÇEK O1'DE ÇALIŞTIRILDI (2026-12-11, organizatörün uzaktan erişim kartı).** Resmî `calistir.py`
> TIDL etkinken **basarili** verdi (macro F1 0,9499, `tidl_aktif` 1); kart ölçümlerinin tamamı ve olumsuz
> bulgular [`benchmarks/o1_2026-12-11/README.md`](../benchmarks/o1_2026-12-11/README.md)'dedir. Bu belgedeki
> diğer komutlar (kendi kartında servis kurulumu gibi) kodun ve resmî belgelerin okunmasıyla yazılmıştır;
> kartta denenmemiş olanlar ayrıca belirtilir.

Gerçek O1'de öğrenilen, olumsuz olanlar dahil (aynı kaynak):
- Bu küçük modelde TIDL CPU'dan **hızlı değil**: model tek başına ortalama 1,37 ms (TIDL) ↔ 1,06 ms (CPU, 1 iş
  parçacığı) (o1 README §2). CPU yükünü de azaltmıyor: canlı izlemede süreç tek çekirdeğin %44,1'ini (TIDL) ↔ %40,9'unu
  (CPU) kullandı (`cpu_kullanimi.json`). Hız ya da CPU kazancı iddia edilmez.
- 15 dk TIDL dayanıklılık testinde pencerelerin %2,4'ü `timestamp_gap` ile geçersiz sayıldı (etkin hız
  372,0 Hz); neden, sensörün donanım FIFO'su yerine zamanlayıcıyla tek tek okunması. Yanlış alarm 0 (o1 README §9).

İlgili belgeler: [`ARCHITECTURE.md`](ARCHITECTURE.md), [`SENSOR_INTEGRATION.md`](SENSOR_INTEGRATION.md),
[`DEMO_GUIDE.md`](DEMO_GUIDE.md), [`SUBMISSION_CHECKLIST.md`](SUBMISSION_CHECKLIST.md),
[`INFRASTRUCTURE.md`](INFRASTRUCTURE.md).

## 1. Referans ortamın hazırlanması

Kaynak: docs.t3gemstone.org yarışma "Görev" sayfası, "Referans ortam" bölümü (2026-12-09'da okundu) ve
referans repo README'si.

| Adım | İşlem |
|---|---|
| 1 | Gem-Imager ile O1 eMMC'sine **T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04)** yazılır; kart seri konsol ya da SSH ile açılır ve internete bağlanır |
| 2 | `sudo apt update && sudo apt install t3-gem-o1-edgeai git` (referans: `t3-gem-o1-edgeai` **11.0**) |
| 3 | `/boot/uEnv.txt` içindeki `overlays=` satırının sonuna boşlukla `k3-am67a-t3-gem-o1-edgeai-apps.dtbo` eklenir; `sudo reboot` |
| 4 | Doğrulama (aşağıda) |
| 5 | Fork klonlanır: `git clone https://github.com/<kullanici-adi>/<fork-adi>.git && cd <fork-adi>` |

Doğrulama:

```bash
sudo su
source /opt/t3-edgeai-env          # "SDK: 11_00_00" yazmalı
python3 -c "import onnxruntime as ort; print(ort.get_available_providers())"   # TIDLExecutionProvider içermeli
python3 -c "import numpy; print(numpy.__version__)"                          # ADR-0001 varsayımı (BLOCKERS B4)
```

Kartın imajı, overlay'leri ve sistem paketleri bu adımlar dışında değiştirilmez (şartname md. 4).

**Uzaktan erişim kartları** (Uzaktan Erişim sayfası, forum /t/984, /t/1049; ilk oturum 2026-12-11):
- Erişim SSH ya da web arayüzündeki terminal/uzak masaüstüyle sağlanır; randevu platformundan oturum alınır.
- `/home` oturumlar arasında korunur (en fazla 2 GB); `/home` dışı (kurulan paketler dahil) her oturumda silinir.
  Repo `/home` altında klonlanır (organizatör e-postası, 2026-12-11; [DEMO_GUIDE.md](DEMO_GUIDE.md)).
- Laboratuvar imajında `t3-gem-o1-edgeai` **yoktur**. Paketi kurup yeniden başlatmak kural ihlali değildir.
  2026-12-11'de `apt` ile 11.0-3 kuruldu; paket `edgeai-apps` overlay'ini kendisi ekledi (yukarıdaki adım 3
  elle yapılmadı). Kurulumdan sonra TIDL "Create state function failed" ile açılmadı (remoteproc'lar
  çevrimdışı); **bir** yeniden başlatmadan sonra çalıştı ve paket randevu sonuna kadar kaldı. Bu yüzden
  kurulum + yeniden başlatma her randevuda tekrarlanır: `sudo bash scripts/remote_session.sh --setup` (§1b).
- `/dev/spidev0.3` `root:spi 660`'tır (`benchmarks/o1_2026-12-11/oturum_olcumleri_r2/on_kontrol.txt`); oturum
  kullanıcısı `spi` grubunda olduğu için IMU `sudo` olmadan okundu (operatör gözlemi). TIDL `sudo` ve `source /opt/t3-edgeai-env` ister;
  ortam dosyası tanımsız değişkenlere başvurabildiği için `set -u` açık kabuklarda önce `set +u` verilir.
- Kartlara takıma özel çevre birimi bağlanmaz; kart üstü IMU kullanılır. Demo akışı: [DEMO_GUIDE.md](DEMO_GUIDE.md) §0.
- Bağlantı bilgileri repoya ya da sohbete yazılmaz. Terminal çıktısı organizatörce kaydedilir.

## 1b. Uzaktan erişim randevusu: kurulum ve bir saatlik akış

Kurulum her randevunun başında:
```bash
cd ~/challenge-01/takimlar/0rce && git pull
sudo bash scripts/remote_session.sh --setup
#   paket yoksa: DEBIAN_FRONTEND=noninteractive apt-get install -y t3-gem-o1-edgeai (~5 dk, indirme dahil)
#   ardından model/ ile TIDL denemesi (çalışma zamanıyla aynı yükleyici, ayrı süreçte)
#   çıkış 0 "HAZIR"  |  10 "YENİDEN BAŞLATMA GEREKLİ"  |  1 hata
sudo systemctl reboot                          # yalnızca kod 10 ise; betik kendisi yeniden başlatmaz
sudo bash scripts/remote_session.sh --setup    # yeniden bağlandıktan sonra: "HAZIR" beklenir
```
Yeniden başlatma kararı: paket bu çalıştırmada kurulduysa, `/sys/class/remoteproc/*/state` içinde
`offline` varsa ya da deneme çıktısında "Create state function failed" geçiyorsa. Hiçbiri yoksa betik kod 1
ile durur (§6). Betik yeniden başlatma istediği açılışın `boot_id` değerini `.setup_reboot_requested`
dosyasına yazar; yeniden başlatmadan sonra TIDL yine açılmazsa ikinci kez yeniden başlatma istemez, "yeniden
başlatma zaten yapıldı" yazıp kod 1 ile durur (§6). "HAZIR" bu dosyayı siler. Paket yokken varsayılan çalıştırma (`sudo bash scripts/remote_session.sh`) ölçüme başlamadan
durur ve `--setup`'ı gösterir. Kart dışında `bash scripts/remote_session.sh --dry-run --setup` aynı adımı `apt`
çalıştırmadan, root istemeden ve modeli yalnızca CPU'da açarak prova eder.

Bir saatlik randevu (ayrıntılı tablo, yedek yollar, çekim yöntemi, video açıklaması ve SSH anahtarı notu
[DEMO_GUIDE.md](DEMO_GUIDE.md) §0.1–0.5'te; önce çekim, sonra ölçüm). Kurulum, yeniden başlatma ve ölçüm
paketi süreleri 2026-12-11 oturumundandır; `--prepare` ve çekim süreleri betik ayarlarından gelir, kartta
henüz ölçülmedi. Ölçüm paketinin süresi kayıttan çıkarılır: prova adımı betiğin
145. saniyesinde başladı (`benchmarks/o1_2026-12-11/oturum_olcumleri_r2/rehearsal.txt`), üstüne 30 s öğrenme +
75 s canlı izleme + paketleme ≈ 4,5 dk. Paket kurulumu ve yeniden başlatma süreleri operatör gözlemidir.

| Dakika | Adım |
|---|---|
| 0–3 | Bağlan, `git pull` |
| 3–11 | `--setup` → `sudo systemctl reboot` → yeniden bağlan → `--setup` ("HAZIR") (~8 dk) |
| 11–13 | Kamera dışı hazırlık: `sudo bash scripts/demo_remote.sh --prepare` (TIDL denemesi, öz-test kuralı, 30 s dinlenme öğrenmesi, pano arka planda) → `READY` |
| 13–28 | Demo çekimi: kayıt başlar → `sudo bash scripts/demo_remote.sh --show --auto-stimulus` (~60 s) → kayıt durur; pano `ssh -L 8765:127.0.0.1:8765` tüneliyle. TIDL yoksa yalnızca `--prepare --cpu` (büyük CPU bandı) |
| 28–34 | Zaman varsa ölçüm paketi: `--stop`, sonra `sudo bash scripts/remote_session.sh` (~4,5 dk): `board_day.sh` + otomatik prova + `.tar.gz` |
| 34–48 | İsteğe bağlı ölçüm: FIFO okuma modu eklendiyse 15 dk dayanıklılık testi (DEMO_GUIDE §0.4) |
| 48–52 | Sonuçları al: `benchmarks/o1_<tarih>/demo_cekim/` (çekim kayıtları, `/home`'da kalır) ve yazdırılan `scp ...tar.gz` komutu (paket `/tmp`'de, randevu sonunda silinir) |
| 52–55 | Temizlik: `sudo bash scripts/demo_remote.sh --stop`, canlı süreç kalmadığını denetle; **son 5 dk organizatöre ayrılmıştır** |

Notlar:
- `calistir.py` çıktı klasörü takım klasörünün dışında olmalıdır: içeride olunca resmî betik takım klasörünü
  kopyalarken çıktıyı kendi içine kopyaladı ve "olcum_hatasi" verdi. `scripts/board_day.sh` bunu `055f130`'da
  düzeltti; düzeltilmiş betik aynı oturumda **basarili** verdi (`benchmarks/o1_2026-12-11/README.md` §1, §10).
- Bilgisayardan uzaktaki bir sürecin bitmesini beklerken `ssh kart "pgrep -f desen"` döngüsü kullanılmaz:
  desen, `ssh`'in başlattığı kabuğun kendi komut satırıyla da eşleşir ve döngü hiç bitmez. PID dosyası ya da
  `ps -eo pid,args | grep '[t]iny_aero'` kullanılır.
- Sitede eklenen SSH anahtarı bir sonraki oturumda etkinleşir; aynı oturum için açık anahtar web terminalinden
  `~/.ssh/authorized_keys` sonuna eklenir (DEMO_GUIDE §0.1).

`requirements.txt` ve `apt.txt` bilerek boştur ([ADR-0001](adr/0001-runtime-python-numpy-ort.md)).

## 2. Model artefaktlarının üretimi (x86_64, kart dışında)

TIDL derlemesi yalnızca x86_64'te yapılır; kartta derleme yoktur. Akış:

```
 runs/<deney>/best.pt
   │  python -m training.package_model --run runs/<deney> --version <sürüm>
   ▼
 model/tinymotionnet.onnx + model/manifest.json      calib .npy (yalnızca train bölmesi, repo dışı)
   │                                                   │
   └────────────── training/tidl/run_on_host.sh ───────┘   (Docker, --network=none)
                     compile_tidl.py → artifacts/ + compile_report.json
                     emulate_compare.py → emulate_report.json (TIDL emülasyonu ↔ ONNX FP32)
   ▼
 model/tidl/   ← artifacts/ içeriği
```

Komutlar (geliştirme makinesinde, takım klasöründen):

```bash
PY=<geliştirme sanal ortamının python'u>
$PY -m training.package_model --run runs/<deney_tohum> --version <sürüm>
TIDL_HOST=<ssh-takma-adı> \
  training/tidl/run_on_host.sh model/tinymotionnet.onnx <calib.npy> <yerel_cikti> 64 8 <val_emul.npy>
# final derlemede --deny-op kullanılmadı; COMPILE_ARGS="--deny-op Gemm" yalnızca yedek seçenektir
```

- Araç sürümü: edgeai-tidl-tools `11_00_06_00` (forum /t/984 önerisi), `onnxruntime_tidl` 1.15.0 wheel'i ve
  `tidl_tools.tar.gz` SHA256 ile doğrulanır (`training/tidl/Dockerfile`).
- `compile_tidl.py` her derlemede `advanced_options:c7x_firmware_version=11_00_00_00` verir (`--c7x-firmware`
  varsayılanı) ve `advanced_options:add_data_convert_ops=3` kullanır.
- Kalibrasyon kümesi yalnızca train bölmesinden, çalışma zamanıyla aynı normalizasyon ve DC çıkarımıyla
  üretilir (`training/package_model.py`). `random:N` yalnızca yer tutucu denemeler içindir.

Yerleşim (kartta `OnnxModel` bunu bekler):

```
model/
├── manifest.json            ModelManifest (tidl_artifacts_dir: "tidl")
├── tinymotionnet.onnx       FP32 ONNX; sha256 manifest.onnx_sha256 ile aynı olmalı
└── tidl/                    compile_tidl.py → artifacts/ içeriği
    ├── allowedNode.txt
    ├── onnxrtMetaData.txt
    ├── subgraph_0_tidl_net.bin
    └── subgraph_0_tidl_io_1.bin
```

Kopyalamadan önce denetim: `compile_report.json` → `onnx_sha256` değeri `model/manifest.json` →
`onnx_sha256` ile aynı olmalı; artefaktlar başka bir ONNX'ten derlenmişse kartta yanlış sonuç verir.
`tempDir/` kopyalanmaz.

## 3. Çalışma zamanının artefaktları yüklemesi

`src/tiny_aero/inference.py` → `OnnxModel`:

1. `model/manifest.json` okunur, alanları doğrulanır; `onnx_file` SHA256'sı denetlenir (uyuşmazlık →
   `ModelIntegrityError`).
2. `TIDLExecutionProvider` listede yoksa → `BackendUnavailable`.
3. `model/<tidl_artifacts_dir>` çözümlenir; `model/` dışına çıkıyorsa → `ModelIntegrityError`; içinde
   `*.bin` yoksa → `BackendUnavailable`.
4. Oturum `providers=["TIDLExecutionProvider", "CPUExecutionProvider"]`,
   `provider_options=[{"artifacts_folder": ..., "debug_level": 0}, {}]` ile açılır. TIDL alt grafına
   girmeyen düğümler (yalnızca yedek `--deny-op Gemm` derlemesinde Gemm) aynı oturumda CPU EP'de çalışır.
   Final derlemede böyle düğüm yoktur.
5. Oturumun sağlayıcılarında TIDL yoksa → `BackendUnavailable`. Sessiz CPU geri dönüşü yoktur
   ([ADR-0005](adr/0005-backend-policy.md)).

## 4. Kart üzerinde komutlar

Ortak hazırlık (TIDL root yetkisi ister; `calistir.py` ortam dosyasını kendisi yükler, elle çalıştırmada
yükleyin):

```bash
sudo su
source /opt/t3-edgeai-env
cd <fork-adi>
```

| Amaç | Komut (repo kökünden) |
|---|---|
| **Tüm kart günü ölçümleri tek komutla** | `cd takimlar/0rce && sudo bash scripts/board_day.sh` → `benchmarks/o1_<tarih>/OZET.md` (kart hareketsiz durmalı) |
| Takım klasörü denetimi | `python3 olcum/kontrol.py --takim 0rce` |
| Resmî değerlendirme | `python3 olcum/calistir.py --takim 0rce` (root kabukta; değilse `sudo python3 ...`) |
| Yalnızca-TIDL değerlendirme (elle) | `cd takimlar/0rce && TINY_AERO_BACKEND=tidl TEST_SETI=$PWD/test-seti CIKTI_DIZINI=/tmp/tiny-aero-cikti bash degerlendir.sh` |
| Ortam bilgisi | `cd takimlar/0rce && PYTHONPATH=src python3 -m tiny_aero info` |
| Canlı IMU (30 s) | `cd takimlar/0rce && PYTHONPATH=src python3 -m tiny_aero live --backend tidl --seconds 30 --log /tmp/tiny-aero-live.jsonl` |
| Ham kayıt (ince ayar için) | `PYTHONPATH=src python3 -m tiny_aero record --out /tmp/rec/normal_01.csv --seconds 30 --label normal` |
| Gecikme benchmark'ı | `PYTHONPATH=src python3 -m tiny_aero benchmark --backend tidl --iterations 2000 --warmup 50` |
| CPU referansı | aynı komutlar `--backend cpu` ile |

Beklenen kanıtlar:

- `calistir.py` → `sonuclar/<tarih-saat>/0rce/durum.json` durumu `basarili`; `cikti/sonuc.json` →
  `ek_metrikler.tidl_aktif == 1`; `sonuc_meta.json` → `backend.active == "tidl"`.
- `live` başlangıcında stderr: `backend=tidl providers=[...TIDLExecutionProvider...]` ve
  `LIVE sensor: icm20948-spi @ 375.0 Hz`. ODR modelle %1'den fazla farklıysa uyarı basılır.
- `ozet.csv` → `calistirma_sn` < 1800, `kurulum_sn` < 3600.

Kart sonuçları README "Sonuçlar" tablosuna, kaynak dosya yoluyla birlikte yazılır. ARM64 konteyner ve x86
emülasyonu sayıları kart sonucu değildir ([`INFRASTRUCTURE.md`](INFRASTRUCTURE.md)).

## 4b. Gözetimsiz servis (kendi kartında; ADR-0014)

```bash
sudo bash deploy/install_service.sh install          # /etc/tiny-aero/config.json yoksa örnekten oluşturur
sudo bash deploy/install_service.sh status           # systemd durumu + /var/log/tiny-aero/status.json
sudo bash deploy/install_service.sh uninstall
```
Yapılandırma: [`deploy/config.example.json`](../deploy/config.example.json). Kayıtlar `/var/log/tiny-aero/`
altında döndürülür; pano loopback'te, MAVLink isteğe bağlıdır (QGroundControl/Mission Planner'a UDP 14550).
Uzaktan erişim kartlarında servis kurulmaz (sistem değişikliği yasak); orada `serve --max-seconds` denenebilir.

## 5. Hızlandırıcı ve CPU katman dağılımı

Şartname md. 4: modelin hızlandırıcıda çalışan kısmı ve CPU'da kalan katmanlar belirtilmelidir.

Kaynak: `model/manifest.json` → `extra.tidl` (x86 derleyici raporu). Gerçek O1'de (2026-12-11) TIDL oturumu
etkin açıldı ve `tidl_aktif` 1 oldu; TIDL ↔ CPU karar uyumu aynı kartta 0,9833
([`benchmarks/o1_2026-12-11/README.md`](../benchmarks/o1_2026-12-11/README.md) §1). Katman başına yerleşim
kartta ayrıca ölçülmedi; aşağıdaki tablo derleyici raporundandır.

| ONNX düğümü (op_type) | Katman | Çalıştığı yer |
|---|---|---|
| Conv (+ReLU gömülü) | 1×7, 6→24 | C7x/MMA |
| MaxPool | (1,2) / (1,2) | C7x/MMA |
| Conv (+ReLU) | 1×5, 24→48 | C7x/MMA |
| MaxPool | (1,2) / (1,2) | C7x/MMA |
| Conv (+ReLU) | 1×3, 48→96 | C7x/MMA |
| GlobalAveragePool, Flatten | — | C7x/MMA |
| Gemm | 96→3 (sınıflandırma, `logits`) | C7x/MMA |
| Gemm | 96→32 (şiddet başlığı, v2) | C7x/MMA |
| Relu | — (şiddet başlığı, v2) | C7x/MMA |
| Gemm | 32→3 (şiddet, `severity_logits`, v2) | C7x/MMA |
| `embedding` çıkışı | GAP/Flatten çıkışı, 96 boyut (v2) | C7x/MMA (aynı alt-graftan çıkış) |
| **Özet** | v2 (`tmn-w-375hz-dcyf-sev-v2`): 1 alt-graf, **14/14** düğüm devredildi, CPU'da kalan düğüm yok (v1: 11/11) | |
| Araç | `tidl_tools_tag` 11_00_06_00, `c7x_firmware_version` 11_00_00_00, INT8, 64 kalibrasyon karesi | |

Ön ve son işleme (DC çıkarımı, normalizasyon, softmax, eşik, boşta kapısı, durum makinesi, şiddet yumuşatma,
cihaz tabanı skoru, spektrum) CPU'dadır ([`ARCHITECTURE.md`](ARCHITECTURE.md) §6). 258 doğrulama penceresinde
x86 emülasyonu ↔ CPU FP32 argmax uyumu: `logits` 0,992 (v1 ve v2), `severity_logits` 0,915,
`embedding` kosinüsü 0,974 (`benchmarks/dogrulama_2026-12-09/tidl_karisik_hassasiyet.json`; [`EXPERIMENTS.md`](EXPERIMENTS.md)). Eğitilmemiş yer tutucu modellerle yapılan ilk denemeler (11_00_08_00)
tarihsel kayıt olarak [`training/tidl/README.md`](../training/tidl/README.md)'dedir.

## 6. Sorun giderme

| Belirti | Olası neden | Eylem |
|---|---|---|
| `BackendUnavailable: TIDLExecutionProvider not available` | Ortam yüklenmedi, Edge AI paketi ya da overlay eksik | `source /opt/t3-edgeai-env`; uzaktan kartta `sudo bash scripts/remote_session.sh --setup` (§1b), kendi kartında §1 adım 2–4 |
| `TIDL artifacts not found in .../model/tidl` | `model/tidl/` boş ya da `.bin` yok | §2'deki dört dosyayı kopyala; `manifest.tidl_artifacts_dir` = `tidl` |
| `session created but TIDLExecutionProvider not active` | Artefakt/SDK/firmware uyumsuzluğu | `11_00_06_00` + `c7x_firmware_version=11_00_00_00` ile yeniden derle (forum /t/984) |
| `sha256 mismatch for tinymotionnet.onnx` | ONNX değişti, manifest güncellenmedi | `training.package_model` ile yeniden paketle; artefaktları da yeniden derle |
| `ek_metrikler.tidl_aktif = 0` | `auto` modunda CPU'ya geçildi | `sonuc_meta.json` → `backend.fallback_reason`; katı mod için `TINY_AERO_BACKEND=tidl` |
| TIDL çıktısı CPU'dan belirgin farklı | Nicemleme; uç darbe pencerelerinde logit doygunluğu | `emulate_report.json`'a bak; yedek olarak `--deny-op Gemm` ile derlenebilir (emülasyonda argmax uyumu değişmedi) |
| TIDL aygıt izni hatası | Root değil | `sudo su` ile çalıştır |
| `Create state function failed`, remoteproc'lar `offline` | Edge AI paketi yeni kuruldu, kart yeniden başlatılmadı (2026-12-11'de görüldü) | `sudo systemctl reboot`, sonra `sudo bash scripts/remote_session.sh --setup` |
| `--setup` kod 1: TIDL çalışmıyor, yeniden başlatma belirtisi yok | Artefakt/manifest sorunu ya da yeniden başlatma sonrası da açılmayan hızlandırıcı | Deneme çıktısının son satırlarına bak; yukarıdaki satırlar; çözülmezse CPU sonuçları TIDL diye raporlanmaz |
| `source /opt/t3-edgeai-env` "unbound variable" ile çıkıyor | Kabukta `set -u` açık, ortam dosyası tanımsız değişken kullanıyor | Önce `set +u` |
| `calistir.py` "olcum_hatasi", çıktı takım klasörünün içinde | Çıktı klasörü takım klasörünün içinde | Çıktıyı takım klasörünün dışına yaz (`board_day.sh` `055f130`) |
| Uzaktan `pgrep -f` bekleme döngüsü bitmiyor | Desen `ssh` komut satırıyla da eşleşiyor | PID dosyası ya da `grep '[t]iny_aero'` |
| `WHO_AM_I` hatası / `SensorError` | spidev yolu, izin, SPI hızı | `ls -l /dev/spidev0.3`; `--device`, `--spi-hz` (≤ 7 MHz) |
| `WARNING: sensor ODR ... != model rate` | Manifest hızı ICM-20948 bölücüsüyle elde edilemiyor | Manifest 375 Hz olmalı (bölücü 2) |
| Sürekli `SENSOR_INVALID` | Donma, boşluk, `impossible_value` | JSONL `issues` alanı; `summary.window_resets`, `dropped_out_of_order` |
| Sürekli `DEGRADED` | Çıkarım > stride/hız bütçesi | `benchmark` ile ölç; `--stride` büyüt |
| Masada sürekli `impact_or_shock` / `abnormal_vibration` | Alan kayması (yönelim, montaj, ortam) | [`DEMO_GUIDE.md`](DEMO_GUIDE.md) §4 yedek planı |
| `import numpy` hatası | ADR-0001 varsayımı tutmadı | BLOCKERS B4; çözüm yeni ADR ile |
| `kontrol.py` `model` hatası | `model/` boş | §2 paketleme |
