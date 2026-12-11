# T3 Gemstone O1 üzerinde kurulum ve çalıştırma

Son güncelleme: 2026-12-10.

> **Durum: KARTTA HENÜZ ÇALIŞTIRILMADI.** Aşağıdaki kart komutları kodun ve resmî belgelerin okunmasıyla
> yazılmıştır; gerçek O1 erişimi olmadığı için doğrulanmamıştır ([`BLOCKERS.md`](BLOCKERS.md) B1–B4).
> Kart üzerinde ölçülmüş bir sayı bu belgede yoktur.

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

**Uzaktan erişim kartları** (Uzaktan Erişim sayfası, forum /t/984, /t/1049):
- Erişim SSH ya da web arayüzündeki terminal/uzak masaüstüyle sağlanır; randevu platformundan oturum alınır.
- `/home` oturumlar arasında korunur (en fazla 2 GB); `/home` dışı (kurulan paketler dahil) her oturumda silinir.
  Repo `/home` altında klonlanır (organizatör e-postası, 2026-12-11; [DEMO_GUIDE.md](DEMO_GUIDE.md)).
- Temiz imajda `t3-gem-o1-edgeai` yoktur. Paketi kurup yeniden başlatmak kural ihlali değildir; paket kurulu
  kart da istenebilir.
- Kartlara takıma özel çevre birimi bağlanmaz; kart üstü IMU kullanılır. Demo akışı: [DEMO_GUIDE.md](DEMO_GUIDE.md) §0.
- Bağlantı bilgileri repoya ya da sohbete yazılmaz.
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

Kaynak: `model/manifest.json` → `extra.tidl` (x86 derleyici raporu; **kartta doğrulanmadı**).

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
| `BackendUnavailable: TIDLExecutionProvider not available` | Ortam yüklenmedi, Edge AI paketi ya da overlay eksik | `source /opt/t3-edgeai-env`; §1 adım 2–4'ü doğrula |
| `TIDL artifacts not found in .../model/tidl` | `model/tidl/` boş ya da `.bin` yok | §2'deki dört dosyayı kopyala; `manifest.tidl_artifacts_dir` = `tidl` |
| `session created but TIDLExecutionProvider not active` | Artefakt/SDK/firmware uyumsuzluğu | `11_00_06_00` + `c7x_firmware_version=11_00_00_00` ile yeniden derle (forum /t/984) |
| `sha256 mismatch for tinymotionnet.onnx` | ONNX değişti, manifest güncellenmedi | `training.package_model` ile yeniden paketle; artefaktları da yeniden derle |
| `ek_metrikler.tidl_aktif = 0` | `auto` modunda CPU'ya geçildi | `sonuc_meta.json` → `backend.fallback_reason`; katı mod için `TINY_AERO_BACKEND=tidl` |
| TIDL çıktısı CPU'dan belirgin farklı | Nicemleme; uç darbe pencerelerinde logit doygunluğu | `emulate_report.json`'a bak; yedek olarak `--deny-op Gemm` ile derlenebilir (emülasyonda argmax uyumu değişmedi) |
| TIDL aygıt izni hatası | Root değil | `sudo su` ile çalıştır |
| `WHO_AM_I` hatası / `SensorError` | spidev yolu, izin, SPI hızı | `ls -l /dev/spidev0.3`; `--device`, `--spi-hz` (≤ 7 MHz) |
| `WARNING: sensor ODR ... != model rate` | Manifest hızı ICM-20948 bölücüsüyle elde edilemiyor | Manifest 375 Hz olmalı (bölücü 2) |
| Sürekli `SENSOR_INVALID` | Donma, boşluk, `impossible_value` | JSONL `issues` alanı; `summary.window_resets`, `dropped_out_of_order` |
| Sürekli `DEGRADED` | Çıkarım > stride/hız bütçesi | `benchmark` ile ölç; `--stride` büyüt |
| Masada sürekli `impact_or_shock` / `abnormal_vibration` | Alan kayması (yönelim, montaj, ortam) | [`DEMO_GUIDE.md`](DEMO_GUIDE.md) §4 yedek planı |
| `import numpy` hatası | ADR-0001 varsayımı tutmadı | BLOCKERS B4; çözüm yeni ADR ile |
| `kontrol.py` `model` hatası | `model/` boş | §2 paketleme |
