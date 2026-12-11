# Üçüncü taraf bileşenler ve lisanslar

Son güncelleme: 2026-12-11. Şartname md. 3 gereği bu bilgiler takım README'sinin "Takım ve lisans" başlığında
da özetlenmelidir; bu dosya ayrıntılı listedir.

Takımın kendi çalışması, referans repodaki lisansa (MIT, `LICENSE`) tabidir.

## Kartta çalışan bileşenler (çıkarım)

| Bileşen | Kullanım | Lisans | Repoda kopyası var mı | Not |
|---|---|---|---|---|
| ONNX Runtime (Microsoft) | Çıkarım motoru; kartta TI'ın TIDL destekli sürümü (`t3-onnxruntime`, `t3-gem-o1-edgeai` paketinden) | MIT | Hayır (sistem paketi) | `requirements.txt` ile kurulmaz (ADR-0001) |
| TI TIDL çalışma zamanı ve C7x ürün yazılımı | `TIDLExecutionProvider` ile hızlandırıcıda çıkarım | TI lisansları, `t3-gem-o1-edgeai` paketiyle gelir | Hayır | Kart imajının parçası; repo yeniden dağıtmaz |
| numpy | Ön işleme, metrikler | BSD-3-Clause | Hayır | Referans imajda varlığı doğrulanacak (BLOCKERS B4) |
| Python standart kütüphanesi | spidev ioctl, CSV, JSON | PSF License | Hayır | — |

## Eğitim, dışa aktarma ve derleme (yalnızca geliştirme makineleri)

| Bileşen | Kullanım | Lisans | Not |
|---|---|---|---|
| PyTorch | TinyMotionNet eğitimi, ONNX dışa aktarma | BSD-3-Clause | Yalnızca `training/` |
| ONNX (`onnx` paketi) | ONNX modeli işleme/denetim | Apache-2.0 | Yalnızca `training/` |
| scikit-learn | Klasik karşılaştırma modelleri (lojistik regresyon, rastgele orman) | BSD-3-Clause | Yalnızca `training/` ve deneyler |
| SciPy | `.mat` okuma (`scipy.io.loadmat`), `scipy.signal.lfilter` | BSD-3-Clause | Yalnızca `training/` |
| ONNX Runtime (CPU, pip) | Geliştirme ve ARM64 konteyner denemeleri | MIT | Kartta kullanılmaz |
| TI edgeai-tidl-tools (`TexasInstruments/edgeai-tidl-tools`) | x86_64'te TIDL derleme ve host emülasyonu | "Texas Instruments Text File License": kullanım ve yeniden dağıtım serbest; yeniden dağıtımda telif bildirimi ve lisans metni korunur; ikili biçimde dağıtılan yazılımda tersine mühendislik yasak; yeniden dağıtım ve kullanım yalnızca TI cihazlarıyla (TI Devices) | Repoya kopyalanmaz; `training/tidl/Dockerfile` arşivleri TI sunucusundan indirip SHA256 ile doğrular |
| TI `tidl_tools` ikilileri ve `onnxruntime_tidl` wheel'i | edgeai-tidl-tools sürümüyle yayınlanan derleyici/emülasyon ikilileri | TI lisansı; ikililerin kendi lisans dosyası bu çalışmada açılıp okunmadı | Repoya kopyalanmaz. Derlenmiş TIDL artefaktları (`model/tidl/`) bu araçların çıktısıdır ve yalnızca TI cihazı olan AM67A (O1) üzerinde kullanılır |

TI lisansı, edgeai-tidl-tools deposunun kök `LICENSE` dosyasından (master dalı) 2026-12-09'da okunmuştur.
`tidl_tools.tar.gz` içindeki lisans dosyası bu çalışmada açılıp okunmadı; bu yüzden tabloda yalnızca "TI lisansı"
yazılır. Arşivin kendisi repoya konmaz.

## Veri

| Bileşen | Kullanım | Lisans | Atıf |
|---|---|---|---|
| UAV-FD (Zenodo, doi:10.5281/zenodo.7648996) | Eğitim, doğrulama ve `test-seti/` pencereleri | CC BY 4.0 | A. Baldini, L. D'Alleva, R. Felicetti, F. Ferracuti, A. Freddi, A. Monteriù, ICUAS 2023, doi:10.1109/ICUAS57906.2023.10156060. Yapılan değişiklikler: havadaki bölüm kırpıldı, yeniden örneklendi, pencerelendi, bir kısmına yarı sentetik darbe eklendi (`docs/DATASET_CARD.md` §7) |
| DronePropA, *Motion Trajectories Dataset for Commercial Drones with Defective Propellers* (Mendeley Data, doi:10.17632/ftdyxrr3c5.1) | Yalnızca sıfır atış dış doğrulama (ADR-0018): drone 1, hız SP1 alt kümesi (60 dosya). Hiçbir model, eşik ya da parametre bu veriyle ayarlanmadı | CC BY 4.0 | Ismail, Elshaar, Abdallah, Quan, *Data in Brief* 60 (2025) 111589. Repoda kopyası yok (`training/external/fetch_dronepropa.py` dosyaları repo dışına indirir); repoda yalnızca türetilmiş özet sonuçlar vardır (`benchmarks/dis_dogrulama_dronepropa.json`). Yapılan değişiklikler: havadaki bölüm kırpıldı, eksenler UAV-FD'ye hizalandı, 375 Hz'e yeniden örneklendi, pencerelendi |

## Başvuru kaynakları (kod kopyalanmadı)

| Bileşen | Kullanım | Lisans | Not |
|---|---|---|---|
| `t3gemstone/examples` → `imu` | ICM-20948 yazmaç başlatma sırası için başvuru | Apache-2.0 | Kod kopyalanmadı; `src/tiny_aero/sensors/icm20948_spi.py` bağımsız Python uygulamasıdır |
| ICM-20948 veri sayfası (TDK InvenSense) | Yazmaç haritası, DLPF ve ODR değerleri | — | Belge; kod değil |

## Yarışma şablonu

| Bileşen | Kullanım | Lisans | Not |
|---|---|---|---|
| `t3gemstone/challenge-01` (`sablon/`, `olcum/`) | Takım klasörü yapısı, `degerlendir.sh` arayüzü, değerlendirme betikleri | MIT | `LICENSE` gövdesi şablonla aynıdır; yalnızca Copyright satırı takım adıyla doldurulur |

## Hazır model

Kullanılmadı. TinyMotionNet sıfırdan eğitildi (`training/tinymotionnet.py`).

## Yalnızca test bağımlılığı

- **pymavlink 2.4.50** (LGPLv3): yalnızca `tests/test_mavlink.py` ve `tests/test_service.py` içinde, kendi MAVLink
  çerçevelerimizin bayt düzeyinde doğruluğunu sınamak için kullanılır. Çalışma zamanı bu paketi içe aktarmaz
  (bir test bunu denetler), repoda dağıtılmaz; testler paket yoksa bu kontrolleri atlar.

