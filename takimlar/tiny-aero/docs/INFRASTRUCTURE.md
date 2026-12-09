# Altyapı envanteri

Son güncelleme: 2026-12-09. Bu belge herkese açık repoda durduğu için sunucu adı, adres, kullanıcı adı ve
dosya yolu içermez. Uzak makinelere erişim, betiklere ortam değişkeniyle verilen ssh takma adlarıyla yapılır
(`TIDL_HOST`, `ARM64_HOST`); bu değerler repoda tutulmaz.

## Roller

| Rol | Donanım / yazılım | Kullanım | Durum |
|---|---|---|---|
| Geliştirme iş istasyonu | Apple M2, arm64, 24 GB, macOS | Kod, birim testleri, veri hazırlama, PyTorch eğitimi (CPU), ONNX dışa aktarma, dokümantasyon | Kullanımda |
| x86-64 derleme sunucusu | 8 vCPU AMD EPYC, 16 GB, Ubuntu 26.04, Docker; TIDL araçları `ubuntu:22.04` konteynerinde | TIDL derlemesi (`training/tidl/compile_tidl.py`) ve x86 host emülasyonu (`emulate_compare.py`); TI araçları yalnızca x86_64'te çalışır | Kullanımda |
| ARM64 doğrulama sunucusu | Neoverse-N1 2 çekirdek, ~11 GB, Ubuntu 24.04, Docker; `ubuntu:22.04` konteyner | Kart userland'inin TI bileşenleri olmadan taklidi: Python 3.10, apt numpy 1.21.5, CPU onnxruntime 1.15.1; Python 3.10 uyumluluğu, TIDL yokken açık hata davranışı, `unshare --net` ile ağsız çalışma | Kullanımda |
| Google Colab | — | Bu oturumda erişilebilir araç bulunmadı, kullanılmadı | Kullanılmadı |
| GitHub | Fork + Actions | Kod barındırma; `olcum/kontrol.py` iş akışı (`.github/workflows/takim-kontrolu.yml`). Fork'larda Actions varsayılan kapalıdır, Actions sekmesinden bir kez elle etkinleştirilmesi gerekir | Fork var; Actions etkinleştirmesi açık (BLOCKERS B8) |
| T3 Gemstone O1 | TI AM67A (J722S), referans imaj Minimal v2026.1 + `t3-gem-o1-edgeai` 11.0 | Jüri ortamında değerlendirme, TIDL çıkarımı, kart üstü ICM-20948, demo videosu | Erişim yok — **BLOCKED** (BLOCKERS B1) |

## Kaynak sınırları

Uzak makineler başka işlerle paylaşıldığı için konteynerler sınırla çalıştırılır:

| Makine | Konteyner sınırı | Ağ | Kaynak |
|---|---|---|---|
| x86-64 derleme | `--cpus=4 --memory=6g --shm-size=1g` | `--network=none` (derleme ve emülasyon sırasında) | `training/tidl/run_on_host.sh` |
| ARM64 doğrulama | `--cpus=1.5 --memory=2g`, `OMP_NUM_THREADS=1` | `--network none`; repo salt okunur bağlanır | `scripts/arm64/run_arm64_validation.sh` |
| Geliştirme iş istasyonu | scikit-learn `n_jobs<=2`; eğitimde `torch.set_num_threads` yapılandırmadan | — | `training/train.py`, `training/configs/*.json` |

Konteyner imajları sabitlenir: derleme imajı `ubuntu:22.04` özetine (digest), TI wheel'i ve `tidl_tools` arşivi
SHA256 doğrulamasına bağlıdır (`training/tidl/Dockerfile`).

## Planlanan işler

| İş | Makine | Ön koşul |
|---|---|---|
| Eğitilmiş modelin TIDL derlemesi; alt-graf/düğüm raporu (`compile_report.json`) | x86-64 derleme | Model seçimi; araç sürümünün forum /t/984 önerisine (`11_00_06_00`, `c7x_firmware_version=11_00_00_00`) çekilmesi |
| Host emülasyonunda TIDL ↔ ONNX FP32 çıktı karşılaştırması | x86-64 derleme | Derleme |
| `degerlendir.sh`'ın ağsız, Python 3.10 / numpy 1.21 ile uçtan uca çalıştırılması | ARM64 doğrulama | `model/` paketlenmiş olmalı |
| `sudo python3 olcum/calistir.py --takim tiny-aero`, canlı IMU, gecikme ölçümü | T3 Gemstone O1 | B1 (uzaktan erişim talebi ya da kart) |
| Demo videosu | Takımın kendi O1 kartı | Kart; uzaktan kartlarla demo yapılamaz |

Uzaktan erişim notları (forum /t/984, /t/991): uzak kartlar istek üzerine Edge AI paketi kurulu hazırlanabilir;
haftalık kota 80 saattir. Kartın imajı, overlay ayarları ve sistem paketleri değiştirilmez (şartname md. 4).

## Bilinen kısıtlar

- **ARM64 sunucu sonuçları O1/TIDL benchmark'ı DEĞİLDİR.** Neoverse-N1 üzerindeki gecikme ve bellek değerleri
  genel amaçlı ARM64 CPU'yu (CPUExecutionProvider, tek iş parçacığı) yansıtır; AM67A'nın Cortex-A53 çekirdeklerini
  ya da C7x/MMA hızlandırıcısını temsil etmez. Bu ölçümler README "Sonuçlar" tablosuna kart sonucu olarak
  yazılmaz.
- x86 host emülasyonu TIDL'nin sayısal davranışını (nicemleme) taklit eder; kart üzerindeki hız hakkında bilgi
  vermez.
- TIDL artefaktları derlendikleri SDK sürümüne bağlıdır (kök README "Kısıtlar"); referans ortam Edge AI 11.0'dır.
- Kart üstü ICM-20948 sürücüsü yalnızca sahte yazmaç haritasıyla test edildi; SPI zamanlaması ve örnekleme
  düzenliliği kartta ölçülmedi (`docs/SENSOR_INTEGRATION.md`).
- Docker'ın varsayılan yetkileriyle konteynerde `unshare --net` çalışmaz; ağsız mod denemesi için
  `--cap-sys-admin` gerekir (`scripts/arm64/README.md`).
