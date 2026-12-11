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
| Google Colab | — | Kullanılmadı | Kullanılmadı |
| GitHub | Fork + Actions | Kod barındırma; `olcum/kontrol.py` iş akışı (`.github/workflows/takim-kontrolu.yml`). Fork'larda Actions varsayılan kapalıdır, Actions sekmesinden bir kez elle etkinleştirilmesi gerekir | Fork var; Actions etkinleştirmesi açık (BLOCKERS B8) |
| T3 Gemstone O1 | TI AM67A (J722S), referans imaj Minimal v2026.1 + `t3-gem-o1-edgeai` 11.0 | Jüri ortamında değerlendirme, TIDL çıkarımı, kart üstü ICM-20948, demo videosu | Organizatörün uzaktan erişim kartı; ilk oturum 2026-12-11 (Ubuntu 22.04.5, `t3-gem-o1-edgeai` 11.0-3 oturumda kuruldu; `benchmarks/o1_2026-12-11/`) |

## Kaynak sınırları

Uzak makineler başka işlerle paylaşıldığı için konteynerler sınırla çalıştırılır:

| Makine | Konteyner sınırı | Ağ | Kaynak |
|---|---|---|---|
| x86-64 derleme | `--cpus=4 --memory=6g --shm-size=1g` | `--network=none` (derleme ve emülasyon sırasında) | `training/tidl/run_on_host.sh` |
| ARM64 doğrulama | `--cpus=1.5 --memory=2g`, `OMP_NUM_THREADS=1` | `--network none`; repo salt okunur bağlanır | `scripts/arm64/run_arm64_validation.sh` |
| Geliştirme iş istasyonu | scikit-learn `n_jobs<=2`; eğitimde `torch.set_num_threads` yapılandırmadan | — | `training/train.py`, `training/configs/*.json` |

Konteyner imajları sabitlenir: derleme imajı `ubuntu:22.04` özetine (digest), TI wheel'i ve `tidl_tools` arşivi
SHA256 doğrulamasına bağlıdır (`training/tidl/Dockerfile`).

## İşler

| İş | Makine | Durum |
|---|---|---|
| Eğitilmiş modelin TIDL derlemesi (`11_00_06_00`, `c7x_firmware_version=11_00_00_00`); alt-graf/düğüm raporu | x86-64 derleme | Tamamlandı: 1 alt-graf, 11/11 düğüm (v1); v2 (`tmn-w-375hz-dcyf-sev-v2`) 1 alt-graf, 14/14 düğüm (`model/manifest.json` → `extra.tidl`) |
| Host emülasyonunda TIDL ↔ ONNX FP32 çıktı karşılaştırması | x86-64 derleme | Tamamlandı (`docs/EXPERIMENTS.md`, `benchmarks/final_test_2026-12-09/x86_tidl_*`) |
| `degerlendir.sh`'ın ağsız, Python 3.10 / numpy 1.21 ile uçtan uca çalıştırılması | ARM64 doğrulama | Tamamlandı (`benchmarks/final_test_2026-12-09/arm64_*`) |
| `sudo python3 olcum/calistir.py --takim 0rce`, canlı IMU, gecikme ölçümü | T3 Gemstone O1 | Tamamlandı (2026-12-11): `basarili`, TIDL, 1,47 ms; IMU 375,0 Hz (`benchmarks/o1_2026-12-11/`) |
| Demo videosu | Uzaktan erişim O1 kartı (forum /t/1049; belgelerle çelişki: BLOCKERS B9) | Açık: akış kartta prova edildi, kayıt yeni bir randevuda (BLOCKERS B5; DEMO_GUIDE §0, ADR-0013) |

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
- Kart üstü ICM-20948 sürücüsü birim testlerde sahte yazmaç haritasıyla test edilir; gerçek O1'de 375,0 Hz ölçüldü
  (3 s'de 0 kayıp), ama 15 dakikalık testte yoklamalı okuma pencerelerin %2,4'ünde zaman boşluğu üretti
  (`benchmarks/o1_2026-12-11/`, `docs/LIMITATIONS.md` md. 28).
- Docker'ın varsayılan yetkileriyle konteynerde `unshare --net` çalışmaz; ağsız mod denemesi için
  `--cap-sys-admin` gerekir (`scripts/arm64/README.md`).
