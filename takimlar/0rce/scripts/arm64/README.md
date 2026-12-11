# ARM64 doğrulama (ARM64 doğrulama sunucusu, Neoverse-N1)

Bu klasör, AM67A kartının Python userland'ini (Ubuntu 22.04, Python 3.10, numpy 1.21.5, onnxruntime 1.15.x)
TI bileşenleri OLMADAN ARM64 bir konteynerde taklit eder.

**Önemli: buradaki sonuçlar O1/TIDL benchmark'ı DEĞİLDİR.** Gecikme/RSS değerleri genel amaçlı ARM64 CPU
(Neoverse-N1, 1 thread, CPUExecutionProvider) üzerindedir; kartın C7x/MMA hızlandırıcısını yansıtmaz.
Amaç: Python 3.10 + numpy 1.21 uyumluluğu, ARM64 wheel'leri, açık hata davranışı (TIDL yokken sessiz
CPU fallback olmaması) ve offline mod (`unshare --net`) denemesi.

## Dosyalar
- `Dockerfile`: ubuntu:22.04 (çoklu mimari dizin özeti ile sabit), apt python3/python3-numpy (1.21.5), pip onnxruntime==1.15.1 ve sabit sürümlü bağımlılıkları (`--no-deps`), iproute2, util-linux.
- `run_arm64_validation.sh`: çalışma ağacını + `olcum/` dizinini ssh ile sunucuya senkronlar, imajı gerekirse build eder,
  komutu konteynerde çalıştırır (`/repo` salt-okunur, `/out` yazılabilir, `--cpus=1.5 --memory=2g`, `--network none`),
  `/out` içeriğini yerel dizine kopyalar.
- `smoke_test.py`: cpu / tidl (BackendUnavailable beklenir) / auto+fallback denemesi, 1000 çıkarım, gecikme ve RSS.

## Çalıştırma
```bash
EXTRA_DIR=/yerel/modeller scripts/arm64/run_arm64_validation.sh /yerel/cikti -- \
  python3 scripts/arm64/smoke_test.py /models/model.onnx --json /out/sonuc.json
```
- `ARM64_HOST` (varsayılan `arm64-host`, ssh alias), `REBUILD=1` imajı yeniden kurar.
- Tek argüman kabuk dizesi olarak çalışır (pipe, `;` kullanılabilir).
- Offline mod denemesi için `--cap-sys-admin` ekleyin: Docker varsayılanında `unshare --net` "Operation not permitted" verir.
  Örnek: `... /yerel/cikti --cap-sys-admin -- 'unshare --net sh -c "ip -o link"'`
