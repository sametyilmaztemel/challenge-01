# Yeniden üretim

Tüm komutlar `takimlar/0rce/` içinden çalıştırılır. Eğitim ortamı Python 3.10; paketler: torch 2.5.1,
numpy 1.26.4, scipy 1.14.1, scikit-learn 1.5.2, onnx 1.16.2, onnxruntime 1.19.2. Veri ve ara çıktılar repo
dışında `~/code/tiny-aero-data/` altında tutulur (yollar `training/configs/*.json` içinde).

## 1. Veri
UAV-FD dosyalarını Zenodo'dan indirin ve MD5'lerini kayıt meta verisiyle karşılaştırın:
```bash
mkdir -p ~/code/tiny-aero-data/raw/uavfd && cd ~/code/tiny-aero-data/raw/uavfd
curl -s https://zenodo.org/api/records/7648996 -o record.json       # dosya listesi + md5
for f in NO_FAULT{1..6} FAULT_M{1..6}_5 FAULT_M{1..6}_10; do
  curl -sL -o $f.mat "https://zenodo.org/api/records/7648996/files/$f.mat/content"; done
```

## 2. Pencereleme ve test seti (tohumlar sabit)
```bash
python -m training.prepare_data --config training/configs/dataset_375hz.json            # train/val/test npz
python -m training.prepare_data --config training/configs/dataset_375hz.json --export-test-set
```
Beklenen split özetleri (`dataset_manifest.json`, x+y SHA256): train 14.010 pencere `b4da604961015db9…`,
val 5.828 `1852b97012096466…`, test 1.022 `5066c6e4b0a4d4a3…`. `test-seti/` 480 dosyadır; her dosyanın SHA256'sı
`test-seti/etiketler.csv` içindedir.

## 3. Deneyler, dayanıklılık ve seçim
```bash
python -m training.run_experiments --seeds 1,2,3          # tüm deneyler (E02–E08yfw, R100); alt küme: --only E03,E08yfw
python -m training.robustness --run runs/E08yfw_s1 --run runs/E08yfw_s2 --run runs/E08yfw_s3
python -m training.baselines && python -m training.hypotheses        # E01, H2, H5
python -m training.collect_results                                    # runs/ → benchmarks/dogrulama_<tarih>/ (yollar maskelenir)
```
Seçim kuralı: `docs/adr/0006-model-selection-rule.md` ve `0007-mounting-constrained-robustness.md`.
CPU'da eğitim deterministik ayarlarla yapılır; farklı donanım/iş parçacığı sayısında küçük sayısal farklar
oluşabilir.

## 4. Paketleme ve TIDL derleme
```bash
python -m training.package_model --run runs/E08yfw_s2 --version tmn-w-375hz-dcyf-v1   # ONNX + manifest + kalibrasyon
TIDL_HOST=<x86-docker-host> training/tidl/run_on_host.sh model/tinymotionnet.onnx \
  ~/code/tiny-aero-data/calib/tmn-w-375hz-dcyf-v1_calib.npy ~/code/tiny-aero-data/tidl_out/full 64 8 \
  ~/code/tiny-aero-data/calib/val_emul_258.npy
python -m training.tidl.install_artifacts --compile-dir ~/code/tiny-aero-data/tidl_out/full
```
Beklenen: ONNX SHA256 `a286798f8013c775…`, 1 alt-graf, 11/11 düğüm hızlandırıcıda (x86 derleyici raporu).
TIDL araçları: edgeai-tidl-tools 11_00_06_00, `c7x_firmware_version` 11_00_00_00 (`training/tidl/Dockerfile`,
indirmeler SHA256 ile doğrulanır). `val_emul_258.npy` doğrulama bölmesinden 258 penceredir (test seti değil); repoda
bunu üreten ayrı bir betik yoktur. `run_on_host.sh` bu dosyayı konteynere `<ad>_test.npy` adıyla kopyalar; bu yüzden
manifestte `host_emulation_vs_cpu.inputs = "final_full_test.npy"` görünür.

## 4b. Sağlık katmanı kalibrasyonu ve doğrulaması (test seti kullanılmaz)
```bash
python -m training.fit_ood              # model/ood.json (eğitim pencereleri) + bilinmeyen örüntü doğrulaması
python -m training.validate_monitor     # model/health_calibration.json (eğitim uçuşları) + gerçek uçuş akışları
python -m training.validate_explain     # açıklama doğrulaması (doğrulama bölmesi)
```

## 5. Değerlendirme
```bash
cd ../.. && python3 olcum/kontrol.py --takim 0rce
sudo python3 olcum/calistir.py --takim 0rce          # kartta; O1 dışı ARM64 denemesi: scripts/arm64/
```
Beklenen (O1 dışı ölçümler): macro F1 0,9500 (CPU FP32), 0,9499 (TIDL INT8 emülasyonu).

## 6. Testler
```bash
python -m pytest -q tests        # 135 test
```
