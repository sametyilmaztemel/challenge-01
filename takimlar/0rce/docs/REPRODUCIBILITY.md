# Yeniden üretim

Tüm komutlar `takimlar/0rce/` içinden çalıştırılır. Eğitim ortamı Python 3.10; paketler: torch 2.5.1,
numpy 1.26.4, scipy 1.14.1, scikit-learn 1.5.2, onnx 1.16.2, onnxruntime 1.19.2. Kurulabilir tam sürüm
listesi (geliştirme ortamının kilidi; test ve kalite kapısı araçları dahil): `training/requirements-dev.txt`.
```bash
uv venv --python 3.10 .venv && uv pip install --python .venv/bin/python -r training/requirements-dev.txt
```
Kartın çalışma zamanı bu dosyayı kullanmaz (kök `requirements.txt` bilerek boştur, ADR-0001). ARM64 doğrulama
imajı (`scripts/arm64/Dockerfile`) taban imaj özetine ve sabit pip sürümlerine bağlıdır. Veri ve ara çıktılar
repo dışında `~/code/tiny-aero-data/` altında tutulur (yollar `training/configs/*.json` içinde).

Kod sürümü kaydı: `training/train.py` her `run.json`'a `git_sha` yanında `git_commit` alanını
(`git describe --always --dirty`, tam özet; çalışma ağacında commit'lenmemiş değişiklik varsa `-dirty` eki)
yazar. `training/collect_results.py` topladığı her JSON'a `_provenance` (`git_commit`, `git_dirty`,
`onnx_sha256`) ekler; ortak yardımcı `training/provenance.py`. Dikkat: `_provenance` toplama anındaki
kod sürümüdür (`"scope": "collection_time"`), sonucu üreten koşunun commit'i değildir. Koşunun kendi commit'i,
`run.json`'da varsa, `deneyler_dogrulama_ozeti.json` içindeki her koşu kaydında `git_commit` / `git_sha`
alanlarıyla taşınır; diğer toplanan JSON'lar için koşu commit'i ayrıca kaydedilmemiştir. Bu alanlar 2026-12-11'den sonra üretilen
dosyalarda bulunur; daha önce üretilmiş `benchmarks/` dosyalarında yoktur.

## 1. Veri
UAV-FD dosyalarını Zenodo'dan indirin ve MD5'lerini kayıt meta verisiyle karşılaştırın:
```bash
mkdir -p ~/code/tiny-aero-data/raw/uavfd && cd ~/code/tiny-aero-data/raw/uavfd
curl -s https://zenodo.org/api/records/7648996 -o record.json       # dosya listesi + md5
for f in NO_FAULT{1..6} FAULT_M{1..6}_5 FAULT_M{1..6}_10; do
  curl -sL -o $f.mat "https://zenodo.org/api/records/7648996/files/$f.mat/content"; done
```
Beklenen boyut, MD5 (Zenodo kaydıyla aynı) ve SHA256 değerleri `training/configs/uavfd_files.json` içindedir.
`training.prepare_data` 18 dosyanın tamamını `loadmat`'tan önce bu listeyle karşılaştırır ve uyuşmazlıkta durur
(yalnızca doğrulama; çıktılar değişmez). `--skip-raw-verify` bu denetimi kapatır (önerilmez).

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
Beklenen (v1): ONNX SHA256 `a286798f8013c775…`, 1 alt-graf, 11/11 düğüm hızlandırıcıda (x86 derleyici raporu).
TIDL araçları: edgeai-tidl-tools 11_00_06_00, `c7x_firmware_version` 11_00_00_00 (`training/tidl/Dockerfile`,
indirmeler SHA256 ile doğrulanır). `val_emul_258.npy` doğrulama bölmesinden 258 penceredir (test seti değil; sınıf
başına 86). Önceden üreten betik yoktu; tarif sonradan çıkarıldı ve `python -m training.make_val_emul --out <klasör>`
ile yeniden üretilir. Çıktı, emülasyonda kullanılan dosyayla bayt düzeyinde aynıdır (SHA256 `129fddc4c21892ce…`,
etiketler `6fef7ccbe6611648…`; 2026-12-11'de denetlendi). `run_on_host.sh` bu dosyayı konteynere `<ad>_test.npy` adıyla kopyalar; bu yüzden
manifestte `host_emulation_vs_cpu.inputs = "final_full_test.npy"` görünür.

## 4a. v2: hasar şiddeti başlığı ve çok çıkışlı ONNX (ADR-0008)
```bash
python -m training.severity select     # train'de eğitim, doğrulamada seçim (başlık, epoch, tohum, LR için C); test yüklenmez
python -m training.severity test       # tek seferlik ön kayıtlı test; test_once.json varsa çalışmayı reddeder
RUN_NAME=sev_v2 TIDL_HOST=<x86-docker-host> training/tidl/run_on_host.sh <aday_klasörü>/tinymotionnet.onnx \
  <train_calib.npy> ~/code/tiny-aero-data/tidl_out/sev_v2 64 8 ~/code/tiny-aero-data/calib/val_emul_258.npy
cp <aday_klasörü>/tinymotionnet.onnx <aday_klasörü>/manifest.json model/
python -m training.tidl.install_artifacts --compile-dir ~/code/tiny-aero-data/tidl_out/sev_v2
```
`select` adayı `~/code/tiny-aero-data/model_candidates/severity_v1` altına yazar (ONNX + manifest);
`install_artifacts` artefaktların `model/` içindeki ONNX'ten derlendiğini SHA256 ile denetler. `model/ood.json`
ONNX SHA256'ya bağlı olduğundan §4b kalibrasyonları yeni ONNX ile yeniden çalıştırılır. TIDL derlemesi
v1 ile aynı komuttur, yalnızca ONNX dosyası v2'dir. Beklenen: ONNX SHA256 `3f25a9a156d0f52f…`, 1 alt-graf,
14/14 düğüm hızlandırıcıda (x86 derleyici raporu), `logits` v1 ile bit düzeyinde aynı. `run_on_host.sh`
kalibrasyon ve emülasyon girdilerini `<RUN_NAME>_calib.npy` / `<RUN_NAME>_test.npy` adıyla kopyaladığı için
manifestte `calibration.source = "sev_v2_calib.npy"` ve `inputs = "sev_v2_test.npy"` görünür; emülasyon girdisi
258 doğrulama penceresidir, test seti değildir. `<train_calib.npy>` §4'teki gibi yalnızca train bölmesinden
üretilir (normalizasyon v1 ile aynıdır).

## 4b. Sağlık katmanı kalibrasyonu ve doğrulaması (test seti kullanılmaz)
```bash
python -m training.fit_ood              # model/ood.json (eğitim pencereleri) + bilinmeyen örüntü doğrulaması
python -m training.validate_monitor     # model/health_calibration.json (eğitim uçuşları) + gerçek uçuş akışları
python -m training.validate_explain     # açıklama doğrulaması (doğrulama bölmesi)
python -m training.validate_baseline    # öğren ve izle: eğitimde seçim, doğrulama, sentetik masa; test bir kez (--no-test ile atlanır)
python -m training.collect_results      # runs/ → benchmarks/dogrulama_<tarih>/ (hasar_siddeti_*.json, ogren_izle_cihaz_tabani.json dahil)
```

## 5. Değerlendirme
```bash
cd ../.. && python3 olcum/kontrol.py --takim 0rce
sudo python3 olcum/calistir.py --takim 0rce          # kartta; O1 dışı ARM64 denemesi: scripts/arm64/
```
Beklenen (O1 dışı ölçümler): macro F1 0,9500 (CPU FP32), 0,9499 (TIDL INT8 emülasyonu); v2 ile ayrıca
`ek_metrikler.siddet_macro_f1` 0,802 (CPU FP32) / 0,789 (TIDL INT8 emülasyonu).

## 6. Testler ve kalite kapısı
```bash
python -m pytest -q tests                       # tümü geçmeli (sayı: docs/TESTING.md)
PY=.venv/bin/python bash scripts/quality_gate.sh  # pytest + kapsam tabanı, ruff, mypy, gizlilik taraması, dondurulmuş dosyalar
```
Kapı; `pytest-cov` kuruluysa toplam satır kapsamı için %85 tabanı (`COV_FLOOR`), `mypy` kuruluysa `src/` için
katı olmayan denetimi hata sayısı tabanıyla (`MYPY_BASELINE`, sayı yalnızca azalabilir) uygular. `model/tinymotionnet.onnx`,
`test-seti/etiketler.csv` + `siniflar.txt`, her test örneği ve `degerlendir.sh` sabit SHA256'larla denetlenir;
bilinçli bir değişiklik yalnızca `FROZEN_OVERRIDE=1` ile geçer. `docs/TEKNIK_RAPOR.md` gövdesi
`docs/rapor/parts/` ile aynı değilse kapı hata verir.
