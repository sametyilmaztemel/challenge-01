# training/

Eğitim, değerlendirme ve dönüştürme betikleri. Bu betikler kartta değil, geliştirme makinesinde ve x86/ARM64
konteynerlerinde çalışır (PyTorch, scikit-learn, SciPy yalnızca burada kullanılır). Veri ve ara çıktılar repo
dışında tutulur; adım adım komutlar: [../docs/REPRODUCIBILITY.md](../docs/REPRODUCIBILITY.md).

| Betik | Amaç |
|---|---|
| `prepare_data.py` | UAV-FD → havadaki bölüm, 375 Hz, pencereleme, uçuş bazlı ayrım, yarı sentetik darbe, `test-seti/` dışa aktarımı |
| `tinymotionnet.py`, `train.py`, `run_experiments.py` | Model tanımı, eğitim döngüsü, deney matrisi (3 tohum) |
| `robustness.py`, `baselines.py`, `hypotheses.py` | Yönelim dayanıklılığı, klasik yöntemler, H2/H5 deneyleri |
| `export_onnx.py`, `package_model.py` | BN katlama, ONNX dışa aktarma ve eşdeğerlik testi, `model/` paketleme |
| `tidl/` | TI edgeai-tidl-tools 11_00_06_00 ile x86 derleme ve emülasyon ([README](tidl/README.md)) |
| `fit_ood.py`, `validate_explain.py`, `validate_monitor.py` | Bilinmeyen örüntü dedektörü, açıklama ve uçtan uca izleme doğrulaması |
| `finetune_device.py` | Kart üstü kayıtlarla ince ayar (kart erişimi sonrası) |
| `collect_results.py` | Doğrulama ham çıktılarını `benchmarks/` altına toplar |
| `confidence_intervals.py` | Repodaki tek seferlik sonuçlardan tam Poisson ve Wilson %95 güven aralıkları (`benchmarks/guven_araliklari.json`); model çalıştırmaz, test verisine erişmez |

Eğitim verisi (UAV-FD, CC BY 4.0) bu klasöre konmaz; niteliği [../docs/DATASET_CARD.md](../docs/DATASET_CARD.md)'de.
