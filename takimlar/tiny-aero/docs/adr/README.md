# Mimari Karar Kayıtları (ADR)

Her karar: bağlam → karar → gerekçe → sonuçlar. Kararlar geri alınabilir; değişirse yeni ADR açılır.

| No | Karar | Durum |
|---|---|---|
| [0001](0001-runtime-python-numpy-ort.md) | Kart üzerinde runtime: Python 3.10 + numpy + sistemdeki onnxruntime; `requirements.txt` boş | Kabul |
| [0002](0002-test-set-format.md) | Test seti biçimi: `ornekler/*.csv` pencereleri + `etiketler.csv` + `siniflar.txt` | Kabul |
| [0003](0003-tidl-friendly-architecture.md) | TinyMotionNet: NCHW `[1,6,1,128]`, Conv(1×k); havuzlama TIDL derleme sonucuna göre seçilir | Deney sürüyor |
| [0004](0004-dataset-and-taxonomy.md) | Veri: UAV-FD (CC BY 4.0), uçuş bazlı ayrım; sınıflar normal / anormal titreşim / darbe | Kabul |
| [0005](0005-backend-policy.md) | Backend politikası: TIDL öncelikli, CPU'ya geçiş yalnızca açık bayrakla ve raporlanarak | Kabul |
