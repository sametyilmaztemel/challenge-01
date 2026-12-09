# ADR-0001: Kart üzerinde runtime — Python 3.10 + numpy + sistem onnxruntime

**Bağlam.** `olcum/calistir.py` takım ortamını `python3 -m venv --system-site-packages --without-pip` ile açar
ve `requirements.txt`'yi bu ortama kurar. Referans ortamda TIDL destekli onnxruntime (TI `t3-onnxruntime`,
`TIDLExecutionProvider`) sistem paketlerinden gelir. `requirements.txt`'ye `onnxruntime` yazmak, sanal ortama
yalnızca CPU destekli bir sürüm kurup TI paketini gölgeler.

**Karar.** Kart üzerinde çalışan kod yalnızca Python standart kütüphanesi, `numpy` ve sistemdeki `onnxruntime`
kullanır. `requirements.txt` paket içermez; `apt.txt` boştur. Eğitim/derleme bağımlılıkları (`torch`, `onnx`,
`scikit-learn`, TI araçları) yalnızca `training/` altındaki betiklerde ve geliştirme makinelerinde kullanılır.
Kod Python 3.10 ve numpy 1.21 ile uyumlu tutulur (Ubuntu 22.04 apt sürümü).

**Sonuçlar.** Jüri kurulumu ağdan paket indirmez → kurulum hatası riski azalır. numpy'nin referans imajda
bulunduğu varsayımı (TI onnxruntime'ın bağımlılığı) gerçek kartta doğrulanmalıdır → `docs/BLOCKERS.md`.
