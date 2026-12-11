## 3. Model, eğitim ve hızlandırıcıya derleme

### 3.1 TinyMotionNet-W mimarisi

Model, 375 Hz'de 128 örneklik 6 eksenli IMU penceresini (`[1,6,1,128]`, zaman ekseni W) girdi olarak alan küçük bir zamansal evrişimli ağdır. Mimari, TIDL 11.00 operatör kısıtlarına (eşit stride, desteklenen havuzlama, statik şekil, opset 11) göre seçilmiştir (`docs/adr/0003-tidl-friendly-architecture.md`).

| Blok | Katman | Çıkış kanalı |
|---|---|---|
| 1 | Conv (1×7) + ReLU, MaxPool (1,2) | 24 |
| 2 | Conv (1×5) + ReLU, MaxPool (1,2) | 48 |
| 3 | Conv (1×3) + ReLU, GlobalAveragePool | 96 |
| Sınıflandırma başlığı | Gemm (96→3) → `logits` | 3 |
| Şiddet başlığı (v2) | Gemm (96→32) – ReLU – Gemm (32→3) → `severity_logits` | 3 |
| Gömme çıkışı (v2) | GAP çıkışı → `embedding` | 96 |

BatchNorm dışa aktarımda evrişimlere katlanır. Gövde ve sınıflandırma başlığı eğitimde 21.219 öğrenilebilir parametredir; şiddet başlığı eklenmiş v2 ONNX dosyası 24.254 parametre ve pencere başına 943.488 MAC içerir (`model/manifest.json` → `extra.params`, `extra.params_onnx_after_bn_fold`, `extra.macs`). Üç çıkış tek çıkarımda üretilir. v2'nin `logits` çıkışı ilk final model v1 ile 5.828 doğrulama penceresinde bit düzeyinde aynıdır (maks. fark 0,0; `model/manifest.json` → `extra.classification_logits_identical_to`).

### 3.2 Eğitim

Eğitim PyTorch ile CPU'da, deterministik ayarlarla yapılmıştır (`docs/REPRODUCIBILITY.md`). Ortak yapılandırma: AdamW (lr 0,003, ağırlık azaltma 0,01), OneCycle öğrenme oranı, en fazla 60 epoch, erken durdurma sabrı 15, sınıf ağırlıklı çapraz entropi, etiket yumuşatma 0,05, batch 256 (`training/configs/tinymotionnet.json`, `training/train.py`). Darbe sınıfı yarı sentetiktir: gerçek uçuş penceresine modellenmiş şok eklenir (`docs/MODEL_CARD.md`).

Seçilen konfigürasyon (E08yfw) şu önişleme ve artırımları kullanır (`benchmarks/dogrulama_2026-12-09/deneyler_dogrulama_ozeti.json`):

- **İvmede pencere içi DC çıkarımı:** yerçekimi ve eğim bileşeni kaldırılır; ardından eğitim kümesinden sabit kanal bazlı normalizasyon uygulanır.
- **Yaw/ters döndürme artırımı:** düzlem içi rastgele açı ve 180° ters montaj; ayrıca genlik ölçekleme (±%10) ve gürültü (σ 0,02) artırımı (`training/train.py`, `training/run_experiments.py`).
- **Genişlik:** 24-48-96 kanal, dropout 0,1.

Her aday 3 tohumla (1, 2, 3) eğitilmiştir. Seçim kuralı sonuçlar görülmeden yazılmıştır: ADR-0006 (2026-12-09, E05dc/E07dc sonuçlarından önce) ve uygunluk şartını değiştiren ADR-0007 (E08yf/E08yfw sonuçlarından önce). Kural: yalnızca train/validation kullanılır; uygunluk şartı yaw/ters ve ters montajda tohum ortalaması macro F1 ≥ 0,90'dır; uygunlar arasında en yüksek ortalama doğrulama F1'i seçilir; seçilen konfigürasyonun en iyi tohumu paketlenir ve test seti bu karardan sonra bir kez değerlendirilir (`docs/adr/0006-model-selection-rule.md`, `docs/adr/0007-mounting-constrained-robustness.md`). Test setine yapılan tüm erişimler `docs/EXPERIMENTS.md` erişim kaydında listelenmiştir.

### 3.3 Montaj dayanıklılığı ve E08yfw'nin seçilmesi

İlk model E03, düz montajda yüksek doğrulama skoru verirken sensör ters monte edildiğinde macro F1 0,167'ye, rastgele 3B döndürmede 0,217'ye düşmüştür (tohum 1; `benchmarks/dogrulama_2026-12-09/dayaniklilik.json`). Eğitim verisi İHA gövde çerçevesindedir, kart ise farklı yönelimde monte edilecektir; bu nedenle yalnızca temiz doğrulama skoru seçim ölçütü olarak yetersiz bulunmuştur.

3 tohum ortalamaları (yalnızca doğrulama; `docs/EXPERIMENTS.md` "Final model seçimi"):

| Aday | Temiz | Ters montaj | Yaw/ters | Rastgele SO(3) | Uygun |
|---|---|---|---|---|---|
| E05dc | 0,987 | 0,626 | 0,721 | 0,692 | hayır |
| E08yf | 0,892 | 0,882 | 0,889 | 0,760 | hayır |
| E08yfw | 0,919 | 0,914 | 0,915 | 0,743 | evet |

Kurala uyan tek aday E08yfw'dir; tohum 2 (doğrulama macro F1 0,928) paketlenmiştir (`model/manifest.json` → `extra.val_macro_f1`). Bunun bedeli açıktır: düz montajda en yüksek doğrulama skoru E05dc'dedir (0,987) ve test seti de düz montaj koşulundadır. Tam 3B döndürme dayanıklılığı (0,743) seçim şartı değildir; demo düzeneği "kart düz, düzlem içi açı serbest" varsayımına uymalıdır (ADR-0007). Ayrıca E08yfw'nin üç tohumu da masada duran kart vekil verisini (sentetik) 400/400 titreşim olarak sınıflar (`benchmarks/dogrulama_2026-12-09/dayaniklilik.json`); durağan kartta NORMAL kararı modelden değil kural tabanlı boşta kapısından gelir (`docs/EXPERIMENTS.md`).

![Montaj dayanıklılığı: düz ve ters montajda doğrulama macro F1](rapor/dayaniklilik.png)
*Şekil 2: E03, E05dc ve seçilen E08yfw için düz ve ters montajda doğrulama macro F1 (tohum ortalaması: E05dc ve E08yfw için 3, E03 için 2 tohum; kaynak `benchmarks/dogrulama_2026-12-09/dayaniklilik.json`).*

### 3.4 TIDL derlemesi

Derleme yalnızca x86-64 üzerinde, ağ erişimi kapalı Docker konteynerinde edgeai-tidl-tools `11_00_06_00` ile yapılmıştır; kartta derleme yoktur (`docs/GEMSTONE_DEPLOYMENT.md` §2). Ayarlar: INT8 (`tensor_bits` 8), `accuracy_level` 1, `c7x_firmware_version` 11_00_00_00, 64 kalibrasyon karesi ve 5 kalibrasyon iterasyonu (`model/manifest.json` → `extra.tidl.options`). Kalibrasyon pencereleri yalnızca train bölmesinden, çalışma zamanıyla aynı DC çıkarımı ve normalizasyonla üretilmiştir (mevcut 120 pencereden 64'ü kullanıldı; `model/manifest.json` → `extra.tidl.calibration`, `docs/GEMSTONE_DEPLOYMENT.md` §2).

Derleyici raporuna göre modelin tamamı tek alt-grafta hızlandırıcıya devredilmiştir: 14/14 düğüm, CPU'da kalan düğüm yok (`model/manifest.json` → `extra.tidl.nodes_delegated`, `not_delegated_nodes`). Bu bölümleme gerçek O1'de de doğrulanmıştır: resmî betiğin TIDL günlüğü "Offloaded Nodes - 14, Total Nodes - 14" yazar ve oturum sağlayıcıları `TIDLExecutionProvider`, `CPUExecutionProvider`'dır (`benchmarks/o1_2026-12-11/resmi_calistir/0rce/calistirma.log`). Kartta ölçülen hız ve CPU yükü Bölüm 4.8'dedir: bu küçük modelde TIDL, CPU'dan hızlı değildir.

| İşlem | Çalıştığı yer (derleyici raporu) |
|---|---|
| Conv ×3 (+ReLU), MaxPool ×2, GlobalAveragePool, Flatten | C7x/MMA |
| Gemm 96→3 (`logits`) | C7x/MMA |
| Gemm 96→32, Relu, Gemm 32→3 (`severity_logits`) | C7x/MMA |
| `embedding` (GAP çıkışı) | C7x/MMA, aynı alt-graftan çıkış |
| DC çıkarımı, normalizasyon, softmax, UNKNOWN eşiği, boşta kapısı, durum makinesi, şiddet yumuşatma, cihaz tabanı skoru | ARM CPU |

Kaynak: `docs/GEMSTONE_DEPLOYMENT.md` §5. Gemm'in CPU'ya alındığı yedek derleme (10/11 düğüm, v1) emülasyonda argmax uyumunu iyileştirmediği (her iki durumda 0,992) ve tek alt-graf korunmak istendiği için kullanılmamıştır (`docs/EXPERIMENTS.md` "TIDL derlemesi").

### 3.5 Kuantalama paritesi

INT8 etkisi TI'nin x86 emülasyonuyla, CPU FP32 çıktısına karşı ölçülmüştür. `test-seti/` satırındaki FP32 değeri ARM64 sunucuda CPU arka ucuyla (TIDL etkin değil), INT8 değeri x86 konteynerinde TIDL emülasyonuyla elde edilmiştir (`benchmarks/final_test_2026-12-10_v2/arm64_cpu_calistir_meta.json`, `x86_tidl_emulasyon_meta.json`). Tablonun ilk satırları O1 dışıdır; son satır gerçek O1'de, aynı kartta TIDL INT8 ile CPU FP32 karşılaştırmasıdır.

| Karşılaştırma | Veri | Sonuç | Kaynak |
|---|---|---|---|
| Sınıflandırma macro F1, FP32 (ARM64 CPU) / INT8 (x86 emülasyonu) | `test-seti/`, 480 pencere | 0,949951 / 0,949904 (fark ≈0,00005) | `benchmarks/final_test_2026-12-10_v2/arm64_cpu_calistir_sonuc.json`, `x86_tidl_emulasyon_sonuc.json` |
| `logits` argmax uyumu | `test-seti/`, 480 pencere | 0,983 | `benchmarks/final_test_2026-12-10_v2/x86_tidl_emulasyon_meta.json` → `tidl_cpu_agreement` |
| `logits` argmax uyumu | 258 doğrulama penceresi | 0,992 | `benchmarks/dogrulama_2026-12-09/tidl_karisik_hassasiyet.json` |
| `severity_logits` argmax uyumu | 258 doğrulama penceresi (172 gerçek) | 0,915 (gerçek pencerelerde 0,936) | aynı dosya, "int8 (deployed)" |
| `embedding` kosinüs benzerliği | 258 doğrulama penceresi | 0,974 | aynı dosya |
| **Gerçek O1:** `logits` argmax uyumu, TIDL INT8 (C7x) ↔ CPU FP32, aynı kart | `test-seti/`, 480 pencere | 0,9833 (en büyük logit farkı 3,03); macro F1 0,9499, şiddet macro F1 0,789 | `benchmarks/o1_2026-12-11/resmi_calistir/ozet.json` |

258 doğrulama penceresi sınıf başına 86 pencereden oluşur; darbe pencereleri yarı sentetiktir (`tidl_karisik_hassasiyet.json` → `description`). Büyük logit farkları darbe pencerelerinde görülür (normalize girişte 20–100σ); TIDL çıktısında bir logit doyar, ancak sınıf kararını nadiren etkiler (`docs/EXPERIMENTS.md`). Şiddet başlığında INT8 kaybı daha belirgindir: `test-seti/` gerçek örneklerinde şiddet macro F1 0,802 (FP32) → 0,789 (INT8 emülasyonu) (`docs/BENCHMARKS.md`). Karma hassasiyet denemeleri (yalnız şiddet başlığı veya şiddet başlığıyla birlikte gövdenin son katmanları 16 bit) 172 gerçek pencerenin en fazla 2'sinin kararını değiştirdiği ve C7x gecikmesini artırabileceği için INT8 korunmuştur (`tidl_karisik_hassasiyet.json` → `variants`, `decision`).

### 3.6 Güven kalibrasyonu

Protokol, sonuçlar görülmeden ADR-0010'da sabitlenmiştir: sıcaklık ölçekleme (`softmax(z/T)`), T yalnızca doğrulama bölmesinde NLL en küçük olacak şekilde bulunur, ECE 15 eşit genişlikte kutuyla hesaplanır ve doğrulamada ECE düşmezse T = 1 bırakılır (`docs/adr/0010-confidence-calibration.md`). Sıcaklık ölçekleme argmax'ı değiştirmediği için sınıf kararları ve macro F1 aynı kalır.

| Başlık | T | ECE doğrulama (önce → sonra) | ECE `test-seti/` (önce → sonra) |
|---|---|---|---|
| Sınıflandırma | 0,671 | 0,0434 → 0,0077 | 0,0611 → 0,0163 (480 örnek) |
| Şiddet | 0,971 | 0,0383 → 0,0345 | 0,0394 → 0,0321 (320 gerçek örnek) |

Kaynak: `benchmarks/dogrulama_2026-12-09/guven_kalibrasyonu.json`. T < 1 olması, modelin sınıflandırmada **az emin** olduğunu gösterir. Doğrulama değerleri uydurma kümesine aittir ve iyimserdir; test değeri ayrı raporlanmıştır. Şiddet başlığındaki değişiklik gürültü düzeyindedir. T, CPU FP32 logitlerinden uydurulmuştur. Gerçek O1'de TIDL INT8 çıktılarında (resmî betik, `test-seti/`) ECE 0,0640 → 0,0223'tür; T, TIDL çıktılarında ayrıca uydurulmamıştır (`benchmarks/o1_2026-12-11/resmi_calistir/ozet.json`). Çalışma zamanı kararları (UNKNOWN eşiği 0,5936, sağlık skoru) T = 1 ile doğrulandığından değiştirilmemiştir; kalibrasyon şu an çevrimdışı analizdir ve kalibre eşik (0,6566) yalnızca `model/manifest.json` → `calibration` alanında tutulur.

![Sınıflandırma başlığı için güvenilirlik diyagramı](kalibrasyon_guvenilirlik.png)
*Şekil 3: Sıcaklık ölçekleme öncesi ve sonrası güvenilirlik diyagramı (kaynak `benchmarks/dogrulama_2026-12-09/guven_kalibrasyonu.json`).*
