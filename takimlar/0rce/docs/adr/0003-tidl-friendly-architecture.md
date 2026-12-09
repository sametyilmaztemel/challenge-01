# ADR-0003: TIDL uyumlu TinyMotionNet mimarisi

**Bağlam.** TIDL 11.00 desteklenen operatör belgesi (edgeai-tidl-tools `docs/supported_ops_rts_versions.md`):
Conv ve Pool için yatay/dikey stride eşit olmalı; MaxPool yalnızca 1×1/2×2/3×3 çekirdek, stride 1/2 ile
doğrulanmış; GlobalAveragePool H×W ≤ 1024; Gemm transA=0. `MaxPool (1,2) stride (1,2)` doğrulanmış listede yok
ve CPU'ya düşebilir. Derleme yalnızca x86 üzerinde yapılır (kart üzerinde derleme yok).

**Karar.** Zaman ekseni W olacak şekilde NCHW `[1,6,1,128]`; zamansal evrişim Conv2d `(1,k)`, BatchNorm dışa
aktarımda Conv'a katlanır, opset 11, statik şekil, batch 1. İki aday:
* `pool=True`: Conv→ReLU→MaxPool(1,2) ×2 → Conv → GAP → Gemm (16-32-64 genişlikte ≈9,9K parametre, ≈0,45M MAC)
* `pool=False`: stride-1 Conv ×3 → GAP → Gemm (aynı parametre, ≈1,2M MAC)

Seçim; TIDL derleyicisinin raporladığı alt-graf sayısı ve hızlandırıcıya aktarılan düğüm oranına göre yapılır
(`training/tidl/compile_report.json`). Tüm düğümleri tek alt-grafta hızlandırıcıya veren aday tercih edilir.

**Sonuç.** Yer tutucu modellerle iki aday da tek alt-grafta derlendi (11/11 ve 9/9 düğüm, 11_00_08_00);
`pool=True` kullanıldı: MAC'i daha düşük, doğrulama F1'i daha düşük değil (E03 0,982 ↔ E03np 0,975, tek tohum). Final derlemede (`tmn-w-375hz-dcyf-v1`, `pool=True`, 24-48-96,
TIDL 11_00_06_00): 1 alt-graf, 11/11 düğüm C7x'te, Gemm dahil (x86 derleyici raporu; kartta doğrulanmadı).
Ayrıntı: [`docs/GEMSTONE_DEPLOYMENT.md`](../GEMSTONE_DEPLOYMENT.md) §5.
