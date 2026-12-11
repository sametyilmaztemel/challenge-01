# ADR-0008: Hasar şiddeti başlığı (ön kayıt)

**Tarih:** 2026-12-10. Bu protokol, şiddet başlığının **hiçbir sonucu görülmeden** yazıldı.

**Bağlam.** UAV-FD arızalı uçuşları kanat hasarını iki düzeyde etiketler: %5 (`FAULT_M*_5`) ve %10
(`FAULT_M*_10`). Mevcut model yalnızca "anormal titreşim var mı" sorusunu cevaplıyor. Teşhis için hasarın
şiddetini tahmin etmek istiyoruz.

**Karar.**
1. **Etiketler** (yalnızca gerçek pencereler; yarı sentetik darbe pencereleri şiddet eğitimine ve
   değerlendirmesine katılmaz): `yok` = NO_FAULT*, `hafif` = FAULT_M*_5, `agir` = FAULT_M*_10.
2. **Mimari:** Seçilmiş modelin (`tmn-w-375hz-dcyf-v1`, E08yfw tohum 2) gövdesi (Conv→GAP, 96 boyut)
   **dondurulur**. Üstüne ayrı bir şiddet başlığı eklenir: Gemm(96→3) ya da Gemm(96→32)–ReLU–Gemm(32→3).
   Sınıflandırma başlığı değişmez. Dışa aktarılan ONNX üç çıkış verir: `logits` (mevcut, FP32'de bit düzeyinde
   aynı olmalı), `severity_logits` ve `embedding` (96 boyut, ADR-0009 için). Tamamı TIDL'de tek alt-grafta
   çalışacak şekilde derlenir.
3. **Eğitim ve seçim:** Yalnızca eğitim bölmesi (M1, M2, M5, M6 motorlarının iki şiddeti + 3 hatasız uçuş).
   Önişleme ve artırım seçilmiş modelle aynı (ivme DC çıkarımı, yaw/ters döndürme). Başlık türü ve
   hiperparametreler yalnızca doğrulama bölmesinde (NO_FAULT4 + M3 motorunun iki şiddeti) 3 tohumla seçilir;
   ölçüt şiddet macro F1.
4. **Karşılaştırma:** Aynı bölmelerde, bant enerjisi öznitelikleriyle lojistik regresyon (klasik referans).
5. **Test:** Seçilen başlık, hiç görülmemiş **M4** motorunun iki şiddeti + NO_FAULT5/6 üzerinde **bir kez**
   değerlendirilir. Ayrıca `test-seti/` içindeki gerçek örneklerin (`grup` sütunundan türetilen şiddet etiketi)
   şiddet macro F1'i `degerlendir.sh` çıktısına ek metrik olarak yazılır. Sonuç ne olursa olsun raporlanır.
6. **Kabul ölçütü:** Sınıflandırma çıktısı FP32'de değişmemeli (maks. mutlak fark 0). Değişirse başlık
   reddedilir.

**Not.** Her motor için yalnızca birer %5 ve %10 uçuşu var. Şiddet, uçuşa özgü koşullarla (batarya, rüzgâr)
karışabilir; bu sınırlama raporlanır.

## Sonuç (2026-12-10)

Ham çıktılar: [`hasar_siddeti_secim.json`](../../benchmarks/dogrulama_2026-12-09/hasar_siddeti_secim.json),
[`hasar_siddeti_test_tek_sefer.json`](../../benchmarks/dogrulama_2026-12-09/hasar_siddeti_test_tek_sefer.json),
[`final_test_2026-12-10_v2/`](../../benchmarks/final_test_2026-12-10_v2/). Komutlar:
`python -m training.severity select` ve `python -m training.severity test` (test komutu ikinci kez çalışmayı reddeder).

**Seçim (yalnızca doğrulama: NO_FAULT4 + M3'ün iki şiddeti, 3.886 gerçek pencere).**

| Başlık | Tohum 1 | Tohum 2 | Tohum 3 | Ortalama ± std |
|---|---|---|---|---|
| linear, Gemm(96→3) | 0,811 | 0,814 | 0,812 | 0,812 ± 0,002 |
| **mlp32**, Gemm(96→32)–ReLU–Gemm(32→3) | 0,811 | 0,811 | **0,818** | 0,813 ± 0,004 |
| Bant enerjisi (32 öznitelik) + lojistik regresyon, C ∈ {0,01; 0,1; 1; 10} | — | — | — | 0,583 (C = 0,1) |

Seçilen: **mlp32, tohum 3** (val macro F1 0,818, en iyi epoch 4). Model sürümü `tmn-w-375hz-dcyf-sev-v2`.

**Kabul ölçütü (md. 6):** 5.828 doğrulama penceresinde `logits` ile v1 ONNX arasındaki maks. mutlak fark
**0,0**; ölçüt sağlandı.

**Tek seferlik test (md. 5; M4 + NO_FAULT5/6, n = 682 gerçek pencere).** Macro F1 **0,801**, doğruluk 0,834,
dengeli doğruluk 0,805. Sınıf F1: yok 0,938, hafif 0,695, ağır 0,770.

| Uçuş | Etiket | n | Doğruluk | Tahmin (yok / hafif / ağır) |
|---|---|---|---|---|
| NO_FAULT5 | yok | 160 | 0,950 | 152 / 8 / 0 |
| NO_FAULT6 | yok | 182 | 0,918 | 167 / 10 / 5 |
| FAULT_M4_5 | hafif | 153 | 0,804 | 19 / 123 / 11 |
| FAULT_M4_10 | ağır | 187 | 0,679 | 0 / 60 / 127 |

**`test-seti/` ek metriği (320 gerçek örnek, `degerlendir.sh` çıktısında `ek_metrikler.siddet_macro_f1`):**
ARM64 CPU FP32 0,802 (doğruluk 0,834); x86 TIDL INT8 emülasyonu 0,789 (doğruluk 0,825).

**Sapmalar ve notlar.**
1. `test-seti/` şiddet metriği planlandığı gibi `degerlendir.sh` çıktısına eklendi (`siddet_macro_f1`,
   `siddet_dogruluk`, `siddet_ornek_sayisi`; karışıklık matrisi `sonuc_meta.json` → `severity`). Etiket
   `grup` sütunundaki uçuş kimliğinden türetilir; yarı sentetik darbe örnekleri dışarıda kalır.
2. Protokolde lojistik regresyonun hiperparametresi yazılmamıştı. C değeri {0,01; 0,1; 1; 10} ızgarasında
   **doğrulama** macro F1'ine göre seçildi (test kullanılmadı). Referans test kümesinde değerlendirilmedi.
3. mlp32 linear başlığa göre **zayıf bir farkla** seçildi (ortalama 0,813 ↔ 0,812; fark tohumlar arası
   standart sapmanın altında). Seçim kurala uygundur ama iki başlık pratikte eşdeğerdir.
4. **INT8 kaybı şiddette daha büyük.** x86 emülasyonunda 258 doğrulama penceresinde `severity_logits` argmax
   uyumu 0,915, `logits` için 0,992; `embedding` kosinüsü 0,974
   (`benchmarks/dogrulama_2026-12-09/tidl_karisik_hassasiyet.json`). `test-seti/` şiddet macro F1'i 0,802 → 0,789.
5. Her motor için birer %5 ve %10 uçuşu olduğu için şiddet uçuş koşullarıyla karışabilir. Test uçuşu
   FAULT_M4_10'un pencerelerinin %32'si (60/187) "hafif" sayıldı.
6. TIDL derlemesi: 1 alt-graf, 14/14 düğüm C7x'te (x86 derleyici raporu; kartta doğrulanmadı).
