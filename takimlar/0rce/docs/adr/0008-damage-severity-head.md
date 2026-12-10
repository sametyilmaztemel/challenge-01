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
