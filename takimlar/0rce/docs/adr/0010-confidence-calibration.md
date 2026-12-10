# ADR-0010: Güven kalibrasyonu (ön kayıt)

**Tarih:** 2026-12-10. Protokol, kalibrasyonun **hiçbir sonucu görülmeden** yazıldı.

**Bağlam.** Model olasılıkları UNKNOWN eşiğinde, sağlık skorunda ve panoda doğrudan kullanılıyor. Küçük CNN'ler
genellikle aşırı emin olur; bu durumda "%90 emin" çıktısı %90 doğruluk anlamına gelmez.

**Karar.**
1. **Yöntem:** Sıcaklık ölçekleme (tek parametre T; `softmax(z / T)`). Sınıflandırma ve şiddet başlıkları için ayrı
   T. Sınıf kararı (argmax) değişmez. T, ONNX'e gömülmez; `manifest.json`'a yazılır ve CPU'da uygulanır.
2. **Uydurma:** T yalnızca **doğrulama** bölmesinde negatif log-olabilirlik en küçük olacak şekilde bulunur
   (sınıflandırma: tüm doğrulama pencereleri; şiddet: gerçek pencereler). UNKNOWN eşiği aynı kuralla (doğru sınıflanan
   doğrulama pencerelerinin 2. yüzdeliği) kalibre edilmiş olasılıklardan yeniden hesaplanır.
3. **Metrikler:** ECE (15 eşit genişlikte kutu), Brier skoru, NLL; kalibrasyon öncesi ve sonrası.
4. **Raporlama:** Doğrulama değerleri (uydurma kümesi, iyimser) ve `test-seti/` değerleri ayrı raporlanır. Test
   değerleri `degerlendir.sh` çıktısına ek metrik olarak yazılır (`ece`, `brier`). Sınıf tahminleri değişmediği için
   birincil metrik (macro F1) değişmez. Test seti hiçbir seçimde kullanılmaz.
5. **Kabul:** Doğrulamada ECE düşmezse T = 1 bırakılır ve bu raporlanır.

## Sonuç (2026-12-10)

Ham çıktı: [`guven_kalibrasyonu.json`](../../benchmarks/dogrulama_2026-12-09/guven_kalibrasyonu.json)
(`python -m training.calibrate`); güvenilirlik diyagramı [`../kalibrasyon_guvenilirlik.png`](../kalibrasyon_guvenilirlik.png).

- **Sınıflandırma:** T = 0,671, yani model **az emin** çıktı (T < 1 kalibrasyonla güveni artırır). ECE doğrulamada
  0,0434 → 0,0077, `test-seti/` üzerinde 0,0611 → 0,0163 (480 örnek). Brier 0,0851 → 0,0823 (doğrulama). Doğruluk
  ve sınıf kararları değişmedi (macro F1 aynı).
- **Şiddet:** T = 0,971. ECE 0,0383 → 0,0345 (doğrulama); fark gürültü düzeyinde, **önemli bir değişiklik yok**.
- Az eminliğin bir kısmı yarı sentetik darbe sınıfından geliyor: yalnızca darbe pencerelerinde T 0,378, yalnızca gerçek
  pencerelerde 0,714. Ortak T ile gerçek pencerelerde de ECE 0,0428 → 0,0144.
- **Uygulama kapsamı:** T ve kalibre UNKNOWN eşiği (0,6566) `manifest.json` → `calibration` alanında. Çalışma zamanı
  kararları (UNKNOWN, sağlık skoru) T=1 ile doğrulandığı için **değiştirilmedi**; kalibrasyon şu an çevrimdışı
  analizdir. `degerlendir.sh` çıktısına `ece`, `brier`, `ece_kalibre`, `brier_kalibre` eklendi (md. 4).
- T, CPU FP32 logitlerinden uyduruldu; TIDL INT8 çıktılarında ECE ayrıca doğrulanmadı.
