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
