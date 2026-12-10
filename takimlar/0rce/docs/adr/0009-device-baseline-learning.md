# ADR-0009: "Öğren ve izle": etiketsiz cihaz tabanı (ön kayıt)

**Tarih:** 2026-12-10. Protokol, modülün **hiçbir sonucu görülmeden** yazıldı.

**Bağlam.** Sınıflandırıcı İHA verisiyle eğitildi. Başka bir makinede (masadaki fan, motor) hangi sınıfı
vereceği garanti değil (LIMITATIONS 3). Saha ürünlerinde yaygın çözüm, makinenin kendi sağlıklı çalışmasını
kısa bir süre öğrenip ondan sapmayı izlemektir. Bu yaklaşım etiket ve yeniden eğitim gerektirmez.

**Karar.**
1. **Öğrenme:** `python -m tiny_aero learn --seconds 60`. Makine normal çalışırken geçerli ve boşta
   olmayan pencerelerden öznitelik toplanır, ortalama ve büzülmeli kovaryans (Ledoit-Wolf, numpy) hesaplanır.
   Skor = Mahalanobis uzaklığı. Eşik = öğrenme skorlarının 99,5. yüzdeliği × 1,5. Sonuç
   `device_baseline.json`'a kaydedilir. Alarm için ardışık k=4 pencere şartı aranır.
2. **Öznitelikler** (iki aday): (a) 32 boyutlu bant enerjisi (6 eksen × 5 bant + 2 AC RMS; `ood.py` ile aynı),
   (b) CNN gömmesi (96 boyut, ADR-0008 ONNX'inin `embedding` çıkışı). Hangisinin varsayılan olacağı yalnızca
   **eğitim** uçuşlarında seçilir; doğrulama ve test uçuşları seçimde kullanılmaz.
3. **Sabit hiperparametreler** (önceden): öğrenme süresi 20 s (UAV uçuşları kısa), yüzdelik 99,5, çarpan 1,5,
   k=4, adım 32.
4. **Değerlendirme (UAV-FD, gerçek akışlar, IMU 0):** Her bölme için bir hatasız uçuşun ilk 20 s'si öğrenilir.
   - Doğrulama: NO_FAULT4'ten öğren.
   - Test: NO_FAULT5'ten öğren; NO_FAULT6, M4_5 ve M4_10 üzerinde değerlendir.

   Raporlanacaklar: öğrenilen uçuşun geri kalanında ve diğer hatasız uçuşta yanlış alarm epizodu/dk; arızalı
   uçuşlarda alarm altında geçen süre oranı ve pencere düzeyinde AUROC (hatasız ↔ arızalı). Uçuşlar arası
   değerlendirme olduğu için koşullar (batarya, rüzgâr) da farklıdır; sınırlama olarak yazılır.
5. **Sentetik masa senaryosu (açıkça sentetik):** ICM-20948 gürültüsü + dengeli fan titreşimi (ör. 40 Hz)
   öğrenilir. Ardından dengesizlik tonu (1× ve harmonik genlik artışı) eklenir; tespit süresi ve yanlış alarm
   raporlanır.
6. **Çalışma zamanı:** Taban dosyası varsa `Monitor` sapma skorunu ve `DEVICE_ANOMALY` epizotlarını kaydeder;
   panoda gösterir. Sınıflandırıcının kararını değiştirmez; ayrı bir katmandır.
