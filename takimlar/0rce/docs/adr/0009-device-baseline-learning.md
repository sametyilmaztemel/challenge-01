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

## Sonuç (2026-12-10)

Ham çıktı: [`ogren_izle_cihaz_tabani.json`](../../benchmarks/dogrulama_2026-12-09/ogren_izle_cihaz_tabani.json)
(`python -m training.validate_baseline`; test bölümü kayıtlıysa yeniden çalıştırılmaz). Sabit hiperparametreler
md. 3'teki gibi kullanıldı (öğrenme 20 s, yüzdelik 99,5, çarpan 1,5, k=4, adım 32).

**Öznitelik seçimi (yalnızca eğitim uçuşları; NO_FAULT1'in ilk 20 s'si öğrenildi).**

| Tür | Eğitim AUROC (sağlam ↔ arızalı) | Diğer sağlam uçuşlarda en yüksek alarm süresi oranı | Kullanılabilir mi? |
|---|---|---|---|
| **bands** (32 boyut) | 0,688 | 0,056 (NO_FAULT2) | evet |
| embedding (96 boyut) | 0,722 | 0,964 (NO_FAULT2) | hayır |

Seçilen: **bands** (varsayılan `learn --features bands`; model bağı yok).

**Doğrulama (NO_FAULT4'ten öğren).**

| Tür | NO_FAULT4 kalanı: epizot/dk | FAULT_M3_5 alarm süresi | FAULT_M3_10 alarm süresi | AUROC |
|---|---|---|---|---|
| bands | 0 | %22,7 | %99,6 | 0,992 |
| embedding | 0 | %87,8 | %99,6 | 0,993 |

**Test (bir kez, yalnızca bands; NO_FAULT5'ten öğren).** NO_FAULT5 kalanında ve NO_FAULT6'da epizot 0 (0/dk).
FAULT_M4_5: 6 epizot, alarm süresi %5,8, ilk epizot 15,3 s. FAULT_M4_10: 3 epizot, alarm süresi %2,4, ilk
epizot 30,4 s. Pencere AUROC 0,937 (1.131 sağlam, 1.357 arızalı pencere).

**Sentetik masa senaryosu (SENTETİK; ICM-20948 benzeri gürültü + 40 Hz dengeli fan, 60 s öğrenme, değişiklik
180 s'de, 5 tohum).**

| Değişiklik | bands: yakalanan tohum, gecikme (medyan) | embedding: yakalanan tohum, gecikme (medyan) |
|---|---|---|
| 1× ×3 + 2× harmonik (md. 5 senaryosu) | 5/5, 0,39 s | 5/5, 0,31 s |
| 1× ×2 | 5/5, 0,39 s | 5/5, 0,31 s |
| 1× ×1,5 | 5/5, 0,48 s (en kötü 6,2 s) | 5/5, 0,31 s |
| 1× ×1,25 | 0/5 | 5/5, 0,48 s |

Değişiklik öncesi toplam 10 dk'da her iki türde yanlış alarm 0. Kontrol: arızasız, kart 5 s'de 30° eğilip yeni
konumda tutuluyor; her iki türde de 5/5 tohumda eğilme sırasında 1 epizot, yeni konumda tutulurken 0.

**Sapmalar ve notlar.**
1. **Seçim kuralı değiştirildi.** Özgün kural (yalnızca eğitim AUROC'u) embedding'i seçerdi; embedding sağlam
   eğitim uçuşlarında zamanın %48,8–96,4'ünde alarmdaydı. Kural, eğitim **ve doğrulama** embedding sonuçları
   görüldükten **sonra**, ama hiçbir embedding test koşusundan **önce** şöyle değiştirildi: bir tür ancak
   eğitimde diğer her sağlam uçuştaki alarm süresi oranı ≤ %10 ise kullanılabilir; kullanılabilir türler
   arasında eğitim AUROC'u yüksek olan kazanır (fark < 0,01 → bands). Değişiklik metni JSON'daki
   `selection.rule` alanında aynen kayıtlıdır.
2. Test **yalnızca bands için bir kez** değerlendirildi; embedding test kümesinde hiç çalıştırılmadı.
3. Doğrulama AUROC'u (0,992) eğitim (0,688) ve test (0,937) AUROC'larıyla **karşılaştırılamaz**: doğrulamada
   tek sağlam uçuş var, bu yüzden sağlam küme yalnızca öğrenilen uçuşun kalanıdır (uçuşlar arası sağlam uçuş
   yok). Eğitim ve testte sağlam küme başka bir sağlam uçuşu da içerir.
4. Uçuşlar arası değerlendirmede koşullar (batarya, rüzgâr) farklıdır. Eğitimde bands ile NO_FAULT2'de
   5,1 epizot/dk yanlış alarm görüldü; arızalı uçuşlarda sabit eşikte alarm süresi çoğunlukla düşüktür
   (testte %5,8 / %2,4). Bu katman uçuş verisinde zayıf bir ayırıcıdır; asıl hedefi sabit koşulda çalışan bir
   makinedir (masa senaryosu).
5. **Boşta kapısı bağımlılığı.** Öğrenme ve izleme, boşta kapısının (ivme AC RMS < 0,0604 m/s² ve jiro AC RMS
   < 0,0205 rad/s) "boşta" saydığı pencereleri atlar. Çok sessiz bir makinede öğrenme bitmeyebilir; `learn`
   bu durumda nedeni yazar ve `--ignore-idle-gate` seçeneği sunulur. Kartta doğrulanmadı.
6. Öğrenme UAV değerlendirmesinde 20 s'dir (uçuşlar kısa); `learn` komutunun varsayılanı 60 s'dir.
