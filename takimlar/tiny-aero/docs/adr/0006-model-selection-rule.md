# ADR-0006: Final model seçim kuralı (sonuçlardan önce sabitlendi)

**Bağlam.** E03 (TinyMotionNet, 375 Hz) doğrulamada macro F1 0,980–0,986 verdi; ancak dayanıklılık
denetiminde (`training/robustness.py`, yalnızca doğrulama verisi) sensör 180° ters monte edildiğinde 0,167'ye,
rastgele 3B rotasyonda 0,217–0,248'e düştü ve masada duran sensör vekil verisini %100 `impact_or_shock`
olarak sınıfladı. Eğitim verisi İHA gövde çerçevesinde (FRD, durağan ivme ≈ −9,8 m/s² z), kart ise farklı
yönelimde monte edilecek. Doğrulama skoru tek başına canlı kullanım için yeterli bir seçim ölçütü değil.

**Karar (2026-12-09, E05dc/E07dc sonuçlarından önce yazıldı).**
1. Aday konfigürasyonlar, 3 tohumun ortalamasıyla değerlendirilir; yalnızca train/validation kullanılır.
2. Uygunluk şartı: `rot_random_macro_f1 ≥ 0,90` ve `flip180x_macro_f1 ≥ 0,90` (tohum ortalaması).
3. Uygun olanlar arasında en yüksek ortalama doğrulama macro F1 seçilir; fark < 0,005 ise daha az MAC'li olan.
4. Seçilen konfigürasyonun doğrulama F1'i en yüksek tohumu paketlenir; test seti bu karardan sonra
   **bir kez** değerlendirilir ve sonuç ne olursa olsun raporlanır.
5. Hiçbir aday şartı sağlamazsa en yüksek `rot_random_macro_f1`'e sahip olan seçilir ve sınırlama
   `docs/LIMITATIONS.md`'de açıkça yazılır.

`desk_rest_*` ve `desk_knock_*` ölçümleri sentetik vekildir; seçim şartı değildir, yalnızca raporlanır.
