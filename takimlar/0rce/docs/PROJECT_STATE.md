# Geliştirme durumu — 9 Aralık 2026

Durum: FOUNDATION. Model eğitimi, test yürütme ve O1 doğrulaması henüz yapılmadı.

## M0 kabul kriterleri
- [ ] Resmî şartname ve güncel forum açıklamalarının tam incelemesi; uyumluluk matrisi
- [ ] Lisanslı gerçek IMU veri kaynağı ve grup bazlı veri ayrımı
- [ ] Klasik baseline ve küçük temporal CNN eğitimi
- [ ] Statik ONNX export ve numerik eşdeğerlik
- [ ] Native ARM64 CPU replay testi
- [ ] SDK 11.0 TIDL derleme ve partition raporu
- [ ] Resmî evaluator ile gerçek tahminlerden sonuc.json
- [ ] Gerçek O1 sensör ve TIDL doğrulaması
- [ ] Kesintisiz canlı demo

## Uygulama kısıtları
Yalnızca takimlar/0rce altında değişiklik. Repo içinde kişisel tanımlayıcılar (şablonun istediği GitHub kullanıcı adı dışında), sunucu kimlik bilgileri veya özel proje kodu bulunmamalı. Eğitim/derleme ve çıkarım ayrıdır; nihai çıkarım yalnızca O1 üzerinde. Donanım yokken gerçek kart sonuçları raporlanamaz.

İlk teknik iş: veri lisansını ve sensör etiketlerini doğrula, train/validation/test ayrımını kayıt oturumuna göre dondur, minimum CPU replay + evaluator hattını kur. Gerçek şartname hükümleri bu planın üzerindedir.

`degerlendir.sh` şu an upstream şablonudur ve kasıtlı olarak başarısız çıkar; metrik uydurulmayacaktır.
