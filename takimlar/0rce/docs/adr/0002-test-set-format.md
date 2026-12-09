# ADR-0002: Test seti biçimi

**Bağlam.** Resmî "Test Seti Biçimleri" sayfasında sensör zaman serisi sınıflandırması için birebir biçim yok;
"Diğer" başlığı takımın biçimi README'de açıklamasını ister. `olcum/kontrol.py`; `ornekler/` klasörünü örnek
klasörü olarak tanır, 500 örnek üst sınırı önerir, dosya adlarında `[a-z0-9_-]` bekler, `siniflar.txt` ve
`etiketler.csv` adlarını muaf tutar.

**Karar.**
```
test-seti/
├── siniflar.txt     sınıf adları, model sırasıyla, 0'dan başlar
├── etiketler.csv    dosya_adi,sinif_no,sinif,grup,kaynak,ornekleme_hz,sha256
└── ornekler/        ornek_0001.csv ... — her dosya bir pencere: t,ax,ay,az,gx,gy,gz (SI birimleri)
```
`grup` = kaynak uçuş/kayıt kimliği (sızıntı denetimi için). `sha256` değerlendirmede doğrulanır.
Test örnekleri, model eğitilmeden önce sabitlenen tohum ve kurallarla seçilir (iyi tahmin edilenler seçilmez).

**Sonuçlar.** Biçim, sınıflandırma (`siniflar.txt`) ve regresyon (`ornekler/` + `etiketler.csv`) kurallarının
birleşimidir; kontrol betiğiyle uyumludur.
