# Tiny-Aero Edge AI

T3 Gemstone O1 üzerinde yerel IMU anomali tespiti için geliştirilen bağımsız araştırma prototipi. **Durum: geliştirme başlangıcı; henüz eğitilmiş model veya donanım doğrulaması yoktur.**

## Problem ve kullanım senaryosu

Otonom sistemlerde anormal hareket, titreşim ve sensör verisi bozulmalarının çevrimdışı, pasif ve düşük kaynak tüketimli tespiti hedeflenmektedir. Sistem uçuş kontrolü veya aktüatör müdahalesi yapmaz.

## Donanım düzeneği

Hedef: O1'in kart üstü IMU sensörü. Kesin sürücü arayüzü, örnekleme frekansı ve fiziksel düzenek henüz doğrulanmamıştır.

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Geliştirme sürümünde kurulum ve çıkarım komutları henüz tamamlanmadı. Nihai değerlendirme repo kökünden:
```bash
sudo python3 olcum/calistir.py --takim 0rce
```

## Model

- **Mimari:** TinyMotionNet; küçük temporal CNN (tasarım adayı).
- **Model biçimi:** ONNX, TIDL INT8 hedefi.
- **Model dosyaları:** Henüz üretilmedi.
- **Görev türü:** IMU zaman serisi anomali sınıflandırması.
- **Başarım metriği ve gerekçesi:** Macro F1; sınıf dengesizliğinde sınıfların eşit ağırlıklı değerlendirilmesi.
- **Eğitim verisi:** Kaynak ve lisans araştırması bekliyor.
- **Test verisi:** Oturum/ uçuş bazında ayrılmış bağımsız test seti hazırlanacak.
- **Eğitim süreci:** Henüz gerçekleştirilmedi.
- **Hızlandırıcıya derleme:** SDK 11.0 uyumluluğu doğrulanacak.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Henüz ölçülmedi.
- **Hazır model kullanıldıysa:** Şu an kullanılmıyor.

## Sonuçlar

Henüz ölçülmüş sonuç yok. CPU, ARM64 ve fiziksel O1/TIDL sonuçları ayrı raporlanacaktır.

## Demo videosu

Henüz çekilmedi. Gerçek O1 üzerindeki kesintisiz 30–90 saniyelik canlı çalışma videosu teslim öncesi gereklidir.

## Bu yarışmadaki katkı

Tiny-Aero araştırma birikiminden esinlenen bağımsız Edge AI yarışma modülü. Bu yarışmada veri hazırlama, model eğitimi, ARM64/TIDL dağıtımı ve değerlendirme altyapısı geliştirilecektir.

## Kullanılan yapay zekâ araçları

ChatGPT: proje kapsamı ve başlangıç repo yapısı. Diğer araçların fiilî katkıları kullanıldıkça kaydedilecektir.

## Takım ve lisans

- **Takım:** 0rce
- **Takım Kaptanı:** sametyilmaztemel
- **Üyeler:** sametyilmaztemel
- **Danışman:** Yok (başlangıç varsayımı; doğrulanacak).
- **Lisans:** [MIT](LICENSE).
- **Üçüncü taraf model, veri seti ve kütüphaneler:** Seçim ve lisans doğrulaması bekliyor.
