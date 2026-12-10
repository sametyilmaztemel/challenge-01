# ADR-0011: Arızalı motorun konumu (araştırma, ön kayıt)

**Tarih:** 2026-12-10. Protokol, deneyin **hiçbir sonucu görülmeden** yazıldı.

**Bağlam.** UAV-FD altı rotorlu araçta her motor için birer %5 ve %10 kırık kanat uçuşu içerir. Dönen bir
dengesizlik, gövdede motorun konumuna bağlı bir titreşim yönü ve fazı üretir. Bu nedenle sensör gövdeye **sabit**
monte edildiğinde arızalı motorun hangisi olduğu kestirilebilir olabilir (arıza izolasyonu). Ana model montaja
dayanıklı olsun diye yön bilgisini siler (ivme DC çıkarımı + döndürme artırımı); bu görev için ayrı bir model gerekir.

**Karar.**
1. **Kapsam ve veri ayrımı:** Resmî test bölmesine ait uçuşlar (NO_FAULT5/6, FAULT_M4_5/10) bu deneyde **hiç
   kullanılmaz**. Kullanılan motorlar M1, M2, M3, M5, M6 (5 sınıf; yalnızca arızalı pencereler).
2. **Protokol (şiddetler arası):** İki kat. Kat A: %5 uçuşlarıyla eğit, %10 uçuşlarıyla değerlendir. Kat B: tersi.
   Hiperparametre ve model seçimi yalnızca her katın eğitim uçuşlarında, uçuş içi zaman bloklarıyla (ilk %80 eğitim,
   son %20 doğrulama) yapılır; değerlendirme uçuşları seçimde kullanılmaz. Raporlanan değer, iki katın
   değerlendirme sonuçlarıdır (macro F1, karışıklık matrisi; şans = 0,2).
3. **Modeller:** (a) yönü koruyan küçük CNN (TinyMotionNet-dar, DC çıkarımı ve döndürme yok, sabit montaj
   varsayımı), (b) klasik referans: eksenler arası çapraz-spektral öznitelikler (bant enerjileri + 95–140 Hz bandında
   ivme x/y faz/yön oranları) ile lojistik regresyon.
4. **Yorum:** Sonuç ne olursa olsun raporlanır. Şiddetler arası genellemede macro F1 ≥ 0,6 ise "umut verici
   araştırma bulgusu" olarak README'de yer alır, ürüne **eklenmez** (sabit montaj ve tek araç tipi varsayımı).
   Daha düşükse sınırlama olarak raporlanır.
5. **Sınırlama:** Her motor için yalnızca iki uçuş var. Şiddet ve uçuş koşulları karışabilir. Yön bilgisi kartın
   montajına bağlıdır ve masa demosuna aktarılamaz.

## Sonuç (2026-12-10)

Ham çıktı: [`ariza_izolasyonu.json`](../../benchmarks/dogrulama_2026-12-09/ariza_izolasyonu.json)
(`python -m training.fault_isolation`). Yasaklı uçuşlar (NO_FAULT5/6, FAULT_M4_*) hiç yüklenmedi.

| Model | Kat A (%5 → %10) | Kat B (%10 → %5) | Ortalama |
|---|---|---|---|
| Yönü koruyan CNN (16-32-64, 3 tohum) | 0,703 ± 0,039 | 0,420 ± 0,012 | 0,561 |
| Lojistik regresyon (56 öznitelik) | 0,520 | 0,533 | 0,527 |

Şans düzeyi 0,20. **Kural (md. 4) gereği sonuç eşik (0,6) altında: sınırlama olarak raporlanır, ürüne eklenmez.**
Modeller şans düzeyinin belirgin üstünde ama şiddetler arası genelleme kararsız; iç doğrulama F1'i 0,88–0,99 iken
uçuşlar arası 0,42–0,70, yani modeller büyük ölçüde uçuşa özgü koşulları öğreniyor.

**Sapmalar ve notlar.** (1) Lojistik regresyon öznitelikleri ön kayıttakinden geniş tutuldu (ek eksen çiftleri, jiro
yönü, AC RMS; 56 öznitelik); karar değişmez. (2) CNN iç %80 blokta eğitilip yeniden uydurulmadan değerlendirildi;
lojistik regresyon %100 ile yeniden uyduruldu. (3) Fizik kontrolü: motorların 95–140 Hz titreşim yönleri altı rotorlu
geometriyle en iyi kaydırmada 21,5° ortalama hatayla eşleşiyor, ancak rastgele açılar için aynı ölçüt ortalama 29°
veriyor (5. yüzdelik 16,5°); **fiziksel doğrulama iddiası yoktur.** Yön, aynı motorun iki şiddeti arasında da
kayıyor.
