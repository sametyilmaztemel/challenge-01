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
