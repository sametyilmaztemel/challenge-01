# ADR-0021: Motorlar arası genellemeyi iyileştirme denemesi, LOMO (ön kayıt)

- Durum: Kabul, **hiçbir eğitim ya da değerlendirme çalıştırılmadan önce yazıldı** (2026-12-12). "Karar"
  bölümü sonuçlar görüldükten sonra değiştirilmez; sapma olursa "Sonuç" bölümünde gerekçesiyle yazılır.
- İlgili: [ADR-0020](0020-in-domain-statistical-rigour.md) (LOMO protokolü ve taban sonuçları),
  [ADR-0006](0006-model-selection-rule.md)/[0007](0007-mounting-constrained-robustness.md) (E08yfw tarifi),
  [ADR-0019](0019-external-validation-matched-chain.md) (girişte AdaBN tarzı yeniden standartlaştırma, dış veri).
- Sonuç dosyaları: `benchmarks/dogrulama_2026-12-13/` (her JSON `git_commit` alanı taşır).

## Bağlam

ADR-0020 (a), tek tohumla, bir-motor-dışarıda (LOMO) gerçek veri F1'ini ölçtü (`benchmarks/dogrulama_2026-12-12/lomo_cv.json`):
resmî tanımla ortanca 0,5624 (0,3742–0,7440), 2 sınıf görünümüyle ortanca 0,7399 (0,4807–0,8437). Dışarıdaki test
motoru (M4) 0,9249 verir; test motoru elverişli görünüyor. Hata türü önemli: NO_FAULT1 iki farklı katın modelinde de
yalnızca ~%45 doğru. Bazı sağlam uçuşlar, başka uçuşlarla eğitilmiş modele "titreşim" gibi görünüyor. Uçuştan uçuşa
değişkenlik, motordan motora değişkenlik kadar büyük. Bu, projenin ana bilimsel zayıflığıdır.

Bu ADR, uçuş düzeyi değişkenliği hedefleyen **en fazla üç ucuz müdahaleyi** önceden seçer ve bunları ADR-0020'nin
LOMO protokolüyle, sonuçları görmeden sabitlenmiş bir karar kuralına göre değerlendirir.

## Genel kurallar

- **Test kullanımı: yok.** Test uçuşları (NO_FAULT5, NO_FAULT6, FAULT_M4_5, FAULT_M4_10) ve `test-seti/` hiçbir
  betikte yüklenmez (`rigour_common.assert_no_test`). Test sayısı yeniden hesaplanmaz.
- **Jüri modeli değişmez.** `model/` bu çalışmada değiştirilmez. Bir aday "daha iyi" çıksa bile benimsenmesi ayrı
  bir gelecek ADR'dir ve TIDL yeniden derlemesi ile kartta yeniden doğrulama gerektirir.
- **Taban (kontrol):** ADR-0020'nin commit edilmiş tohum 1 LOMO sonuçları (`lomo_cv.json`, son dönem). Taban yeniden
  eğitilmez (aşağıdaki geri çekilme kuralı hariç).
- `training/train.py`'ye eklenen her yeni seçenek varsayılan olarak kapalıdır; kapalıyken eğitim davranışı ve
  rastgele sayı tüketimi değişmez.

## Karar (protokol, değiştirilmez)

### Adaylar (a priori, en fazla 3)

**(A) Uçuş başına test zamanı BatchNorm uyarlaması (AdaBN), etiketsiz.** Eğitim yok: ADR-0020'nin tohum 1 son dönem
kontrol noktaları (`lomo_runs/<kat>_s1/last.pt`) kullanılır. Dışarıdaki her uçuş için ayrı ayrı: modelin ağırlıkları
sabit kalır; tüm BatchNorm katmanlarının çalışma ortalaması/varyansı sıfırlanır ve o uçuşun **gerçek** pencereleriyle
(eklenmiş darbeler hariç; sahada akış gerçek sinyaldir) birikimli ortalama olarak yeniden hesaplanır (dropout kapalı).
Sonra o uçuşun tüm pencereleri (gerçek + eklenmiş darbe) bu uyarlanmış modelle sınıflandırılır. Etiket kullanılmaz;
uçuş kimliği "aynı oturum" bilgisidir (kartta bir oturum = bir uçuş). ADR-0019'daki giriş düzeyi yeniden
standartlaştırmadan farklıdır: burada iç katmanların istatistiği uyarlanır.
Bilinen risk (önceden yazılır): her UAV-FD uçuşu tek sınıftır; uçuş başına istatistik, sınıf sinyalinin bir kısmını
da "normalleştirebilir". Sonucun olumsuz çıkması mümkündür.

**(B) Uçuş düzeyi değişkenliği hedefleyen güçlü artırım.** E08yfw tarifinin mevcut artırımlarına (yaw/ters çevirme,
ölçek 0,1, gürültü 0,02) ek olarak, her eğitim penceresine:
1. **Sensör grubu kazancı:** ivme ve jiroskop için bağımsız kazanç, her biri U(0,75, 1,25) (olasılık 1).
2. **Bant sınırlı gürültü** (olasılık 0,5): her kanal için bağımsız beyaz gürültü, rFFT'de merkez frekansı
   U(2, 45) Hz, genişliği 10 Hz olan bant dışı sıfırlanır; kanal başına RMS = U(0, 0,15) × o kanalın pencere içi
   standart sapması.
3. **Küçük zaman ölçeklemesi** (rotor bandının frekans kaydırması, olasılık 0,5): s ~ U(0,9, 1,1); pencere merkezi
   çevresinde doğrusal ara değerleme, x'[i] = x(c + (i − c)·s), c = (W − 1)/2, uçlarda kenar değeri. Altı kanala aynı s.
Sıra: döndürme → ölçek → kazanç → zaman ölçekleme → bant sınırlı gürültü → beyaz gürültü.

**(C) Mixup.** α = 0,2; her mini toplu işte λ ~ Beta(0,2, 0,2), toplu işin rastgele permütasyonuyla eşleştirme,
artırım sonrası normalize girişte x̃ = λx + (1 − λ)x_π; kayıp λ·CE(y) + (1 − λ)·CE(y_π) (sınıf ağırlıkları ve
etiket yumuşatma 0,05 aynen). Mimari ve diğer tüm ayarlar E08yfw.

### LOMO protokolü (ADR-0020 (a) ile birebir aynı)

- **Katlar:** M1 → NO_FAULT1, M2 → NO_FAULT2, M3 → NO_FAULT4, M5 → NO_FAULT3, M6 → NO_FAULT1; her katta o motorun %5 ve
  %10 uçuşu + eşlenmiş sağlam uçuş dışarıda. Hazır kat verisi `~/code/tiny-aero-data/lomo_375hz/<kat>/` yeniden
  kullanılır (veri hash'leri JSON'a yazılır; ADR-0020 manifest'leriyle eşleşmezse çalıştırma durur).
- **Tarif:** E08yfw (`training/cv_lomo.py` ile aynı komut: 60 dönem, AdamW + OneCycle, sınıf ağırlıklı kayıp, ivme DC
  çıkarımı, genişlik 24-48-96, `patience=1000`, iki iş parçacığı) + yalnızca adayın değişikliği.
- **Kontrol noktası:** **son dönem** (dışarıdaki veriye bakılmaz). Dışarıdaki kümede seçilmiş en iyi dönem yalnızca
  bilgi için yazılır.
- **Tohum:** 1 (ADR-0020 tabanıyla aynı). Tohum değişkenliği ölçülmez; bu bir sınırlamadır.
- **Ölçüler:** ADR-0020 tanımlarının aynısı (`rigour_common`): gerçek veri macro F1 **resmî** tanım ve **2 sınıf
  görünümü** (normal ve titreşim F1 ortalaması); 3 sınıf macro F1; uçuş başına doğruluk (Wilson %95); kat başına
  2 sınıf görünümü için uçuş bloğu bootstrap (5 s blok, 2000 tekrar, tohum 20261212).
- **Alan içi doğrulama ölçüsü:** orijinal doğrulama bölmesi (M3 katının dışarıdaki kümesi: NO_FAULT4, M3_5, M3_10 +
  tohum 101 eklenmiş darbeler) üzerinde son dönem **3 sınıf macro F1** (resmî `classification_report`, ADR-0006'daki
  model seçim ölçüsü). Taban: 0,8944 (`lomo_cv.json`, M3_s1 son dönem). Not: bu küme aynı zamanda bir LOMO katıdır.

### Karar kuralı

Bir aday yalnızca şu üçü birlikte sağlanırsa **"daha iyi"** sayılır; aksi hâlde sonuç **olumsuz** raporlanır:
1. LOMO **2 sınıf görünümü ortancası** tabandan (0,7399) en az **0,05** yüksek (≥ 0,7899);
2. **hiçbir katta** 2 sınıf görünümü tabana göre **0,05'ten fazla düşmüyor**;
3. alan içi doğrulama 3 sınıf macro F1 tabandan (0,8944) **0,01'den fazla düşmüyor** (≥ 0,8844).

Resmî tanım ortancası ikincil olarak yan yana verilir; karara girmez. Birden çok aday kuralı sağlarsa hepsi "daha
iyi" diye raporlanır; bu çalışma aralarında seçim yapmaz ve hiçbirini benimsemez.

### Hesap bütçesi ve geri çekilme kuralı

- Eğitim bu Mac'te CPU'da, `nice` ile, **en fazla 2 eşzamanlı eğitim**, her biri 2 iş parçacığı. (B) ve (C) için 5'er
  eğitim (toplam 10). ADR-0020'de bir eğitim paylaşımlı makinede 1343–1544 s sürdü.
- **Geri çekilme:** ilk iki eğitimin ilk 5 döneminin ortalama süresinden, bir adayın tam LOMO'su (5 eğitim, 2
  eşzamanlı = 3 tur) için tahmini duvar süresi **2,5 saati aşarsa** (yani dönem başına > 50 s), (B) ve (C) **30
  dönemle** koşulur ve taban da aynı 30 dönemlik tarifle (aday değişikliği olmadan) yeniden eğitilir; karar kuralı bu
  30 dönemlik tabana göre uygulanır. Bu bir sapma olarak "Sonuç"ta yazılır. (A) eğitim gerektirmediği için her
  durumda 60 dönemlik ADR-0020 kontrol noktalarıyla değerlendirilir.
- Zaman biterse tamamlanmamış aday "koşulamadı" olarak raporlanır; kısmi kat sonuçlarıyla karar verilmez.

## Sonuç

(Henüz çalıştırılmadı.)
