# ADR-0019: Sensör zinciri eşlenmiş dış doğrulama ve etiketsiz uyarlama, DronePropA (ön kayıt)

- Durum: Kabul, **sonuçlardan önce ve SP2 verisi indirilmeden önce yazıldı** (2026-12-11).
- İlgili: [ADR-0018](0018-external-validation-dronepropa.md) (sonucu olduğu gibi kalır),
  [ADR-0009](0009-device-baseline-learning.md) (öğren ve izle).
- Veri: DronePropA (doi:10.17632/ftdyxrr3c5.1, CC BY 4.0), yalnızca drone 1.

## Bağlam

ADR-0018'de dondurulmuş sınıflandırıcı DronePropA'da şans düzeyinde çıktı (pencere AUROC 0,475), öğren ve izle
zayıf kaldı (havuzlanmış AUROC 0,591). Sonradan yapılan incelemede iki eksik bulundu:

1. **Girdi zinciri eşlenmedi.** UAV-FD IMU kayıtları ArduPilot çıktısıdır; ivme 20 Hz, jiroskop 46 Hz alçak
   geçiren süzgeçten geçmiştir. ADR-0018 ise DronePropA'nın 1 kHz ham sinyalini yalnızca 375 Hz'e yeniden
   örnekledi. Ham sinyal denetiminde (model çıktısı değil) DronePropA'nın 375 Hz ivme AC RMS değerinin UAV-FD'ye
   göre birkaç kat büyük olduğu görüldü. Model her yerde "güçlü titreşim" görüyor olabilir. Bu durumda "model
   başka platforma taşınamıyor" yargısı, platform farkını değil ön işleme farkını ölçüyor olabilir.
2. **Öğren ve izle, sinyalin çoğunu atıyor.** Öznitelikler 375 Hz'de (Nyquist 187,5 Hz) hesaplanıyor. DronePropA
   pervane 1x çizgisi yaklaşık 148–150 Hz'dedir (SP1 ham sinyalinde okunmuş FFT). 2x ve 3x harmonikler 187,5
   Hz'in üstünde kalır. Ayrıca taban yalnızca tek tekrardan (R1) öğrenildi. Sınıflandırıcıya da cihaza göre
   etiketsiz bir girdi yeniden ölçeklemesi hiç denenmedi.

Bu çalışma iki soruyu cevaplar:
- **S1 (SCI-01):** Girdi zinciri UAV-FD'ye eşlenince sıfır atış sınıflandırıcı şans üstüne çıkar mı?
- **S2 (SCI-02):** Etiketsiz uyarlama (doğal hızda genişletilmiş bantlar ve harmonik oranları, çok tekrardan
  öğrenme, girdi yeniden standartlaştırma) başka platformda işe yarar mı?

Jüri modeli (`model/`) değişmez. Hiçbir ağırlık eğitilmez. Aşağıdaki tüm parametreler bu belgede sabittir.

## Karar (protokol, değiştirilmez)

### Veri

- **Doğrulama (onay) seti, hiç dokunulmamış:** drone 1, hız **SP2**, beş yörüngenin tamamı (t1–t5).
  - Sağlam: `F0_SV0_SP2_t{1..5}_D1_R{1,2,3}.mat` (15 dosya).
  - Arızalı: `F{1,2,3}_SV{1,2,3}_SP2_t{1..5}.mat` (45 dosya).
  - Adlar, zip'in merkezi dizin listesinden (yalnızca dosya adları ve boyutları; hiçbir üye verisi indirilmeden)
    okundu. SP2'de de sağlam dosya adı SP1 ile aynı kalıptadır. Toplam 60 dosya.
  - Dosyalar mevcut HTTP Range yöntemiyle alınır, her üyenin CRC32 değeri doğrulanır. Konum:
    `~/code/tiny-aero-data/external/dronepropa_sp2` (depo dışında).
- **Geliştirme seti, daha önce görüldü:** D1/SP1 (60 dosya, ADR-0018). İkincil sonuç olarak yeniden raporlanır.
  SP1 sonuçları bağımsız kanıt sayılmaz: ADR-0018'de modele verildi ve harmonik arama bandı SP1 FFT'sinden
  bilinen 1x çizgisine göre seçildi.
- SP1 üzerinde geliştirme yalnızca **ham sinyal denetimidir** (zaman adımı, havadaki süre, sağlam dosyalarda AC
  RMS). Çalıştırmadan önce hiçbir model skoru, AUROC ya da sağlam/arızalı karşılaştırması bakılmaz. Betik çökme
  riskine karşı yalnızca sentetik veriyle uçtan uca sınanır.
- **IMU birim 1 birincildir.** Birim 2 aynı protokolle tekrar ölçümüdür.
- Havadaki bölüm, eksen eşlemesi (x ekseni etrafında 180°) ve satır numaraları ADR-0018 ile aynıdır.

### Ön işleme zincirleri

- **Ham zincir (`raw`):** ADR-0018 ile aynı. 1 kHz → `resample_uniform` ile 375 Hz.
- **Eşlenmiş zincir (`matched`):** 375 Hz'e yeniden örneklemeden **önce**, 1 kHz'de 2. dereceden Butterworth
  alçak geçiren süzgeç (çift doğrusal dönüşüm, `training/prepare_data.biquad_lowpass` ile aynı katsayılar):
  - ivme 20 Hz, jiroskop 46 Hz (ArduPilot `INS_ACCEL_FILTER` / `INS_GYRO_FILTER` ile aynı);
  - nedensel (`lfilter`), ilk örnekle başlatılmış durum (`lfilter_zi`; yerçekimi basamağı geçici rejim üretmez);
  - tüm kayda uygulanır, sonra havadaki bölüm seçilir.
  - Beklenen sönüm: 1 kHz'de 187,5 Hz'de ivme süzgeci tek başına en az 40 dB (birim testiyle sınanır).
- **Doğal hız (`native`):** süzgeçsiz 1 kHz sinyal; yalnızca öğren ve izle doğal öznitelikleri için.
  - Pencere 341 örnek (≈ 0,341 s, 375 Hz'deki 128 örnekle aynı süre), adım 85 örnek (≈ 32/375 s).

### Kovaryat kayması tanısı (AC RMS)

- Her hız, IMU ve zincir (`raw`, `matched`) için geçerli ve havadaki 375 Hz pencerelerin ivme ve jiroskop AC RMS
  ortancası (`preprocessing.ac_rms`), sağlam ve arızalı ayrı ayrı.
- Başvuru: UAV-FD **eğitim** kümesi normal pencereleri (375 Hz işlenmiş veri; test uçuşları kullanılmaz).
- Rapor: DronePropA / UAV-FD oranı, süzgeç öncesi ve sonrası.
- SCI-09 için IMU 1 ve IMU 2'nin eksen başına AC RMS ve ortalama ivme vektörü (yerleşim/eksen farkı tanısı).

### Öğrenme bölümü ve katlar

- **LORO (birincil):** her yörünge t ve tekrar r ∈ {1, 2, 3} için, öğrenme bölümü L(t, r) = t'nin r dışındaki iki
  sağlam tekrarının geçerli ve boşta olmayan pencereleri. Değerlendirme: sağlam tekrar r (dışarıda tutulan) ve
  t'nin tüm arızalı dosyaları. Sonuçlar 15 kat üzerinden havuzlanır. Her sağlam dosya tam bir kez dışarıda
  tutulur.
- **R1 (ADR-0018 protokolü):** öğrenme R1; değerlendirme R2, R3 ve t'nin arızalı dosyaları.

### Değişkenler

**A. Sınıflandırıcı** (dondurulmuş model, CPU FP32, adım 32; pencere skoru = 1 − P(normal), yuvarlanmamış):

| Ad | Zincir | Girdi standartlaştırma |
|---|---|---|
| A1 | raw | manifest (UAV-FD) ortalama/std; ADR-0018'in yeni veride tekrarı |
| **A2** (S1 birincil) | matched | manifest |
| A3 | raw | AdaBN tarzı: cihaz |
| A4 | matched | AdaBN tarzı: cihaz |

- **AdaBN tarzı yeniden standartlaştırma:** manifestteki kanal ortalama/std yerine, L(t, r) pencerelerinin
  (çalışma zamanıyla aynı biçimde ivme DC'si pencere başına çıkarılmış) kanal başına ortalama ve std'si
  kullanılır. Model ağırlıkları değişmez. Çalışma zamanı seçeneği olarak `tiny_aero.baseline` içinde,
  varsayılanı kapalı olarak eklenir.
- A1/A2 öğrenme kullanmaz. Aynı kat yapısında değerlendirilir (her sağlam dosya bir kez, arızalılar aynı).

**B. Öğren ve izle** (`DeviceBaseline.fit`, Ledoit-Wolf, eşik = q99,5 × 1,5, k = 4; geçersiz ve boşta pencereler
atlanır):

| Ad | Öznitelik | Zincir | Öğrenme |
|---|---|---|---|
| B1 | `bands` 375 Hz (32 boyut) | raw | R1 (ADR-0018 tekrarı) |
| B2 | `bands` 375 Hz | raw | LORO |
| B3 | `bands` 375 Hz | matched | LORO |
| B4 | `bands_native` 1 kHz (54 boyut) | native | R1 |
| **B5** (S2 birincil) | `bands_native` 1 kHz | native | LORO |

- **`bands_native` özniteliği** (`tiny_aero.baseline`'a isteğe bağlı yeni tür; varsayılan `bands` değişmez):
  - `ood.features` ile aynı spektrum (Hann, rfft, pencere başına ivme DC'si çıkarılmış), bantlar 0–25, 25–50,
    50–95, 95–140, 140–187,5, 187,5–250, 250–350, 350–500 Hz → 6 eksen × 8 bant = 48 log güç; artı ivme ve
    jiroskop log AC RMS (2);
  - harmonik oranları (4): 1x tepe f1, üç ivme ekseninin toplam gücünün 80–166 Hz aralığındaki en büyük
    değeridir (3 × 166 < 500 Hz). Ph = h·f1 ± 5 Hz içindeki toplam güç. Öznitelikler: ivme log(P2/P1),
    log(P3/P1); jiroskop (aynı f1 ile) log(P2/P1), log(P3/P1). Log'lara `eps_power` eklenir;
  - toplam 54 boyut.
  - Varsayım: ICM-20948 1125 Hz çıkış hızında, geniş DLPF ile çalıştırılabilir. Bu varsayım kartta sınanmadı.
    Bu değişken bugünkü 375 Hz çalışma zamanı zincirini değil, olası bir doğal hız modunu ölçer.

### Ölçüler

Tümü geçerli ve boşta olmayan pencerelerde, değişken başına, IMU ve hız ayrı:
- **Birincil:** havuzlanmış pencere AUROC (dışarıda tutulan sağlam ↔ arızalı). B'de skor = skor/eşik oranı
  (farklı tabanlar karşılaştırılabilir), A'da 1 − P(normal).
- **Birincil:** **yanlış alarm bütçesinde tespit oranı.** Bütçe: dışarıda tutulan sağlam akışlarda 10 dakikada en
  fazla 1 alarm bölümü (k = 4 ardışık pencere ile başlayan, k ardışık normal pencereyle biten bölüm; her dosya ayrı
  akış). Eşik τ*, sağlam skorlar yukarıdan aşağı taranarak bütçeyi aşmayan en küçük değerdir (bu ve üstündeki tüm
  aday eşiklerde bütçe korunur). Tespit oranı: (arızalı dosya, kat) değerlendirmelerinden en az bir bölüm
  içerenlerin oranı. Ayrıca arızalılarda τ* üstündeki pencere oranı.
  - Not: τ*, değerlendirme sağlam akışlarından seçilir. Bu, ROC eğrisinde belirli bir yanlış alarm noktasının
    okunmasıdır. Sahada kullanılabilir bir eşik değildir.
- Arıza türü (F1/F2/F3) ve şiddet (SV1–SV3) başına AUROC.
- B için sabit kural (oran > 1, k = 4): sağlamda 10 dakikada bölüm sayısı ve tespit oranı.
- A için argmax: sağlam ve arızalı pencerelerde normal dışı karar oranı.
- **IMU uyumu:** değişken başına IMU 1 ve IMU 2 pencere skorlarının Spearman korelasyonu; her IMU'nun kendi τ*
  eşiğinde pencere kararlarının uyuşma oranı.

### Önceden yazılan yorum kuralları (SP2, IMU 1)

- **S1:**
  - A2 AUROC ≥ 0,65 ise README'deki "model başka platforma taşınamıyor" yargısı düzeltilir: ADR-0018'deki
    başarısızlığın önemli bir kısmı eşlenmemiş girdi zincirindendir.
  - A2 AUROC ≤ 0,60 ve süzgeç sonrası AC RMS oranı 0,5–2 aralığındaysa: eşlenmiş zincirle de başarısız, "platform
    sınırı" yargısı savunulabilir.
  - Diğer durumlar: kararsız, olduğu gibi raporlanır.
- **S2:** B5 AUROC ≥ 0,70 **ve** bütçede tespit oranı ≥ 0,5 ise öğren ve izle başka platformda etiketsiz
  çalışır denebilir (yalnızca doğal hız modu varsayımıyla). Aksi halde zayıf kalır.
- A3/A4 ve B1–B4 ikincildir. Değişkenler arasında "en iyisini seçip" birincil diye raporlamak yasaktır.

### Tek çalıştırma kuralı ve kayıt

- Betik: yeni `training/external/eval_dronepropa_v2.py`. ADR-0018 betiği ve sonucu değişmez.
- Sonuç: `benchmarks/dis_dogrulama_dronepropa_v2.json`. Dosya varsa betik yeniden çalışmayı reddeder.
  Çökmüş bir çalışma iz (`.started`) bırakır; yeniden çalıştırma yalnızca `--after-crash` ile yapılır ve sonuçta
  kayıtlıdır.
- Başlamadan önce: SP1 ve SP2'de 60'ar dosyanın tamamı ve manifestlerdeki CRC32 değerleri doğrulanır.
- Sonuç dosyası: git commit'i, ONNX sha256, tüm veri dosyalarının CRC32 listesi.
- SP1 ve SP2 tek çalıştırmada birlikte hesaplanır. Tüm değişkenler raporlanır, hiçbiri atılmaz.

### Bilinen riskler ve karıştırıcılar (önceden)

- **Arıza/oturum karışıklığı:** DronePropA'da her (arıza, şiddet, yörünge) için tek dosya vardır, tekrarı yoktur.
  Arızalı uçuşlar sağlam uçuşlardan farklı oturumlarda kaydedilmiş olabilir. Etiketsiz bir dedektör arızayı
  değil oturum farkını (pil, sıcaklık, montaj) ayırıyor olabilir. Sağlam tekrarlar arası değişkenlik bunun ancak
  bir kısmını ölçer.
- Uçuşlar manevralıdır. SP2 daha hızlıdır, manevra enerjisi daha yüksektir.
- τ* değerlendirme verisinden seçilir; sahada kullanılabilir eşik değildir (yukarıda).
- Harmonik arama bandı SP1 bilgisiyle seçildi; SP2'de 1x çizgisi bandın dışına çıkarsa harmonik öznitelikleri
  anlamsızlaşır. Bu, sonuçta ham ortanca f1 ile raporlanır.

## Çalıştırma öncesi denetim ve düzeltmeler (SP2'ye bakılmadan)

SP2 dosyaları yalnızca indirildi ve CRC32 değerleri doğrulandı; içerikleri açılmadı. Betik, ADR'ye karşı satır
satır yeniden okundu ve sentetik veriyle uçtan uca sınandı (`tests/test_external_v2.py`). Bulunan ve düzeltilen
noktalar:

- **Harmonik Nyquist denetimi:** `bands_native` kurucusu, 3 × 166 Hz'e ±5 Hz payı da ekleyip 500 Hz'i aştığı
  için hata veriyordu. Bu durumda çalıştırma çökerdi. Denetim, ADR'de yazılı koşula (3 × 166 < 500 Hz)
  indirildi; 500 Hz'in üstündeki bölmeler zaten yoktur.
- **`--check` kapsamı:** ilk taslak, ham sinyal denetimini SP2 sağlam dosyalarında da yapıyordu. ADR'ye göre
  geliştirme yalnızca SP1'de yapılır; `--check` yalnızca SP1 sağlam dosyalarına bakar.
- **Zaman damgası:** ilk taslak, düzgün olmayan zaman adımında çalışmayı durduruyordu. SP2'nin zaman adımına
  bakılmadığı için bu bir çökme riskiydi. Düzeltme: adım düzensizse kayıt doğrusal aradeğerlemeyle düzgün 1 kHz
  ızgaraya alınır (süzgeçsiz); etkilenen dosya sayısı sonuçta raporlanır (`regularised_timestamp_files`).
- **Kısa uçuş:** havadaki bölümü 1,34 s'den kısa dosyalar çökme yerine atlanır ve adları sonuçta raporlanır
  (`skipped_files_short_airborne`).
- **Çalışma zamanı koruması:** 375 Hz `Monitor`, `bands_native` türündeki bir tabanı reddeder. Bu tür yalnızca
  doğal hız penceresiyle anlamlıdır.
- **Ön kayıt sonrası bilgi:** SP1 `--check` (yalnızca sağlam dosyalar, model yok) eşlenmiş zincirin ivme AC RMS
  ortancasını ilk üç dosyada 0,23–0,34 m/s² gösterdi (ham zincir 2,2–2,5). UAV-FD eğitim normal pencerelerinin
  ortancası 0,326 m/s²'dir. Bu değerler protokolü değiştirmedi; kesin sayılar sonuç dosyasındadır.
