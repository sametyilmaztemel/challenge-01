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
- **Ön kayıt sonrası bilgi:** SP1 `--check` (yalnızca sağlam dosyalar, model yok) eşlenmiş zincirde ivme AC RMS
  değerinin UAV-FD düzeyine indiğini gösterdi. Bu bilgi protokolü değiştirmedi. Kesin oranlar aşağıdaki sonuç
  bölümündedir.

## Sonuç (2026-12-11): S1 için "platform sınırı" savunulabilir; S2 kuralı geçildi ama karıştırıcı nedeniyle kanıt sayılmaz

Kaynak: `benchmarks/dis_dogrulama_dronepropa_v2.json`. Tek çalıştırma, çökme yok (`after_crash_rerun: false`),
commit `19bb59d`. Sonuç dosyasında `git_dirty_team_dir: true` yazar. Bunun nedeni, kökenin çalışma işareti
(`.started`) yazıldıktan sonra kaydedilmesidir. Çalıştırmadan hemen önce takım klasörü temizdi. Sonradan betik,
kökeni işaretten önce kaydedecek şekilde düzeltildi (yalnızca sonraki çalıştırmalar için). Bu yüzden güncel
betiğin sha256 değeri sonuçtaki `script_sha256` ile aynı değildir; sonucu üreten betik `19bb59d` commit'indeki
sürümdür.
- **Ön kayıt:** bu ADR'nin protokol bölümü `247f597` commit'iyle, SP2'nin tek baytı indirilmeden önce kaydedildi.
  SP2 indirmesi bu commit'ten sonra başladı. İndirme, fetcher'ın `--speed` seçeneğiyle, bu seçenek henüz
  commit'lenmeden (`19bb59d`'den önce) yapıldı. Bütünlüğe etkisi yoktur: 60 dosyanın tamamının CRC32 değeri
  doğrulandı ve sonuç dosyasına yazıldı.
- **ADR-0018 betiğinin kökeni:** düzeltme listesi, `training/external/eval_dronepropa.py` dosyasına köken
  alanları (git commit, CRC listesi) eklenmesini bu iş paketine vermişti. Ön kayıt gereği ADR-0018 betiği
  değiştirilmedi; betik tek çalıştırma kuralıyla sonuç dosyası varken zaten çalışmaz, yani eklenen alanlar hiç
  kullanılmazdı. ADR-0018 sonucunun kökeni git geçmişinden okunur: betik `2df5a20`, sonuç `3e12c23`. Bu madde
  WP-5'e geri bırakılmıştır.
- SP2'de 1, SP1'de 4 dosyanın zaman adımı düzensizdi ve 1 kHz ızgaraya alındı. Hiçbir dosya atlanmadı.
- Tüm sayılar IMU 1, SP2 (onay seti) içindir. Aksi yazıyorsa belirtilmiştir.

**Kovaryat tanısı (sağlam, ivme AC RMS ortancası / UAV-FD eğitim normal = 0,326 m/s²):**

| | Ham zincir | Eşlenmiş zincir |
|---|---|---|
| SP2 IMU 1 | 8,41 × | 0,90 × |
| SP2 IMU 2 | 15,22 × | 0,78 × |
| SP1 IMU 1 | 7,29 × | 0,80 × |

Jiroskop AC RMS oranı eşlenmiş zincirde 0,35–0,37 ×'tir. Jiroskop, UAV-FD'ye göre daha sakindir; süzgeç bu
farkı kapatmaz. Harmonik 1x tepe ortancası sağlam ve arızalı dosyalarda 152,5 Hz'dir (arama bandının içinde).

**A. Sınıflandırıcı (pencere AUROC; bütçede tespit oranı):**

| | SP2 IMU 1 | SP2 IMU 2 | SP1 IMU 1 |
|---|---|---|---|
| A1 ham / manifest | 0,534; 0,02 | 0,597; 0,02 | 0,475; 0,16 |
| **A2 eşlenmiş / manifest** | **0,449; 0,04** | 0,409; 0,00 | 0,433; 0,16 |
| A3 ham / AdaBN tarzı | 0,580; 0,35 | 0,591; 0,32 | 0,478; 0,06 |
| A4 eşlenmiş / AdaBN tarzı | 0,536; 0,19 | 0,475; 0,16 | 0,448; 0,04 |

- Eşlenmiş zincirde sağlam pencerelerin argmax ile anomali sayılma oranı 0,969'dur (ham zincirde 0,692). Girdi
  genliği UAV-FD düzeyine inse de model sağlam uçuşu "normal" görmez.
- **S1 kararı (önceden yazılan kurala göre):** A2 AUROC 0,449 ≤ 0,60 ve süzgeç sonrası ivme AC RMS oranı 0,90
  (0,5–2 aralığında). Eşlenmiş zincirle de başarısız: **"platform sınırı" yargısı savunulabilir.** ADR-0018'deki
  başarısızlık yalnızca eşlenmemiş girdi zincirinden kaynaklanmıyor. README'deki yargı korunabilir. Yine de
  ifadeye şu eklenmeli: dış testin ilk sürümü süzgeçsiz 1 kHz zinciriyle yapıldı; eşlenmiş zincirle tekrarlandı
  ve sonuç değişmedi.
- AdaBN tarzı yeniden standartlaştırma (A3) en yüksek sınıflandırıcı değeridir (0,580), ama 0,65 eşiğinin
  altındadır ve SP1'de etkisizdir (0,478).

**B. Öğren ve izle (pencere AUROC; bütçede tespit oranı; sabit kuralda tespit oranı):**

| | SP2 IMU 1 | SP2 IMU 2 | SP1 IMU 1 | SP1 IMU 2 |
|---|---|---|---|---|
| B1 bands 375, R1 (ADR-0018) | 0,846; 0,71; 0,29 | 0,777; 0,84; 0,00 | 0,591; 0,00; 0,00 | 0,579; 0,22; 0,00 |
| B2 bands 375, LORO | 0,835; 0,67; 0,21 | 0,753; 0,52; 0,01 | 0,610; 0,04; 0,01 | 0,627; 0,27; 0,00 |
| B3 bands 375 eşlenmiş, LORO | 0,827; 0,83; 0,13 | 0,740; 0,30; 0,00 | 0,606; 0,01; 0,01 | 0,625; 0,17; 0,00 |
| B4 bands_native, R1 | 0,904; 0,89; 0,24 | 0,838; 0,87; 0,11 | 0,578; 0,09; 0,07 | 0,605; 0,44; 0,02 |
| **B5 bands_native, LORO** | **0,894; 0,67; 0,15** | 0,812; 0,60; 0,04 | 0,643; 0,11; 0,04 | 0,663; 0,26; 0,02 |

- SP2 IMU 1, B5 arıza türü AUROC: F1 0,782, F2 0,904, F3 0,994. Şiddete göre 0,862 / 0,902 / 0,917.
- **S2 kararı (önceden yazılan kurala göre):** B5 AUROC 0,894 ≥ 0,70 ve bütçede tespit 0,667 ≥ 0,5. Kural
  geçildi. Ancak bu, **etiketsiz uyarlamanın işe yaradığına kanıt sayılmamalıdır**:
  - Değiştirilmemiş ADR-0018 yöntemi (B1) de SP2'de 0,846 verir. SP1'de ise aynı yöntem 0,591'dir. Artışın
    büyük kısmı yöntemden değil, SP2 verisinden gelir.
  - Aynı B5 yöntemi SP1'de 0,643 AUROC ve 0,11 tespit oranıyla kuralı geçemez. SP1'in daha önce görülmüş olması
    bu farkı açıklamaz.
  - F3 (yüzey kesiği) neredeyse kusursuz ayrılır (0,99). Bu, önceden yazılan arıza/oturum karışıklığıyla
    tutarlıdır ama onu kanıtlamaz: SP2 arızalı uçuşları, sağlam tekrarlardan farklı bir oturumda kaydedilmiş olabilir.
    Mevcut veriyle bu dışlanamaz.
  - Sabit kural (q99,5 × 1,5) sağlam uçuşlarda hiç yanlış alarm üretmez, ama arızaların ancak %15'ini yakalar
    (SP2 IMU 1, B5). Bütçedeki tespit oranı, değerlendirme verisinden okunmuş bir ROC noktasıdır; sahada
    kullanılabilir bir eşik değildir.
- **Doğal hız ve harmonik öznitelikleri:** SP2'de 375 Hz bantlarına göre tutarlı, küçük bir artış verir (IMU 1:
  R1'de 0,846 → 0,904, LORO'da 0,835 → 0,894; IMU 2'de de aynı yönde). SP1'de karışıktır (R1'de 0,591 → 0,578,
  LORO'da 0,610 → 0,643).
- **Çok tekrardan öğrenme (LORO, R1'e karşı):** SP1'de küçük artış, SP2'de küçük düşüş. Tutarlı bir etki yok.
- **Eşlenmiş zincir öğren ve izle için** (B3, B2'ye karşı) belirgin bir fark yaratmaz.

**IMU 1 ↔ IMU 2 (SCI-09):**
- Ham zincirde IMU 2'nin ivme AC RMS değeri IMU 1'in yaklaşık iki katıdır (SP2: 4,96'ya karşı 2,74 m/s²).
  1 kHz eksen dağılımı da farklıdır: IMU 2'de z ekseni baskındır (z std 7,74, x 1,35 m/s²; IMU 1'de 5,24 ve
  2,89). Ortalama ivme vektörleri ikisinde de +z yönündedir. Fark, eksen eşlemesinden değil, sensörlerin gövdeye
  farklı yerleşiminden ve titreşim yolundan gelir. ADR-0018'deki dosya AUROC farkı (0,511'e karşı 0,329) bu
  yerleşim farkıyla tutarlıdır.
- Pencere skorlarının Spearman korelasyonu: sınıflandırıcı ham zincirde düşük (A1: 0,07 SP2, 0,13 SP1), AdaBN
  tarzı ölçeklemede yüksektir (A3: 0,97 / 0,89). Öğren ve izlede SP2'de 0,75–0,78, SP1'de 0,59–0,66'dır.
- SP2'de öğren ve izle kararları, her IMU'nun kendi τ* eşiğinde pencerelerin %75–85'inde uyuşur.

**README için (WP-1 entegrasyonu):**
- "Sınıflandırıcı başka platforma taşınamaz" yargısı **desteklenir**: eşlenmiş zincir ve AdaBN tarzı
  standartlaştırmayla da AUROC ≤ 0,60'tır (en yüksek değer: SP2 IMU 2, A1, 0,597).
- "Öğren ve izle başka platformda zayıf (0,58–0,59)" ifadesi **düzeltilmeli**: SP2'de 0,74–0,90 AUROC elde
  edildi (IMU 1: 0,83–0,90; IMU 2: 0,74–0,84). SP1'de 0,58–0,66'da kaldı. Arıza/oturum karışıklığı dışlanamadığı için bu, aktarılabilirliğin kanıtı
  değildir. Sabit eşikte arıza yakalama düşüktür (≤ %29).
