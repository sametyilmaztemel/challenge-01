# Veri kartı: UAV-FD türevi IMU pencereleri

Son güncelleme: 2026-12-09. Bu belgedeki bütün sayılar, belirtilen komutla
`training/configs/*.json`, veri hazırlama çıktısındaki `dataset_manifest.json` dosyaları ve
`test-seti/etiketler.csv` okunarak elde edilmiştir. Ham veri ve hazırlanmış diziler repoda değildir
(şartname md. 4: eğitim verisini paylaşmak zorunlu değildir); yalnızca test penceresi CSV'leri
`test-seti/` altındadır.

## 1. Kaynak

| Alan | Değer |
|---|---|
| Veri seti | UAV-FD (UAV Fault Dataset) |
| DOI | [10.5281/zenodo.7648996](https://doi.org/10.5281/zenodo.7648996) |
| Lisans | CC BY 4.0 |
| Platform | Gerçek hexarotor, ArduPilot uçuş yazılımı |
| Uçuşlar | 18: `NO_FAULT1`–`NO_FAULT6` (arızasız) ve `FAULT_M{1..6}_{5,10}` (m numaralı motorda %5 / %10 kırık pervane kanadı) |
| Kullanılan kanallar | IMU ivme `AccX/Y/Z` (m/s²) ve açısal hız `GyrX/Y/Z` (rad/s), ArduPilot gövde ekseni FRD; havada olma tespiti için ESC `RPM` |
| Kayıt hızı | IMU mesajları ~387 Hz, düzensiz zaman damgası |
| Kart üstü filtre | Kayıt öncesi ArduPilot alçak geçiren filtreleri: `INS_ACCEL_FILTER` 20 Hz, `INS_GYRO_FILTER` 46 Hz |
| Kişisel veri | Yok (yalnızca araç telemetrisi) |

Atıf:

> A. Baldini, L. D'Alleva, R. Felicetti, F. Ferracuti, A. Freddi, A. Monteriù, "UAV-FD: a dataset for actuator
> fault detection in multirotor drones", 2023 International Conference on Unmanned Aircraft Systems (ICUAS),
> doi: [10.1109/ICUAS57906.2023.10156060](https://doi.org/10.1109/ICUAS57906.2023.10156060).
> Veri: Zenodo, doi: 10.5281/zenodo.7648996, CC BY 4.0.

## 2. Sınıf taksonomisi ve gerekçesi

`test-seti/siniflar.txt` sırasıyla (0'dan başlar):

| No | Sınıf | Tanım | Etiket kaynağı |
|---|---|---|---|
| 0 | `normal` | Arızasız uçuşun havadaki bölümü | Gerçek (NO_FAULT uçuşları) |
| 1 | `abnormal_vibration` | Kırık pervane kanadının yarattığı mekanik titreşim | Gerçek (FAULT_M* uçuşları, uçuş düzeyinde etiket) |
| 2 | `impact_or_shock` | Kısa süreli darbe / şok | **Yarı sentetik**: gerçek pencereye fiziksel biçimli darbe eklenir (§4.4) |

Ayrım ilkeleri:

- **Mekanik arıza ≠ hareket ≠ sensör arızası.** Titreşim sınıfı mekanik bir arızayı (pervane hasarı), darbe
  sınıfı dış bir olayı temsil eder. Sensör/veri arızaları (donma, doyma, zaman damgası boşluğu, sonlu olmayan
  değer, sıra dışı örnek) bir model sınıfı **değildir**: kural tabanlı doğrulayıcı
  (`src/tiny_aero/preprocessing.py`, `validate_window`) ayrı raporlar. Doğrulayıcı bulguları
  `sonuc.json` → `ek_metrikler.gecersiz_pencere_orani` ve `tahminler.csv` → `dogrulayici_bulgulari` alanlarına
  yazılır; birincil metriğe (macro F1) **katılmaz** ve model doğruluğu olarak sayılmaz.
- Darbe sınıfı yarı sentetiktir; bu durum `test-seti/etiketler.csv` dosyasının `kaynak` sütununda açıkça
  yazılır: `uavfd-gercek` (sınıf 0 ve 1) ve `uavfd-gercek+sentetik-darbe` (sınıf 2). Darbe parametreleri her
  örnek için `test-seti/kaynak_bilgisi.json` içindedir.
- Etiket uçuş düzeyindedir: FAULT uçuşunun her penceresi `abnormal_vibration` sayılır. Pencere düzeyinde
  "arızanın etkisi bu pencerede görünüyor mu" bilgisi yoktur; bu bir etiket gürültüsü kaynağıdır.

## 3. Ayrım protokolü ve sızıntı önleme

Ayrım **uçuş düzeyindedir** ve herhangi bir model eğitilmeden önce `training/configs/dataset.json` içinde
sabitlenmiştir (`_comment`: "Pre-registered on 2026-12-09 before any model training").

| Bölme | Uçuşlar | IMU örnekleri |
|---|---|---|
| train | NO_FAULT1–3, FAULT_M1_5/10, FAULT_M2_5/10, FAULT_M5_5/10, FAULT_M6_5/10 | 0, 1, 2 |
| val | NO_FAULT4, FAULT_M3_5/10 | 0, 1, 2 |
| test | NO_FAULT5, NO_FAULT6, FAULT_M4_5/10 | yalnızca 0 (`test_imu_ids`) |

Sızıntı önlemleri:

1. Bir uçuş yalnızca bir bölmeye girer; aynı uçuşun bütün IMU örnekleri aynı bölmededir.
   `prepare_data.py` bölmeler arası uçuş kesişimini `assert` ile denetler; `train.py` train/val kesişimini
   yeniden denetler.
2. Test motoru (M4) eğitimde ve doğrulamada hiç görülmez; model "yeni motor" üzerinde ölçülür.
3. Normalizasyon istatistikleri (kanal başına ortalama/std) yalnızca train bölmesinden hesaplanır ve
   `dataset_manifest.json` → model `manifest.json` ile taşınır. Pencere başına normalizasyon yapılmaz.
4. Darbe pencereleri yalnızca aynı bölmenin gerçek pencerelerinden üretilir (train içinde train, test içinde
   test), sabit tohumlarla (`seeds`: val 101, test 202, test alt örnekleme 303; train havuzu `seed + 1000`).
5. Model seçimi yalnızca doğrulama macro F1 ile yapılır; `train.py` test bölmesini yüklemez.
6. `test-seti/` örnekleri, sabit tohumla, sınıf başına eşit sayıda rastgele seçilir; iyi tahmin edilen
   örnekler seçilmez (ADR-0002).

Doğrulama (2026-12-09):

```bash
python - <<'EOF'
import csv, json, hashlib
from pathlib import Path
rows = list(csv.DictReader(open('test-seti/etiketler.csv')))
cfg = json.load(open('training/configs/dataset.json'))
trval = set(cfg['split']['train']) | set(cfg['split']['val'])
print({r['grup'].upper().replace('-', '_') for r in rows} & trval)          # set()
print(sum(hashlib.sha256(Path('test-seti/ornekler', r['dosya_adi']).read_bytes()).hexdigest() != r['sha256'] for r in rows))  # 0
EOF
```

### 3.1 Ayrım revizyonu (eğitimden önce)

`dataset.json` → `_revision_1` (2026-12-09, hâlâ eğitimden önce): ilk test ayrımı (tek normal uçuş,
stride = pencere) yalnızca 206 pencere / 48 normal pencere veriyordu. NO_FAULT5 teste, NO_FAULT4 doğrulamaya
alındı; test stride'ı 100 Hz'de 64'e (%50 örtüşme, yalnızca IMU 0) indirildi. Revizyon herhangi bir model
sonucuna bakılmadan yapıldı. Bundan sonra ayrım ve tohumlar değiştirilmez.

## 4. Ön işleme

`training/prepare_data.py` (deterministik):

1. **Havada olma bölümü:** altı motorun ESC RPM medyanı, IMU zaman eksenine enterpole edilir;
   `RPM > 3000` (`rpm_threshold`) olan ilk ve son örnekten içeri doğru **±3 s** (`airborne_margin_s`) kırpılır.
2. **Sürekli parçalar:** 50 ms'den büyük zaman boşluklarında kayıt parçalara bölünür; pencere boşluk üzerinden
   dikilmez.
3. **Kenar örtüşmesi önleyici yeniden örnekleme:** hedef hızdan yüksek kaynakta önce 0,45 × hedef hız kesimli
   pencereli-sinc FIR (31 dokulu, Hamming), sonra düzgün ızgaraya doğrusal enterpolasyon
   (`src/tiny_aero/preprocessing.py`, `resample_uniform`).
4. **Pencereleme:** 128 örneklik pencereler, kanal sırası `ax, ay, az, gx, gy, gz`, SI birimleri.

| Yapılandırma | Hız | Pencere | Pencere süresi | train/val stride | test stride |
|---|---|---|---|---|---|
| `dataset.json` | 100 Hz | 128 | 1,28 s | 32 | 64 |
| `dataset_375hz.json` | 375 Hz | 128 | 0,341 s | 64 | 128 |

### 4.4 Yarı sentetik darbe

`inject_impact`: 1 kHz'de yarım sinüs darbe (süre 3–25 ms, genlik 1,5–8 g, rastgele yön, pencerenin orta
%70'inde rastgele başlangıç) + isteğe bağlı sönümlü 15–40 Hz yapısal salınım + bağlı jiroskop geçici tepkisi
(0,3–3 rad/s). Darbe, kayıttaki kart üstü filtreleri taklit etmek için 2. derece Butterworth ile ivmede 20 Hz,
jiroskopta 46 Hz alçak geçiren süzgeçten geçirilir, sonra hedef hızda örneklenir ve gerçek pencereye eklenir.
Train bölmesinde darbeler diskte saklanmaz; `train.py` eğitim başında aynı fonksiyonla üretir.
`test-seti/` içinde 160 darbe örneğinin 66'sının taban penceresi sette gerçek (normal/titreşim) örnek olarak da
yer alır (480 örnek, 414 ayrı taban penceresi; `test-seti/kaynak_bilgisi.json`). Tekrar test bölmesinin
içindedir.

## 5. Sınıf sayıları

Kaynak: `dataset_manifest.json` → `splits.*.counts`; train darbe sayısı `train.py` formülüyle
(`int(n_train * 0.3333 / (1 - 0.3333))`, havuz tohumu `seed + 1000`, seed 1) `inject_impact` çalıştırılarak
üretildi.

```bash
python -c "import json;m=json.load(open('<out_dir>/dataset_manifest.json'));[print(s,v['n'],v['counts']) for s,v in m['splits'].items()]"
```

**100 Hz (`uavfd_100hz_w128`)**

| Bölme | normal | abnormal_vibration | impact_or_shock | Toplam |
|---|---|---|---|---|
| train (diskte) | 1686 | 5586 | 0 | 7272 |
| train (eğitimde, darbe eklenmiş) | 1686 | 5586 | 3635 | 10907 |
| val | 492 | 1516 | 1003 | 3011 |
| test (tam bölme) | 180 | 179 | 179 | 538 |
| `test-seti/` (repoda) | 160 | 160 | 160 | 480 |

**375 Hz (`uavfd_375hz_w128`)**

| Bölme | normal | abnormal_vibration | impact_or_shock | Toplam |
|---|---|---|---|---|
| train (diskte) | 3273 | 10737 | 0 | 14010 |
| train (eğitimde, darbe eklenmiş) | 3273 | 10737 | 7003 | 21013 |
| val | 954 | 2932 | 1942 | 5828 |
| test (tam bölme) | 342 | 340 | 340 | 1022 |

Repodaki `test-seti/` (2026-12-09): 480 örnek, hepsi `ornekleme_hz = 375`; uçuş dağılımı fault-m4-10 131,
no-fault6 126, fault-m4-5 114, no-fault5 109; `kaynak` dağılımı sınıf 0 ve 1 için `uavfd-gercek` (160 + 160),
sınıf 2 için `uavfd-gercek+sentetik-darbe` (160).

Sınıf dengesizliği: train'de titreşim pencereleri normalin ~3,3 katıdır (FAULT uçuşu sayısı fazla). Eğitimde
sınıf ağırlıklı çapraz entropi kullanılır (`train.py`); birincil metrik macro F1'dir.

Sinyal aralıkları (hazırlanmış diziler, `max |·|`): train ivme 1,24 g (100 Hz) / 1,25 g (375 Hz), jiroskop
107,7 / 109,6 °/s; darbe içeren val/test pencerelerinde ivme en çok 6,33 g, jiroskop en çok 173,9 °/s.

## 6. Örnekleme hızı bulgusu (100 Hz ve 375 Hz)

Aynı uçuş ayrımı, tohum ve TinyMotionNet yapılandırmasıyla (`E03_tmn_standard`, seed 1, `pool=true`,
9795 parametre) **doğrulama** sonuçları (`runs/*/run.json` → `val`; özet `benchmarks/dogrulama_2026-12-09/deneyler_dogrulama_ozeti.json`):

| Hız | val macro F1 | F1 normal | F1 abnormal_vibration | F1 impact_or_shock |
|---|---|---|---|---|
| 100 Hz | 0,686 | 0,316 | 0,751 | 0,993 |
| 375 Hz | 0,980 | 0,957 | 0,986 | 0,997 |

Yorum: 100 Hz'de normal ile titreşim ayrımı zayıftır (normal F1 0,316); 375 Hz'de ayrılabilir. Muhtemel neden,
kırık kanadın ürettiği titreşim bileşenlerinin 50 Hz Nyquist sınırının üzerinde kalması ve 100 Hz'e inerken
kenar örtüşmesi önleyici süzgeçle bastırılmasıdır (kayıttaki jiroskop filtresi 46 Hz, ivme filtresi 20 Hz
olsa da filtre geçiş bandı dışı tamamen sıfırlamaz).

Klasik karşılaştırmalar ve çok tohumlu sonuçlar: [EXPERIMENTS.md](EXPERIMENTS.md) (ham özetler
`benchmarks/dogrulama_2026-12-09/`). **Seçilen hız 375 Hz'dir**; `test-seti/` 375 Hz yapılandırmasıyla
(`python -m training.prepare_data --config training/configs/dataset_375hz.json --export-test-set`) üretilmiştir
ve kart üstü ICM-20948 375 Hz ODR ile yapılandırılır ([SENSOR_INTEGRATION.md](SENSOR_INTEGRATION.md)). Test
bölmesi, model dondurulduktan sonra değerlendirilmiştir (erişim kaydı: [EXPERIMENTS.md](EXPERIMENTS.md)).

## 7. Yeniden dağıtım, lisans ve yapılan değişiklikler

`test-seti/ornekler/*.csv` dosyaları UAV-FD'den türetilmiştir ve **CC BY 4.0** koşullarıyla yeniden dağıtılır.
Repoda kullanılacak atıf metni:

> Bu klasördeki IMU pencereleri UAV-FD veri setinden türetilmiştir: A. Baldini, L. D'Alleva, R. Felicetti,
> F. Ferracuti, A. Freddi, A. Monteriù, ICUAS 2023, doi:10.1109/ICUAS57906.2023.10156060; veri:
> doi:10.5281/zenodo.7648996, lisans CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
> **Yapılan değişiklikler:** havadaki bölüm kırpıldı; düzgün ızgaraya kenar örtüşmesi önleyici süzgeçle yeniden
> örneklendi; 128 örneklik pencerelere bölündü; `kaynak = uavfd-gercek+sentetik-darbe` olan pencerelere
> yarı sentetik darbe sinyali eklendi. Orijinal yazarlar bu değişiklikleri onaylamış değildir.

Repoda ham `.mat` dosyası ya da tam bölme dizisi bulunmaz.

## 8. Bilinen sınırlamalar

- Tek araç, tek arıza türü (pervane kanadı hasarı), sınırlı uçuş sayısı: test bölmesinde 2 normal ve
  2 arızalı uçuş vardır; sonuçların güven aralığı geniştir.
- Darbe sınıfı yarı sentetiktir; gerçek çarpışma/darbe kayıtlarına genellemesi kanıtlanmamıştır.
- Eğitim verisi ArduPilot'un kart üstü filtrelerinden geçmiştir; O1 üzerindeki ICM-20948 farklı sensör,
  farklı montaj ve farklı titreşim ortamıdır (alan kayması). Kart üzerindeki canlı veri, yarışma test setinin
  parçası değildir.
- Etiketler uçuş düzeyindedir (§2).

İlgili belgeler: `docs/adr/0002-test-set-format.md`, `docs/COMPETITION_COMPLIANCE.md`,
`docs/THIRD_PARTY_NOTICES.md`, `docs/adr/0004-dataset-and-taxonomy.md`.
