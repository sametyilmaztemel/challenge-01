# Sensör entegrasyonu: kart üstü ICM-20948

Son güncelleme: 2026-12-11.

> **Durum (2026-12-11):** varsayılan **yoklamalı okuma kipi (`poll`) gerçek O1 kartında çalıştırıldı**
> ([`benchmarks/o1_2026-12-11/README.md`](../benchmarks/o1_2026-12-11/README.md) §4, §5, §9): kısa okumada
> 375,0 Hz ve 0 kayıp, öz-test tepkisi ölçüldü; ancak 15 dakikalık dayanıklılık testinde etkin hız 372,0 Hz'e
> düştü ve pencerelerin %2,4'ü `timestamp_gap` ile geçersiz sayıldı (§9). Bunun için **donanım FIFO kipi
> (`fifo`) eklendi; FIFO kipi kartta HENÜZ DOĞRULANMADI**, yalnızca yazmaç simülatörüyle test edildi
> (§3b). DLPF seçimi ile eksen dönüşümü (§5, §6) hâlâ kartta doğrulanmadı.

## 1. Donanım bağlantısı

| Alan | Değer | Kaynak |
|---|---|---|
| Sensör | TDK InvenSense ICM-20948 (3 eksen ivme + 3 eksen jiroskop + AK09916 manyetometre) | docs.t3gemstone.org, O1 IMU sayfası |
| Arayüz | SPI, kullanıcı alanında `/dev/spidev0.3` (IIO sürücüsü yok, doğrudan `SPI_IOC_MESSAGE` ioctl) | O1 IMU sayfası; temel aygıt ağacı `invensense,icm20948-spidev` |
| SPI modu | Mod 3 (CPOL=1, CPHA=1), 8 bit/kelime | Veri sayfası; `SpidevTransport` |
| Saat | ≤ 7 MHz (aygıt ağacı `spi-max-frequency = 7000000`); sürücü varsayılanı 1 MHz | `SPI_MAX_SPEED_HZ`, `speed_hz=1_000_000` |
| Okuma | Adres baytının 7. biti = 1 (`READ_FLAG = 0x80`), ardından ardışık (burst) okuma | Veri sayfası |
| Kullanılan kanallar | İvme, jiroskop, sıcaklık. Manyetometreye (yardımcı I2C) dokunulmaz | `icm20948_spi.py` |

Kod: `src/tiny_aero/sensors/icm20948_spi.py` — `SpidevTransport`, `Icm20948Config`, `Icm20948Provider`
(`SensorProvider` arayüzü, `is_live=True`). Yalnızca Python standart kütüphanesi kullanılır. CLI:
`python -m tiny_aero live --backend tidl --device /dev/spidev0.3 --seconds 30`.

## 2. Yazmaç haritası özeti (kullanılanlar)

| Banka | Adres | Ad | Kullanım |
|---|---|---|---|
| hepsi | 0x7F | `REG_BANK_SEL` | Banka seçimi (`bank << 4`) |
| 0 | 0x00 | `WHO_AM_I` | Beklenen değer **0xEA** |
| 0 | 0x03 | `USER_CTRL` | `I2C_IF_DIS` (0x10): yalnızca SPI |
| 0 | 0x06 | `PWR_MGMT_1` | `DEVICE_RESET` (0x80), `SLEEP` (0x40) |
| 0 | 0x07 | `PWR_MGMT_2` | (varsayılan: tüm eksenler açık) |
| 0 | 0x03 | `USER_CTRL` | `FIFO_EN` (0x40): yalnızca `fifo` kipinde |
| 0 | 0x12 / 0x1B | `INT_ENABLE_2` / `INT_STATUS_2` | `FIFO_OVERFLOW_EN` / `FIFO_OVERFLOW_INT` [4:0] (okununca temizlenir); INT bacağı kullanılmaz |
| 0 | 0x2D–0x3A | `ACCEL_XOUT_H` … `TEMP_OUT_L` | 14 baytlık blok: ivme (6), jiroskop (6), sıcaklık (2); büyük-endian int16 |
| 0 | 0x66 / 0x67 | `FIFO_EN_1` / `FIFO_EN_2` | `fifo`: `FIFO_EN_1` = 0, `FIFO_EN_2` = 0x1E (ivme + jiroskop X/Y/Z, sıcaklık yok) |
| 0 | 0x68 / 0x69 | `FIFO_RST` / `FIFO_MODE` | Sıfırlama 0x1F sonra 0x00; kip 0x1F = anlık görüntü (dolunca yazmayı keser) |
| 0 | 0x70–0x72 | `FIFO_COUNTH/L`, `FIFO_R_W` | Bayt sayısı (13 bit, tek ardışık okuma); veri kapısı (ardışık okuma adres artırmadan FIFO'dan bayt çeker) |
| 2 | 0x00 | `GYRO_SMPLRT_DIV` | Jiroskop örnekleme bölücüsü |
| 2 | 0x01 | `GYRO_CONFIG_1` | `GYRO_DLPFCFG` [5:3], `GYRO_FS_SEL` [2:1], `GYRO_FCHOICE` [0] |
| 2 | 0x09 | `ODR_ALIGN_EN` | İvme/jiroskop ODR hizalama |
| 2 | 0x10–0x11 | `ACCEL_SMPLRT_DIV_1/2` | İvme örnekleme bölücüsü (12 bit) |
| 2 | 0x14 | `ACCEL_CONFIG` | `ACCEL_DLPFCFG` [5:3], `ACCEL_FS_SEL` [2:1], `ACCEL_FCHOICE` [0] |
| 2 | 0x02 | `GYRO_CONFIG_2` | `XGYRO_CTEN`/`YGYRO_CTEN`/`ZGYRO_CTEN` [5:3] öz-test (DS-000189 §10.3); yalnızca `--stimulus selftest` ve `selftest` komutu yazar |
| 2 | 0x15 | `ACCEL_CONFIG_2` | `AX/AY/AZ_ST_EN_REG` [4:2] öz-test (§10.16); oku-değiştir-yaz, diğer bitler korunur; kapanışta temizlenir |

Dönüşüm: ivme `raw × 9.80665 / LSB_per_g` (m/s²), jiroskop `raw × π/180 / LSB_per_dps` (rad/s), sıcaklık
`raw / 333.87 + 21` (°C). ±8 g için 4096 LSB/g, ±2000 °/s için 16,4 LSB/(°/s).

## 3. Başlatma sırası (`_init_chip`)

1. Banka 0; `PWR_MGMT_1 |= DEVICE_RESET`; 100 ms bekle.
2. `PWR_MGMT_1 &= ~SLEEP`; 20 ms bekle.
3. `USER_CTRL |= I2C_IF_DIS`.
4. `WHO_AM_I` oku; 0xEA değilse `SensorError` ve taşıyıcı kapatılır.
5. Banka 2: `GYRO_CONFIG_1` ← DLPFCFG + FCHOICE=1, sonra FS_SEL; `ACCEL_CONFIG` aynı düzen.
6. `GYRO_SMPLRT_DIV` ← div; `ACCEL_SMPLRT_DIV_1` ← 0, `ACCEL_SMPLRT_DIV_2` ← div; `ODR_ALIGN_EN` ← 1.
7. Banka 0'a dön.

Sıra, `t3gemstone/examples` deposundaki `imu` örneğine (Apache-2.0) başvurularak yeniden yazılmıştır; kod
kopyalanmamıştır.

Örnekleme (`poll` kipi; `fifo` için §3b): mutlak son tarihli zamanlama (sapma birikmez), gecikmeli okumalar `stats.late`/`stats.dropped`,
ardışık 10 SPI hatasında `SensorError`. Tümü 0xFF ya da 0x00 olan blok "veri yolu şüpheli" (`valid=0`);
±32767/−32768 ham değer doyma olarak işaretlenir.

## 3b. Okuma kipi: `poll` ve `fifo`

| | `poll` (varsayılan) | `fifo` |
|---|---|---|
| Nasıl | Ana makine zamanlayıcısı her periyotta (375 Hz'de 2,67 ms) 14 baytlık veri yazmaçlarını okur | Çip her örneği kendi 512 baytlık FIFO'suna yazar (12 bayt: ivme XYZ + jiroskop XYZ); sürücü her `fifo_drain_samples` periyotta (varsayılan 8 → 21,3 ms) tüm tam çerçeveleri boşaltır |
| Python süreci bekletilirse | Bir periyottan uzun her bekleme örnek kaçırır (`stats.late`, `stats.dropped`) | FIFO 42 tam çerçeve (375 Hz'de 112 ms) tutar; daha kısa beklemeler kayıpsızdır |
| Zaman damgası | Okuma anındaki saat | Nominal ODR'den yeniden kurulur (aşağıda) |
| Kartta | **Çalıştırıldı** (O1 README §4, §9) | **Doğrulanmadı** |

Neden: O1 dayanıklılık testinde (README §9) kayıplar, sürücünün zamanlayıcıyla tek tek okumasından geldi;
Linux süreci kısa süre beklettiğinde örnek kaçıyordu. FIFO bu bekleme süresini 112 ms'ye kadar çipin
tamponuna bırakır.

Seçim: `live`, `record` ve `learn` için `--imu-read-mode poll|fifo`; verilmezse `TINY_AERO_IMU_READ_MODE`
ortam değişkeni (betik değiştirmeden denemek için), o da yoksa `poll`. Servis (`serve`) için yapılandırma
anahtarı `"imu_read_mode": "poll"|"fifo"` (varsayılan `poll`; servis ortam değişkenine bakmaz). Kod:
`Icm20948Config.read_mode`. **Varsayılan, kartta doğrulanana kadar `poll` kalır.**

`fifo` kipinin ayrıntıları (`icm20948_spi.py`, `Icm20948Provider._drain_fifo`):

- **Başlatma:** §3'teki sıra aynen yapılır (bölücü, DLPF, ölçek değişmez), sonra FIFO kapatılır,
  `FIFO_EN_1/2` temizlenir, anlık görüntü kipi ve taşma durum biti açılır, FIFO sıfırlanır, ivme + jiroskop
  FIFO'ya yönlendirilir ve `USER_CTRL.FIFO_EN` açılır.
- **Boşaltma döngüsü:** `INT_STATUS_2` (taşma) → `FIFO_COUNTH/L` → tam çerçeveler `FIFO_R_W` üzerinden,
  SPI aktarımı başına en çok `fifo_max_burst_frames` çerçeve (varsayılan 42 → 1 adres + 504 bayt; spidev
  çekirdek modülünün varsayılan tampon sınırının altında olması beklenir — bu sınır O1'de ölçülmedi) →
  `TEMP_OUT` bir kez.
- **Çerçeve çözme:** 12 bayt, veri yazmaçlarıyla aynı eksen sırası, bayt sırası ve işaret; ölçekleme,
  doyma ve "veri yolu şüpheli" işaretleri `poll` ile aynı koddan geçer (`_validity`).
- **Sıcaklık:** FIFO'ya yazılmaz; her boşaltmada `TEMP_OUT` bir kez okunur ve o boşaltmanın tüm
  örneklerinin `meta.temp_c` alanına yazılır (yavaş değişen bir büyüklük).
- **Zaman damgaları:** çerçeve `i` için `t_anchor + (i − i_anchor) × periyot` (sayaç tabanlı, birikimli
  yuvarlama yok). Her boşaltmada en yeni çerçevenin beklenen zamanı (sayı okunduktan sonraki saat − yarım
  periyot) ile tahmin karşılaştırılır; çapa farkın %10'u kadar, en çok çerçeve sayısının %2'si kadar
  kaydırılır. Böylece nominalden %2'ye kadar sapan bir çip saati basamaksız izlenir. Sayı okuması kendisi
  bir periyottan uzun sürdüyse karşılaştırma atlanır. Zaman çizelgesi saatin 8 periyottan fazla gerisinde
  kalırsa yeniden çapalanır (`meta.timestamp_reanchor`, görünür bir boşluk olur). Çip nominalden %2'den
  fazla hızlıysa zaman çizelgesi saatin önüne geçer; 8 periyottan fazla öndeyse her boşaltmada en çok yarım
  periyot geri çekilir (sıra bozulmaz, aynı `meta.timestamp_reanchor` işareti). Her iki düzeltme de
  `stats.timestamp_reanchors`'a sayılır.
- **Taşma:** `FIFO_OVERFLOW_INT` ya da sayı ≥ 512 → FIFO sıfırlanır (`stats.fifo_resets`). FIFO'daki çerçeveler
  de atılır; 512, 12'nin katı olmadığından dolu FIFO yarım çerçeveyle bitebilir. Sonraki ilk boşaltma saate
  yeniden çapalanır; iki zaman damgası arasındaki kayıp `stats.dropped`'a eklenir, ilk örnek
  `meta.fifo_reset = "overflow"` ve `meta.fifo_lost` taşır. **Kayıp gizlenmez:** zaman damgalarındaki gerçek
  boşluk doğrulayıcının `timestamp_gap` bulgusunu üretir.
- **Yarım çerçeve:** sayı 12'nin katı değilse (çip o anda yazıyor) o döngüde okunmaz, sonraki döngüye
  bırakılır. Art arda 2 döngü sürerse çerçeve hizası kaybolmuş sayılır ve FIFO sıfırlanır
  (`fifo_reset = "misaligned"`); hizası şüpheli veri asla çözülmez. Bu erteleme yüzünden
  `fifo_drain_samples` en çok 12'dir (3 × 12 = 36 < 42).
- **Hatalar:** SPI hatası `stats.read_errors`'a sayılır ve FIFO sıfırlanır (yarım okunmuş çerçeve hizayı
  bozabilir; `fifo_reset = "read_error"`). 512'den büyük sayı (ör. 0xFF okuyan boşta veri yolu) ve
  0,25 s'den (ya da 4 boşaltma periyodundan) uzun süre hiç dolmayan FIFO da okuma hatasıdır. Art arda
  `max_consecutive_errors` (10) hatada `SensorError`. Hiç örnek üretmeyen taşma/hiza sıfırlamaları da aynı
  sayaca girer: çerçeve düzeni hiç tutmazsa (ör. çipin FIFO çerçevesi varsayılan 12 bayt değilse) sürücü
  sonsuza dek sıfırlamak yerine `SensorError` verir (`... drains without a sample`).
- **Öz-test (ADR-0013):** `selftest` komutu her zaman `poll` kullanır (tepki her `set_self_test`
  çağrısından hemen sonra ortalanır; FIFO önce anahtarlamadan önce kuyruğa girmiş çerçeveleri verirdi).
  `live --stimulus selftest*` de `poll`'a döner ve uyarı basar; sürücü `stimulus` ile `fifo`'yu birlikte kabul
  etmez. Öz-test ölçümü bu nedenle O1'de çalıştırıldığı gibi kalır.
- **Kuru çalıştırma** (`TINY_AERO_DRY_RUN=1`): simülatör FIFO'yu da modeller; FIFO hızı bölücüden
  hesaplanır.

Simülatör (`sim_icm20948.py`): `FIFO_EN`, `FIFO_EN_2`, `FIFO_MODE` (akış / anlık görüntü), `FIFO_RST`,
`FIFO_COUNTH/L`, `FIFO_R_W` ve okununca temizlenen `INT_STATUS_2` taşma bitleri; test kancaları
`split_next_frame` (yarım yazılmış çerçeve), `fifo_fail_reads` (yarıda kesilen okuma) ve doğrudan `fifo`
erişimi (hizanın kayması). Belgelenmiş yazmaç davranışının modelidir; gerçek çipin zamanlamasının değil.

**Bir sonraki kart oturumunda yapılacak (S6):** aynı koşulda (kart masada hareketsiz)
`TINY_AERO_IMU_READ_MODE=fifo python -m tiny_aero live --backend tidl --seconds 900` (ya da
`--imu-read-mode fifo`) çalıştırılıp `training/soak_summary.py` ile README §9'daki `poll` sonucu (372,0 Hz,
%2,4 `timestamp_gap`) ile karşılaştırılacak; `sensor_stats` içindeki `fifo_resets`, `dropped`, `late` ve
`read_errors` kaydedilecek. Ayrıca kısa bir `record --imu-read-mode fifo` ile FIFO çerçevelerinin `poll` ile
aynı eksen/işareti verdiği (durgunlukta `az ≈ −9,7 m/s²`, README §4) kontrol edilecek. Sonuç olumluysa
varsayılan `fifo` yapılır; o zamana kadar `poll` kalır.

S6 kart kontrol listesi (`fifo` kipinin DS-000189'a karşı yeniden doğrulanmamış varsayımları; kartta takılma
ya da hiza sorunu görülürse ilk bakılacak yerler):

- **Çerçeve boyutu 12 bayt** (yalnızca ivme + jiroskop, sıcaklık yok, yardımcı I2C yok). Kartta
  `SensorError: ... drains without a sample` ya da sürekli `fifo_reset = "misaligned"` görülürse ilk şüpheli
  budur: `FIFO_COUNT` art arda okunup artışın 12'nin katı olup olmadığına bakılmalı.
- **`FIFO_RST` bırakma değeri:** sürücü `0x1F` yazıp `0x00` ile bırakıyor. InvenSense başvuru sürücüsünün
  yalnız FIFO 0'ı ayakta tutacak biçimde `0x1E` ile bıraktığı belirtiliyor; `0x00` büyük olasılıkla
  zararsızdır ama FIFO dolmazsa (`not filling`) `0x1E` denenmeli.
- **`FIFO_MODE = 0x1F`** (anlık görüntü kipi): taşma davranışı (`INT_STATUS_2` biti, sayı ≥ 512) kartta
  kısa bir bilinçli duraklatmayla gözlenmeli.

## 4. Örnekleme hızı

DLPF etkinken `ODR = 1125 / (1 + div)` Hz.

| div | ODR | Not |
|---|---|---|
| 10 | 102,27 Hz | Yalnızca 100 Hz ablasyon modeli için |
| 2 | **375,0 Hz** | **Sürücü varsayılanı ve seçilen model**: 375 Hz modelle birebir; `divider_for_rate(375)` → 2 |

`odr_hz(2)` = 375.0 (komut: `PYTHONPATH=src python -c "from tiny_aero.sensors.icm20948_spi import odr_hz; print(odr_hz(2))"`).
Seçilen model 375 Hz'dir; `live` komutu bölücüyü `manifest.sample_rate_hz` değerinden türetir
(`divider_for_rate`) ve elde edilen ODR modelden %1'den fazla farklıysa uyarı basar (`cli.py`, `cmd_live`).

SPI yükü (hesap): 375 Hz'de örnek başına 15 baytlık okuma (1 adres + 14 veri) 1 MHz'de 120 µs veri yolu
süresidir; 2,67 ms periyoda göre küçüktür. Python ioctl ek yükü ve kullanıcı alanı zamanlama titreşimi
gerçek O1'de ölçüldü (2026-12-11, `benchmarks/o1_2026-12-11/`): 3 s ham okumada 1125 örnek, 375,0 Hz, 0 kayıp, örnek
aralığı medyan 2,67 ms, en çok 3,78 ms. 15 dakikalık TIDL testinde ise etkin hız 372,0 Hz'e indi (~%0,8 örnek kaçtı)
ve pencerelerin %2,4'ü `timestamp_gap` ile geçersiz sayıldı: zamanlayıcıyla yoklama, Linux süreci kısa süre
beklettiğinde örnek kaçırıyor. Düzeltme ICM-20948 donanım FIFO'su ile okumadır (yapılmadı;
[`LIMITATIONS.md`](LIMITATIONS.md) md. 28). Gerekirse saat 7 MHz'e kadar artırılabilir.

## 5. Filtre ve ölçek seçimi (eğitim verisini taklit)

UAV-FD kaydı ArduPilot'un kart üstü filtrelerinden geçmiştir: `INS_ACCEL_FILTER` 20 Hz,
`INS_GYRO_FILTER` 46 Hz. ICM-20948'in en yakın DLPF ayarları (veri sayfası, 3 dB bant genişliği):

| Sensör | Önerilen DLPFCFG | 3 dB bant | Eğitim verisindeki filtre | Sürücü varsayılanı |
|---|---|---|---|---|
| İvme | **4** | 23,9 Hz | 20 Hz | 4 (23,9 Hz) |
| Jiroskop | **3** | 51,2 Hz | 46 Hz | 3 (51,2 Hz) |

Sürücü varsayılanı (`Icm20948Config()`) bu yapılandırmadır:

```python
Icm20948Config(accel_fs_g=8, gyro_fs_dps=2000, accel_dlpf=4, gyro_dlpf=3, sample_rate_div=2)
```

Filtre türleri aynı değildir (ArduPilot 2. derece yazılım süzgeci, ICM-20948 donanım DLPF'si); bant genişliği
yakınlığı yalnızca birinci yaklaşıklıktır. Önemli risk: modelin en çok dayandığı ~100 Hz rotor bileşeni
([`EXPERIMENTS.md`](EXPERIMENTS.md)) hem 20 Hz eğitim süzgecinin hem 23,9 Hz ICM-20948 DLPF'sinin durdurma
bandındadır; bu bileşenin modele ulaşması filtrelerin sızıntısına bağlıdır ve iki zincirde farklı olabilir.
Kart üstündeki en büyük alan farkı riski budur; kartta doğrulanmadı (kart hareketsizdi). DLPF öykünmesinde
(ADR-0020 (f), kart ölçümü değil) mevcut ayar gerçek veri F1'ini yaklaşık 0,10 düşürüyor
([`LIMITATIONS.md`](LIMITATIONS.md) md. 8).

Tam ölçek: ±8 g / ±2000 °/s (O1 `imu` örneğiyle aynı). Hazırlanmış verideki en büyük mutlak değerler
(`np.abs(x).max()`, train/val/test, 100 ve 375 Hz): train ivme 1,25 g, jiroskop 109,6 °/s; yarı sentetik darbeli
pencerelerde ivme en çok 6,33 g, jiroskop en çok 173,9 °/s. İkisi de seçilen ölçeğin altındadır. Ölçek sınırı
(hesap): ±8 g → 7,9998 g, ±2000 °/s → 1998,0 °/s.

## 6. Eksen ve yönelim

- Eğitim verisi ArduPilot gövde ekseni **FRD**'dedir (x ileri, y sağ, z aşağı). Ölçülen özgül kuvvet nedeniyle
  havada asılı durumda `az ≈ −g`'dir; train ortalaması `az = −9.738 m/s²` (100 Hz `norm_mean`).
- ICM-20948 kendi sağ el eksen takımındadır; O1 kartındaki montaj yönü (hangi eksen kartın hangi kenarına
  bakar, çip üst/alt yüzde mi) belgelenmemiştir. Kart düz ve yüzü yukarıdayken çipin z ekseni yukarı bakıyorsa
  durgunlukta `az ≈ +g` okunur; FRD'ye geçiş için en az x ekseni etrafında 180° dönüş, yani `(x, −y, −z)`,
  gerekir. **Bu bir varsayımdır.** Gerçek O1'de kart düz dururken `az = −9,71 m/s²` okundu, yani yerçekimi ekseninin
  işareti eğitim verisiyle aynı (`benchmarks/o1_2026-12-11/README.md` §4); x/y eşlemesi hareketle doğrulanmadı.
- Yapılacak: kartta 6 yönlü durağan ölçümle (her eksen sırasıyla +g/−g) 3×3 dönüşüm matrisi belirlenip
  sürücüde ivme ve jiroskoba aynı matris uygulanacak (şu an uygulanmıyor). Normalizasyon train ortalamasıyla
  yapıldığı için eksen işareti yanlışsa `az` kanalı ~2g kayar ve model girdisi dağılım dışına çıkar.
  Seçilen modelde ivme DC'si pencere içinde çıkarıldığı için (`manifest.accel_dc_removal`) bu kayma oluşmaz;
  dönüşüm matrisi (S3) yalnızca düzlem dışı montajda gerekir.
- Seçilen modelde düzlem içi dönüş + ters çevirme artırımı (`rotate_mode: yaw_flip`) ve ivme DC çıkarımı
  kullanıldı ([ADR-0007](adr/0007-mounting-constrained-robustness.md)). Tam 3B rastgele dönüş artırması
  (`E07`, `E07dc`) doğrulama başarımını düşürdüğü için seçilmedi ([`EXPERIMENTS.md`](EXPERIMENTS.md)).
  Artırma yönelim farkına dayanıklılık sağlar; düzlem dışı montajda dönüşüm matrisinin yerini tutmaz.
- Ayrıca alan kayması vardır: eğitim verisi uçan bir hexarotordan, canlı veri masadaki/elle tutulan bir karttan
  gelir. Canlı demo sonuçları test seti metriğiyle karşılaştırılmaz.

## 6b. Öz-test uyarımı (uzaktan demo, ADR-0013)

Veri sayfası §4.13: öz-test tepkisi = öz-test açıkken çıkış − kapalıyken çıkış. Rev 1.3 metninde tepkinin
büyüklüğü verilmiyor; kartta `python -m tiny_aero selftest` ile ölçülür (`scripts/board_day.sh` adımı). Gerçek
O1'de ölçülen (2026-12-11): ivme 442,8 / 436,8 / 532,5 mg (x / y / z, gürültü std ~1,2 mg), jiroskop 111,2 / 130,8 /
150,7 dps (gürültü ~0,09 dps); simülatörün varsayılan 100 mg'ı gerçeğin ~4–5 katı altındaydı
(`benchmarks/o1_2026-12-11/oturum_olcumleri/selftest.json`).
`live --stimulus selftest|selftest-accel|selftest-gyro` her örnekten önce kontrol dosyasını (en çok 10 Hz)
okur ve bitleri yalnızca durum değiştiğinde yazar (bank 2 → yaz → bank 0). Kaynak kimliği
`icm20948-spi+selftest` olur, örneklerin `meta` alanında `stimulus` ve `stimulus_mode` taşınır. Bu kartın
hareketi değildir. Simülatör: `training/sim_icm.py` (varsayılan büyüklükler), testler: `tests/test_stimulus.py`.

## 7. Testler

`tests/test_sensors.py`, gerçek aygıt yerine yazmaç düzeyinde bir sahte ICM-20948 kullanır: ioctl numaraları
ve `spi_ioc_transfer` düzeni, başlatma sırası, FS/DLPF bitleri, bayat banka kurtarma, WHO_AM_I hatası,
büyük-endian ayrıştırma, birim dönüşümleri, doyma/ölü veri yolu işaretleme, mutlak son tarihli zamanlama,
gecikme/okuma hatası sayaçları, kapatma; ayrıca CSV oynatma ve sentetik sağlayıcılar.

FIFO kipi testleri (`test_fifo_*`): çerçeve ayrıştırma ve sayı yazmacı, yapılandırma sınırları, başlatma
yazmaçları, `poll` ile birebir aynı ölçekleme/işaret ve doyma/ölü veri yolu işaretleri, kilitli çipte tam
nominal aralık, nominalden sapan çip saatinin (371–379 Hz) sapma birikmeden izlenmesi, taşmada sıfırlama +
kayıp sayımı + doğrulayıcıda görünen boşluk, yalnız taşma bayrağı, FIFO derinliğinden kısa beklemede kayıpsızlık,
yarım çerçeve, hiza kaybı, aktarım boyu sınırı, okuma hatası ve kalıcı hata, olanaksız sayı ve dolmayan
FIFO, CLI/servis seçimi. `test_fifo_survives_host_jitter_that_makes_poll_mode_lose_samples`, ana makine
beklemelerini (ortalama 2 ms aşım, %1 olasılıkla 20–80 ms duraklama) simüle eder: aynı koşulda `poll`
örnek kaybeder ve `timestamp_gap` üretir, `fifo` kaybetmez. Bu bir simülasyondur, kart ölçümü değildir.

```bash
python -m pytest tests/test_sensors.py -q      # 2026-12-11: 84 passed
```

## 8. Açık işler

| No | İş | Ayrıntı |
|---|---|---|
| S1 | `cmd_live` ODR'yi manifestten almalı | **Tamamlandı** (`cli.py` `cmd_live`: `divider_for_rate(manifest.sample_rate_hz)`; DLPF sürücü varsayılanı 4/3) |
| S2 | Doğrulayıcı doyma eşiği | **Tamamlandı**: `ValidatorConfig.accel_limit` ±8 g × 0,995, `gyro_limit` ±2000 °/s × 0,995 (`preprocessing.py`) |
| S3 | Eksen dönüşüm matrisi | §6 |
| S4 | Kartta doğrulama | **Yapıldı (2026-12-11):** 375,0 Hz, 3 s'de 0 kayıp ve 0 okuma hatası, 25 s ve 15 dk canlı akış (`benchmarks/o1_2026-12-11/`). Açık: FIFO kipi (S6), DLPF/eksen (§5, §6) |
| S5 | Root gereksinimi | **Kontrol edildi:** `/dev/spidev0.3` root:spi 660; oturumda root ile çalışıldı (`oturum_olcumleri/on_kontrol.txt`) |
| S6 | FIFO kipinin kartta doğrulanması | §3b: 900 s `live --imu-read-mode fifo`, README §9 `poll` sonucu ile karşılaştırma; olumluysa varsayılan `fifo` |
