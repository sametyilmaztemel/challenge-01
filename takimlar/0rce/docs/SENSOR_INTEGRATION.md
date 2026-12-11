# Sensör entegrasyonu: kart üstü ICM-20948

Son güncelleme: 2026-12-09.

> **Durum: GERÇEK O1'DE ÇALIŞTI (2026-12-11, uzaktan erişim kartı, kart hareketsiz).** `/dev/spidev0.3`
> (root:spi 660) üzerinden 375,0 Hz okuma, öz-test tepkisi ve 15 dakikalık canlı akış ölçüldü
> ([`benchmarks/o1_2026-12-11/`](../benchmarks/o1_2026-12-11/README.md)). Kartta doğrulanmayanlar: DLPF'nin titreşim
> altındaki etkisi, hareketle eksen eşlemesi (yalnızca yerçekimi işareti görüldü) ve donanım FIFO'lu okuma
> (yoklamalı okuma 15 dakikada pencerelerin %2,4'ünde zaman boşluğu üretti; `docs/BLOCKERS.md` B11).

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
| 0 | 0x2D–0x3A | `ACCEL_XOUT_H` … `TEMP_OUT_L` | 14 baytlık blok: ivme (6), jiroskop (6), sıcaklık (2); büyük-endian int16 |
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

Örnekleme: mutlak son tarihli zamanlama (sapma birikmez), gecikmeli okumalar `stats.late`/`stats.dropped`,
ardışık 10 SPI hatasında `SensorError`. Tümü 0xFF ya da 0x00 olan blok "veri yolu şüpheli" (`valid=0`);
±32767/−32768 ham değer doyma olarak işaretlenir.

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

```bash
python -m pytest tests/test_sensors.py -q      # 2026-12-09: 51 passed
```

## 8. Açık işler

| No | İş | Ayrıntı |
|---|---|---|
| S1 | `cmd_live` ODR'yi manifestten almalı | **Tamamlandı** (`cli.py` `cmd_live`: `divider_for_rate(manifest.sample_rate_hz)`; DLPF sürücü varsayılanı 4/3) |
| S2 | Doğrulayıcı doyma eşiği | **Tamamlandı**: `ValidatorConfig.accel_limit` ±8 g × 0,995, `gyro_limit` ±2000 °/s × 0,995 (`preprocessing.py`) |
| S3 | Eksen dönüşüm matrisi | §6 |
| S4 | Kartta doğrulama | **Yapıldı (2026-12-11):** 375,0 Hz, 3 s'de 0 kayıp ve 0 okuma hatası, 25 s ve 15 dk canlı akış (`benchmarks/o1_2026-12-11/`). Yeni iş: donanım FIFO'lu okuma (15 dk'da %2,4 `timestamp_gap`) |
| S5 | Root gereksinimi | **Kontrol edildi:** `/dev/spidev0.3` root:spi 660; oturumda root ile çalışıldı (`oturum_olcumleri/on_kontrol.txt`) |
