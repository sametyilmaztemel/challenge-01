# Gerçek T3 Gemstone O1 ölçümleri — 2026-12-11 (ilk uzaktan erişim oturumu)

Bu klasördeki her sayı **gerçek bir T3 Gemstone O1 kartında** (organizatörün uzaktan erişim
laboratuvarı, kart adı `o1-02`) ölçüldü. Daha önceki tüm sonuçlar kart dışındaydı (ARM64 sunucu,
TIDL emülatörü); bu oturum onların yerini almaz, yanına gerçek donanım kanıtı ekler.

## Ortam

| | |
|---|---|
| Kart | T3 Gemstone O1 Obsidian (TI AM67A / J722S), uzaktan erişim |
| İşletim sistemi | Ubuntu 22.04.5, çekirdek 6.12.24-ti, aarch64, Python 3.10.12 |
| Edge AI | `t3-gem-o1-edgeai` 11.0-3 (oturumda `apt` ile kuruldu; kurulum overlay'i kendisi ekledi, bir kez yeniden başlatıldı) |
| ONNX Runtime | 1.15.0, sağlayıcılar: `TIDLExecutionProvider`, `TIDLCompilationProvider`, `CPUExecutionProvider` |
| Sensör | Kart üstü ICM-20948, `/dev/spidev0.3`, 375 Hz |
| Model | `tmn-w-375hz-dcyf-sev-v2` (jüri modeli, değiştirilmedi) |
| Kartın durumu | Masada hareketsiz; uzakta olduğu için fiziksel uyarım yok |

Gizlilik: dosyalardaki kart kullanıcı ev dizini `~` ile değiştirildi; başka değişiklik yapılmadı.

## Sonuçlar

### 1. Resmî jüri betiği (`olcum/calistir.py`, TIDL) — `resmi_calistir/`

| Metrik | O1 (gerçek, TIDL) | Önceki kart dışı ölçüm (ARM64 CPU) |
|---|---|---|
| Durum | **basarili** | basarili |
| macro F1 (480 örnek) | **0,9499** | 0,9500 |
| Gerçek veri macro F1 (320 örnek) | 0,9249 | 0,9249 |
| Hasar şiddeti macro F1 | 0,7892 | 0,8020 (CPU) / 0,79 (TIDL emülatörü) |
| `tidl_aktif` | **1** | 0 |
| TIDL ↔ CPU karar uyumu (aynı kartta) | 0,9833 | — |
| Ortalama / p95 gecikme | 1,47 / 1,54 ms | — |
| Tepe bellek (RSS) | 60,6 MB | — |

Not: `remote_session.sh` içindeki ilk deneme, betiğin çıktıyı takım klasörünün içine yazması yüzünden
"olcum_hatasi" verdi (resmî betik takım klasörünü kopyalarken çıktı klasörü kendi içine kopyalandı;
`oturum_olcumleri/calistir.txt`, kısaltılmış). Resmî betik çıktı klasörü takım klasörünün dışında
olacak şekilde elle yeniden çalıştırıldı ve yukarıdaki sonucu verdi. Hata `scripts/board_day.sh`
içinde düzeltildi (`055f130`).

### 2. Çıkarım gecikmesi, model tek başına (`oturum_olcumleri/benchmark_*.txt`, 2000 tekrar)

| Arka uç | Ortalama | p99 | Tepe RSS |
|---|---|---|---|
| TIDL (C7x) | 1,37 ms | 1,77 ms | 58,0 MB |
| CPU (Cortex-A53, 1 iş parçacığı) | 1,06 ms | 1,29 ms | 50,1 MB |

**Dürüst bulgu:** bu kadar küçük bir modelde (≈21 bin parametre, tek pencere) hızlandırıcı CPU'dan
**hızlı değil**; TIDL'e veri aktarma ve çağrı maliyeti hesaplamanın kendisinden büyük. Hedef
(≤10 ms) iki arka uçta da rahatça karşılanıyor. Hızlandırıcının CPU'yu boşaltıp boşaltmadığı da ölçüldü (`cpu_kullanimi.json`, 30 s canlı izleme):
TIDL ile süreç tek çekirdeğin **%44,1**'ini, CPU arka ucuyla **%40,9**'unu kullandı (4 çekirdekten
birinin yarısından az). Yani bu modelde hızlandırıcı CPU yükünü de azaltmıyor; yükün çoğu sensör
okuma ve izleme katmanlarından geliyor. TIDL, yarışmanın hızlandırıcı kullanımı koşulu ve daha
büyük modellere ölçeklenebilirlik için kullanılıyor; hız ya da CPU kazancı iddia edilmiyor.

### 3. Tüm işlem hattının aşama profili (`oturum_olcumleri/profile_*.json`, 2000 pencere)

Pencere başına toplam: TIDL 13,3 ms, CPU 13,0 ms (gerçek zaman sınırı: 85,3 ms → pay ~%85).
En pahalı aşamalar model değil, izleme katmanları: yenilik denetimi 2,8 ms, spektrum 2,5 ms,
doğrulama 1,9 ms, çıkarım 1,7 ms.

### 4. Gerçek sensör (`imu_ilk_okuma.txt`, `oturum_olcumleri/live_rest*`)

- 3 s ham okuma: 1125 örnek, **375,0 Hz**, 0 kayıp, 0 okuma hatası; örnek aralığı medyan 2,67 ms, en çok 3,78 ms.
- Yerçekimi ekseni `az = -9,71 m/s²` (eğitim verisiyle aynı işaret), ivme gürültüsü ~0,01–0,03 m/s², jiroskop ~0,0016 rad/s.
- 25 s canlı izleme (TIDL): 234 pencerenin tamamı "boşta", **alarm 0**, ölçülen hız 374,8 Hz,
  uçtan uca p95 10,8 ms, RSS 58,4 MB.

### 5. IMU öz-test tepkisi (`oturum_olcumleri/selftest.json`, ADR-0013)

| | x | y | z | gürültü std |
|---|---|---|---|---|
| İvmeölçer (mg) | 442,8 | 436,8 | 532,5 | ~1,2 |
| Jiroskop (dps) | 111,2 | 130,8 | 150,7 | ~0,09 |

Öz-test tepkisi gürültünün yüzlerce katı; ADR-0013'teki "≥5 × gürültü" eşiğinin çok üstünde.
Kart dışı simülasyonda varsayılan değer (100 mg) gerçeğin ~4–5 katı altındaydı; gerçek sinyal
daha güçlü. Uzaktan demo bu yüzden yazılım enjeksiyonu değil, **sensörün kendi öz-testi** ile
yapılabilir (ölçüm elemanı gerçekten uyarılıyor, kart hareket etmiyor).

### 6. Demo provası, TIDL + öz-test (`oturum_olcumleri/rehearsal*`)

| Uyarım | Cihaz anomalisi gecikmesi | Kapandıktan sonra bitiş |
|---|---|---|
| Kare dalga 8 Hz | 0,92 s | 0,63 s |
| Kare dalga 3 Hz | 0,60 s | 0,88 s |
| 50 ms darbe | yakalanmadı | — |

Dinlenmede yanlış cihaz anomalisi bölümü: **0**. 50 ms'lik tek darbe, alarm için 6 ardışık
pencere isteyen kural (ADR-0016) yüzünden beklendiği gibi alarm üretmedi.
Pano ile birlikte `demo_remote.sh` ayrıca denendi: kaynak `icm20948-spi+selftest`, CANLI,
uyarım açılınca "CİHAZ ANOMALİSİ".

### 7. Ürün modu: servis + MAVLink (`servis_mavlink/`, 60 s, TIDL)

679 pencere, yeniden başlama 0, sağlık skoru 100. Yerel UDP alıcısı 1195 MAVLink v2 çerçevesi
aldı, gönderim hatası 0: HEARTBEAT 58 (~1 Hz), NAMED_VALUE_FLOAT 1131, STATUSTEXT 6.
Bir uçuş kontrolcüsü ya da yer istasyonuyla deneme yapılmadı.

### 8. Ham sensör kaydı (`kayit/`)

60 s dinlenme kaydı, 22 499 örnek, 375 Hz, kayıp 0 (etiket: normal). İleride karta özgü
eşik ve ince ayar çalışmaları için; bu oturumda modele dokunulmadı.

### 9. 15 dakikalık dayanıklılık testi, TIDL (`dayaniklilik_15dk/`)

Kart masada hareketsiz, `tiny_aero live --backend tidl --seconds 900`. Özet `training/soak_summary.py` ile üretildi.

| | |
|---|---|
| Süre / örnek / pencere | 907,5 s / 337 568 / 10 546 |
| Etkin örnekleme hızı | **372,0 Hz** (beklenen 375; ~%0,8 örnek kaçtı) |
| Çıkarım gecikmesi | ort. 1,74 ms, p99 2,08 ms, en çok 4,08 ms; 16 dakikanın her birinde 1,73–1,75 ms (ısınma/kayma yok) |
| Uçtan uca p95 | 15,5 ms |
| Tepe bellek | 59,8 MB (sabit) |
| Yanlış anomali alarmı | **0** (geçerli pencerelerin tamamı "boşta") |
| Geçersiz pencere | **255 (%2,4), tamamı `timestamp_gap`**; 54 kısa SENSOR_INVALID bölümü, her biri ~4 pencere, aralar düzensiz (2,7–55 s, medyan 15 s) |

**Gerçek donanım bulgusu:** sürücü sensörü zamanlayıcıyla tek tek örnekleyerek okuyor (donanım
FIFO'su kullanılmıyor). Linux süreci kısa süre beklettiğinde örnekler kaçıyor; doğrulayıcı bu
pencereleri doğru biçimde geçersiz sayıyor ve sistem alarm yerine "sensör verisi geçersiz"
durumuna geçiyor. Güvenlik mantığı tasarlandığı gibi çalıştı, ama gerçek kayıp oranı kart dışı
testlerde görülemezdi (oradaki 1 saatlik ARM64 testi sentetik kaynakla yapılmıştı). Düzeltme: ICM-20948 donanım FIFO'su ile
okuma (yapılacak; kartta yeniden ölçülecek).

### 10. Düzeltilmiş oturum betiğinin doğrulaması (`055f130`)

`remote_session.sh` aynı oturumda düzeltilmiş haliyle yeniden çalıştırıldı; resmî `calistir.py`
adımı bu kez betik içinden **basarili** (macro F1 0,9499) verdi.

## Doğrulanmayanlar

- Fiziksel titreşim ya da darbe (kart uzakta, dokunulamıyor). Demo uyarımı sensör öz-testidir; videoda böyle belirtilir.
- Uzun süreli ısınma etkisi (15 dakikada gözlenmedi).
- Gerçek bir İHA üzerinde çalışma.
