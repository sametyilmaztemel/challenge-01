# ADR-0013: Uzaktan erişim kartında demo: öz-test uyarımı ve etiketli yazılım enjeksiyonu

- Durum: Kabul, uygulandı (araçlar ve simülasyon; gerçek kartta ölçülmedi)
- Tarih: 2026-12-11
- İlgili: [ADR-0009](0009-device-baseline-learning.md), [ADR-0012](0012-board-day-adaptation.md),
  [DEMO_GUIDE.md](../DEMO_GUIDE.md), [COMPETITION_COMPLIANCE.md](../COMPETITION_COMPLIANCE.md)

## Bağlam

- Takımın kendi O1 kartı yok ve kart satın alınamıyor.
- Forumdaki resmî cevap: "Uzaktan erişimle demo videosu çekmeye ilişkin herhangi bir kısıt
  bulunmamaktadır". Kart temin edemeyenlere uzaktan erişim ücretsiz
  ([/t/1049](https://community.t3gemstone.org/t/1049), resmî geliştirici, 2026-12-10, kabul edilmiş cevap).
- **Çelişki:** "Uzaktan Erişim" ve "Katılım" sayfaları hâlâ "demo videosu ve final gösterimi takımın kendi
  düzeneğiyle yapılır" diyor. Forum cevabı henüz SSS'ye taşınmadı. Bu nedenle cevap destekleyici,
  ama şartnameye resmen eklenmiş değil.
- Değerlendirme sayfası şunları istiyor: gerçek zamanlı ve gerçek ortamda test; kartın, düzeneğin ve canlı
  çalışmanın anlaşılır biçimde gösterilmesi; 30–90 s, kesintisiz ve kurgusuz çekim. Kayıt oynatma ve yazılım
  enjeksiyonu hakkında açık bir hüküm yok. Yeterliliğe değerlendirmede karar veriliyor
  ([/t/1015](https://community.t3gemstone.org/t/1015)).
- Uzaktaki karta kimse dokunamaz. Kartlara takıma özel çevre birimi bağlanmıyor; imaj, overlay ve sistem
  paketi değişikliği yasak. Kartta yazılımla sarsıntı üretecek bir parça belgelenmemiş: yalnızca PWM fan
  konnektörü var, uzaktaki kartlarda fan takılı olup olmadığı bilinmiyor.
- Kart üstü ICM-20948'in öz-test özelliği var (DS-000189 rev 1.3 §4.13). Etkinleştirildiğinde sensör
  elektroniği ölçüm elemanını kendisi saptırır.
  - Enable bitleri user bank 2'de: GYRO_CONFIG_2 0x02 bit 5:3 ve ACCEL_CONFIG_2 0x15 bit 4:2 (§10.3, §10.16).
  - Tepkinin büyüklüğü belgenin metninde verilmiyor (tablolara atıf var, değer yok). Kartta ölçülmesi gerekir.

## Karar

1. **Birincil uyarım: sensör öz-testi** (`live --stimulus selftest`). Sinyal gerçek sensör yolundan geçer
   (MEMS → ADC → DLPF → SPI) ve gerçek zamanlı TIDL çıkarımına girer. Bu **kartın hareketi değildir ve
   mekanik arıza değildir**. Videoda ve panoda böyle adlandırılır.
2. **Yedek uyarım: yazılım enjeksiyonu** (`--stimulus inject-vibration|inject-impact`). Gerçek canlı
   örneklere okunduktan sonra sentetik sinyal **eklenir**. Bu yalnızca boru hattının arıza enjeksiyon
   testidir; fiziksel olay diye sunulmaz.
3. **Etiketleme kod düzeyinde zorunlu:**
   - Kaynak kimliği `icm20948-spi+selftest` ya da `…+inject` olur.
   - Her komut değişikliği `stimulus` kaydı olarak yazılır.
   - Uyarım açıkken panoda büyük bir bant görünür. Öz-test için mavi bant: "kart hareket etmiyor, mekanik
     arıza değil". Enjeksiyon için sarı bant: "fiziksel olay değil".
4. **Komut kamerada görünür:** uyarım ikinci bir SSH terminalinden `scripts/stimulus.sh on|off|square <hz>|pulse <ms>`
   ile açılıp kapatılır. Komut root olmayan terminalden de yazılabilir: dosya her çalışmada 0666 izinle yeniden
   oluşturulur ve yerinde yazılır. Her komuta eklenen `# nonce` sayesinde aynı komutu tekrarlamak da yeni komut
   sayılır. Biten darbe kendiliğinden "kapalı"ya döner; kayıt ve pano bunu gösterir.
   - Her çalışma uyarım kapalı başlar.
   - Açık bırakılan uyarım 120 s sonra kendiliğinden kapanır.
   - Kare dalga 0,1–20 Hz ile sınırlıdır (ivme DLPF'i 23,9 Hz).
5. **Demonun ana sinyali "öğren ve izle"dir** (ADR-0009). Kartın dinlenme normali 30 s öğrenilir
   (`learn --ignore-idle-gate`). Taban `learned_with_idle` bayrağını taşır ve izleme durgun pencereleri de
   puanlar. Bu bayrak olmadan uyarım kapandığında bölüm hiç bitmezdi; bu bir hataydı ve düzeltildi.
   Sınıflandırıcının çıktısı olduğu gibi gösterilir. Öz-test bir İHA arızası olmadığı için sınıf etiketi
   "arıza teşhisi" olarak yorumlanmaz.
6. **Kart günü ölçümü:** `python -m tiny_aero selftest` (öz-test açık eksi kapalı, DS-000189 §4.13
   tanımıyla) `scripts/board_day.sh` adımlarından biridir.
7. **Kimlik:** `scripts/demo_remote.sh` başta şunları yazdırır: `/proc/device-tree/model`, makine adı
   (laboratuvar kartının adı; kişisel veri değil), sağlayıcı listesinde `TIDLExecutionProvider`,
   `/dev/spidev0.3`.
8. Jüri değerlendirmesi (`degerlendir.sh`, `model/`) bu karardan etkilenmez.

## Sonuç: simülasyon (gerçek kart ölçümü değil)

Kaynak: `benchmarks/dogrulama_2026-12-09/uzaktan_demo_simulasyon.json` (`training/simulate_remote_demo.py`).
Gerçek sürücü kodu, simüle edilmiş bir ICM-20948'e karşı çalıştırıldı. Simülatör kartın dinlenme gürültüsünü
(veri sayfası sınıfı gürültü yoğunluklarından türetilmiş; kartta ölçülmüş değil) ve öz-test bitlerini modelliyor; öz-test tepkisi DLPF köşe frekansında birinci dereceden filtreleniyor.
Dağıtılan ONNX CPU'da çalıştı.
- Akış: 30 s dinlenme öğrenmesi; ardından kapalı → 8 Hz kare → kapalı → 3 Hz kare → kapalı → 50 ms darbe.
- Öz-test büyüklüğü **varsayım** (2–400 mg); jiroskop tepkisi bununla orantılı alındı.

| Varsayılan tepki | Cihaz anomalisi gecikmesi (8 Hz / 3 Hz / darbe) | Dinlenmede yanlış bölüm | Bölüm kapanıyor mu | Sınıflandırıcı (8 Hz) |
|---|---|---|---|---|
| 2–5 mg | 0,41 / 0,46 s / yok | 0 | evet | idle (kapı) |
| 10 mg | 0,33 / 0,46 s / yok | 0 | evet | çoğunlukla abnormal_vibration |
| 25–50 mg | 0,33 / 0,38 / 0,35 s | 0 | evet | çoğunlukla abnormal_vibration |
| 100 mg | 0,33 / 0,38 / 0,35 s | 0 | evet | çoğunlukla impact_or_shock |
| 200–400 mg | 0,33 / 0,38 / 0,35 s | 0 | evet | impact_or_shock |

Bu sonuçlar boru hattının mantığını sınar; sensörün gerçek tepkisini değil. Kartta önce `selftest` ölçülür.
Tepki gürültünün üstünde değilse öz-test demosu bırakılır ve yedek akışa geçilir.

## Kuru çalıştırma (2026-12-11)

`TINY_AERO_DRY_RUN=1` / `remote_session.sh --dry-run`: aynı sürücü kodu simüle çipte çalışır, kaynak kimliği
`dryrun-sim:` ile başlar (pano bunu CANLI göstermez, ince ayar yükleyicisi bu kayıtları reddeder). Oturum akışı
ARM64 konteynerinde gerçek zamanda uçtan uca çalıştı; ayrıntı `benchmarks/dogrulama_2026-12-09/uzaktan_oturum_kuru_calistirma.json`.

## Riskler ve açık sorular

- Forum ile belgeler arasındaki çelişki. Organizatörden yazılı teyit istenecek: uzaktaki ve hareketsiz bir
  kartta canlı IMU artı etiketli öz-test ya da enjeksiyon kabul ediliyor mu? Bir görevli oturum sırasında
  karta dokunabilir mi, kartı gösteren bir kamera var mı?
- Değerlendirme "kart, düzenek" gösterilsin diyor. Uzaktaki kartın fiziksel görüntüsü olmayabilir. Ekranda
  kimlik bilgileri (kart modeli, makine adı, TIDL) ve anlatım bunu kısmen karşılar.
- Uzaktaki kartta `/dev/spidev0.3` erişimi ve root yetkisi belgelenmemiş. İlk oturumda doğrulanacak.
- Öz-test bitlerini çalışma sırasında açıp kapatmak veri sayfasında yasaklanmıyor ama ayrıca da
  anlatılmıyor. Kullanım düşük frekansla ve süre sınırıyla tutuldu.
