# ADR-0004: Veri seti ve sınıf taksonomisi

**Durum.** Kabul (2026-12-09). Ayrıntılı veri kartı: [`docs/DATASET_CARD.md`](../DATASET_CARD.md).

## Bağlam

Görev, O1'in kart üstü ICM-20948'inden (3 eksen ivme + 3 eksen jiroskop) gelen akışta mekanik anomaliyi
gerçek zamanlı sınıflandırmaktır. Eğitim verisi için aranan özellikler:

| Ölçüt | Neden |
|---|---|
| Gerçek 6 eksenli IMU (ivme + jiroskop) | Kart üstü sensörle aynı kanal kümesi; sentetik ya da yalnızca konum/yörünge verisi alan kaymasını büyütür |
| Gerçek mekanik arıza | "Anormal titreşim" sınıfı simülasyon değil fiziksel bir arızadan gelmeli |
| Açık, yeniden dağıtılabilir lisans | `test-seti/` pencereleri herkese açık repoda yeniden dağıtılır (şartname md. 3, md. 8) |
| Küçük boyut, kolay hazırlama | Tek geliştirme makinesinde CPU ile eğitim; deterministik, denetlenebilir boru hattı |
| Uçuş/kayıt kimliği | Kayıt düzeyinde ayrım yapılabilmeli (sızıntı önleme) |

## Değerlendirilen adaylar

Aşağıdaki tablo seçim anındaki ön inceleme notlarıdır. Adayların lisans ve içerik ayrıntıları bu ADR
yazılırken kaynak sayfalarından yeniden okunmamıştır; bir aday yeniden gündeme gelirse önce kaynağından
doğrulanmalıdır.

| Aday | Belirleyici gözlem | Karar |
|---|---|---|
| **UAV-FD** (Zenodo, doi:10.5281/zenodo.7648996) | Gerçek hexarotor, ArduPilot IMU (ivme + jiroskop), gerçek kırık pervane kanadı arızası, 18 uçuş, CC BY 4.0, uçuş bazlı ayrıma uygun | **Seçildi** |
| ALFA (CMU AirLab) | Sabit kanatlı İHA; arızalar motor/kumanda yüzeyi düzeyinde. Çok rotorlu gövdedeki mekanik titreşim imzasını temsil etmez | Seçilmedi |
| BASiC | Ayrıntılı gerekçe kayda geçirilmedi. UAV-FD beş ölçütü birlikte karşıladığı için tercih edildi | Seçilmedi (ayrıntılı gerekçe kayda geçirilmedi) |
| Çok eksenli titreşim veri setleri ("multiaxial", tezgâh/makine türü) | Sabit tezgâh ölçümleri; uçuş dinamiği ve gövde jiroskobu bağlamı yok; İHA alanına aktarım belirsiz | Seçilmedi |
| UAV-SEAD | Ayrıntılı gerekçe kayda geçirilmedi. UAV-FD beş ölçütü birlikte karşıladığı için tercih edildi | Seçilmedi (ayrıntılı gerekçe kayda geçirilmedi) |
| DronePropA | Kusurlu pervaneli drone verisi; ön incelemede hareket/yörünge kaydı ağırlıklı göründü, kart üstü 6 eksen IMU ile eşleşmesi UAV-FD'den zayıf | Seçilmedi (ön inceleme notu; kaynağından yeniden doğrulanmadı) |

## Karar

1. Eğitim, doğrulama ve `test-seti/` yalnızca **UAV-FD**'den türetilir; ayrım **uçuş düzeyinde**dir ve
   eğitimden önce `training/configs/dataset.json` / `dataset_375hz.json` içinde sabitlenmiştir
   (veri kartı §3).
2. Sınıflar (`test-seti/siniflar.txt` sırası):

| No | Sınıf | Kaynak | Not |
|---|---|---|---|
| 0 | `normal` | Gerçek (NO_FAULT uçuşları, havadaki bölüm) | |
| 1 | `abnormal_vibration` | Gerçek (FAULT_M* uçuşları, kırık pervane kanadı) | Etiket uçuş düzeyinde |
| 2 | `impact_or_shock` | **Yarı sentetik**: gerçek pencereye fiziksel biçimli darbe eklenir (`training/prepare_data.py`, `inject_impact`) | `etiketler.csv` → `kaynak = uavfd-gercek+sentetik-darbe` |

3. **Sensör/veri arızaları model sınıfı değildir.** Donma, doyma, zaman damgası boşluğu, sıra dışı örnek,
   sonlu olmayan değer gibi durumlar kural tabanlı doğrulayıcıyla (`src/tiny_aero/preprocessing.py`,
   `validate_window`) raporlanır, olay durum makinesinde `SENSOR_INVALID` durumuna götürür ve birincil
   metriğe (macro F1) katılmaz (`ek_metrikler.gecersiz_pencere_orani` ayrıca yazılır).
4. Düşük güvenli pencereler canlı akışta `unknown` olarak işaretlenir (`ModelManifest.unknown_threshold`);
   resmî metrik kapalı küme argmax ile hesaplanır.

## Gerekçe

- **Mekanik arıza ≠ hareket ≠ sensör arızası.** Titreşim sınıfı aracın kendi mekanik sorununu, darbe sınıfı
  dış bir olayı temsil eder. Sensör arızasını öğrenilmiş bir sınıf yapmak, modelin "veri bozuk" ile
  "araç arızalı" ayrımını karıştırmasına yol açar; kural tabanlı denetim daha açıklanabilir ve test edilebilir.
- **Darbe neden yarı sentetik?** UAV-FD'de etiketli darbe kaydı yoktur. Darbe, kayıttaki kart üstü filtre
  bantlarıyla (ivme 20 Hz, jiroskop 46 Hz) süzülerek gerçek pencereye eklenir; böylece arka plan gerçek kalır.
  Bu sınıfın gerçek çarpışmalara genellemesi kanıtlanmamıştır ve her yerde açıkça işaretlenir.

## Sonuçlar

- Tek araç ve tek arıza türü: genelleme sınırlıdır; test bölmesinde 2 normal + 2 arızalı uçuş vardır
  (veri kartı §8).
- Eğitim verisi uçan bir hexarotordan, canlı veri masadaki bir karttan gelir: alan kayması vardır. Bu nedenle
  yönelim bağımsızlığı için ivme DC çıkarımı + rotasyon artırması adayları eğitildi ve seçim
  [ADR-0006](0006-model-selection-rule.md) / [ADR-0007](0007-mounting-constrained-robustness.md) kuralıyla
  yapıldı (E08yfw). Sentetik masa vekilinde seçilen model durağan kartı titreşim saydığı için kart üstü
  kayıtlarla ince ayar (`tiny_aero record` + `training/finetune_device.py`) planlanan önlemdir; bu kayıtlar
  `test-seti/`'ne **eklenmez**.
- `test-seti/` CC BY 4.0 ile yeniden dağıtılır; atıf ve yapılan değişiklikler `test-seti/README.md` ve
  [`docs/THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)'dedir.
