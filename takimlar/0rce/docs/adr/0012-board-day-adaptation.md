# ADR-0012: Kart günü uyarlaması: jüri modeli ile demo modelinin ayrılması

- Durum: Kabul, uygulandı (araçlar hazır; gerçek kart kaydı yok)
- Tarih: 2026-12-10
- İlgili: [ADR-0004](0004-dataset-and-taxonomy.md), [ADR-0007](0007-mounting-constrained-robustness.md),
  [ADR-0008](0008-damage-severity-head.md), [ADR-0009](0009-device-baseline-learning.md)

## Bağlam

Model İHA uçuş verisiyle eğitildi. Masadaki O1 kartı farklı bir titreşim ortamı. Sentetik masa vekillerinde
model durağan kartı ve fan benzeri sinüsleri yanlış sınıflıyor ([LIMITATIONS.md](../LIMITATIONS.md) madde 3).
Planlanan önlem, kartın kendi IMU'suyla alınan birkaç dakikalık kayıtla ince ayardı. Ancak eski
`training/finetune_device.py`:

- tek çıkışlı model paketliyordu: hasar şiddeti başlığı ve gömme çıkışı kayboluyordu;
- tüm ağı eğitiyordu: gövde değiştiği için şiddet başlığı geçersiz olurdu;
- DEMO_GUIDE'a göre ince ayarlı model `model/` klasörünün yerine geçecek ve test seti yeniden
  değerlendirilecekti. Bu, test setinin ikinci bir model için yeniden kullanılması demekti.

## Karar

1. **Jüri modeli dondurulmuş kalır.** `model/` (`tmn-w-375hz-dcyf-sev-v2`) ve `degerlendir.sh` kart günü
   değişmez. Resmî metrik bu modelin tek test değerlendirmesidir. Uyarlanmış model test setinde
   **değerlendirilmez**.
2. **Demo modeli ayrı klasördedir.** `training/device_update.py` bir aday klasör üretir (`model/`'e yazmayı
   reddeder). Canlı demo `TINY_AERO_MODEL_DIR=<aday> sudo -E bash scripts/demo.sh` ile bu klasörü kullanır.
   Panoda ve kayıtlarda model sürümü `...-ftdev` olarak görünür; video açıklamasında ve README'de belirtilir.
3. **Yalnızca sınıflandırma başlığı uyarlanır.** Linear 96→3, 291 parametre. Gövde ve şiddet başlığı
   dondurulur. Betik şiddet ve gömme çıkışlarının dağıtılan modelle aynı kaldığını doğrular (eşik 1e-3; ölçülen 0).
   TIDL bölümlemesi değişmez.
4. **Unutma denetimi.** UAV eğitim pencereleri (enjekte darbelerle) tekrar verisi olarak karıştırılır.
   UAV **doğrulama** macro F1'i önce ve sonra raporlanır. Varsayılanlar (600 pencere/sınıf, kayıp payı 0,5)
   yalnızca UAV doğrulama ve sentetik LORO ile seçildi; test seti okunmadı.
5. **Uyarlamanın kendi değerlendirmesi** kayıt-dışarıda (LORO): her kayıt dosyası bir grup. Kart kayıtları
   `test-seti/`'ne konmaz.
6. **Yan dosyalar.**
   - `calibration` (sıcaklık) silinir: eski başlığa aitti.
   - `ood.json` yeniden bağlanır: bant enerjisi öznitelikleri modelden bağımsız.
   - `health_calibration.json` "devralındı" notuyla yeniden bağlanır.
   - `tidl_artifacts_dir` TIDL yeniden derlenene kadar boştur; böylece `--backend tidl` sessizce eski
     artefaktı kullanamaz.
7. **Kart günü ölçümleri tek komutla alınır:** `scripts/board_day.sh`, sonuçlar `benchmarks/o1_<tarih>/`
   altına yazılır. TIDL ya da `/dev/spidev0.3` yoksa özet dosyası klasörün O1 doğrulaması sayılmadığını yazar.

## Sonuç (sentetik masa kayıtlarıyla boru hattı denemesi)

Kaynak: `benchmarks/dogrulama_2026-12-09/kart_uyarlama_sentetik.json`. Veri, fan modelinden üretilmiş
6 kayıttır (6 × 30 s); **gerçek kart kaydı değildir**. Bu sonuç yalnızca araçların uçtan uca çalıştığını gösterir.

| Ölçü | Değer |
|---|---|
| İnce ayarsız macro F1 (sentetik kayıtlar) | 0,00: normal → titreşim, titreşim → darbe |
| LORO macro F1 (başlık uyarlaması) | 1,00 (sentetik veri kolay; gerçek kartta düşük olabilir) |
| UAV doğrulama macro F1, önce → sonra | 0,928 → 0,906 |
| Şiddet / gömme çıkışı farkı | 0 / 0 |
| TIDL derlemesi (11_00_06_00) | başarılı, 1 alt çizge, 14/14 düğüm |
| TIDL emülasyonu ↔ CPU (64 pencere) | karar uyumu 1,00 |

İnce ayarsız sonucun 0 olması, masa ortamı riskini sentetik veride de gösteriyor. Bu yüzden kart günü
masa denemesi ve gerekirse uyarlama planın parçasıdır ([DEMO_GUIDE.md](../DEMO_GUIDE.md) §4).

## Sonuçları

- Jüri metriği ile demo davranışı birbirinden ayrı raporlanır. Demo modeli resmî metriği şişirmez.
- Uyarlama gerçek kartta da başarılı olursa, bu sonuç ayrı bir "kart üstü kayıtlar" satırı olarak raporlanır.
  Test seti sonucuyla karıştırılmaz.
