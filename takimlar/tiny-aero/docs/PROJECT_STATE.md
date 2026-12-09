# Proje durumu

Son güncelleme: 2026-12-09. Genel durum: **SOFTWARE IN PROGRESS / HARDWARE VALIDATION BLOCKED**.

## Tamamlananlar (kanıtıyla)
- Resmî şartname PDF'i (SHA256 `6524a186…40e8`), doküman sayfaları, upstream `olcum/` betikleri ve forum Edge AI kategorisi incelendi.
- Fork oluşturuldu; takım klasörü `sablon/`'dan kopyalandı; geliştirme dalı `tiny-aero/dev`.
- Runtime çekirdeği: veri sözleşmeleri, güvenli CSV okuma, kural tabanlı doğrulayıcı, ONNX/TIDL backend politikası, olay durum makinesi, CLI, `degerlendir.sh`.
- UAV-FD (18 uçuş, MD5 doğrulandı) indirildi; uçuş bazlı ayrım; 100 Hz ve 375 Hz veri varyantları.
- Örnekleme hızı bulgusu: 100 Hz'de normal/titreşim ayrımı şans düzeyinde; 375 Hz'de ayrılabiliyor (doğrulama).
- Uçtan uca değerlendirme (doğrulamadan türetilmiş test biçimli set) çalıştı.

## Sürmekte
- Deney matrisi (E02–E07, R100; 3 tohum) — `python -m training.run_experiments`
- Klasik baseline'lar ve H2/H5 deneyleri; uyumluluk matrisi ve doküman taslakları
- TIDL 11.00 derleme denemesi (x86 konteyner), ARM64 konteyner doğrulaması, ICM-20948 SPI sürücüsü

## Sıradaki çalıştırılabilir komut
```bash
cd takimlar/tiny-aero && ~/code/.venvs/tiny-aero/bin/python -m training.run_experiments --seeds 1,2,3
```
