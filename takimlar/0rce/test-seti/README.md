# test-seti/

Jüri Heyeti'nin modeli test etmesi için gereken test verisi (şartname md. 5). Eğitimde ve model seçiminde
kullanılmamıştır. Biçim, resmî "Test Seti Biçimleri" sayfasındaki sınıflandırma (`siniflar.txt`) ve
regresyon (`ornekler/` + `etiketler.csv`) kurallarının birleşimidir; sensör zaman serisi için "Diğer"
kapsamında burada açıklanır (ADR-0002).

```
test-seti/
├── siniflar.txt          normal, abnormal_vibration, impact_or_shock (sınıf no 0'dan başlar)
├── etiketler.csv         dosya_adi,sinif_no,sinif,grup,kaynak,ornekleme_hz,sha256
├── kaynak_bilgisi.json   her örneğin kaynak uçuşu, IMU kimliği, başlangıç zamanı ve (varsa) darbe parametreleri
└── ornekler/             ornek_0001.csv … ornek_0480.csv
```

- **Örnek:** 128 satırlık bir IMU penceresi (375 Hz → 0,341 s). Sütunlar `t,ax,ay,az,gx,gy,gz`;
  `t` saniye, ivme m/s², açısal hız rad/s. Ondalık ayırıcı nokta, UTF-8.
- **Boyut:** 480 örnek, sınıf başına 160.
- **Kaynak:** UAV-FD veri setinin yalnızca test uçuşları — `NO_FAULT5`, `NO_FAULT6` (normal) ve
  `FAULT_M4_5`, `FAULT_M4_10` (4. motorda kırık pervane kanadı). Bu uçuşlar eğitim ve doğrulamada yoktur;
  `grup` sütunu uçuş kimliğidir. Yalnızca IMU 0, örtüşmesiz pencereler (adım = 128 örnek,
  `training/configs/dataset_375hz.json` → `test_stride`).
- **Darbe örneklerinin tabanı:** darbe örnekleri aynı test uçuşlarının gerçek pencerelerine darbe eklenerek
  üretilir. 160 darbe örneğinin 66'sının taban penceresi sette gerçek (normal/titreşim) örnek olarak da yer
  alır; 480 örnek 414 ayrı taban penceresinden gelir. Bu tekrar test bölmesinin içindedir, eğitim/doğrulama
  verisiyle örtüşme yoktur.
- **`kaynak` sütunu:** `uavfd-gercek` = gerçek uçuş verisi; `uavfd-gercek+sentetik-darbe` = gerçek bir test
  penceresine fiziksel olarak modellenmiş (yarım sinüs, 1,5–8 g, 3–25 ms, kart üstü filtre bantlarıyla süzülmüş)
  bir darbe eklenmiş **yarı sentetik** örnek. Darbe sınıfı yarı sentetiktir; gerçek-veri başarımı
  `sonuc.json` → `ek_metrikler` içinde ayrıca raporlanır.
- **Seçim:** örnekler model eğitilmeden önce sabitlenen tohumlarla (`training/configs/dataset_375hz.json`,
  `seeds`) sınıf başına rastgele seçildi; modelin iyi tahmin ettiği örnekler seçilmedi. Yeniden üretmek için:
  `python -m training.prepare_data --config training/configs/dataset_375hz.json --export-test-set`
- **Bütünlük:** her dosyanın SHA256'sı `etiketler.csv`'dedir; değerlendirme sırasında doğrulanır.
- **Kişisel veri:** içermez (yalnızca sensör ölçümleri; GPS/konum alanları çıkarılmıştır).

## Lisans ve atıf

Bu klasördeki veriler UAV-FD veri setinden türetilmiştir ve **CC BY 4.0** lisansına tabidir (repodaki kodun
MIT lisansından ayrıdır). Yapılan değişiklikler: havada geçen bölüm seçildi, 375 Hz'e yeniden örneklendi,
pencerelendi; darbe sınıfında sentetik darbe eklendi.

> A. Baldini, L. D'Alleva, R. Felicetti, F. Ferracuti, A. Freddi, A. Monteriù, "UAV-FD: a dataset for actuator
> fault detection in multirotor drones", ICUAS 2023, doi:10.1109/ICUAS57906.2023.10156060.
> Veri: Zenodo, doi:10.5281/zenodo.7648996, CC BY 4.0.
