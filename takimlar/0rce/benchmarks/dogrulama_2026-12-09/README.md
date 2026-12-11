# Doğrulama ham çıktıları

README, `docs/EXPERIMENTS.md` ve teknik rapordaki sayıların ham kaynakları. Dosyaların çoğu doğrulama
verisinden ya da sentetik senaryolardan gelir. Adında `test` geçen dosyalar, ön kayıtlı **tek seferlik test
çalıştırmalarıdır** (gerçek UAV-FD test uçuşları); her biri `docs/EXPERIMENTS.md` erişim kaydında tarihiyle
listelenir. Final test çıktıları ayrı klasörlerdedir (`../final_test_2026-12-09/`, `../final_test_2026-12-10_v2/`).
`python -m training.collect_results` ile `runs/`'tan üretilir; mutlak yollar `<yol>/` ile maskelenmiştir.
Hiçbiri T3 Gemstone O1 üzerinde ölçülmemiştir. Tüm klasörlerin dizini: [`../README.md`](../README.md).

Bölme sütunu: **eğitim/doğrulama** = UAV-FD eğitim ve doğrulama uçuşları; **test uçuşları** = NO_FAULT5/6,
FAULT_M4_5/10 (tek çalıştırma); **sentetik** = üretilmiş sinyal ya da simülasyon; **yazılım** = zamanlama/ortam.

| Dosya | İddia | README / rapor bölümü | Bölme |
|---|---|---|---|
| `deneyler_dogrulama_ozeti.json` | E-RATE, E02–E08 ablasyonları (3 tohum) | README "Bilimsel bulgular"; rapor §4.3 | doğrulama |
| `dayaniklilik.json` | Ters montaj, SO(3), yaw/ters, masa vekilleri; seçim kuralı | README "Bilimsel bulgular"; rapor §1.2, §4.3, §4.6 | doğrulama + sentetik |
| `klasik_yontemler.json` | E01 klasik yöntemler (LR, RF, eşik kuralları) | rapor §4.2 (H1) | doğrulama |
| `hipotezler_h2_h5.json` | H2 eksen alt kümeleri, H5 rastgele ↔ uçuş bazlı bölme | README "Bilimsel bulgular"; rapor §4.2 | eğitim + doğrulama (test dışı 14 uçuş) |
| `izleme_gercek_ucus_akislari.json` | Durum makinesi (eski 2 pencerelik ayar), sağlık skoru, kademeli bozulma vekili | README "Sistem sağlığı katmanı"; rapor §5.2, §4.6 | doğrulama + sentetik |
| `aciklanabilirlik.json` | Açıklama doğrulaması (bant, eksen, darbe yönü) | README "Sistem sağlığı katmanı"; rapor §5.2 | doğrulama + sentetik darbe |
| `bilinmeyen_oruntu.json` | Bilinmeyen örüntü dedektörü | README "Sistem sağlığı katmanı"; rapor §5.2 | eğitim (uydurma) + doğrulama + sentetik |
| `hasar_siddeti_secim.json` | Şiddet başlığı seçimi | README "Teşhis ve uyarlama"; rapor §4.4 | eğitim/doğrulama |
| `hasar_siddeti_test_tek_sefer.json` | Şiddet başlığı tek seferlik test (ADR-0008) | README "Teşhis ve uyarlama"; rapor §4.4 | **test uçuşları** |
| `ogren_izle_cihaz_tabani.json` | Öğren ve izle: seçim, doğrulama, sentetik masa, tek seferlik test (ADR-0009) | README "Teşhis ve uyarlama"; rapor §5.2 | eğitim/doğrulama + sentetik + **test uçuşları** |
| `guven_kalibrasyonu.json` | Sıcaklık ölçekleme (ADR-0010); `test_seti` bölümü yalnızca raporlama | README "Teşhis ve uyarlama" | doğrulama (uydurma) + **`test-seti/`** (raporlama) |
| `ariza_izolasyonu.json` | Arızalı motor konumu araştırması (ADR-0011), eşik altı | README "Teşhis ve uyarlama"; rapor §4.6 | eğitim + doğrulama (test uçuşları hiç yüklenmedi) |
| `kart_uyarlama_sentetik.json` | Kart günü uyarlama boru hattı (ADR-0012) | `docs/EXPERIMENTS.md` | sentetik kayıtlar + doğrulama |
| `tidl_karisik_hassasiyet.json` | INT8 ↔ 16-bit karışık hassasiyet, 14/14 düğüm | rapor §1.1, §4.6 | doğrulama (x86 emülasyonu) |
| `uzaktan_demo_simulasyon.json` | Uzaktan öz-test demo simülasyonu (ADR-0013) | README "Demo videosu"; rapor §5.5 | sentetik (simülasyon) |
| `uzaktan_oturum_kuru_calistirma.json` | Uzaktan oturum betiklerinin kuru çalıştırması | rapor §5.5 | sentetik (simüle IMU) |
| `olay_duzeyi_val.json` | Olay düzeyi değerlendirme, doğrulama (ADR-0015) | `docs/EXPERIMENTS.md` | doğrulama |
| `olay_duzeyi_test.json` | Olay düzeyi değerlendirme, tek çalıştırma (ADR-0015) | README "Sistem sağlığı katmanı"; rapor §4.5 | **test uçuşları** |
| `alarm_kaliciligi_secim.json` | Alarm kalıcılığı seçimi (ADR-0016) | rapor §4.5 | eğitim + doğrulama |
| `alarm_kaliciligi_test.json` | Alarm kalıcılığı, tek çalıştırma (ADR-0016) | README "Sistem sağlığı katmanı"; rapor §4.5 | **test uçuşları** |
| `alarm_oylama_secim.json` | "n pencerenin k'sı" oylama (ADR-0017); test koşulmadı | `docs/EXPERIMENTS.md`; rapor §4.5 | eğitim + doğrulama |
| `uzun_sureli_akis_arm64.json` | 20 dk akış, bellek, örnek kaybı | README "Sonuçlar" | sentetik akış, ARM64 sunucu |
| `gelistirme_makinesi_gecikme.json` | Geliştirme makinesi model gecikmesi | `docs/BENCHMARKS.md` | yazılım (zamanlama) |
| `asama_gecikme_profili_arm64.json` | Aşama gecikme profili, ARM64 | README "Teşhis ve uyarlama"; rapor §5.3 | sentetik akış, ARM64 sunucu |
| `asama_gecikme_profili_gelistirme.json` | Aşama gecikme profili, geliştirme makinesi | rapor §5.3 | sentetik akış |
