# Ham kanıt dizini

README ve teknik rapordaki her sayının kaynağı bu klasördedir. Hiçbir dosya T3 Gemstone O1 üzerinde
ölçülmemiştir; kart ölçümleri geldiğinde `o1_<tarih>/` klasörüne yazılacaktır (`scripts/board_day.sh`).
Test verisine her erişim [`../docs/EXPERIMENTS.md`](../docs/EXPERIMENTS.md) erişim kaydındadır.

| Yol | İddia | README / rapor bölümü | Bölme / veri |
|---|---|---|---|
| [`final_test_2026-12-10_v2/`](final_test_2026-12-10_v2/) | Teslim edilen v2 modelin resmî `calistir.py` sonuçları: macro F1, gerçek veri macro F1, şiddet, FPS, gecikme, INT8 uyumu | README "Bir bakışta", "Sonuçlar"; rapor §1, §4.1 | `test-seti/` (480), ARM64 CPU + x86 TIDL emülasyonu |
| [`final_test_2026-12-09/`](final_test_2026-12-09/) | İlk final koşusu (v1, yalnız sınıflandırma çıkışı); sınıflandırma v2 ile bit düzeyinde aynı | README "Sonuçlar" (v1 notu) | `test-seti/` (480) |
| [`dogrulama_2026-12-09/`](dogrulama_2026-12-09/README.md) | Doğrulama deneyleri, izleme katmanları, simülasyonlar ve ön kayıtlı tek seferlik test koşuları (dosya bazında tablo kendi README'sinde) | README "Bilimsel bulgular", "Sistem sağlığı katmanı", "Teşhis ve uyarlama"; rapor §4–§5 | çoğunlukla doğrulama; `*_test*.json` test uçuşları |
| [`dis_dogrulama_dronepropa.json`](dis_dogrulama_dronepropa.json) | Başka bir drone'da sıfır atış dış doğrulama (ADR-0018): sınıflandırıcı AUROC 0,475 / 0,481, öğren-izle 0,58–0,59. Filtresiz 1 kHz zincirle; eşlenmiş yeniden test (ADR-0019) devam ediyor | README "Genelleme"; rapor §4.7, §6.1 | DronePropA D1/SP1 (60 dosya, CC BY 4.0); UAV-FD test uçuşları kullanılmadı |
| [`guven_araliklari.json`](guven_araliklari.json) | Mevcut sayılardan tam Poisson (yanlış alarm) ve Wilson (oranlar) %95 güven aralıkları; `python -m training.confidence_intervals` | README "Sonuçlar", "Sistem sağlığı katmanı"; rapor §4.1, §4.5 | Türetilmiş; yeni çalıştırma ya da test erişimi yok |
