# Proje durumu

Son güncelleme: 2026-12-09. Genel durum: **YAZILIM HAZIR / DONANIM DOĞRULAMASI BEKLİYOR**.

## Tamamlananlar
- Resmî şartname, doküman sayfaları, `olcum/` betikleri ve forum Edge AI kategorisi incelendi; uyumluluk matrisi: [COMPETITION_COMPLIANCE.md](COMPETITION_COMPLIANCE.md).
- Fork ve takım klasörü `takimlar/0rce/`; `olcum/kontrol.py --takim 0rce` hatasız.
- Runtime: sensör soyutlaması (ICM-20948 SPI, CSV oynatma, sentetik), doğrulayıcı, ONNX/TIDL backend politikası, olay durum makinesi, CLI, çevrimdışı pano; 135 otomatik test.
- Sağlık katmanı: sağlık skoru ve sağlık uyarısı (kademeli düşüş; öncü süre iddia edilmez), açıklanabilir alarm, bilinmeyen örüntü dedektörü, jiroskop sapma izleme; doğrulama ham çıktıları `benchmarks/dogrulama_2026-12-09/`.
- Tek komutlu demo başlatıcı `scripts/demo.sh` ([DEMO_GUIDE.md](DEMO_GUIDE.md)).
- E04 (dar ağ, 2.723 parametre): doğrulama 0,967 ± 0,007 (3 tohum; yeniden çalıştırıldı).
- Veri: UAV-FD, uçuş bazlı ayrım, 375 Hz, ön kayıtlı 480 pencerelik test seti.
- Deneyler: örnekleme hızı, E01–E08 ve dayanıklılık deneyleri, H1/H2/H5; seçim kuralı ADR-0006/0007 → `tmn-w-375hz-dcyf-v1`.
- TIDL 11_00_06_00 derlemesi: 1 alt-graf, 11/11 düğüm C7x'te (x86 derleyici raporu; kartta doğrulanmadı).
- Model dondurulduktan sonra test değerlendirmesi: resmî `calistir.py`, ARM64 Ubuntu 22.04 konteynerinde internetsiz `basarili`, macro F1 0,9500; TIDL INT8 emülasyonu 0,9499.

## Bekleyenler (donanım)
- O1 erişimi (uzaktan erişim talebi ve/veya kart temini) → kartta `calistir.py`, TIDL gecikmesi, canlı IMU, masa/fan davranışı (sentetik vekillerde model durağan kartı titreşim sayıyor; planlanan önlem kart üstü ince ayar), demo videosu ([BLOCKERS.md](BLOCKERS.md)).
- Teslim: `tiny-aero/dev` → `main` birleştirme, Actions etkinleştirme, başvuru formu ([SUBMISSION_CHECKLIST.md](SUBMISSION_CHECKLIST.md)).

## Kart erişimi sağlanınca ilk komutlar
```bash
sudo su && source /opt/t3-edgeai-env
python3 olcum/kontrol.py --takim 0rce
python3 olcum/calistir.py --takim 0rce
cd takimlar/0rce && PYTHONPATH=src python3 -m tiny_aero live --backend tidl --seconds 30
```
