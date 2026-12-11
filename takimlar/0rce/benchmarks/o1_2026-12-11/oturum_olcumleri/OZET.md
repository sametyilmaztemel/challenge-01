# O1 kart günü ölçümleri (2026-12-11)

Bu klasördeki dosyalar T3 Gemstone O1 üzerinde `scripts/board_day.sh` ile üretildi.

| Adım | Durum |
|---|---|
| ortam ve TIDL sağlayıcısı | tamam |
| resmî kontrol.py | tamam |
| resmî calistir.py (TIDL, internetsiz) | HATA (kod 1) |
| aşama profili (TIDL) | tamam |
| aşama profili (CPU, karşılaştırma) | tamam |
| çıkarım gecikmesi (TIDL) | tamam |
| çıkarım gecikmesi (CPU) | tamam |
| canlı IMU dinlenme kontrolü | tamam |
| IMU öz-test tepkisi (ADR-0013) | tamam |

Sonraki adımlar: uzaktan kartta demo provası (scripts/remote_session.sh --rehearse) ve çekim
(scripts/demo_remote.sh, docs/DEMO_GUIDE.md §0). Kendi kartla: scripts/demo.sh --learn 60.
prova: tamam (selftest: her kare dalgada cihaz anomalisi, kapanınca bitti, dinlenmede yanlış bölüm yok)
