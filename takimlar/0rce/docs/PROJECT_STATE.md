# Proje durumu

Son güncelleme: 2026-12-11. Genel durum: **YAZILIM HAZIR / DONANIM DOĞRULAMASI BEKLİYOR**.

## Tamamlananlar
- Resmî şartname, doküman sayfaları, `olcum/` betikleri ve forum Edge AI kategorisi incelendi; uyumluluk matrisi: [COMPETITION_COMPLIANCE.md](COMPETITION_COMPLIANCE.md).
- Fork ve takım klasörü `takimlar/0rce/`; `olcum/kontrol.py --takim 0rce` hatasız.
- Runtime: sensör soyutlaması (ICM-20948 SPI, CSV oynatma, sentetik), doğrulayıcı, ONNX/TIDL backend politikası, olay durum makinesi, CLI, çevrimdışı pano; 274 otomatik test.
- Sağlık katmanı: sağlık skoru ve sağlık uyarısı (kademeli düşüş; öncü süre iddia edilmez), açıklanabilir alarm, bilinmeyen örüntü dedektörü, jiroskop sapma izleme; doğrulama ham çıktıları `benchmarks/dogrulama_2026-12-09/`.
- Tek komutlu demo başlatıcı `scripts/demo.sh` ([DEMO_GUIDE.md](DEMO_GUIDE.md)).
- E04 (dar ağ, 2.723 parametre): doğrulama 0,967 ± 0,007 (3 tohum; yeniden çalıştırıldı).
- Veri: UAV-FD, uçuş bazlı ayrım, 375 Hz, ön kayıtlı 480 pencerelik test seti.
- Deneyler: örnekleme hızı, E01–E08 ve dayanıklılık deneyleri, H1/H2/H5; seçim kuralı ADR-0006/0007 → `tmn-w-375hz-dcyf-v1`.
- TIDL 11_00_06_00 derlemesi (v1): 1 alt-graf, 11/11 düğüm C7x'te (x86 derleyici raporu; kartta doğrulanmadı).
- Model dondurulduktan sonra test değerlendirmesi: resmî `calistir.py`, ARM64 Ubuntu 22.04 konteynerinde internetsiz `basarili`, macro F1 0,9500; TIDL INT8 emülasyonu 0,9499.
- **v2 (2026-12-10), `tmn-w-375hz-dcyf-sev-v2`:** çok çıkışlı ONNX (`logits` / `severity_logits` / `embedding`), 24.254 parametre, TIDL'de 1 alt-graf 14/14 düğüm (x86 derleyici raporu); sınıflandırma yolu v1 ile bit düzeyinde aynı. Resmî betik v2 ile ARM64'te `basarili` (macro F1 0,949951).
- Hasar şiddeti başlığı (ADR-0008): görülmemiş M4 motorunda tek seferlik test macro F1 0,801; `test-seti/` gerçek örneklerinde 0,802 CPU / 0,789 TIDL INT8 emülasyonu.
- Öğren ve izle (ADR-0009): `tiny_aero learn` + `--baseline`; bands öznitelikleri (değiştirilmiş seçim kuralı belgelendi); test (bir kez): diğer sağlam uçuşta yanlış alarm 0, AUROC 0,937.
- Canlı spektrogram, pano kartları ("Hasar şiddeti", "Öğren ve izle"); oynatma panoda hiçbir zaman CANLI görünmez.

- Güven kalibrasyonu (ADR-0010, çevrimdışı analiz; ECE `degerlendir.sh` çıktısında), arızalı motor konumu araştırması (ADR-0011, eşik altı → sınırlama), `tiny_aero profile` (ARM64 1,48 ms/pencere), TIDL karışık hassasiyet çalışması (INT8 korundu).

- Kart günü araçları (ADR-0012): `scripts/board_day.sh` (tüm kart ölçümleri tek komutla), `training/device_update.py` (yalnızca sınıflandırma başlığı uyarlanır; şiddet başlığı korunur; jüri modeli değişmez). Sentetik kayıtlarla uçtan uca denendi: TIDL 14/14, emülasyon uyumu 1,00.

- Uzaktan erişim demosu (ADR-0013; forum /t/1049): IMU öz-test uyarımı (`live --stimulus selftest`, `scripts/stimulus.sh`), etiketli yazılım enjeksiyonu yedeği, pano uyarım bandı, `scripts/demo_remote.sh`, `tiny_aero selftest` ölçümü; simülasyonda (varsayılan öz-test büyüklükleri) kare dalgada cihaz anomalisi 0,33–0,46 s, 50 ms darbe yalnızca ≥25 mg varsayımında algılandı, dinlenmede yanlış bölüm 0. Forum cevabı belgelerle çelişiyor (BLOCKERS B9).

- Uzaktan oturum araçları: `scripts/remote_session.sh` (ön kontrol, ölçümler, otomatik demo provası, sonuç paketi), `scripts/rehearsal_summary.py`, `scripts/unpack_results.sh` (sha256 ve yol denetimi), pano tek ekran demo görünümü (`?view=demo`: arka uç, pencere aralığı, veri tazeliği, saat).

- Kuru çalıştırma (`remote_session.sh --dry-run`): simüle IMU + CPU ile tüm oturum akışı ARM64 konteynerinde root olarak gerçek zamanda çalıştı (prova, demo_remote, base64 paketi).

- Ürün modu (ADR-0014): `serve` (yapılandırma, döndürme, otomatik toparlanma, `status.json`), systemd birimi, pasif MAVLink v2 telemetrisi (pymavlink ile bayt bayt aynı), `scripts/quality_gate.sh`.

- Olay düzeyinde değerlendirme (ADR-0015) ve alarm kalıcılığı seçimi (ADR-0016): test uçuşlarında yanlış alarm 8 → 3 (117 s), tespit 4/4 (hafif hasarda 4,7–4,9 s); yeni varsayılan giriş 6 pencere.

- "n pencerenin k'sı" oylamalı alarm (ADR-0017): eğitim+doğrulamada mevcut kuraldan iyi çıkmadı; ön kayıtlı kural gereği mevcut kural korundu, **test koşulmadı**; oylama modu kodda var ama kapalı.

- Dış doğrulama (ADR-0018, DronePropA, sıfır atış): sınıflandırıcı şans düzeyinde (pencere AUROC 0,475 / 0,481), öğren ve izle 0,58–0,59; projenin en önemli genelleme sınırlaması olarak raporlandı. Çekince: girdi filtresiz 1 kHz zincirdi, eğitim zinciri değil; zinciri eşlenmiş yeniden test (ADR-0019) planlanıyor; ön kaydı henüz yok.

- Belgeler (2026-12-11): README'ye "Bir bakışta" bloğu, test erişim kaydının tamamlanması, DronePropA atfı, ham kanıt dizini (`benchmarks/README.md`), güven aralıkları (`benchmarks/guven_araliklari.json`), teknik rapora ADR-0017/0018.

## Bekleyenler (donanım)
- O1 erişimi (uzaktan erişim sistemi 2026-12-11'de açıldı; hesap onayı ve randevu bekleniyor, BLOCKERS B1) → kartta `calistir.py`, TIDL gecikmesi (14/14 düğümün kartta da C7x'te çalıştığı), canlı IMU, `tiny_aero selftest` ile öz-test tepkisi, uzaktan demo akışı (`scripts/demo_remote.sh`, DEMO_GUIDE §0), demo videosu ([BLOCKERS.md](BLOCKERS.md)).
- Uzaktan demo: takım kararı, demo uzaktan erişim kartında çekilir ve videoda açıkça belirtilir; ek sorunun yanıtı bekleniyor (BLOCKERS B9).
- Teslim: `tiny-aero/dev` → `main` birleştirme, Actions etkinleştirme, başvuru formu ([SUBMISSION_CHECKLIST.md](SUBMISSION_CHECKLIST.md)).

## Kart erişimi sağlanınca ilk komutlar
```bash
cd <fork>/takimlar/0rce
bash scripts/remote_session.sh --check   # ortam ön kontrolü
sudo bash scripts/remote_session.sh      # board_day.sh + otomatik demo provası + sonuç paketi (scp / --base64)
cat benchmarks/o1_*/OZET.md
```
