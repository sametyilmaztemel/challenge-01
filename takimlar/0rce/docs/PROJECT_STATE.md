# Proje durumu

Son güncelleme: 2026-12-11. Genel durum: **YAZILIM HAZIR / GERÇEK O1'DE ÇALIŞTI (uzaktan erişim kartı) / DEMO VİDEOSU BEKLİYOR**.

## Tamamlananlar
- Resmî şartname, doküman sayfaları, `olcum/` betikleri ve forum Edge AI kategorisi incelendi; uyumluluk matrisi: [COMPETITION_COMPLIANCE.md](COMPETITION_COMPLIANCE.md).
- Fork ve takım klasörü `takimlar/0rce/`; `olcum/kontrol.py --takim 0rce` hatasız.
- Runtime: sensör soyutlaması (ICM-20948 SPI, CSV oynatma, sentetik), doğrulayıcı, ONNX/TIDL backend politikası, olay durum makinesi, CLI, çevrimdışı pano; 370 otomatik test ([TESTING.md](TESTING.md)).
- Sağlık katmanı: sağlık skoru ve sağlık uyarısı (kademeli düşüş; öncü süre iddia edilmez), açıklanabilir alarm, bilinmeyen örüntü dedektörü, jiroskop sapma izleme; doğrulama ham çıktıları `benchmarks/dogrulama_2026-12-09/`.
- Tek komutlu demo başlatıcı `scripts/demo.sh` ([DEMO_GUIDE.md](DEMO_GUIDE.md)).
- E04 (dar ağ, 2.723 parametre): doğrulama 0,967 ± 0,007 (3 tohum; yeniden çalıştırıldı).
- Veri: UAV-FD, uçuş bazlı ayrım, 375 Hz, ön kayıtlı 480 pencerelik test seti.
- Deneyler: örnekleme hızı, E01–E08 ve dayanıklılık deneyleri, H1/H2/H5; seçim kuralı ADR-0006/0007 → `tmn-w-375hz-dcyf-v1`.
- TIDL 11_00_06_00 derlemesi (v1): 1 alt-graf, 11/11 düğüm C7x'te (x86 derleyici raporu). v2'nin 14/14 düğümü gerçek O1'de TIDL günlüğüyle doğrulandı.
- Model dondurulduktan sonra test değerlendirmesi: resmî `calistir.py`, ARM64 Ubuntu 22.04 konteynerinde internetsiz `basarili`, macro F1 0,9500; TIDL INT8 emülasyonu 0,9499.
- **v2 (2026-12-10), `tmn-w-375hz-dcyf-sev-v2`:** çok çıkışlı ONNX (`logits` / `severity_logits` / `embedding`), 24.254 parametre, TIDL'de 1 alt-graf 14/14 düğüm (x86 derleyici raporu); sınıflandırma yolu v1 ile bit düzeyinde aynı. Resmî betik v2 ile ARM64'te `basarili` (macro F1 0,949951).
- Hasar şiddeti başlığı (ADR-0008): görülmemiş M4 motorunda tek seferlik test macro F1 0,801; `test-seti/` gerçek örneklerinde 0,802 CPU / 0,789 TIDL INT8 emülasyonu.
- Öğren ve izle (ADR-0009): `tiny_aero learn` + `--baseline`; bands öznitelikleri (değiştirilmiş seçim kuralı belgelendi); test (bir kez): diğer sağlam uçuşta yanlış alarm 0, AUROC 0,937.
- Canlı spektrogram, pano kartları ("Hasar şiddeti", "Öğren ve izle"); oynatma panoda hiçbir zaman CANLI görünmez.

- Güven kalibrasyonu (ADR-0010, çevrimdışı analiz; ECE `degerlendir.sh` çıktısında), arızalı motor konumu araştırması (ADR-0011, eşik altı → sınırlama), `tiny_aero profile` (ARM64 1,48 ms/pencere), TIDL karışık hassasiyet çalışması (INT8 korundu).

- Kart günü araçları (ADR-0012): `scripts/board_day.sh` (tüm kart ölçümleri tek komutla), `training/device_update.py` (yalnızca sınıflandırma başlığı uyarlanır; şiddet başlığı korunur; jüri modeli değişmez). Sentetik kayıtlarla uçtan uca denendi: TIDL 14/14, emülasyon uyumu 1,00.

- Uzaktan erişim demosu (ADR-0013; forum /t/1049): IMU öz-test uyarımı (`live --stimulus selftest`, `scripts/stimulus.sh`), etiketli yazılım enjeksiyonu yedeği, pano uyarım bandı, `scripts/demo_remote.sh`, `tiny_aero selftest` ölçümü; simülasyonda (varsayılan öz-test büyüklükleri) kare dalgada cihaz anomalisi 0,33–0,46 s, 50 ms darbe yalnızca ≥25 mg varsayımında algılandı, dinlenmede yanlış bölüm 0. Forum cevabı belgelerle çelişiyor (BLOCKERS B9).

- Uzaktan oturum araçları: `scripts/remote_session.sh` (ön kontrol, ölçümler, otomatik demo provası, sonuç paketi), `scripts/rehearsal_summary.py`, `scripts/unpack_results.sh` (sha256 ve yol denetimi), pano tek ekran demo görünümü (`?view=demo`: manşette "öğren ve izle" cihaz anomalisi kartı; İHA kartı ADR-0018 gereği "eğitim alanı dışında" notuyla küçük; kanıt şeridinde sağlayıcı, pencere başı gecikme, işlenen pencere, pencere aralığı, kimlik kaydından kart/`host_id`, veri tazeliği, saat; `LIVE` yalnızca karttaki sensör, bitmemiş koşu ve ≤5 s taze veriyle).

- Kuru çalıştırma (`remote_session.sh --dry-run`): simüle IMU + CPU ile tüm oturum akışı ARM64 konteynerinde root olarak gerçek zamanda çalıştı (prova, demo_remote, base64 paketi).

- Ürün modu (ADR-0014): `serve` (yapılandırma, döndürme, otomatik toparlanma, `status.json`), systemd birimi, pasif MAVLink v2 telemetrisi (pymavlink ile bayt bayt aynı), `scripts/quality_gate.sh`.

- Olay düzeyinde değerlendirme (ADR-0015) ve alarm kalıcılığı seçimi (ADR-0016): test uçuşlarında yanlış alarm 8 → 3 (117 s), tespit 4/4 (hafif hasarda 4,7–4,9 s); yeni varsayılan giriş 6 pencere.

- "n pencerenin k'sı" oylamalı alarm (ADR-0017): eğitim+doğrulamada mevcut kuraldan iyi çıkmadı; ön kayıtlı kural gereği mevcut kural korundu, **test koşulmadı**; oylama modu kodda var ama kapalı.

- Dış doğrulama (ADR-0018, DronePropA, sıfır atış): sınıflandırıcı şans düzeyinde (pencere AUROC 0,475 / 0,481), öğren ve izle 0,58–0,59; projenin en önemli genelleme sınırlaması olarak raporlandı.

- Sensör zinciri eşlenmiş dış doğrulama (ADR-0019, ön kayıtlı, tek çalıştırma): girdi genliği eşlendiğinde de sınıflandırıcı AUROC 0,449 (≤ 0,60); "platform sınırı" yargısı korundu. Öğren ve izle SP2'de 0,74–0,90, SP1'de 0,58–0,66; karıştırıcı nedeniyle aktarılabilirlik kanıtı sayılmadı (`benchmarks/dis_dogrulama_dronepropa_v2.json`).

- Alan içi istatistiksel sağlamlık (ADR-0020, test verisine dokunulmadı, tek tohum): LOMO gerçek veri F1 ortancası resmî 0,5624 / 2 sınıf 0,7399, test 0,9249 aralığın üstünde (başlık iyimser); OOF'ta (6, 3) 29 yanlış alarm bölümü, bütçeye uyan aday yok, varsayılan değişmedi; öğren-izle ×1,5 eşiği oturumlar arasında yanlış alarm veriyor, CUSUM önerildi; darbe sınıfı kısa biçimlere genelleşiyor; şiddet uçuş kimliğinden ayrıştırılamadı (negatif kontrol 0,7219); DLPF öykünmesi mevcut ayarda ~0,10 kayıp (`benchmarks/dogrulama_2026-12-12/`).

- **Gerçek O1 oturumu (2026-12-11, uzaktan erişim kartı):** Edge AI paketi oturumda kuruldu (1 yeniden başlatma). Resmî `calistir.py` TIDL ile `basarili` (macro F1 0,9499, `tidl_aktif` 1, TIDL ↔ CPU uyumu 0,9833, 1,47 / 1,54 ms); canlı ICM-20948 375,0 Hz; öz-test tepkisi güçlü (ivme ~437–533 mg); TIDL + öz-test demo provası (cihaz anomalisi 0,60–0,92 s, dinlenmede yanlış bölüm 0); servis + MAVLink 60 s (1195 çerçeve, 0 hata); 15 dk TIDL dayanıklılık testi (yanlış alarm 0, RSS sabit 59,8 MB). Olumsuz bulgular: TIDL bu modelde CPU'dan hızlı değil (1,37 ↔ 1,06 ms) ve CPU yükünü azaltmıyor (%44,1 ↔ %40,9); yoklamalı okuma 15 dakikada pencerelerin %2,4'ünü geçersiz kıldı (`benchmarks/o1_2026-12-11/`). Oturumda bulunan çıktı yolu hatası `board_day.sh`'ta düzeltildi (`055f130`).

- Belgeler (2026-12-11): README'ye "Bir bakışta" bloğu, test erişim kaydının tamamlanması, DronePropA atfı, ham kanıt dizini (`benchmarks/README.md`), güven aralıkları (`benchmarks/guven_araliklari.json`), teknik rapora ADR-0017/0018.

## Bekleyenler (donanım)
- Demo videosu: uzaktan erişim kartında yeni bir randevuyla çekilecek (akış ve prova hazır; [BLOCKERS.md](BLOCKERS.md) B5).
- Yoklamalı okuma boşlukları: ICM-20948 donanım FIFO'su ile okuma düzeltmesi ve kartta yeniden ölçüm (yapılmadı; [LIMITATIONS.md](LIMITATIONS.md) md. 28).
- ADR-0020 tohum 2 ve 3 (makine boşalınca; koşulamazsa sınırlama olarak kalır, LIMITATIONS md. 31).
- Uzaktan demo: takım kararı, demo uzaktan erişim kartında çekilir ve videoda açıkça belirtilir; ek sorunun yanıtı bekleniyor (BLOCKERS B9).
- Teslim: `tiny-aero/dev` → `main` birleştirme, Actions etkinleştirme, başvuru formu ([SUBMISSION_CHECKLIST.md](SUBMISSION_CHECKLIST.md)).

## Yeni bir kart oturumunda ilk komutlar
```bash
cd <fork>/takimlar/0rce
bash scripts/remote_session.sh --check   # ortam ön kontrolü
sudo bash scripts/remote_session.sh      # board_day.sh + otomatik demo provası + sonuç paketi (scp / --base64)
cat benchmarks/o1_*/OZET.md      # ilk oturumun sonuçları: benchmarks/o1_2026-12-11/README.md
```
