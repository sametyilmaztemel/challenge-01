# Engeller ve açık doğrulamalar

| No | Konu | Durum | Gerekli eylem | Sahibi |
|---|---|---|---|---|
| B1 | Gerçek T3 Gemstone O1 erişimi (referans imaj + Edge AI 11.0) | **Erişim sistemi açıldı (2026-12-11); hesap onayı ve randevu bekleniyor** | Takım Kaptanı `support@t3gemstone.org` adresine takım adıyla uzaktan erişim talebi gönderir (forum /t/984: Edge AI paketi kurulu kart istenebilir) ya da kart temin edilir | Takım Kaptanı |
| B2 | Kart üzerinde TIDL çıkarımı (`TIDLExecutionProvider`) ve hız ölçümü | BLOCKED (B1) | B1 sonrası `sudo python3 olcum/calistir.py --takim 0rce` | Takım |
| B3 | Kart üstü ICM-20948 canlı okuma (`/dev/spidev0.3`) | BLOCKED (B1; uzaktan kartlara çevre birimi bağlanmaz ama kart üstü IMU mevcuttur) | `python -m tiny_aero live --backend tidl --seconds 30` | Takım |
| B4 | Referans imajda `numpy` bulunduğu varsayımı (ADR-0001) | Doğrulanmadı; güvenlik ağı var | `kurulum.sh` kurulum adımında numpy/onnxruntime'ı denetler, numpy yoksa ve pip varsa takımın sanal ortamına `numpy<2` kurar; kartta `remote_session.sh --check` | Takım |
| B5 | Demo videosu (30–90 sn, kesintisiz, gerçek O1) | BLOCKED (B1 oturumu) | Forum /t/1049: uzaktan erişimle çekilebilir. Akış `docs/DEMO_GUIDE.md` §0 (`scripts/demo_remote.sh`, ADR-0013); önce `tiny_aero selftest` ölçülür | Takım |
| B9 | Uzaktan demo kuralının yazılı teyidi | Açık | Belgeler ("kendi düzenek") ile /t/1049 çelişiyor; aynı başlıkta teyit ve öz-test/enjeksiyon sorusu | Takım Kaptanı |
| B6 | Başvuru formu, forum üyeliği (gerçek ad-soyad) | Kullanıcıya ait | Son tarih 20 Aralık 2026 23.59 TSİ | Takım Kaptanı |
| B7 | Fork varsayılan dalı | Açık | Jüri `main` dalını klonlar: geliştirme `tiny-aero/dev` dalında; teslimden önce `main`'e birleştirilmeli | Takım |
| B8 | Fork'ta GitHub Actions | Açık | Fork'larda Actions varsayılan kapalı; Actions sekmesinden bir kez etkinleştirilmeli | Takım Kaptanı |
