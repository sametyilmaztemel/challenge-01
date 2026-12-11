# Doğrulama 2026-12-12: test dışı istatistiksel sağlamlık (ADR-0020)

Ön kayıt ve sonuçlar: [docs/adr/0020-in-domain-statistical-rigour.md](../../docs/adr/0020-in-domain-statistical-rigour.md).
Hiçbir dosya test uçuşlarını (NO_FAULT5/6, FAULT_M4_5/10) ya da `test-seti/`'ni kullanmaz; `guven_araliklari.json`
yalnızca daha önce commit edilmiş test özetlerini okur. Her JSON `git_commit` alanı taşır.

| Dosya | Analiz | Betik | Veri |
|---|---|---|---|
| `lomo_cv.json` | (a) bir-motor-dışarıda çapraz doğrulama, uçuş bloğu bootstrap | `training/cv_lomo.py` | 14 test dışı uçuş |
| `guven_araliklari.json` | (b) Poisson / Wilson / bootstrap aralıkları | `training/exact_cis.py` | commit edilmiş özetler |
| `alarm_oof_secim.json` | (c) katlar-dışı alarm kuralı seçimi (ardışık, oylama, EWMA, CUSUM) | `training/alarm_oof.py` | LOMO dışarıdaki uçuşlar |
| `ogren_izle_esik.json` | (c2) öğren-izle eşiği, bir-sağlam-uçuş-dışarıda, çok oturum, CUSUM | `training/baseline_threshold.py` | test dışı uçuşlar |
| `darbe_stres.json` | (d) darbe stres testi, eğitimde olmayan biçimler, genlik taraması | `training/impact_stress.py` | doğrulama pencereleri |
| `siddet_kontrolleri.json` | (e) şiddet: negatif kontrol, uçuş başına, ESC ortak değişkenleri, LOMO | `training/severity_controls.py` | test dışı uçuşlar |
| `dlpf_taramasi.json` | (f) ICM-20948 DLPF taraması (öykünme) | `training/dlpf_sweep.py` | doğrulama pencereleri |
| `bosta_kapisi_marj.json` | (g) boşta kapısı ↔ sınıflandırıcı marj haritası (sentetik) | `training/idle_margin.py` | sentetik |
