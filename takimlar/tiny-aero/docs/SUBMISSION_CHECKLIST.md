# Teslim kontrol listesi

Son güncelleme: 2026-12-09. **Son teslim: 20 Aralık 2026, 23.59 TSİ** (başvuru formu, tek adımda; sonra
kabul edilmez). Her madde [`COMPETITION_COMPLIANCE.md`](COMPETITION_COMPLIANCE.md) satır numarasına (No)
bağlıdır; kabul testi oradadır. Sahip: **Kaptan** = Takım Kaptanı (hesap, form, GitHub ayarları);
**Yazılım** = yazılım ekibi. Engeller: [`BLOCKERS.md`](BLOCKERS.md).

## A. Model ve test seti

- [ ] (Yazılım) ADR-0006 kuralıyla final aday seçildi; seçim tablosu yazıldı — No 15
- [ ] (Yazılım) `training.package_model` → `model/manifest.json` + `model/tinymotionnet.onnx` — No 15, 16
- [ ] (Yazılım) `manifest.sample_rate_hz` = `test-seti/etiketler.csv` `ornekleme_hz` (375) — No 30
- [ ] (Yazılım) Test seti seçimden sonra **bir kez** değerlendirildi, sonuç ne olursa olsun raporlandı — No 29, ADR-0006
- [ ] (Yazılım) `test-seti/` 480 örnek + `etiketler.csv` + `siniflar.txt` + `kaynak_bilgisi.json` commit'te — No 25–28
- [ ] (Yazılım) `find takimlar/tiny-aero -size +50M` boş — No 22

## B. TIDL

- [ ] (Yazılım) Final ONNX, `11_00_06_00` + `c7x_firmware_version=11_00_00_00` ile derlendi — No 7
- [ ] (Yazılım) `emulate_report.json` incelendi; Gemm kararı (`--deny-op Gemm` ya da değil) verildi — No 8
- [ ] (Yazılım) Artefaktlar `model/tidl/`'de; `compile_report.json` → `onnx_sha256` = manifest — No 8, 15
- [ ] (Yazılım) [`GEMSTONE_DEPLOYMENT.md`](GEMSTONE_DEPLOYMENT.md) §5 katman dağılımı tablosu rapordan dolduruldu ve README "Model" başlığına işlendi — No 8

## C. Gerçek O1 üzerinde (BLOCKED: B1)

- [ ] (Kaptan) Kart ya da uzaktan erişim sağlandı (`support@t3gemstone.org`, forum /t/984) — B1
- [ ] (Yazılım) Referans ortam doğrulandı: `TIDLExecutionProvider` listede, `import numpy` çalışıyor — No 6, B4
- [ ] (Yazılım) `sudo python3 olcum/calistir.py --takim tiny-aero` → `basarili`; `tidl_aktif == 1`;
      `calistirma_sn` < 1800 — No 1, 3, 33, 36
- [ ] (Yazılım) `live --backend tidl --seconds 30` → `icm20948-spi @ 375.0 Hz`, hata yok — No 2, 9, 34, B3
- [ ] (Yazılım) `benchmark --backend tidl` ve `calistir.py` sonuçları README "Sonuçlar" tablosuna, kaynak dosya
      yoluyla yazıldı (ARM64/emülasyon sayıları kart sonucu olarak yazılmaz) — No 9

## D. Repo ve dokümantasyon

- [ ] (Yazılım) README şablon başlıklarının tamamı Türkçe dolduruldu; yer tutucu kalmadı — No 14, 17–20, 28, 31, 48
- [ ] (Kaptan) `LICENSE` Copyright satırına takım adı (kişi adı değil) yazıldı — No 13
- [ ] (Yazılım) README'de üçüncü taraf lisans özeti ve [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) bağlantısı — No 14
- [ ] (Yazılım) Kişisel veri, ana makine adı, kullanıcı adı, IP taraması temiz (`scripts/arm64/` dahil) — No 37
- [ ] (Yazılım) `python3 olcum/kontrol.py --takim tiny-aero; echo $?` → `0` — No 35
- [ ] (Yazılım) `python -m pytest tests -q` geçti ([`TESTING.md`](TESTING.md))

## E. Demo videosu (BLOCKED: kart)

- [ ] (Yazılım) [`DEMO_GUIDE.md`](DEMO_GUIDE.md) §2 masa denemesi yapıldı — No 42
- [ ] (Yazılım) 60–75 s tek çekim, gerçek O1, `live --backend tidl`, kaynak `icm20948-spi` görünür — No 42, 43
- [ ] (Kaptan) YouTube'a liste dışı ya da herkese açık yüklendi; bağlantı README "Demo videosu" başlığında — No 42

## F. GitHub ve teslim

- [ ] (Yazılım) `tiny-aero/dev` → `main` birleştirildi; `git ls-remote origin main` = teslim commit'i — No 24, B7
- [ ] (Kaptan) Fork'ta **Actions** etkinleştirildi; son push'ta "Takım klasörü kontrolü" yeşil — No 23, B8
- [ ] (Kaptan) Fork **public**: `gh repo view --json visibility -q .visibility` → `PUBLIC` — No 12
- [ ] (Kaptan) Değişiklikler yalnızca `takimlar/tiny-aero/` altında — No 11
- [ ] (Kaptan) Tüm üyeler T3 Gemstone Forum üyesi; profil bağlantıları hazır — No 45
- [ ] (Kaptan) Takım yapısı, kaptan, gerekiyorsa veli onayı / danışman — No 46, 47
- [ ] (Kaptan) **Başvuru formu** (fork bağlantısı + video bağlantısı) **20 Aralık 2026 23.59 TSİ'den önce**
      gönderildi — No 44, B6
