# Teslim kontrol listesi

Son güncelleme: 2026-12-11. **Son teslim: 20 Aralık 2026, 23.59 TSİ** (başvuru formu, tek adımda; sonra
kabul edilmez). Her madde [`COMPETITION_COMPLIANCE.md`](COMPETITION_COMPLIANCE.md) satır numarasına (No)
bağlıdır; kabul testi oradadır. Sahip: **Kaptan** = Takım Kaptanı (hesap, form, GitHub ayarları);
**Yazılım** = yazılım ekibi. Engeller: [`BLOCKERS.md`](BLOCKERS.md).

## A. Model ve test seti

- [x] (Yazılım) ADR-0006/0007 kuralıyla final aday seçildi; seçim tablosu yazıldı — No 15
- [x] (Yazılım) `training.package_model` → `model/manifest.json` + `model/tinymotionnet.onnx` — No 15, 16
- [x] (Yazılım) `manifest.sample_rate_hz` = `test-seti/etiketler.csv` `ornekleme_hz` (375) — No 30
- [x] (Yazılım) Test seti seçimden ve model dondurulduktan sonra değerlendirildi (aynı model, iki backend), sonuç ne olursa olsun raporlandı; önceki tek erişim EXPERIMENTS.md erişim kaydında — No 29, ADR-0006
- [x] (Yazılım) `test-seti/` 480 örnek + `etiketler.csv` + `siniflar.txt` + `kaynak_bilgisi.json` commit'te — No 25–28
- [x] (Yazılım) `find takimlar/0rce -size +50M` boş — No 22

## B. TIDL

- [x] (Yazılım) Final ONNX, `11_00_06_00` + `c7x_firmware_version=11_00_00_00` ile derlendi — No 7
- [x] (Yazılım) `emulate_report.json` incelendi; Gemm C7x'te bırakıldı (`--deny-op` yok) — No 8
- [x] (Yazılım) Artefaktlar `model/tidl/`'de; `compile_report.json` → `onnx_sha256` = manifest — No 8, 15
- [x] (Yazılım) [`GEMSTONE_DEPLOYMENT.md`](GEMSTONE_DEPLOYMENT.md) §5 katman dağılımı tablosu rapordan dolduruldu ve README "Model" başlığına işlendi — No 8

## C. Gerçek O1 üzerinde (ilk oturum 2026-12-11; kanıt [`../benchmarks/o1_2026-12-11/`](../benchmarks/o1_2026-12-11/README.md))

- [x] (Kaptan) Uzaktan erişim sağlandı; ilk oturum 2026-12-11 (Edge AI paketi oturumda kuruldu, 1 yeniden başlatma) — B1
- [x] (Yazılım) Referans ortam doğrulandı: `TIDLExecutionProvider` listede, numpy 1.26.4 — No 6, B4
- [x] (Yazılım) `sudo python3 olcum/calistir.py --takim 0rce` → `basarili`; `tidl_aktif == 1`;
      `calistirma_sn` 8,81 < 1800 — No 1, 3, 33, 36
- [x] (Yazılım) `live --backend tidl` → kaynak `icm20948-spi`, 374,8 Hz, alarm 0 (25 s); 15 dk testte %2,4
      pencere zaman boşluğu (B11) — No 2, 9, 34, B3
- [x] (Yazılım) `benchmark --backend tidl/cpu` ve `calistir.py` sonuçları README "Sonuçlar" tablosuna, kaynak dosya
      yoluyla yazıldı (ARM64/emülasyon sayıları kart sonucu olarak yazılmadı) — No 9
- [ ] (Yazılım) Donanım FIFO'lu okuma düzeltmesi ve kartta yeniden ölçüm — B11 (teslim için zorunlu değil; sınırlama olarak raporlandı)

## D. Repo ve dokümantasyon

- [x] (Yazılım) README şablon başlıklarının tamamı Türkçe dolduruldu; yer tutucu kalmadı — No 14, 17–20, 28, 31, 48
- [x] `LICENSE` Copyright satırına takım adı (kişi adı değil) yazıldı — No 13 ("0rce")
- [x] (Yazılım) README'de üçüncü taraf lisans özeti ve [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) bağlantısı — No 14
- [x] (Yazılım) Kişisel veri, ana makine adı, kullanıcı adı, IP taraması temiz (`scripts/arm64/` dahil) — No 37
- [x] (Yazılım) `python3 olcum/kontrol.py --takim 0rce; echo $?` → `0` — No 35
- [x] (Yazılım) `python -m pytest tests -q` geçti (güncel sayı [`TESTING.md`](TESTING.md))
- [x] (Yazılım) Test verisine her erişim [`EXPERIMENTS.md`](EXPERIMENTS.md) erişim kaydında; ham kanıt dizini [`../benchmarks/README.md`](../benchmarks/README.md)
- [x] (Yazılım) Üçüncü taraf veri setleri (UAV-FD, DronePropA; CC BY 4.0) README, [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) ve rapor Kaynakça'sında

## E. Demo videosu (erişim var; kayıt yeni bir randevuda)

- [x] (Kaptan) Uzaktan demo kuralı için ek soru gönderildi (2026-12-11); takım kararı: demo uzaktan erişim kartında, videoda açıkça belirtilerek ([`BLOCKERS.md`](BLOCKERS.md) B9)
- [ ] (Kaptan) Forum /t/1049 cevabının tarihli ekran görüntüsü ya da PDF'i `docs/forum_t1049_<tarih>.pdf` olarak eklendi (B9 ve uyum tablosu No 42'deki alıntının repodaki kanıtı; şu an yok)
- [ ] (Kaptan) Video açıklamasına ve ekrana: "Organizatörün uzaktan erişim kartında çekildi (/t/1049); uyarım sensör öz-testidir, mekanik arıza değildir"
- [x] (Yazılım) Uzaktan kartta `scripts/board_day.sh` çalıştı; `selftest.json` öz-test tepkisi gürültünün yüzlerce
      katı (ivme ~437–533 mg), yedek gerekmedi; TIDL + öz-test provası geçti — [`DEMO_GUIDE.md`](DEMO_GUIDE.md) §0
- [ ] (Yazılım) 60–75 s tek çekim, gerçek O1, `scripts/demo_remote.sh`, kaynak `icm20948-spi+selftest` ve uyarım
      bandı görünür — No 42, 43
- [ ] (Kaptan) YouTube'a liste dışı ya da herkese açık yüklendi; bağlantı README "Demo videosu" başlığında — No 42

## F. GitHub ve teslim

- [ ] (Yazılım) `tiny-aero/dev` → `main` birleştirildi; `git ls-remote origin main` = teslim commit'i — No 24, B7
- [ ] (Kaptan) Fork'ta **Actions** etkinleştirildi; son push'ta "Takım klasörü kontrolü" yeşil — No 23, B8
- [ ] (Kaptan) Fork **public**: `gh repo view --json visibility -q .visibility` → `PUBLIC` — No 12
- [ ] (Kaptan) Değişiklikler yalnızca `takimlar/0rce/` altında — No 11
- [ ] (Kaptan) Tüm üyeler T3 Gemstone Forum üyesi; profil bağlantıları hazır — No 45
- [ ] (Kaptan) Takım yapısı, kaptan, gerekiyorsa veli onayı / danışman — No 46, 47
- [ ] (Kaptan) **Başvuru formu** (fork bağlantısı + video bağlantısı) **20 Aralık 2026 23.59 TSİ'den önce**
      gönderildi — No 44, B6
