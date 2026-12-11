# Demo videosu rehberi

Son güncelleme: 2026-12-11. Durum: **BLOCKED (uzaktan erişim oturumu bekleniyor)**. Forumdaki resmî cevaba
göre demo uzaktan erişim kartında çekilebilir ([/t/1049](https://community.t3gemstone.org/t/1049)). Belgelerle
çelişki için bkz. [ADR-0013](adr/0013-remote-board-demo.md) ve [`BLOCKERS.md`](BLOCKERS.md) B5/B9.

## 0. Uzaktan erişim kartında demo (birincil yol, ADR-0013)

Uzaktaki karta kimse dokunamaz; titreşim yerine kart üstü ICM-20948'in **öz-test** uyarımı kullanılır. Sensör
elektroniği ölçüm elemanını kendisi saptırır, kart hareket etmez. Yedek olarak gerçek akışa **etiketli
yazılım enjeksiyonu** yapılabilir. İkisi de fiziksel arıza diye sunulmaz.

Uzaktan erişim kuralları (organizatör e-postası, 2026-12-11):
- Randevu sitesinden hesap açılır (Linux kullanıcı adı sonradan değişmez), yönetici onayı beklenir, randevu alınır;
  boş kart varsa "Hemen başlat" kullanılabilir.
- Bağlantı: tarayıcı (web terminal, uzak masaüstü), SSH ya da VS Code Remote-SSH. SSH için açık anahtar sitede eklenir.
- Randevular 10:00–17:00 arası 1 saatlik dilimler halindedir. Tek randevu en fazla 4 saat, haftalık toplam en fazla
  10 saat sürebilir.
- `sudo` yetkisi vardır.
- **`/home` oturumlar arasında korunur (en fazla 2 GB); `/home` dışı (kurulan paketler dahil) her oturumda silinir.**
- Son 5 dakika yedekleme ve sıfırlama için ayrılmıştır.
- Terminal ve SSH çıktıları organizatörce kaydedilir: ekrana parola ya da anahtar yazdırılmaz.
- Finalist takımlara O1 kartı verileceği bildirildi; final gösterimi fiziksel kartla yapılabilir.

Oturum hazırlığı (repo `/home` altında klonlanır; sonuçlar kalıcıdır):
```bash
git clone https://github.com/sametyilmaztemel/challenge-01.git && cd challenge-01/takimlar/0rce
bash scripts/remote_session.sh --check          # 1 dk: Edge AI paketi, IMU, root, TIDL sağlayıcısı
sudo bash scripts/remote_session.sh --install-edgeai   # yalnızca paket yoksa (forum /t/984), sonra sudo reboot
sudo bash scripts/remote_session.sh             # ~15 dk: board_day.sh + otomatik demo provası + sonuç paketi
```
- **Kart olmadan kuru çalıştırma:** `bash scripts/remote_session.sh --dry-run` aynı betikleri simüle IMU ve CPU ile
  gerçek zamanda çalıştırır; kaynak kimliği `dryrun-sim:` ile başlar, sonuçlar `dryrun_<tarih>/` klasörüne yazılır
  ve hiçbir zaman kart sonucu sayılmaz. 2026-12-11'de ARM64 Ubuntu 22.04 konteynerinde root olarak tüm akış
  çalıştı: prova her kare dalgada cihaz anomalisini ~0,33 s'de verdi, uyarım kapanınca bölüm bitti, dinlenmede
  yanlış bölüm 0; `demo_remote.sh` ikinci terminalden açılan uyarımla aynı sonucu verdi; base64 paketi sha256 ile
  doğrulandı (`benchmarks/dogrulama_2026-12-09/uzaktan_oturum_kuru_calistirma.json`).
- Ölçümler `board_day.sh` ile alınır: TIDL, canlı IMU ve **öz-test tepkisi** (`selftest.json`). Tepki gürültünün
  çok üstünde değilse öz-test yerine `inject-vibration` kullanılır (`sudo bash scripts/remote_session.sh --rehearse --stimulus inject-vibration`).
- **Otomatik prova:** 30 s dinlenme öğrenmesi, ardından 75 s canlı izleme; uyarım takvimi betik tarafından
  uygulanır (8 Hz kare, kapalı, 3 Hz kare, kapalı, 50 ms darbe). `rehearsal_ozet.json` her uyarım için cihaz
  anomalisinin gecikmesini, son bölümün uyarım kapandıktan sonra bitip bitmediğini ve dinlenmedeki yanlış
  bölümleri yazar. Başarı ölçütü yalnızca kare dalgalardır; 50 ms darbe bilgi amaçlıdır (simülasyonda ancak
  ≥25 mg varsayımında algılandı). Bu,
  demonun kartta çekimden önce gerçekten çalıştığının ölçümüdür.
- **Sonuçları kartın dışına alma:** betik sonunda bir `.tar.gz` ve `scp` komutu yazdırılır. Yalnızca web
  terminali varsa `--base64` ile paket ekrana yazılır. Metin bilgisayarda bir dosyaya yapıştırılıp
  `bash scripts/unpack_results.sh dosya.txt` ile açılır; betik sha256'yı ve dosya yollarını denetler.

Çekim (ekran kaydı; iki SSH terminali ve SSH tüneliyle tarayıcıda pano):
```bash
# terminal 1 (kart): kimlik + TIDL kontrolü, 30 s dinlenme öğrenmesi, canlı izleme + pano
sudo bash scripts/demo_remote.sh            # ya da: sudo bash scripts/demo_remote.sh inject-vibration
# terminal 2 (kart): uyarımı kamerada görünür biçimde aç/kapat
bash scripts/stimulus.sh square 8           # ~15 s
bash scripts/stimulus.sh off                # normale dönüş
bash scripts/stimulus.sh pulse 50           # tek darbe
```

Pano için tarayıcıda `http://127.0.0.1:8765/?view=demo` açılır. Bu görünüm 1920×1080 tek ekrana sığar; üst
şeritte canlılık kanıtları görünür: arka uç (TIDL), model sürümü, sensör saatine göre pencere
aralığı (beklenen ≈85,3 ms; sensörün çıkış hızını gösterir, işlem hızını değil), son verinin kaç saniye önce geldiği (2 s'yi aşarsa kırmızı) ve saat.

Önerilen 60–75 s akış:
1. Kimlik satırları: `/proc/device-tree/model`, makine adı, `TIDLExecutionProvider`, `/dev/spidev0.3`.
2. Pano: `LIVE: icm20948-spi+selftest`, durum NORMAL/idle.
3. `stimulus.sh square 8` → mavi öz-test bandı, spektrumda yeni çizgi, "CİHAZ ANOMALİSİ".
4. `stimulus.sh off` → bölüm kapanır, NORMAL.
5. Anlatım: kart uzakta ve hareketsiz; uyarım sensörün kendi öz-testi; çıkarım kartın C7x hızlandırıcısında;
   test seti eğitimde kullanılmadı (README, split hash'leri).

Simülasyonda (gerçek kart değil; öz-test büyüklüğü varsayım) kare dalgada cihaz anomalisi 0,33–0,46 s içinde
geliyor, 50 ms darbe yalnızca ≥25 mg varsayımında algılanıyor, uyarım kapanınca bölüm kapanıyor ve dinlenmede
yanlış bölüm oluşmuyor (`benchmarks/dogrulama_2026-12-09/uzaktan_demo_simulasyon.json`).

Şartname md. 5 ve "Değerlendirme ve Teslim" sayfası: 30–90 s, **tek çekim, kesintisiz, kurgusuz**, gerçek
O1 üzerinde gerçek zamanlı canlı çalışma; kart ve düzenek görünür; YouTube'a liste dışı ya da herkese açık.
Hedef süre: **60–75 s**.

İlgili belgeler: [`GEMSTONE_DEPLOYMENT.md`](GEMSTONE_DEPLOYMENT.md) (komutlar),
[`SENSOR_INTEGRATION.md`](SENSOR_INTEGRATION.md), [`SUBMISSION_CHECKLIST.md`](SUBMISSION_CHECKLIST.md).

## 1. Kurallar

- **Oynatma ya da sentetik akış asla canlı diye gösterilmez.** Videoda yalnızca `live` komutu çalışır;
  ekrandaki her satırda kaynak `icm20948-spi` görünmelidir. `replay`/`synth` çıktısı (`csv-replay:`,
  `synthetic:`) videoya girmez.
- Kesme, hızlandırma, sonradan eklenen grafik/yazı yok. Sesli anlatım ya da çekim öncesi hazırlanmış
  basılı etiket kullanılabilir.
- Kişisel veri yok: yüz, ad, ekranda kişisel kullanıcı adı/kişisel makine adı görünmemeli (kabuk istemini
  `PS1='$ '` yapın). İstisna: uzaktan erişim kartının laboratuvar adı (ör. `o1-0x`) kişisel veri değildir ve
  kartın kimliğini kanıtlamak için §0'da bilerek gösterilir.
- Titreşim kaynağı güvenli ve düşük enerjili olmalı; karta doğrudan vurulmaz.

## 2. Çekim öncesi kontrol listesi (kendi kartıyla fan/masa akışı; uzaktan kart için §0)

- [ ] Kart referans ortamda; `source /opt/t3-edgeai-env` → `SDK: 11_00_00`.
- [ ] `PYTHONPATH=src python3 -m tiny_aero info` → `available_providers` içinde `TIDLExecutionProvider`.
- [ ] `model/` final paket; `model/tidl/` artefaktları final ONNX'ten derlenmiş (`compile_report.json` →
      `onnx_sha256` = `manifest.json` → `onnx_sha256`).
- [ ] 30 s prova: `live --backend tidl --seconds 30` hatasız; başlangıç satırı `@ 375.0 Hz`;
      `summary` → `invalid_windows` düşük, `window_resets` = 0.
- [ ] **Masada davranış önceden denendi** (bkz. §4): kart sabitken `NORMAL` durumu ve `idle` etiketi (kural
      tabanlı boşta kapısı); titreşim kaynağıyla beklenen `abnormal_vibration`; masaya vuruşta `impact_or_shock`.
      Fan için beklenen sınıf garanti değildir. Denenmeden çekime geçilmez.
- [ ] Titreşim kaynağı hazır ve kapalı (ör. bir kanadına bant yapıştırılarak dengesizleştirilmiş küçük USB
      fan, kart kutusuna/standına temas edecek şekilde; ya da telefon titreşimi). Fan kafesli olmalı.
- [ ] Terminal yazı tipi büyük (videoda okunur), tek terminal penceresi, istem sade.
- [ ] Kamera sabit; kart, IMU'nun yeri, titreşim kaynağı, masa ve ekran aynı karede ya da tek pan hareketiyle
      görülebilir.
- [ ] Kart üstü ICM-20948'in yeri bir etiketle işaretli (kartın IMU sayfasındaki konum).

## 3. Önerilen akış: öğren ve izle (v2)

Sınıflandırıcı İHA verisiyle eğitildiği için masadaki fana vereceği sınıf garanti değildir (§4). Bu yüzden
demonun ana hikâyesi, makinenin kendi normalinden sapmayı izleyen **öğren ve izle** katmanıdır
([ADR-0009](adr/0009-device-baseline-learning.md)); sınıflandırıcı ve hasar şiddeti kartları ikincil gösterilir.

1. **Çekimden hemen önce (kamera dışı ya da çekimin başında):** dengeli kanatlı fan çalışırken, kart son
   konumunda, 60 s öğrenme:
   ```bash
   PYTHONPATH=src python3 -m tiny_aero learn --seconds 60 --backend tidl --out /tmp/device_baseline.json
   ```
   Çıktı satırı `saved`, `windows`, `threshold` içerir. Fan titreşimi boşta kapısının altında kalırsa öğrenme
   bitmez ve neden yazılır; bu durumda `--ignore-idle-gate` eklenir. Öğrenmeden sonra kart ve fan yerinden
   oynatılmaz (taban öğrenildiği koşula bağlıdır; [LIMITATIONS.md](LIMITATIONS.md) md. 19).
   60 s öğrenme ve izleme birlikte 90 s'lik çekime sığmayabilir; öğrenme çekimden önce yapılırsa anlatımda
   bu açıkça söylenir.
2. **Pano ve canlı izleme tabanla** (`scripts/demo.sh` şu an `--baseline` geçirmez; elle başlatılır):
   ```bash
   : > /tmp/tiny-aero-canli.jsonl
   PYTHONPATH=src python3 -m tiny_aero.dashboard --log /tmp/tiny-aero-canli.jsonl --port 8765 &
   PYTHONPATH=src python3 -m tiny_aero live --backend tidl --baseline /tmp/device_baseline.json \
       --log /tmp/tiny-aero-canli.jsonl
   ```
3. **Normal:** dengeli fan çalışıyor; "Öğren ve izle" kartında skor eşiğin altında, `DEVICE_ANOMALY` yok.
4. **Arıza:** fan kapatılır, bir kanadına bant yapıştırılır, yeniden açılır. Beklenen: `DEVICE_ANOMALY`
   kaydı ve spektrogramda dengesizlik çizgisinin (1× ve harmonik) güçlenmesi. Sentetik masa senaryosunda
   1× genliğin ×1,5 ve üstü artışı 5/5 tohumda yakalandı, ×1,25 yakalanmadı
   ([EXPERIMENTS.md](EXPERIMENTS.md)); gerçek fanda kartta doğrulanmadı.
5. **İkincil kartlar:** sınıflandırıcı durumu ve "Hasar şiddeti" kartı (yalnızca sınıflandırıcı
   `abnormal_vibration` derken dolu). Fan için bu kartların göstereceği değer garanti değildir; anlatımda
   böyle söylenir.
6. **Kaynak:** pano yalnızca `icm20948` ile başlayan kaynağı CANLI gösterir; oynatma ve sentetik akış hiçbir
   zaman CANLI görünmez. Videoda yalnızca `live` kullanılır.

## 3b. Çekim akışı (tek çekim; sınıflandırıcı odaklı yedek akış)

| Zaman | Görüntü | Ekranda görünmesi gereken |
|---|---|---|
| 0–8 s | Kart masada; kamera IMU konumunu ve titreşim kaynağını gösterir | — |
| 8–18 s | `PYTHONPATH=src python3 -m tiny_aero info` | `"machine": "aarch64"`, `available_providers` içinde `TIDLExecutionProvider` |
| 18–25 s | `PYTHONPATH=src python3 -m tiny_aero live --backend tidl --log /tmp/tiny-aero-live.jsonl` | `backend=tidl providers=[...TIDLExecutionProvider...]`, `LIVE sensor: icm20948-spi @ 375.0 Hz` |
| 25–35 s | Kart sabit | Satırlar `[NORMAL ...] icm20948-spi idle conf=... backend=tidl infer=...ms` (kural tabanlı boşta kapısı; model bu durumda karar vermez) |
| 35–48 s | Titreşim kaynağı açılır, karta/kutuya temas eder | `SUSPECTED_ANOMALY` → `ANOMALY`, tahmin `abnormal_vibration` |
| 48–55 s | Kaynak kapatılır | En az 3 normal pencereden sonra `NORMAL` (histerezis) |
| 55–63 s | Kartın yanında masaya iki-üç kez parmak boğumuyla vurulur | `impact_or_shock` pencereleri, `ANOMALY` |
| 63–72 s | Sakin bekleme, `Ctrl+C` | `NORMAL`; ardından `summary` JSON (`backend":"tidl"`, `infer_*`, `e2e_*`) |

Durum satırı biçimi (`src/tiny_aero/cli.py`, `_print_state`):
`[DURUM] kaynak tahmin conf=0.00 valid=1 infer=0.00ms backend=tidl`.

`--log` verilmezse JSONL stdout'a da yazılır ve ekranı doldurur; demoda `--log` ile dosyaya yönlendirin.
İsteğe bağlı: aynı JSONL'yi `python3 -m tiny_aero.dashboard --log /tmp/tiny-aero-live.jsonl` ile (kart
üzerinde, yalnızca loopback) görselleştirmek mümkündür; terminal çıktısı tek başına yeterlidir.

## 4. Masada davranış ve yedek plan

Model İHA uçuş verisiyle (UAV-FD, hexarotor gövdesi) eğitilmiştir; masadaki kart farklı montaj, yönelim ve
titreşim ortamıdır ([ADR-0004](adr/0004-dataset-and-taxonomy.md), [ADR-0006](adr/0006-model-selection-rule.md)).
Doğrulama vekillerinde model durağan kartı %100 `abnormal_vibration`, 30 Hz/2 m/s² sinüsü %100
`impact_or_shock` olarak sınıflıyor (`benchmarks/dogrulama_2026-12-09/dayaniklilik.json`,
`bilinmeyen_oruntu.json`); fan denemesinde beklenen sınıf garanti değildir. Durağan kartta ekranda görülen
NORMAL durumu kural tabanlı boşta kapısından gelir (`idle`). Bu yüzden:

1. Çekimden önce §2'deki masa denemesi **zorunludur**. Sonuçlar not edilir; test seti metriğiyle
   karşılaştırılmaz ve README'de "masada gözlem" olarak ayrıca yazılır.
2. Masada model güvenilir değilse **kart üstü uyarlama** yapılır ([ADR-0012](adr/0012-board-day-adaptation.md)):
   ```bash
   # kartta, her sınıf için en az 2 ayrı kayıt (her dosya bir grup)
   PYTHONPATH=src python3 -m tiny_aero record --out /tmp/rec/normal_01.csv --seconds 30 --label normal
   PYTHONPATH=src python3 -m tiny_aero record --out /tmp/rec/vib_01.csv --seconds 30 --label abnormal_vibration
   # geliştirme makinesinde (kayıtlar kopyalandıktan sonra)
   python -m training.device_update --recordings <kayıt_klasörü> --out <aday>
   TIDL_HOST=<x86-docker-host> training/tidl/run_on_host.sh <aday>/tinymotionnet.onnx <aday>/calib.npy <derleme> 64 8
   python -m training.tidl.install_artifacts --compile-dir <derleme> --model-dir <aday>
   # aday klasör karta kopyalanır; demo:
   TINY_AERO_MODEL_DIR=<aday> sudo -E bash scripts/demo.sh --learn 60
   ```
   Yalnızca sınıflandırma başlığı uyarlanır; hasar şiddeti ve gömme çıkışı değişmez. Betik bunu doğrular ve
   UAV doğrulama başarısının ne kadar düştüğünü (`uav_forgetting`) ve kayıt-dışarıda sonucu
   `device_update.json`'a yazar. Boru hattı sentetik kayıtlarla uçtan uca denendi: TIDL 14/14 düğüm,
   emülasyon uyumu 1,00 (`benchmarks/dogrulama_2026-12-09/kart_uyarlama_sentetik.json`).
3. **Jüri modeli değişmez.** `model/` ve `degerlendir.sh` dokunulmadan kalır; uyarlanmış model test setinde
   değerlendirilmez. Videoda ve README'de demo modelinin sürümü (`...-ftdev`) ve uyarlamanın yapıldığı açıkça
   söylenir. Kart kayıtları **`test-seti/`'ne asla eklenmez** ve repoya ham olarak konmaz.

## 5. Yükleme

- YouTube: liste dışı ya da herkese açık; başlıkta takım adı ve "T3 Gemstone O1 canlı demo".
- Açıklamaya: repo bağlantısı, kullanılan commit, model sürümü (`manifest.model_version`).
- Bağlantı README "Demo videosu" başlığına ve başvuru formuna eklenir.

## Tek komutla başlatma

```bash
cd takimlar/0rce
sudo bash scripts/demo.sh --check     # ortam: TIDLExecutionProvider, /dev/spidev0.3, root
sudo bash scripts/demo.sh             # canlı izleme (TIDL) + kartta pano (127.0.0.1:8765)
```
Bilgisayarda ayrı terminal: `ssh -L 8765:127.0.0.1:8765 <kullanici>@<kart-adresi>`, ardından tarayıcıda
`http://127.0.0.1:8765`. Panoda sağlık skoru, durum, sağlık uyarısı (kademeli düşüş), alarm açıklaması
("Alarm kararı en çok … eksenine duyarlı (…); model en çok … Hz bandına dayanıyor"), bilinmeyen örüntü
göstergesi, ivme/jiroskop spektrogramı ve "Hasar şiddeti" kartı canlı izlenir. "Öğren ve izle" kartı için
`--baseline` gerekir; `demo.sh` bunu geçirmediğinden §3'teki elle başlatma kullanılır. Kaynak etiketi `icm20948-spi`
olmalıdır; `csv-replay` ya da `synthetic` görünüyorsa çekim yapılmaz.

## Öğren-izle ile tek komut

```bash
sudo bash scripts/demo.sh --learn 60    # dengeli fan çalışırken 60 s normal öğrenilir, ardından canlı izleme başlar
```
Öğrenilen taban `device_baseline.json` olarak kaydedilir (repoya girmez) ve sonraki `sudo bash scripts/demo.sh`
çalıştırmalarında otomatik kullanılır. Öğrenme çekimden hemen önce yapılır; videoda bu söylenir.
