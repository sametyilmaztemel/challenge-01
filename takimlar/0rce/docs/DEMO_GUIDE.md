# Demo videosu rehberi

Son güncelleme: 2026-12-11. Durum: **kartta prova yapıldı, video çekilmedi.** İlk uzaktan erişim oturumunda
(2026-12-11) otomatik prova ve `demo_remote.sh` + pano gerçek O1'de çalıştı
([`benchmarks/o1_2026-12-11/README.md`](../benchmarks/o1_2026-12-11/README.md) §6). Forumdaki resmî cevaba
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

İlk oturumda öğrenilenler (2026-12-11, gerçek O1; kaynak: [`benchmarks/o1_2026-12-11/README.md`](../benchmarks/o1_2026-12-11/README.md)
ve `oturum_olcumleri_r2/on_kontrol.txt`):
- Laboratuvar imajında **Edge AI paketi yok**. `t3-gem-o1-edgeai` (11.0-3) oturum içinde `apt` ile kuruldu;
  paket `edgeai-apps` overlay'ini kendisi ekledi (elle overlay düzenlenmez).
- Kurulumdan hemen sonra TIDL çalışmadı ("Create state function failed", remoteproc'lar çevrimdışı); **tek bir
  yeniden başlatma** (`sudo systemctl reboot`) çözdü. Paket o randevunun sonuna kadar kaldı.
- `/home` dışı her randevu sonunda silindiği için kurulum + yeniden başlatma **her randevuda tekrarlanır**.
- `/dev/spidev0.3` `root:spi 660` (`oturum_olcumleri_r2/on_kontrol.txt`); oturum kullanıcısı `spi` grubunda
  olduğu için IMU `sudo` olmadan okundu (operatör gözlemi; kayıtlı bir `id` çıktısı yok). TIDL için `sudo` ve `source /opt/t3-edgeai-env` gerekir;
  ortam dosyası tanımsız değişkenlere başvurabildiği için önce `set +u` (betikler bunu kendisi yapar).
- Sitede eklenen SSH anahtarı **bir sonraki** oturumdan itibaren geçerli olur (aşağıdaki not).
- `calistir.py` çıktı klasörü takım klasörünün dışında olmalı; ilk denemede içeride olduğu için "olcum_hatasi"
  verdi, `scripts/board_day.sh` içinde düzeltildi (`055f130`).
- Uzaktan bekleme döngülerinde `pgrep -f <desen>` kullanılmaz: desen, döngüyü çalıştıran `ssh` komut satırının
  kendisiyle de eşleşir ve döngü hiç bitmez. PID dosyası ya da `ps -eo pid,args | grep '[t]iny_aero'` kullanılır.

### 0.1 Bir saatlik randevu akışı (zamanlı)

Süreler 2026-12-11 oturumundandır. Ölçüm paketi için kaynak: prova adımı betiğin 145. saniyesinde başladı
(`oturum_olcumleri_r2/rehearsal.txt`), ardından 30 s öğrenme + 75 s canlı izleme ve paketleme gelir: toplam
~4,5 dk. Paket kurulumu (~5 dk, indirme dahil) ve yeniden başlatma süreleri **operatör gözlemidir, kayıtlı
ölçüm değildir**. Son 5 dakika organizatörün yedekleme/sıfırlamasına ayrılmıştır: **55. dakikada her şey bitmiş olmalı.**

| Dakika | Adım | Komut / not |
|---|---|---|
| 0–3 | Bağlan, repoyu güncelle | SSH (ya da web terminali); `cd ~/challenge-01/takimlar/0rce && git pull` (repo `/home` altında kalır) |
| 3–11 | Kurulum + tek yeniden başlatma (~8 dk) | `sudo bash scripts/remote_session.sh --setup` → "YENİDEN BAŞLATMA GEREKLİ" (kod 10) yazarsa `sudo systemctl reboot`, ~1–2 dk sonra yeniden bağlan, `--setup` tekrar → "HAZIR" |
| 11–17 | Ölçüm paketi (~4,5 dk) | `sudo bash scripts/remote_session.sh` → `OZET.md` satırı `prova: tamam ...` olmalı; değilse çekime geçmeden `rehearsal_ozet.json`'a bak |
| 17–32 | Demo çekimi (birkaç deneme) | §0.3; her deneme ~2 dk (30 s öğrenme + 60–75 s çekim) |
| 32–48 | Sonraki ölçüm (isteğe bağlı) | §0.4: 15 dk dayanıklılık testi; zaman kalmadıysa atlanır |
| 48–52 | Sonuçları al | `remote_session.sh`'in yazdırdığı `scp ...tar.gz` komutu; ek klasörler için `tar czf ~/ek_<tarih>.tar.gz ...` + `scp`. `/tmp` randevu sonunda silinir: **scp randevu içinde yapılır**. `benchmarks/o1_<tarih>/` `/home`'da kalır |
| 52–55 | Temizlik | Pano ve canlı izleme Ctrl-C ile kapatılır; `ps -eo pid,args \| grep '[t]iny_aero'` boş olmalı; `rm -f /tmp/tiny-aero-uyarim /tmp/tiny-aero-canli.jsonl`; oturum kapatılır |

Kurulum hiç gerekmezse (paket zaten varsa `--setup` doğrudan "HAZIR" der) kazanılan ~8 dk çekime ya da ölçüme
eklenir. Yalnızca web terminali varsa sonuçlar `--base64` ile alınır (aşağıda).

**SSH anahtarı notu.** Randevu sitesine eklenen açık anahtar yalnızca bir **sonraki** oturumda etkinleşir. Aynı
oturumda SSH gerekiyorsa web terminalinde yalnızca **açık** anahtar `~/.ssh/authorized_keys` sonuna eklenir:
```bash
mkdir -p ~/.ssh && chmod 700 ~/.ssh
echo '<açık anahtar satırı, ssh-ed25519 ...>' >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys
```
Terminal çıktısı organizatörce kaydedilir: gizli anahtar, parola ya da belirteç hiçbir zaman yazılmaz ya da
yapıştırılmaz. Dosya `/home` altında olduğu için sonraki randevularda da geçerlidir.

### 0.2 Komutlar

Oturum hazırlığı (repo `/home` altında klonlanır; sonuçlar kalıcıdır):
```bash
git clone https://github.com/sametyilmaztemel/challenge-01.git && cd challenge-01/takimlar/0rce   # yalnızca ilk kez
sudo bash scripts/remote_session.sh --setup     # her randevuda: paket yoksa kurar, TIDL'i dener; gerekirse reboot ister
bash scripts/remote_session.sh --check          # 1 dk: Edge AI paketi, IMU, root, TIDL sağlayıcısı
sudo bash scripts/remote_session.sh             # ~4,5 dk: board_day.sh + otomatik demo provası + sonuç paketi
```
`--setup` hiçbir zaman kendisi yeniden başlatmaz; çıkış kodu 0 hazır, 10 yeniden başlatma gerekli, 1 hatadır.
Paket yokken `sudo bash scripts/remote_session.sh` ölçüme başlamadan durur ve `--setup`'ı gösterir.
`bash scripts/remote_session.sh --dry-run --setup` kurulum adımının kart dışı provasıdır: `apt` çalışmaz, root
istenmez, model yalnızca CPU'da açılır.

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

### 0.3 Video çekimi (iki terminal + tarayıcı yan yana)

Ekran düzeni (1920×1080 kayıt): solda üst üste iki SSH terminali, sağda tarayıcıda pano. Pano tüneli
bilgisayarda açılır: `ssh -L 8765:127.0.0.1:8765 <kullanici>@<kart>`; tarayıcıda
`http://127.0.0.1:8765/?view=demo` (2026-12-11'de bu yolla çalıştı). Ekranda kart adresi, kullanıcı adı ya da
anahtar görünmemeli; terminal istemi gerekirse `PS1='$ '` ile sadeleştirilir.

```bash
# terminal 1 (kart): kimlik satırları + TIDL kontrolü, 30 s dinlenme öğrenmesi, canlı izleme + pano
sudo bash scripts/demo_remote.sh            # ya da: sudo bash scripts/demo_remote.sh inject-vibration
# terminal 2 (kart): önce etiket, sonra uyarımı kamerada görünür biçimde aç/kapat
echo "UYARIM: ICM-20948 öz-testi = simüle arıza uyarımı (fiziksel titreşim değil; kart uzakta ve hareketsiz)"
bash scripts/stimulus.sh square 8           # ~15 s
bash scripts/stimulus.sh off                # normale dönüş
bash scripts/stimulus.sh pulse 50           # tek darbe (alarm beklenmez, aşağıya bakın)
```

Çekim kuralları:
- Kayıt, terminal 1'deki **kimlik satırları** ekrandayken başlar ve kesilmez (tek çekim). Kimlik satırları
  kayıtta okunur kalmalı: `/proc/device-tree/model`, makine adı, `TIDLExecutionProvider`, `/dev/spidev0.3`.
- Uyarım her zaman **simüle** diye etiketlenir: terminal 2'deki `echo` satırı, panodaki kaynak
  `icm20948-spi+selftest` ve anlatım. Yazılım enjeksiyonu (`inject-vibration`) kullanılırsa etiket ona göre
  değiştirilir. Hiçbiri fiziksel arıza diye sunulmaz.
- Hız iddiası yapılmaz: bu küçük modelde TIDL CPU'dan hızlı değil (1,37 ms ↔ 1,06 ms) ve CPU yükünü azaltmıyor
  (tek çekirdeğin %44,1'i ↔ %40,9'u). TIDL, yarışmanın hızlandırıcı koşulu için kullanılır
  ([`benchmarks/o1_2026-12-11/README.md`](../benchmarks/o1_2026-12-11/README.md) §2).
- Çekim başarısızsa terminal 1 Ctrl-C ile kapatılır, `bash scripts/stimulus.sh off` verilir ve baştan alınır.

Pano için tarayıcıda `http://127.0.0.1:8765/?view=demo` açılır. Bu görünüm 1920×1080 ve 1280×720'de tek ekrana
sığar. Düzen:
- **Manşet kartı "Öğren ve izle — cihaz anomalisi"**: kartın kendi dinlenme verisinden öğrenilen taban
  (ADR-0009), skor/eşik oranı ve eğilimi, son tespitte öne çıkan özellikler. Demodaki asıl iddia budur.
- **İHA sınıflandırıcısı kartı** küçük ve "eğitim alanı dışında (ADR-0018)" notuyla gösterilir: masadaki kart
  bu modelin alanı değildir, etiket teşhis değildir; yalnızca modelin cihazda (TIDL/CPU) çalıştığını gösterir.
  `idle` etiketi kural tabanlı boşta kapısıdır (model kararı değil); yanında modelin en olası sınıfı yazar.
- **Üst kanıt şeridi**: sağlayıcı (kimlik kaydındaki ilk oturum sağlayıcısı, TIDL ise yeşil), son pencerenin
  çıkarım gecikmesi, işlenen pencere sayısı, pencere aralığı (sensör saatine göre, beklenen ≈85,3 ms; sensörün
  çıkış hızını gösterir, işlem hızını değil), kimlik kaydından kart modeli ve makine kimliği özeti (`host_id`),
  Edge AI / ONNX Runtime sürümleri, model sürümü, saat ve verinin kaç saniye önce geldiği (2 s'yi aşarsa kırmızı).
- **Kaynak etiketi**: `LIVE: icm20948-…` yalnızca kaynak karttaki sensörse, koşu bitmemişse (pencereden sonra
  `summary` gelmemişse) ve son pencere 5 s içinde okunduysa görünür. Bitmiş ya da bayat bir kart kaydı
  `NOT LIVE (kayıt: koşu bitti)` / `NOT LIVE (kayıt/bayat: …)`, replay/sentetik/kuru çalıştırma
  `NOT LIVE (replay/synthetic)` olarak gösterilir; eski bir kayıt canlı diye sunulamaz.

Önerilen 60–75 s akış:
1. Kimlik satırları: `/proc/device-tree/model`, makine adı, `TIDLExecutionProvider`, `/dev/spidev0.3`.
2. Pano: `LIVE: icm20948-spi+selftest`, durum NORMAL/idle.
3. Terminal 2'de etiket satırı, sonra `stimulus.sh square 8` → mavi öz-test bandı, spektrumda yeni çizgi, "CİHAZ ANOMALİSİ".
4. `stimulus.sh off` → bölüm kapanır, NORMAL.
5. Anlatım: kart uzakta ve hareketsiz; uyarım sensörün kendi öz-testi (simüle arıza uyarımı); çıkarım kartın
   C7x hızlandırıcısında; test seti eğitimde kullanılmadı (README, split hash'leri).

Gerçek O1'deki ilk provada (TIDL + öz-test, `oturum_olcumleri/`) cihaz anomalisi 8 Hz kare dalgada 0,92 s,
3 Hz'de 0,60 s sonra geldi; uyarım kapanınca bölüm 0,63 s / 0,88 s içinde bitti; dinlenmede yanlış bölüm 0;
50 ms tek darbe, 6 ardışık pencere isteyen alarm kuralı (ADR-0016) yüzünden beklendiği gibi alarm üretmedi
([`benchmarks/o1_2026-12-11/README.md`](../benchmarks/o1_2026-12-11/README.md) §6). Aynı oturumdaki ikinci
provada (`oturum_olcumleri_r2/rehearsal.txt`) gecikmeler 0,575 s / 0,591 s, bitişler 0,618 s / 0,879 s idi. Öz-test tepkisi ivmeölçerde
437–533 mg, gürültü ~1,2 mg (aynı belge §5). Önceki kart dışı simülasyon değerleri
(`benchmarks/dogrulama_2026-12-09/uzaktan_demo_simulasyon.json`) yalnızca tarihsel kayıttır.

### 0.4 Sonraki oturumda ölçülecek: FIFO okuma modu dayanıklılık testi

15 dakikalık TIDL dayanıklılık testinde pencerelerin %2,4'ü (255/10 546) `timestamp_gap` yüzünden geçersiz
sayıldı ve etkin hız 372,0 Hz oldu (beklenen 375). Neden: sürücü sensörü zamanlayıcıyla tek tek örnekliyor,
donanım FIFO'su kullanılmıyor; süreç kısa süre beklediğinde örnek kaçıyor. Yanlış alarm 0'dı
([`benchmarks/o1_2026-12-11/README.md`](../benchmarks/o1_2026-12-11/README.md) §9).

Sonraki randevuda, ICM-20948 FIFO okuma modu koda eklenmişse (bu belge yazılırken eklenmemişti), aynı test
o modla tekrarlanır ve yan yana raporlanır:
```bash
# takım klasöründen; çift tırnak: $PWD ve $HOME sudo'dan önce, kullanıcının değerleriyle açılır
sudo bash -c "set +u; source /opt/t3-edgeai-env; export PYTHONPATH=$PWD/src;
  python3 -m tiny_aero live --backend tidl --seconds 900 --quiet --log $HOME/soak_fifo.jsonl <FIFO modu seçeneği>"
python3 training/soak_summary.py ~/soak_fifo.jsonl ~/soak_fifo_ozet.json
```
Karşılaştırma ölçütleri: geçersiz pencere oranı (%2,4'e karşı), etkin örnekleme hızı (372,0 Hz'e karşı), yanlış
alarm (0 kalmalı), çıkarım gecikmesi ve tepe bellek. Sonuç ne çıkarsa çıksın olduğu gibi yazılır; FIFO modu yoksa
bu adım atlanır ve süre çekime verilir. Test süresince kart hareketsiz kalır, aynı anda demo çalıştırılmaz
(ikisi de aynı IMU'yu kullanır).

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
