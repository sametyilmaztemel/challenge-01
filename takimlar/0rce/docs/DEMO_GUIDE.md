# Demo videosu rehberi

Son güncelleme: 2026-12-12. Durum: **kartta prova yapıldı, video çekilmedi.** İlk uzaktan erişim oturumunda
(2026-12-11) otomatik prova ve `demo_remote.sh` + pano gerçek O1'de çalıştı
([`benchmarks/o1_2026-12-11/README.md`](../benchmarks/o1_2026-12-11/README.md) §6). Bir sonraki randevu için
çekim akışı: §0.1 (zamanlı), §0.3 (`demo_remote.sh --prepare` / `--show --auto-stimulus`), §0.5 (açıklama metni). Forumdaki resmî cevaba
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

### 0.1 Bir sonraki randevu: zamanlı akış (tek operatör, kesintisiz çekim)

Hedef: tek randevuda en az bir **kullanılabilir, 30–90 s, kesintisiz** ekran kaydı. Önce çekim, sonra ölçüm:
ölçüm paketi zaman kalırsa alınır.

Süre kaynakları: paket kurulumu (~5 dk, indirme dahil) ve yeniden başlatma 2026-12-11 oturumunda **operatör
gözlemidir, kayıtlı ölçüm değildir**. Ölçüm paketinin ~4,5 dk'sı kayıttan çıkarılır (prova adımı betiğin 145.
saniyesinde başladı, `oturum_olcumleri_r2/rehearsal.txt`; üstüne 30 s öğrenme + 75 s canlı izleme + paketleme).
`--prepare` ve çekim süreleri betik ayarlarından gelir (30 s öğrenme, TIDL denemesi en çok 45 s, takvim 50 s);
gerçek kartta henüz ölçülmedi. `--show` modeli TIDL'de yeniden açar; otomatik uyarım takvimi ilk pencereyi
canlı izleme sürdükçe bekler, bu yüzden "~60 s" model açılış süresi kadar uzayabilir. Son 5 dakika organizatöre ayrılmıştır: **55. dakikada her şey bitmiş olmalı.**

| Dakika | Adım | Komut / beklenen |
|---|---|---|
| önce | Bilgisayarda hazırlık | Ekran kaydedici (ör. OBS) 1920×1080, terminal yazı tipi büyük; §0.5'teki açıklama metni hazır |
| 0–3 | Bağlan, repoyu güncelle | SSH; `cd ~/challenge-01/takimlar/0rce && git pull`; `PS1='$ '` |
| 3–12 | Kurulum + tek yeniden başlatma | `sudo bash scripts/remote_session.sh --setup` → kod 10 ise `sudo systemctl reboot`, yeniden bağlan, `--setup` tekrar → `HAZIR` |
| 12–14 | **Hazırlık (kamera dışı)** | `sudo bash scripts/demo_remote.sh --prepare` → son satır `READY backend=tidl stimulus=selftest ... dashboard=127.0.0.1:8765` |
| 14–15 | Pano tüneli | Bilgisayarda ikinci terminal: `ssh -N -L 8765:127.0.0.1:8765 <kullanici>@<kart>`; tarayıcıda `http://127.0.0.1:8765/?view=demo` |
| 15–30 | **Çekim (birkaç deneme)** | Kaydı başlat → `sudo bash scripts/demo_remote.sh --show --auto-stimulus` → ~60 s sonra `özet:` satırı → kaydı durdur. Her deneme ~2 dk; iyi bir kayıt olunca bir yedek daha |
| 30–36 | Ölçüm paketi (zaman varsa) | `sudo bash scripts/demo_remote.sh --stop`, sonra `sudo bash scripts/remote_session.sh` (~4,5 dk) |
| 36–48 | İsteğe bağlı | §0.4 FIFO dayanıklılık testi; aynı anda demo çalışmaz |
| 48–52 | Sonuçları al | Aşağıdaki "Sonuçları kopyalama"; `/tmp` randevu sonunda silinir |
| 52–55 | Temizlik | `sudo bash scripts/demo_remote.sh --stop`; `ps -eo pid,args \| grep '[t]iny_aero'` boş olmalı; oturumu kapat |

Kurulum hiç gerekmezse (paket zaten varsa `--setup` doğrudan "HAZIR" der) kazanılan ~8 dk çekime eklenir.

**Yedek yollar (karar ağacı):**
- `--setup` ikinci kez de TIDL açamazsa (kod 1, "yeniden başlatma zaten yapıldı"): ikinci kez yeniden
  başlatılmaz. `sudo bash scripts/demo_remote.sh --prepare --cpu` → terminalde büyük
  **"TIDL BU OTURUMDA YOK - CPU ARKA UCU"** bandı, satırlar ve pano `CPU` der. Video açıklamasına §0.5'teki CPU
  notu eklenir. TIDL çalışırken `--cpu` reddedilir (kod 2).
- `--prepare` "TIDL açılmadı" ile biterse (kod 2, en çok ~45 s): önce `--setup` (gerekirse yeniden başlatma),
  sonra `--prepare` tekrar; yine olmazsa `--prepare --cpu`.
- Öz-test kuralı (ADR-0013 ek 2026-12-12) `inject-vibration` seçerse: `--prepare` bunu kendisi uygular ve
  `READY ... stimulus=inject-vibration` yazar; çekimde etiket "yazılım enjeksiyonu" olur, açıklamaya §0.5'teki
  enjeksiyon notu eklenir. Elle zorlamak için: `--prepare --stimulus inject-vibration`.
- Pano açılmazsa (`dashboard=YOK`, ör. port dolu): çekim yalnızca terminalle de geçerlidir; ya da
  `sudo TINY_AERO_DASH_PORT=8766 bash scripts/demo_remote.sh --prepare` ve tünel 8766.
- Otomatik takvim istenmezse (iki operatör): `sudo bash scripts/demo_remote.sh --show` ve ikinci SSH
  terminalinden `bash scripts/stimulus.sh square 8` / `off` (§0.3). `--show` Ctrl+C ile durur ve özet yazar.
- Çekim kötü giderse: kaydı durdur, `--show --auto-stimulus` tekrar (hazırlık tekrarlanmaz; kart yeniden
  başlatıldıysa `--show` bunu fark eder ve `--prepare` ister).
- Eski tek adımlı kullanım (`sudo bash scripts/demo_remote.sh [inject-vibration]`) aynen çalışır.

**Sonuçları kopyalama.** Her çekimin kaydı `/home` altında kalır:
`benchmarks/o1_<tarih>/demo_cekim/` → `take_<saat>.jsonl.gz` (ham canlı kayıt), `take_<saat>.txt` (ekrandaki
saniyelik satırlar ve uyarım komutları; kimlik bloğu ve makine adı yazılmaz), `selftest_<saat>.json` ve
`baseline_<saat>.json`. Kartta: `tar czf ~/demo_<tarih>.tar.gz -C benchmarks o1_<tarih>/demo_cekim`;
bilgisayarda (repo kökünde): `scp <kullanici>@<kart>:demo_<tarih>.tar.gz . && tar xzf demo_<tarih>.tar.gz -C takimlar/0rce/benchmarks/`.
`remote_session.sh` çalıştıysa onun yazdırdığı `scp ...tar.gz` komutu da çalıştırılır. Ekran kaydı zaten
bilgisayardadır.

Yalnızca web terminali varsa sonuçlar `--base64` ile alınır (aşağıda).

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
- Ölçümler `board_day.sh` ile alınır: TIDL, canlı IMU ve **öz-test tepkisi** (`selftest.json`). Provanın uyarımı
  önceden kayıtlı kuralla seçilir (ADR-0013 ek 2026-12-12): tepki/gürültü oranı ivmede ya da jiroskopta ≥ 5 ise
  öz-test, değilse etiketli `inject-vibration`; karar `OZET.md`'ye yazılır. Yalnızca kararı görmek için
  `bash scripts/remote_session.sh --stimulus-rule`; elle yedek: `--rehearse --stimulus inject-vibration`.
- **Otomatik prova:** 30 s dinlenme öğrenmesi, ardından 75 s canlı izleme; uyarım takvimi betik tarafından
  uygulanır (8 Hz kare, kapalı, 3 Hz kare, kapalı, 50 ms darbe). `rehearsal_ozet.json` her uyarım için cihaz
  anomalisinin gecikmesini, son bölümün uyarım kapandıktan sonra bitip bitmediğini ve dinlenmedeki yanlış
  bölümleri yazar. Başarı ölçütü yalnızca kare dalgalardır; 50 ms darbe bilgi amaçlıdır (simülasyonda ancak
  ≥25 mg varsayımında algılandı). Bu,
  demonun kartta çekimden önce gerçekten çalıştığının ölçümüdür.
- **Sonuçları kartın dışına alma:** betik sonunda bir `.tar.gz` ve `scp` komutu yazdırılır. Yalnızca web
  terminali varsa `--base64` ile paket ekrana yazılır. Metin bilgisayarda bir dosyaya yapıştırılıp
  `bash scripts/unpack_results.sh dosya.txt` ile açılır; betik sha256'yı ve dosya yollarını denetler.

### 0.3 Video çekimi (tek operatör: bir terminal + tarayıcı yan yana)

Ekran düzeni (1920×1080 kayıt): solda kartın SSH terminali, sağda tarayıcıda pano
(`http://127.0.0.1:8765/?view=demo`, tünel §0.1). Ekranda kart adresi, kullanıcı adı ya da anahtar görünmemeli;
terminal istemi `PS1='$ '` ile sadeleştirilir. Tünel terminali kayıt alanının dışında tutulur.

```bash
# kamera dışı, randevu başına bir kez (çekimler arasında tekrarlanmaz)
sudo bash scripts/demo_remote.sh --prepare
# KAYIT BAŞLAR -> tek komut -> ~60 s sonra "özet:" -> KAYIT DURUR
sudo bash scripts/demo_remote.sh --show --auto-stimulus
```

`--show` ekranı temizler ve sırasıyla şunları basar:
1. **Kimlik bloğu** (bir kez): kart modeli (`/proc/device-tree/model`), makine adı (laboratuvar kartının adı),
   çekirdek, `t3-gem-o1-edgeai` sürümü, ONNX Runtime sürümü ve sağlayıcıları (`TIDLExecutionProvider`), tarih,
   açık kalma süresi, okunabiliyorsa SoC sıcaklığı, sensör `/dev/spidev0.3`.
2. Arka uç satırı (`TIDL (C7x hızlandırıcı)`) ya da CPU yedeğinde büyük CPU bandı; uyarım etiketi
   ("ICM-20948 öz-testi = simüle arıza uyarımı ...").
3. Canlı izleme: saniyede bir satır (cihaz durumu, öğren-izle skoru/eşiği, sınıflandırıcı etiketi, arka uç,
   çıkarım süresi, uyarım) ve yalnızca değişiklik satırları: `>>> CİHAZ ANOMALİSİ`, `<<< cihaz normale döndü`,
   `~~~ uyarım AÇIK/kapalı`.
4. Zaman damgalı uyarım komutları (`[t+10 s] UYARIM KOMUTU: square 8 ...`). Sabit takvim: 10 s dinlenme,
   10 s 8 Hz kare, 10 s kapalı, 8 s 3 Hz kare, 12 s kapalı (toplam 50 s + 2 s pay). Kimlik bloğu ve model
   açılışıyla birlikte çekim 30–90 s aralığında kalır.
5. `özet:` satırı (pencere sayısı, geçersiz pencere, cihaz anomalisi bölümü, arka uç, ortalama çıkarım).

Elle uyarım (iki operatör ya da otomatik takvim istenmezse): `sudo bash scripts/demo_remote.sh --show`, ikinci
SSH terminalinde:
```bash
echo "UYARIM: ICM-20948 öz-testi = simüle arıza uyarımı (fiziksel titreşim değil; kart uzakta ve hareketsiz)"
bash scripts/stimulus.sh square 8           # ~10 s
bash scripts/stimulus.sh off                # normale dönüş
```
ve terminal 1'de Ctrl+C (özet yazılır, uyarım kapatılır).

Çekim kuralları:
- Kayıt, `--show` komutu yazılmadan önce başlar ve `özet:` satırından sonra durur; arada kesilmez.
- Uyarım her zaman **simüle** diye etiketlenir: terminaldeki etiket satırı, panodaki kaynak
  `icm20948-spi+selftest`, mavi öz-test bandı ve video açıklaması. Yazılım enjeksiyonu kullanılırsa etiket
  ona göre değişir (`+inject`, sarı bant). Hiçbiri fiziksel arıza diye sunulmaz.
- Ana sinyal **cihaz anomalisi** (öğren-izle) satırıdır. Sınıflandırıcı etiketi masadaki kartta alan dışıdır:
  gerçek O1'deki ilk provada dinlenme pencerelerinin 105/530'u `abnormal_vibration` aldı
  (`benchmarks/o1_2026-12-11/oturum_olcumleri/rehearsal_ozet.json`, `rest_labels`). Anlatımda teşhis diye
  sunulmaz.
- Hız iddiası yapılmaz: bu küçük modelde TIDL CPU'dan hızlı değil (1,37 ms ↔ 1,06 ms) ve CPU yükünü azaltmıyor
  (tek çekirdeğin %44,1'i ↔ %40,9'u). TIDL, yarışmanın hızlandırıcı koşulu için kullanılır
  ([`benchmarks/o1_2026-12-11/README.md`](../benchmarks/o1_2026-12-11/README.md) §2).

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

Çekim akışı ve zamanlama için §0.1 ve §0.3'e bakın (tek operatör, `--show --auto-stimulus`).

Gerçek O1'deki ilk provada (TIDL + öz-test, `oturum_olcumleri/`) cihaz anomalisi 8 Hz kare dalgada 0,92 s,
3 Hz'de 0,60 s sonra geldi; uyarım kapanınca bölüm 0,63 s / 0,88 s içinde bitti; dinlenmede yanlış bölüm 0;
50 ms tek darbe, 6 ardışık pencere isteyen alarm kuralı (ADR-0016) yüzünden beklendiği gibi alarm üretmedi
([`benchmarks/o1_2026-12-11/README.md`](../benchmarks/o1_2026-12-11/README.md) §6). Aynı oturumdaki ikinci
provada (`oturum_olcumleri_r2/rehearsal.txt`) gecikmeler 0,575 s / 0,591 s, bitişler 0,618 s / 0,879 s idi. Öz-test tepkisi ivmeölçerde
437–533 mg, gürültü ~1,2 mg (aynı belge §5). Önceki kart dışı simülasyon değerleri
(`benchmarks/dogrulama_2026-12-09/uzaktan_demo_simulasyon.json`) yalnızca tarihsel kayıttır. Takvim bu
yüzden darbe içermez. `--show --auto-stimulus` akışı yalnızca kart dışında kuru çalıştırmayla
(`TINY_AERO_DRY_RUN=1`, simüle IMU, CPU; `tests/test_demo_remote.py`) denendi; gerçek O1'de ilk kez bir sonraki
randevuda çalışacak.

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

### 0.5 Video açıklaması (hazır metin)

YouTube başlığı: `0rce · Tiny-Aero Edge AI · T3 Gemstone O1 canlı demo (uzaktan erişim kartı)`.
`<commit>` yerine çekimde kullanılan commit yazılır; köşeli parantezli notlar yalnızca o durumda eklenir.

```text
Tiny-Aero Edge AI, takım 0rce: T3 Gemstone O1 üzerinde canlı IMU anomali izleme.

Bu video, organizatörün uzaktan erişim laboratuvarındaki bir T3 Gemstone O1 kartında (TI AM67A) tek çekim
ve kesintisiz kaydedildi; kurgu ve hızlandırma yoktur. Kart uzakta ve masada hareketsizdir; çekim
sırasında karta kimse dokunmadı. Soldaki terminal karta SSH ile bağlıdır: ilk satırlar kart modelini,
çekirdeği, Edge AI paket sürümünü ve ONNX Runtime sağlayıcılarını gösterir. Sağdaki pano kartta çalışır
ve SSH tüneliyle açılmıştır.

Ne görüyorsunuz: kart üstü ICM-20948 IMU'dan 375 Hz canlı veri, kartın C7x hızlandırıcısında (TIDL)
gerçek zamanlı çıkarım ve "öğren ve izle" katmanı. Kartın dinlenme normali çekimden hemen önce 30 s
öğrenildi; ekrandaki "CİHAZ ANOMALİSİ" satırı bu normalden sapmayı gösterir.

Uyarım: uzaktaki karta fiziksel titreşim verilemediği için IMU'nun kendi öz-test (self-test) özelliği
kullanıldı. Öz-testte sensör elektroniği ölçüm elemanını kendisi saptırır. Bu SİMÜLE bir arıza
uyarımıdır; kartın hareketi ya da gerçek bir mekanik arıza değildir. Uyarım komutları ekranda zaman
damgasıyla görünür.

Sınıflandırıcı İHA uçuş verisiyle eğitildi; masada duran kart onun alanının dışındadır. Bu yüzden
ekrandaki sınıf etiketi arıza teşhisi olarak yorumlanmamalıdır; demonun ana sinyali cihaz anomalisidir.

Uzaktan erişim kartında demo: organizatörün forum cevabı, https://community.t3gemstone.org/t/1049
("Uzaktan erişimle demo videosu çekmeye ilişkin herhangi bir kısıt bulunmamaktadır.")

Kod: https://github.com/sametyilmaztemel/challenge-01 (takimlar/0rce), commit <commit>
Model: tmn-w-375hz-dcyf-sev-v2 (jüri modeli, değiştirilmedi)

[YALNIZCA CPU YEDEĞİYLE ÇEKİLDİYSE: Bu oturumda TIDL açılmadı; çıkarım kartın ARM CPU'sunda çalıştı ve
ekranda ile panoda "CPU" yazar. Bu video hızlandırıcı kullanımını göstermez. Hızlandırıcı ölçümleri:
repo, benchmarks/o1_2026-12-11/README.md.]
[YALNIZCA YAZILIM ENJEKSİYONUYLA ÇEKİLDİYSE: "Uyarım" paragrafı yerine: Uyarım, gerçek canlı sensör
örneklerine okunduktan sonra eklenen etiketli bir yazılım sinyalidir (enjeksiyon); fiziksel bir olay
değildir ve kaynak adı "+inject" olarak görünür.]
```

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
