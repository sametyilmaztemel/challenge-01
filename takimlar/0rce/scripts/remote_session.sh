#!/usr/bin/env bash
# Uzaktan erişim oturumu (randevulu; /home kalıcı, /home dışı her oturumda silinir) için tek komutluk akış (ADR-0013).
#
#   sudo bash scripts/remote_session.sh --setup        # HER RANDEVUNUN BAŞINDA: Edge AI paketi yoksa kurar (~5 dk),
#                                                      # TIDL'i dener; yeniden başlatma gerekirse söyler (kendisi yapmaz):
#                                                      #   sudo systemctl reboot  ->  yeniden bağlanınca --setup tekrar
#   bash scripts/remote_session.sh --check            # 1 dk: ortam, Edge AI paketi, IMU, root, ağ
#   sudo bash scripts/remote_session.sh               # ~5 dk: board_day.sh + otomatik demo provası + paket
#   sudo bash scripts/remote_session.sh --rehearse    # ~2 dk: yalnızca demo provası + paket
#   sudo bash scripts/remote_session.sh --rehearse --stimulus inject-vibration   # öz-test zayıfsa yedek uyarım
#   bash scripts/remote_session.sh --dry-run          # KART OLMADAN prova: simüle IMU + CPU; sonuçlar dryrun_<tarih>/
#                                                     # (asla kart sonucu değildir; paket o1_ adını almaz)
#   bash scripts/remote_session.sh --dry-run --setup  # kurulum adımının kuru provası: apt çalışmaz, model CPU'da yüklenir
#   bash scripts/remote_session.sh --stimulus-rule    # öz-test kuralını (ADR-0013 ek 2026-12-12) bugünkü selftest.json'a
#                                                     # uygular ve kararı yazar; ölçüm yapmaz
# Öz-test kuralı: --stimulus verilmediyse ya da selftest* verildiyse prova uyarımı bu açılışta yazılmış
# selftest.json'dan seçilir: tepki/gürültü >= 5 (ivme ya da jiroskop) -> selftest, değilse ya da ölçüm yoksa
# inject-vibration. İstenen inject-* hiç değişmez.
#   (--install-edgeai: --setup'ın eski adı)
# --setup çıkış kodları: 0 hazır, 10 yeniden başlatma gerekli, 1 hata (yeniden başlatmadan sonra yine
# çalışmıyorsa ikinci kez yeniden başlatma istenmez: kod 1, docs/GEMSTONE_DEPLOYMENT.md §6).
# (Ayarlar argümanla verilir: sudo, ortam değişkenlerini varsayılan olarak siler.)
#
# Organizatör kuralları (2026-12-11 e-postası): /home her oturum sonunda yedeklenir ve sonraki randevuda geri gelir
# (en fazla 2 GB); /home dışındaki her şey (kurulan paketler dahil) silinir. Repo /home altında klonlanmalı: sonuçlar
# kalıcıdır. Yine de her oturumun sonuçları tek bir .tar.gz olarak paketlenir ve scp ile alınır.
# Laboratuvar imajında Edge AI paketi yoktur; --setup her randevuda kurar. 2026-12-11'de TIDL kurulumdan sonra bir
# yeniden başlatmaya kadar çalışmadı ("Create state function failed", remoteproc'lar çevrimdışı); yeniden başlatma
# sonrası paket randevu boyunca kaldı. Yalnızca web terminali varsa --base64 ile paket ekrana yazılır ve
# bilgisayarda scripts/unpack_results.sh ile açılır. Hiçbir sonuç uydurulmaz; adımların durumu OZET.md'dedir.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SELF="$HERE/scripts/$(basename "${BASH_SOURCE[0]}")"
cd "$HERE"
usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$SELF"; }
MODE=full
B64=0
KIND=selftest
DRY=0
while [ $# -gt 0 ]; do
    case "$1" in
        --check) MODE=check ;;
        --rehearse) MODE=rehearse ;;
        --setup|--install-edgeai) MODE=setup ;;
        --base64) B64=1 ;;
        --stimulus) shift; KIND="${1:-}" ;;
        --stimulus-rule) MODE=rule ;;
        --dry-run) DRY=1 ;;
        -h|--help) usage; exit 0 ;;
        *) usage; exit 2 ;;
    esac
    shift
done
case "$KIND" in selftest|selftest-accel|selftest-gyro|inject-vibration|inject-impact) ;;
    *) echo "HATA: --stimulus selftest|selftest-accel|selftest-gyro|inject-vibration|inject-impact"; exit 2 ;; esac
DAY="$(date +%Y-%m-%d)"
PREFIX=o1
if [ "$DRY" -eq 1 ]; then
    # Dry run: the same scripts, but the IMU is simulated (source id "dryrun-sim:...") and inference uses the CPU.
    export TINY_AERO_DRY_RUN=1 TINY_AERO_BACKEND=cpu TINY_AERO_EXPECT_SOURCE=dryrun-sim:icm20948
    PREFIX=dryrun
    echo "######## KURU ÇALIŞTIRMA: simüle IMU, CPU. Bu çıktılar KART SONUCU DEĞİLDİR. ########"
fi
BE="${TINY_AERO_BACKEND:-tidl}"
OUT="${TINY_AERO_BOARD_OUT:-$HERE/benchmarks/${PREFIX}_$DAY}"
CTL="${TINY_AERO_STIMULUS_CONTROL:-/tmp/tiny-aero-uyarim}"
T0=$(date +%s)
el() { echo "[$(( $(date +%s) - T0 )) s]"; }

PKG=t3-gem-o1-edgeai
EDGEAI_ENV="${TINY_AERO_EDGEAI_ENV:-/opt/t3-edgeai-env}"
RPROC_DIR="${TINY_AERO_REMOTEPROC_DIR:-/sys/class/remoteproc}"
BOOT_ID_FILE="${TINY_AERO_BOOT_ID_FILE:-/proc/sys/kernel/random/boot_id}"
PROC_STAT="${TINY_AERO_PROC_STAT:-/proc/stat}"  # btime: a selftest.json older than this boot is not used
REBOOT_MARK="$HERE/.setup_reboot_requested"  # boot id of the boot in which --setup asked for a reboot (git-ignored)
edgeai_version() {  # installed version, empty if missing ('deinstall'/'config-files' states count as missing)
    local st; st="$(dpkg-query -W -f='${db:Status-Status} ${Version}' "$PKG" 2>/dev/null || true)"
    case "$st" in "installed "*) echo "${st#installed }" ;; esac
}

check() {
    local fail=0
    echo "== ön kontrol $(el)"
    echo "kart modeli : $( (tr -d '\0' < /proc/device-tree/model) 2>/dev/null || echo bilinmiyor)"
    echo "kernel      : $(uname -srm)"
    echo "os          : $(grep -E '^PRETTY_NAME=' /etc/os-release 2>/dev/null | cut -d= -f2)"
    echo "python      : $(python3 --version 2>&1)"
    local v; v="$(edgeai_version)"
    if [ -n "$v" ]; then echo "edgeai      : t3-gem-o1-edgeai $v"; else echo "edgeai      : YOK (sudo bash scripts/remote_session.sh --setup)"; fail=1; fi
    if [ -e /dev/spidev0.3 ]; then echo "imu         : /dev/spidev0.3 var ($(stat -c '%U:%G %a' /dev/spidev0.3 2>/dev/null))"; else echo "imu         : /dev/spidev0.3 YOK"; fail=1; fi
    if [ "$(id -u)" -eq 0 ] || sudo -n true 2>/dev/null; then echo "root        : var"; else echo "root        : sudo parola isteyebilir"; fi
    if [ -f /opt/t3-edgeai-env ]; then
        (set +u; source /opt/t3-edgeai-env >/dev/null 2>&1
         python3 -c "import onnxruntime as o, numpy as n; p=o.get_available_providers(); print('onnxruntime :', o.__version__, p); print('numpy       :', n.__version__); import sys; sys.exit(0 if 'TIDLExecutionProvider' in p else 3)") || fail=1
    else
        echo "ortam       : /opt/t3-edgeai-env YOK"; fail=1
    fi
    if timeout 5 python3 -c "import urllib.request; urllib.request.urlopen('https://github.com', timeout=4)" 2>/dev/null; then
        echo "ağ          : internet var (yalnızca kurulum için; değerlendirme ağsız çalışır)"
    else echo "ağ          : internet yok"; fi
    echo "git         : $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null || echo yok)"
    return $fail
}

rproc_summary() {  # "<offline> <total>" over the remote processors (C7x/R5F); "0 0" if not readable
    local f n=0 off=0
    for f in "$RPROC_DIR"/remoteproc*/state; do
        [ -r "$f" ] || continue
        n=$((n + 1)); [ "$(cat "$f" 2>/dev/null)" = offline ] && off=$((off + 1))
    done
    echo "$off $n"
}

# Child-process TIDL check with the same model and loader the runtime uses (model/ manifest + artifacts),
# followed by one all-zero window through the opened session.
PROBE_PY='import sys
import numpy as np
from tiny_aero.inference import OnnxModel, default_model_dir
m = OnnxModel(default_model_dir(), backend=sys.argv[1], probe_timeout_s=120)
z = m.logits(np.zeros(m.manifest.input_shape, np.float32))
assert np.isfinite(z).all(), "non-finite logits"
print("SETUP_PROBE_OK", m.info.active, m.info.session_providers, "window", z.shape)'

probe() {  # probe <log>: 0 if the model opens on $BE and runs one all-zero window
    local log="$1" to=()
    command -v timeout >/dev/null 2>&1 && to=(timeout 300)
    (set +u; [ -f "$EDGEAI_ENV" ] && source "$EDGEAI_ENV" >/dev/null 2>&1
     export PYTHONPATH="$HERE/src"
     exec "${to[@]}" python3 -c "$PROBE_PY" "$BE") > "$log" 2>&1
    local rc=$?
    [ "$rc" -eq 0 ] && grep -q SETUP_PROBE_OK "$log"
}

setup() {
    local installed=0 v log rc
    echo "== kurulum (--setup) $(el)"
    v="$(edgeai_version)"
    if [ "$DRY" -eq 1 ]; then
        echo "KURU: paket durumu: ${v:-YOK}; apt ÇALIŞTIRILMAZ, root istenmez, yeniden başlatma önerilmez."
        echo "KURU: gerçek kartta çalışacak komut: DEBIAN_FRONTEND=noninteractive apt-get install -y $PKG"
    else
        [ "$(id -u)" -eq 0 ] || { echo "HATA: --setup root ister: sudo bash scripts/remote_session.sh --setup"; return 1; }
        if [ -n "$v" ]; then
            echo "edgeai      : $PKG $v zaten kurulu"
        else
            # Forum /t/984: installing the package (it edits uEnv/overlay itself) is allowed.
            # No manual overlay or system package changes are made here.
            echo "edgeai      : YOK -> kuruluyor (2026-12-11'de indirme dahil ~5 dk sürdü)"
            DEBIAN_FRONTEND=noninteractive apt-get update -q || echo "UYARI: apt-get update hata verdi; kurulum yine denenecek"
            DEBIAN_FRONTEND=noninteractive apt-get install -y -q "$PKG" || { echo "HATA: $PKG kurulamadı"; return 1; }
            v="$(edgeai_version)"
            [ -n "$v" ] || { echo "HATA: apt bitti ama $PKG kurulu görünmüyor"; return 1; }
            echo "edgeai      : $PKG $v kuruldu"
            installed=1
        fi
        if grep -qs 'edgeai-apps' /boot/uEnv.txt; then echo "overlay     : edgeai-apps var (/boot/uEnv.txt)"
        else echo "overlay     : edgeai-apps görünmüyor (paket ekler; elle düzenlenmez)"; fi
    fi
    log="$(mktemp "${TMPDIR:-/tmp}/tiny-aero-setup-probe.XXXXXX")"
    echo "== model denemesi (arka uç: $BE) $(el)"
    if probe "$log"; then
        grep SETUP_PROBE_OK "$log" | sed 's/^SETUP_PROBE_OK/model       : açıldı, arka uç/'
        rm -f "$log"
        [ "$DRY" -eq 1 ] || rm -f "$REBOOT_MARK"
        if [ "$DRY" -eq 1 ]; then echo "KURU: kurulum provası tamam (TIDL denenmedi; kart sonucu değildir)"
        else echo "HAZIR: sudo bash scripts/remote_session.sh   (ya da --rehearse / scripts/demo_remote.sh)"; fi
        return 0
    fi
    echo "model denemesi başarısız; son satırlar:"
    tail -4 "$log" | sed 's/^/  | /'
    [ "$DRY" -eq 1 ] && { rm -f "$log"; echo "HATA: kuru provada model CPU'da açılamadı"; return 1; }
    local rp off total
    rp="$(rproc_summary)"; off="${rp% *}"; total="${rp#* }"
    echo "remoteproc  : $off/$total çevrimdışı"
    if [ "$installed" -eq 1 ] || [ "$off" -gt 0 ] || grep -q 'Create state function failed' "$log"; then
        rm -f "$log"
        local boot asked
        boot="$(cat "$BOOT_ID_FILE" 2>/dev/null || true)"
        asked="$(cat "$REBOOT_MARK" 2>/dev/null || true)"
        # A fresh install always needs the reboot (a marker left from an earlier booking is stale then).
        if [ "$installed" -eq 0 ] && [ -n "$boot" ] && [ -n "$asked" ] && [ "$asked" != "$boot" ]; then
            echo
            echo "HATA: yeniden başlatma zaten yapıldı; tekrar başlatmayın, docs/GEMSTONE_DEPLOYMENT.md §6"
            echo "(TIDL yeniden başlatmadan sonra da açılmadı; sebep başka: model artefaktları, ortam, firmware.)"
            return 1
        fi
        [ -n "$boot" ] && echo "$boot" > "$REBOOT_MARK"
        echo
        echo "######## YENİDEN BAŞLATMA GEREKLİ ########"
        echo "Edge AI paketi kurulu ama TIDL henüz çalışmıyor (yeni kurulum / hızlandırıcı çekirdekleri çevrimdışı)."
        echo "2026-12-11'de de böyleydi ve tek bir yeniden başlatma çözdü. Betik kendisi YENİDEN BAŞLATMAZ."
        echo "  1) sudo systemctl reboot"
        echo "  2) yeniden başlatma bitince yeniden bağlanın (repo /home altında, yerinde kalır)"
        echo "  3) sudo bash scripts/remote_session.sh --setup   (bu kez 'HAZIR' yazmalı)"
        return 10
    fi
    rm -f "$log"
    echo "HATA: TIDL çalışmıyor ve yeniden başlatma belirtisi yok (yeniden başlattıysanız: docs/GEMSTONE_DEPLOYMENT.md §6)"
    return 1
}

# Pre-registered self-test go/no-go rule (ADR-0013, amendment 2026-12-12), applied to this session's
# board_day.sh measurement. Never upgrades a requested injection to a self-test.
apply_stimulus_rule() {  # apply_stimulus_rule [record]: sets KIND; "record" also notes it in OZET.md
    local f="$OUT/selftest.json" k why bt
    if [ -f "$f" ]; then
        # a measurement from before this boot may come from another board (same day, other booking): not used
        bt="$(awk '/^btime /{print $2}' "$PROC_STAT" 2>/dev/null)"
        if [ -n "$bt" ] && [ "$(stat -c %Y "$f" 2>/dev/null || stat -f %m "$f")" -lt "$bt" ]; then
            echo "öz-test kuralı: selftest.json bu açılıştan önce yazılmış (başka kart olabilir); ölçüm yok sayıldı"
            f=""
        elif [ -z "$bt" ] && [ "$DRY" -eq 0 ]; then
            echo "öz-test kuralı: açılış zamanı okunamadı; selftest.json'ın tazeliği doğrulanamadı, ölçüm yok sayıldı"
            f=""
        fi
    else
        f=""
    fi
    if [ -z "$f" ]; then
        # ADR-0013 amendment 2026-12-12: no measurement -> the least-claiming label; inject-* is kept
        case "$KIND" in selftest*) k=inject-vibration ;; *) k="$KIND" ;; esac
        echo "öz-test kuralı: geçerli öz-test ölçümü yok; uyarım: $KIND -> $k (kural: ölçüm yoksa inject-vibration)"
        KIND="$k"
        [ "${1:-}" = record ] && echo "öz-test kuralı: ölçüm yok, uyarım $KIND" >> "$OUT/OZET.md"
        return 0
    fi
    why="$(mktemp "${TMPDIR:-/tmp}/tiny-aero-rule.XXXXXX")"
    k="$(python3 "$HERE/scripts/selftest_gate.py" "$f" --requested "$KIND" 2>"$why")" || true
    case "$k" in selftest|selftest-accel|selftest-gyro|inject-vibration|inject-impact) ;; *) k=inject-vibration ;; esac
    cat "$why"
    [ "$k" != "$KIND" ] && echo "uyarım türü $KIND -> $k (kural)"
    KIND="$k"
    if [ "${1:-}" = record ]; then
        echo "öz-test kuralı: uyarım $KIND; $(sed -n '1s/^öz-test kuralı (ADR-0013 ek 2026-12-12): //p' "$why")" >> "$OUT/OZET.md"
    fi
    rm -f "$why"
}

rehearse() {
    local kind="$KIND" log="$OUT/rehearsal.jsonl" bl="$OUT/rehearsal_baseline.json"
    echo "== demo provası (otomatik uyarım takvimi; uyarım türü: $kind) $(el)"
    rm -f "$CTL" "$log" "$OUT/rehearsal_ozet.json"
    (set +u; [ -f /opt/t3-edgeai-env ] && source /opt/t3-edgeai-env
     export PYTHONPATH="$HERE/src"
     python3 -m tiny_aero learn --backend "$BE" --seconds 30 --ignore-idle-gate --out "$bl" \
        --note "remote board at rest (rehearsal)" > "$OUT/rehearsal_learn.txt" 2>&1) \
        || { tail -5 "$OUT/rehearsal_learn.txt"; return 1; }
    (set +u; [ -f /opt/t3-edgeai-env ] && source /opt/t3-edgeai-env
     export PYTHONPATH="$HERE/src"
     exec python3 -m tiny_aero live --backend "$BE" --seconds 75 --quiet --log "$log" --baseline "$bl" \
        --stimulus "$kind" --stimulus-control "$CTL") > "$OUT/rehearsal_live.txt" 2>&1 &
    local pid=$!
    local i
    for i in $(seq 1 50); do [ -w "$CTL" ] && break; sleep 0.2; done
    [ -w "$CTL" ] || { echo "HATA: uyarım kontrol dosyası oluşmadı"; kill $pid 2>/dev/null; tail -5 "$OUT/rehearsal_live.txt"; return 1; }
    # takvim: 10 s dinlenme, 12 s 8 Hz kare, 10 s dinlenme, 12 s 3 Hz kare, 8 s dinlenme, 50 ms darbe, dinlenme
    sleep 10; bash "$HERE/scripts/stimulus.sh" square 8
    sleep 12; bash "$HERE/scripts/stimulus.sh" off
    sleep 10; bash "$HERE/scripts/stimulus.sh" square 3
    sleep 12; bash "$HERE/scripts/stimulus.sh" off
    sleep 8;  bash "$HERE/scripts/stimulus.sh" pulse 50
    wait $pid; local rc=$?
    [ $rc -eq 0 ] || { echo "HATA: canlı izleme kodu $rc"; tail -8 "$OUT/rehearsal_live.txt"; }
    [ -s "$log" ] || { echo "HATA: prova kaydı yok"; return 4; }
    python3 "$HERE/scripts/rehearsal_summary.py" "$log" "$OUT/rehearsal_ozet.json"; local s=$?
    [ $rc -eq 0 ] || return 4  # a crashed live run is never reported as a successful rehearsal
    return $s
}

pack() {
    echo "== paketleme $(el)"
    local tgz="/tmp/tiny-aero-$PREFIX-$DAY-$(date +%H%M%S).tar.gz"
    tar czf "$tgz" -C "$(dirname "$OUT")" "$(basename "$OUT")" || return 1
    chmod 644 "$tgz"
    local sum; sum="$(sha256sum "$tgz" | cut -d' ' -f1)"
    echo "paket : $tgz ($(du -h "$tgz" | cut -f1)), sha256 $sum"
    echo "bilgisayarda (repo kökünde):"
    echo "  scp <kullanici>@<kart>:$tgz . && tar xzf $(basename "$tgz") -C takimlar/0rce/benchmarks/"
    if [ "$B64" -eq 1 ]; then
        # web terminals keep ~1000 lines of scrollback: the base64 copy leaves out the raw JSONL logs
        # (summaries, JSON results and OZET.md are kept); the full package stays at $tgz for scp.
        local small="${tgz%.tar.gz}-ozet.tar.gz"
        tar czf "$small" --exclude='*.jsonl' -C "$(dirname "$OUT")" "$(basename "$OUT")" || return 1
        tgz="$small"; sum="$(sha256sum "$tgz" | cut -d' ' -f1)"
        local lines; lines=$(( ($(stat -c %s "$tgz") * 4 / 3 + 75) / 76 ))
        echo "base64 paketi (JSONL kayıtları hariç): $(du -h "$tgz" | cut -f1), ~$lines satır"
        [ "$lines" -lt 900 ] || echo "UYARI: $lines satır terminal geçmişini aşabilir; çıktıyı parça parça kopyalayın"
        echo "---- TINY-AERO-BASE64-BEGIN $(basename "$tgz") sha256=$sum"
        base64 -w 76 "$tgz"
        echo "---- TINY-AERO-BASE64-END"
        echo "(bu blok bilgisayarda bir dosyaya yapıştırılıp scripts/unpack_results.sh ile açılır)"
    fi
}

case "$MODE" in
    check) check; exit $? ;;
    setup) setup; exit $? ;;
    rule) apply_stimulus_rule; echo "uyarım: $KIND"; exit 0 ;;
esac
[ "$(id -u)" -eq 0 ] || [ "$DRY" -eq 1 ] || { echo "HATA: TIDL root ister: sudo bash scripts/remote_session.sh"; exit 1; }
if [ "$DRY" -eq 0 ] && [ "$BE" = tidl ] && [ -z "$(edgeai_version)" ]; then
    # the lab image ships without the package and it is wiped at the end of every booking
    echo "HATA: $PKG kurulu değil (laboratuvar imajında yok, her randevu sonunda silinir)."
    echo "Önce: sudo bash scripts/remote_session.sh --setup   (gerekirse sudo systemctl reboot, sonra --setup tekrar)"
    exit 1
fi
mkdir -p "$OUT"
check | tee "$OUT/on_kontrol.txt"; CHK=${PIPESTATUS[0]}
[ "$CHK" -eq 0 ] || echo "UYARI: ön kontrolde eksik var; ölçümler yine denenecek ve durumları kaydedilecek"
if [ "$MODE" = full ]; then
    echo "== kart günü ölçümleri $(el)"
    rm -f "$OUT/selftest.json"  # never reuse an earlier run's measurement (possibly another board)
    TINY_AERO_BOARD_OUT="$OUT" bash "$HERE/scripts/board_day.sh" $([ "$DRY" -eq 1 ] && echo --skip-harness)
fi
apply_stimulus_rule record
rehearse | tee "$OUT/rehearsal.txt"; RH=${PIPESTATUS[0]}
case "$RH" in
    0) MSG="tamam ($KIND: her kare dalgada cihaz anomalisi, kapanınca bitti, dinlenmede yanlış bölüm yok)" ;;
    3) MSG="BAŞARISIZ ölçüt ($KIND): ayrıntı rehearsal_ozet.json" ;;
    4) MSG="BAŞARISIZ: canlı izleme hata verdi ya da kayıt yok (rehearsal_live.txt)" ;;
    *) MSG="BAŞARISIZ (kod $RH): rehearsal.txt" ;;
esac
echo "prova: $MSG" | tee -a "$OUT/OZET.md"
pack
echo "toplam süre $(el)"
