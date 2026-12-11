#!/usr/bin/env bash
# Uzaktan erişim oturumu (randevulu; /home kalıcı, /home dışı her oturumda silinir) için tek komutluk akış (ADR-0013).
#
#   bash scripts/remote_session.sh --check            # 1 dk: ortam, Edge AI paketi, IMU, root, ağ
#   sudo bash scripts/remote_session.sh               # ~15 dk: board_day.sh + otomatik demo provası + paket
#   sudo bash scripts/remote_session.sh --rehearse    # ~2 dk: yalnızca demo provası + paket
#   sudo bash scripts/remote_session.sh --install-edgeai   # Edge AI paketi yoksa kurar (sonra: sudo reboot)
#   sudo bash scripts/remote_session.sh --rehearse --stimulus inject-vibration   # öz-test zayıfsa yedek uyarım
#   bash scripts/remote_session.sh --dry-run          # KART OLMADAN prova: simüle IMU + CPU; sonuçlar dryrun_<tarih>/
#                                                     # (asla kart sonucu değildir; paket o1_ adını almaz)
# (Ayarlar argümanla verilir: sudo, ortam değişkenlerini varsayılan olarak siler.)
#
# Organizatör kuralları (2026-12-11 e-postası): /home her oturum sonunda yedeklenir ve sonraki randevuda geri gelir
# (en fazla 2 GB); /home dışındaki her şey (kurulan paketler dahil) silinir. Repo /home altında klonlanmalı: sonuçlar
# kalıcıdır. Yine de her oturumun sonuçları tek bir .tar.gz olarak paketlenir ve scp ile alınır.
# Edge AI paketi /home dışında olduğu için her oturumda yeniden kurulması gerekebilir (--install-edgeai). Yalnızca web terminali varsa --base64 ile paket ekrana yazılır ve
# bilgisayarda scripts/unpack_results.sh ile açılır. Hiçbir sonuç uydurulmaz; adımların durumu OZET.md'dedir.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"
MODE=full
B64=0
KIND=selftest
DRY=0
while [ $# -gt 0 ]; do
    case "$1" in
        --check) MODE=check ;;
        --rehearse) MODE=rehearse ;;
        --install-edgeai) MODE=install ;;
        --base64) B64=1 ;;
        --stimulus) shift; KIND="${1:-}" ;;
        --dry-run) DRY=1 ;;
        *) sed -n 2,13p "$0"; exit 2 ;;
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

edgeai_version() { dpkg-query -W -f='${Version}' t3-gem-o1-edgeai 2>/dev/null || true; }

check() {
    local fail=0
    echo "== ön kontrol $(el)"
    echo "kart modeli : $( (tr -d '\0' < /proc/device-tree/model) 2>/dev/null || echo bilinmiyor)"
    echo "kernel      : $(uname -srm)"
    echo "os          : $(grep -E '^PRETTY_NAME=' /etc/os-release 2>/dev/null | cut -d= -f2)"
    echo "python      : $(python3 --version 2>&1)"
    local v; v="$(edgeai_version)"
    if [ -n "$v" ]; then echo "edgeai      : t3-gem-o1-edgeai $v"; else echo "edgeai      : YOK (sudo bash scripts/remote_session.sh --install-edgeai)"; fail=1; fi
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

install_edgeai() {
    [ "$(id -u)" -eq 0 ] || { echo "HATA: sudo ile çalıştırın"; exit 1; }
    if [ -n "$(edgeai_version)" ]; then echo "t3-gem-o1-edgeai zaten kurulu: $(edgeai_version)"; exit 0; fi
    # Forum /t/984: paketin kurulumu (uEnv/overlay'i paket kendisi düzenler) kural ihlali sayılmaz.
    # Elle overlay ya da sistem paketi değişikliği YAPILMAZ.
    apt-get update && apt-get install -y t3-gem-o1-edgeai || exit 1
    echo "Kuruldu. Şimdi: sudo reboot  ->  yeniden bağlanınca repoyu tekrar klonlayıp --check çalıştırın"
    echo "(temiz imaj: yeniden başlatmada paket korunuyor mu, --check gösterecek)"
    exit 0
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
    install) install_edgeai ;;
esac
[ "$(id -u)" -eq 0 ] || [ "$DRY" -eq 1 ] || { echo "HATA: TIDL root ister: sudo bash scripts/remote_session.sh"; exit 1; }
mkdir -p "$OUT"
check | tee "$OUT/on_kontrol.txt"; CHK=${PIPESTATUS[0]}
[ "$CHK" -eq 0 ] || echo "UYARI: ön kontrolde eksik var; ölçümler yine denenecek ve durumları kaydedilecek"
if [ "$MODE" = full ]; then
    echo "== kart günü ölçümleri $(el)"
    TINY_AERO_BOARD_OUT="$OUT" bash "$HERE/scripts/board_day.sh" $([ "$DRY" -eq 1 ] && echo --skip-harness)
fi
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
