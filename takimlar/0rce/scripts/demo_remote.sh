#!/usr/bin/env bash
# Uzaktan erişim kartında canlı demo (ADR-0013). Kart masada hareketsiz; kimse dokunamaz.
#
# Önerilen iki adımlı akış (tek operatör, tek terminal, docs/DEMO_GUIDE.md §0.1):
#   sudo bash scripts/demo_remote.sh --prepare          # KAMERA DIŞI: ortam, TIDL, sensör, öz-test kuralı,
#                                                       # 30 s dinlenme normali, pano arka planda; sonunda READY
#   sudo bash scripts/demo_remote.sh --show --auto-stimulus   # KAMERADA: kimlik bloğu + canlı izleme (saniyede
#                                                       # bir satır) + sabit uyarım takvimi; ~50 s sonra kendisi biter
#   sudo bash scripts/demo_remote.sh --stop             # pano ve hazırlık durumunu kapatır
# Yedekler:
#   sudo bash scripts/demo_remote.sh --prepare --cpu    # YALNIZCA TIDL açılmazsa: büyük CPU bandı, pano CPU der
#   sudo bash scripts/demo_remote.sh --prepare --stimulus inject-vibration   # etiketli yazılım enjeksiyonu
#   sudo bash scripts/demo_remote.sh --show             # uyarımı ikinci terminalden elle verin (stimulus.sh)
# Eski tek adımlı kullanım (aynen çalışır): öğrenme + canlı izleme + pano, her pencere bir satır:
#   sudo bash scripts/demo_remote.sh                    # öz-test uyarımıyla (varsayılan)
#   sudo bash scripts/demo_remote.sh inject-vibration   # yazılım enjeksiyonuyla (yedek)
# Diğer seçenekler: --seconds <s> (--show süresi; 0 = Ctrl+C'ye kadar), -h/--help.
# Ortam değişkenleri: TINY_AERO_LEARN_S (30), TINY_AERO_LIVE_S, TINY_AERO_DEMO_LOG, TINY_AERO_BASELINE,
#   TINY_AERO_DASH_PORT (8765), TINY_AERO_STIMULUS_CONTROL (/tmp/tiny-aero-uyarim), TINY_AERO_MODEL_DIR,
#   TINY_AERO_PROBE_S (TIDL denemesi üst süresi, 30), TINY_AERO_AUTO_TIMELINE, TINY_AERO_IMU_DEV,
#   TINY_AERO_SELFTEST_S (1), TINY_AERO_BOARD_OUT, TINY_AERO_DRY_RUN=1 (kart yok: simüle IMU, CPU).
# Elle uyarım (ikinci SSH terminali):  bash scripts/stimulus.sh square 8   ...   bash scripts/stimulus.sh off
# Pano: bilgisayarda  ssh -L 8765:127.0.0.1:8765 <kullanici>@<kart>  ve tarayıcıda http://127.0.0.1:8765/?view=demo
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SELF="$HERE/scripts/$(basename "${BASH_SOURCE[0]}")"
cd "$HERE"
usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$SELF"; }
KINDS='selftest|selftest-accel|selftest-gyro|inject-vibration|inject-impact'
is_kind() { case "$1" in selftest|selftest-accel|selftest-gyro|inject-vibration|inject-impact) return 0 ;; esac; return 1; }
kind_error() { echo "HATA: uyarım türü $KINDS olmalı"; exit 2; }

MODE=legacy
KIND=""
CPU=0
AUTO=0
SHOW_S=""
while [ $# -gt 0 ]; do
    case "$1" in
        --prepare) MODE=prepare ;;
        --show) MODE=show ;;
        --stop) MODE=stop ;;
        --cpu) CPU=1 ;;
        --auto-stimulus) AUTO=1 ;;
        --seconds) shift; SHOW_S="${1:-}"
                   [[ "$SHOW_S" =~ ^[0-9]+([.][0-9]+)?$ ]] || { echo "HATA: --seconds bir sayı ister"; exit 2; } ;;
        --stimulus) shift; KIND="${1:-}"; is_kind "$KIND" || kind_error ;;
        -h|--help) usage; exit 0 ;;
        -*) usage; exit 2 ;;
        *) is_kind "$1" || kind_error; KIND="$1" ;;  # old positional form: demo_remote.sh inject-vibration
    esac
    shift
done

LEARN_S="${TINY_AERO_LEARN_S:-30}"
PORT="${TINY_AERO_DASH_PORT:-8765}"
CTL="${TINY_AERO_STIMULUS_CONTROL:-/tmp/tiny-aero-uyarim}"
PROBE_S="${TINY_AERO_PROBE_S:-30}"
IMU_DEV="${TINY_AERO_IMU_DEV:-/dev/spidev0.3}"
DEV_ARG=()
[ -n "${TINY_AERO_IMU_DEV:-}" ] && DEV_ARG=(--device "$TINY_AERO_IMU_DEV")
STATE="$HERE/.demo_remote_state"  # git-ignored; written by --prepare, read by --show/--stop
BOOT_ID_FILE="${TINY_AERO_BOOT_ID_FILE:-/proc/sys/kernel/random/boot_id}"
THERMAL_DIR="${TINY_AERO_THERMAL_DIR:-/sys/class/thermal}"
# fixed take timeline: "<seconds> <command>" phases; the command is sent at the start of its phase
TIMELINE="${TINY_AERO_AUTO_TIMELINE:-10 off,10 square 8,10 off,8 square 3,12 off}"
PKG=t3-gem-o1-edgeai
DRY=0
[ "${TINY_AERO_DRY_RUN:-}" = "1" ] && DRY=1
PREFIX=o1; [ "$DRY" -eq 1 ] && PREFIX=dryrun
TAKES="${TINY_AERO_BOARD_OUT:-$HERE/benchmarks/${PREFIX}_$(date +%Y-%m-%d)}/demo_cekim"
MODEL_ARG=()
[ -n "${TINY_AERO_MODEL_DIR:-}" ] && MODEL_ARG=(--model-dir "$TINY_AERO_MODEL_DIR")
if [ -f /opt/t3-edgeai-env ]; then set +u; source /opt/t3-edgeai-env >/dev/null 2>&1; set -u; fi
export PYTHONPATH="$HERE/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

with_timeout() {  # with_timeout <seconds> <cmd...>: GNU timeout when present (never hang on a stuck probe)
    local s="$1"; shift
    if command -v timeout >/dev/null 2>&1; then timeout "$s" "$@"; else "$@"; fi
}
edgeai_version() {
    local st; st="$(dpkg-query -W -f='${db:Status-Status} ${Version}' "$PKG" 2>/dev/null || true)"
    case "$st" in "installed "*) echo "${st#installed }" ;; *) echo "YOK" ;; esac
}
soc_temp() {  # hottest readable thermal zone, "48.2 °C (zone-type)"; empty if none
    awk 'FNR == 1 { t = $1 / 1000; z = FILENAME; sub(/\/temp$/, "/type", z); if (t > best || n++ == 0) { best = t; bz = z } }
         END { if (n) { if ((getline ty < bz) <= 0) ty = "?"; printf "%.1f °C (%s)", best, ty } }' \
        "$THERMAL_DIR"/thermal_zone*/temp 2>/dev/null || true
}
boot_id() { cat "$BOOT_ID_FILE" 2>/dev/null || true; }
dry_banner() { echo "######## KURU ÇALIŞTIRMA: simüle IMU, CPU. Bu bir demo DEĞİLDİR. ########"; }
cpu_banner() {
    echo "##################################################################"
    echo "##                                                              ##"
    echo "##          TIDL BU OTURUMDA YOK - CPU ARKA UCU                 ##"
    echo "##   çıkarım ARM CPU'da; C7x hızlandırıcı KULLANILMIYOR         ##"
    echo "##   (pano ve her satır 'CPU' yazar; bu bir hızlandırıcı demosu değildir) ##"
    echo "##                                                              ##"
    echo "##################################################################"
}
stimulus_label() {
    case "$1" in
        selftest*) echo "UYARIM: ICM-20948 öz-testi = simüle arıza uyarımı (fiziksel titreşim değil; kart uzakta ve hareketsiz)" ;;
        *) echo "UYARIM: yazılım enjeksiyonu = gerçek örneklere eklenen sentetik sinyal (fiziksel olay değil)" ;;
    esac
}

identity() {  # printed once, on camera (--show and the old single-step form)
    echo "== kimlik (videoda görünmeli)"
    echo "kart modeli : $( (tr -d '\0' < /proc/device-tree/model) 2>/dev/null || echo bilinmiyor)"
    echo "makine      : $(hostname -s 2>/dev/null || hostname)"
    echo "kernel      : $(uname -srm)"
    echo "edgeai      : $PKG $(edgeai_version)"
    echo "onnxruntime : $(with_timeout 20 python3 -c 'import onnxruntime as o; print(o.__version__, o.get_available_providers())' 2>/dev/null || echo 'yüklenemedi')"
    echo "zaman       : $(date '+%Y-%m-%d %H:%M:%S %Z')"
    echo "açık kalma  : $( (uptime -p) 2>/dev/null || uptime)"
    local t; t="$(soc_temp)"; echo "SoC sıcaklık: ${t:-okunamadı}"
    if [ "$DRY" -eq 1 ]; then echo "sensör      : SİMÜLE (kuru çalıştırma)"
    else echo "sensör      : $IMU_DEV (kart üstü ICM-20948)"; fi
}

need_root() {
    [ "$DRY" -eq 1 ] && return 0
    [ "$(id -u)" -eq 0 ] || { echo "HATA: TIDL root ister: sudo bash scripts/demo_remote.sh $1"; exit 1; }
}
fix_owner() {  # take files written under sudo belong to the operator (tar/move/delete without sudo)
    [ "$(id -u)" -eq 0 ] && [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != root ] || return 0
    [ -d "$TAKES" ] || return 0
    chown -R "$SUDO_USER" "$TAKES" 2>/dev/null || true
    local parent; parent="$(dirname "$TAKES")"
    [ -n "$(find "$parent" -maxdepth 0 -user root 2>/dev/null)" ] && { chown "$SUDO_USER" "$parent" 2>/dev/null || true; }
    return 0
}
check_sensor() {
    [ "$DRY" -eq 1 ] && return 0
    [ -e "$IMU_DEV" ] || { echo "HATA: $IMU_DEV yok (kart üstü IMU)."; exit 1; }
    echo "sensör      : $IMU_DEV var"
}

# Child-process TIDL check with the runtime's own loader: model/ + artifacts + one all-zero window.
PROBE_PY='import sys
import numpy as np
from tiny_aero.inference import OnnxModel, default_model_dir
from pathlib import Path
d = Path(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] else default_model_dir()
m = OnnxModel(d, backend="tidl", probe_timeout_s=float(sys.argv[1]))
z = m.logits(np.zeros(m.manifest.input_shape, np.float32))
assert np.isfinite(z).all(), "non-finite logits"
print("TIDL_PROBE_OK", m.info.active, m.info.session_providers)'
probe_tidl() {  # 0 if the model opens on TIDL and runs one window, within PROBE_S (+15 s hard limit)
    local log rc
    log="$(mktemp "${TMPDIR:-/tmp}/tiny-aero-probe.XXXXXX")"
    echo "== TIDL denemesi (en fazla ~$((PROBE_S + 15)) s)"
    rc=0
    with_timeout "$((PROBE_S + 15))" python3 -c "$PROBE_PY" "$PROBE_S" "${TINY_AERO_MODEL_DIR:-}" > "$log" 2>&1 || rc=$?
    if [ "$rc" -eq 0 ] && grep -q TIDL_PROBE_OK "$log"; then
        grep TIDL_PROBE_OK "$log" | sed 's/^TIDL_PROBE_OK/tidl        : açıldı, arka uç/'
        rm -f "$log"; return 0
    fi
    [ "$rc" -eq 124 ] && echo "TIDL denemesi $((PROBE_S + 15)) s içinde bitmedi (zaman aşımı)"
    echo "TIDL denemesi başarısız (kod $rc); son satırlar:"
    tail -4 "$log" | sed 's/^/  | /'
    rm -f "$log"; return 1
}

dashboard_up() {  # dashboard_up <pid> <dash.log>: OUR process is alive and has bound the port (it logs that)
    [ -n "$1" ] && kill -0 "$1" 2>/dev/null || return 1
    grep -q "tiny-aero dashboard on" "$2" 2>/dev/null
}
start_dashboard() {  # start_dashboard <log> <dash.log>: detached, as the invoking user where possible; sets DASH
    local log="$1" dlog="$2" i
    local cmd=(python3 -m tiny_aero.dashboard --log "$log" --port "$PORT")
    local detach=(); command -v setsid >/dev/null 2>&1 && detach=(setsid)
    DASH=""; DASH_USER=root
    if [ "$(id -u)" -eq 0 ] && [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != root ]; then
        local as=()
        if command -v runuser >/dev/null 2>&1; then as=(runuser -u "$SUDO_USER" --); else as=(sudo -n -u "$SUDO_USER"); fi
        nohup ${detach[@]+"${detach[@]}"} "${as[@]}" env PYTHONPATH="$HERE/src" PYTHONUNBUFFERED=1 "${cmd[@]}" < /dev/null > "$dlog" 2>&1 &
        DASH=$!; DASH_USER="$SUDO_USER"
        for i in $(seq 1 30); do dashboard_up "$DASH" "$dlog" && break; sleep 0.2; done
        if ! dashboard_up "$DASH" "$dlog"; then
            kill "$DASH" 2>/dev/null || true
            echo "UYARI: pano $SUDO_USER olarak açılamadı ($(tail -1 "$dlog" 2>/dev/null)); root olarak deneniyor"
            DASH=""
        fi
    else
        DASH_USER="$(id -un)"
    fi
    if [ -z "$DASH" ]; then
        nohup ${detach[@]+"${detach[@]}"} "${cmd[@]}" < /dev/null > "$dlog" 2>&1 &
        DASH=$!
        [ "$(id -u)" -eq 0 ] && DASH_USER=root
        for i in $(seq 1 30); do dashboard_up "$DASH" "$dlog" && break; sleep 0.2; done
    fi
    if dashboard_up "$DASH" "$dlog"; then
        echo "pano        : http://127.0.0.1:$PORT/?view=demo ($([ "$DASH_USER" = root ] && echo "root olarak" || echo "oturum kullanıcısı olarak"); SSH tüneliyle)"
        return 0
    fi
    echo "UYARI: pano açılmadı (port $PORT dolu olabilir): $(tail -1 "$dlog" 2>/dev/null)"
    return 1
}

learn_baseline() {  # learn_baseline <backend> <out>
    echo "== kartın dinlenme normali öğreniliyor (${LEARN_S} s; uyarım yok)"
    python3 -m tiny_aero learn ${MODEL_ARG[@]+"${MODEL_ARG[@]}"} ${DEV_ARG[@]+"${DEV_ARG[@]}"} --backend "$1" --seconds "$LEARN_S" \
        --ignore-idle-gate --out "$2" --note "remote board at rest"
}

timeline_valid() {
    local ph dur cmd re_cmd='^(on|off|square [0-9]+([.][0-9]+)?|pulse [0-9]+([.][0-9]+)?)$' re_num='^[0-9]+([.][0-9]+)?$'
    IFS=',' read -ra PHASES <<< "$TIMELINE"
    [ "${#PHASES[@]}" -gt 0 ] || return 1
    for ph in "${PHASES[@]}"; do
        ph="$(echo "$ph" | sed 's/^ *//; s/ *$//')"; dur="${ph%% *}"; cmd="${ph#* }"
        [[ "$dur" =~ $re_num ]] || return 1
        [[ "$cmd" =~ $re_cmd ]] || return 1
    done
}
timeline_total() { echo "$TIMELINE" | tr ',' '\n' | awk '{ s += $1 } END { printf "%g", s }'; }
stim_what() {
    if [ "$1" = off ]; then echo "kapalı"; return 0; fi
    case "$KIND" in
        selftest*) echo "öz-test, simüle" ;;
        *) echo "yazılım enjeksiyonu" ;;
    esac
}
auto_stimulus() {  # runs in the background during --show: waits for live data, then plays TIMELINE
    local i ph dur cmd t0 now
    # opening the model on TIDL (in-process probe child) can take minutes on the board: wait as long as the
    # live process runs, not a fixed time
    while :; do
        [ -w "$CTL" ] && grep -q '"kind": *"window"' "$LOG" 2>/dev/null && break
        [ -n "${LIVE:-}" ] && ! kill -0 "$LIVE" 2>/dev/null && break
        sleep 0.1
    done
    kill -0 "$LIVE" 2>/dev/null || { echo "canlı izleme bitti; otomatik uyarım yok"; return 1; }
    [ -w "$CTL" ] || { echo "HATA: uyarım kontrol dosyası oluşmadı; otomatik uyarım yok"; return 1; }
    t0=$(date +%s)
    IFS=',' read -ra PHASES <<< "$TIMELINE"
    for ph in "${PHASES[@]}"; do
        ph="$(echo "$ph" | sed 's/^ *//; s/ *$//')"; dur="${ph%% *}"; cmd="${ph#* }"
        # shellcheck disable=SC2086
        bash "$HERE/scripts/stimulus.sh" $cmd > /dev/null || { echo "HATA: uyarım komutu başarısız: $cmd"; return 1; }
        now=$(( $(date +%s) - t0 ))
        printf '%s  [t+%02d s] UYARIM KOMUTU: %-10s (%s, %s s)\n' "$(date +%H:%M:%S)" "$now" "$cmd" \
            "$(stim_what "$cmd")" "$dur" | tee -a "$TAKE_TXT"
        sleep "$dur"
    done
    bash "$HERE/scripts/stimulus.sh" off > /dev/null 2>&1 || true
    printf '%s  [t+%02d s] uyarım takvimi bitti\n' "$(date +%H:%M:%S)" "$(( $(date +%s) - t0 ))" | tee -a "$TAKE_TXT"
}

LIVE=""; AUTO_PID=""; TAKE=""; TAKE_TXT=/dev/null
stop_take() {
    [ -w "$CTL" ] && printf 'off\n' > "$CTL" 2>/dev/null || true
    [ -n "$AUTO_PID" ] && kill "$AUTO_PID" 2>/dev/null || true
    [ -n "$LIVE" ] && kill -TERM "$LIVE" 2>/dev/null || true
}
run_take() {  # run_take <compact 0|1> <backend> <baseline> <seconds>: live monitoring, optional auto stimulus
    local compact="$1" be="$2" bl="$3" secs="$4" errf
    errf="$(mktemp "${TMPDIR:-/tmp}/tiny-aero-live-err.XXXXXX")"
    rm -f "$CTL"   # stale files from another user would block root's writes in sticky /tmp (fs.protected_regular)
    : > "$LOG"     # truncation: the dashboard tailer starts over
    chmod 644 "$LOG" 2>/dev/null || true
    stimulus_label "$KIND"
    if [ "$AUTO" -eq 1 ]; then echo "== canlı izleme + otomatik uyarım takvimi: $TIMELINE"
    else echo "== canlı izleme (Ctrl+C ile durdurun). Uyarım (ikinci terminal): bash scripts/stimulus.sh square 8 | pulse 50 | off"; fi
    local live=(python3 -m tiny_aero live ${MODEL_ARG[@]+"${MODEL_ARG[@]}"} ${DEV_ARG[@]+"${DEV_ARG[@]}"}
                --backend "$be" --log "$LOG" --baseline "$bl" --stimulus "$KIND" --stimulus-control "$CTL"
                --seconds "$secs")
    if [ "$compact" -eq 1 ]; then
        "${live[@]}" --quiet 2> "$errf" &   # stderr is echoed by the ticker (start-up lines and errors)
    else
        "${live[@]}" &                       # old single-step form: every window line on the terminal
    fi
    LIVE=$!
    trap 'stop_take' INT TERM
    if [ "$compact" -eq 1 ]; then
        mkdir -p "$TAKES"; TAKE="$TAKES/take_$(date +%H%M%S)"; TAKE_TXT="$TAKE.txt"; : > "$TAKE_TXT"
    fi
    [ "$AUTO" -eq 1 ] && { auto_stimulus & AUTO_PID=$!; }
    local rc=0
    if [ "$compact" -eq 1 ]; then
        # the take file gets only the ticker and stimulus lines (no host name, no identity block)
        # Ctrl+C reaches the whole group: live stops itself and writes its summary, the ticker and the tee
        # (both ignore SIGINT) drain the log and end with it
        python3 "$HERE/scripts/live_ticker.py" "$LOG" --pid "$LIVE" --every 1 --stderr "$errf" \
            | (trap '' INT; exec tee -a "$TAKE_TXT") || true
    fi
    wait "$LIVE" || rc=$?
    while kill -0 "$LIVE" 2>/dev/null; do  # wait was interrupted by Ctrl+C: collect the real exit status
        rc=0; wait "$LIVE" || rc=$?
    done
    [ -n "$AUTO_PID" ] && { kill "$AUTO_PID" 2>/dev/null || true; wait "$AUTO_PID" 2>/dev/null || true; }
    [ -w "$CTL" ] && printf 'off\n' > "$CTL" 2>/dev/null || true
    trap - INT TERM
    LIVE=""; AUTO_PID=""
    if [ "$rc" -ne 0 ] && [ "$rc" -ne 130 ] && [ "$rc" -ne 143 ]; then
        echo "HATA: canlı izleme kodu $rc"; [ -s "$errf" ] && tail -5 "$errf" | sed 's/^/  | /'
    fi
    rm -f "$errf"
    if [ "$compact" -eq 1 ] && [ -s "$LOG" ]; then
        gzip -c "$LOG" > "$TAKE.jsonl.gz"
        echo "çekim kaydı : ${TAKE#"$HERE"/}.jsonl.gz ve .txt (takım klasörüne göre; kimlik bloğu kaydedilmez)"
    fi
    [ "$compact" -eq 1 ] && fix_owner
    return "$rc"
}

write_state() {
    {
        echo "BE=$BE"; echo "KIND=$KIND"; echo "BASELINE=$BASELINE"; echo "LOG=$LOG"; echo "DIR=$DIR"
        echo "PORT=$PORT"; echo "DASH_PID=${DASH:-}"; echo "BOOT=$(boot_id)"; echo "DRY=$DRY"
        echo "LEARN_S=$LEARN_S"; echo "CPU=$CPU"; echo "PREPARED_AT=$(date +%s)"
    } > "$STATE"
}
read_state() {  # key=value parser (never sourced)
    [ -f "$STATE" ] || return 1
    local k v
    while IFS='=' read -r k v; do
        case "$k" in
            BE) S_BE="$v" ;; KIND) S_KIND="$v" ;; BASELINE) S_BASELINE="$v" ;; LOG) S_LOG="$v" ;; DIR) S_DIR="$v" ;;
            PORT) S_PORT="$v" ;; DASH_PID) S_DASH="$v" ;; BOOT) S_BOOT="$v" ;; DRY) S_DRY="$v" ;;
            LEARN_S) LEARN_S="$v" ;; CPU) if [ "$v" = 1 ]; then CPU=1; fi ;;
        esac
    done < "$STATE"
    return 0
}

# ------------------------------------------------------------------------------------------------ modes
do_stop() {
    S_DASH=""; S_DIR=""
    read_state || { echo "hazırlık durumu yok (zaten kapalı)"; [ -w "$CTL" ] && printf 'off\n' > "$CTL"; return 0; }
    if [ -n "$S_DASH" ] && ps -o args= -p "$S_DASH" 2>/dev/null | grep -q 'tiny_aero[.]dashboard'; then
        if kill "$S_DASH" 2>/dev/null; then
            echo "pano kapatıldı (pid $S_DASH)"
        else
            # keep the state file: without it the dashboard would be orphaned on port $PORT
            echo "HATA: pano (pid $S_DASH) kapatılamadı; hazırlık durumu korundu. Tekrar: sudo bash scripts/demo_remote.sh --stop"
            return 1
        fi
    fi
    [ -w "$CTL" ] && printf 'off\n' > "$CTL" 2>/dev/null || true
    # --stop without sudo after a root --prepare: the temp folder is root's; still finish the stop
    case "$S_DIR" in "${TMPDIR:-/tmp}"/tiny-aero-demo.*)
        rm -rf "$S_DIR" 2>/dev/null || echo "UYARI: geçici klasör silinemedi ($S_DIR; sudo ile oluşturulmuş). /tmp yeniden başlatmada temizlenir." ;;
    esac
    rm -f "$STATE"
    echo "durduruldu: hazırlık durumu silindi"
}

do_prepare() {
    need_root --prepare
    local t0; t0=$(date +%s)
    [ -f "$STATE" ] && { echo "önceki hazırlık kapatılıyor"; do_stop > /dev/null || true; }
    echo "== hazırlık (KAMERA DIŞI)"
    echo "kernel      : $(uname -srm)   edgeai: $PKG $(edgeai_version)"
    BE=tidl
    if [ "$DRY" -eq 1 ]; then BE=cpu; dry_banner; [ "$CPU" -eq 1 ] && cpu_banner
    else
        check_sensor
        if [ "$CPU" -eq 1 ]; then
            if probe_tidl; then
                echo "HATA: TIDL bu oturumda çalışıyor; CPU yedeği yalnızca TIDL açılmadığında kullanılır."
                echo "      sudo bash scripts/demo_remote.sh --prepare   (--cpu olmadan)"
                exit 2
            fi
            BE=cpu; cpu_banner
        elif ! probe_tidl; then
            echo
            echo "HATA: TIDL açılmadı. Sırayla:"
            echo "  1) sudo bash scripts/remote_session.sh --setup   (kod 10 ise: sudo systemctl reboot, sonra --setup tekrar)"
            echo "  2) yine açılmazsa yedek: sudo bash scripts/demo_remote.sh --prepare --cpu"
            exit 2
        fi
    fi
    DIR="$(mktemp -d "${TMPDIR:-/tmp}/tiny-aero-demo.XXXXXX")"
    chmod 755 "$DIR"   # the dashboard runs as the invoking user and reads the log here
    LOG="${TINY_AERO_DEMO_LOG:-$DIR/canli.jsonl}"
    BASELINE="${TINY_AERO_BASELINE:-$HERE/device_baseline.json}"
    mkdir -p "$TAKES"
    # pre-registered self-test go/no-go rule (ADR-0013, amendment 2026-12-12)
    local req="${KIND:-selftest}" st="$TAKES/selftest_$(date +%H%M%S).json"
    if [ "${req#inject}" = "$req" ]; then
        echo "== öz-test tepkisi ölçülüyor (kural: tepki/gürültü >= 5)"
        if ! with_timeout 60 python3 -m tiny_aero selftest ${DEV_ARG[@]+"${DEV_ARG[@]}"} --seconds "${TINY_AERO_SELFTEST_S:-1}" --out "$st" > /dev/null 2>"$DIR/selftest.err"; then
            echo "UYARI: öz-test ölçümü başarısız: $(tail -1 "$DIR/selftest.err" 2>/dev/null)"
            rm -f "$st"
        fi
    fi
    KIND="$(python3 "$HERE/scripts/selftest_gate.py" "$st" --requested "$req" 2>"$DIR/gate.txt")" || true
    is_kind "${KIND:-}" || KIND=inject-vibration
    sed 's/^/kural       : /' "$DIR/gate.txt"
    echo "uyarım türü : $KIND"
    learn_baseline "$BE" "$BASELINE" || { echo "HATA: öğrenme başarısız"; exit 1; }
    cp "$BASELINE" "$TAKES/baseline_$(date +%H%M%S).json" 2>/dev/null || true
    : > "$LOG"; chmod 644 "$LOG"
    DASH=""
    start_dashboard "$LOG" "$DIR/pano.log" || true
    write_state
    fix_owner
    echo
    echo "READY backend=$BE stimulus=$KIND baseline=$(basename "$BASELINE") dashboard=$(dashboard_up "$DASH" "$DIR/pano.log" && echo "127.0.0.1:$PORT" || echo YOK) ($(( $(date +%s) - t0 )) s)"
    echo "Sıradaki (kamerada): sudo bash scripts/demo_remote.sh --show --auto-stimulus"
}

do_show() {
    S_BE=""; S_KIND=""; S_BASELINE=""; S_LOG=""; S_DIR=""; S_PORT=""; S_DASH=""; S_BOOT=""; S_DRY=""
    read_state || { echo "HATA: hazırlık yok. Önce (kamera dışı): sudo bash scripts/demo_remote.sh --prepare"; exit 1; }
    local now; now="$(boot_id)"
    if [ -n "$S_BOOT" ] && [ -n "$now" ] && [ "$S_BOOT" != "$now" ]; then
        echo "HATA: hazırlık önceki bir açılışta yapılmış (kart yeniden başladı). Tekrar: sudo bash scripts/demo_remote.sh --prepare"
        exit 1
    fi
    [ "$S_DRY" = "$DRY" ] || { echo "HATA: hazırlık kuru çalıştırma ayarı farklı; --prepare tekrar"; exit 1; }
    [ -f "$S_BASELINE" ] || { echo "HATA: öğrenilmiş taban yok ($S_BASELINE); --prepare tekrar"; exit 1; }
    need_root --show
    if [ "$CPU" -eq 1 ] && [ "$S_BE" = tidl ]; then
        echo "HATA: hazırlık TIDL ile yapıldı; CPU yedeği yalnızca TIDL açılmadığında kullanılır (--cpu olmadan --show)."
        echo "      TIDL gerçekten bozulduysa: sudo bash scripts/demo_remote.sh --prepare --cpu (önce TIDL denenir)"
        exit 2
    fi
    BE="$S_BE"
    [ "$BE" = cpu ] && [ "$DRY" -eq 0 ] && CPU=1
    if [ -n "$KIND" ] && [ "$KIND" != "$S_KIND" ]; then
        echo "UYARI: uyarım türü hazırlıkta $S_KIND olarak belirlendi (öz-test kuralı); $KIND yok sayıldı"
    fi
    KIND="$S_KIND"; LOG="$S_LOG"; PORT="${S_PORT:-$PORT}"; DIR="$S_DIR"; BASELINE="$S_BASELINE"
    [ -d "$DIR" ] || { DIR="$(mktemp -d "${TMPDIR:-/tmp}/tiny-aero-demo.XXXXXX")"; chmod 755 "$DIR"; LOG="$DIR/canli.jsonl"; }
    DASH="$S_DASH"
    if ! dashboard_up "$DASH" "$DIR/pano.log"; then
        echo "pano çalışmıyor; yeniden başlatılıyor"
        : > "$LOG"; chmod 644 "$LOG"
        start_dashboard "$LOG" "$DIR/pano.log" || true
        write_state
    fi
    [ "$DRY" -eq 1 ] || [ -e "$IMU_DEV" ] || { echo "HATA: $IMU_DEV yok (kart üstü IMU)."; exit 1; }
    local secs="${SHOW_S:-${TINY_AERO_LIVE_S:-0}}"
    if [ "$AUTO" -eq 1 ] && [ -z "$SHOW_S" ]; then secs="$(awk -v t="$(timeline_total)" 'BEGIN { printf "%g", t + 2 }')"; fi
    clear 2>/dev/null || true
    identity
    [ "$DRY" -eq 1 ] && dry_banner
    if [ "$BE" = cpu ] && { [ "$DRY" -eq 0 ] || [ "$CPU" -eq 1 ]; }; then cpu_banner
    elif [ "$BE" = tidl ]; then echo "arka uç     : TIDL (C7x hızlandırıcı; TIDLExecutionProvider)"; fi
    echo "izleme      : öğren ve izle (kartın $LEARN_S s dinlenme normali, çekimden önce öğrenildi) + sınıflandırıcı"
    local rc=0
    run_take 1 "$BE" "$BASELINE" "$secs" || rc=$?
    echo "== çekim bitti (pano açık kalır; kapatmak için: sudo bash scripts/demo_remote.sh --stop)"
    return "$rc"
}

do_legacy() {
    need_root ""
    identity
    BE=tidl
    if [ "$DRY" -eq 1 ]; then BE=cpu; dry_banner; [ "$CPU" -eq 1 ] && cpu_banner
    else
        check_sensor
        if [ "$CPU" -eq 1 ]; then
            if probe_tidl; then
                echo "HATA: TIDL bu oturumda çalışıyor; CPU yedeği yalnızca TIDL açılmadığında kullanılır (--cpu olmadan çalıştırın)."
                exit 2
            fi
            BE=cpu; cpu_banner
        elif ! probe_tidl; then
            echo "HATA: TIDLExecutionProvider yok / model TIDL'de açılmadı (yedek: --cpu, docs/DEMO_GUIDE.md §0.4)"; exit 2
        fi
    fi
    KIND="${KIND:-selftest}"
    echo "uyarım türü : $KIND ($( [ "${KIND#selftest}" != "$KIND" ] && echo 'sensör öz-testi: gerçek ölçüm elemanı, kart hareket etmez' || echo 'yazılım enjeksiyonu: fiziksel olay değil'))"
    DIR="$(mktemp -d "${TMPDIR:-/tmp}/tiny-aero-demo.XXXXXX")"; chmod 755 "$DIR"
    LOG="${TINY_AERO_DEMO_LOG:-$DIR/canli.jsonl}"
    BASELINE="${TINY_AERO_BASELINE:-$HERE/device_baseline.json}"
    rm -f "$CTL"
    learn_baseline "$BE" "$BASELINE"
    : > "$LOG"; chmod 644 "$LOG"
    DASH=""
    start_dashboard "$LOG" "$DIR/pano.log" || true
    # wait after kill: reaps the dashboard so bash prints no "Terminated" job line after the summary
    trap '[ -w "$CTL" ] && printf "off\n" > "$CTL"; [ -n "${DASH:-}" ] && { kill "$DASH"; wait "$DASH"; } 2>/dev/null || true; rm -rf "$DIR"' EXIT
    local secs="${SHOW_S:-${TINY_AERO_LIVE_S:-0}}"
    if [ "$AUTO" -eq 1 ] && [ -z "$SHOW_S" ]; then secs="$(awk -v t="$(timeline_total)" 'BEGIN { printf "%g", t + 2 }')"; fi
    run_take 0 "$BE" "$BASELINE" "$secs"
}

if [ "$AUTO" -eq 1 ] && ! timeline_valid; then
    echo "HATA: TINY_AERO_AUTO_TIMELINE biçimi '<s> off|on|square <hz>|pulse <ms>,...' olmalı: $TIMELINE"; exit 2
fi
case "$MODE" in
    prepare) do_prepare ;;
    show) do_show ;;
    stop) do_stop ;;
    legacy) do_legacy ;;
esac
