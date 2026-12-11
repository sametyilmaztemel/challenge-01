#!/usr/bin/env bash
# Uzaktan erişim kartında canlı demo (ADR-0013). Kart masada hareketsiz; kimse dokunamaz.
#
#   sudo bash scripts/demo_remote.sh                 # öz-test uyarımıyla (varsayılan)
#   sudo bash scripts/demo_remote.sh inject-vibration   # yazılım enjeksiyonuyla (yedek)
#
# Akış: kimlik ve hızlandırıcı kontrolü → kartın dinlenme normalini 30 s öğrenme → canlı izleme + pano.
# Uyarımı ikinci bir SSH terminalinden, kamerada görünecek biçimde açıp kapatın:
#   bash scripts/stimulus.sh square 8   ...   bash scripts/stimulus.sh off
# Pano: bilgisayarda  ssh -L 8765:127.0.0.1:8765 <kullanici>@<kart>  ve tarayıcıda http://127.0.0.1:8765
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"
KIND="${1:-selftest}"
case "$KIND" in selftest|selftest-accel|selftest-gyro|inject-vibration|inject-impact) ;;
  *) echo "HATA: uyarım türü selftest|selftest-accel|selftest-gyro|inject-vibration|inject-impact olmalı"; exit 2 ;;
esac
LEARN_S="${TINY_AERO_LEARN_S:-30}"
LOG="${TINY_AERO_DEMO_LOG:-/tmp/tiny-aero-canli.jsonl}"
BASELINE="${TINY_AERO_BASELINE:-$HERE/device_baseline.json}"
PORT="${TINY_AERO_DASH_PORT:-8765}"
CTL="${TINY_AERO_STIMULUS_CONTROL:-/tmp/tiny-aero-uyarim}"
MODEL_ARG=()
[ -n "${TINY_AERO_MODEL_DIR:-}" ] && MODEL_ARG=(--model-dir "$TINY_AERO_MODEL_DIR")
if [ -f /opt/t3-edgeai-env ]; then set +u; source /opt/t3-edgeai-env; set -u; fi
export PYTHONPATH="$HERE/src${PYTHONPATH:+:$PYTHONPATH}"

echo "== kimlik (videoda görünmeli)"
echo "kart modeli : $( (tr -d '\0' < /proc/device-tree/model) 2>/dev/null || echo bilinmiyor)"
echo "makine      : $(hostname -s)  $(uname -srm)"
echo "zaman       : $(date '+%Y-%m-%d %H:%M:%S %Z')"
BE=tidl
if [ "${TINY_AERO_DRY_RUN:-}" = "1" ]; then  # rehearsal of this script without a board (simulated IMU, CPU)
    BE=cpu
    echo "######## KURU ÇALIŞTIRMA: simüle IMU, CPU. Bu bir demo DEĞİLDİR. ########"
else
[ -e /dev/spidev0.3 ] || { echo "HATA: /dev/spidev0.3 yok (kart üstü IMU)."; exit 1; }
echo "sensör      : /dev/spidev0.3 (kart üstü ICM-20948)"
python3 - <<'PYEOF' || { echo "HATA: TIDLExecutionProvider yok"; exit 2; }
import onnxruntime as ort, sys
p = ort.get_available_providers(); print("providers   :", p)
sys.exit(0 if "TIDLExecutionProvider" in p else 2)
PYEOF
fi
echo "uyarım türü : $KIND ($( [ "${KIND#selftest}" != "$KIND" ] && echo 'sensör öz-testi: gerçek ölçüm elemanı, kart hareket etmez' || echo 'yazılım enjeksiyonu: fiziksel olay değil'))"

# stale files from another user would block root's writes in sticky /tmp (fs.protected_regular)
rm -f "$CTL" "$LOG" /tmp/tiny-aero-pano.log
echo "== kartın dinlenme normali öğreniliyor (${LEARN_S} s; uyarım yok)"
python3 -m tiny_aero learn ${MODEL_ARG[@]+"${MODEL_ARG[@]}"} --backend "$BE" --seconds "$LEARN_S" \
    --ignore-idle-gate --out "$BASELINE" --note "remote board at rest"

: > "$LOG"
python3 -m tiny_aero.dashboard --log "$LOG" --port "$PORT" > /tmp/tiny-aero-pano.log 2>&1 &
DASH=$!
trap '[ -w "$CTL" ] && printf "off\n" > "$CTL"; kill $DASH 2>/dev/null || true' EXIT INT TERM
echo "== pano: http://127.0.0.1:$PORT/?view=demo (video için tek ekran; SSH tüneliyle)"
echo "== canlı izleme (Ctrl+C ile durdurun). Uyarım: bash scripts/stimulus.sh square 8 | pulse 50 | off"
python3 -m tiny_aero live ${MODEL_ARG[@]+"${MODEL_ARG[@]}"} --backend "$BE" --log "$LOG" \
    --baseline "$BASELINE" --stimulus "$KIND" --stimulus-control "$CTL" --seconds "${TINY_AERO_LIVE_S:-0}"
