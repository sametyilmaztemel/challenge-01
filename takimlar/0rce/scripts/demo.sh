#!/usr/bin/env bash
# Canlı demo başlatıcı (gerçek O1 üzerinde, kart üstü ICM-20948 ile).
#
#   sudo bash scripts/demo.sh            # TIDL ile canlı izleme + yerel pano (127.0.0.1:8765)
#   sudo bash scripts/demo.sh --check    # yalnızca ortam kontrolü
#
# Pano yalnızca kartın kendi loopback adresinde dinler. Bilgisayardan izlemek için ayrı bir terminalde:
#   ssh -L 8765:127.0.0.1:8765 <kullanici>@<kart-adresi>     ve tarayıcıda http://127.0.0.1:8765
# Kayıtlı veri asla canlı veri gibi gösterilmez: kaynak etiketi her zaman "icm20948-spi" olmalıdır.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"
LOG="${TINY_AERO_DEMO_LOG:-/tmp/tiny-aero-canli.jsonl}"
PORT="${TINY_AERO_DASH_PORT:-8765}"

if [ -f /opt/t3-edgeai-env ]; then
    set +u  # the vendor env file may expand unset variables (e.g. LD_LIBRARY_PATH under sudo)
    # shellcheck disable=SC1091
    source /opt/t3-edgeai-env
    set -u
fi
export PYTHONPATH="$HERE/src${PYTHONPATH:+:$PYTHONPATH}"

echo "== ortam"
python3 -m tiny_aero info
[ "$(id -u)" -eq 0 ] || echo "UYARI: root değil; TIDL hızlandırıcısı root ister (sudo ile çalıştırın)."
[ -e /dev/spidev0.3 ] || { echo "HATA: /dev/spidev0.3 yok (kart üstü IMU)."; exit 1; }
if python3 - <<'EOF'
import onnxruntime as ort, sys
p = ort.get_available_providers()
print("providers:", p)
sys.exit(0 if "TIDLExecutionProvider" in p else 2)
EOF
then :; else echo "HATA: TIDLExecutionProvider yok (Edge AI paketi / overlay / root kontrol edin)"; exit 2; fi
[ "${1:-}" = "--check" ] && { echo "kontrol tamam"; exit 0; }

: > "$LOG"
python3 -m tiny_aero.dashboard --log "$LOG" --port "$PORT" > /tmp/tiny-aero-pano.log 2>&1 &
DASH=$!
trap 'kill $DASH 2>/dev/null || true' EXIT INT TERM
echo "== pano: http://127.0.0.1:$PORT (kartta; bilgisayardan SSH tüneliyle)"
echo "== canlı izleme başlıyor (Ctrl+C ile durdurun)"
python3 -m tiny_aero live --backend tidl --log "$LOG"
