#!/usr/bin/env bash
# Install / remove the Tiny-Aero systemd service (ADR-0014). ONLY on a board you own; never on the
# organizers' shared remote-access boards (their rules forbid system changes).
#   sudo bash deploy/install_service.sh install [config.json]   # default: /etc/tiny-aero/config.json
#   sudo bash deploy/install_service.sh uninstall
#   sudo bash deploy/install_service.sh status
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UNIT=/etc/systemd/system/tiny-aero.service
[ "$(id -u)" -eq 0 ] || { echo "HATA: sudo ile çalıştırın"; exit 1; }
case "${1:-}" in
  install)
    command -v systemctl >/dev/null || { echo "HATA: systemd yok"; exit 1; }
    CONF="$(realpath -m "${2:-/etc/tiny-aero/config.json}")"
    # paths go into a systemd unit: refuse characters that systemd or the shell would interpret
    for v in "$HERE" "$CONF"; do
        case "$v" in *[[:space:]%\$\`\"\'#\&\\]*) echo "HATA: yol desteklenmeyen karakter içeriyor: $v"; exit 1 ;; esac
    done
    if [ ! -f "$CONF" ]; then
        install -d -m 755 "$(dirname "$CONF")"
        install -m 644 "$HERE/deploy/config.example.json" "$CONF"
        echo "örnek yapılandırma kopyalandı: $CONF (gözden geçirin)"
    fi
    PYTHONPATH="$HERE/src" python3 -c "import sys; from tiny_aero.service import load_config; load_config(sys.argv[1])" "$CONF" \
        || { echo "HATA: yapılandırma geçersiz: $CONF"; exit 1; }
    sed -e "s#@TEAM_DIR@#$HERE#g" -e "s#@CONFIG@#$CONF#g" "$HERE/deploy/tiny-aero.service" > "$UNIT"
    chmod 644 "$UNIT"
    systemctl daemon-reload
    systemctl enable tiny-aero.service
    systemctl restart tiny-aero.service  # re-install applies new unit/config/code immediately
    systemctl --no-pager status tiny-aero.service | head -12
    ;;
  uninstall)
    systemctl disable --now tiny-aero.service 2>/dev/null || true
    rm -f "$UNIT"
    systemctl daemon-reload
    echo "kaldırıldı (yapılandırma ve kayıtlar yerinde bırakıldı)"
    ;;
  status)
    systemctl --no-pager status tiny-aero.service | head -12 || true
    cat /var/log/tiny-aero/status.json 2>/dev/null || true
    ;;
  *) sed -n 2,7p "$0"; exit 2 ;;
esac
