#!/usr/bin/env bash
# Uzaktaki kartta uyarımı aç/kapat (ADR-0013). Canlı izleme --stimulus ile başlatılmış olmalıdır
# (scripts/demo_remote.sh). İkinci bir terminalden, root olmadan da çalışır.
#   bash scripts/stimulus.sh on            # sürekli açık (120 s sonra kendiliğinden kapanır)
#   bash scripts/stimulus.sh square 8      # 8 Hz kare dalga (0,1-20 Hz)
#   bash scripts/stimulus.sh pulse 50      # 50 ms tek darbe (5-2000 ms), sonra kendiliğinden kapalı
#   bash scripts/stimulus.sh off
# Uyarım ya sensör öz-testidir (gerçek ölçüm elemanı, kart hareket etmez) ya da yazılım enjeksiyonudur;
# hangisi olduğu canlı izlemenin --stimulus seçeneğiyle belirlenir ve panoda büyük bir bantla gösterilir.
set -euo pipefail
CTL="${TINY_AERO_STIMULUS_CONTROL:-/tmp/tiny-aero-uyarim}"
num='^[0-9]+([.][0-9]+)?$'
in_range() { awk -v v="$1" -v lo="$2" -v hi="$3" 'BEGIN { exit !(v >= lo && v <= hi) }'; }
case "${1:-}" in
  on|off) CMD="$1" ;;
  square) F="${2:-}"; [[ "$F" =~ $num ]] && in_range "$F" 0.1 20 || { echo "HATA: square 0.1-20 Hz ister" >&2; exit 2; }
          CMD="square $F" ;;
  pulse)  M="${2:-}"; [[ "$M" =~ $num ]] && in_range "$M" 5 2000 || { echo "HATA: pulse 5-2000 ms ister" >&2; exit 2; }
          CMD="pulse $M" ;;
  *) sed -n 2,9p "$0"; exit 2 ;;
esac
[ -w "$CTL" ] || { echo "HATA: $CTL yazılamıyor; canlı izleme --stimulus ile çalışıyor mu?" >&2; exit 1; }
# In-place write (no rename: the file belongs to the root monitor, /tmp is sticky). The '# nonce' makes a
# repeated command (second pulse, 'on' after the auto-off) a new command; the reader ignores it.
printf '%s # %s\n' "$CMD" "$(date +%s%N)" > "$CTL"
echo "uyarım: $CMD  ($(date +%H:%M:%S))"
