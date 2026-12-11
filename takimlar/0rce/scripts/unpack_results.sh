#!/usr/bin/env bash
# Web terminalinden kopyalanan base64 sonuç paketini açar (scripts/remote_session.sh --base64).
#   bash scripts/unpack_results.sh yapistirilan.txt      # takimlar/0rce/benchmarks/ altına açar
# SHA256 başlıktaki değerle eşleşmezse (kopyalama hatası) hiçbir şey açılmaz.
set -euo pipefail
IN="${1:?yapıştırılan metin dosyası}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
HDR="$(grep -m1 'TINY-AERO-BASE64-BEGIN' "$IN")" || { echo "HATA: BEGIN satırı yok" >&2; exit 1; }
NAME="$(echo "$HDR" | awk '{print $3}')"
WANT="$(echo "$HDR" | sed -n 's/.*sha256=\([0-9a-f]\{64\}\).*/\1/p')"
case "$NAME" in tiny-aero-o1-*.tar.gz) ;; *) echo "HATA: beklenmeyen dosya adı: $NAME" >&2; exit 1 ;; esac
sed -n '/TINY-AERO-BASE64-BEGIN/,/TINY-AERO-BASE64-END/p' "$IN" | sed '1d;$d' | tr -d '\r ' > "$TMP/b64"
base64 -d < "$TMP/b64" > "$TMP/$NAME" 2>/dev/null || base64 -D < "$TMP/b64" > "$TMP/$NAME"
if command -v sha256sum >/dev/null; then GOT="$(sha256sum "$TMP/$NAME" | cut -d' ' -f1)"; else GOT="$(shasum -a 256 "$TMP/$NAME" | cut -d' ' -f1)"; fi
[ "$GOT" = "$WANT" ] || { echo "HATA: sha256 uyuşmuyor ($GOT != $WANT); kopyalamayı tekrarlayın" >&2; exit 1; }
# only plain relative paths under o1_*/ are accepted (no absolute paths, no ..)
if tar tzf "$TMP/$NAME" | grep -Ev '^o1_[0-9]{4}-[0-9]{2}-[0-9]{2}/' | grep -q .; then
    echo "HATA: paket beklenmeyen yollar içeriyor" >&2; exit 1
fi
if tar tzf "$TMP/$NAME" | grep -q '\.\./'; then echo "HATA: paket '..' içeriyor" >&2; exit 1; fi
tar xzf "$TMP/$NAME" -C "$HERE/benchmarks/"
echo "açıldı: $HERE/benchmarks/$(tar tzf "$TMP/$NAME" | head -1 | cut -d/ -f1)  (sha256 $GOT)"
