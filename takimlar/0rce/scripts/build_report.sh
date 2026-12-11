#!/usr/bin/env bash
# Teknik raporu üretir: docs/rapor/parts/*.md -> docs/TEKNIK_RAPOR.md -> (pandoc) HTML -> (Chrome) PDF.
#   bash scripts/build_report.sh
# Figürler önce yeniden üretilir: python -m training.make_report_figures (yalnızca benchmarks/ dosyalarından).
# Gereken: pandoc; PDF için Google Chrome/Chromium (yoksa yalnızca .md ve .html üretilir).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"
PY="${PY:-python3}"
"$PY" -m training.make_report_figures >/dev/null
# Stamp the last commit that changed the report sources (parts + figures script), not HEAD: the generated
# report is committed after its sources, so HEAD at build time would always name an older commit.
SHA="$(git log -1 --format=%h -- docs/rapor/parts training/make_report_figures.py 2>/dev/null || true)"
[ -n "$SHA" ] || SHA="yerel"
if [ -n "$(git status --porcelain -- docs/rapor/parts 2>/dev/null)" ]; then SHA="$SHA + kaydedilmemiş değişiklikler"; fi
OUT=docs/TEKNIK_RAPOR.md
{
  printf '<div class="baslik">\n\n# Tiny-Aero Edge AI: Teknik Rapor\n\n'
  printf '<div class="alt">T3 Gemstone Challenge 2026, Edge AI — Takım 0rce. Belge sürümü: kaynak bölümleri değiştiren son commit %s; derleme tarihi %s.</div>\n\n</div>\n\n' "$SHA" "$(date +%Y-%m-%d)"
  printf '<div class="not">Gerçek T3 Gemstone O1 ölçümleri (2026-12-11, uzaktan erişim kartı) yalnızca "O1" diye belirtilen tablo ve bölümlerdedir (benchmarks/o1_2026-12-11/); diğer tüm sonuçlar O1 dışındadır (ARM64 sunucu konteyneri, x86 TIDL emülasyonu, simülasyon). Ölçüm ortamı her tabloda ve figürde yazılıdır. Her sayının kaynağı repodaki ham dosyadır.</div>\n\n'
  for f in docs/rapor/parts/[0-9][0-9]_*.md; do cat "$f"; printf '\n\n'; done
} > "$OUT"
pandoc "$OUT" -f gfm+attributes -t html5 --standalone --embed-resources --resource-path=docs \
    --css=docs/rapor/rapor.css --metadata pagetitle="Tiny-Aero Edge AI: Teknik Rapor" --metadata lang=tr \
    -o docs/TEKNIK_RAPOR.html
CHROME=""
for c in "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" google-chrome chromium chromium-browser; do
    if command -v "$c" >/dev/null 2>&1 || [ -x "$c" ]; then CHROME="$c"; break; fi
done
if [ -n "$CHROME" ]; then
    "$CHROME" --headless=new --disable-gpu --no-pdf-header-footer --print-to-pdf="$HERE/docs/TEKNIK_RAPOR.pdf" \
        "file://$HERE/docs/TEKNIK_RAPOR.html" 2>/dev/null
    echo "PDF: docs/TEKNIK_RAPOR.pdf"
else
    echo "Chrome yok: yalnızca docs/TEKNIK_RAPOR.md ve .html üretildi"
fi
