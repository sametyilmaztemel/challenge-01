#!/usr/bin/env bash
# Kart günü: gerçek O1 üzerinde tüm doğrulama ölçümlerini tek komutla alır ve tek klasöre kaydeder.
#
#   sudo bash scripts/board_day.sh                  # hepsi (~10-15 dk)
#   sudo bash scripts/board_day.sh --skip-harness   # resmî calistir.py hariç
#
# Çıktı: benchmarks/o1_<tarih>/ (ortam.txt, kontrol.txt, calistir/, profile_*.json, benchmark_*.txt,
#        live_rest.jsonl + live_rest_ozet.json, OZET.md). Bu klasör olduğu gibi commit'lenebilir:
#        ana makine adı, IP veya kullanıcı adı yazılmaz.
# Canlı adım sırasında kart masada HAREKETSİZ durmalıdır (dinlenme kontrolü).
# Bir adım başarısız olursa diğerleri yine çalışır; her adımın durumu OZET.md'de yazar.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
TEAM="$(basename "$HERE")"
cd "$HERE"
SKIP_HARNESS=0
[ "${1:-}" = "--skip-harness" ] && SKIP_HARNESS=1
OUT="${TINY_AERO_BOARD_OUT:-$HERE/benchmarks/o1_$(date +%Y-%m-%d)}"
mkdir -p "$OUT"

if [ -f /opt/t3-edgeai-env ]; then
    set +u
    # shellcheck disable=SC1091
    source /opt/t3-edgeai-env
    set -u
fi
export PYTHONPATH="$HERE/src${PYTHONPATH:+:$PYTHONPATH}"

declare -a STEPS=()
step() {  # step <ad> <komut...>: çalıştır, durumu kaydet, devam et
    local name="$1"; shift
    echo "== $name"
    if "$@"; then STEPS+=("| $name | tamam |"); else STEPS+=("| $name | HATA (kod $?) |"); fi
}

ortam() {
    {
        echo "tarih: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
        echo "kernel: $(uname -srm)"
        grep -E '^PRETTY_NAME=' /etc/os-release 2>/dev/null || true
        echo "python: $(python3 --version 2>&1)"
        echo "edgeai paketi: $(dpkg-query -W -f='${Package} ${Version}' t3-gem-o1-edgeai 2>/dev/null || echo yok)"
        echo "cpu: $(nproc) çekirdek; bellek: $(awk '/MemTotal/ {printf "%.0f MB", $2/1024}' /proc/meminfo 2>/dev/null)"
        echo "root: $([ "$(id -u)" -eq 0 ] && echo evet || echo HAYIR)"
        echo "spidev0.3: $([ -e /dev/spidev0.3 ] && echo var || echo YOK)"
        echo "git: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo bilinmiyor)"
        python3 -c "import onnxruntime as o; print('onnxruntime', o.__version__, o.get_available_providers())"
        python3 -m tiny_aero info
    } > "$OUT/ortam.txt" 2>&1
    cat "$OUT/ortam.txt"
    grep -q TIDLExecutionProvider "$OUT/ortam.txt"
}

kontrol() { python3 "$REPO/olcum/kontrol.py" --takim "$TEAM" 2>&1 | tee "$OUT/kontrol.txt"; return "${PIPESTATUS[0]}"; }

harness() {
    # calistir.py copies the whole team folder into its work dir; an output dir inside the team
    # folder (benchmarks/...) is copied into itself on every pass. Found on the real O1
    # (2026-12-11): the nested copy failed with "olcum_hatasi". Run it outside, keep the results.
    local work
    work="$(mktemp -d "${TMPDIR:-/tmp}/tiny-aero-calistir.XXXXXX")" || return 1
    python3 "$REPO/olcum/calistir.py" --takim "$TEAM" --cikti "$work" 2>&1 | tee "$OUT/calistir.txt"
    local rc="${PIPESTATUS[0]}"
    rm -rf "$OUT/calistir"; mkdir -p "$OUT/calistir"
    (cd "$work" && find . -name '*.json' -o -name '*.csv' -o -name '*.log' -o -name '*.txt' | grep -v '/\.calisma/' \
        | while read -r f; do mkdir -p "$OUT/calistir/$(dirname "$f")"; cp "$f" "$OUT/calistir/$f"; done)
    rm -rf "$work"
    find "$OUT/calistir" -name '*.json' -print -exec cat {} \; 2>/dev/null | head -80
    return "$rc"
}

profile() { python3 -m tiny_aero profile --backend "$1" --windows 2000 --out "$OUT/profile_$1.json" > "$OUT/profile_$1.txt" 2>&1; local rc=$?; tail -25 "$OUT/profile_$1.txt"; return $rc; }

bench() { python3 -m tiny_aero benchmark --backend "$1" --iterations 2000 > "$OUT/benchmark_$1.txt" 2>&1; local rc=$?; tail -15 "$OUT/benchmark_$1.txt"; return $rc; }

selftest() {
    python3 -m tiny_aero selftest --seconds 1 --out "$OUT/selftest.json" > "$OUT/selftest.txt" 2>&1; local rc=$?
    cat "$OUT/selftest.txt"; return $rc
}

live_rest() {
    echo "   kart masada hareketsiz durmalı; 20 s canlı ölçüm (TIDL)"
    python3 -m tiny_aero live --backend "${TINY_AERO_BACKEND:-tidl}" --seconds 20 --quiet --log "$OUT/live_rest.jsonl" || return $?
    python3 "$HERE/scripts/live_summary.py" "$OUT/live_rest.jsonl" "$OUT/live_rest_ozet.json" \
        --expect-source "${TINY_AERO_EXPECT_SOURCE:-icm20948}"
}

step "ortam ve TIDL sağlayıcısı" ortam
step "resmî kontrol.py" kontrol
if [ "$SKIP_HARNESS" -eq 0 ]; then step "resmî calistir.py (TIDL, internetsiz)" harness; fi
step "aşama profili (TIDL)" profile tidl
step "aşama profili (CPU, karşılaştırma)" profile cpu
step "çıkarım gecikmesi (TIDL)" bench tidl
step "çıkarım gecikmesi (CPU)" bench cpu
step "canlı IMU dinlenme kontrolü" live_rest
step "IMU öz-test tepkisi (ADR-0013)" selftest

{
    echo "# O1 kart günü ölçümleri ($(date +%Y-%m-%d))"
    echo
    if [ "${TINY_AERO_DRY_RUN:-}" = "1" ]; then
        echo "**KURU ÇALIŞTIRMA: simüle IMU ve CPU; bu klasör O1 doğrulaması DEĞİLDİR.**"
    elif grep -q TIDLExecutionProvider "$OUT/ortam.txt" 2>/dev/null && [ -e /dev/spidev0.3 ]; then
        echo "Bu klasördeki dosyalar T3 Gemstone O1 üzerinde \`scripts/board_day.sh\` ile üretildi."
    else
        echo "**UYARI: TIDL sağlayıcısı veya /dev/spidev0.3 bulunamadı; bu klasör O1 doğrulaması SAYILMAZ.**"
    fi
    echo
    echo "| Adım | Durum |"
    echo "|---|---|"
    printf '%s\n' "${STEPS[@]}"
    echo
    echo "Sonraki adımlar: uzaktan kartta demo provası (scripts/remote_session.sh --rehearse) ve çekim"
    echo "(scripts/demo_remote.sh, docs/DEMO_GUIDE.md §0). Kendi kartla: scripts/demo.sh --learn 60."
} > "$OUT/OZET.md"
echo
cat "$OUT/OZET.md"
echo "çıktılar: $OUT"
