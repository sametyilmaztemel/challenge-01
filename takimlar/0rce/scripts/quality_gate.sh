#!/usr/bin/env bash
# Yerel kalite kapısı: her commit/sürümden önce tek komut. Kök dizindeki resmî iş akışlarına dokunmadan
# (yarışma kuralı) aynı denetimleri takım klasöründe çalıştırır.
#   bash scripts/quality_gate.sh            # hepsi
#   PY=/yol/python bash scripts/quality_gate.sh
# Denetimler: pytest (+ pytest-cov varsa kapsam tabanı), ruff (varsa), mypy (varsa; src, katı değil, hata sayısı
# tabanı aşılamaz), kabuk betiği sözdizimi, JSON geçerliliği, resmî kontrol.py, gizlilik/sır taraması (ev dizini
# yolları, özel/CGNAT IP'ler, e-posta, .ts.net, anahtar/token kalıpları), model bütünlüğü (manifest SHA256 ↔ ONNX),
# dondurulmuş jüri dosyaları (ONNX, test-seti, degerlendir.sh; FROZEN_OVERRIDE=1 ile bilinçli olarak geçilebilir),
# TEKNIK_RAPOR.md ↔ docs/rapor/parts güncelliği, son commit mesajlarında ortak-yazar satırı.
# Geliştirme ortamı sürümleri: training/requirements-dev.txt.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
PY="${PY:-python3}"
# Team folder relative to the repo root (e.g. takimlar/0rce): git pathspecs must use this, not the basename.
TEAM_REL="${HERE#"$REPO"/}"
cd "$HERE"
TMPD="$(mktemp -d)"; trap 'rm -rf "$TMPD"' EXIT
FAIL=0
ok() { printf '  %-34s tamam\n' "$1"; }
bad() { printf '  %-34s HATA %s\n' "$1" "${2:-}"; FAIL=1; }

echo "== kalite kapısı ($(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo '?'))"
COV_FLOOR="${COV_FLOOR:-85}"
if "$PY" -c "import pytest_cov" >/dev/null 2>&1; then
    if out=$(COVERAGE_FILE="$TMPD/.coverage" "$PY" -m pytest -q tests -p no:cacheprovider --cov=src/tiny_aero \
            --cov-report=term --cov-fail-under="$COV_FLOOR" 2>&1); then
        ok "pytest: $(echo "$out" | tail -1)"
        ok "kapsam: $(echo "$out" | awk '/^TOTAL/{print $NF}') (taban %$COV_FLOOR)"
    else bad "pytest / kapsam (taban %$COV_FLOOR)" "$(echo "$out" | grep -E '^TOTAL|FAIL|passed|failed|error' | tail -4)"; fi
else
    if out=$("$PY" -m pytest -q tests -p no:cacheprovider 2>&1); then ok "pytest: $(echo "$out" | tail -1)"; else bad "pytest" "$(echo "$out" | tail -3)"; fi
    echo "  kapsam                             atlandı (pytest-cov kurulu değil; training/requirements-dev.txt)"
fi
if "$PY" -m ruff --version >/dev/null 2>&1; then
    if "$PY" -m ruff check src training scripts tests --select E,F,W --ignore E501 -q; then ok "ruff"; else bad "ruff"; fi
else echo "  ruff                               atlandı (kurulu değil)"; fi
# mypy: non-strict, src only. The current error count is a ratchet: it may go down, never up.
MYPY_BASELINE="${MYPY_BASELINE:-76}"
if "$PY" -m mypy --version >/dev/null 2>&1; then
    # Fail closed: the count comes from mypy's own summary line, and only exit 0 ("Success") or
    # exit 1 ("Found N errors") count as a run. A crash (exit 2, traceback, no summary) is a failure.
    mrc=0; mout=$("$PY" -m mypy src/tiny_aero --ignore-missing-imports --cache-dir "$TMPD/mypy" 2>&1) || mrc=$?
    n=""
    if [ "$mrc" -eq 0 ] && echo "$mout" | grep -q '^Success: no issues found'; then n=0
    elif [ "$mrc" -eq 1 ]; then n=$(echo "$mout" | sed -n 's/^Found \([0-9][0-9]*\) errors\{0,1\} in .*/\1/p' | tail -1); fi
    if [ -z "$n" ]; then bad "mypy (src)" "çalışmadı (çıkış $mrc): $(echo "$mout" | tail -1)"
    elif [ "$n" -le "$MYPY_BASELINE" ]; then ok "mypy (src): $n hata (taban $MYPY_BASELINE)"
    else bad "mypy (src)" "$n hata > taban $MYPY_BASELINE"; fi
else echo "  mypy                               atlandı (kurulu değil)"; fi
sh_fail=""; for f in degerlendir.sh kurulum.sh scripts/*.sh deploy/*.sh training/tidl/*.sh scripts/arm64/*.sh; do
    [ -f "$f" ] && { bash -n "$f" 2>/dev/null || sh_fail="$sh_fail $f"; }; done
[ -z "$sh_fail" ] && ok "kabuk sözdizimi" || bad "kabuk sözdizimi" "$sh_fail"
js_fail=$("$PY" - <<'PYEOF'
import json, pathlib
bad = []
for p in pathlib.Path(".").rglob("*.json"):
    if any(part in ("runs", ".git", "node_modules") for part in p.parts):
        continue
    try:
        json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        bad.append(f"{p}: {e}")
print("\n".join(bad))
PYEOF
)
[ -z "$js_fail" ] && ok "JSON geçerliliği" || bad "JSON geçerliliği" "$js_fail"
if out=$(cd "$REPO" && "$PY" olcum/kontrol.py --takim "$(basename "$HERE")" 2>&1); then ok "resmî kontrol.py"; else bad "resmî kontrol.py" "$(echo "$out" | tail -2)"; fi
# privacy / secrets: git-tracked AND untracked (not ignored) files of this team folder.
# Patterns: home paths, RFC 1918 private IPs, CGNAT 100.64/10 (Tailscale), *.ts.net, e-mail addresses,
# private keys and common token formats. Allowed e-mails: the organiser's public support address and
# GitHub noreply addresses. Tests use TEST-NET addresses (RFC 5737, e.g. 192.0.2.5).
pat='(/Users/[A-Za-z]|/home/[a-z]|(^|[^0-9.])(10\.[0-9]+\.[0-9]+\.[0-9]+|192\.168\.[0-9]+\.[0-9]+|172\.(1[6-9]|2[0-9]|3[01])\.[0-9]+\.[0-9]+|100\.(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\.[0-9]+\.[0-9]+)|[A-Za-z0-9-]\.ts\.net|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|BEGIN [A-Z ]*PRIVATE KEY|ghp_[A-Za-z0-9]{20,}|github_pat_|AKIA[0-9A-Z]{16}|xox[bp]-)'
allow='(support@t3gemstone\.org|@users\.noreply\.github\.com|noreply@github\.com)'
if git -C "$REPO" rev-parse --git-dir >/dev/null 2>&1; then
    # self-test: the pathspec must match this folder's files, otherwise the scan silently checks nothing
    nfiles=$(git -C "$REPO" ls-files -- "$TEAM_REL" | wc -l | tr -d ' ')
    if [ "${nfiles:-0}" -eq 0 ] || ! git -C "$REPO" ls-files --error-unmatch -- "$TEAM_REL/README.md" >/dev/null 2>&1; then
        bad "gizlilik / sır taraması" "pathspec '$TEAM_REL' hiçbir dosyayla eşleşmiyor (öz-denetim)"
    else
        # --untracked: new files must be scanned BEFORE they are committed (still honours .gitignore)
        git -C "$REPO" grep --untracked -nIE "$pat" -- "$TEAM_REL" ":!$TEAM_REL/scripts/quality_gate.sh" >"$TMPD/priv" 2>"$TMPD/priv.err"
        rc=$?
        hits=$(grep -vE "^[^:]+:[0-9]+:.*$allow" "$TMPD/priv" | head -5)
        # a line with an allowed address can still hide another hit: re-check those lines without the allowed part
        more=$(grep -E "^[^:]+:[0-9]+:.*$allow" "$TMPD/priv" | sed -E "s/$allow//g" | grep -E "^[^:]+:[0-9]+:.*$pat" | head -5)
        hits=$(printf '%s\n%s' "$hits" "$more" | sed '/^$/d')
        if [ "$rc" -gt 1 ]; then bad "gizlilik / sır taraması" "git grep hata kodu $rc: $(head -1 "$TMPD/priv.err")"
        elif [ -z "$hits" ]; then ok "gizlilik / sır taraması ($nfiles dosya)"; else bad "gizlilik / sır taraması" "$hits"; fi
    fi
else
    hits=$(grep -rnIE "$pat" --exclude-dir=runs --exclude-dir=.git --exclude=quality_gate.sh . | grep -vE "$allow" | head -5)
    [ -z "$hits" ] && ok "gizlilik / sır taraması (git yok: grep)" || bad "gizlilik / sır taraması" "$hits"
fi
if out=$("$PY" - <<'PYEOF'
import hashlib, json, pathlib
m = json.loads(pathlib.Path("model/manifest.json").read_text())
h = hashlib.sha256(pathlib.Path("model", m["onnx_file"]).read_bytes()).hexdigest()
assert h == m["onnx_sha256"], f"onnx sha256 {h[:12]} != manifest {m['onnx_sha256'][:12]}"
t = (m.get("extra") or {}).get("tidl") or {}
for name, want in (t.get("files") or {}).items():
    got = hashlib.sha256(pathlib.Path("model", m.get("tidl_artifacts_dir") or "tidl", name).read_bytes()).hexdigest()
    assert got == want, f"tidl {name} sha256 mismatch"
assert t.get("onnx_sha256") in (None, m["onnx_sha256"]), "TIDL artifacts compiled from another ONNX"
print("ok")
PYEOF
); then ok "model bütünlüğü (SHA256)"; else bad "model bütünlüğü" "$out"; fi
# frozen jury files (docs/adr: model/ and test-seti/ are frozen after the pre-registered test run).
# A consistent swap of ONNX + manifest still passes the SHA256 step above, so pin the expected hashes here.
FROZEN_ONNX_SHA=3f25a9a156d0f52fd25bf34c7dd8467654e366f3574544c1d92228cee5031853
FROZEN_TESTSET_SHA=89c0445f3c09a1ce6792fbbfabb61ee649324e19bdc6b7d866644d9a039855f6   # etiketler.csv + siniflar.txt
FROZEN_EVAL_SHA=268fef401b1eb8053148721b0644234b6f4b6e084da187fbd1769535e224a53f      # degerlendir.sh
if out=$(FROZEN_ONNX_SHA=$FROZEN_ONNX_SHA FROZEN_TESTSET_SHA=$FROZEN_TESTSET_SHA FROZEN_EVAL_SHA=$FROZEN_EVAL_SHA "$PY" - <<'PYEOF'
import csv, hashlib, os, pathlib
def sha(*paths):
    h = hashlib.sha256()
    for p in paths:
        h.update(pathlib.Path(p).read_bytes())
    return h.hexdigest()
err = []
if sha("model/tinymotionnet.onnx") != os.environ["FROZEN_ONNX_SHA"]:
    err.append("model/tinymotionnet.onnx")
if sha("test-seti/etiketler.csv", "test-seti/siniflar.txt") != os.environ["FROZEN_TESTSET_SHA"]:
    err.append("test-seti/etiketler.csv+siniflar.txt")
if sha("degerlendir.sh") != os.environ["FROZEN_EVAL_SHA"]:
    err.append("degerlendir.sh")
rows = list(csv.DictReader(open("test-seti/etiketler.csv", encoding="utf-8")))
files = sorted(p.name for p in pathlib.Path("test-seti/ornekler").glob("*.csv"))
if sorted(r["dosya_adi"] for r in rows) != files:
    err.append("test-seti/ornekler file list != etiketler.csv")
else:
    n = sum(sha(f"test-seti/ornekler/{r['dosya_adi']}") != r["sha256"] for r in rows)
    if n:
        err.append(f"{n} test-seti/ornekler files changed")
print("; ".join(err) if err else f"ok ({len(rows)} test files)")
raise SystemExit(1 if err else 0)
PYEOF
); then ok "dondurulmuş jüri dosyaları"
elif [ "${FROZEN_OVERRIDE:-0}" = "1" ]; then echo "  dondurulmuş jüri dosyaları         UYARI (FROZEN_OVERRIDE=1): $out"
else bad "dondurulmuş jüri dosyaları" "$out (bilinçli değişiklikse FROZEN_OVERRIDE=1 ve hash'leri güncelleyin)"; fi
# report freshness: TEKNIK_RAPOR.md must end with the concatenated parts. This mirrors the body loop of
# scripts/build_report.sh (header with commit/date is excluded); keep the two in sync.
if [ -f docs/TEKNIK_RAPOR.md ]; then
    for f in docs/rapor/parts/[0-9][0-9]_*.md; do cat "$f"; printf '\n\n'; done > "$TMPD/body.md"
    if "$PY" -c 'import sys; a=open(sys.argv[1],"rb").read(); b=open(sys.argv[2],"rb").read(); sys.exit(0 if b and a.endswith(b) else 1)' \
            docs/TEKNIK_RAPOR.md "$TMPD/body.md"; then ok "TEKNIK_RAPOR.md güncel (parts)"
    else bad "TEKNIK_RAPOR.md güncel değil" "bash scripts/build_report.sh çalıştırın"; fi
fi
if git -C "$REPO" rev-parse --git-dir >/dev/null 2>&1; then
    nlog=$(git -C "$REPO" log -20 --format=%H -- "$TEAM_REL" | wc -l | tr -d ' ')
    co=$(git -C "$REPO" log -20 --format=%B -- "$TEAM_REL" | grep -ci '^co-authored-by:' || true)
    if [ "${nlog:-0}" -eq 0 ]; then bad "commit mesajları" "pathspec '$TEAM_REL' hiçbir commit ile eşleşmiyor (öz-denetim)"
    elif [ "${co:-0}" -eq 0 ]; then ok "commit mesajları ($nlog commit, ortak-yazar yok)"
    else bad "commit mesajları" "$co ortak-yazar satırı"; fi
else echo "  commit mesajları                   atlandı (git deposu değil)"; fi
echo
[ "$FAIL" -eq 0 ] && echo "SONUÇ: tamam" || echo "SONUÇ: HATA"
exit "$FAIL"
