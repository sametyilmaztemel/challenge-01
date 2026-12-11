#!/usr/bin/env bash
# Yerel kalite kapısı: her commit/sürümden önce tek komut. Kök dizindeki resmî iş akışlarına dokunmadan
# (yarışma kuralı) aynı denetimleri takım klasöründe çalıştırır.
#   bash scripts/quality_gate.sh            # hepsi
#   PY=/yol/python bash scripts/quality_gate.sh
# Denetimler: pytest, ruff (varsa), kabuk betiği sözdizimi, JSON geçerliliği, resmî kontrol.py,
# gizlilik/sır taraması (ev dizini yolları, özel IP'ler, anahtar/token kalıpları), model bütünlüğü
# (manifest SHA256 ↔ ONNX), son commit mesajlarında ortak-yazar satırı.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
PY="${PY:-python3}"
cd "$HERE"
FAIL=0
ok() { printf '  %-34s tamam\n' "$1"; }
bad() { printf '  %-34s HATA %s\n' "$1" "${2:-}"; FAIL=1; }

echo "== kalite kapısı ($(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo '?'))"
if out=$("$PY" -m pytest -q tests -p no:cacheprovider 2>&1); then ok "pytest: $(echo "$out" | tail -1)"; else bad "pytest" "$(echo "$out" | tail -3)"; fi
if "$PY" -m ruff --version >/dev/null 2>&1; then
    if "$PY" -m ruff check src training scripts tests --select E,F,W --ignore E501 -q; then ok "ruff"; else bad "ruff"; fi
else echo "  ruff                               atlandı (kurulu değil)"; fi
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
# privacy / secrets: only git-tracked files of this team folder
pat='(/Users/[A-Za-z]|/home/[a-z]|(^|[^0-9])(10\.[0-9]+\.[0-9]+\.[0-9]+|192\.168\.[0-9]+\.[0-9]+|172\.(1[6-9]|2[0-9]|3[01])\.[0-9]+\.[0-9]+)|BEGIN [A-Z ]*PRIVATE KEY|ghp_[A-Za-z0-9]{20,}|github_pat_|AKIA[0-9A-Z]{16}|xox[bp]-)'
if git -C "$REPO" rev-parse --git-dir >/dev/null 2>&1; then
    # --untracked: new files must be scanned BEFORE they are committed (still honours .gitignore)
    hits=$(git -C "$REPO" grep --untracked -nIE "$pat" -- "$(basename "$HERE")" ":!$(basename "$HERE")/scripts/quality_gate.sh" | head -5)
    rc=${PIPESTATUS[0]}
    if [ "$rc" -gt 1 ]; then bad "gizlilik / sır taraması" "git grep hata kodu $rc"
    elif [ -z "$hits" ]; then ok "gizlilik / sır taraması"; else bad "gizlilik / sır taraması" "$hits"; fi
else
    hits=$(grep -rnIE "$pat" --exclude-dir=runs --exclude-dir=.git --exclude=quality_gate.sh . | head -5)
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
if git -C "$REPO" rev-parse --git-dir >/dev/null 2>&1; then
    co=$(git -C "$REPO" log -20 --format=%B -- "$(basename "$HERE")" | grep -ci '^co-authored-by:' || true)
    [ "${co:-0}" -eq 0 ] && ok "commit mesajları (ortak-yazar yok)" || bad "commit mesajları" "$co ortak-yazar satırı"
else echo "  commit mesajları                   atlandı (git deposu değil)"; fi
echo
[ "$FAIL" -eq 0 ] && echo "SONUÇ: tamam" || echo "SONUÇ: HATA"
exit "$FAIL"
