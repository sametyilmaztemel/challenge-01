#!/usr/bin/env bash
# Kurulum doğrulaması (resmî calistir.py, kurulum adımında ve internet açıkken çalıştırır).
# requirements.txt bilerek boştur (docs/adr/0001): çalışma zamanı referans ortamdaki numpy ve TI onnxruntime'ı
# kullanır. Bu betik yalnızca bir güvenlik ağıdır:
#   - numpy ve onnxruntime içe aktarılabiliyor mu, sürümleri ve sağlayıcılar kurulum.log'a yazılır;
#   - numpy YOKSA ve pip varsa, yalnızca bu takımın sanal ortamına 'numpy==1.21.5' kurulur (referans
#     imajın apt sürümü; numpy 2, onnxruntime 1.15 ile ABI uyumsuz olabilir). Bu sürüm bulunamazsa
#     ikinci deneme 'numpy>=1.21,<2' aralığıdır ve bu durum kurulum.log'a yazılır;
#   - onnxruntime yoksa kurulmaz (pip sürümü TI'nin TIDLExecutionProvider'lı paketini gölgeler): açık hata.
set -euo pipefail
PY="${PYTHON:-python3}"
echo "[kurulum] python: $($PY --version 2>&1) ($(command -v $PY))"
if ! $PY -c "import numpy" 2>/dev/null; then
    echo "[kurulum] UYARI: numpy referans ortamda bulunamadı"
    if $PY -m pip --version >/dev/null 2>&1; then
        $PY -m pip install --disable-pip-version-check --no-input "numpy==1.21.5" \
            || { echo "[kurulum] UYARI: numpy==1.21.5 kurulamadı; aralık deneniyor (numpy>=1.21,<2)"
                 $PY -m pip install --disable-pip-version-check --no-input "numpy>=1.21,<2"; }
    else
        echo "[kurulum] HATA: numpy yok ve pip bulunamadı (sudo apt install python3-numpy)"; exit 1
    fi
fi
$PY -c "import numpy; print('[kurulum] numpy', numpy.__version__)"
$PY - <<'PYEOF'
import sys
try:
    import onnxruntime as ort
except ImportError:
    print("[kurulum] HATA: onnxruntime yok (referans ortam: t3-gem-o1-edgeai 11.0)")
    sys.exit(1)
p = ort.get_available_providers()
print("[kurulum] onnxruntime", ort.__version__, p)
if "TIDLExecutionProvider" not in p:
    print("[kurulum] UYARI: TIDLExecutionProvider yok; değerlendirme CPU'ya geçer ve bunu sonuc.json'da "
          "tidl_aktif=0 olarak bildirir (ADR-0005)")
PYEOF
