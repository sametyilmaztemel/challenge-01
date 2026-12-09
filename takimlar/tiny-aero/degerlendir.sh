#!/usr/bin/env bash
# Tiny-Aero Edge AI değerlendirme betiği. olcum/calistir.py bu dosyayı takım klasörünün çalışma
# kopyasında, internet bağlantısı olmadan çalıştırır (ayrıntılar: olcum/README.md).
#
# Tanımlı ortam değişkenleri:
#   TAKIM_DIZINI   takım klasörünün çalışma kopyası (betik bu klasörde başlar)
#   TEST_SETI      test-seti/ klasörünün yolu
#   CIKTI_DIZINI   sonuçların yazılacağı klasör
#
# Model test-seti/ornekler/ altındaki her IMU penceresi için çalıştırılır ve
# $CIKTI_DIZINI/sonuc.json (resmî şema), sonuc_meta.json (backend, sürüm, karışıklık matrisi) ve
# tahminler.csv yazılır. Metrik, modelin gerçek tahminlerinden hesaplanır.
#
# Backend: önce TI TIDL hızlandırıcısı (TIDLExecutionProvider) denenir. Kullanılamazsa CPU'ya
# geçilir; bu durum stderr'e ve sonuc.json içindeki ek_metrikler.tidl_aktif=0 alanına açıkça
# yazılır (sessiz geri dönüş yoktur). Yalnızca TIDL ile çalıştırmak için: TINY_AERO_BACKEND=tidl
set -euo pipefail

TAKIM_DIZINI="${TAKIM_DIZINI:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
TEST_SETI="${TEST_SETI:-$TAKIM_DIZINI/test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-$TAKIM_DIZINI/cikti}"
BACKEND="${TINY_AERO_BACKEND:-auto}"

mkdir -p "$CIKTI_DIZINI"
cd "$TAKIM_DIZINI"

FALLBACK_ARG=()
if [ "$BACKEND" = "auto" ]; then
    FALLBACK_ARG=(--allow-cpu-fallback)
fi

PYTHONPATH="$TAKIM_DIZINI/src${PYTHONPATH:+:$PYTHONPATH}" \
    python3 -m tiny_aero evaluate \
        --model-dir "$TAKIM_DIZINI/model" \
        --test-dir "$TEST_SETI" \
        --out-dir "$CIKTI_DIZINI" \
        --backend "$BACKEND" ${FALLBACK_ARG[@]+"${FALLBACK_ARG[@]}"}
