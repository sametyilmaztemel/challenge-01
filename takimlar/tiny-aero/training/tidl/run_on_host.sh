#!/usr/bin/env bash
# Run TIDL (11_00_08_00, AM67A) compile + host emulation on a remote x86_64 Docker host, copy artifacts back.
#
# Usage (from the dev machine):
#   TIDL_HOST=<ssh-alias> [COMPILE_ARGS="--deny-op Gemm"] [RUN_NAME=name] \
#     training/tidl/run_on_host.sh <model.onnx> <calib.npy|random:N> <local_out_dir> [frames] [tensor_bits] [test.npy|random:N]
#
# Remote side: everything lives in ~/tiny-aero-work; container runs with --rm --cpus=4 --memory=6g,
# no ports, no daemons. Image tag is derived from the Dockerfile hash and rebuilt only if missing.
set -euo pipefail

: "${TIDL_HOST:?set TIDL_HOST to the ssh alias of the docker host}"
ONNX=${1:?onnx path}; CALIB=${2:?calib npy or random:N}; LOCAL_OUT=${3:?local output dir}
FRAMES=${4:-32}; BITS=${5:-8}; TEST=${6:-random:64}
HERE=$(cd "$(dirname "$0")" && pwd)
WORK='~/tiny-aero-work'
NAME=${RUN_NAME:-$(basename "$ONNX" .onnx)}
COMPILE_ARGS=${COMPILE_ARGS:-}
if command -v sha256sum >/dev/null; then H=$(sha256sum "$HERE/Dockerfile"); else H=$(shasum -a 256 "$HERE/Dockerfile"); fi
TAG=tiny-aero-tidl:11_00_08_00-${H:0:12}

ssh "$TIDL_HOST" "mkdir -p $WORK/tidl $WORK/models $WORK/out"
scp -q "$HERE/Dockerfile" "$HERE/compile_tidl.py" "$HERE/emulate_compare.py" "$TIDL_HOST:tiny-aero-work/tidl/"
scp -q "$ONNX" "$TIDL_HOST:tiny-aero-work/models/$NAME.onnx"

calib_arg="--random-calib ${CALIB#random:}"
if [[ "$CALIB" != random:* ]]; then
  scp -q "$CALIB" "$TIDL_HOST:tiny-aero-work/models/${NAME}_calib.npy"
  calib_arg="--calib-npy /work/models/${NAME}_calib.npy"
fi
test_arg="--random ${TEST#random:}"
if [[ "$TEST" != random:* ]]; then
  scp -q "$TEST" "$TIDL_HOST:tiny-aero-work/models/${NAME}_test.npy"
  test_arg="--inputs-npy /work/models/${NAME}_test.npy"
fi

ssh "$TIDL_HOST" bash -s <<REMOTE
set -euo pipefail
cd $WORK
docker image inspect $TAG >/dev/null 2>&1 || docker build -q -t $TAG tidl
rm -rf out/$NAME
# scripts are mounted so edits do not require an image rebuild
docker run --rm --cpus=4 --memory=6g --shm-size=1g --network=none -u \$(id -u):\$(id -g) -e HOME=/work/out -w /work/out \
  -v \$PWD/models:/work/models:ro -v \$PWD/out:/work/out -v \$PWD/tidl:/work/tidl:ro $TAG \
  bash -c "python3 /work/tidl/compile_tidl.py --onnx /work/models/$NAME.onnx --out-dir /work/out/$NAME \
             $calib_arg --frames $FRAMES --tensor-bits $BITS $COMPILE_ARGS \
           && python3 /work/tidl/emulate_compare.py --out-dir /work/out/$NAME $test_arg" \
  2>&1 | tee out/$NAME.run.log | tail -n 40
REMOTE

mkdir -p "$LOCAL_OUT"
scp -qr "$TIDL_HOST:tiny-aero-work/out/$NAME/." "$TIDL_HOST:tiny-aero-work/out/$NAME.run.log" "$LOCAL_OUT/"
echo "artifacts copied to $LOCAL_OUT"
