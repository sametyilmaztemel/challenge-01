#!/usr/bin/env bash
# Usage: run_arm64_validation.sh LOCAL_OUT_DIR [--no-net] [--cap-sys-admin|--privileged] -- COMMAND...
# Syncs the CURRENT working tree of the team folder + repo-level olcum/ to the ARM64 host,
# builds the image if needed, runs COMMAND in the container (/repo read-only, /out writable,
# /models read-only if EXTRA_DIR is set), copies /out back to LOCAL_OUT_DIR.
# Env: ARM64_HOST (ssh alias, default arm64-host), EXTRA_DIR (local dir mounted at /models),
#      REBUILD=1 forces image rebuild.
set -euo pipefail
HOST="${ARM64_HOST:-arm64-host}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEAM="$(cd "$HERE/../.." && pwd)"
REPO="$(cd "$TEAM/../.." && pwd)"
WORK='~/tiny-aero-work'
IMAGE=tiny-aero-arm64:ubuntu2204
usage() { sed -n 2,9p "$0"; exit 2; }
[ $# -ge 3 ] || usage
OUT="$1"; shift
CAPS=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do
  case "$1" in
    --cap-sys-admin) CAPS+=(--cap-add SYS_ADMIN --cap-add NET_ADMIN) ;;  # unshare --net + ip link set lo up
    --privileged) CAPS+=(--privileged) ;;
    *) usage ;;
  esac; shift
done
[ "${1:-}" = "--" ] || usage; shift
[ $# -ge 1 ] || usage
mkdir -p "$OUT"
RUN_ID="run_$(date +%s)_$$"

ssh "$HOST" "mkdir -p $WORK/repo/takimlar/0rce $WORK/repo/olcum $WORK/build $WORK/models $WORK/out"
RS=(rsync -a --delete --exclude '__pycache__' --exclude '.pytest_cache' --exclude '*.pyc' --exclude '.git')
"${RS[@]}" "$TEAM/" "$HOST:$WORK/repo/takimlar/0rce/"
[ -d "$REPO/olcum" ] && "${RS[@]}" "$REPO/olcum/" "$HOST:$WORK/repo/olcum/"
if [ -n "${EXTRA_DIR:-}" ]; then rsync -a "$EXTRA_DIR/" "$HOST:$WORK/models/"; fi
rsync -a "$HERE/Dockerfile" "$HOST:$WORK/build/Dockerfile"

ssh "$HOST" "if [ -n '${REBUILD:-}' ] || ! docker image inspect $IMAGE >/dev/null 2>&1; then
  docker build -t $IMAGE $WORK/build; fi"

# One argument = shell string (may contain pipes/;), several = argv, each quoted.
if [ $# -eq 1 ]; then CMD="$1"; else CMD=""; for arg in "$@"; do CMD+=" $(printf '%q' "$arg")"; done; fi
set +e
ssh "$HOST" "mkdir -p $WORK/out/$RUN_ID && docker run --rm --name tiny-aero-$RUN_ID --cpus=1.5 --memory=2g \
  --network none ${CAPS[*]:-} \
  -v $WORK/repo:/repo:ro -v $WORK/models:/models:ro -v $WORK/out/$RUN_ID:/out \
  -e OMP_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 -e TINY_AERO_OUT=/out \
  -w /repo/takimlar/0rce $IMAGE bash -c $(printf '%q' "$CMD")"
RC=$?
set -e
rsync -a "$HOST:$WORK/out/$RUN_ID/" "$OUT/"
ssh "$HOST" "rm -rf $WORK/out/$RUN_ID; docker container prune -f --filter label=none >/dev/null 2>&1 || true"
echo "results copied to $OUT (exit code $RC)"
exit $RC
