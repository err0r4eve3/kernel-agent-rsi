#!/bin/sh
# Compliant SSH remote GPU worker template for kernel-agent-rsi.
# Required env: KARSI_SSH_HOST, KARSI_REMOTE_DIR, KARSI_REMOTE_SPEC
# Optional env: KARSI_DEVICE_INDEX (defaults to 0), KARSI_REMOTE_BIN (defaults to kernel-agent-rsi)
set -eu

: "${KARSI_SSH_HOST:?Set KARSI_SSH_HOST}"
: "${KARSI_REMOTE_DIR:?Set KARSI_REMOTE_DIR}"
: "${KARSI_REMOTE_SPEC:?Set KARSI_REMOTE_SPEC}"
REMOTE_BIN="${KARSI_REMOTE_BIN:-kernel-agent-rsi}"
DEV_IDX="${KARSI_DEVICE_INDEX:-0}"

action="$1"
shift

src=""
rest=""
while [ $# -gt 0 ]; do
  case "$1" in
    --source)
      src="$2"
      shift 2
      ;;
    --device-index)
      DEV_IDX="$2"
      shift 2
      ;;
    *)
      rest="$rest $1"
      shift
      ;;
  esac
done

base="$(basename "$src")"
remote_src="${KARSI_REMOTE_DIR}/src/${base}"

ssh "$KARSI_SSH_HOST" "mkdir -p '${KARSI_REMOTE_DIR}/src'"
scp -q "$src" "${KARSI_SSH_HOST}:${remote_src}"
# shellcheck disable=SC2086
exec ssh "$KARSI_SSH_HOST" \
  "KARSI_DEVICE_INDEX='${DEV_IDX}' '${REMOTE_BIN}' adapter-cmd --spec '${KARSI_REMOTE_SPEC}' '${action}' --source '${remote_src}' --device-index '${DEV_IDX}' ${rest}"
