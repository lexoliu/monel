#!/bin/sh
set -eu

repository_root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
cd "$repository_root"

cargo fmt \
    --package monel \
    --package monel-acceptance \
    --package monel-bridge \
    --package monel-browser \
    --package monel-browser-app \
    --package monel-engine \
    --package monel-frame \
    --package monel-gpu-process \
    --package monel-ipc \
    --package monel-network \
    --package monel-platform \
    --package monel-process \
    --package monel-sandbox \
    --package monel-ui-process \
    --package monel-waterui \
    --package monel-android \
    --package monel-linux \
    --package monel-macos \
    --package monel-windows \
    -- "$@"
