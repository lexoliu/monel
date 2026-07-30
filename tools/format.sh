#!/bin/sh
set -eu

repository_root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
cd "$repository_root"

cargo fmt \
    --package monel \
    --package monel-acceptance \
    --package monel-bridge \
    --package monel-frame \
    --package monel-gpu-process \
    --package monel-network \
    --package monel-platform \
    --package monel-process \
    --package monel-ui-process \
    --package monel-android \
    --package monel-linux \
    --package monel-macos \
    --package monel-windows \
    -- "$@"
