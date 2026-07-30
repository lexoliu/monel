#!/bin/sh
set -eu

repository_root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
waterkit_root=$(CDPATH='' cd -- "$repository_root/../waterui/kit" && pwd)
waterkit_pin=$(sed -n 's/^commit=//p' "$repository_root/pins/WaterKit.lock")
waterkit_head=$(git -C "$waterkit_root" rev-parse HEAD)

if [ "$waterkit_head" != "$waterkit_pin" ]; then
    echo "WaterKit HEAD $waterkit_head does not match pin $waterkit_pin" >&2
    exit 1
fi

if ! git -C "$waterkit_root" diff --quiet --ignore-submodules -- ||
    ! git -C "$waterkit_root" diff --cached --quiet --ignore-submodules --; then
    echo "WaterKit has tracked changes; the pinned dependency must be exact" >&2
    exit 1
fi

if [ -n "$(git -C "$waterkit_root" status --porcelain --untracked-files=normal)" ]; then
    echo "WaterKit has untracked source state; the pinned dependency must be exact" >&2
    exit 1
fi

if LC_ALL=C grep -n '[^ -~	]' "$repository_root/docs/research-and-roadmap.md"; then
    echo "The implementation plan contains non-ASCII text" >&2
    exit 1
fi

if find "$repository_root/crates" "$repository_root/platforms" \
    -type d -iname '*ios*' -print -quit | grep -q .; then
    echo "An iOS directory exists in the Monel product tree" >&2
    exit 1
fi

if rg -n -i 'monel-waterkit|webkitgtk|libsoup|libcurl|cairo-rs|skia-safe' \
    "$repository_root/Cargo.toml" \
    "$repository_root/crates" \
    "$repository_root/platforms"; then
    echo "A forbidden wrapper, renderer, or network backend is present" >&2
    exit 1
fi

metadata_file=$(mktemp)
trap 'rm -f "$metadata_file"' EXIT HUP INT TERM
cargo metadata --format-version 1 --no-deps >"$metadata_file"

if jq -e '
    [.packages[].name]
    | any(. == "monel-waterkit"
        or . == "webkit2gtk"
        or . == "soup3"
        or . == "curl"
        or . == "cairo-rs"
        or . == "skia-safe")
' "$metadata_file" | grep -q true; then
    echo "Cargo metadata contains a forbidden production backend" >&2
    exit 1
fi

ui_dependencies=$(jq -r '
    .packages[]
    | select(.name == "monel-ui-process")
    | .dependencies[].name
' "$metadata_file")
gpu_dependencies=$(jq -r '
    .packages[]
    | select(.name == "monel-gpu-process")
    | .dependencies[].name
' "$metadata_file")

for dependency in waterkit-audio waterkit-camera waterkit-codec waterkit-screen waterkit-video; do
    if echo "$ui_dependencies" | grep -qx "$dependency"; then
        echo "UIProcess must not link GPUProcess WaterKit dependency $dependency" >&2
        exit 1
    fi
done

for target in aarch64-apple-darwin aarch64-unknown-linux-gnu \
    x86_64-pc-windows-msvc aarch64-linux-android; do
    gpu_tree=$(cargo tree -p monel-gpu-process --target "$target" --prefix none)
    if echo "$gpu_tree" | grep -E '^(native-tls|zenwave|reqwest|curl|soup3) '; then
        echo "GPUProcess contains an independent HTTP or TLS stack on $target" >&2
        exit 1
    fi

    wgpu_versions=$(echo "$gpu_tree" | sed -n 's/^wgpu v\([^ ]*\).*/\1/p' | sort -u)
    if [ "$wgpu_versions" != "29.0.4" ]; then
        echo "GPUProcess must resolve exactly wgpu 29.0.4 on $target; found: $wgpu_versions" >&2
        exit 1
    fi
done

for dependency in waterkit-clipboard waterkit-dialog waterkit-fs waterkit-location \
    waterkit-notification waterkit-passkey waterkit-permission waterkit-regional \
    waterkit-share waterkit-system; do
    if echo "$gpu_dependencies" | grep -qx "$dependency"; then
        echo "GPUProcess must not link UIProcess WaterKit dependency $dependency" >&2
        exit 1
    fi
done
