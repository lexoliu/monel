#!/bin/sh
set -eu

repository_root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)

verify_git_pin() {
    pin_name=$1
    pin_file=$2
    expected_rel=$3

    if [ ! -f "$pin_file" ]; then
        echo "Missing pin lock file: $pin_file" >&2
        exit 1
    fi

    pin_source=$(sed -n 's/^source=//p' "$pin_file")
    pin_commit=$(sed -n 's/^commit=//p' "$pin_file")

    if [ "$pin_source" != "$expected_rel" ]; then
        echo "$pin_name lock file source '$pin_source' does not match expected '$expected_rel'" >&2
        exit 1
    fi

    if [ -z "$pin_commit" ]; then
        echo "$pin_name lock file $pin_file is missing commit=" >&2
        exit 1
    fi

    if [ ! -d "$repository_root/$expected_rel" ]; then
        echo "$pin_name checkout missing at $repository_root/$expected_rel" >&2
        exit 1
    fi

    pin_root=$(CDPATH='' cd -- "$repository_root/$expected_rel" && pwd)
    pin_head=$(git -C "$pin_root" rev-parse HEAD)

    if [ "$pin_head" != "$pin_commit" ]; then
        echo "$pin_name HEAD $pin_head does not match pin $pin_commit" >&2
        exit 1
    fi

    if ! git -C "$pin_root" diff --quiet --ignore-submodules -- ||
        ! git -C "$pin_root" diff --cached --quiet --ignore-submodules --; then
        echo "$pin_name has tracked changes; the pinned dependency must be exact" >&2
        exit 1
    fi

    if [ -n "$(git -C "$pin_root" status --porcelain --untracked-files=normal)" ]; then
        echo "$pin_name has untracked source state; the pinned dependency must be exact" >&2
        exit 1
    fi
}

verify_git_pin "WaterKit" "$repository_root/pins/WaterKit.lock" "../waterkit"
verify_git_pin "WaterUI" "$repository_root/pins/WaterUI.lock" "../waterui"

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

if rg -n -i -g 'Cargo.toml' '\b(vello|vello_encoding|vello_shaders|peniko)\b' \
    "$repository_root/Cargo.toml" \
    "$repository_root/crates" \
    "$repository_root/platforms"; then
    echo "A forbidden Vello or Peniko dependency is declared in Cargo manifests" >&2
    exit 1
fi

metadata_file=$(mktemp)
trap 'rm -f "$metadata_file"' EXIT HUP INT TERM
cargo metadata --format-version 1 --no-deps >"$metadata_file"

if jq -e '
    [
        .packages[].name,
        .packages[].dependencies[].name
    ]
    | any(. == "monel-waterkit"
        or . == "webkit2gtk"
        or . == "soup3"
        or . == "curl"
        or . == "cairo-rs"
        or . == "skia-safe"
        or . == "vello"
        or . == "vello_encoding"
        or . == "vello_shaders"
        or . == "peniko")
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

for dependency in waterkit-clipboard waterkit-dialog waterkit-fs waterkit-location \
    waterkit-notification waterkit-passkey waterkit-permission waterkit-regional \
    waterkit-share waterkit-system; do
    if echo "$gpu_dependencies" | grep -qx "$dependency"; then
        echo "GPUProcess must not link UIProcess WaterKit dependency $dependency" >&2
        exit 1
    fi
done

forbidden_tree_pattern='^(native-tls|reqwest|curl|soup3|monel-waterkit|webkit2gtk|cairo-rs|skia-safe|vello|vello_encoding|vello_shaders|peniko) '
renderer_tree_pattern='^(cherenkov|cherenkov-record|cherenkov-gpu|filtrate|filtrate-core) '
bridge_tree_pattern='^(monel-bridge|cxx|cxxbridge-macro) '

check_gpu_tree() {
    tree_target=$1
    tree_label=$2
    shift 2

    gpu_tree=$(cargo tree --offline -p monel-gpu-process "$@" --target "$tree_target" --prefix none)
    if echo "$gpu_tree" | grep -E "$forbidden_tree_pattern"; then
        echo "GPUProcess ($tree_label) contains a forbidden HTTP, TLS, or renderer crate on $tree_target" >&2
        exit 1
    fi

    wgpu_versions=$(echo "$gpu_tree" | sed -n 's/^wgpu v\([^ ]*\).*/\1/p' | sort -u)
    if [ "$wgpu_versions" != "31.0.1" ]; then
        echo "GPUProcess ($tree_label) must resolve exactly wgpu 31.0.1 on $tree_target; found: $wgpu_versions" >&2
        exit 1
    fi
}

check_target_trees() {
    target=$1
    check_gpu_tree "$target" "rendering" --no-default-features --features rendering
    check_gpu_tree "$target" "media" --no-default-features --features media
    check_gpu_tree "$target" "all-features" --all-features

    isolated_tree=$(cargo tree --offline -p monel -p monel-network -p monel-ui-process --all-features --target "$target" --prefix none)
    if echo "$isolated_tree" | grep -E "$forbidden_tree_pattern"; then
        echo "Isolated embedder/network/UI crates contain a forbidden crate on $target" >&2
        exit 1
    fi
    if echo "$isolated_tree" | grep -E "$renderer_tree_pattern"; then
        echo "Isolated embedder/network/UI crates must never link Cherenkov or Filtrate crates on $target" >&2
        exit 1
    fi
    if echo "$isolated_tree" | grep -E "$bridge_tree_pattern"; then
        echo "Isolated embedder/network/UI crates must never link C++ bridge crates on $target" >&2
        exit 1
    fi
}

cargo fetch --locked --manifest-path "$repository_root/Cargo.toml"

tree_pids=""
for target in aarch64-apple-darwin aarch64-unknown-linux-gnu \
    x86_64-pc-windows-msvc aarch64-linux-android; do
    check_target_trees "$target" &
    tree_pids="$tree_pids $!"
done
for pid in $tree_pids; do
    wait "$pid"
done

# Build-time embedder binary audit (AGENTS.md): verify memory-safe `monel`
# embedder artifact links zero C/C++/WebKit/Cherenkov/Vello/Skia/Cairo/Soup/Curl symbols.
monel_rlib=$(
    cargo build -p monel --manifest-path "$repository_root/Cargo.toml" --message-format=json \
    | jq -r 'select(.reason == "compiler-artifact" and .target.name == "monel") | .filenames[] | select(endswith(".rlib"))' \
    | tail -n 1
)
if [ -z "$monel_rlib" ] || [ ! -f "$monel_rlib" ]; then
    echo "Failed to locate built monel embedder rlib for binary audit" >&2
    exit 1
fi
if nm -u "$monel_rlib" 2>/dev/null \
    | grep -E '(_ZN5monel|_ZN7WebCore|_ZN6WebKit|_ZN3WTF|_ZN3JSC|monel::|WebCore::|WebKit::|WTF::|JSC::|cherenkov|filtrate|vello|peniko|skia|SkCanvas|cairo_|soup_|curl_|webkit_)'; then
    echo "Embedder $monel_rlib contains forbidden C++ or unsafe library symbols" >&2
    exit 1
fi
