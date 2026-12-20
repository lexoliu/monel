#!/bin/sh
set -eu

repository_root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)

if [ -d "$repository_root/crates" ]; then
    echo "A banned crates/ directory exists in the Monel repository root" >&2
    exit 1
fi

workspace_dirs=$(
    for d in src acceptance bridge browser browser-app engine frame gpu-process ipc network platform platforms process sandbox ui-process waterui; do
        if [ -d "$repository_root/$d" ]; then
            printf '%s\n' "$repository_root/$d"
        fi
    done
)

# shellcheck disable=SC2086
if rg -n '\.\./water(kit|ui)' \
    "$repository_root/Cargo.toml" \
    $workspace_dirs \
    "$repository_root/.cargo"; then
    echo "Relative sibling paths ../waterkit or ../waterui are forbidden in manifests" >&2
    exit 1
fi

verify_crates_io_pin() {
    pin_name=$1
    pin_file=$2
    pkg_pattern=$3

    if [ ! -f "$pin_file" ]; then
        echo "Missing pin lock file: $pin_file" >&2
        exit 1
    fi

    pin_repo=$(sed -n 's/^repository=//p' "$pin_file")
    pin_source=$(sed -n 's/^source=//p' "$pin_file")

    if [ "$pin_source" != "crates.io" ]; then
        echo "$pin_name lock file source '$pin_source' does not match expected 'crates.io'" >&2
        exit 1
    fi

    if [ -z "$pin_repo" ]; then
        echo "$pin_name lock file $pin_file is missing repository=" >&2
        exit 1
    fi

    if rg -q "git = \"$pin_repo\"" "$repository_root/Cargo.toml"; then
        echo "$repository_root/Cargo.toml must consume $pin_name from crates.io, not git" >&2
        exit 1
    fi

    bad_locks=$(
        awk -v pat="$pkg_pattern" '
            function check_pkg() {
                if (name != "" && name ~ pat) {
                    if (src != "registry+https://github.com/rust-lang/crates.io-index") {
                        print name " -> " (src == "" ? "<no-registry-source>" : src)
                    }
                }
            }
            /^\[\[package\]\]/ { check_pkg(); name=""; src=""; next }
            /^name = "/ {
                line=$0; sub(/^name = "/, "", line); sub(/".*$/, "", line); name=line; next
            }
            /^source = "/ {
                line=$0; sub(/^source = "/, "", line); sub(/".*$/, "", line); src=line; next
            }
            END { check_pkg() }
        ' "$repository_root/Cargo.lock"
    )
    if [ -n "$bad_locks" ]; then
        echo "$pin_name Cargo.lock entries must resolve from crates.io:" >&2
        echo "$bad_locks" >&2
        exit 1
    fi

    matched_locks=$(
        awk -v pat="$pkg_pattern" '
            /^name = "/ {
                line=$0; sub(/^name = "/, "", line); sub(/".*$/, "", line);
                if (line ~ pat) count++
            }
            END { print count+0 }
        ' "$repository_root/Cargo.lock"
    )
    if [ "$matched_locks" -eq 0 ]; then
        echo "$pin_name packages matching /$pkg_pattern/ are missing from Cargo.lock" >&2
        exit 1
    fi
}

verify_crates_io_pin "WaterKit" "$repository_root/pins/WaterKit.lock" "^waterkit-"

python3 - "$repository_root" <<'PY'
import hashlib
import sys
import tomllib
from pathlib import Path
root = Path(sys.argv[1])
pin = dict(line.split('=', 1) for line in (root / 'pins/WaterUI.lock').read_text().splitlines())
app = root / 'browser-app'
framework = tomllib.loads((app / 'Water.toml').read_text())['framework']
repo = 'https://github.com/water-rs/waterui'
rev = pin['commit']
if pin['repository'] != repo + '.git' or pin['source'] != 'git' or len(rev) != 40 or any(c not in '0123456789abcdef' for c in rev):
    raise SystemExit('Invalid WaterUI source pin')
if (framework['repository'], framework['channel'], framework['revision']) != (repo, 'dev', rev):
    raise SystemExit('Water.toml disagrees with the WaterUI source pin')
if hashlib.sha256((app / 'Water.lock').read_bytes()).hexdigest() != framework['lock_sha256']:
    raise SystemExit('Water.lock digest mismatch')
source = f'git+{repo}?branch=main#{rev}'
packages = tomllib.loads((root / 'Cargo.lock').read_text())['package']
members = {pkg['name'] for pkg in tomllib.loads((app / 'Water.lock').read_text())['package'] if 'source' not in pkg}
required = {'waterui', 'waterui-text', 'waterui-icons-lucide', 'cherenkov', 'cherenkov-record', 'cherenkov-gpu', 'filtrate', 'filtrate-core'}
missing = required.copy()
for pkg in packages:
    name = pkg['name']
    if name in required or name.startswith(('cherenkov', 'filtrate')) or (name.startswith('waterui-') and name in members):
        if pkg.get('source') != source or (name in pin and pkg['version'] != pin[name]):
            raise SystemExit(f'{name} does not match the WaterUI pin')
        missing.discard(name)
if missing:
    raise SystemExit(f'Missing WaterUI packages: {sorted(missing)}')
PY

if LC_ALL=C grep -n '[^ -~	]' "$repository_root/docs/research-and-roadmap.md"; then
    echo "The implementation plan contains non-ASCII text" >&2
    exit 1
fi

# shellcheck disable=SC2086
if find $workspace_dirs \
    -type d -iname '*ios*' -print -quit | grep -q .; then
    echo "An iOS directory exists in the Monel product tree" >&2
    exit 1
fi

# shellcheck disable=SC2086
    if rg -n -i -g '!Water.lock' 'monel-waterkit|webkitgtk|libsoup|libcurl|cairo-rs|skia-safe' \
        "$repository_root/Cargo.toml" \
        $workspace_dirs; then
        echo "A forbidden wrapper, renderer, or network backend is present" >&2
        exit 1
    fi

    # shellcheck disable=SC2086
    if rg -n -i -g 'Cargo.toml' '\b(vello|vello_encoding|vello_shaders|peniko)\b' \
        $workspace_dirs; then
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

    isolated_tree=$(cargo tree --offline -p monel -p monel-browser -p monel-ipc -p monel-network -p monel-sandbox -p monel-ui-process --all-features --target "$target" --prefix none)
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

    waterui_tree=$(cargo tree --offline -p monel-engine -p monel-waterui -p monel-browser-app --all-features --target "$target" --prefix none)
    if echo "$waterui_tree" | grep -E "$forbidden_tree_pattern"; then
        echo "WaterUI embedder crates contain a forbidden crate on $target" >&2
        exit 1
    fi
    if echo "$waterui_tree" | grep -E "$bridge_tree_pattern"; then
        echo "WaterUI embedder crates must never link C++ bridge crates on $target" >&2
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

# Build-time embedder binary audit (AGENTS.md): build all Process-1 safe crates in
# one Cargo invocation so feature unification is shared, then verify zero forbidden
# C/C++/WebKit/Vello/Skia/Cairo/Soup/Curl symbols.
build_messages=$(mktemp)
trap 'rm -f "$metadata_file" "$build_messages"' EXIT HUP INT TERM
cargo build \
    -p monel \
    -p monel-engine \
    -p monel-ipc \
    -p monel-sandbox \
    -p monel-waterui \
    -p monel-browser-app \
    --manifest-path "$repository_root/Cargo.toml" \
    --message-format=json >"$build_messages"

monel_rlib=$(
    jq -r 'select(.reason == "compiler-artifact" and .target.name == "monel") | .filenames[] | select(endswith(".rlib"))' "$build_messages" \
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

for safe_crate in monel-engine monel-ipc monel-sandbox monel-waterui monel-browser-app; do
    artifact=$(
        jq -r --arg name "$safe_crate" 'select(.reason == "compiler-artifact" and .package_id != null and (.target.name == $name or .target.name == ($name | gsub("-"; "_")))) | .filenames[] | select(endswith(".rlib") or (contains(".") | not))' "$build_messages" \
        | tail -n 1
    )
    if [ -z "$artifact" ] || [ ! -f "$artifact" ]; then
        echo "Failed to locate built $safe_crate artifact for binary audit" >&2
        exit 1
    fi
    if nm -u "$artifact" 2>/dev/null \
        | grep -E '(_ZN5monel|_ZN7WebCore|_ZN6WebKit|_ZN3WTF|_ZN3JSC|monel::|WebCore::|WebKit::|WTF::|JSC::|cxxbridge|vello|peniko|skia_safe|SkCanvas|SkSurface|SkPaint|cairo_|soup_|curl_|webkit_)'; then
        echo "Process 1 artifact $artifact contains forbidden C++ or WebKit symbols" >&2
        exit 1
    fi
done
