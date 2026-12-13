#!/bin/sh
set -eu

repository_root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
build_dir=${MONEL_WEBKIT_BUILD_DIR:-"$repository_root/build-webkit-linux"}
out_root=${MONEL_RENDER_OUT_DIR:-""}
local_only=0

while [ $# -gt 0 ]; do
    case "$1" in
        --build-dir)
            build_dir=$2
            shift 2
            ;;
        --out-dir)
            out_root=$2
            shift 2
            ;;
        --local-only)
            local_only=1
            shift
            ;;
        --help|-h)
            echo "Usage: $0 [--build-dir DIR] [--out-dir DIR] [--local-only]"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

cleanup_dir=""
acceptance_pid=""
cleanup() {
    if [ -n "$acceptance_pid" ]; then
        kill "$acceptance_pid" 2>/dev/null || true
        wait "$acceptance_pid" 2>/dev/null || true
    fi
    if [ -n "$cleanup_dir" ] && [ -d "$cleanup_dir" ]; then
        rm -rf "$cleanup_dir"
    fi
}
trap cleanup EXIT HUP INT TERM

if [ -z "$out_root" ]; then
    cleanup_dir=$(mktemp -d)
    out_root="$cleanup_dir/frames"
fi
mkdir -p "$out_root"

# 1. Binary & Memory-Safety Linkage Audit
if [ ! -d "$build_dir" ]; then
    echo "WebKit Linux build directory not found: $build_dir" >&2
    exit 1
fi

runner_bin="$build_dir/bin/MonelLinuxRunner"
web_process="$build_dir/bin/WebKitWebProcess"
net_process="$build_dir/bin/WebKitNetworkProcess"
gpu_process="$build_dir/bin/WebKitGPUProcess"
webkit_lib="$build_dir/lib/libMonelWebKit.so"

for artifact in "$runner_bin" "$web_process" "$net_process" "$gpu_process" "$webkit_lib"; do
    if [ ! -e "$artifact" ]; then
        echo "Missing required Linux WebKit build artifact: $artifact" >&2
        exit 1
    fi
done

forbidden_ldd_regex='libsoup|libcurl|libskia|libcairo|vello'
forbidden_nm_regex='(vello::|peniko::|soup_session_|curl_easy_|SkCanvas|cairo_create)'

audit_elf_artifact() {
    elf_path=$1
    if ldd "$elf_path" 2>&1 | grep -Ei "$forbidden_ldd_regex"; then
        echo "Forbidden shared library linked into $elf_path" >&2
        exit 1
    fi
    if nm -D "$elf_path" 2>/dev/null | grep -E "$forbidden_nm_regex"; then
        echo "Forbidden dynamic symbol found in $elf_path" >&2
        exit 1
    fi
}

echo "[1/4] Auditing Linux WebKit binaries and shared libraries..."
for artifact in "$runner_bin" "$web_process" "$net_process" "$gpu_process"; do
    audit_elf_artifact "$artifact"
done
for so_file in "$build_dir"/lib/*.so*; do
    [ -e "$so_file" ] || continue
    [ -L "$so_file" ] && continue
    audit_elf_artifact "$so_file"
done

# Audit Rust embedder crate (`monel`) for zero C/C++/WebKit linkage
echo "[2/4] Auditing Rust embedder crate (monel) for memory-safe boundary..."
monel_tree=$(cargo tree -p monel --manifest-path "$repository_root/Cargo.toml" --prefix none)
if echo "$monel_tree" | grep -E '^(monel-bridge|cxx|cherenkov|cherenkov-record|cherenkov-gpu|filtrate|filtrate-core|webkit2gtk|soup3|curl|cairo-rs|skia-safe|vello) '; then
    echo "Rust embedder crate 'monel' links a forbidden bridge, renderer, or C/C++ wrapper crate" >&2
    exit 1
fi

monel_rlib=$(
    cargo build -p monel --manifest-path "$repository_root/Cargo.toml" --message-format=json \
    | jq -r 'select(.reason == "compiler-artifact" and .target.name == "monel") | .filenames[] | select(endswith(".rlib"))' \
    | tail -n 1
)
if [ -z "$monel_rlib" ] || [ ! -f "$monel_rlib" ]; then
    echo "Missing built embedder artifact for monel" >&2
    exit 1
fi
if nm -u "$monel_rlib" 2>/dev/null | grep -E '(_ZN5monel|_ZN7WebCore|_ZN6WebKit|_ZN3WTF|_ZN3JSC|monel::|WebCore::|WebKit::|WTF::|JSC::|cherenkov|filtrate|vello|peniko|skia|SkCanvas|cairo_|soup_|curl_|webkit_)'; then
    echo "Rust embedder $monel_rlib references forbidden C++ or unsafe library symbols" >&2
    exit 1
fi

# 2. Start local monel-acceptance server
echo "[3/4] Starting monel-acceptance server..."
cargo build --release -p monel-acceptance --manifest-path "$repository_root/Cargo.toml"
acceptance_bin="$repository_root/target/release/monel-acceptance"
if [ ! -x "$acceptance_bin" ]; then
    echo "Missing monel-acceptance binary at $acceptance_bin" >&2
    exit 1
fi

port=$(python3 -c '
import socket
s = socket.socket()
s.bind(("127.0.0.1", 0))
print(s.getsockname()[1])
s.close()
')

"$acceptance_bin" --bind "127.0.0.1:$port" >"$out_root/acceptance.log" 2>&1 &
acceptance_pid=$!

python3 - "$port" <<'PY'
import socket, sys, time
port = int(sys.argv[1])
deadline = time.monotonic() + 15.0
while time.monotonic() < deadline:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            sys.exit(0)
    except OSError:
        time.sleep(0.1)
sys.stderr.write(f"Timed out waiting for monel-acceptance on 127.0.0.1:{port}\n")
sys.exit(1)
PY

# 3. Validate PNG frames helper (stdlib only, handles all PNG filter types)
validate_png_frames() {
    page_name=$1
    frame_dir=$2
    expected_frames=$3

    python3 - "$page_name" "$frame_dir" "$expected_frames" <<'PY'
import os, struct, sys, zlib

page_name = sys.argv[1]
frame_dir = sys.argv[2]
expected_frames = int(sys.argv[3])

def paeth(a, b, c):
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c

def check_png(path):
    with open(path, "rb") as f:
        data = f.read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path}: invalid PNG signature")
    pos = 8
    width = height = bit_depth = color_type = None
    idat = bytearray()
    while pos + 8 <= len(data):
        length, ctype = struct.unpack(">I4s", data[pos:pos + 8])
        chunk = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, _, _, _ = struct.unpack(">IIBBBBB", chunk)
        elif ctype == b"IDAT":
            idat.extend(chunk)
        elif ctype == b"IEND":
            break
    if width != 1280 or height != 800 or bit_depth != 8 or color_type not in (2, 6):
        raise ValueError(f"{path}: unexpected PNG IHDR {width}x{height} depth={bit_depth} type={color_type}")
    bpp = 4 if color_type == 6 else 3
    stride = width * bpp
    raw = zlib.decompress(bytes(idat))
    if len(raw) != height * (1 + stride):
        raise ValueError(f"{path}: decompressed length mismatch {len(raw)}")
    prev = bytearray(stride)
    non_white = 0
    distinct = set()
    for y in range(height):
        row_start = y * (1 + stride)
        ftype = raw[row_start]
        src = raw[row_start + 1:row_start + 1 + stride]
        cur = bytearray(stride)
        if ftype == 0:
            cur[:] = src
        elif ftype == 1:
            for i in range(stride):
                left = cur[i - bpp] if i >= bpp else 0
                cur[i] = (src[i] + left) & 0xff
        elif ftype == 2:
            for i in range(stride):
                cur[i] = (src[i] + prev[i]) & 0xff
        elif ftype == 3:
            for i in range(stride):
                left = cur[i - bpp] if i >= bpp else 0
                cur[i] = (src[i] + ((left + prev[i]) >> 1)) & 0xff
        elif ftype == 4:
            for i in range(stride):
                left = cur[i - bpp] if i >= bpp else 0
                up = prev[i]
                up_left = prev[i - bpp] if i >= bpp else 0
                cur[i] = (src[i] + paeth(left, up, up_left)) & 0xff
        else:
            raise ValueError(f"{path}: unsupported PNG filter type {ftype}")
        prev = cur
        for x in range(0, stride, bpp):
            if bpp == 4:
                px = (cur[x], cur[x + 1], cur[x + 2], cur[x + 3])
                if px[3] != 0 and px != (255, 255, 255, 255):
                    non_white += 1
            else:
                px = (cur[x], cur[x + 1], cur[x + 2])
                if px != (255, 255, 255):
                    non_white += 1
            if len(distinct) < 4:
                distinct.add(px)
    if non_white == 0 or len(distinct) < 2:
        raise ValueError(f"{path}: blank or uniform frame (non_white={non_white}, distinct={len(distinct)})")
    return non_white

counts = []
for idx in range(expected_frames):
    frame_path = os.path.join(frame_dir, f"frame-{idx:03d}.png")
    if not os.path.isfile(frame_path):
        raise FileNotFoundError(f"Missing expected frame: {frame_path}")
    counts.append(check_png(frame_path))
print(f"VERIFIED {page_name}: {expected_frames} frames non-blank (non_white_pixels={counts})")
PY
}

export WGPU_BACKEND=${WGPU_BACKEND:-vulkan}
export LD_LIBRARY_PATH="$build_dir/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export WEBKIT_EXEC_PATH="$build_dir/bin"

echo "[4/4] Rendering real pages through MonelLinuxRunner on $WGPU_BACKEND..."
for route in / /stroke /composite /drop-shadow /filter /pattern /mask; do
    if [ "$route" = "/" ]; then
        slug="index"
    else
        slug=$(printf '%s' "$route" | sed 's#^/##')
    fi
    frame_dir="$out_root/$slug"
    "$runner_bin" \
        --url "http://127.0.0.1:$port$route" \
        --size 1280x800 \
        --out-dir "$frame_dir" \
        --frames 3 \
        --timeout-ms 30000
    validate_png_frames "$route" "$frame_dir" 3
done

if [ "$local_only" -eq 0 ]; then
    frame_dir="$out_root/example-com"
    "$runner_bin" \
        --url "https://example.com" \
        --size 1280x800 \
        --out-dir "$frame_dir" \
        --frames 2 \
        --timeout-ms 30000
    validate_png_frames "https://example.com" "$frame_dir" 2
fi

echo "LINUX_RENDER_VERIFY_OK"
