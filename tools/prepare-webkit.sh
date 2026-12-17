#!/usr/bin/env bash
set -euo pipefail

repo_root="$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)"
webkit_dir="$repo_root/WebKit"
overlay_dir="$repo_root/webkit-port/overlay"
patches_dir="$repo_root/webkit-port/patches"
host_dir="$repo_root/webkit-port/monel-webcore"
mode="apply"

usage() {
    cat <<'EOF'
Usage: tools/prepare-webkit.sh [--apply | --check | --reset] [--webkit-dir DIR]

Applies Monel's port overlay and minimal Source/ patches onto the pinned
upstream WebKit/WebKit submodule checkout.

  --apply            Copy webkit-port/overlay/ and apply webkit-port/patches/*.patch (default).
  --check            Verify overlay, monel-webcore host, and all patches apply cleanly
                     without modifying the WebKit checkout.
  --reset            Restore the WebKit checkout to its clean upstream state
                     (preserving WebKitBuild/).
  --webkit-dir DIR   Override the WebKit checkout path (default: <repo>/WebKit).
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --apply)
            mode="apply"
            shift
            ;;
        --check)
            mode="check"
            shift
            ;;
        --reset)
            mode="reset"
            shift
            ;;
        --webkit-dir)
            if [ $# -lt 2 ]; then
                echo "Missing argument for --webkit-dir" >&2
                exit 2
            fi
            webkit_dir="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [ ! -d "$webkit_dir/.git" ] && [ ! -f "$webkit_dir/.git" ]; then
    echo "WebKit checkout not found at '$webkit_dir'. Initialize it with: git submodule update --init --depth 1 WebKit" >&2
    exit 1
fi
if [ ! -f "$host_dir/CMakeLists.txt" ]; then
    echo "Missing MonelWebCore host CMakeLists.txt at '$host_dir'" >&2
    exit 1
fi
if [ ! -d "$overlay_dir" ]; then
    echo "Missing Monel WebKit overlay directory at '$overlay_dir'" >&2
    exit 1
fi

shopt -s nullglob
patches=("$patches_dir"/*.patch)
if [ "${#patches[@]}" -eq 0 ]; then
    echo "No WebKit patch files found in '$patches_dir'" >&2
    exit 1
fi

if [ "$mode" = "reset" ]; then
    git -C "$webkit_dir" checkout -- .
    git -C "$webkit_dir" clean -fd -e WebKitBuild
    echo "Reset '$webkit_dir' to clean upstream state."
    exit 0
fi

if [ "$mode" = "check" ]; then
    for patch in "${patches[@]}"; do
        name="$(basename "$patch")"
        if git -C "$webkit_dir" apply --check "$patch" 2>/dev/null; then
            echo "[OK] $name applies cleanly"
        elif git -C "$webkit_dir" apply --reverse --check "$patch" 2>/dev/null; then
            echo "[OK] $name already applied"
        else
            echo "[FAIL] $name does not apply cleanly to '$webkit_dir'" >&2
            git -C "$webkit_dir" apply --check "$patch"
            exit 1
        fi
    done
    echo "All ${#patches[@]} WebKit patches verified cleanly against '$webkit_dir'."
    exit 0
fi

# Apply mode: copy pure additive overlay files and apply patches idempotently.
cp -R "$overlay_dir/." "$webkit_dir/"

for patch in "${patches[@]}"; do
    name="$(basename "$patch")"
    if git -C "$webkit_dir" apply --reverse --check "$patch" 2>/dev/null; then
        echo "[SKIP] $name already applied"
    else
        git -C "$webkit_dir" apply --check "$patch"
        git -C "$webkit_dir" apply "$patch"
        echo "[APPLIED] $name"
    fi
done

echo "Prepared '$webkit_dir' with Monel overlay and ${#patches[@]} upstream patches."
