"""Validate Monel's workspace and packaged applications against their Git pins."""

import argparse
import hashlib
import json
import re
import subprocess
import tomllib
from pathlib import Path


def git_pin(root, project):
    path = root / "pins" / f"{project}.lock"
    pin = {}
    for line in path.read_text().splitlines():
        key, value = line.split("=", 1)
        if key in pin:
            raise ValueError(f"{path}: duplicate {key}")
        pin[key] = value
    repo = f"https://github.com/water-rs/{project.lower()}"
    if (
        pin["repository"] != repo + ".git"
        or pin["source"] != "git"
        or not re.fullmatch("[0-9a-f]{40}", pin["commit"])
    ):
        raise ValueError(f"Invalid {project} source pin")
    return pin, repo


def verify_lock(lock, kit, ui, members, required):
    # Backend-only crates appear in patch.unused until the CLI builds the app.
    for pkg in lock["package"] + lock.get("patch", {}).get("unused", []):
        name = pkg["name"]
        if name.startswith("waterkit-"):
            pin, repo = kit
            version = pin.get(name, pin["version"])
        elif (
            name in members
            or name in required
            or name.startswith(("cherenkov", "filtrate"))
        ):
            pin, repo = ui
            version = members[name]
        else:
            continue
        source = f"git+{repo}?branch=main#{pin['commit']}"
        if pkg.get("source") != source:
            raise ValueError(f"{name}: expected {source}, got {pkg.get('source')}")
        if pkg["version"] != version:
            raise ValueError(
                f"{name}: expected version {version}, got {pkg['version']}"
            )
    missing = required.difference(pkg["name"] for pkg in lock["package"])
    if missing:
        raise ValueError(f"Missing packages: {sorted(missing)}")


def verify_framework(framework, water_lock, ui, patches):
    if (framework["repository"], framework["channel"], framework["revision"]) != (
        ui[1],
        "dev",
        ui[0]["commit"],
    ):
        raise ValueError("Water.toml disagrees with the WaterUI source pin")
    if hashlib.sha256(water_lock).hexdigest() != framework["lock_sha256"]:
        raise ValueError("Water.lock digest mismatch")
    packages = tomllib.loads(water_lock.decode())["package"]
    members = {pkg["name"]: pkg["version"] for pkg in packages if "source" not in pkg}
    for name in ("cherenkov", "filtrate"):
        if members[name] != ui[0][name]:
            raise ValueError(f"{name}: Water.lock disagrees with the WaterUI pin")

    # The CLI records a revision while Cargo locks the main branch at that revision.
    source = {"git": ui[1], "rev": ui[0]["commit"]}
    configured = framework["packages"]
    app_patches = framework["patches"]["crates-io"]
    for name in members.keys() & configured.keys():
        if configured[name] != source:
            raise ValueError(f"{name}: invalid WaterUI package in Water.toml")
    for name in members.keys() & (patches.keys() | app_patches.keys()):
        if app_patches.get(name) != source:
            raise ValueError(f"{name}: invalid WaterUI patch in Water.toml")
        if patches.get(name) != {"git": ui[1], "branch": "main"}:
            raise ValueError(f"{name}: invalid WaterUI patch in Cargo.toml")
    return members, packages


def verify_build_requirements(packages, app_name, framework_packages):
    # Cargo unifies versions through the first nonzero component. A conflicting
    # exact requirement can unlock the framework's Git branch during seeding.
    def slot(name, source, version):
        numbers = version.split("-", 1)[0].split(".")
        for index, number in enumerate(numbers):
            if number != "0":
                break
        return name, source, tuple(numbers[: index + 1])

    seeded = {}
    for package in framework_packages:
        source = package.get("source", "")
        if source.startswith("registry+"):
            version = package["version"].split("+", 1)[0]
            seeded[slot(package["name"], source, version)] = version

    members = {package["name"]: package for package in packages}
    pending = {app_name}
    while pending:
        member = members.pop(pending.pop())
        for dep in member["dependencies"]:
            if dep["kind"] == "dev":
                continue
            name = dep["name"]
            if dep.get("path") and name in members:
                pending.add(name)
            if not re.fullmatch(r"=\d+\.\d+\.\d+(?:-[-.\w]+)?", dep["req"]):
                continue
            required = dep["req"][1:]
            pinned = seeded.get(slot(name, dep["source"], required))
            if pinned is not None and required != pinned:
                raise ValueError(
                    f"{member['name']} requires {name} {required}, "
                    f"but Water.lock seeds {pinned}"
                )


def verify(root, app_locks=(), metadata_path=None):
    kit = git_pin(root, "WaterKit")
    ui = git_pin(root, "WaterUI")
    app = root / "browser-app"
    manifest = tomllib.loads((root / "Cargo.toml").read_text())
    patches = manifest["patch"]["crates-io"]
    members, framework_packages = verify_framework(
        tomllib.loads((app / "Water.toml").read_text())["framework"],
        (app / "Water.lock").read_bytes(),
        ui,
        patches,
    )
    metadata = json.loads(
        metadata_path.read_bytes()
        if metadata_path
        else subprocess.check_output(
            ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"],
            cwd=root,
        )
    )
    verify_build_requirements(
        metadata["packages"],
        tomllib.loads((app / "Cargo.toml").read_text())["package"]["name"],
        framework_packages,
    )
    direct = set()
    for name, dep in manifest["workspace"]["dependencies"].items():
        if not name.startswith("waterkit-"):
            continue
        direct.add(name)
        version = dep if isinstance(dep, str) else dep["version"]
        if version != "=" + kit[0].get(name, kit[0]["version"]):
            raise ValueError(
                f"{name}: workspace version disagrees with the WaterKit pin"
            )
    for name in direct | {"waterkit-camera", "waterkit-deeplink"}:
        if patches.get(name) != {"git": kit[1], "branch": "main"}:
            raise ValueError(f"{name}: invalid WaterKit source")

    required = {
        "waterui",
        "waterui-backend-core",
        "waterui-text",
        "waterui-icons-lucide",
        "cherenkov",
        "cherenkov-record",
        "cherenkov-gpu",
        "filtrate",
        "filtrate-core",
        "waterkit-audio",
        "waterkit-build",
        "waterkit-core",
    }
    workspace = tomllib.loads((root / "Cargo.lock").read_text())
    verify_lock(workspace, kit, ui, members, required | direct)
    for path in app_locks:
        verify_lock(tomllib.loads(path.read_text()), kit, ui, members, required)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("app_locks", nargs="*", type=Path)
    args = parser.parse_args()
    verify(Path(__file__).resolve().parents[1], args.app_locks, args.metadata)
