"""Exercise pin failures using the workspace's own locked packages."""

import tomllib
import unittest
from pathlib import Path

from verify_source_pins import (
    git_pin,
    verify_build_requirements,
    verify_framework,
    verify_lock,
)


class SourcePinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[1]
        cls.kit = git_pin(cls.root, "WaterKit")
        cls.ui = git_pin(cls.root, "WaterUI")
        cls.lock = tomllib.loads((cls.root / "Cargo.lock").read_text())
        cls.members = {
            pkg["name"]: pkg["version"]
            for pkg in cls.lock["package"]
            if pkg.get("source", "").startswith("git+" + cls.ui[1] + "?")
        }

    def test_mixed_sources_and_versions(self):
        for name in (
            "waterkit-audio",
            "waterkit-core",
            "waterkit-video-processing",
            "waterui",
            "waterui-backend-core",
            "cherenkov",
        ):
            pkg = next(p for p in self.lock["package"] if p["name"] == name)
            source = pkg["source"]
            for change in (
                {"source": "registry+https://github.com/rust-lang/crates.io-index"},
                {"source": source.replace("water-rs", "other")},
                {"source": source.replace("branch=main", "branch=other")},
                {"source": source.split("#")[0] + "#" + "0" * 40},
                {"version": "0.0.0"},
            ):
                with self.subTest(package=name, change=change):
                    lock = {"package": [pkg, pkg | change]}
                    with self.assertRaisesRegex(ValueError, name):
                        verify_lock(lock, self.kit, self.ui, self.members, {name})

    def test_disabled_patch_cannot_satisfy_a_dependency(self):
        name = "waterkit-audio"
        pkg = next(p for p in self.lock["package"] if p["name"] == name)
        lock = {"package": [], "patch": {"unused": [pkg]}}
        with self.assertRaisesRegex(ValueError, "Missing packages.*waterkit-audio"):
            verify_lock(lock, self.kit, self.ui, self.members, {name})

    def test_framework_sources(self):
        app = self.root / "browser-app"
        framework = tomllib.loads((app / "Water.toml").read_text())["framework"]
        lock = (app / "Water.lock").read_bytes()
        manifest = tomllib.loads((self.root / "Cargo.toml").read_text())
        patches = manifest["patch"]["crates-io"]
        with self.assertRaisesRegex(ValueError, "Water.toml disagrees"):
            verify_framework(framework | {"revision": "0" * 40}, lock, self.ui, patches)
        with self.assertRaisesRegex(ValueError, "Water.lock digest"):
            verify_framework(framework, lock + b"\n", self.ui, patches)
        with self.assertRaisesRegex(ValueError, "waterui: .*Cargo.toml"):
            verify_framework(framework, lock, self.ui, patches | {"waterui": {}})
        for section in (framework["packages"], framework["patches"]["crates-io"]):
            original = section["waterui"]
            section["waterui"] = original | {"rev": "0" * 40}
            with self.assertRaisesRegex(ValueError, "waterui: .*Water.toml"):
                verify_framework(framework, lock, self.ui, patches)
            section["waterui"] = original

    def test_companion_seed_keeps_production_requirements(self):
        certs = next(
            p for p in self.lock["package"] if p["name"] == "rustls-native-certs"
        )
        dep = {
            "name": certs["name"],
            "source": certs["source"],
            "kind": None,
            "req": "=0.8.4",
        }
        network = {"name": "network", "dependencies": [dep]}
        app = {
            "name": "app",
            "dependencies": [
                {
                    "name": "network",
                    "path": "network",
                    "kind": None,
                    "req": "*",
                    "source": None,
                }
            ],
        }
        seed = [certs | {"version": "0.8.5"}]
        with self.assertRaisesRegex(ValueError, "network requires rustls-native-certs"):
            verify_build_requirements([app, network], "app", seed)
        for change in ({"kind": "dev"}, {"req": "=0.9.0"}, {"req": "=0.8.5"}):
            with self.subTest(change=change):
                network["dependencies"] = [dep | change]
                verify_build_requirements([app, network], "app", seed)

    def test_backend_only_source(self):
        camera = {"name": "waterkit-camera", "version": self.kit[0]["version"]}
        lock = {"package": [], "patch": {"unused": [camera]}}
        with self.assertRaisesRegex(ValueError, "waterkit-camera"):
            verify_lock(lock, self.kit, self.ui, self.members, set())


if __name__ == "__main__":
    unittest.main()
