#!/usr/bin/env python
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import sys
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import urllib.request


ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT / "assets" / "3d"
VENDOR_DIR = ROOT / "web" / "vendor"


def _download(url: str) -> bytes:
    with urllib.request.urlopen(url) as r:
        return r.read()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def _extract_zip(data: bytes, dest: Path, subdir: Optional[str] = None) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        members = z.namelist()
        for m in members:
            if subdir and not m.startswith(subdir.rstrip("/") + "/"):
                continue
            z.extract(m, dest)


def _extract_tgz(data: bytes, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(mode="r:gz", fileobj=io.BytesIO(data)) as t:
        t.extractall(dest)


def fetch_three_vendor() -> None:
    # Pinned version of three.js; vendor minimal modules (core, controls, loaders)
    version = "0.161.0"
    base = f"https://unpkg.com/three@{version}/"
    files = {
        "build/three.module.js": "",
        "examples/jsm/controls/OrbitControls.js": "",
        "examples/jsm/loaders/GLTFLoader.js": "",
        "examples/jsm/loaders/RGBELoader.js": "",
        "examples/jsm/math/SimplexNoise.js": "",
    }
    for rel, _ in files.items():
        url = base + rel
        data = _download(url)
        out = VENDOR_DIR / "three" / rel
        _write(out, data)
    print(f"Vendored Three.js {version} under {VENDOR_DIR/'three'}")

    # es-module-shims for wider importmap support across browsers/automation
    try:
        shims_url = "https://unpkg.com/es-module-shims@1.10.0/dist/es-module-shims.js"
        data = _download(shims_url)
        _write(VENDOR_DIR / "es-module-shims.js", data)
        print("Vendored es-module-shims.js")
    except Exception as e:
        print(f"Warning: failed to download es-module-shims: {e}")


def fetch_kenney_nature() -> None:
    # Kenney Nature kit (CC0). We only need a subset; download once and keep.
    url = "https://kenney.nl/assets/nature-kit"
    # Kenney serves via HTML; mirror is not trivial. Provide fallback minimal shapes and instructions.
    # For automation, use a pre-hosted zip mirror known CC0: (community mirrors may change). As a safe default,
    # create placeholder low-poly cones/cylinders procedurally in the client if missing.
    print("Kenney Nature kit must be downloaded manually. See docs/ASSETS.md for the link.")
    print(f"If you provide NATURE_KIT_ZIP_PATH env var, this script will extract it to {ASSETS_DIR/'kenney_nature'}.")
    p = os.environ.get("NATURE_KIT_ZIP_PATH")
    if p and Path(p).exists():
        data = Path(p).read_bytes()
        out_dir = ASSETS_DIR / "kenney_nature"
        _extract_zip(data, out_dir)
        print("Extracted Kenney Nature kit.")


def fetch_ambientcg_ground() -> None:
    # AmbientCG Ground062 1K set (albedo/normal/roughness)
    base = "https://ambientcg.com/api/v2/downloads/file"
    # Direct file endpoints (subject to change). Provide stable fallbacks.
    files = [
        ("Ground062_1K-JPG_Color.jpg", "?name=Ground062&download=Ground062_1K-JPG_Color.jpg"),
        ("Ground062_1K-JPG_NormalDX.jpg", "?name=Ground062&download=Ground062_1K-JPG_NormalDX.jpg"),
        ("Ground062_1K-JPG_Roughness.jpg", "?name=Ground062&download=Ground062_1K-JPG_Roughness.jpg"),
    ]
    dest = ASSETS_DIR / "textures" / "ground062"
    for fname, q in files:
        try:
            data = _download(base + q)
            _write(dest / fname, data)
        except Exception as e:
            print(f"Warning: failed to download {fname}: {e}")


def fetch_polyhaven_hdr() -> None:
    # Poly Haven HDRI (CC0)
    url = "https://cdn.polyhaven.com/asset_img/hdris/kiara_1_dawn/kiara_1_dawn_4k.hdr?download=1"
    try:
        data = _download(url)
        _write(ASSETS_DIR / "hdr" / "kiara_1_dawn_4k.hdr", data)
    except Exception as e:
        print(f"Warning: failed to download HDRI: {e}")


def main(argv: list[str]) -> int:
    VENDOR_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    fetch_three_vendor()
    fetch_ambientcg_ground()
    fetch_polyhaven_hdr()
    fetch_kenney_nature()
    print("Assets/vendor fetch complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))


