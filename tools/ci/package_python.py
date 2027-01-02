#!/usr/bin/env python3
"""Build platform-tagged simvec Python wheels with an embedded libsimvec.

Unlike a pure-Python wheel, each output wheel contains exactly one prebuilt
native library under ``simvec/_native/<platform-key>/`` and carries the
matching platform tag (manylinux/macOS/Windows). The wheel is assembled with
the standard library only so the packaging job needs no build backend.

Usage:
    tools/ci/package_python.py [platform-key ...]
    tools/ci/package_python.py --artifacts-dir dist/native --out-dir dist/packages/python
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import os
import re
import sys
import zipfile
from pathlib import Path

CI_DIR = Path(__file__).resolve().parent
REPO_ROOT = CI_DIR.parents[1]
PY_ROOT = REPO_ROOT / "bindings" / "python"
PKG_ROOT = PY_ROOT / "simvec"
ZIP_DATE = (2020, 1, 1, 0, 0, 0)


def read_version() -> str:
    text = (PY_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'(?m)^version\s*=\s*"([^"]+)"', text)
    if not match:
        raise SystemExit("version not found in bindings/python/pyproject.toml")
    return match.group(1)


def read_metadata(path: Path) -> dict[str, str]:
    data: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            data[key.strip()] = value.strip()
    return data


def record_hash(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    return "sha256=" + base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def package_files() -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for path in sorted(PKG_ROOT.rglob("*")):
        if path.is_dir():
            continue
        rel = path.relative_to(PY_ROOT)
        if "__pycache__" in rel.parts or path.suffix in (".pyc", ".pyo"):
            continue
        if rel.parts[:2] == ("simvec", "_native"):
            # Never package a stale staged native directory.
            continue
        files[rel.as_posix()] = path.read_bytes()
    return files


def build_wheel(platform_dir: Path, out_dir: Path, version: str) -> Path:
    metadata = read_metadata(platform_dir / "metadata.env")
    platform_key = metadata.get("platform", platform_dir.name)
    lib_name = metadata.get("lib_name")
    wheel_tag = metadata.get("wheel_tag")
    if not lib_name or not wheel_tag:
        raise SystemExit(f"incomplete metadata in {platform_dir / 'metadata.env'}")
    lib_path = platform_dir / lib_name
    if not lib_path.is_file():
        raise SystemExit(f"native library missing: {lib_path}")

    files = package_files()
    native_arcname = f"simvec/_native/{platform_key}/{lib_name}"
    files[native_arcname] = lib_path.read_bytes()

    dist_info = f"simvec-{version}.dist-info"
    readme = (PY_ROOT / "README.md").read_text(encoding="utf-8")
    wheel_metadata = (
        "Metadata-Version: 2.1\n"
        "Name: simvec\n"
        f"Version: {version}\n"
        f"Summary: Python ctypes binding for the simvec local vector engine "
        f"(bundled {platform_key} native library)\n"
        "License: Apache-2.0\n"
        "Requires-Python: >=3.9\n"
        "Description-Content-Type: text/markdown\n"
        "\n"
        f"{readme}"
    )
    wheel_meta = (
        "Wheel-Version: 1.0\n"
        "Generator: simvec-tools-ci\n"
        "Root-Is-Purelib: false\n"
        f"Tag: py3-none-{wheel_tag}\n"
    )
    files[f"{dist_info}/METADATA"] = wheel_metadata.encode("utf-8")
    files[f"{dist_info}/WHEEL"] = wheel_meta.encode("utf-8")

    record_lines = []
    for arcname in sorted(files):
        data = files[arcname]
        record_lines.append(f"{arcname},{record_hash(data)},{len(data)}")
    record_lines.append(f"{dist_info}/RECORD,,")
    record_bytes = ("\n".join(record_lines) + "\n").encode("utf-8")

    out_dir.mkdir(parents=True, exist_ok=True)
    wheel_path = out_dir / f"simvec-{version}-py3-none-{wheel_tag}.whl"
    temp_path = wheel_path.with_name(wheel_path.name + ".tmp")
    with zipfile.ZipFile(temp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname in sorted(files):
            info = zipfile.ZipInfo(arcname, date_time=ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (0o644 & 0xFFFF) << 16
            zf.writestr(info, files[arcname])
        info = zipfile.ZipInfo(f"{dist_info}/RECORD", date_time=ZIP_DATE)
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = (0o644 & 0xFFFF) << 16
        zf.writestr(info, record_bytes)
    os.replace(temp_path, wheel_path)
    return wheel_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("platforms", nargs="*", help="platform keys (default: all staged)")
    parser.add_argument("--artifacts-dir", type=Path, default=REPO_ROOT / "dist" / "native")
    parser.add_argument(
        "--out-dir", type=Path, default=REPO_ROOT / "dist" / "packages" / "python"
    )
    args = parser.parse_args()

    version = read_version()
    available = sorted(
        p.name for p in args.artifacts_dir.iterdir()
        if p.is_dir() and (p / "metadata.env").is_file()
    ) if args.artifacts_dir.is_dir() else []
    platforms = args.platforms or available
    if not platforms:
        raise SystemExit(f"no staged native artifacts under {args.artifacts_dir}")

    for key in platforms:
        platform_dir = args.artifacts_dir / key
        wheel = build_wheel(platform_dir, args.out_dir, version)
        print(wheel)
    return 0


if __name__ == "__main__":
    sys.exit(main())
