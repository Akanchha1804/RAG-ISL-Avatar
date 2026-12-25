#!/usr/bin/env python3
"""Download and unpack a fine-tuned T5 checkpoint bundle.

Docker Compose mounts ``backend/models`` from disk, so no download is needed
there. This script exists for hosts (Render, a fresh VM) that cannot mount the
operator's local weights.

Supported bundles: ``.zip``, ``.tar.gz`` / ``.tgz``, or a direct directory
layout. The archive may contain the model files at its root or inside one
top-level directory; the directory containing ``config.json`` is used.

Example:
    python scripts/fetch_model_bundle.py \
        --url https://example.com/isl_gloss_t5.zip \
        --sha256 <hex> \
        --dest models/isl_gloss_t5
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path


def _temp_root() -> Path:
    """Keep the downloaded archive on the project drive, not the system drive."""
    configured = os.environ.get("ISL_TEMP_DIR")
    if configured:
        root = Path(configured).expanduser()
    else:
        base = Path(__file__).resolve().parents[2]
        # Inside the container the script sits at /app/scripts, so the second
        # parent is the filesystem root; use the container's writable temp.
        root = (Path(tempfile.gettempdir()) / "isl-bake-temp"
                if base.parent == base else base / ".bake-temp")
    root.mkdir(parents=True, exist_ok=True)
    return root


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_extract_zip(archive: Path, target: Path) -> None:
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            destination = (target / member.filename).resolve()
            if target.resolve() not in destination.parents and destination != target.resolve():
                raise RuntimeError(f"unsafe path in archive: {member.filename}")
        bundle.extractall(target)


def safe_extract_tar(archive: Path, target: Path) -> None:
    with tarfile.open(archive) as bundle:
        for member in bundle.getmembers():
            destination = (target / member.name).resolve()
            if target.resolve() not in destination.parents and destination != target.resolve():
                raise RuntimeError(f"unsafe path in archive: {member.name}")
        bundle.extractall(target)


def find_model_root(extracted: Path) -> Path:
    if (extracted / "config.json").is_file():
        return extracted
    matches = sorted(extracted.rglob("config.json"))
    if not matches:
        raise RuntimeError("bundle does not contain config.json")
    if len(matches) > 1:
        roots = {match.parent for match in matches}
        if len(roots) > 1:
            raise RuntimeError("bundle contains more than one model directory")
    return matches[0].parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--dest", required=True, type=Path)
    parser.add_argument("--sha256", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if (args.dest / "config.json").is_file() and not args.force:
        print(f"[models] already present: {args.dest}")
        return 0

    args.dest.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="isl-model-", dir=_temp_root()) as tmp:
        tmp_path = Path(tmp)
        archive = tmp_path / "bundle"
        print(f"[models] downloading {args.url}")
        request = urllib.request.Request(
            args.url, headers={"User-Agent": "isl-avatar-model-fetch/1.0"}
        )
        with urllib.request.urlopen(request, timeout=120) as response, archive.open("wb") as out:
            shutil.copyfileobj(response, out)

        if args.sha256:
            actual = sha256_file(archive)
            if actual.lower() != args.sha256.lower():
                print(f"[models] checksum mismatch: {actual}", file=sys.stderr)
                return 1
            print("[models] checksum verified")

        extracted = tmp_path / "extracted"
        extracted.mkdir()
        if zipfile.is_zipfile(archive):
            safe_extract_zip(archive, extracted)
        elif tarfile.is_tarfile(archive):
            safe_extract_tar(archive, extracted)
        else:
            raise RuntimeError("unsupported bundle format (expected zip or tar)")

        model_root = find_model_root(extracted)
        for item in model_root.iterdir():
            destination = args.dest / item.name
            if destination.is_dir():
                shutil.copytree(item, destination, dirs_exist_ok=True)
            else:
                shutil.copy2(item, destination)

    print(f"[models] installed to {args.dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
