"""Download and verify the MHPI/dMG CAMELS bundle for dHBV smoke tests.

The dHBV 1.0 notebook and dMG observation config reference this AWS bundle:
https://mhpi-spatial.s3.us-east-2.amazonaws.com/mhpi-release/data/1-camels.zip

The script downloads into ``data/external/dmg_camels/``, extracts the archive,
verifies the three files expected by the dMG hydrology configs, and writes a
small manifest CSV. It does not modify the raw NeuralHydrology CAMELS data.
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_URL = "https://mhpi-spatial.s3.us-east-2.amazonaws.com/mhpi-release/data/1-camels.zip"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "external" / "dmg_camels"
ARCHIVE_NAME = "1-camels.zip"
EXPECTED_NAMES = ("camels_daymetv2", "gage_id.npy", "531sub_id.txt")


@dataclass(frozen=True)
class BundlePaths:
    root: Path
    camels_daymetv2: Path
    gage_id: Path
    subset_531: Path

    def as_rows(self) -> list[dict[str, str]]:
        return [
            _manifest_row("bundle_root", self.root),
            _manifest_row("camels_daymetv2", self.camels_daymetv2),
            _manifest_row("gage_id.npy", self.gage_id),
            _manifest_row("531sub_id.txt", self.subset_531),
        ]


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _manifest_row(kind: str, path: Path, status: str = "") -> dict[str, str]:
    return {
        "kind": kind,
        "path": _relative(path),
        "exists": str(path.exists()),
        "size_bytes": str(path.stat().st_size if path.exists() and path.is_file() else ""),
        "status": status,
    }


def _safe_extract(zip_path: Path, output_dir: Path) -> None:
    output_dir_resolved = output_dir.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            target = (output_dir / member.filename).resolve()
            if output_dir_resolved not in target.parents and target != output_dir_resolved:
                raise ValueError(f"Unsafe zip member path: {member.filename}")
        archive.extractall(output_dir)


def _first_existing(root: Path, name: str) -> Path | None:
    direct = root / name
    if direct.exists():
        return direct
    matches = sorted(root.rglob(name), key=lambda value: (len(value.parts), str(value)))
    return matches[0] if matches else None


def find_bundle(output_dir: Path) -> BundlePaths | None:
    paths = {name: _first_existing(output_dir, name) for name in EXPECTED_NAMES}
    if not all(paths.values()):
        return None
    roots = [path.parent for path in paths.values() if path is not None]
    common_root = roots[0]
    for candidate in roots[1:]:
        if candidate != common_root:
            common_root = output_dir
            break
    return BundlePaths(
        root=common_root,
        camels_daymetv2=paths["camels_daymetv2"],
        gage_id=paths["gage_id.npy"],
        subset_531=paths["531sub_id.txt"],
    )


def _content_length(url: str) -> int | None:
    try:
        request = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(request, timeout=30) as response:
            value = response.headers.get("Content-Length")
            return int(value) if value else None
    except Exception:
        return None


def _download(url: str, zip_path: Path) -> None:
    tmp_path = zip_path.with_suffix(zip_path.suffix + ".part")
    expected_bytes = _content_length(url)
    downloaded = 0
    started = time.time()
    with urllib.request.urlopen(url, timeout=60) as response, tmp_path.open("wb") as fp:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            fp.write(chunk)
            downloaded += len(chunk)
            if expected_bytes:
                pct = downloaded / expected_bytes * 100.0
                elapsed = max(time.time() - started, 1.0)
                mb_s = downloaded / 1024 / 1024 / elapsed
                print(f"downloaded {downloaded / 1024 / 1024:.1f} MiB ({pct:.1f}%, {mb_s:.1f} MiB/s)", flush=True)
            elif downloaded % (100 * 1024 * 1024) < len(chunk):
                print(f"downloaded {downloaded / 1024 / 1024:.1f} MiB", flush=True)
    os.replace(tmp_path, zip_path)


def _write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=["kind", "path", "exists", "size_bytes", "status"])
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp_path, path)


def download_and_verify(url: str, output_dir: Path, force: bool = False) -> BundlePaths:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "download_manifest.csv"
    zip_path = output_dir / ARCHIVE_NAME

    existing = find_bundle(output_dir)
    if existing is not None and not force:
        rows = [
            {
                "kind": "source_url",
                "path": url,
                "exists": "True",
                "size_bytes": "",
                "status": "skipped_existing_complete_bundle",
            },
            _manifest_row("archive", zip_path, "present" if zip_path.exists() else "not_required"),
            *existing.as_rows(),
        ]
        _write_manifest(manifest_path, rows)
        print(f"complete bundle already present: {_relative(existing.root)}")
        print(f"manifest: {_relative(manifest_path)}")
        return existing

    if force and output_dir.exists():
        print(f"force enabled; removing extracted files under {_relative(output_dir)}")
        for child in output_dir.iterdir():
            if child.name in {ARCHIVE_NAME, ARCHIVE_NAME + ".part", "download_manifest.csv"}:
                continue
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()

    if not zip_path.exists() or force:
        print(f"downloading {url}")
        _download(url, zip_path)
    elif not zipfile.is_zipfile(zip_path):
        print(f"existing archive is invalid; re-downloading {_relative(zip_path)}")
        zip_path.unlink()
        _download(url, zip_path)
    else:
        print(f"archive already present: {_relative(zip_path)}")

    if not zipfile.is_zipfile(zip_path):
        raise ValueError(f"Downloaded file is not a valid zip archive: {_relative(zip_path)}")

    print(f"extracting {_relative(zip_path)}")
    _safe_extract(zip_path, output_dir)

    bundle = find_bundle(output_dir)
    rows = [
        {
            "kind": "source_url",
            "path": url,
            "exists": "True",
            "size_bytes": "",
            "status": "downloaded_or_verified",
        },
        _manifest_row("archive", zip_path, "valid_zip"),
    ]
    if bundle is None:
        for expected in EXPECTED_NAMES:
            candidate = _first_existing(output_dir, expected)
            rows.append(_manifest_row(expected, candidate or output_dir / expected, "missing"))
        _write_manifest(manifest_path, rows)
        missing = ", ".join(name for name in EXPECTED_NAMES if _first_existing(output_dir, name) is None)
        raise FileNotFoundError(f"Expected dMG CAMELS files missing after extraction: {missing}")

    rows.extend(bundle.as_rows())
    _write_manifest(manifest_path, rows)
    print(f"verified bundle root: {_relative(bundle.root)}")
    print(f"manifest: {_relative(manifest_path)}")
    return bundle


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--force", action="store_true", help="Redownload and re-extract even if files exist.")
    args = parser.parse_args()

    try:
        bundle = download_and_verify(args.url, args.output_dir.resolve(), force=args.force)
    except Exception as exc:
        print(f"download_dmg_camels failed: {exc}", file=sys.stderr)
        return 1

    print("expected files:")
    print(f"  camels_daymetv2: {_relative(bundle.camels_daymetv2)}")
    print(f"  gage_id.npy: {_relative(bundle.gage_id)}")
    print(f"  531sub_id.txt: {_relative(bundle.subset_531)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
