from __future__ import annotations

import argparse
import csv
import os
import sys
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any
from xml.etree import ElementTree


BUCKET = "prd-tnm"
PREFIX = "StagedProducts/Hydrography/WBD/HU2/GPKG/"
S3_ROOT = f"https://{BUCKET}.s3.amazonaws.com/"
LIST_URL = f"{S3_ROOT}?list-type=2&prefix={urllib.parse.quote(PREFIX, safe='/')}"
DOWNLOAD_SUFFIXES = (".gpkg", ".zip")


def _utc_now() -> str:
    return datetime.utcnow().isoformat(timespec="seconds") + "Z"


def _text(element: ElementTree.Element, name: str) -> str:
    child = element.find(f"{{*}}{name}")
    return "" if child is None or child.text is None else child.text


def _list_s3_objects(prefix: str) -> list[dict[str, Any]]:
    objects: list[dict[str, Any]] = []
    token: str | None = None
    while True:
        url = LIST_URL
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token)
        with urllib.request.urlopen(url, timeout=60) as response:
            payload = response.read()
        root = ElementTree.fromstring(payload)
        for item in root.findall(".//{*}Contents"):
            key = _text(item, "Key")
            if not key.startswith(prefix):
                continue
            if key.lower().endswith(DOWNLOAD_SUFFIXES):
                objects.append({
                    "key": key,
                    "size": int(_text(item, "Size") or "0"),
                    "last_modified": _text(item, "LastModified"),
                    "source_url": S3_ROOT + urllib.parse.quote(key, safe="/"),
                })
        truncated = (_text(root, "IsTruncated") or "").lower() == "true"
        token = _text(root, "NextContinuationToken")
        if not truncated or not token:
            break
    return objects


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with urllib.request.urlopen(url, timeout=120) as response, tmp.open("wb") as fp:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            fp.write(chunk)
    os.replace(tmp, dest)


def _extract_zip(path: Path, output_dir: Path, overwrite: bool) -> list[Path]:
    extracted: list[Path] = []
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            if member.is_dir() or not member.filename.lower().endswith(".gpkg"):
                continue
            dest = output_dir / Path(member.filename).name
            if dest.exists() and not overwrite:
                extracted.append(dest)
                continue
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            with archive.open(member) as src, tmp.open("wb") as fp:
                while True:
                    chunk = src.read(1024 * 1024)
                    if not chunk:
                        break
                    fp.write(chunk)
            os.replace(tmp, dest)
            extracted.append(dest)
    return extracted


def _write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "key",
        "source_url",
        "local_path",
        "size_bytes",
        "remote_size_bytes",
        "status",
        "downloaded_at",
        "last_modified",
        "extracted_paths",
    ]
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("data/external/wbd_hu2"))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        candidates = _list_s3_objects(PREFIX)
    except Exception as exc:
        print(f"failed to list S3 objects: {exc}", file=sys.stderr)
        raise

    rows = []
    downloaded = 0
    skipped = 0
    extracted_paths: list[Path] = []
    total_size = 0
    for obj in candidates:
        dest = args.output_dir / Path(obj["key"]).name
        existing_complete = dest.exists() and dest.stat().st_size == int(obj["size"])
        status = "skipped"
        if args.overwrite or not existing_complete:
            _download(str(obj["source_url"]), dest)
            downloaded += 1
            status = "downloaded"
        else:
            skipped += 1
        extracted = []
        if dest.suffix.lower() == ".zip":
            extracted = _extract_zip(dest, args.output_dir, args.overwrite)
            extracted_paths.extend(extracted)
        elif dest.suffix.lower() == ".gpkg":
            extracted_paths.append(dest)
        total_size += dest.stat().st_size if dest.exists() else 0
        rows.append({
            "key": obj["key"],
            "source_url": obj["source_url"],
            "local_path": str(dest),
            "size_bytes": dest.stat().st_size if dest.exists() else "",
            "remote_size_bytes": obj["size"],
            "status": status,
            "downloaded_at": _utc_now() if status == "downloaded" else "",
            "last_modified": obj["last_modified"],
            "extracted_paths": ";".join(str(path) for path in extracted),
        })

    manifest = args.output_dir / "download_manifest.csv"
    _write_manifest(manifest, rows)
    print(f"candidate_files={len(candidates)}")
    print(f"downloaded={downloaded}")
    print(f"skipped={skipped}")
    print("extracted_gpkg_paths=" + ";".join(str(path) for path in sorted(set(extracted_paths))))
    print(f"total_size_bytes={total_size}")
    print(f"manifest={manifest}")


if __name__ == "__main__":
    main()
