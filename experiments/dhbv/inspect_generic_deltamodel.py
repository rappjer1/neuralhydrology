"""Inspect the local generic_deltamodel checkout for dHBV integration.

This script is intentionally read-only. It reports the external checkout
metadata, expected notebook/config paths, and whether local CAMELS data already
contains the dMG preprocessed files used by the dHBV notebooks.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXTERNAL = ROOT / "external" / "generic_deltamodel"
DEFAULT_DATA_ROOT = ROOT / "data"

NOTEBOOKS = [
    "example/hydrology/example_dhbv.ipynb",
    "example/hydrology/example_dhbv_1_1p.ipynb",
    "example/hydrology/example_lstm.ipynb",
]

CONFIGS = [
    "example/conf/config_dhbv.yaml",
    "example/conf/observations/camels_531.yaml",
    "example/conf/observations/camels_671.yaml",
]


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _exists(paths: list[Path]) -> dict[str, bool]:
    return {str(path.relative_to(ROOT)): path.exists() for path in paths}


def inspect(external: Path, data_root: Path) -> dict[str, object]:
    notebook_paths = [external / path for path in NOTEBOOKS]
    config_paths = [external / path for path in CONFIGS]
    dgm_data_candidates = [
        data_root / "camels_daymetv2",
        data_root / "gage_id.npy",
        data_root / "531sub_id.txt",
    ]

    payload: dict[str, object] = {
        "external_repo": str(external.relative_to(ROOT)),
        "external_exists": external.exists(),
        "data_root": str(data_root.relative_to(ROOT)),
        "data_root_exists": data_root.exists(),
        "notebooks": _exists(notebook_paths),
        "configs": _exists(config_paths),
        "dmg_data_candidates": _exists(dgm_data_candidates),
    }

    if external.exists():
        payload["remote"] = _git(external, "remote", "get-url", "origin")
        payload["commit"] = _git(external, "rev-parse", "HEAD")

    hydrology_readme = external / "example" / "hydrology" / "README.md"
    if hydrology_readme.exists():
        payload["hydrology_readme"] = str(hydrology_readme.relative_to(ROOT))

    local_raw_root = (
        data_root
        / "basin_timeseries_v1p2_metForcing_obsFlow"
        / "basin_dataset_public_v1p2"
    )
    payload["local_camels_raw_root"] = {
        "path": str(local_raw_root.relative_to(ROOT)),
        "exists": local_raw_root.exists(),
        "daymet_dir": (local_raw_root / "basin_mean_forcing" / "daymet").exists(),
        "streamflow_dir": (local_raw_root / "usgs_streamflow").exists(),
        "attributes_link": (local_raw_root / "camels_attributes_v2.0").exists(),
    }
    payload["local_camels_attributes"] = {
        "path": str((data_root / "camels_attributes_v2.0").relative_to(ROOT)),
        "exists": (data_root / "camels_attributes_v2.0").exists(),
    }
    payload["local_daymet_model_output"] = {
        "path": str(
            (data_root / "basin_timeseries_v1p2_modelOutput_daymet").relative_to(ROOT)
        ),
        "exists": (data_root / "basin_timeseries_v1p2_modelOutput_daymet").exists(),
    }
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external", type=Path, default=DEFAULT_EXTERNAL)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    args = parser.parse_args()

    payload = inspect(args.external.resolve(), args.data_root.resolve())
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
