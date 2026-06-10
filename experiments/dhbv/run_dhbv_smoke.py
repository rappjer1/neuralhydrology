"""Run a minimal dHBV 1.0 data-loading and forward-pass smoke.

The script uses the local dMG CAMELS bundle under ``data/external/dmg_camels``
and writes only under ``experiments/results/dhbv/smoke``. It does not write to
the rating-curve prediction cache and does not train a model.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_REPO = ROOT / "external" / "generic_deltamodel"
DEFAULT_BUNDLE_ROOT = ROOT / "data" / "external" / "dmg_camels"
DEFAULT_OUTPUT_DIR = ROOT / "experiments" / "results" / "dhbv" / "smoke"
CONFIG_DIR = EXTERNAL_REPO / "example" / "conf"
CONFIG_NAME = "config_dhbv"
CONFIG_PATH = CONFIG_DIR / f"{CONFIG_NAME}.yaml"
EXPECTED_NAMES = ("camels_daymetv2", "gage_id.npy", "531sub_id.txt")


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _missing_packages() -> list[str]:
    required = {
        "torch": "torch",
        "hydra": "hydra-core",
        "omegaconf": "omegaconf",
        "pydantic": "pydantic",
        "zarr": "zarr",
        "kan": "pykan",
        "hydrodl2": "hydrodl2",
        "dmg": "dmg",
    }
    missing = []
    for module, package in required.items():
        if module == "dmg":
            source_path = EXTERNAL_REPO / "src"
            if source_path.exists() and str(source_path) not in sys.path:
                sys.path.insert(0, str(source_path))
        if importlib.util.find_spec(module) is None:
            missing.append(package)
    return sorted(set(missing))


def _print_environment_commands() -> None:
    print("Required dHBV dependencies are missing.")
    print("Do not install into nh_quantum unless explicitly approved.")
    print("Recommended separate-environment commands:")
    print(r"  mamba create -p R:\Code\Envs\dhbv_generic python=3.10 -y")
    print(r"  mamba activate R:\Code\Envs\dhbv_generic")
    print("  python -m pip install --upgrade pip")
    print(
        r'  python -m pip install -e "R:\Code\quantum\neuralhydrology\external\generic_deltamodel[hydrodl2]"'
    )
    print("  python -m pip check")


def _first_existing(root: Path, name: str) -> Path | None:
    direct = root / name
    if direct.exists():
        return direct
    matches = sorted(root.rglob(name), key=lambda value: (len(value.parts), str(value)))
    return matches[0] if matches else None


def find_bundle(bundle_root: Path) -> dict[str, Path]:
    paths = {name: _first_existing(bundle_root, name) for name in EXPECTED_NAMES}
    missing = [name for name, path in paths.items() if path is None]
    if missing:
        raise FileNotFoundError(
            "Missing expected dMG CAMELS files under "
            f"{_relative(bundle_root)}: {', '.join(missing)}"
        )
    return {
        "camels_daymetv2": paths["camels_daymetv2"],
        "gage_id": paths["gage_id.npy"],
        "subset_531": paths["531sub_id.txt"],
    }


def _load_subset_values(path: Path) -> list[int]:
    text = path.read_text(encoding="utf-8").strip()
    try:
        values = json.loads(text)
    except json.JSONDecodeError:
        values = [item.strip().strip(",") for item in text.strip("[]").replace("\n", ",").split(",")]
    return [int(value) for value in values if str(value).strip()]


def _format_basin(value: Any) -> str:
    try:
        return f"{int(value):08d}"
    except (TypeError, ValueError):
        return str(value)


def _write_small_subset(source_subset: Path, output_dir: Path, basin_count: int) -> tuple[Path, list[int]]:
    selected = _load_subset_values(source_subset)[:basin_count]
    if not selected:
        raise ValueError(f"No basin IDs found in {_relative(source_subset)}")
    output_dir.mkdir(parents=True, exist_ok=True)
    subset_path = output_dir / f"dhbv_smoke_subset_{len(selected)}.json"
    tmp_path = subset_path.with_suffix(subset_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, subset_path)
    return subset_path, selected


def _date_range(config: dict[str, Any]) -> pd.DatetimeIndex:
    sim = config["sim"]
    return pd.date_range(
        pd.to_datetime(sim["start_time"], format="%Y/%m/%d"),
        pd.to_datetime(sim["end_time"], format="%Y/%m/%d"),
        freq="D",
    )


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _flatten_by_basin(values: np.ndarray, basin_ids: list[str], dates: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if values.ndim == 3:
        values = values[:, :, 0]
    basin_col: list[str] = []
    date_col: list[str] = []
    sample_index: list[int] = []
    flattened: list[float] = []
    for basin_idx, basin in enumerate(basin_ids):
        series = values[:, basin_idx]
        for idx, value in enumerate(series):
            basin_col.append(basin)
            date_col.append(str(dates[idx].date()))
            sample_index.append(idx)
            flattened.append(float(value))
    return (
        np.asarray(basin_col, dtype="<U16"),
        np.asarray(date_col, dtype="<U16"),
        np.asarray(sample_index, dtype=np.int64),
        np.asarray(flattened, dtype=np.float64),
    )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def _configure(bundle: dict[str, Path], subset_path: Path, output_dir: Path, *, cpu: bool, full_period: bool) -> dict[str, Any]:
    source_path = EXTERNAL_REPO / "src"
    for path in (str(source_path),):
        if path not in sys.path:
            sys.path.insert(0, path)

    import hydra
    from omegaconf import OmegaConf

    from dmg.core.utils import initialize_config

    config_dir = CONFIG_DIR.resolve()
    print(f"resolved CONFIG_DIR: {config_dir}")
    assert config_dir.exists(), f"CONFIG_DIR does not exist: {config_dir}"

    with hydra.initialize_config_dir(config_dir=str(config_dir), version_base=None):
        raw_config = hydra.compose(config_name=CONFIG_NAME)

    OmegaConf.update(raw_config, "mode", "sim", merge=False)
    OmegaConf.update(raw_config, "output_dir", str(output_dir), merge=False, force_add=True)
    OmegaConf.update(raw_config, "model_dir", str(output_dir / "model"), merge=False, force_add=True)
    OmegaConf.update(raw_config, "plot_dir", str(output_dir / "plot"), merge=False, force_add=True)
    OmegaConf.update(raw_config, "sim_dir", str(output_dir / "sim"), merge=False, force_add=True)
    OmegaConf.update(raw_config, "observations.data_path", str(bundle["camels_daymetv2"]), merge=False)
    OmegaConf.update(raw_config, "observations.gage_info", str(bundle["gage_id"]), merge=False)
    OmegaConf.update(raw_config, "observations.subset_path", str(subset_path), merge=False)
    OmegaConf.update(raw_config, "test.test_epoch", 0, merge=False)
    OmegaConf.update(raw_config, "sim.batch_size", min(int(raw_config.sim.batch_size), 5), merge=False)

    if not full_period:
        OmegaConf.update(raw_config, "sim.start_time", "1989/10/01", merge=False)
        OmegaConf.update(raw_config, "sim.end_time", "1991/09/30", merge=False)

    if cpu:
        OmegaConf.update(raw_config, "device", "cpu", merge=False)
        OmegaConf.update(raw_config, "gpu_id", 0, merge=False)
        OmegaConf.update(raw_config, "model.nn.name", "LstmModel", merge=False)

    config = initialize_config(raw_config, make_dirs=False)

    for directory_key in ("output_dir", "model_dir", "plot_dir", "sim_dir"):
        Path(config[directory_key]).mkdir(parents=True, exist_ok=True)
    return config


def run_smoke(args: argparse.Namespace) -> int:
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    bundle = find_bundle(args.bundle_root.resolve())
    subset_path, selected_raw = _write_small_subset(bundle["subset_531"], output_dir, args.basin_count)
    selected_basins = [_format_basin(value) for value in selected_raw]
    print("selected basins: " + ", ".join(selected_basins))

    missing = _missing_packages()
    if missing:
        print("missing packages: " + ", ".join(missing))
        _print_environment_commands()
        _write_json(
            output_dir / "dhbv_smoke_status.json",
            {
                "status": "blocked_missing_dependencies",
                "missing_packages": missing,
                "bundle": {key: _relative(path) for key, path in bundle.items()},
                "subset_path": _relative(subset_path),
                "basin_ids": selected_basins,
                "output_dir": _relative(output_dir),
            },
        )
        return 2

    config = _configure(bundle, subset_path, output_dir, cpu=not args.cuda, full_period=args.full_period)

    from dmg.core.data.loaders import HydroLoader

    print("loading dMG HydroLoader dataset")
    loader = HydroLoader(config, test_split=False, overwrite=args.overwrite_norm_stats)
    dataset = loader.dataset
    shapes = {
        key: list(value.shape)
        for key, value in dataset.items()
        if hasattr(value, "shape")
    }
    date_range = _date_range(config)
    warmup = int(config["model"].get("warmup") or 0)
    target = _to_numpy(dataset["target"])
    observed_after_warmup = target[warmup:, :, 0] if target.ndim == 3 else target[warmup:, :]
    summary = {
        "status": "data_loaded",
        "bundle": {key: _relative(path) for key, path in bundle.items()},
        "subset_path": _relative(subset_path),
        "basin_ids": selected_basins,
        "config_path": _relative(CONFIG_PATH),
        "device": config["device"],
        "nn_model": config["model"]["nn"]["name"],
        "target_unit": config["observations"]["target_unit"],
        "output_unit": config["model"]["output_unit"],
        "sim_start": str(date_range[0].date()),
        "sim_end": str(date_range[-1].date()),
        "warmup_days": warmup,
        "prediction_start_after_warmup": str(date_range[warmup].date()) if len(date_range) > warmup else "",
        "prediction_end_after_warmup": str(date_range[-1].date()) if len(date_range) > warmup else "",
        "sample_count_after_warmup": int(max(0, len(date_range) - warmup) * len(selected_basins)),
        "tensor_shapes": shapes,
        "observed_q_mm_d_min_after_warmup": float(np.nanmin(observed_after_warmup)),
        "observed_q_mm_d_max_after_warmup": float(np.nanmax(observed_after_warmup)),
        "forward_attempted": False,
        "forward_completed": False,
    }
    _write_json(output_dir / "dhbv_smoke_data_summary.json", summary)
    _write_json(output_dir / "dhbv_smoke_status.json", summary)

    print("tensor shapes:")
    for key, shape in shapes.items():
        print(f"  {key}: {shape}")
    print(f"date range: {summary['sim_start']} to {summary['sim_end']}")
    print(
        "observed streamflow after warmup (mm/day): "
        f"{summary['observed_q_mm_d_min_after_warmup']:.6g} to {summary['observed_q_mm_d_max_after_warmup']:.6g}"
    )

    if args.data_only:
        print("data-only smoke requested; skipping forward pass")
        return 0

    import torch
    from dmg.models.delta_models import DplModel

    print("running one untrained dHBV 1.0 forward pass for smoke validation")
    summary["forward_attempted"] = True
    model = DplModel(phy_model_name="Hbv", config=config["model"], device=config["device"])
    model.eval()
    with torch.no_grad():
        output = model(dataset)
    streamflow = _to_numpy(output["streamflow"])
    summary["forward_completed"] = True
    summary["status"] = "forward_completed"
    summary["predicted_q_mm_d_min"] = float(np.nanmin(streamflow))
    summary["predicted_q_mm_d_max"] = float(np.nanmax(streamflow))
    summary["prediction_shape"] = list(streamflow.shape)
    _write_json(output_dir / "dhbv_smoke_forward_summary.json", summary)
    _write_json(output_dir / "dhbv_smoke_data_summary.json", summary)
    _write_json(output_dir / "dhbv_smoke_status.json", summary)

    pred_dates = date_range[warmup : warmup + streamflow.shape[0]]
    observed_aligned = observed_after_warmup[: streamflow.shape[0], :]
    basin_col, date_col, sample_index, observed_flat = _flatten_by_basin(observed_aligned, selected_basins, pred_dates)
    _, _, _, pred_flat = _flatten_by_basin(streamflow, selected_basins, pred_dates)
    finite_prediction = np.isfinite(pred_flat)
    npz_path = output_dir / "dhbv_smoke_predictions.npz"
    tmp_path = npz_path.with_suffix(npz_path.suffix + ".tmp")
    with tmp_path.open("wb") as fp:
        np.savez_compressed(
            fp,
            basin_id=basin_col,
            sample_index_within_basin=sample_index,
            date=date_col,
            observed_q_mm_d=observed_flat,
            qsim_mm_d=pred_flat,
            q050=pred_flat,
            finite_observed=np.isfinite(observed_flat),
            finite_prediction=finite_prediction,
        )
    os.replace(tmp_path, npz_path)
    print(
        "predicted streamflow smoke output (mm/day): "
        f"{summary['predicted_q_mm_d_min']:.6g} to {summary['predicted_q_mm_d_max']:.6g}"
    )
    print(f"wrote smoke predictions: {_relative(npz_path)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, default=DEFAULT_BUNDLE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--basin-count", type=int, default=5)
    parser.add_argument("--data-only", action="store_true")
    parser.add_argument("--cuda", action="store_true", help="Use config CUDA/CudnnLstmModel path instead of CPU/LstmModel smoke.")
    parser.add_argument("--full-period", action="store_true", help="Use the full dHBV config sim period instead of a 2-year smoke period.")
    parser.add_argument("--overwrite-norm-stats", action="store_true")
    args = parser.parse_args()

    if args.basin_count < 1 or args.basin_count > 5:
        print("--basin-count must be between 1 and 5", file=sys.stderr)
        return 1
    try:
        return run_smoke(args)
    except Exception as exc:
        print(f"run_dhbv_smoke failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
