"""Run a small dHBV 1.0 pretrained-inference smoke.

The script expects an extracted MHPI dHBV 1.0 model directory containing
``hbv_ep50.pt`` or ``hbv_ep100.pt`` and ``normalization_statistics.json``.
It writes only under experiments/results/dhbv/pretrained_smoke.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from run_dhbv_smoke import (
    CONFIG_DIR,
    CONFIG_NAME,
    CONFIG_PATH,
    DEFAULT_BUNDLE_ROOT,
    EXTERNAL_REPO,
    ROOT,
    _date_range,
    _flatten_by_basin,
    _format_basin,
    _missing_packages,
    _print_environment_commands,
    _relative,
    _to_numpy,
    _write_json,
    _write_small_subset,
    find_bundle,
)


DEFAULT_OUTPUT_DIR = ROOT / "experiments" / "results" / "dhbv" / "pretrained_smoke"
DEFAULT_ASSET_ROOTS = (
    ROOT / "data" / "external" / "dmg_pretrained",
    ROOT / "data" / "external" / "dmg_pretrained" / "2-dhbv",
    ROOT / "experiments" / "results" / "dhbv" / "pretrained_assets",
)
EXPECTED_CHECKPOINTS = ("hbv_ep50.pt", "hbv_ep100.pt")
EXPECTED_STATS = "normalization_statistics.json"


def squeeze_singleton_target_dim(arr: Any, name: str) -> np.ndarray:
    """Return an array with a trailing singleton target dimension removed."""
    value = np.asarray(arr)
    if value.ndim == 3 and value.shape[-1] == 1:
        value = value[..., 0]
    if value.ndim != 2:
        raise ValueError(f"{name} must be 2D after normalization, got shape {value.shape}")
    return value


def _find_asset_dir(explicit: Path | None) -> Path | None:
    roots = [explicit.resolve()] if explicit else [path.resolve() for path in DEFAULT_ASSET_ROOTS]
    for root in roots:
        if not root.exists():
            continue
        if (root / EXPECTED_STATS).exists() and any((root / name).exists() for name in EXPECTED_CHECKPOINTS):
            return root
        for stats in root.rglob(EXPECTED_STATS):
            if any((stats.parent / name).exists() for name in EXPECTED_CHECKPOINTS):
                return stats.parent
    return None


def _check_assets(asset_dir: Path, epoch: int) -> list[str]:
    missing = []
    if not (asset_dir / EXPECTED_STATS).exists():
        missing.append(EXPECTED_STATS)
    checkpoint = asset_dir / f"hbv_ep{epoch}.pt"
    if not checkpoint.exists():
        missing.append(checkpoint.name)
    return missing


def _configure(
    bundle: dict[str, Path],
    subset_path: Path,
    output_dir: Path,
    asset_dir: Path,
    *,
    epoch: int,
    full_period: bool,
    device: str,
) -> dict[str, Any]:
    source_path = EXTERNAL_REPO / "src"
    if str(source_path) not in sys.path:
        sys.path.insert(0, str(source_path))

    import hydra
    from omegaconf import OmegaConf

    from dmg.core.utils import initialize_config

    config_dir = CONFIG_DIR.resolve()
    print(f"resolved CONFIG_DIR: {config_dir}")
    assert config_dir.exists(), f"CONFIG_DIR does not exist: {config_dir}"

    with hydra.initialize_config_dir(config_dir=str(config_dir), version_base=None):
        raw_config = hydra.compose(config_name=CONFIG_NAME)

    OmegaConf.update(raw_config, "mode", "sim", merge=False)
    OmegaConf.update(raw_config, "device", device, merge=False)
    OmegaConf.update(raw_config, "gpu_id", 0, merge=False)
    OmegaConf.update(raw_config, "output_dir", str(output_dir), merge=False, force_add=True)
    OmegaConf.update(raw_config, "model_dir", str(asset_dir), merge=False, force_add=True)
    OmegaConf.update(raw_config, "plot_dir", str(output_dir / "plot"), merge=False, force_add=True)
    OmegaConf.update(raw_config, "sim_dir", str(output_dir / "sim"), merge=False, force_add=True)
    OmegaConf.update(raw_config, "observations.data_path", str(bundle["camels_daymetv2"]), merge=False)
    OmegaConf.update(raw_config, "observations.gage_info", str(bundle["gage_id"]), merge=False)
    OmegaConf.update(raw_config, "observations.subset_path", str(subset_path), merge=False)
    OmegaConf.update(raw_config, "test.test_epoch", epoch, merge=False)
    OmegaConf.update(raw_config, "sim.batch_size", 5, merge=False)

    if not full_period:
        OmegaConf.update(raw_config, "sim.start_time", "1989/10/01", merge=False)
        OmegaConf.update(raw_config, "sim.end_time", "1991/09/30", merge=False)

    config = initialize_config(raw_config, make_dirs=False)
    for directory_key in ("output_dir", "plot_dir", "sim_dir"):
        Path(config[directory_key]).mkdir(parents=True, exist_ok=True)
    return config


def _metrics(observed: np.ndarray, predicted: np.ndarray, basin_ids: list[str]) -> dict[str, float]:
    obs = squeeze_singleton_target_dim(observed, "observed").astype(np.float64)
    pred = squeeze_singleton_target_dim(predicted, "predicted").astype(np.float64)
    if obs.shape != pred.shape:
        raise ValueError(f"Observed and predicted shapes differ after normalization: {obs.shape} != {pred.shape}")
    valid = np.isfinite(obs) & np.isfinite(pred)
    obs_1d = obs[valid]
    pred_1d = pred[valid]
    if obs_1d.size == 0:
        return {"valid_samples": 0.0}
    residual = pred_1d - obs_1d
    denom = float(np.sum((obs_1d - np.mean(obs_1d)) ** 2))
    nse = np.nan if denom == 0 else 1.0 - float(np.sum(residual**2)) / denom
    mae = float(np.mean(np.abs(residual)))
    rmse = float(np.sqrt(np.mean(residual**2)))
    if obs_1d.size > 1 and np.std(obs_1d) > 0 and np.std(pred_1d) > 0:
        corr = float(np.corrcoef(obs_1d, pred_1d)[0, 1])
    else:
        corr = np.nan
    alpha = np.nan if np.std(obs_1d) == 0 else float(np.std(pred_1d) / np.std(obs_1d))
    beta = np.nan if np.mean(obs_1d) == 0 else float(np.mean(pred_1d) / np.mean(obs_1d))
    kge = 1.0 - float(np.sqrt((corr - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))

    peak_errors = []
    for basin_idx, _basin in enumerate(basin_ids):
        obs_series = obs[:, basin_idx]
        pred_series = pred[:, basin_idx]
        finite = np.isfinite(obs_series) & np.isfinite(pred_series)
        if not np.any(finite):
            continue
        finite_indices = np.where(finite)[0]
        peak_idx = finite_indices[int(np.argmax(obs_series[finite]))]
        peak_errors.append(abs(float(pred_series[peak_idx] - obs_series[peak_idx])))

    return {
        "valid_samples": float(obs_1d.size),
        "nse": float(nse),
        "kge": float(kge),
        "mae": mae,
        "rmse": rmse,
        "peak_qsim_abs_error_mean": float(np.mean(peak_errors)) if peak_errors else np.nan,
        "peak_qsim_abs_error_max": float(np.max(peak_errors)) if peak_errors else np.nan,
    }


def run_smoke(args: argparse.Namespace) -> int:
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    asset_dir = _find_asset_dir(args.asset_dir)
    if asset_dir is None:
        print("pretrained dHBV assets are not present locally")
        print("expected one directory containing normalization_statistics.json and hbv_ep50.pt or hbv_ep100.pt")
        print("remote archive: https://mhpi-spatial.s3.us-east-2.amazonaws.com/mhpi-release/models/2-dhbv.zip")
        _write_json(
            output_dir / "dhbv_pretrained_smoke_status.json",
            {
                "status": "blocked_missing_pretrained_assets",
                "expected_remote_archive": "https://mhpi-spatial.s3.us-east-2.amazonaws.com/mhpi-release/models/2-dhbv.zip",
                "expected_files": [EXPECTED_STATS, *EXPECTED_CHECKPOINTS],
            },
        )
        return 2
    asset_dir = asset_dir.resolve()
    missing_assets = _check_assets(asset_dir, args.epoch)
    if missing_assets:
        print(f"pretrained asset directory: {_relative(asset_dir)}")
        print("missing required files for requested epoch: " + ", ".join(missing_assets))
        _write_json(
            output_dir / "dhbv_pretrained_smoke_status.json",
            {
                "status": "blocked_missing_epoch_assets",
                "asset_dir": _relative(asset_dir),
                "missing": missing_assets,
                "test_epoch": args.epoch,
            },
        )
        return 2

    missing_packages = _missing_packages()
    if missing_packages:
        print("missing packages: " + ", ".join(missing_packages))
        _print_environment_commands()
        _write_json(
            output_dir / "dhbv_pretrained_smoke_status.json",
            {
                "status": "blocked_missing_dependencies",
                "missing_packages": missing_packages,
                "asset_dir": _relative(asset_dir),
            },
        )
        return 2

    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available, but the pretrained dHBV checkpoint expects CudnnLstmModel.")
        print("Do not force the CPU LstmModel for this checkpoint; use a CUDA environment or run local CPU training smoke.")
        _write_json(
            output_dir / "dhbv_pretrained_smoke_status.json",
            {
                "status": "blocked_cuda_unavailable",
                "asset_dir": _relative(asset_dir),
                "architecture": "CudnnLstmModel",
            },
        )
        return 2

    bundle = find_bundle(args.bundle_root.resolve())
    subset_path, selected_raw = _write_small_subset(bundle["subset_531"], output_dir, args.basin_count)
    selected_basins = [_format_basin(value) for value in selected_raw]
    print("selected basins: " + ", ".join(selected_basins))
    print(f"pretrained asset directory: {_relative(asset_dir)}")

    config = _configure(
        bundle,
        subset_path,
        output_dir,
        asset_dir,
        epoch=args.epoch,
        full_period=args.full_period,
        device=args.device,
    )

    from dmg.core.data.loaders import HydroLoader
    from dmg.models.model_handler import ModelHandler

    print("loading dMG HydroLoader dataset with pretrained normalization statistics")
    loader = HydroLoader(config, test_split=False, overwrite=False)
    dataset = loader.dataset
    shapes = {key: list(value.shape) for key, value in dataset.items() if hasattr(value, "shape")}
    target = _to_numpy(dataset["target"])
    warmup = int(config["model"].get("warmup") or 0)
    date_range = _date_range(config)

    print("loading pretrained ModelHandler checkpoint")
    model = ModelHandler(config, verbose=True)
    model.eval()
    with torch.no_grad():
        output = model(dataset, eval=True)
    raw_streamflow = _to_numpy(output["Hbv"]["streamflow"])

    observed_after_warmup_raw = target[warmup:]
    observed_aligned_raw = observed_after_warmup_raw[: raw_streamflow.shape[0]]
    print(f"raw prediction shape: {tuple(raw_streamflow.shape)}")
    print(f"raw observed shape: {tuple(observed_aligned_raw.shape)}")
    streamflow = squeeze_singleton_target_dim(raw_streamflow, "pred_mm_d")
    observed_aligned = squeeze_singleton_target_dim(observed_aligned_raw, "obs_mm_d")
    print(f"normalized prediction shape: {tuple(streamflow.shape)}")
    print(f"normalized observed shape: {tuple(observed_aligned.shape)}")
    if observed_aligned.shape != streamflow.shape:
        raise ValueError(
            "Observed and predicted shapes differ after normalization: "
            f"{observed_aligned.shape} != {streamflow.shape}"
        )

    pred_dates = date_range[warmup : warmup + streamflow.shape[0]]
    print(f"date_range shape: ({len(date_range)},)")
    print(f"prediction dates shape: ({len(pred_dates)},)")
    if len(pred_dates) != streamflow.shape[0]:
        raise ValueError(f"Prediction date count {len(pred_dates)} does not match prediction time steps {streamflow.shape[0]}")
    basin_col, date_col, sample_index, observed_flat = _flatten_by_basin(observed_aligned, selected_basins, pred_dates)
    _, _, _, pred_flat = _flatten_by_basin(streamflow, selected_basins, pred_dates)
    npz_path = output_dir / "dhbv_pretrained_smoke_predictions.npz"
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
            finite_prediction=np.isfinite(pred_flat),
        )
    os.replace(tmp_path, npz_path)

    metric_values = _metrics(observed_aligned, streamflow, selected_basins)
    summary = {
        "status": "forward_completed",
        "asset_dir": _relative(asset_dir),
        "checkpoint": f"hbv_ep{args.epoch}.pt",
        "config_path": _relative(CONFIG_PATH),
        "device": config["device"],
        "nn_model": config["model"]["nn"]["name"],
        "basin_ids": selected_basins,
        "sim_start": str(date_range[0].date()),
        "sim_end": str(date_range[-1].date()),
        "prediction_start_after_warmup": str(pred_dates[0].date()) if len(pred_dates) else "",
        "prediction_end_after_warmup": str(pred_dates[-1].date()) if len(pred_dates) else "",
        "target_unit": config["observations"]["target_unit"],
        "output_unit": config["model"]["output_unit"],
        "warmup_days": warmup,
        "sample_count_after_warmup": int(basin_col.size),
        "tensor_shapes": shapes,
        "raw_prediction_shape": list(raw_streamflow.shape),
        "raw_observed_shape": list(observed_aligned_raw.shape),
        "normalized_prediction_shape": list(streamflow.shape),
        "normalized_observed_shape": list(observed_aligned.shape),
        "exported_sample_count": int(basin_col.size),
        "observed_q_mm_d_min": float(np.nanmin(observed_aligned)),
        "observed_q_mm_d_max": float(np.nanmax(observed_aligned)),
        "predicted_q_mm_d_min": float(np.nanmin(streamflow)),
        "predicted_q_mm_d_max": float(np.nanmax(streamflow)),
        "metrics": metric_values,
        "predictions": _relative(npz_path),
    }
    _write_json(output_dir / "dhbv_pretrained_smoke_status.json", summary)
    _write_json(output_dir / "dhbv_pretrained_smoke_metrics.json", metric_values)

    print("tensor shapes:")
    for key, shape in shapes.items():
        print(f"  {key}: {shape}")
    print(f"date range: {summary['sim_start']} to {summary['sim_end']}")
    print(
        "observed streamflow after warmup (mm/day): "
        f"{summary['observed_q_mm_d_min']:.6g} to {summary['observed_q_mm_d_max']:.6g}"
    )
    print(
        "predicted streamflow pretrained smoke output (mm/day): "
        f"{summary['predicted_q_mm_d_min']:.6g} to {summary['predicted_q_mm_d_max']:.6g}"
    )
    print("metrics:")
    for key, value in metric_values.items():
        print(f"  {key}: {value:.6g}")
    print(f"wrote pretrained smoke predictions: {_relative(npz_path)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, default=DEFAULT_BUNDLE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--asset-dir", type=Path, default=None)
    parser.add_argument("--basin-count", type=int, default=5)
    parser.add_argument("--epoch", type=int, default=50)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--full-period", action="store_true")
    args = parser.parse_args()

    if args.basin_count < 1 or args.basin_count > 5:
        print("--basin-count must be between 1 and 5", file=sys.stderr)
        return 1
    if args.device == "cpu":
        print("CPU was requested, but pretrained dHBV 1.0 assets are expected to be CudnnLstmModel checkpoints.")
        print("Use CUDA for pretrained inference or use run_dhbv_train_smoke.py for CPU LstmModel smoke training.")
        return 2
    try:
        return run_smoke(args)
    except Exception as exc:
        print(f"run_dhbv_pretrained_smoke failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
