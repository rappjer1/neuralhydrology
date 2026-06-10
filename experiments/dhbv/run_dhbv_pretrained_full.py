"""Run full 531-basin pretrained dHBV 1.0 inference and export.

This script uses the dMG-preprocessed CAMELS bundle and the MHPI pretrained
dHBV 1.0 checkpoint. It writes only under experiments/results/dhbv/pretrained_full
by default and does not write into the main rating-curve prediction cache.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from run_dhbv_pretrained_smoke import (
    EXPECTED_STATS,
    _check_assets,
    _find_asset_dir,
    squeeze_singleton_target_dim,
)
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
    _load_subset_values,
    _missing_packages,
    _print_environment_commands,
    _relative,
    _to_numpy,
    _write_json,
    find_bundle,
)


DEFAULT_OUTPUT_DIR = ROOT / "experiments" / "results" / "dhbv" / "pretrained_full"
DEFAULT_ASSET_DIR = ROOT / "data" / "external" / "dmg_pretrained" / "2-dhbv"
DEFAULT_PERIOD_LABEL = "dmg_simulation"
MODEL_NAME = "dhbv_pretrained"
MODEL_FAMILY = "deterministic"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_subset(source_subset: Path, output_dir: Path, basin_count: int | None) -> tuple[Path, list[int]]:
    all_basins = _load_subset_values(source_subset)
    selected = all_basins if basin_count is None else all_basins[:basin_count]
    if not selected:
        raise ValueError(f"No basin IDs found in {_relative(source_subset)}")
    output_dir.mkdir(parents=True, exist_ok=True)
    label = "all" if basin_count is None else str(len(selected))
    subset_path = output_dir / f"dhbv_pretrained_full_subset_{label}.json"
    tmp_path = subset_path.with_suffix(subset_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, subset_path)
    return subset_path, selected


def _parse_device(value: str) -> tuple[str, int]:
    if value == "cpu":
        return "cpu", 0
    if value == "cuda":
        return "cuda", 0
    if value.startswith("cuda:"):
        return "cuda", int(value.split(":", 1)[1])
    raise ValueError("--device must be cpu, cuda, or cuda:<index>")


def _configure(
    bundle: dict[str, Path],
    subset_path: Path,
    output_dir: Path,
    asset_dir: Path,
    *,
    epoch: int,
    device_arg: str,
    batch_size: int,
    sim_start: str | None,
    sim_end: str | None,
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

    device, gpu_id = _parse_device(device_arg)
    with hydra.initialize_config_dir(config_dir=str(config_dir), version_base=None):
        raw_config = hydra.compose(config_name=CONFIG_NAME)

    OmegaConf.update(raw_config, "mode", "sim", merge=False)
    OmegaConf.update(raw_config, "device", device, merge=False)
    OmegaConf.update(raw_config, "gpu_id", gpu_id, merge=False)
    OmegaConf.update(raw_config, "output_dir", str(output_dir), merge=False, force_add=True)
    OmegaConf.update(raw_config, "model_dir", str(asset_dir), merge=False, force_add=True)
    OmegaConf.update(raw_config, "plot_dir", str(output_dir / "plot"), merge=False, force_add=True)
    OmegaConf.update(raw_config, "sim_dir", str(output_dir / "sim"), merge=False, force_add=True)
    OmegaConf.update(raw_config, "observations.data_path", str(bundle["camels_daymetv2"]), merge=False)
    OmegaConf.update(raw_config, "observations.gage_info", str(bundle["gage_id"]), merge=False)
    OmegaConf.update(raw_config, "observations.subset_path", str(subset_path), merge=False)
    OmegaConf.update(raw_config, "test.test_epoch", epoch, merge=False)
    OmegaConf.update(raw_config, "sim.batch_size", batch_size, merge=False)
    if sim_start:
        OmegaConf.update(raw_config, "sim.start_time", sim_start, merge=False)
    if sim_end:
        OmegaConf.update(raw_config, "sim.end_time", sim_end, merge=False)

    config = initialize_config(raw_config, make_dirs=False)
    for directory_key in ("output_dir", "plot_dir", "sim_dir"):
        Path(config[directory_key]).mkdir(parents=True, exist_ok=True)
    return config


def _metric_values(observed: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    obs = np.asarray(observed, dtype=np.float64)
    pred = np.asarray(predicted, dtype=np.float64)
    valid = np.isfinite(obs) & np.isfinite(pred)
    obs = obs[valid]
    pred = pred[valid]
    if obs.size == 0:
        return {
            "sample_count": 0,
            "nse": math.nan,
            "kge": math.nan,
            "mae": math.nan,
            "rmse": math.nan,
            "bias": math.nan,
        }
    error = pred - obs
    denom = float(np.sum((obs - np.mean(obs)) ** 2))
    nse = math.nan if denom == 0.0 else 1.0 - float(np.sum(error**2)) / denom
    if obs.size > 1 and np.std(obs) > 0.0 and np.std(pred) > 0.0:
        corr = float(np.corrcoef(obs, pred)[0, 1])
    else:
        corr = math.nan
    alpha = math.nan if np.std(obs) == 0.0 else float(np.std(pred) / np.std(obs))
    beta = math.nan if np.mean(obs) == 0.0 else float(np.mean(pred) / np.mean(obs))
    kge = 1.0 - float(np.sqrt((corr - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))
    return {
        "sample_count": int(obs.size),
        "nse": float(nse),
        "kge": float(kge),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "bias": float(np.mean(error)),
    }


def _per_basin_metrics(observed: np.ndarray, predicted: np.ndarray, basin_ids: list[str]) -> list[dict[str, Any]]:
    rows = []
    for basin_idx, basin_id in enumerate(basin_ids):
        obs = observed[:, basin_idx]
        pred = predicted[:, basin_idx]
        metrics = _metric_values(obs, pred)
        finite = np.isfinite(obs) & np.isfinite(pred)
        rows.append(
            {
                "basin_id": basin_id,
                **metrics,
                "observed_min": float(np.nanmin(obs[finite])) if np.any(finite) else math.nan,
                "observed_max": float(np.nanmax(obs[finite])) if np.any(finite) else math.nan,
                "predicted_min": float(np.nanmin(pred[finite])) if np.any(finite) else math.nan,
                "predicted_max": float(np.nanmax(pred[finite])) if np.any(finite) else math.nan,
            }
        )
    return rows


def _write_metrics_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "basin_id",
        "sample_count",
        "nse",
        "kge",
        "mae",
        "rmse",
        "bias",
        "observed_min",
        "observed_max",
        "predicted_min",
        "predicted_max",
    ]
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    os.replace(tmp_path, path)


def _metric_summary(rows: list[dict[str, Any]], aggregate: dict[str, float]) -> dict[str, Any]:
    summary: dict[str, Any] = {"aggregate": aggregate}
    for metric in ("nse", "kge", "mae", "rmse", "bias"):
        values = np.asarray([row[metric] for row in rows], dtype=np.float64)
        values = values[np.isfinite(values)]
        summary[f"per_basin_{metric}_median"] = float(np.median(values)) if values.size else math.nan
        summary[f"per_basin_{metric}_mean"] = float(np.mean(values)) if values.size else math.nan
    return summary


def _forward_batched(config: dict[str, Any], dataset: dict[str, Any]) -> np.ndarray:
    import torch
    from dmg.core.utils.factory import import_data_sampler
    from dmg.models.model_handler import ModelHandler

    model = ModelHandler(config, verbose=True)
    model.eval()
    sampler = import_data_sampler(config["data_sampler"])(config)
    n_samples = int(dataset["xc_nn_norm"].shape[1])
    batch_size = int(config["sim"]["batch_size"])
    starts = np.arange(0, n_samples, batch_size)
    ends = np.append(starts[1:], n_samples)
    batches: list[np.ndarray] = []
    print(f"forwarding pretrained dHBV in {len(starts)} basin batches of up to {batch_size}")
    with torch.no_grad():
        for batch_idx, (start, end) in enumerate(zip(starts, ends, strict=True), start=1):
            print(f"  batch {batch_idx}/{len(starts)} basins {int(start)}:{int(end)}", flush=True)
            sample = sampler.get_validation_sample(dataset, int(start), int(end))
            output = model(sample, eval=True)
            raw = _to_numpy(output["Hbv"]["streamflow"])
            print(f"    raw batch prediction shape: {tuple(raw.shape)}", flush=True)
            batches.append(np.asarray(raw))
    return np.concatenate(batches, axis=1)


def _write_summary(path: Path, metadata: dict[str, Any], metrics: dict[str, Any]) -> None:
    lines = [
        "# dHBV Pretrained Full Export Summary",
        "",
        f"- Status: `{metadata['status']}`",
        f"- Model: `{metadata['model_name']}`",
        f"- Model family: `{metadata['model_family']}`",
        f"- Period label: `{metadata['period']}`",
        f"- Asset dir: `{metadata['asset_dir']}`",
        f"- Checkpoint: `{metadata['checkpoint']}`",
        f"- dMG sim period: `{metadata['sim_start']}` to `{metadata['sim_end']}`",
        f"- Warmup days: `{metadata['warmup_days']}`",
        f"- Prediction date range: `{metadata['prediction_start_after_warmup']}` to `{metadata['prediction_end_after_warmup']}`",
        f"- Basin count: `{metadata['basin_count']}`",
        f"- Sample count: `{metadata['sample_count']}`",
        f"- Target/output units: `{metadata['target_unit']}` -> `{metadata['output_unit']}`",
        f"- Raw prediction shape: `{metadata['raw_prediction_shape']}`",
        f"- Raw observed shape: `{metadata['raw_observed_shape']}`",
        f"- Normalized prediction shape: `{metadata['normalized_prediction_shape']}`",
        f"- Normalized observed shape: `{metadata['normalized_observed_shape']}`",
        f"- Observed min/max mm/day: `{metadata['observed_q_mm_d_min']}` / `{metadata['observed_q_mm_d_max']}`",
        f"- Predicted min/max mm/day: `{metadata['predicted_q_mm_d_min']}` / `{metadata['predicted_q_mm_d_max']}`",
        "",
        "## Metrics",
        "",
        f"- Aggregate NSE: `{metrics['aggregate']['nse']}`",
        f"- Aggregate KGE: `{metrics['aggregate']['kge']}`",
        f"- Aggregate MAE: `{metrics['aggregate']['mae']}`",
        f"- Aggregate RMSE: `{metrics['aggregate']['rmse']}`",
        f"- Aggregate bias: `{metrics['aggregate']['bias']}`",
        f"- Median per-basin NSE: `{metrics['per_basin_nse_median']}`",
        f"- Median per-basin KGE: `{metrics['per_basin_kge_median']}`",
        f"- Median per-basin MAE: `{metrics['per_basin_mae_median']}`",
        f"- Median per-basin RMSE: `{metrics['per_basin_rmse_median']}`",
        "",
        "## Period Clarity",
        "",
        "This export is labeled `dmg_simulation`. Its raw simulation period overlaps the NeuralHydrology test era, but the 365-day dHBV warmup means exported predictions are a subset of the NH test dates, not a complete NH test-period cache.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp_path, path)


def run_full(args: argparse.Namespace) -> int:
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "dhbv_pretrained_full_predictions.npz"
    metadata_path = output_dir / "dhbv_pretrained_full_metadata.json"
    summary_path = output_dir / "dhbv_pretrained_full_summary.md"
    metrics_path = output_dir / "dhbv_pretrained_per_basin_metrics.csv"
    if predictions_path.exists() and metadata_path.exists() and not args.overwrite:
        print(f"full export exists, skipping: {_relative(predictions_path)}")
        return 0

    missing_packages = _missing_packages()
    if missing_packages:
        print("missing packages: " + ", ".join(missing_packages))
        _print_environment_commands()
        return 2

    import torch
    from dmg.core.data.loaders import HydroLoader

    device_name, _gpu_id = _parse_device(args.device)
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available for pretrained CudnnLstmModel inference.")

    asset_dir = _find_asset_dir(args.asset_dir)
    if asset_dir is None:
        raise FileNotFoundError(f"No dHBV pretrained asset directory found under {_relative(args.asset_dir)}")
    asset_dir = asset_dir.resolve()
    missing_assets = _check_assets(asset_dir, args.epoch)
    if missing_assets:
        raise FileNotFoundError(f"Missing pretrained assets in {_relative(asset_dir)}: {', '.join(missing_assets)}")

    bundle = find_bundle(args.bundle_root.resolve())
    subset_path, selected_raw = _write_subset(bundle["subset_531"], output_dir, args.basin_count)
    selected_basins = [_format_basin(value) for value in selected_raw]
    print(f"selected basin count: {len(selected_basins)}")
    print(f"pretrained asset directory: {_relative(asset_dir)}")

    config = _configure(
        bundle,
        subset_path,
        output_dir,
        asset_dir,
        epoch=args.epoch,
        device_arg=args.device,
        batch_size=args.batch_size,
        sim_start=args.sim_start,
        sim_end=args.sim_end,
    )
    print(
        "configured dMG simulation period: "
        f"{config['sim']['start_time']} to {config['sim']['end_time']} "
        f"warmup={config['model'].get('warmup', 0)}"
    )
    print(f"period label: {args.period_label}")

    print("loading dMG HydroLoader dataset with pretrained normalization statistics")
    loader = HydroLoader(config, test_split=False, overwrite=False)
    dataset = loader.dataset
    tensor_shapes = {key: list(value.shape) for key, value in dataset.items() if hasattr(value, "shape")}
    target = _to_numpy(dataset["target"])
    warmup = int(config["model"].get("warmup") or 0)
    date_range = _date_range(config)

    prediction = _forward_batched(config, dataset)
    observed_raw = target[warmup : warmup + prediction.shape[0]]
    print(f"raw prediction shape: {tuple(prediction.shape)}")
    print(f"raw observed shape: {tuple(observed_raw.shape)}")
    prediction_2d = squeeze_singleton_target_dim(prediction, "pred_mm_d")
    observed_2d = squeeze_singleton_target_dim(observed_raw, "obs_mm_d")
    print(f"normalized prediction shape: {tuple(prediction_2d.shape)}")
    print(f"normalized observed shape: {tuple(observed_2d.shape)}")
    if observed_2d.shape != prediction_2d.shape:
        raise ValueError(f"Observed/predicted shape mismatch: {observed_2d.shape} != {prediction_2d.shape}")
    if prediction_2d.shape[1] != len(selected_basins):
        raise ValueError(f"Prediction basin count {prediction_2d.shape[1]} does not match basin IDs {len(selected_basins)}")

    pred_dates = date_range[warmup : warmup + prediction_2d.shape[0]]
    print(f"date_range shape: ({len(date_range)},)")
    print(f"prediction dates shape: ({len(pred_dates)},)")
    if len(pred_dates) != prediction_2d.shape[0]:
        raise ValueError(f"Prediction date count {len(pred_dates)} does not match prediction time steps {prediction_2d.shape[0]}")

    basin_col, date_col, sample_index, observed_flat = _flatten_by_basin(observed_2d, selected_basins, pred_dates)
    _, _, _, pred_flat = _flatten_by_basin(prediction_2d, selected_basins, pred_dates)
    period_col = np.full(basin_col.shape, args.period_label, dtype="<U32")
    arrays = {
        "basin_id": basin_col,
        "sample_index_within_basin": sample_index,
        "date": date_col,
        "period": period_col,
        "observed_q_mm_d": observed_flat,
        "qsim_mm_d": pred_flat,
        "q050": pred_flat,
        "finite_observed": np.isfinite(observed_flat),
        "finite_prediction": np.isfinite(pred_flat),
    }
    tmp_path = predictions_path.with_suffix(predictions_path.suffix + ".tmp")
    with tmp_path.open("wb") as fp:
        np.savez_compressed(fp, **arrays)
    os.replace(tmp_path, predictions_path)

    per_basin_rows = _per_basin_metrics(observed_2d, prediction_2d, selected_basins)
    aggregate_metrics = _metric_values(observed_2d, prediction_2d)
    metric_summary = _metric_summary(per_basin_rows, aggregate_metrics)
    _write_metrics_csv(metrics_path, per_basin_rows)

    checkpoint_path = asset_dir / f"hbv_ep{args.epoch}.pt"
    metadata = {
        "status": "forward_completed",
        "model_name": MODEL_NAME,
        "model_family": MODEL_FAMILY,
        "period": args.period_label,
        "seed": "pretrained",
        "quantiles": [0.5],
        "target_variable": "QObs(mm/d)",
        "asset_dir": _relative(asset_dir),
        "checkpoint": _relative(checkpoint_path),
        "normalization_statistics": _relative(asset_dir / EXPECTED_STATS),
        "config_path": _relative(CONFIG_PATH),
        "config_hash": _sha256(CONFIG_PATH),
        "device": config["device"],
        "nn_model": config["model"]["nn"]["name"],
        "basin_count": int(len(selected_basins)),
        "basin_ids_path": _relative(subset_path),
        "sample_count": int(basin_col.size),
        "sample_count_after_warmup": int(basin_col.size),
        "cache_format": "npz+json",
        "predictions": _relative(predictions_path),
        "per_basin_metrics": _relative(metrics_path),
        "summary": _relative(summary_path),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "sim_start": str(date_range[0].date()),
        "sim_end": str(date_range[-1].date()),
        "prediction_start_after_warmup": str(pred_dates[0].date()) if len(pred_dates) else "",
        "prediction_end_after_warmup": str(pred_dates[-1].date()) if len(pred_dates) else "",
        "warmup_days": warmup,
        "target_unit": config["observations"]["target_unit"],
        "output_unit": config["model"]["output_unit"],
        "period_interpretation": "dMG simulation period; post-warmup predictions are a subset of the NeuralHydrology test date range, not a complete validation/test cache.",
        "tensor_shapes": tensor_shapes,
        "raw_prediction_shape": list(prediction.shape),
        "raw_observed_shape": list(observed_raw.shape),
        "normalized_prediction_shape": list(prediction_2d.shape),
        "normalized_observed_shape": list(observed_2d.shape),
        "exported_sample_count": int(basin_col.size),
        "observed_q_mm_d_min": float(np.nanmin(observed_2d)),
        "observed_q_mm_d_max": float(np.nanmax(observed_2d)),
        "predicted_q_mm_d_min": float(np.nanmin(prediction_2d)),
        "predicted_q_mm_d_max": float(np.nanmax(prediction_2d)),
        "metrics": metric_summary,
        "preprocessing_note": "Uses the dMG/MHPI preprocessed CAMELS bundle, not NeuralHydrology's native data loader.",
    }
    _write_json(metadata_path, metadata)
    _write_summary(summary_path, metadata, metric_summary)

    print(f"observed streamflow after warmup (mm/day): {metadata['observed_q_mm_d_min']:.6g} to {metadata['observed_q_mm_d_max']:.6g}")
    print(f"predicted streamflow (mm/day): {metadata['predicted_q_mm_d_min']:.6g} to {metadata['predicted_q_mm_d_max']:.6g}")
    print(f"exported sample count: {metadata['sample_count']}")
    print("aggregate metrics:")
    for key, value in aggregate_metrics.items():
        print(f"  {key}: {value}")
    print(f"wrote full predictions: {_relative(predictions_path)}")
    print(f"wrote metadata: {_relative(metadata_path)}")
    print(f"wrote per-basin metrics: {_relative(metrics_path)}")
    print(f"wrote summary: {_relative(summary_path)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, default=DEFAULT_BUNDLE_ROOT)
    parser.add_argument("--asset-dir", type=Path, default=DEFAULT_ASSET_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--basin-count", type=int, default=None, help="Optional basin count; default uses all 531 dMG CAMELS basins.")
    parser.add_argument("--epoch", type=int, default=50)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--sim-start", default=None, help="Optional dMG config date, e.g. 1989/10/01.")
    parser.add_argument("--sim-end", default=None, help="Optional dMG config date, e.g. 1999/09/30.")
    parser.add_argument("--period-label", default=DEFAULT_PERIOD_LABEL)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.basin_count is not None and args.basin_count < 1:
        print("--basin-count must be positive when provided", file=sys.stderr)
        return 1
    if args.batch_size < 1:
        print("--batch-size must be positive", file=sys.stderr)
        return 1
    try:
        return run_full(args)
    except Exception as exc:
        print(f"run_dhbv_pretrained_full failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
