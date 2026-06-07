from __future__ import annotations

import argparse
import csv
import hashlib
import math
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from ruamel.yaml import YAML
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neuralhydrology.datautils.utils import load_scaler
from neuralhydrology.datasetzoo import get_dataset
from neuralhydrology.datasetzoo.camelsus import load_camels_us_discharge, load_camels_us_forcings
from neuralhydrology.modelzoo import get_model
from neuralhydrology.utils.config import Config

from perturbation_utils import (
    EPS,
    apply_deterministic_tail_perturbation,
    apply_event_coherent_stochastic_perturbation,
    compute_basin_thresholds,
    identify_high_flow_events,
    quantile_key,
    summarize_perturbation,
)


DEFAULT_DETERMINISTIC_RUN_DIR = Path(
    "experiments/runs/standard_cudalstm_camels_static_seed111_0206_202303"
)
DEFAULT_QUANTILE_RUN_CSV = Path(
    "experiments/results/standard_quantile_quantum/standard_quantile_multiseed_comparison.csv"
)
DEFAULT_SCENARIO_FILE = Path(__file__).with_name("perturbation_scenarios.yml")
DEFAULT_OUTPUT_DIR = Path("experiments/results/rating_curve_uncertainty")
DEFAULT_FIGURE_DIR = Path("experiments/figures/rating_curve_uncertainty")
REQUIRED_QUANTILES = (0.05, 0.10, 0.50, 0.90, 0.95)
METRIC_DIRECTIONS = {
    "q50_nse": "higher",
    "q50_kge": "higher",
    "q50_mae": "lower",
    "q50_rmse": "lower",
    "mean_pinball": "lower",
}
DEFAULT_QUANTILE_MODELS = ["classicallstm", "quantumlstm", "quantumlstm_frozen", "randompairfeaturelstm"]
DEFAULT_QUANTILE_SEEDS = [111, 222, 333]


@dataclass
class RunData:
    run_dir: Path
    source: str
    model: str
    seed: int
    period: str
    target_variable: str
    quantiles: list[float]
    y_hat: np.ndarray
    observed: np.ndarray
    basin_id: np.ndarray
    date: np.ndarray
    checkpoint: str = ""

    @property
    def run_label(self) -> str:
        return f"{self.model}_seed{self.seed}"


def _read_basin_file(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8") as fp:
        return sorted(line.strip() for line in fp if line.strip())


def _write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if columns is None:
        columns = []
        seen = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    columns.append(key)
                    seen.add(key)
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def _read_csv_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def _merge_and_write_csv(
    path: Path,
    rows: list[dict[str, Any]],
    key_columns: list[str],
    aliases: list[Path] | None = None,
) -> None:
    aliases = aliases or []
    incoming_keys = {
        tuple(str(row.get(column, "")) for column in key_columns)
        for row in rows
    }
    existing = [
        row for row in _read_csv_rows(path)
        if tuple(str(row.get(column, "")) for column in key_columns) not in incoming_keys
    ]
    merged = existing + rows
    columns: list[str] = []
    seen: set[str] = set()
    for row in merged:
        for key in row:
            if key not in seen:
                columns.append(key)
                seen.add(key)
    _write_csv(path, merged, columns)
    for alias in aliases:
        _write_csv(alias, merged, columns)


def _safe_mean(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return math.nan
    return float(np.mean(finite))


def _safe_median(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return math.nan
    return float(np.median(finite))


def _safe_std(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if finite.size <= 1:
        return 0.0 if finite.size == 1 else math.nan
    return float(np.std(finite, ddof=1))


def _get_quantile_index(quantiles: list[float], quantile: float) -> int | None:
    for idx, value in enumerate(quantiles):
        if math.isclose(float(value), float(quantile), rel_tol=0.0, abs_tol=1.0e-8):
            return idx
    return None


def _quantile_label(quantile: float) -> str:
    return f"q{int(round(float(quantile) * 100)):03d}"


def _model_label(cfg: Config) -> str:
    model = str(cfg.model).lower()
    if model == "cudalstm":
        return "standard_cudalstm"
    if model == "quantumlstm" and bool(cfg.as_dict().get("freeze_quantum_layer", False)):
        return "quantumlstm_frozen"
    return model


def _latest_checkpoint(run_dir: Path) -> Path:
    checkpoints = sorted(run_dir.glob("model_epoch*.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"No model_epoch*.pt checkpoint found in {run_dir}")
    return checkpoints[-1]


def _find_results_file(run_dir: Path, period: str, epoch: int | None = None) -> Path:
    period_dir = run_dir / period
    if not period_dir.exists():
        raise FileNotFoundError(f"Missing {period} directory under {run_dir}")
    if epoch is not None:
        candidate = period_dir / f"model_epoch{epoch:03d}" / f"{period}_results.p"
        if not candidate.exists():
            raise FileNotFoundError(candidate)
        return candidate
    candidates = sorted(period_dir.glob(f"model_epoch*/{period}_results.p"))
    if not candidates:
        raise FileNotFoundError(f"No {period}_results.p found under {period_dir}")
    return max(candidates, key=lambda path: int(path.parent.name.replace("model_epoch", "")))


def _extract_dates(ds: Any, expected_length: int) -> np.ndarray:
    for name in ("date", "datetime", "time"):
        if name in ds.coords:
            values = np.asarray(ds.coords[name].values).reshape(-1)
            if values.size == expected_length:
                return values
    for dim in ds.dims:
        if ds.sizes[dim] == expected_length and dim in ds.coords:
            return np.asarray(ds.coords[dim].values).reshape(-1)
    return np.arange(expected_length)


def _load_deterministic_results(
    run_dir: Path,
    period: str,
    basins: list[str] | None,
    epoch: int | None,
) -> RunData:
    cfg = Config(run_dir / "config.yml")
    results_file = _find_results_file(run_dir, period, epoch)
    basin_filter = set(basins) if basins else None
    with results_file.open("rb") as fp:
        results = pickle.load(fp)

    observed_parts: list[np.ndarray] = []
    predicted_parts: list[np.ndarray] = []
    basin_parts: list[np.ndarray] = []
    date_parts: list[np.ndarray] = []

    for basin_id, basin_result in sorted(results.items()):
        basin = str(basin_id)
        if basin_filter is not None and basin not in basin_filter:
            continue
        ds = basin_result["1D"]["xr"]
        obs_vars = [name for name in ds.data_vars if str(name).endswith("_obs")]
        sim_vars = [name for name in ds.data_vars if str(name).endswith("_sim")]
        if len(obs_vars) != 1 or len(sim_vars) != 1:
            raise ValueError(f"Expected one obs and one sim variable for basin {basin}.")
        observed = np.asarray(ds[obs_vars[0]].values, dtype=np.float64).reshape(-1)
        predicted = np.asarray(ds[sim_vars[0]].values, dtype=np.float64).reshape(-1)
        if observed.shape != predicted.shape:
            raise RuntimeError(f"Observed/predicted shape mismatch for basin {basin}.")
        observed_parts.append(observed)
        predicted_parts.append(predicted)
        basin_parts.append(np.full(observed.shape, basin, dtype=object))
        date_parts.append(_extract_dates(ds, observed.size))

    if not observed_parts:
        raise RuntimeError(f"No deterministic results loaded from {run_dir} for period={period}")

    return RunData(
        run_dir=run_dir,
        source="saved_results",
        model=_model_label(cfg),
        seed=int(cfg.as_dict().get("seed", -1)),
        period=period,
        target_variable=str(cfg.target_variables[0]),
        quantiles=[0.50],
        y_hat=np.concatenate(predicted_parts).reshape(-1, 1),
        observed=np.concatenate(observed_parts),
        basin_id=np.concatenate(basin_parts),
        date=np.concatenate(date_parts),
        checkpoint=results_file.parent.name,
    )


def _move_to_device(data: Any, device: torch.device) -> Any:
    if isinstance(data, torch.Tensor):
        return data.to(device)
    if isinstance(data, dict):
        return {key: _move_to_device(value, device) for key, value in data.items()}
    return data


def _predict_last_n(cfg: Config) -> int:
    predict_last_n = cfg.predict_last_n
    if isinstance(predict_last_n, int):
        return predict_last_n
    if len(predict_last_n) != 1:
        raise ValueError("Only one evaluation frequency is supported by this experiment script.")
    return int(list(predict_last_n.values())[0])


def _configured_quantiles(cfg: Config) -> list[float]:
    if "quantiles" in cfg.as_dict() and cfg.as_dict().get("quantiles") is not None:
        return [float(q) for q in cfg.quantiles]
    return [0.50]


def _inverse_transform(
    y_hat: torch.Tensor,
    y: torch.Tensor,
    scaler: dict[str, Any],
    target_variables: list[str],
) -> tuple[torch.Tensor, torch.Tensor]:
    feature_scale = scaler["xarray_feature_scale"][target_variables].to_array().values
    feature_center = scaler["xarray_feature_center"][target_variables].to_array().values
    scale = torch.as_tensor(feature_scale, dtype=y_hat.dtype).view(1, 1, len(target_variables), 1)
    center = torch.as_tensor(feature_center, dtype=y_hat.dtype).view(1, 1, len(target_variables), 1)
    return y_hat * scale + center, y * scale.squeeze(-1) + center.squeeze(-1)


def _load_state_dict(checkpoint: Path, device: torch.device) -> dict[str, Any]:
    try:
        return torch.load(checkpoint, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(checkpoint, map_location=device)


def _resolve_device(cfg: Config, requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    configured = str(cfg.device if cfg.device is not None else "cpu")
    if configured.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(configured)


def _collect_quantile_dataset(
    cfg: Config,
    model: torch.nn.Module,
    scaler: dict[str, Any],
    period: str,
    batch_size: int,
    device: torch.device,
    basin: str | None,
    quantiles: list[float],
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    dataset = get_dataset(cfg=cfg, is_train=False, period=period, basin=basin, scaler=scaler)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=dataset.collate_fn)
    predict_last_n = _predict_last_n(cfg)
    n_targets = len(cfg.target_variables)
    n_quantiles = len(quantiles)
    expected_last_dim = n_targets * n_quantiles
    y_hat_parts: list[np.ndarray] = []
    observed_parts: list[np.ndarray] = []
    basin_parts: list[np.ndarray] = []
    date_parts: list[np.ndarray] = []
    sample_offset = 0

    with torch.no_grad():
        for batch in loader:
            current_batch_size = int(batch["y"].shape[0])
            if basin is None:
                batch_basins = [
                    str(dataset.lookup_table[idx][0])
                    for idx in range(sample_offset, sample_offset + current_batch_size)
                ]
            else:
                batch_basins = [basin] * current_batch_size
            sample_offset += current_batch_size

            batch_on_device = _move_to_device(batch, device)
            prediction = model(batch_on_device)
            y_hat = prediction["y_hat"].detach().cpu()
            y = batch["y"].detach().cpu()
            if y_hat.ndim != 3 or y_hat.shape[-1] != expected_last_dim:
                raise RuntimeError(
                    f"Expected y_hat [batch, sequence, {expected_last_dim}], got {tuple(y_hat.shape)}"
                )
            y_hat = y_hat[:, -predict_last_n:, :].reshape(
                y_hat.shape[0], predict_last_n, n_targets, n_quantiles
            )
            y = y[:, -predict_last_n:, :]
            y_hat_inverse, y_inverse = _inverse_transform(
                y_hat=y_hat,
                y=y,
                scaler=scaler,
                target_variables=cfg.target_variables,
            )

            date_key = "date" if "date" in batch else next(key for key in batch if key.startswith("date"))
            batch_dates = np.asarray(batch[date_key])[:, -predict_last_n:].reshape(-1)
            y_hat_parts.append(y_hat_inverse.reshape(-1, n_quantiles).numpy())
            observed_parts.append(y_inverse.reshape(-1).numpy())
            basin_parts.append(np.repeat(np.asarray(batch_basins, dtype=object), predict_last_n))
            date_parts.append(batch_dates)

    return y_hat_parts, observed_parts, basin_parts, date_parts


def _collect_inference_run(
    run_dir: Path,
    period: str,
    basins: list[str] | None,
    batch_size: int,
    requested_device: str,
) -> RunData:
    cfg = Config(run_dir / "config.yml")
    if len(cfg.target_variables) != 1:
        raise ValueError("This experiment currently supports one target variable.")
    device = _resolve_device(cfg, requested_device)
    cfg.as_dict()["device"] = str(device)
    checkpoint = _latest_checkpoint(run_dir)
    model = get_model(cfg).to(device)
    model.load_state_dict(_load_state_dict(checkpoint, device))
    model.eval()
    scaler = load_scaler(run_dir)
    quantiles = _configured_quantiles(cfg)

    all_y_hat: list[np.ndarray] = []
    all_observed: list[np.ndarray] = []
    all_basins: list[np.ndarray] = []
    all_dates: list[np.ndarray] = []
    if basins:
        for basin in basins:
            y_hat, observed, basin_ids, dates = _collect_quantile_dataset(
                cfg, model, scaler, period, batch_size, device, basin, quantiles
            )
            all_y_hat.extend(y_hat)
            all_observed.extend(observed)
            all_basins.extend(basin_ids)
            all_dates.extend(dates)
    else:
        y_hat, observed, basin_ids, dates = _collect_quantile_dataset(
            cfg, model, scaler, period, batch_size, device, None, quantiles
        )
        all_y_hat.extend(y_hat)
        all_observed.extend(observed)
        all_basins.extend(basin_ids)
        all_dates.extend(dates)

    if not all_y_hat:
        raise RuntimeError(f"No quantile predictions collected from {run_dir} for period={period}")
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return RunData(
        run_dir=run_dir,
        source="model_inference",
        model=_model_label(cfg),
        seed=int(cfg.as_dict().get("seed", -1)),
        period=period,
        target_variable=str(cfg.target_variables[0]),
        quantiles=quantiles,
        y_hat=np.concatenate(all_y_hat, axis=0),
        observed=np.concatenate(all_observed, axis=0),
        basin_id=np.concatenate(all_basins),
        date=np.concatenate(all_dates),
        checkpoint=checkpoint.name,
    )


def _discover_quantile_runs(
    csv_path: Path,
    models: list[str],
    seeds: list[int],
    period: str,
) -> list[Path]:
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)
    selected: dict[tuple[str, int], Path] = {}
    with csv_path.open("r", newline="", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            if row.get("period") and row["period"] != period:
                continue
            model = row.get("model", "")
            seed = int(row.get("seed", -1))
            if model in models and seed in seeds and row.get("run_dir"):
                selected[(model, seed)] = Path(row["run_dir"])
    return [selected[key] for key in sorted(selected)]


def _load_training_observations(cfg: Config, basins: list[str]) -> dict[str, np.ndarray]:
    if str(cfg.dataset).lower() != "camels_us":
        raise ValueError(f"Only camels_us threshold loading is implemented, got dataset={cfg.dataset}")
    forcing = cfg.forcings[0] if isinstance(cfg.forcings, list) else cfg.forcings
    observed_by_basin: dict[str, np.ndarray] = {}
    for basin in basins:
        _, area = load_camels_us_forcings(cfg.data_dir, basin, forcing)
        series = load_camels_us_discharge(cfg.data_dir, basin, area)
        train = series.loc[cfg.train_start_date:cfg.train_end_date].astype(float)
        values = train.to_numpy(dtype=np.float64)
        values[values < 0.0] = np.nan
        observed_by_basin[str(basin)] = values
    return observed_by_basin


def _kge(observed: np.ndarray, predicted: np.ndarray) -> float:
    if observed.size < 2:
        return math.nan
    obs_mean = float(np.mean(observed))
    pred_mean = float(np.mean(predicted))
    obs_std = float(np.std(observed))
    pred_std = float(np.std(predicted))
    if abs(obs_mean) <= EPS or obs_std <= EPS or pred_std <= EPS:
        return math.nan
    corr = float(np.corrcoef(observed, predicted)[0, 1])
    if not math.isfinite(corr):
        return math.nan
    alpha = pred_std / obs_std
    beta = pred_mean / obs_mean
    return float(1.0 - math.sqrt((corr - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))


def _q50_metrics(observed: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    if observed.size < 2:
        return {
            "q50_mae": math.nan,
            "q50_rmse": math.nan,
            "q50_bias": math.nan,
            "q50_nse": math.nan,
            "q50_kge": math.nan,
            "nse_denominator": math.nan,
            "sse": math.nan,
        }
    errors = predicted - observed
    squared_errors = errors ** 2
    denominator = float(np.sum((observed - float(np.mean(observed))) ** 2))
    sse = float(np.sum(squared_errors))
    return {
        "q50_mae": float(np.mean(np.abs(errors))),
        "q50_rmse": float(math.sqrt(np.mean(squared_errors))),
        "q50_bias": float(np.mean(errors)),
        "q50_nse": float(1.0 - sse / denominator) if denominator > EPS else math.nan,
        "q50_kge": _kge(observed, predicted),
        "nse_denominator": denominator,
        "sse": sse,
    }


def _pinball(y_hat: np.ndarray, observed: np.ndarray, quantiles: list[float]) -> np.ndarray:
    q = np.asarray(quantiles, dtype=np.float64).reshape(1, -1)
    error = observed.reshape(-1, 1) - y_hat
    return np.maximum(q * error, (q - 1.0) * error)


def _coverage(y_hat: np.ndarray, observed: np.ndarray, lower_idx: int | None, upper_idx: int | None) -> float:
    if lower_idx is None or upper_idx is None or observed.size == 0:
        return math.nan
    return float(np.mean((observed >= y_hat[:, lower_idx]) & (observed <= y_hat[:, upper_idx])))


def _upper_miss(y_hat: np.ndarray, observed: np.ndarray, upper_idx: int | None) -> float:
    if upper_idx is None or observed.size == 0:
        return math.nan
    return float(np.mean(observed > y_hat[:, upper_idx]))


def _width(y_hat: np.ndarray, lower_idx: int | None, upper_idx: int | None) -> float:
    if lower_idx is None or upper_idx is None or y_hat.size == 0:
        return math.nan
    return _safe_mean(y_hat[:, upper_idx] - y_hat[:, lower_idx])


def _metric_context(run: RunData, scenario: str, realization: int) -> dict[str, Any]:
    return {
        "period": run.period,
        "scenario": scenario,
        "realization": realization,
        "realization_id": realization,
        "run_label": run.run_label,
        "model": run.model,
        "seed": run.seed,
        "source": run.source,
        "run_dir": str(run.run_dir),
        "checkpoint": run.checkpoint,
    }


def _per_basin_metrics(run: RunData, target: np.ndarray, scenario: str, realization: int) -> list[dict[str, Any]]:
    rows = []
    valid_all = np.isfinite(target) & np.all(np.isfinite(run.y_hat), axis=1)
    q05_idx = _get_quantile_index(run.quantiles, 0.05)
    q10_idx = _get_quantile_index(run.quantiles, 0.10)
    q50_idx = _get_quantile_index(run.quantiles, 0.50)
    q90_idx = _get_quantile_index(run.quantiles, 0.90)
    q95_idx = _get_quantile_index(run.quantiles, 0.95)
    if q50_idx is None:
        q50_idx = 0

    for basin in sorted({str(value) for value in run.basin_id}):
        mask = valid_all & (run.basin_id.astype(str) == basin)
        observed = target[mask]
        y_hat = run.y_hat[mask]
        row: dict[str, Any] = {
            **_metric_context(run, scenario, realization),
            "basin_id": basin,
            "sample_count": int(observed.size),
            "skipped": observed.size < 2,
        }
        if observed.size < 2:
            rows.append(row)
            continue

        q50 = y_hat[:, q50_idx]
        row.update(_q50_metrics(observed, q50))
        losses = _pinball(y_hat, observed, run.quantiles)
        row["mean_pinball"] = _safe_mean(np.mean(losses, axis=1))
        row["q05_q95_coverage"] = _coverage(y_hat, observed, q05_idx, q95_idx)
        row["q10_q90_coverage"] = _coverage(y_hat, observed, q10_idx, q90_idx)
        row["q05_q95_coverage_error"] = (
            abs(row["q05_q95_coverage"] - 0.90) if math.isfinite(row["q05_q95_coverage"]) else math.nan
        )
        row["q10_q90_coverage_error"] = (
            abs(row["q10_q90_coverage"] - 0.80) if math.isfinite(row["q10_q90_coverage"]) else math.nan
        )
        row["q95_upper_miss_rate"] = _upper_miss(y_hat, observed, q95_idx)
        row["q90_upper_miss_rate"] = _upper_miss(y_hat, observed, q90_idx)
        row["q05_q95_width"] = _width(y_hat, q05_idx, q95_idx)
        row["q10_q90_width"] = _width(y_hat, q10_idx, q90_idx)
        crossing = y_hat[:, :-1] > y_hat[:, 1:]
        row["crossing_rate"] = float(np.mean(crossing)) if crossing.size else 0.0
        for idx, quantile in enumerate(run.quantiles):
            row[f"pinball_{_quantile_label(quantile)}"] = _safe_mean(losses[:, idx])

        peak_idx = int(np.argmax(observed))
        row["basin_p99_threshold"] = float(np.percentile(observed, 99.0))
        row["basin_p99_peak_q50_abs_error"] = float(abs(q50[peak_idx] - observed[peak_idx]))
        rows.append(row)
    return rows


def _overall_metrics(
    run: RunData,
    target: np.ndarray,
    per_basin_rows: list[dict[str, Any]],
    scenario: str,
    realization: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    valid = np.isfinite(target) & np.all(np.isfinite(run.y_hat), axis=1)
    observed = target[valid]
    y_hat = run.y_hat[valid]
    q05_idx = _get_quantile_index(run.quantiles, 0.05)
    q10_idx = _get_quantile_index(run.quantiles, 0.10)
    q50_idx = _get_quantile_index(run.quantiles, 0.50)
    q90_idx = _get_quantile_index(run.quantiles, 0.90)
    q95_idx = _get_quantile_index(run.quantiles, 0.95)
    if q50_idx is None:
        q50_idx = 0

    row = {
        **_metric_context(run, scenario, realization),
        "finite_sample_count": int(observed.size),
        "basin_count": len({str(value) for value in run.basin_id}),
    }
    if observed.size:
        q50 = y_hat[:, q50_idx]
        row.update(_q50_metrics(observed, q50))
        losses = _pinball(y_hat, observed, run.quantiles)
        row["mean_pinball"] = _safe_mean(np.mean(losses, axis=1))
        for idx, quantile in enumerate(run.quantiles):
            row[f"pinball_{_quantile_label(quantile)}"] = _safe_mean(losses[:, idx])
        row["q05_q95_coverage"] = _coverage(y_hat, observed, q05_idx, q95_idx)
        row["q10_q90_coverage"] = _coverage(y_hat, observed, q10_idx, q90_idx)
        row["q05_q95_coverage_error"] = (
            abs(row["q05_q95_coverage"] - 0.90) if math.isfinite(row["q05_q95_coverage"]) else math.nan
        )
        row["q10_q90_coverage_error"] = (
            abs(row["q10_q90_coverage"] - 0.80) if math.isfinite(row["q10_q90_coverage"]) else math.nan
        )
        row["q95_upper_miss_rate"] = _upper_miss(y_hat, observed, q95_idx)
        row["q90_upper_miss_rate"] = _upper_miss(y_hat, observed, q90_idx)
        row["q05_q95_width"] = _width(y_hat, q05_idx, q95_idx)
        row["q10_q90_width"] = _width(y_hat, q10_idx, q90_idx)
        crossing = y_hat[:, :-1] > y_hat[:, 1:]
        row["crossing_rate"] = float(np.mean(crossing)) if crossing.size else 0.0

    per_basin_df = pd.DataFrame(per_basin_rows)
    for metric in ("q50_nse", "q50_kge", "q50_mae", "q50_rmse", "mean_pinball", "basin_p99_peak_q50_abs_error"):
        if metric in per_basin_df:
            values = pd.to_numeric(per_basin_df[metric], errors="coerce").to_numpy(dtype=np.float64)
            row[f"median_{metric}"] = _safe_median(values)
            row[f"mean_{metric}"] = _safe_mean(values)

    reliability_rows = []
    for idx, quantile in enumerate(run.quantiles):
        observed_fraction = float(np.mean(observed <= y_hat[:, idx])) if observed.size else math.nan
        reliability_rows.append({
            **_metric_context(run, scenario, realization),
            "quantile": float(quantile),
            "observed_fraction": observed_fraction,
            "reliability_error": abs(observed_fraction - float(quantile)) if math.isfinite(observed_fraction) else math.nan,
            "pinball": _safe_mean(_pinball(y_hat[:, [idx]], observed, [quantile]).reshape(-1)),
        })
    return row, reliability_rows


def _event_metrics(run: RunData, target: np.ndarray, scenario: str, realization: int) -> list[dict[str, Any]]:
    rows = []
    valid_all = np.isfinite(target) & np.all(np.isfinite(run.y_hat), axis=1)
    q05_idx = _get_quantile_index(run.quantiles, 0.05)
    q10_idx = _get_quantile_index(run.quantiles, 0.10)
    q50_idx = _get_quantile_index(run.quantiles, 0.50)
    q90_idx = _get_quantile_index(run.quantiles, 0.90)
    q95_idx = _get_quantile_index(run.quantiles, 0.95)
    if q50_idx is None:
        q50_idx = 0

    for basin in sorted({str(value) for value in run.basin_id}):
        basin_positions = np.where(valid_all & (run.basin_id.astype(str) == basin))[0]
        if basin_positions.size == 0:
            continue
        basin_reference = run.observed[basin_positions]
        threshold = float(np.percentile(basin_reference[np.isfinite(basin_reference)], 99.0))
        events = identify_high_flow_events(basin_reference, threshold, min_event_gap=1, min_event_length=1)
        for event_number, local_positions in enumerate(events, start=1):
            positions = basin_positions[local_positions]
            event_target = target[positions]
            event_y_hat = run.y_hat[positions]
            reference_event = run.observed[positions]
            peak_position = int(positions[int(np.argmax(reference_event))])
            y_hat_peak = run.y_hat[peak_position]
            observed_peak = float(target[peak_position])
            losses = _pinball(event_y_hat, event_target, run.quantiles)
            row = {
                **_metric_context(run, scenario, realization),
                "event_id": f"{run.period}_basin_p99_{basin}_{event_number:03d}",
                "basin_id": basin,
                "threshold_type": "basin_p99",
                "threshold_value": threshold,
                "event_start_date": str(pd.Timestamp(run.date[positions[0]]).date()),
                "event_end_date": str(pd.Timestamp(run.date[positions[-1]]).date()),
                "duration": int(positions.size),
                "observed_peak": observed_peak,
                "observed_peak_date": str(pd.Timestamp(run.date[peak_position]).date()),
                "q50_abs_error_at_peak": float(abs(y_hat_peak[q50_idx] - observed_peak)),
                "q50_signed_error_at_peak": float(y_hat_peak[q50_idx] - observed_peak),
                "q05_q95_coverage": _coverage(event_y_hat, event_target, q05_idx, q95_idx),
                "q10_q90_coverage": _coverage(event_y_hat, event_target, q10_idx, q90_idx),
                "q95_upper_miss": float(observed_peak > y_hat_peak[q95_idx]) if q95_idx is not None else math.nan,
                "q90_upper_miss": float(observed_peak > y_hat_peak[q90_idx]) if q90_idx is not None else math.nan,
                "q05_q95_width_at_peak": (
                    float(y_hat_peak[q95_idx] - y_hat_peak[q05_idx])
                    if q05_idx is not None and q95_idx is not None
                    else math.nan
                ),
            }
            for idx, quantile in enumerate(run.quantiles):
                label = _quantile_label(quantile)
                row[f"event_pinball_{label}"] = _safe_mean(losses[:, idx])
                row[f"peak_pinball_{label}"] = float(_pinball(y_hat_peak[idx:idx + 1].reshape(1, 1),
                                                              np.asarray([observed_peak]),
                                                              [quantile])[0, 0])
                row[f"qhat_{label}_at_peak"] = float(y_hat_peak[idx])
            rows.append(row)
    return rows


def _event_summary(event_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not event_rows:
        return []
    df = pd.DataFrame(event_rows)
    group_cols = ["period", "scenario", "realization", "run_label", "model", "seed", "threshold_type"]
    rows = []
    for group_key, group in df.groupby(group_cols, dropna=False):
        row = dict(zip(group_cols, group_key))
        row["event_count"] = int(len(group))
        row["basin_count"] = int(group["basin_id"].nunique())
        for metric in (
            "q50_abs_error_at_peak",
            "q50_signed_error_at_peak",
            "q05_q95_coverage",
            "q10_q90_coverage",
            "q95_upper_miss",
            "q90_upper_miss",
            "q05_q95_width_at_peak",
        ):
            if metric in group:
                row[f"{metric}_mean"] = _safe_mean(pd.to_numeric(group[metric], errors="coerce").to_numpy(dtype=np.float64))
        for column in group.columns:
            if column.startswith("event_pinball_") or column.startswith("peak_pinball_"):
                row[f"{column}_mean"] = _safe_mean(pd.to_numeric(group[column], errors="coerce").to_numpy(dtype=np.float64))
        rows.append(row)
    return rows


def _stable_seed(base_seed: int, scenario: str, basin: str, realization: int) -> int:
    digest = hashlib.blake2b(f"{scenario}:{basin}:{realization}".encode("utf-8"), digest_size=4).digest()
    return (int(base_seed) + int.from_bytes(digest, byteorder="little", signed=False)) % (2 ** 32)


def _apply_scenario(
    run: RunData,
    thresholds: dict[str, dict[str, float]],
    scenario_name: str,
    scenario: dict[str, Any],
    realization: int,
    example_basins: set[str],
) -> tuple[np.ndarray, list[dict[str, Any]], list[dict[str, Any]]]:
    target = np.array(run.observed, dtype=np.float64, copy=True)
    perturbation_rows: list[dict[str, Any]] = []
    example_rows: list[dict[str, Any]] = []
    kind = str(scenario.get("kind", "original"))

    for basin in sorted({str(value) for value in run.basin_id}):
        mask = run.basin_id.astype(str) == basin
        original = run.observed[mask]
        basin_thresholds = thresholds.get(basin)
        if basin_thresholds is None:
            perturbed = original.copy()
            weight = np.zeros_like(original, dtype=np.float64)
            metadata: dict[str, Any] = {}
        elif kind == "original":
            perturbed = original.copy()
            weight = np.zeros_like(original, dtype=np.float64)
            metadata = {}
        elif kind == "deterministic":
            perturbed, weight = apply_deterministic_tail_perturbation(
                original,
                basin_thresholds,
                delta=float(scenario["delta"]),
                activation_quantile=float(scenario.get("activation_quantile", 0.80)),
                saturation_quantile=float(scenario.get("saturation_quantile", 0.99)),
                eps=float(scenario.get("eps", EPS)),
            )
            metadata = {}
        elif kind == "stochastic":
            rng = np.random.default_rng(
                _stable_seed(int(scenario.get("seed", 0)), scenario_name, basin, realization)
            )
            perturbed, weight, _, metadata = apply_event_coherent_stochastic_perturbation(
                original,
                basin_thresholds,
                rng=rng,
                basin_bias_std=float(scenario["basin_bias_std"]),
                event_noise_std=float(scenario["event_noise_std"]),
                activation_quantile=float(scenario.get("activation_quantile", 0.80)),
                saturation_quantile=float(scenario.get("saturation_quantile", 0.99)),
                event_threshold_quantile=float(scenario.get("event_threshold_quantile", 0.95)),
                eps=float(scenario.get("eps", EPS)),
            )
        else:
            raise ValueError(f"Unsupported scenario kind={kind} for {scenario_name}")

        target[mask] = perturbed
        summary = summarize_perturbation(
            original,
            perturbed,
            basin_id=basin,
            scenario=scenario_name,
            realization=realization,
            period=run.period,
            dates=run.date[mask],
        )
        summary.update({
            "kind": kind,
            "realization_id": realization,
            "scenario_seed": scenario.get("seed", ""),
            "basin_bias": metadata.get("basin_bias", ""),
            "event_count_for_stochastic_noise": metadata.get("event_count", ""),
            "event_threshold_for_stochastic_noise": metadata.get("event_threshold", ""),
        })
        q95_threshold = float(basin_thresholds.get(quantile_key(0.95), math.nan)) if basin_thresholds else math.nan
        high_flow_events = identify_high_flow_events(original, q95_threshold, min_event_gap=1, min_event_length=1)
        modified_event_count = 0
        for positions in high_flow_events:
            if np.any(np.abs(perturbed[positions] - original[positions]) > 1.0e-12):
                modified_event_count += 1
        summary["event_count_modified"] = modified_event_count
        perturbation_rows.append(summary)

        if basin in example_basins:
            dates = run.date[mask]
            for date, original_value, perturbed_value, weight_value in zip(dates, original, perturbed, weight):
                if np.isfinite(original_value) and np.isfinite(perturbed_value):
                    multiplier = (perturbed_value + EPS) / (original_value + EPS)
                else:
                    multiplier = math.nan
                example_rows.append({
                    "period": run.period,
                    "scenario": scenario_name,
                    "realization": realization,
                    "basin_id": basin,
                    "date": str(pd.Timestamp(date).date()),
                    "original": float(original_value) if np.isfinite(original_value) else math.nan,
                    "perturbed": float(perturbed_value) if np.isfinite(perturbed_value) else math.nan,
                    "tail_weight": float(weight_value) if np.isfinite(weight_value) else math.nan,
                    "multiplier": multiplier,
                })
    return target, perturbation_rows, example_rows


def _load_scenario_config(path: Path) -> dict[str, Any]:
    yaml = YAML(typ="safe")
    with path.open("r", encoding="utf-8") as fp:
        config = yaml.load(fp)
    defaults = {
        "eps": float(config.get("eps", EPS)),
        "activation_quantile": float(config.get("default_activation_quantile", 0.80)),
        "saturation_quantile": float(config.get("default_saturation_quantile", 0.99)),
        "event_threshold_quantile": float(config.get("default_event_threshold_quantile", 0.95)),
    }
    for scenario in config["scenarios"].values():
        for key, value in defaults.items():
            scenario.setdefault(key, value)
    return config


def _selected_scenarios(args: argparse.Namespace, config: dict[str, Any]) -> list[tuple[str, dict[str, Any], list[int]]]:
    scenario_names = args.scenarios or list(config["scenarios"].keys())
    selected = []
    for name in scenario_names:
        if name not in config["scenarios"]:
            raise ValueError(f"Unknown scenario: {name}")
        scenario = dict(config["scenarios"][name])
        if args.deterministic_only and scenario.get("kind") == "stochastic":
            continue
        if scenario.get("kind") == "stochastic":
            count = args.stochastic_realizations or int(scenario.get("realizations", 20))
            realizations = list(range(1, count + 1))
        else:
            realizations = [0]
        selected.append((name, scenario, realizations))
    return selected


def _threshold_rows(
    thresholds: dict[str, dict[str, float]],
    period: str,
    source_cfg: Config,
) -> list[dict[str, Any]]:
    rows = []
    for basin, values in sorted(thresholds.items()):
        row = {
            "period": period,
            "basin_id": basin,
            "threshold_source": "train_period",
            "train_start_date": str(source_cfg.train_start_date.date()),
            "train_end_date": str(source_cfg.train_end_date.date()),
        }
        row.update(values)
        rows.append(row)
    return rows


def _run_registry_rows(runs: list[RunData]) -> list[dict[str, Any]]:
    return [{
        "period": run.period,
        "run_label": run.run_label,
        "model": run.model,
        "seed": run.seed,
        "source": run.source,
        "run_dir": str(run.run_dir),
        "checkpoint": run.checkpoint,
        "target_variable": run.target_variable,
        "quantiles": ";".join(f"{q:g}" for q in run.quantiles),
        "sample_count": int(run.observed.size),
        "basin_count": len({str(value) for value in run.basin_id}),
    } for run in runs]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--periods", nargs="+", default=["validation"], choices=["validation", "test"])
    parser.add_argument("--basin-file", type=Path, default=None)
    parser.add_argument("--basin-limit", type=int, default=None)
    parser.add_argument("--scenario-file", type=Path, default=DEFAULT_SCENARIO_FILE)
    parser.add_argument("--scenarios", nargs="*", default=None)
    parser.add_argument("--deterministic-only", action="store_true")
    parser.add_argument("--stochastic-realizations", type=int, default=None)
    parser.add_argument("--deterministic-run-dir", type=Path, default=DEFAULT_DETERMINISTIC_RUN_DIR)
    parser.add_argument("--deterministic-epoch", type=int, default=None)
    parser.add_argument("--deterministic-source", choices=["inference", "saved"], default="inference")
    parser.add_argument("--skip-deterministic", action="store_true")
    parser.add_argument("--quantile-run-csv", type=Path, default=DEFAULT_QUANTILE_RUN_CSV)
    parser.add_argument("--quantile-models", nargs="+", default=DEFAULT_QUANTILE_MODELS)
    parser.add_argument("--quantile-seeds", nargs="+", type=int, default=DEFAULT_QUANTILE_SEEDS)
    parser.add_argument("--skip-quantile", action="store_true")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURE_DIR)
    parser.add_argument("--example-basin-count", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    basin_filter = _read_basin_file(args.basin_file) if args.basin_file is not None else None
    if basin_filter is not None and args.basin_limit is not None:
        basin_filter = basin_filter[:args.basin_limit]

    scenario_config = _load_scenario_config(args.scenario_file)
    selected_scenarios = _selected_scenarios(args, scenario_config)
    threshold_quantiles = [float(q) for q in scenario_config.get("threshold_quantiles", (0.50, 0.80, 0.90, 0.95, 0.99))]

    all_registry_rows: list[dict[str, Any]] = []
    all_threshold_rows: list[dict[str, Any]] = []
    all_perturbation_rows: list[dict[str, Any]] = []
    all_per_basin_rows: list[dict[str, Any]] = []
    all_summary_rows: list[dict[str, Any]] = []
    all_reliability_rows: list[dict[str, Any]] = []
    all_event_rows: list[dict[str, Any]] = []
    all_event_summary_rows: list[dict[str, Any]] = []
    all_example_rows: list[dict[str, Any]] = []

    for period in args.periods:
        print(f"collecting runs for period={period}", flush=True)
        source_cfg = Config(args.deterministic_run_dir / "config.yml")
        basins = basin_filter or _read_basin_file(getattr(source_cfg, f"{period}_basin_file"))
        print(f"  computing train-period thresholds for {len(basins)} basins", flush=True)
        train_observed = _load_training_observations(source_cfg, basins)
        thresholds = compute_basin_thresholds(train_observed, threshold_quantiles)
        threshold_rows = _threshold_rows(thresholds, period, source_cfg)
        all_threshold_rows.extend(threshold_rows)
        _merge_and_write_csv(args.output_dir / "training_thresholds.csv", threshold_rows, ["period", "basin_id"])

        example_basins = set(basins[:max(args.example_basin_count, 0)])
        recorded_perturbation_keys: set[tuple[str, str, int, str]] = set()
        recorded_example_keys: set[tuple[str, str, int, str, str]] = set()

        def process_run(run: RunData) -> None:
            registry_rows = _run_registry_rows([run])
            all_registry_rows.extend(registry_rows)
            _merge_and_write_csv(args.output_dir / "run_registry.csv", registry_rows, ["period", "run_label"])
            for scenario_name, scenario, realizations in selected_scenarios:
                for realization in realizations:
                    print(
                        f"  evaluating {run.run_label} period={period} "
                        f"scenario={scenario_name} realization={realization}",
                        flush=True,
                    )
                    target, perturbation_rows, example_rows = _apply_scenario(
                        run, thresholds, scenario_name, scenario, realization, example_basins
                    )
                    new_perturbation_rows = []
                    for row in perturbation_rows:
                        key = (
                            str(row["period"]),
                            str(row["scenario"]),
                            int(row["realization"]),
                            str(row["basin_id"]),
                        )
                        if key not in recorded_perturbation_keys:
                            all_perturbation_rows.append(row)
                            new_perturbation_rows.append(row)
                            recorded_perturbation_keys.add(key)
                    if new_perturbation_rows:
                        _merge_and_write_csv(
                            args.output_dir / "perturbation_summary.csv",
                            new_perturbation_rows,
                            ["period", "scenario", "realization", "basin_id"],
                            aliases=[args.output_dir / "perturbation_audit_full.csv"],
                        )

                    new_example_rows = []
                    for row in example_rows:
                        key = (
                            str(row["period"]),
                            str(row["scenario"]),
                            int(row["realization"]),
                            str(row["basin_id"]),
                            str(row["date"]),
                        )
                        if key not in recorded_example_keys:
                            all_example_rows.append(row)
                            new_example_rows.append(row)
                            recorded_example_keys.add(key)
                    if new_example_rows:
                        _merge_and_write_csv(
                            args.output_dir / "hydrograph_examples.csv",
                            new_example_rows,
                            ["period", "scenario", "realization", "basin_id", "date"],
                        )

                    per_basin_rows = _per_basin_metrics(run, target, scenario_name, realization)
                    summary_row, reliability_rows = _overall_metrics(
                        run, target, per_basin_rows, scenario_name, realization
                    )
                    event_rows = _event_metrics(run, target, scenario_name, realization)
                    event_summary_rows = _event_summary(event_rows)
                    _merge_and_write_csv(
                        args.output_dir / "per_basin_metrics.csv",
                        per_basin_rows,
                        ["period", "scenario", "realization", "run_label", "basin_id"],
                    )
                    _merge_and_write_csv(
                        args.output_dir / "metrics_summary.csv",
                        [summary_row],
                        ["period", "scenario", "realization", "run_label"],
                        aliases=[args.output_dir / "scenario_metric_summary.csv"],
                    )
                    _merge_and_write_csv(
                        args.output_dir / "reliability.csv",
                        reliability_rows,
                        ["period", "scenario", "realization", "run_label", "quantile"],
                    )
                    _merge_and_write_csv(
                        args.output_dir / "event_metrics.csv",
                        event_rows,
                        ["period", "scenario", "realization", "run_label", "event_id"],
                    )
                    _merge_and_write_csv(
                        args.output_dir / "event_summary.csv",
                        event_summary_rows,
                        ["period", "scenario", "realization", "run_label", "threshold_type"],
                    )
                    all_per_basin_rows.extend(per_basin_rows)
                    all_summary_rows.append(summary_row)
                    all_reliability_rows.extend(reliability_rows)
                    all_event_rows.extend(event_rows)
                    all_event_summary_rows.extend(event_summary_rows)

        if not args.skip_deterministic:
            if args.deterministic_source == "saved":
                print(f"  loading deterministic saved results: {args.deterministic_run_dir}", flush=True)
                process_run(_load_deterministic_results(
                    args.deterministic_run_dir, period, basin_filter, args.deterministic_epoch
                ))
            else:
                print(f"  collecting deterministic predictions: {args.deterministic_run_dir}", flush=True)
                process_run(_collect_inference_run(
                    args.deterministic_run_dir, period, basin_filter, args.batch_size, args.device
                ))

        if not args.skip_quantile:
            quantile_dirs = _discover_quantile_runs(args.quantile_run_csv, args.quantile_models, args.quantile_seeds, period)
            for run_dir in quantile_dirs:
                print(f"  collecting quantile predictions: {run_dir}", flush=True)
                process_run(_collect_inference_run(run_dir, period, basin_filter, args.batch_size, args.device))

    _merge_and_write_csv(args.output_dir / "run_registry.csv", all_registry_rows, ["period", "run_label"])
    _merge_and_write_csv(args.output_dir / "training_thresholds.csv", all_threshold_rows, ["period", "basin_id"])
    _merge_and_write_csv(
        args.output_dir / "perturbation_summary.csv",
        all_perturbation_rows,
        ["period", "scenario", "realization", "basin_id"],
        aliases=[args.output_dir / "perturbation_audit_full.csv"],
    )
    _merge_and_write_csv(
        args.output_dir / "per_basin_metrics.csv",
        all_per_basin_rows,
        ["period", "scenario", "realization", "run_label", "basin_id"],
    )
    _merge_and_write_csv(
        args.output_dir / "metrics_summary.csv",
        all_summary_rows,
        ["period", "scenario", "realization", "run_label"],
        aliases=[args.output_dir / "scenario_metric_summary.csv"],
    )
    _merge_and_write_csv(
        args.output_dir / "reliability.csv",
        all_reliability_rows,
        ["period", "scenario", "realization", "run_label", "quantile"],
    )
    _merge_and_write_csv(
        args.output_dir / "event_metrics.csv",
        all_event_rows,
        ["period", "scenario", "realization", "run_label", "event_id"],
    )
    _merge_and_write_csv(
        args.output_dir / "event_summary.csv",
        all_event_summary_rows,
        ["period", "scenario", "realization", "run_label", "threshold_type"],
    )
    _merge_and_write_csv(
        args.output_dir / "hydrograph_examples.csv",
        all_example_rows,
        ["period", "scenario", "realization", "basin_id", "date"],
    )

    print("wrote:")
    for path in (
        "run_registry.csv",
        "training_thresholds.csv",
        "perturbation_summary.csv",
        "perturbation_audit_full.csv",
        "per_basin_metrics.csv",
        "metrics_summary.csv",
        "scenario_metric_summary.csv",
        "reliability.csv",
        "event_metrics.csv",
        "event_summary.csv",
        "hydrograph_examples.csv",
    ):
        print(f"  {args.output_dir / path}")


if __name__ == "__main__":
    main()
