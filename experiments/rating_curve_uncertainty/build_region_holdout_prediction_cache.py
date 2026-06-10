"""Export leave-one-region-out NeuralHydrology predictions to rating-curve caches."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import pickle
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from neuralhydrology.datautils.utils import load_scaler
from neuralhydrology.datasetzoo import get_dataset
from neuralhydrology.modelzoo import get_model
from neuralhydrology.utils.config import Config

from evaluate_observation_uncertainty import (
    _configured_quantiles,
    _inverse_transform,
    _load_state_dict,
    _move_to_device,
    _predict_last_n,
    _resolve_device,
)


DEFAULT_SOURCE_ROOT = ROOT / "experiments" / "runs" / "region_holdout"
DEFAULT_OUTPUT_DIR = (
    ROOT
    / "experiments"
    / "results"
    / "rating_curve_uncertainty"
    / "prediction_cache_region_holdout_pilot"
)
DEFAULT_BASIN_LIST_DIR = ROOT / "experiments" / "basin_lists" / "region_holdout"
DEFAULT_REGIONS = list(range(1, 8))
DEFAULT_MODELS = ["standard_cudalstm"]
DEFAULT_SEEDS = [111]
REQUIRED_QUANTILES = [0.05, 0.10, 0.50, 0.90, 0.95]
EXPECTED_COUNTS = {
    1: 92,
    2: 95,
    3: 93,
    4: 51,
    5: 68,
    6: 60,
    7: 72,
}


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def normalize_basin_id(value: object) -> str:
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    return text.zfill(8)


def read_basin_file(path: Path) -> list[str]:
    return [normalize_basin_id(line) for line in path.read_text().splitlines() if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_npz_atomic(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as fp:
        np.savez_compressed(fp, **arrays)
    os.replace(tmp, path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                columns.append(key)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def result_file(run_dir: Path, period: str, epoch: int) -> Path:
    return run_dir / period / f"model_epoch{epoch:03d}" / f"{period}_results.p"


def discover_run_dir(
    source_root: Path,
    model: str,
    region: int,
    seed: int,
    period: str,
    epoch: int,
    require_results: bool,
) -> Path:
    pattern = f"{model}_region{region}_seed{seed}_*"
    candidates = sorted(source_root.glob(pattern), key=lambda path: path.stat().st_mtime, reverse=True)
    if not candidates:
        raise FileNotFoundError(f"No run directory found under {source_root} matching {pattern}")
    with_checkpoint = [path for path in candidates if (path / f"model_epoch{epoch:03d}.pt").exists()]
    if not with_checkpoint:
        raise FileNotFoundError(f"No run with model_epoch{epoch:03d}.pt found for {model} region{region} seed{seed}")
    if not require_results:
        return with_checkpoint[0]
    with_results = [path for path in with_checkpoint if result_file(path, period, epoch).exists()]
    if with_results:
        return with_results[0]
    raise FileNotFoundError(
        f"Found trained run {with_checkpoint[0]} but missing held-out {period} results at "
        f"{result_file(with_checkpoint[0], period, epoch)}. Run NeuralHydrology evaluation for period={period}."
    )


def date_strings(values: np.ndarray) -> np.ndarray:
    strings = []
    for value in values:
        try:
            strings.append(str(np.datetime_as_string(value, unit="D")))
        except TypeError:
            strings.append(str(value)[:10])
    return np.asarray(strings, dtype="<U16")


def sample_index_within_basin(basin_ids: np.ndarray) -> np.ndarray:
    counters: dict[str, int] = {}
    indices = np.empty(basin_ids.shape[0], dtype=np.int64)
    for idx, basin in enumerate(basin_ids.astype(str)):
        current = counters.get(basin, 0)
        indices[idx] = current
        counters[basin] = current + 1
    return indices


def squeeze_single_output(values: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim == 2 and arr.shape[1] == 1:
        return arr[:, 0]
    if arr.ndim == 1:
        return arr
    raise ValueError(f"{name} expected shape [time] or [time, 1], got {arr.shape}")


def quantile_column(quantile: float) -> str:
    return f"q{int(round(float(quantile) * 100)):03d}"


def required_quantile_columns() -> list[str]:
    return [quantile_column(value) for value in REQUIRED_QUANTILES]


def load_standard_arrays(path: Path) -> dict[str, np.ndarray]:
    with path.open("rb") as fp:
        results = pickle.load(fp)
    basin_ids: list[str] = []
    dates: list[str] = []
    sample_indices: list[int] = []
    observed: list[float] = []
    qsim: list[float] = []
    for raw_basin, basin_result in results.items():
        basin = normalize_basin_id(raw_basin)
        if "1D" not in basin_result or "xr" not in basin_result["1D"]:
            raise KeyError(f"{path} basin {basin} missing 1D/xr result dataset")
        ds = basin_result["1D"]["xr"]
        obs_vars = [name for name in ds.data_vars if str(name).endswith("_obs")]
        sim_vars = [name for name in ds.data_vars if str(name).endswith("_sim")]
        if len(obs_vars) != 1 or len(sim_vars) != 1:
            raise ValueError(f"{path} basin {basin} expected one obs and one sim variable, got {obs_vars}, {sim_vars}")
        obs_values = squeeze_single_output(ds[obs_vars[0]].values, obs_vars[0]).astype(float)
        sim_values = squeeze_single_output(ds[sim_vars[0]].values, sim_vars[0]).astype(float)
        if obs_values.shape != sim_values.shape:
            raise ValueError(f"{path} basin {basin} obs/sim shape mismatch: {obs_values.shape} vs {sim_values.shape}")
        basin_dates = date_strings(np.asarray(ds["date"].values))
        if basin_dates.shape[0] != obs_values.shape[0]:
            raise ValueError(f"{path} basin {basin} date/value length mismatch")
        basin_ids.extend([basin] * obs_values.shape[0])
        dates.extend(basin_dates.tolist())
        sample_indices.extend(range(obs_values.shape[0]))
        observed.extend(obs_values.tolist())
        qsim.extend(sim_values.tolist())
    observed_arr = np.asarray(observed, dtype=np.float64)
    qsim_arr = np.asarray(qsim, dtype=np.float64)
    basin_arr = np.asarray(basin_ids, dtype="<U16")
    return {
        "basin_id": basin_arr,
        "date": np.asarray(dates, dtype="<U16"),
        "sample_index_within_basin": np.asarray(sample_indices, dtype=np.int64),
        "observed_q_mm_d": observed_arr,
        "qsim_mm_d": qsim_arr,
        "q050": qsim_arr.copy(),
        "finite_observed": np.isfinite(observed_arr),
        "finite_prediction": np.isfinite(qsim_arr),
    }


def required_quantile_index(quantiles: list[float], target: float) -> int:
    for idx, value in enumerate(quantiles):
        if math.isclose(float(value), float(target), rel_tol=0.0, abs_tol=1e-8):
            return idx
    raise ValueError(f"Required quantile {target} missing from {quantiles}")


def collect_classicallstm_arrays(
    run_dir: Path,
    period: str,
    epoch: int,
    batch_size: int,
    requested_device: str,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    cfg = Config(run_dir / "config.yml")
    if len(cfg.target_variables) != 1:
        raise ValueError("Region-holdout quantile cache currently supports one target variable.")
    checkpoint = run_dir / f"model_epoch{epoch:03d}.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    quantiles = _configured_quantiles(cfg)
    if sorted(round(q, 8) for q in quantiles) != sorted(round(q, 8) for q in REQUIRED_QUANTILES):
        raise ValueError(f"classicallstm requires quantiles {REQUIRED_QUANTILES}, got {quantiles}")
    quantile_order = [required_quantile_index(quantiles, q) for q in REQUIRED_QUANTILES]

    device = _resolve_device(cfg, requested_device)
    cfg.as_dict()["device"] = str(device)
    model = get_model(cfg).to(device)
    model.load_state_dict(_load_state_dict(checkpoint, device))
    model.eval()
    scaler = load_scaler(run_dir)
    dataset = get_dataset(cfg=cfg, is_train=False, period=period, scaler=scaler)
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
            batch_basins = [
                normalize_basin_id(dataset.lookup_table[idx][0])
                for idx in range(sample_offset, sample_offset + current_batch_size)
            ]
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
            y_hat_parts.append(y_hat_inverse.reshape(-1, n_quantiles).numpy()[:, quantile_order])
            observed_parts.append(y_inverse.reshape(-1).numpy())
            basin_parts.append(np.repeat(np.asarray(batch_basins, dtype="<U16"), predict_last_n))
            date_parts.append(batch_dates)

    if device.type == "cuda":
        torch.cuda.empty_cache()
    if not y_hat_parts:
        raise RuntimeError(f"No quantile predictions collected from {run_dir} for period={period}")

    y_hat_all = np.concatenate(y_hat_parts, axis=0).astype(np.float64)
    observed_arr = np.concatenate(observed_parts).astype(np.float64)
    basin_arr = np.concatenate(basin_parts).astype("<U16")
    arrays: dict[str, np.ndarray] = {
        "basin_id": basin_arr,
        "date": date_strings(np.concatenate(date_parts)),
        "sample_index_within_basin": sample_index_within_basin(basin_arr),
        "observed_q_mm_d": observed_arr,
        "finite_observed": np.isfinite(observed_arr),
        "finite_prediction": np.all(np.isfinite(y_hat_all), axis=1),
    }
    for idx, quantile in enumerate(REQUIRED_QUANTILES):
        arrays[quantile_column(quantile)] = y_hat_all[:, idx]

    diagnostics = {
        "checkpoint": checkpoint.name,
        "device": str(device),
        "target_variable": str(cfg.target_variables[0]),
        "quantiles": REQUIRED_QUANTILES,
        "raw_config_quantiles": quantiles,
    }
    return arrays, diagnostics


def nse(obs: np.ndarray, sim: np.ndarray) -> float:
    mask = np.isfinite(obs) & np.isfinite(sim)
    if np.sum(mask) < 2:
        return math.nan
    obs_m = obs[mask]
    sim_m = sim[mask]
    denom = np.sum((obs_m - np.mean(obs_m)) ** 2)
    if denom <= 0:
        return math.nan
    return float(1.0 - np.sum((sim_m - obs_m) ** 2) / denom)


def kge(obs: np.ndarray, sim: np.ndarray) -> float:
    mask = np.isfinite(obs) & np.isfinite(sim)
    if np.sum(mask) < 2:
        return math.nan
    obs_m = obs[mask]
    sim_m = sim[mask]
    obs_std = np.std(obs_m)
    sim_std = np.std(sim_m)
    obs_mean = np.mean(obs_m)
    sim_mean = np.mean(sim_m)
    if obs_std <= 0 or obs_mean == 0:
        return math.nan
    corr = np.corrcoef(obs_m, sim_m)[0, 1]
    if not math.isfinite(float(corr)):
        return math.nan
    alpha = sim_std / obs_std
    beta = sim_mean / obs_mean
    return float(1.0 - math.sqrt((corr - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))


def prediction_for_metrics(arrays: dict[str, np.ndarray]) -> np.ndarray:
    if "qsim_mm_d" in arrays:
        return np.asarray(arrays["qsim_mm_d"], dtype=np.float64)
    return np.asarray(arrays["q050"], dtype=np.float64)


def basic_metrics(arrays: dict[str, np.ndarray]) -> dict[str, float]:
    obs = np.asarray(arrays["observed_q_mm_d"], dtype=np.float64)
    sim = prediction_for_metrics(arrays)
    mask = np.isfinite(obs) & np.isfinite(sim)
    metric_names = [
        "nse",
        "kge",
        "mae",
        "rmse",
        "bias",
        "median_basin_nse",
        "median_basin_kge",
        "median_basin_mae",
    ]
    if not np.any(mask):
        return {name: math.nan for name in metric_names}
    basin_nse = []
    basin_kge = []
    basin_mae = []
    basin_ids = arrays["basin_id"].astype(str)
    for basin in sorted(set(basin_ids)):
        basin_mask = basin_ids == basin
        basin_obs = obs[basin_mask]
        basin_sim = sim[basin_mask]
        nse_value = nse(basin_obs, basin_sim)
        kge_value = kge(basin_obs, basin_sim)
        finite = np.isfinite(basin_obs) & np.isfinite(basin_sim)
        if math.isfinite(nse_value):
            basin_nse.append(nse_value)
        if math.isfinite(kge_value):
            basin_kge.append(kge_value)
        if np.any(finite):
            basin_mae.append(float(np.mean(np.abs(basin_sim[finite] - basin_obs[finite]))))
    return {
        "nse": nse(obs, sim),
        "kge": kge(obs, sim),
        "mae": float(np.mean(np.abs(sim[mask] - obs[mask]))),
        "rmse": float(np.sqrt(np.mean((sim[mask] - obs[mask]) ** 2))),
        "bias": float(np.mean(sim[mask] - obs[mask])),
        "median_basin_nse": float(np.median(basin_nse)) if basin_nse else math.nan,
        "median_basin_kge": float(np.median(basin_kge)) if basin_kge else math.nan,
        "median_basin_mae": float(np.median(basin_mae)) if basin_mae else math.nan,
    }


def quantile_crossing_stats(arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    columns = [column for column in required_quantile_columns() if column in arrays]
    if len(columns) != len(REQUIRED_QUANTILES):
        return {
            "quantile_crossing_rate": math.nan,
            "quantile_crossing_count": 0,
            "quantile_crossing_comparisons": 0,
        }
    values = np.column_stack([np.asarray(arrays[column], dtype=np.float64) for column in columns])
    valid = np.isfinite(values[:, :-1]) & np.isfinite(values[:, 1:])
    crossing = values[:, :-1] > values[:, 1:]
    comparisons = int(np.sum(valid))
    count = int(np.sum(crossing[valid]))
    return {
        "quantile_crossing_rate": float(count / comparisons) if comparisons else math.nan,
        "quantile_crossing_count": count,
        "quantile_crossing_comparisons": comparisons,
    }


def cache_stem(region: int, model: str, seed: int | str) -> str:
    return f"region{region}_heldout__{model}__seed{seed}"


def validate_region_arrays(
    arrays: dict[str, np.ndarray],
    basin_list_dir: Path,
    region: int,
) -> dict[str, Any]:
    heldout = set(read_basin_file(basin_list_dir / f"region{region}_heldout_basins.txt"))
    train = set(read_basin_file(basin_list_dir / f"region{region}_train_basins.txt"))
    cache_basins = set(arrays["basin_id"].astype(str))
    extra = sorted(cache_basins - heldout)
    missing = sorted(heldout - cache_basins)
    train_overlap = sorted(cache_basins & train)
    expected = EXPECTED_COUNTS.get(region)
    sample_counts = {
        basin: int(np.sum(arrays["basin_id"].astype(str) == basin))
        for basin in sorted(cache_basins)
    }
    zero_sample_basins = [basin for basin, count in sample_counts.items() if count <= 0]
    if extra or missing or train_overlap or zero_sample_basins or len(cache_basins) != expected:
        raise ValueError(
            f"region {region} held-out validation failed: extra={extra[:5]} missing={missing[:5]} "
            f"train_overlap={train_overlap[:5]} basin_count={len(cache_basins)} expected={expected} "
            f"zero_sample_basins={zero_sample_basins[:5]}"
        )
    finite_observed = int(np.sum(arrays["finite_observed"].astype(bool)))
    finite_prediction_rows = int(np.sum(arrays["finite_prediction"].astype(bool)))
    prediction_columns = ["qsim_mm_d"] if "qsim_mm_d" in arrays else required_quantile_columns()
    finite_prediction_values = int(
        sum(np.sum(np.isfinite(np.asarray(arrays[column], dtype=np.float64))) for column in prediction_columns)
    )
    if finite_observed == 0 or finite_prediction_values == 0:
        raise ValueError(f"region {region} has no finite observations or predictions")
    return {
        "region": region,
        "basin_count": len(cache_basins),
        "expected_basin_count": expected,
        "sample_count": int(arrays["basin_id"].shape[0]),
        "finite_observed": finite_observed,
        "finite_prediction": finite_prediction_rows,
        "finite_prediction_values": finite_prediction_values,
        "min_samples_per_basin": int(min(sample_counts.values())),
        "max_samples_per_basin": int(max(sample_counts.values())),
        "all_cache_basins_in_heldout": True,
        "no_train_region_basins": True,
    }


def alignment_key(arrays: dict[str, np.ndarray]) -> np.ndarray:
    return np.char.add(
        np.char.add(np.char.add(arrays["basin_id"].astype(str), "|"), np.char.add(arrays["date"].astype(str), "|")),
        arrays["sample_index_within_basin"].astype(str),
    )


def compare_with_standard_target(
    output_dir: Path,
    arrays: dict[str, np.ndarray],
    region: int,
    seed: int,
) -> dict[str, Any]:
    standard_path = output_dir / f"{cache_stem(region, 'standard_cudalstm', seed)}.npz"
    if not standard_path.exists():
        return {
            "standard_target_overlap_count": 0,
            "standard_target_max_abs_diff": math.nan,
            "standard_target_match": "",
        }
    standard = load_npz(standard_path)
    if (
        arrays["basin_id"].shape == standard["basin_id"].shape
        and np.array_equal(arrays["basin_id"].astype(str), standard["basin_id"].astype(str))
        and np.array_equal(arrays["date"].astype(str), standard["date"].astype(str))
        and np.array_equal(arrays["sample_index_within_basin"], standard["sample_index_within_basin"])
    ):
        diff = np.abs(arrays["observed_q_mm_d"] - standard["observed_q_mm_d"])
        max_abs = float(np.nanmax(diff)) if diff.size else math.nan
        if math.isfinite(max_abs) and max_abs > 1e-8:
            raise ValueError(f"region {region} seed {seed} classicallstm target mismatch vs standard cache: {max_abs}")
        return {
            "standard_target_overlap_count": int(diff.size),
            "standard_target_max_abs_diff": max_abs,
            "standard_target_match": True,
        }

    common, left_idx, right_idx = np.intersect1d(alignment_key(arrays), alignment_key(standard), return_indices=True)
    if common.size == 0:
        raise ValueError(f"region {region} seed {seed} has no standard/classicallstm target overlap")
    diff = np.abs(arrays["observed_q_mm_d"][left_idx] - standard["observed_q_mm_d"][right_idx])
    max_abs = float(np.nanmax(diff))
    if max_abs > 1e-8:
        raise ValueError(f"region {region} seed {seed} classicallstm target mismatch vs standard cache: {max_abs}")
    return {
        "standard_target_overlap_count": int(common.size),
        "standard_target_max_abs_diff": max_abs,
        "standard_target_match": True,
    }


def cache_metadata(
    arrays: dict[str, np.ndarray],
    model: str,
    model_family: str,
    seed: int | str,
    region: int,
    epoch: int,
    source_period: str,
    run_dir: Path | None,
    source_file: Path | None,
    npz_path: Path,
    json_path: Path,
    validation: dict[str, Any],
    quantiles: list[float],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    extra = extra or {}
    date_values = arrays["date"].astype(str).tolist()
    config_path = run_dir / "config.yml" if run_dir is not None else None
    payload = {
        "model_name": model,
        "model_family": model_family,
        "seed": seed,
        "region": region,
        "period": f"region{region}_heldout",
        "source_neuralhydrology_period": source_period,
        "epoch": epoch,
        "checkpoint": f"model_epoch{epoch:03d}",
        "source_run_dir": rel(run_dir) if run_dir is not None else "",
        "source_results_file": rel(source_file) if source_file is not None else "",
        "run_dir": rel(run_dir) if run_dir is not None else "",
        "config_path": rel(config_path) if config_path is not None else "",
        "config_hash": sha256(config_path) if config_path is not None and config_path.exists() else "",
        "metadata_file": rel(json_path),
        "cache_file": rel(npz_path),
        "basin_count": validation["basin_count"],
        "sample_count": validation["sample_count"],
        "date_start": min(date_values),
        "date_end": max(date_values),
        "target_variable": "QObs(mm/d)",
        "quantiles": [float(q) for q in quantiles],
        "cache_format": "npz+json",
        "note": "leave-one-region-out held-out test cache; use test period because validation basins are train-region basins",
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    payload.update(extra)
    return payload


def registry_row_from_metadata(metadata: dict[str, Any], validation: dict[str, Any]) -> dict[str, Any]:
    return {
        "model_name": metadata["model_name"],
        "model_family": metadata["model_family"],
        "seed": metadata["seed"],
        "period": metadata["period"],
        "cache_file": metadata["cache_file"],
        "metadata_file": metadata["metadata_file"],
        "sample_count": validation["sample_count"],
        "basin_count": validation["basin_count"],
        "target_variable": metadata["target_variable"],
        "quantiles": ";".join(str(q) for q in metadata["quantiles"]),
        "run_dir": metadata.get("run_dir", ""),
        "config_path": metadata.get("config_path", ""),
        "config_hash": metadata.get("config_hash", ""),
        "created_at": metadata.get("created_at", ""),
        "region": metadata["region"],
        "source_results_file": metadata.get("source_results_file", ""),
        "source_cache_files": ";".join(metadata.get("source_cache_files", [])),
    }


def export_one(
    source_root: Path,
    output_dir: Path,
    basin_list_dir: Path,
    model: str,
    region: int,
    seed: int,
    epoch: int,
    source_period: str,
    batch_size: int,
    device: str,
    overwrite: bool,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], bool]:
    if model not in {"standard_cudalstm", "classicallstm"}:
        raise ValueError(f"Unsupported region-holdout model: {model}")

    stem = cache_stem(region, model, seed)
    npz_path = output_dir / f"{stem}.npz"
    json_path = output_dir / f"{stem}.json"
    wrote = False
    run_dir = discover_run_dir(
        source_root,
        model,
        region,
        seed,
        source_period,
        epoch,
        require_results=(model == "standard_cudalstm"),
    )
    source_file = result_file(run_dir, source_period, epoch) if model == "standard_cudalstm" else run_dir / f"model_epoch{epoch:03d}.pt"

    if npz_path.exists() and json_path.exists() and not overwrite:
        arrays = load_npz(npz_path)
        with json_path.open("r", encoding="utf-8") as fp:
            metadata = json.load(fp)
        print(f"cache exists, skipping: {npz_path}")
    else:
        if model == "standard_cudalstm":
            arrays = load_standard_arrays(source_file)
            diagnostics = {"quantiles": [0.50]}
            model_family = "deterministic"
        else:
            arrays, diagnostics = collect_classicallstm_arrays(run_dir, source_period, epoch, batch_size, device)
            model_family = "quantile"
        arrays["heldout_region"] = np.full(arrays["basin_id"].shape, region, dtype=np.int16)
        arrays["period"] = np.full(arrays["basin_id"].shape, f"region{region}_heldout", dtype="<U32")
        arrays["model_name"] = np.full(arrays["basin_id"].shape, model, dtype="<U32")
        arrays["seed"] = np.full(arrays["basin_id"].shape, seed, dtype=np.int64)
        validation = validate_region_arrays(arrays, basin_list_dir, region)
        quantiles = diagnostics["quantiles"] if model == "classicallstm" else [0.50]
        extra: dict[str, Any] = {}
        if model == "classicallstm":
            extra.update(quantile_crossing_stats(arrays))
            extra.update(compare_with_standard_target(output_dir, arrays, region, seed))
            extra["device"] = diagnostics["device"]
            extra["raw_config_quantiles"] = diagnostics["raw_config_quantiles"]
        metadata = cache_metadata(
            arrays=arrays,
            model=model,
            model_family=model_family,
            seed=seed,
            region=region,
            epoch=epoch,
            source_period=source_period,
            run_dir=run_dir,
            source_file=source_file,
            npz_path=npz_path,
            json_path=json_path,
            validation=validation,
            quantiles=quantiles,
            extra=extra,
        )
        write_npz_atomic(npz_path, arrays)
        write_json_atomic(json_path, metadata)
        wrote = True

    if "arrays" not in locals():
        arrays = load_npz(npz_path)
    validation = validate_region_arrays(arrays, basin_list_dir, region)
    if model == "classicallstm":
        validation.update(quantile_crossing_stats(arrays))
        validation.update(compare_with_standard_target(output_dir, arrays, region, seed))
    if not json_path.exists():
        raise FileNotFoundError(json_path)
    with json_path.open("r", encoding="utf-8") as fp:
        metadata = json.load(fp)
    metadata.setdefault("model_name", model)
    metadata.setdefault("model_family", "quantile" if model == "classicallstm" else "deterministic")
    metadata.setdefault("seed", seed)
    metadata.setdefault("region", region)
    metadata.setdefault("period", f"region{region}_heldout")
    metadata.setdefault("quantiles", REQUIRED_QUANTILES if model == "classicallstm" else [0.50])
    metadata.setdefault("target_variable", "QObs(mm/d)")
    metadata.setdefault("cache_file", rel(npz_path))
    metadata.setdefault("metadata_file", rel(json_path))
    metric_row = {
        "region": region,
        "period": f"region{region}_heldout",
        "model_name": model,
        "seed": seed,
        "sample_count": validation["sample_count"],
        "basin_count": validation["basin_count"],
        **basic_metrics(arrays),
        **quantile_crossing_stats(arrays),
    }
    validation_row = {
        **validation,
        "model_name": model,
        "model_family": metadata["model_family"],
        "seed": seed,
        "period": f"region{region}_heldout",
        "cache_file": rel(npz_path),
        "metadata_file": rel(json_path),
    }
    return registry_row_from_metadata(metadata, validation), validation_row, metric_row, wrote


def validate_seed_alignment(seed_arrays: list[dict[str, np.ndarray]], model: str, region: int) -> dict[str, Any]:
    base = seed_arrays[0]
    obs_diffs = []
    for idx, arrays in enumerate(seed_arrays[1:], start=2):
        for key in ["basin_id", "date", "sample_index_within_basin"]:
            if not np.array_equal(base[key].astype(str) if key != "sample_index_within_basin" else base[key],
                                  arrays[key].astype(str) if key != "sample_index_within_basin" else arrays[key]):
                raise ValueError(f"{model} region{region} seed alignment failed for {key} at seed index {idx}")
        if not np.array_equal(base["finite_observed"].astype(bool), arrays["finite_observed"].astype(bool)):
            raise ValueError(f"{model} region{region} finite_observed masks differ across seeds")
        obs_diffs.append(float(np.nanmax(np.abs(base["observed_q_mm_d"] - arrays["observed_q_mm_d"]))))
    max_diff = max(obs_diffs) if obs_diffs else 0.0
    if max_diff > 1e-8:
        raise ValueError(f"{model} region{region} observed targets differ across seeds: {max_diff}")
    return {"observed_target_max_abs_diff_across_seeds": max_diff}


def build_ensemble(
    output_dir: Path,
    basin_list_dir: Path,
    model: str,
    region: int,
    seeds: list[int],
    epoch: int,
    source_period: str,
    overwrite: bool,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], bool] | None:
    if len(seeds) < 2:
        return None
    model_name = f"{model}_ensemble"
    stem = cache_stem(region, model_name, "ensemble")
    npz_path = output_dir / f"{stem}.npz"
    json_path = output_dir / f"{stem}.json"
    source_paths = [output_dir / f"{cache_stem(region, model, seed)}.npz" for seed in seeds]
    if not all(path.exists() for path in source_paths):
        missing = [rel(path) for path in source_paths if not path.exists()]
        print(f"ensemble source caches missing for region{region} {model}: {missing}")
        return None

    if npz_path.exists() and json_path.exists() and not overwrite:
        arrays = load_npz(npz_path)
        validation = validate_region_arrays(arrays, basin_list_dir, region)
        with json_path.open("r", encoding="utf-8") as fp:
            metadata = json.load(fp)
        wrote = False
        print(f"ensemble cache exists, skipping: {npz_path}")
    else:
        seed_arrays = [load_npz(path) for path in source_paths]
        alignment = validate_seed_alignment(seed_arrays, model, region)
        base = seed_arrays[0]
        arrays = {
            "basin_id": base["basin_id"].copy(),
            "date": base["date"].copy(),
            "sample_index_within_basin": base["sample_index_within_basin"].copy(),
            "observed_q_mm_d": base["observed_q_mm_d"].copy(),
            "finite_observed": base["finite_observed"].copy(),
            "heldout_region": np.full(base["basin_id"].shape, region, dtype=np.int16),
            "period": np.full(base["basin_id"].shape, f"region{region}_heldout", dtype="<U32"),
            "model_name": np.full(base["basin_id"].shape, model_name, dtype="<U40"),
            "seed": np.full(base["basin_id"].shape, "ensemble", dtype="<U16"),
        }
        if model == "standard_cudalstm":
            stack = np.stack([np.asarray(arrays_i["qsim_mm_d"], dtype=np.float64) for arrays_i in seed_arrays], axis=0)
            qsim = np.mean(stack, axis=0)
            arrays["qsim_mm_d"] = qsim
            arrays["q050"] = qsim.copy()
            arrays["finite_prediction"] = np.logical_and.reduce([arrays_i["finite_prediction"].astype(bool) for arrays_i in seed_arrays])
            model_family = "deterministic"
            quantiles = [0.50]
            extra = {}
        else:
            for column in required_quantile_columns():
                stack = np.stack([np.asarray(arrays_i[column], dtype=np.float64) for arrays_i in seed_arrays], axis=0)
                arrays[column] = np.mean(stack, axis=0)
            arrays["finite_prediction"] = np.logical_and.reduce([arrays_i["finite_prediction"].astype(bool) for arrays_i in seed_arrays])
            model_family = "quantile"
            quantiles = REQUIRED_QUANTILES
            extra = quantile_crossing_stats(arrays)
        validation = validate_region_arrays(arrays, basin_list_dir, region)
        metadata = cache_metadata(
            arrays=arrays,
            model=model_name,
            model_family=model_family,
            seed="ensemble",
            region=region,
            epoch=epoch,
            source_period=source_period,
            run_dir=None,
            source_file=None,
            npz_path=npz_path,
            json_path=json_path,
            validation=validation,
            quantiles=quantiles,
            extra={
                **extra,
                **alignment,
                "ensemble_method": "arithmetic_mean",
                "source_cache_files": [rel(path) for path in source_paths],
                "source_seeds": seeds,
            },
        )
        write_npz_atomic(npz_path, arrays)
        write_json_atomic(json_path, metadata)
        wrote = True

    validation = validate_region_arrays(arrays, basin_list_dir, region)
    validation.update(quantile_crossing_stats(arrays))
    metric_row = {
        "region": region,
        "period": f"region{region}_heldout",
        "model_name": model_name,
        "seed": "ensemble",
        "sample_count": validation["sample_count"],
        "basin_count": validation["basin_count"],
        **basic_metrics(arrays),
        **quantile_crossing_stats(arrays),
    }
    validation_row = {
        **validation,
        "model_name": model_name,
        "model_family": metadata["model_family"],
        "seed": "ensemble",
        "period": f"region{region}_heldout",
        "cache_file": rel(npz_path),
        "metadata_file": rel(json_path),
    }
    return registry_row_from_metadata(metadata, validation), validation_row, metric_row, wrote


def seed_sort_value(value: Any) -> tuple[int, int | str]:
    if str(value) == "ensemble":
        return 1, 999999
    try:
        return 0, int(value)
    except (TypeError, ValueError):
        return 2, str(value)


def write_registry(output_dir: Path, rows: list[dict[str, Any]]) -> Path:
    path = output_dir / "cache_registry.csv"
    rows = sorted(
        rows,
        key=lambda row: (str(row["period"]), str(row["model_name"]), seed_sort_value(row["seed"])),
    )
    write_csv(path, rows)
    return path


def write_alignment_report(output_dir: Path, rows: list[dict[str, Any]]) -> Path:
    path = output_dir / "region_holdout_cache_alignment_report.md"
    lines = [
        "# Region Holdout Cache Alignment Report",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "| Region | Model | Seed | Basins | Samples | Finite obs | Finite pred rows | Finite pred values | Samples per basin | Crossing rate | Validation |",
        "|---:|---|---|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    for row in rows:
        crossing = row.get("quantile_crossing_rate", math.nan)
        crossing_text = "" if not isinstance(crossing, (float, int)) or not math.isfinite(float(crossing)) else f"{float(crossing):.6g}"
        lines.append(
            f"| {row['region']} | {row['model_name']} | {row['seed']} | {row['basin_count']} | "
            f"{row['sample_count']} | {row['finite_observed']} | {row['finite_prediction']} | "
            f"{row['finite_prediction_values']} | {row['min_samples_per_basin']}-{row['max_samples_per_basin']} | "
            f"{crossing_text} | pass |"
        )
    lines.extend(
        [
            "",
            "Each cache was validated against the region-specific held-out basin list. No train-region basins appear in the exported caches.",
            "For `classicallstm`, quantile columns are produced by direct model inference, not by NeuralHydrology RegressionTester pickle outputs.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_baseline_outputs(output_dir: Path, metric_rows: list[dict[str, Any]]) -> tuple[Path, Path]:
    metrics_path = output_dir / "region_holdout_baseline_metrics.csv"
    write_csv(metrics_path, metric_rows)
    summary_path = output_dir / "region_holdout_baseline_summary.md"
    lines = [
        "# Region Holdout Baseline Summary",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "| Region | Model | Seed | NSE | KGE | MAE | RMSE | Bias | Median basin NSE | Median basin KGE | Median basin MAE | Crossing rate |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in metric_rows:
        crossing = row.get("quantile_crossing_rate", math.nan)
        crossing_text = "" if not math.isfinite(float(crossing)) else f"{float(crossing):.6f}"
        lines.append(
            f"| {row['region']} | {row['model_name']} | {row['seed']} | "
            f"{float(row['nse']):.6f} | {float(row['kge']):.6f} | {float(row['mae']):.6f} | "
            f"{float(row['rmse']):.6f} | {float(row['bias']):.6f} | "
            f"{float(row['median_basin_nse']):.6f} | {float(row['median_basin_kge']):.6f} | "
            f"{float(row['median_basin_mae']):.6f} | {crossing_text} |"
        )
    lines.append("")
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    return metrics_path, summary_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--basin-list-dir", type=Path, default=DEFAULT_BASIN_LIST_DIR)
    parser.add_argument("--regions", nargs="+", type=int, default=DEFAULT_REGIONS)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=["standard_cudalstm", "classicallstm"])
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--epoch", type=int, default=3)
    parser.add_argument("--period", default="test", help="NeuralHydrology source period. Use test for held-out basins.")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.period != "test":
        print("warning: region-holdout caches should normally use --period test; validation basins are train-region basins.")
    source_root = args.source_root.resolve()
    output_dir = args.output_dir.resolve()
    basin_list_dir = args.basin_list_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    registry_rows: list[dict[str, Any]] = []
    validation_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    written_cache_paths: list[Path] = []
    skipped_cache_paths: list[Path] = []

    for model in args.models:
        for region in args.regions:
            for seed in args.seeds:
                registry_row, validation_row, metric_row, wrote = export_one(
                    source_root=source_root,
                    output_dir=output_dir,
                    basin_list_dir=basin_list_dir,
                    model=model,
                    region=region,
                    seed=seed,
                    epoch=args.epoch,
                    source_period=args.period,
                    batch_size=args.batch_size,
                    device=args.device,
                    overwrite=args.overwrite,
                )
                registry_rows.append(registry_row)
                validation_rows.append(validation_row)
                metric_rows.append(metric_row)
                cache_path = output_dir / f"{cache_stem(region, model, seed)}.npz"
                (written_cache_paths if wrote else skipped_cache_paths).append(cache_path)
                action = "wrote" if wrote else "skipped"
                print(
                    f"{action} region{region} {model} seed{seed}: "
                    f"{validation_row['basin_count']} basins, {validation_row['sample_count']} samples"
                )

            ensemble = build_ensemble(
                output_dir=output_dir,
                basin_list_dir=basin_list_dir,
                model=model,
                region=region,
                seeds=args.seeds,
                epoch=args.epoch,
                source_period=args.period,
                overwrite=args.overwrite,
            )
            if ensemble is not None:
                registry_row, validation_row, metric_row, wrote = ensemble
                registry_rows.append(registry_row)
                validation_rows.append(validation_row)
                metric_rows.append(metric_row)
                cache_path = output_dir / f"{cache_stem(region, f'{model}_ensemble', 'ensemble')}.npz"
                (written_cache_paths if wrote else skipped_cache_paths).append(cache_path)
                action = "wrote" if wrote else "skipped"
                print(
                    f"{action} region{region} {model}_ensemble: "
                    f"{validation_row['basin_count']} basins, {validation_row['sample_count']} samples"
                )

    registry_path = write_registry(output_dir, registry_rows)
    alignment_path = write_alignment_report(output_dir, validation_rows)
    metrics_path, summary_path = write_baseline_outputs(output_dir, metric_rows)
    npz_count = len(list(output_dir.glob("*.npz")))
    print(f"wrote registry: {registry_path}")
    print(f"wrote alignment report: {alignment_path}")
    print(f"wrote baseline metrics: {metrics_path}")
    print(f"wrote baseline summary: {summary_path}")
    print(f"written cache files: {len(written_cache_paths)}")
    print(f"skipped cache files: {len(skipped_cache_paths)}")
    print(f"final NPZ count in output dir: {npz_count}")


if __name__ == "__main__":
    main()
