from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluate_observation_uncertainty import (
    DEFAULT_DETERMINISTIC_RUN_DIR,
    DEFAULT_QUANTILE_MODELS,
    DEFAULT_QUANTILE_RUN_CSV,
    DEFAULT_QUANTILE_SEEDS,
    RunData,
    _collect_inference_run,
    _discover_quantile_runs,
    _read_basin_file,
)
from neuralhydrology.utils.config import Config


DEFAULT_CACHE_DIR = Path("experiments/results/rating_curve_uncertainty/prediction_cache")
DEFAULT_BASIN_FILE = Path("examples/06-Finetuning/531_basin_list.txt")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _quantile_column(quantile: float) -> str:
    return f"q{quantile:.2f}".replace(".", "")


def _sample_index_within_basin(basin_ids: np.ndarray) -> np.ndarray:
    counters: dict[str, int] = {}
    indices = np.empty(basin_ids.shape[0], dtype=np.int64)
    for idx, basin in enumerate(basin_ids.astype(str)):
        current = counters.get(basin, 0)
        indices[idx] = current
        counters[basin] = current + 1
    return indices


def _date_strings(values: np.ndarray) -> np.ndarray:
    strings = []
    for value in values:
        try:
            strings.append(str(np.datetime_as_string(value, unit="D")))
        except TypeError:
            strings.append(str(value)[:10])
    return np.asarray(strings, dtype="<U16")


def _cache_stem(model_name: str, seed: int, period: str) -> str:
    return f"{period}__{model_name}__seed{seed}"


def _cache_paths(cache_dir: Path, model_name: str, seed: int, period: str) -> tuple[Path, Path]:
    stem = _cache_stem(model_name, seed, period)
    return cache_dir / f"{stem}.npz", cache_dir / f"{stem}.json"


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _write_npz_atomic(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as fp:
        np.savez_compressed(fp, **arrays)
    os.replace(tmp, path)


def _read_registry(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def _write_registry(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "model_name", "model_family", "seed", "period", "cache_file", "metadata_file",
        "sample_count", "basin_count", "target_variable", "quantiles", "run_dir",
        "config_path", "config_hash", "created_at",
    ]
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    os.replace(tmp, path)


def _seed_sort_value(value: Any) -> tuple[int, int | str]:
    try:
        return 0, int(value)
    except (TypeError, ValueError):
        return 1, str(value)


def _upsert_registry(cache_dir: Path, row: dict[str, Any]) -> None:
    path = cache_dir / "cache_registry.csv"
    key = (str(row["model_name"]), str(row["seed"]), str(row["period"]))
    rows = [
        existing for existing in _read_registry(path)
        if (str(existing.get("model_name")), str(existing.get("seed")), str(existing.get("period"))) != key
    ]
    rows.append(row)
    rows.sort(key=lambda value: (str(value["period"]), str(value["model_name"]), _seed_sort_value(value["seed"])))
    _write_registry(path, rows)


def _model_family(run: RunData) -> str:
    return "deterministic" if run.quantiles == [0.5] and run.model == "standard_cudalstm" else "quantile"


def _run_to_cache(run: RunData, cache_dir: Path, overwrite: bool) -> dict[str, Any]:
    model_name = run.model
    npz_path, json_path = _cache_paths(cache_dir, model_name, run.seed, run.period)
    if npz_path.exists() and json_path.exists() and not overwrite:
        with json_path.open("r", encoding="utf-8") as fp:
            metadata = json.load(fp)
        print(f"cache exists, skipping: {npz_path}", flush=True)
        return {
            "model_name": metadata["model_name"],
            "model_family": metadata["model_family"],
            "seed": metadata["seed"],
            "period": metadata["period"],
            "cache_file": str(npz_path),
            "metadata_file": str(json_path),
            "sample_count": metadata["sample_count"],
            "basin_count": metadata["basin_count"],
            "target_variable": metadata["target_variable"],
            "quantiles": ";".join(str(q) for q in metadata["quantiles"]),
            "run_dir": metadata["run_dir"],
            "config_path": metadata["config_path"],
            "config_hash": metadata["config_hash"],
            "created_at": metadata["created_at"],
        }

    config_path = run.run_dir / "config.yml"
    config_hash = _sha256(config_path)
    family = _model_family(run)
    finite_prediction = np.all(np.isfinite(run.y_hat), axis=1)
    arrays: dict[str, np.ndarray] = {
        "basin_id": run.basin_id.astype(str),
        "sample_index_within_basin": _sample_index_within_basin(run.basin_id),
        "date": _date_strings(run.date),
        "observed_q_mm_d": run.observed.astype(np.float64),
        "finite_observed": np.isfinite(run.observed),
        "finite_prediction": finite_prediction,
    }
    if family == "deterministic":
        arrays["qsim_mm_d"] = run.y_hat[:, 0].astype(np.float64)
    for idx, quantile in enumerate(run.quantiles):
        arrays[_quantile_column(float(quantile))] = run.y_hat[:, idx].astype(np.float64)

    metadata = {
        "model_name": model_name,
        "model_family": family,
        "seed": run.seed,
        "period": run.period,
        "target_variable": run.target_variable,
        "quantiles": [float(q) for q in run.quantiles],
        "run_dir": str(run.run_dir),
        "checkpoint": run.checkpoint,
        "config_path": str(config_path),
        "config_hash": config_hash,
        "sample_count": int(run.observed.size),
        "basin_count": int(len(set(run.basin_id.astype(str)))),
        "cache_format": "npz+json",
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }

    _write_npz_atomic(npz_path, arrays)
    _write_json_atomic(json_path, metadata)
    row = {
        "model_name": model_name,
        "model_family": family,
        "seed": run.seed,
        "period": run.period,
        "cache_file": str(npz_path),
        "metadata_file": str(json_path),
        "sample_count": metadata["sample_count"],
        "basin_count": metadata["basin_count"],
        "target_variable": run.target_variable,
        "quantiles": ";".join(str(q) for q in run.quantiles),
        "run_dir": str(run.run_dir),
        "config_path": str(config_path),
        "config_hash": config_hash,
        "created_at": metadata["created_at"],
    }
    _upsert_registry(cache_dir, row)
    print(f"wrote cache: {npz_path}", flush=True)
    return row


def _selected_run_dirs(args: argparse.Namespace, period: str) -> list[Path]:
    if args.skip_quantile:
        return []
    return _discover_quantile_runs(args.quantile_run_csv, args.quantile_models, args.quantile_seeds, period)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--periods", nargs="+", default=["validation", "test"], choices=["validation", "test"])
    parser.add_argument("--basin-file", type=Path, default=DEFAULT_BASIN_FILE)
    parser.add_argument("--basin-limit", type=int, default=None)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--deterministic-run-dir", type=Path, default=DEFAULT_DETERMINISTIC_RUN_DIR)
    parser.add_argument("--skip-deterministic", action="store_true")
    parser.add_argument("--quantile-run-csv", type=Path, default=DEFAULT_QUANTILE_RUN_CSV)
    parser.add_argument("--quantile-models", nargs="+", default=DEFAULT_QUANTILE_MODELS)
    parser.add_argument("--quantile-seeds", nargs="+", type=int, default=DEFAULT_QUANTILE_SEEDS)
    parser.add_argument("--skip-quantile", action="store_true")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if "all" in args.quantile_models:
        args.quantile_models = DEFAULT_QUANTILE_MODELS
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    basins = _read_basin_file(args.basin_file) if args.basin_file else None
    if basins is not None and args.basin_limit is not None:
        basins = basins[:args.basin_limit]

    registry_rows: list[dict[str, Any]] = []
    for period in args.periods:
        if not args.skip_deterministic:
            cfg = Config(args.deterministic_run_dir / "config.yml")
            model_name = "standard_cudalstm"
            npz_path, json_path = _cache_paths(args.cache_dir, model_name, int(cfg.as_dict().get("seed", 111)), period)
            if npz_path.exists() and json_path.exists() and not args.overwrite:
                registry_rows.append(_run_to_cache(
                    RunData(args.deterministic_run_dir, "cache", model_name, int(cfg.as_dict().get("seed", 111)),
                            period, str(cfg.target_variables[0]), [0.5], np.empty((0, 1)), np.empty(0),
                            np.empty(0, dtype=str), np.empty(0, dtype=str), ""),
                    args.cache_dir,
                    overwrite=False,
                ))
            else:
                print(f"collecting deterministic cache period={period}: {args.deterministic_run_dir}", flush=True)
                run = _collect_inference_run(args.deterministic_run_dir, period, basins, args.batch_size, args.device)
                registry_rows.append(_run_to_cache(run, args.cache_dir, args.overwrite))

        for run_dir in _selected_run_dirs(args, period):
            cfg = Config(run_dir / "config.yml")
            model_name = cfg.model.lower()
            if model_name == "quantumlstm" and bool(cfg.as_dict().get("freeze_quantum_layer", False)):
                model_name = "quantumlstm_frozen"
            npz_path, json_path = _cache_paths(args.cache_dir, model_name, int(cfg.as_dict().get("seed", -1)), period)
            if npz_path.exists() and json_path.exists() and not args.overwrite:
                with json_path.open("r", encoding="utf-8") as fp:
                    metadata = json.load(fp)
                print(f"cache exists, skipping: {npz_path}", flush=True)
                registry_rows.append({
                    "model_name": metadata["model_name"],
                    "model_family": metadata["model_family"],
                    "seed": metadata["seed"],
                    "period": metadata["period"],
                    "cache_file": str(npz_path),
                    "metadata_file": str(json_path),
                    "sample_count": metadata["sample_count"],
                    "basin_count": metadata["basin_count"],
                    "target_variable": metadata["target_variable"],
                    "quantiles": ";".join(str(q) for q in metadata["quantiles"]),
                    "run_dir": metadata["run_dir"],
                    "config_path": metadata["config_path"],
                    "config_hash": metadata["config_hash"],
                    "created_at": metadata["created_at"],
                })
                continue
            print(f"collecting quantile cache period={period}: {run_dir}", flush=True)
            run = _collect_inference_run(run_dir, period, basins, args.batch_size, args.device)
            registry_rows.append(_run_to_cache(run, args.cache_dir, args.overwrite))

    if registry_rows:
        existing = _read_registry(args.cache_dir / "cache_registry.csv")
        by_key = {
            (str(row["model_name"]), str(row["seed"]), str(row["period"])): row
            for row in existing
        }
        for row in registry_rows:
            by_key[(str(row["model_name"]), str(row["seed"]), str(row["period"]))] = row
        _write_registry(args.cache_dir / "cache_registry.csv", sorted(
            by_key.values(),
            key=lambda value: (str(value["period"]), str(value["model_name"]), _seed_sort_value(value["seed"])),
        ))
    print(f"cache registry: {args.cache_dir / 'cache_registry.csv'}", flush=True)


if __name__ == "__main__":
    main()
