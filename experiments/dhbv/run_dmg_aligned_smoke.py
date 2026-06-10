"""Run a 5-basin dMG-aligned LSTM/dHBV smoke.

The smoke uses local derived configs and writes only under
experiments/results/dmg_aligned_benchmark/smoke by default. It is a plumbing and
alignment check, not a benchmark-valid result.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_REPO = ROOT / "external" / "generic_deltamodel"
DEFAULT_CONFIG_DIR = ROOT / "experiments" / "configs" / "dmg_aligned"
DEFAULT_OUTPUT_DIR = ROOT / "experiments" / "results" / "dmg_aligned_benchmark" / "smoke"
MODEL_CONFIGS = {
    "dmg_lstm": DEFAULT_CONFIG_DIR / "dmg_lstm_smoke_seed111.yaml",
    "dhbv": DEFAULT_CONFIG_DIR / "dhbv_smoke_seed111.yaml",
}


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _missing_packages() -> list[str]:
    source_path = EXTERNAL_REPO / "src"
    if source_path.exists() and str(source_path) not in sys.path:
        sys.path.insert(0, str(source_path))
    required = {
        "torch": "torch",
        "omegaconf": "omegaconf",
        "hydrodl2": "hydrodl2",
        "dmg": "dmg",
    }
    return sorted({pkg for module, pkg in required.items() if importlib.util.find_spec(module) is None})


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _squeeze_target(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    return array


def _date_range(section: dict[str, Any]) -> pd.DatetimeIndex:
    return pd.date_range(
        pd.to_datetime(section["start_time"], format="%Y/%m/%d"),
        pd.to_datetime(section["end_time"], format="%Y/%m/%d"),
        freq="D",
    )


def _metric_values(observed: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    obs = np.asarray(observed, dtype=np.float64)
    pred = np.asarray(predicted, dtype=np.float64)
    valid = np.isfinite(obs) & np.isfinite(pred)
    obs = obs[valid]
    pred = pred[valid]
    if obs.size < 2:
        return {"sample_count": int(obs.size), "nse": math.nan, "kge": math.nan, "mae": math.nan, "rmse": math.nan, "bias": math.nan}
    error = pred - obs
    denom = float(np.sum((obs - np.mean(obs)) ** 2))
    nse = math.nan if denom == 0 else 1.0 - float(np.sum(error**2)) / denom
    corr = float(np.corrcoef(obs, pred)[0, 1]) if np.std(obs) > 0 and np.std(pred) > 0 else math.nan
    alpha = math.nan if np.std(obs) == 0 else float(np.std(pred) / np.std(obs))
    beta = math.nan if np.mean(obs) == 0 else float(np.mean(pred) / np.mean(obs))
    kge = 1.0 - float(np.sqrt((corr - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))
    return {
        "sample_count": int(obs.size),
        "nse": float(nse),
        "kge": float(kge),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "bias": float(np.mean(error)),
    }


def _load_config(path: Path) -> dict[str, Any]:
    source_path = EXTERNAL_REPO / "src"
    if str(source_path) not in sys.path:
        sys.path.insert(0, str(source_path))
    from dmg.core.utils import initialize_config

    raw = OmegaConf.load(path)
    cfg = initialize_config(raw, make_dirs=False)
    for key in ("output_dir", "model_dir", "plot_dir", "sim_dir"):
        Path(cfg[key]).mkdir(parents=True, exist_ok=True)
    return cfg


def _train_tiny(config: dict[str, Any], train_dataset: dict[str, Any], *, max_batches: int) -> list[float]:
    import torch
    from dmg.core.data import create_training_grid
    from dmg.core.utils import load_criterion, set_randomseed
    from dmg.core.utils.factory import import_data_sampler
    from dmg.core.utils.utils import save_train_state
    from dmg.models.model_handler import ModelHandler

    set_randomseed(int(config["seed"]))
    model = ModelHandler(config, verbose=False)
    loss_func = load_criterion(train_dataset["target"], config["train"]["loss_function"], device=config["device"])
    model.loss_func = loss_func
    optimizer = torch.optim.Adadelta(model.get_parameters(), lr=float(config["train"]["lr"]))
    sampler = import_data_sampler(config["data_sampler"])(config)
    n_samples, n_minibatch, n_timesteps = create_training_grid(train_dataset["xc_nn_norm"], config)
    n_batches = max(1, min(int(max_batches), int(n_minibatch)))
    losses: list[float] = []
    for epoch in range(1, int(config["train"]["epochs"]) + 1):
        for _batch in range(n_batches):
            sample = sampler.get_training_sample(train_dataset, n_samples, n_timesteps)
            _ = model(sample)
            loss = model.calc_loss(sample)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            losses.append(float(loss.detach().cpu().item()))
        model.save_model(epoch)
        save_train_state(config["model_dir"], epoch=epoch, optimizer=optimizer, scheduler=None, clear_prior=True)
    return losses


def _forward_eval(config: dict[str, Any], eval_dataset: dict[str, Any], *, load_epoch: int = 0) -> np.ndarray:
    import torch
    from dmg.models.model_handler import ModelHandler

    model = ModelHandler(config, verbose=False)
    if load_epoch > 0:
        model.load_model(load_epoch)
    model.eval()
    with torch.no_grad():
        output = model(eval_dataset, eval=True)
    target_name = config["train"]["target"][0]
    if config["model"].get("phy"):
        model_name = config["model"]["phy"]["name"][0]
    else:
        model_name = config["model"]["nn"]["name"]
    prediction = _to_numpy(output[model_name][target_name])
    if "denorm_fn" in eval_dataset:
        needs_squeeze = prediction.ndim == 2
        if needs_squeeze:
            prediction = prediction[:, :, None]
        prediction = eval_dataset["denorm_fn"](prediction)
        if needs_squeeze:
            prediction = prediction[:, :, 0]
    return _squeeze_target(prediction)


def _flatten_export(
    model_name: str,
    seed: int,
    config: dict[str, Any],
    eval_dataset: dict[str, Any],
    prediction: np.ndarray,
    output_path: Path,
) -> dict[str, Any]:
    observed = _squeeze_target(_to_numpy(eval_dataset["target"]))
    warmup = int(config["model"].get("warmup") or 0)
    full_dates = _date_range(config["test"])
    if prediction.shape[0] == observed.shape[0]:
        prediction = prediction[warmup:, :]
        observed = observed[warmup:, :]
        dates = full_dates[warmup:]
    else:
        observed = observed[warmup : warmup + prediction.shape[0], :]
        dates = full_dates[warmup : warmup + prediction.shape[0]]
    if observed.shape != prediction.shape:
        raise ValueError(f"{model_name} observed/prediction shape mismatch: {observed.shape} != {prediction.shape}")
    subset_values = json.loads(Path(config["observations"]["subset_path"]).read_text(encoding="utf-8"))
    basin_ids = [f"{int(value):08d}" for value in subset_values]
    basin_col: list[str] = []
    date_col: list[str] = []
    sample_idx: list[int] = []
    obs_flat: list[float] = []
    pred_flat: list[float] = []
    model_col: list[str] = []
    seed_col: list[int] = []
    for basin_idx, basin in enumerate(basin_ids):
        for idx, date in enumerate(dates):
            basin_col.append(basin)
            date_col.append(str(date.date()))
            sample_idx.append(idx)
            obs_flat.append(float(observed[idx, basin_idx]))
            pred_flat.append(float(prediction[idx, basin_idx]))
            model_col.append(model_name)
            seed_col.append(seed)
    arrays = {
        "model_name": np.asarray(model_col, dtype="<U32"),
        "seed": np.asarray(seed_col, dtype=np.int64),
        "basin_id": np.asarray(basin_col, dtype="<U16"),
        "date": np.asarray(date_col, dtype="<U16"),
        "sample_index_within_basin": np.asarray(sample_idx, dtype=np.int64),
        "observed_q_mm_d": np.asarray(obs_flat, dtype=np.float64),
        "qsim_mm_d": np.asarray(pred_flat, dtype=np.float64),
        "finite_observed": np.isfinite(obs_flat),
        "finite_prediction": np.isfinite(pred_flat),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with tmp_path.open("wb") as fp:
        np.savez_compressed(fp, **arrays)
    os.replace(tmp_path, output_path)
    metrics = _metric_values(arrays["observed_q_mm_d"], arrays["qsim_mm_d"])
    return {
        "path": _relative(output_path),
        "sample_count": int(arrays["basin_id"].shape[0]),
        "basin_count": len(basin_ids),
        "date_start": str(dates[0].date()),
        "date_end": str(dates[-1].date()),
        "observed_min": float(np.nanmin(arrays["observed_q_mm_d"])),
        "observed_max": float(np.nanmax(arrays["observed_q_mm_d"])),
        "prediction_min": float(np.nanmin(arrays["qsim_mm_d"])),
        "prediction_max": float(np.nanmax(arrays["qsim_mm_d"])),
        "metrics": metrics,
    }


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as loaded:
        return {name: np.asarray(loaded[name]) for name in loaded.files}


def _alignment_report(output_dir: Path, summaries: dict[str, Any]) -> None:
    lstm = _load_npz(output_dir / "dmg_lstm_smoke_predictions.npz")
    dhbv = _load_npz(output_dir / "dhbv_smoke_predictions.npz")
    row_match = bool(
        np.array_equal(lstm["basin_id"], dhbv["basin_id"])
        and np.array_equal(lstm["date"], dhbv["date"])
        and np.array_equal(lstm["sample_index_within_basin"], dhbv["sample_index_within_basin"])
    )
    obs_diff = np.abs(lstm["observed_q_mm_d"] - dhbv["observed_q_mm_d"])
    obs_match = bool(np.allclose(lstm["observed_q_mm_d"], dhbv["observed_q_mm_d"], equal_nan=True, atol=1e-8))
    lines = [
        "# dMG-Aligned Smoke Alignment Report",
        "",
        f"- Row alignment match: `{row_match}`",
        f"- Observations identical within 1e-8: `{obs_match}`",
        f"- Max observed abs diff: `{float(np.nanmax(obs_diff))}`",
        f"- Basin count: `{summaries['dmg_lstm']['basin_count']}`",
        f"- Date range: `{summaries['dmg_lstm']['date_start']}` to `{summaries['dmg_lstm']['date_end']}`",
        f"- Sample count: `{summaries['dmg_lstm']['sample_count']}`",
        "- Units: `mm/day`",
        "",
        "## Metrics",
        "",
    ]
    for model, summary in summaries.items():
        metrics = summary["metrics"]
        lines.append(
            f"- `{model}`: NSE={metrics['nse']:.6g}, KGE={metrics['kge']:.6g}, "
            f"MAE={metrics['mae']:.6g}, RMSE={metrics['rmse']:.6g}"
        )
    lines.extend(
        [
            "",
            "Smoke outputs are not benchmark-valid; they verify dMG-aligned data, target, and export plumbing only.",
            "",
        ]
    )
    (output_dir / "dmg_aligned_smoke_alignment_report.md").write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> int:
    missing = _missing_packages()
    if missing:
        print("missing packages: " + ", ".join(missing))
        return 2
    from dmg.core.data.loaders import HydroLoader

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries: dict[str, Any] = {}
    for model_name, config_path in MODEL_CONFIGS.items():
        print(f"loading config for {model_name}: {_relative(config_path)}")
        config = _load_config(config_path)
        loader = HydroLoader(config, test_split=True, overwrite=args.overwrite_norm_stats)
        if not args.forward_only:
            losses = _train_tiny(config, loader.train_dataset, max_batches=args.max_batches)
        else:
            losses = []
        load_epoch = 0 if args.forward_only else int(config["train"]["epochs"])
        prediction = _forward_eval(config, loader.eval_dataset, load_epoch=load_epoch)
        out_name = "dmg_lstm_smoke_predictions.npz" if model_name == "dmg_lstm" else "dhbv_smoke_predictions.npz"
        summary = _flatten_export(model_name, int(config["seed"]), config, loader.eval_dataset, prediction, output_dir / out_name)
        summary["losses"] = losses
        summaries[model_name] = summary
        print(f"{model_name} wrote {summary['path']} NSE={summary['metrics']['nse']:.6g}")
    _write_json(output_dir / "dmg_aligned_smoke_summary.json", summaries)
    _alignment_report(output_dir, summaries)
    print(f"wrote alignment report: {_relative(output_dir / 'dmg_aligned_smoke_alignment_report.md')}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-batches", type=int, default=1)
    parser.add_argument("--forward-only", action="store_true")
    parser.add_argument("--overwrite-norm-stats", action="store_true")
    args = parser.parse_args()
    try:
        return run(args)
    except Exception as exc:
        print(f"run_dmg_aligned_smoke failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
