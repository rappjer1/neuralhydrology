"""Run a tiny local dHBV 1.0 training smoke.

This is a readiness script for the no-pretrained-assets path. It trains only a
few minibatches over 1-5 basins, writes under experiments/results/dhbv/train_smoke,
and exports a deterministic NPZ using the rating-curve-compatible field names.
It does not train a benchmark-valid model.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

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


DEFAULT_OUTPUT_DIR = ROOT / "experiments" / "results" / "dhbv" / "train_smoke"


def _configure(
    bundle: dict[str, Path],
    subset_path: Path,
    output_dir: Path,
    *,
    epochs: int,
    batch_size: int,
    seed: int,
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

    OmegaConf.update(raw_config, "mode", "train", merge=False)
    OmegaConf.update(raw_config, "seed", seed, merge=False)
    OmegaConf.update(raw_config, "device", device, merge=False)
    OmegaConf.update(raw_config, "gpu_id", 0, merge=False)
    OmegaConf.update(raw_config, "output_dir", str(output_dir), merge=False, force_add=True)
    OmegaConf.update(raw_config, "model_dir", str(output_dir / "model"), merge=False, force_add=True)
    OmegaConf.update(raw_config, "plot_dir", str(output_dir / "plot"), merge=False, force_add=True)
    OmegaConf.update(raw_config, "sim_dir", str(output_dir / "sim"), merge=False, force_add=True)
    OmegaConf.update(raw_config, "observations.data_path", str(bundle["camels_daymetv2"]), merge=False)
    OmegaConf.update(raw_config, "observations.gage_info", str(bundle["gage_id"]), merge=False)
    OmegaConf.update(raw_config, "observations.subset_path", str(subset_path), merge=False)
    OmegaConf.update(raw_config, "train.epochs", epochs, merge=False)
    OmegaConf.update(raw_config, "train.batch_size", batch_size, merge=False)
    OmegaConf.update(raw_config, "train.save_epoch", 1, merge=False)
    OmegaConf.update(raw_config, "test.batch_size", batch_size, merge=False)
    OmegaConf.update(raw_config, "sim.batch_size", batch_size, merge=False)

    if device == "cpu":
        OmegaConf.update(raw_config, "model.nn.name", "LstmModel", merge=False)

    config = initialize_config(raw_config, make_dirs=False)
    for directory_key in ("output_dir", "model_dir", "plot_dir", "sim_dir"):
        Path(config[directory_key]).mkdir(parents=True, exist_ok=True)
    return config


def _train_tiny(config: dict[str, Any], train_dataset: dict[str, Any], max_batches: int) -> list[float]:
    import torch

    from dmg.core.data import create_training_grid
    from dmg.core.utils import load_criterion, set_randomseed
    from dmg.core.utils.factory import import_data_sampler
    from dmg.core.utils.utils import save_train_state
    from dmg.models.model_handler import ModelHandler

    set_randomseed(int(config["seed"]))
    model = ModelHandler(config, verbose=True)
    loss_func = load_criterion(
        train_dataset["target"],
        config["train"]["loss_function"],
        device=config["device"],
    )
    model.loss_func = loss_func
    optimizer = torch.optim.Adadelta(model.get_parameters(), lr=float(config["train"]["lr"]))
    sampler = import_data_sampler(config["data_sampler"])(config)
    n_samples, n_minibatch, n_timesteps = create_training_grid(train_dataset["xc_nn_norm"], config)
    n_batches = max(1, min(int(max_batches), int(n_minibatch)))
    losses: list[float] = []
    print(f"training smoke grid: samples={n_samples}, minibatches={n_minibatch}, timesteps={n_timesteps}")
    for epoch in range(1, int(config["train"]["epochs"]) + 1):
        for batch in range(1, n_batches + 1):
            dataset_sample = sampler.get_training_sample(train_dataset, n_samples, n_timesteps)
            _ = model(dataset_sample)
            loss = model.calc_loss(dataset_sample)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            loss_value = float(loss.detach().cpu().item())
            losses.append(loss_value)
            print(f"epoch={epoch} batch={batch} loss={loss_value:.6g}")
        model.save_model(epoch)
        save_train_state(
            config["model_dir"],
            epoch=epoch,
            optimizer=optimizer,
            scheduler=None,
            clear_prior=True,
        )
    return losses


def _forward_export(
    config: dict[str, Any],
    eval_dataset: dict[str, Any],
    selected_basins: list[str],
    output_dir: Path,
) -> Path:
    import torch

    from dmg.models.model_handler import ModelHandler

    model = ModelHandler(config, verbose=True)
    model.load_model(int(config["train"]["epochs"]))
    model.eval()
    with torch.no_grad():
        output = model(eval_dataset, eval=True)
    streamflow = _to_numpy(output["Hbv"]["streamflow"])
    target = _to_numpy(eval_dataset["target"])
    warmup = int(config["model"].get("warmup") or 0)
    observed_after_warmup = target[warmup:, :, 0] if target.ndim == 3 else target[warmup:, :]
    date_range = _date_range(config)
    pred_dates = date_range[warmup : warmup + streamflow.shape[0]]
    observed_aligned = observed_after_warmup[: streamflow.shape[0], :]
    basin_col, date_col, sample_index, observed_flat = _flatten_by_basin(observed_aligned, selected_basins, pred_dates)
    _, _, _, pred_flat = _flatten_by_basin(streamflow, selected_basins, pred_dates)
    npz_path = output_dir / "dhbv_train_smoke_predictions.npz"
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
    return npz_path


def run_train_smoke(args: argparse.Namespace) -> int:
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    missing = _missing_packages()
    if missing:
        print("missing packages: " + ", ".join(missing))
        _print_environment_commands()
        _write_json(
            output_dir / "dhbv_train_smoke_status.json",
            {"status": "blocked_missing_dependencies", "missing_packages": missing},
        )
        return 2

    bundle = find_bundle(args.bundle_root.resolve())
    subset_path, selected_raw = _write_small_subset(bundle["subset_531"], output_dir, args.basin_count)
    selected_basins = [_format_basin(value) for value in selected_raw]
    print("selected basins: " + ", ".join(selected_basins))
    config = _configure(
        bundle,
        subset_path,
        output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        device=args.device,
    )

    from dmg.core.data.loaders import HydroLoader

    print("loading dMG HydroLoader train/test datasets")
    loader = HydroLoader(config, test_split=True, overwrite=args.overwrite_norm_stats)
    train_dataset = loader.train_dataset
    eval_dataset = loader.eval_dataset
    train_shapes = {key: list(value.shape) for key, value in train_dataset.items() if hasattr(value, "shape")}
    eval_shapes = {key: list(value.shape) for key, value in eval_dataset.items() if hasattr(value, "shape")}
    losses = _train_tiny(config, train_dataset, args.max_batches)
    finite_losses = [value for value in losses if np.isfinite(value)]
    npz_path = _forward_export(config, eval_dataset, selected_basins, output_dir)
    with np.load(npz_path) as loaded:
        pred = np.asarray(loaded["qsim_mm_d"])

    summary = {
        "status": "train_smoke_completed",
        "config_path": _relative(CONFIG_PATH),
        "basin_ids": selected_basins,
        "device": config["device"],
        "nn_model": config["model"]["nn"]["name"],
        "epochs": int(config["train"]["epochs"]),
        "max_batches": int(args.max_batches),
        "losses": losses,
        "loss_finite": bool(len(finite_losses) == len(losses) and losses),
        "loss_decreased": bool(len(losses) >= 2 and losses[-1] < losses[0]),
        "checkpoint": _relative(Path(config["model_dir"]) / f"hbv_ep{config['train']['epochs']}.pt"),
        "predictions": _relative(npz_path),
        "predictions_finite": bool(np.all(np.isfinite(pred))),
        "predicted_q_mm_d_min": float(np.nanmin(pred)),
        "predicted_q_mm_d_max": float(np.nanmax(pred)),
        "train_tensor_shapes": train_shapes,
        "eval_tensor_shapes": eval_shapes,
    }
    _write_json(output_dir / "dhbv_train_smoke_status.json", summary)
    print(f"loss finite: {summary['loss_finite']}")
    print(f"loss decreased: {summary['loss_decreased']}")
    print(f"checkpoint: {summary['checkpoint']}")
    print(f"predictions finite: {summary['predictions_finite']}")
    print(f"wrote train smoke predictions: {_relative(npz_path)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, default=DEFAULT_BUNDLE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--basin-count", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-batches", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--seed", type=int, default=111)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--overwrite-norm-stats", action="store_true")
    args = parser.parse_args()

    if args.basin_count < 1 or args.basin_count > 5:
        print("--basin-count must be between 1 and 5", file=sys.stderr)
        return 1
    if args.epochs < 1:
        print("--epochs must be at least 1", file=sys.stderr)
        return 1
    if args.max_batches < 1:
        print("--max-batches must be at least 1", file=sys.stderr)
        return 1
    try:
        return run_train_smoke(args)
    except Exception as exc:
        print(f"run_dhbv_train_smoke failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
