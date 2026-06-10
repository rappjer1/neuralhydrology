"""Run dMG-aligned LSTM/dHBV pilot or full-seed training and export.

The full dMG configs are long-running by default. This runner adds explicit
pilot, status, skip, and resume controls so a full 531-basin run is not started
accidentally.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import OmegaConf

from run_dmg_aligned_smoke import (
    DEFAULT_CONFIG_DIR,
    EXTERNAL_REPO,
    ROOT,
    _flatten_export,
    _forward_eval,
    _metric_values,
    _missing_packages,
    _relative,
    _write_json,
)


DEFAULT_BASE_OUTPUT_DIR = ROOT / "experiments" / "results" / "dmg_aligned_benchmark"
DEFAULT_FULL_OUTPUT_DIR = DEFAULT_BASE_OUTPUT_DIR / "full_seed111"
DEFAULT_PILOT_OUTPUT_DIR = DEFAULT_BASE_OUTPUT_DIR / "pilot_seed111"
LOG_DIR = DEFAULT_BASE_OUTPUT_DIR / "logs"
MODEL_KEYS = ("dmg_lstm", "dhbv")
CLI_MODEL_TO_KEYS = {
    "lstm": ("dmg_lstm",),
    "dhbv": ("dhbv",),
    "both": MODEL_KEYS,
}
CHECKPOINT_RE = re.compile(r"^(?P<name>.+)_ep(?P<epoch>\d+)\.pt$")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _parse_device(device: str) -> tuple[str, int]:
    value = device.strip().lower()
    if value == "cpu":
        return "cpu", 0
    if value == "cuda":
        return "cuda", 0
    if value.startswith("cuda:"):
        return "cuda", int(value.split(":", 1)[1])
    raise ValueError(f"unsupported device {device!r}; expected cpu, cuda, or cuda:N")


def _model_keys(selection: str) -> tuple[str, ...]:
    return CLI_MODEL_TO_KEYS[selection]


def _config_path(model_key: str, seed: int) -> Path:
    filename = "dmg_lstm_full_seed{seed}.yaml" if model_key == "dmg_lstm" else "dhbv_full_seed{seed}.yaml"
    return DEFAULT_CONFIG_DIR / filename.format(seed=seed)


def _run_label(args: argparse.Namespace) -> str:
    return f"pilot_seed{args.seed}" if args.pilot else f"full_seed{args.seed}"


def _expected_prediction_path(output_dir: Path, model_key: str, seed: int, *, pilot: bool) -> Path:
    label = "pilot" if pilot else "full"
    return output_dir / f"{model_key}_{label}_seed{seed}_predictions.npz"


def _alignment_report_path(output_dir: Path, seed: int, *, pilot: bool) -> Path:
    label = "pilot" if pilot else "full"
    return output_dir / f"dmg_aligned_{label}_seed{seed}_alignment_report.md"


def _metrics_path(output_dir: Path, seed: int, *, pilot: bool) -> Path:
    label = "pilot" if pilot else "full"
    return output_dir / f"dmg_aligned_{label}_seed{seed}_metrics.csv"


def _summary_path(output_dir: Path, seed: int, *, pilot: bool) -> Path:
    label = "pilot" if pilot else "full"
    return output_dir / f"dmg_aligned_{label}_seed{seed}_summary.json"


def _report_path(output_dir: Path, seed: int, *, pilot: bool) -> Path:
    label = "pilot" if pilot else "full"
    return output_dir / f"dmg_aligned_{label}_seed{seed}_report.md"


def _model_run_dir(output_dir: Path, model_key: str, seed: int) -> Path:
    return output_dir / "runs" / model_key / f"seed{seed}"


def _checkpoint_names_from_config(raw: Any) -> list[str]:
    model = raw.get("model", {})
    names: list[str] = []
    phy = model.get("phy")
    if phy:
        phy_name = phy.get("name")
        if isinstance(phy_name, str):
            names.append(phy_name)
        else:
            names.extend(str(value) for value in phy_name)
    nn = model.get("nn")
    if nn and not phy:
        names.append(str(nn.get("name")))
    return [name.lower() for name in names if name]


def _checkpoint_epochs(model_dir: Path, checkpoint_names: list[str]) -> dict[str, list[int]]:
    epochs: dict[str, list[int]] = {name: [] for name in checkpoint_names}
    if not model_dir.exists():
        return epochs
    for path in model_dir.glob("*.pt"):
        match = CHECKPOINT_RE.match(path.name)
        if not match:
            continue
        name = match.group("name").lower()
        if name in epochs:
            epochs[name].append(int(match.group("epoch")))
    return {name: sorted(values) for name, values in epochs.items()}


def _trainer_state_epochs(model_dir: Path) -> list[int]:
    if not model_dir.exists():
        return []
    values: list[int] = []
    for path in model_dir.glob("trainer_state_ep*.pt"):
        match = re.search(r"trainer_state_ep(\d+)\.pt$", path.name)
        if match:
            values.append(int(match.group(1)))
    return sorted(values)


def _latest_complete_checkpoint(model_dir: Path, checkpoint_names: list[str]) -> int | None:
    checkpoints = _checkpoint_epochs(model_dir, checkpoint_names)
    if not checkpoints or any(not epochs for epochs in checkpoints.values()):
        return None
    common = set(next(iter(checkpoints.values())))
    for epochs in checkpoints.values():
        common &= set(epochs)
    return max(common) if common else None


def _latest_resumable_checkpoint(model_dir: Path, checkpoint_names: list[str]) -> int | None:
    latest_model = _latest_complete_checkpoint(model_dir, checkpoint_names)
    if latest_model is None:
        return None
    trainer_states = set(_trainer_state_epochs(model_dir))
    candidates = [
        epoch
        for epoch in range(1, latest_model + 1)
        if epoch in trainer_states
        and all(epoch in epochs for epochs in _checkpoint_epochs(model_dir, checkpoint_names).values())
    ]
    return max(candidates) if candidates else None


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as loaded:
        return {name: np.asarray(loaded[name]) for name in loaded.files}


def _metric_median_per_basin(path: Path) -> dict[str, float]:
    arrays = _load_npz(path)
    basin_ids = arrays["basin_id"]
    obs = arrays["observed_q_mm_d"]
    pred = arrays["qsim_mm_d"]
    nse_values: list[float] = []
    kge_values: list[float] = []
    for basin in np.unique(basin_ids):
        mask = basin_ids == basin
        metrics = _metric_values(obs[mask], pred[mask])
        if np.isfinite(metrics["nse"]):
            nse_values.append(float(metrics["nse"]))
        if np.isfinite(metrics["kge"]):
            kge_values.append(float(metrics["kge"]))
    return {
        "median_per_basin_nse": float(np.median(nse_values)) if nse_values else math.nan,
        "median_per_basin_kge": float(np.median(kge_values)) if kge_values else math.nan,
        "per_basin_count": int(len(np.unique(basin_ids))),
    }


def _write_metrics_csv(path: Path, summaries: dict[str, Any]) -> None:
    fields = [
        "model",
        "seed",
        "sample_count",
        "basin_count",
        "date_start",
        "date_end",
        "nse",
        "kge",
        "mae",
        "rmse",
        "bias",
        "median_per_basin_nse",
        "median_per_basin_kge",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        for model_key, summary in summaries.items():
            metrics = summary.get("metrics", {})
            row = {
                "model": model_key,
                "seed": summary.get("seed", ""),
                "sample_count": summary.get("sample_count", ""),
                "basin_count": summary.get("basin_count", ""),
                "date_start": summary.get("date_start", ""),
                "date_end": summary.get("date_end", ""),
                "nse": metrics.get("nse", math.nan),
                "kge": metrics.get("kge", math.nan),
                "mae": metrics.get("mae", math.nan),
                "rmse": metrics.get("rmse", math.nan),
                "bias": metrics.get("bias", math.nan),
                "median_per_basin_nse": metrics.get("median_per_basin_nse", math.nan),
                "median_per_basin_kge": metrics.get("median_per_basin_kge", math.nan),
            }
            writer.writerow(row)


def _write_alignment_report(output_dir: Path, summaries: dict[str, Any], seed: int, *, pilot: bool) -> dict[str, Any] | None:
    lstm_path = _expected_prediction_path(output_dir, "dmg_lstm", seed, pilot=pilot)
    dhbv_path = _expected_prediction_path(output_dir, "dhbv", seed, pilot=pilot)
    if not lstm_path.exists() or not dhbv_path.exists():
        return None

    lstm = _load_npz(lstm_path)
    dhbv = _load_npz(dhbv_path)
    row_match = bool(
        np.array_equal(lstm["basin_id"], dhbv["basin_id"])
        and np.array_equal(lstm["date"], dhbv["date"])
        and np.array_equal(lstm["sample_index_within_basin"], dhbv["sample_index_within_basin"])
    )
    obs_diff = np.abs(lstm["observed_q_mm_d"] - dhbv["observed_q_mm_d"])
    obs_match = bool(np.allclose(lstm["observed_q_mm_d"], dhbv["observed_q_mm_d"], equal_nan=True, atol=1e-8))
    result = {
        "row_alignment_match": row_match,
        "observations_identical_within_1e-8": obs_match,
        "max_observed_abs_diff": float(np.nanmax(obs_diff)),
        "sample_count": int(lstm["basin_id"].shape[0]),
        "basin_count": int(len(np.unique(lstm["basin_id"]))),
        "date_start": str(lstm["date"][0]),
        "date_end": str(lstm["date"][-1]),
    }
    label = "pilot" if pilot else "full"
    lines = [
        f"# dMG-Aligned {label.title()} Seed {seed} Alignment Report",
        "",
        f"- Row alignment match: `{row_match}`",
        f"- Observations identical within 1e-8: `{obs_match}`",
        f"- Max observed abs diff: `{result['max_observed_abs_diff']}`",
        f"- Basin count: `{result['basin_count']}`",
        f"- Date range: `{result['date_start']}` to `{result['date_end']}`",
        f"- Sample count: `{result['sample_count']}`",
        "- Units: `mm/day`",
        "",
        "## Metrics",
        "",
    ]
    for model_key, summary in summaries.items():
        metrics = summary.get("metrics", {})
        lines.append(
            f"- `{model_key}`: NSE={metrics.get('nse'):.6g}, KGE={metrics.get('kge'):.6g}, "
            f"MAE={metrics.get('mae'):.6g}, RMSE={metrics.get('rmse'):.6g}, "
            f"median basin NSE={metrics.get('median_per_basin_nse'):.6g}, "
            f"median basin KGE={metrics.get('median_per_basin_kge'):.6g}"
        )
    if pilot:
        lines.extend(["", "Pilot outputs are not benchmark-valid; they verify full-data training/export plumbing."])
    _alignment_report_path(output_dir, seed, pilot=pilot).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def _write_report(output_dir: Path, summaries: dict[str, Any], seed: int, *, pilot: bool) -> None:
    label = "pilot" if pilot else "full"
    lines = [
        f"# dMG-Aligned {label.title()} Seed {seed} Report",
        "",
        "- Period label: `dmg_simulation` / dMG test window post-warmup",
        f"- Output directory: `{_relative(output_dir)}`",
        f"- Metrics CSV: `{_relative(_metrics_path(output_dir, seed, pilot=pilot))}`",
        f"- Alignment report: `{_relative(_alignment_report_path(output_dir, seed, pilot=pilot))}`",
        "",
        "## Metrics",
        "",
    ]
    for model_key, summary in summaries.items():
        metrics = summary.get("metrics", {})
        lines.append(
            f"- `{model_key}`: NSE={metrics.get('nse'):.6g}, KGE={metrics.get('kge'):.6g}, "
            f"MAE={metrics.get('mae'):.6g}, RMSE={metrics.get('rmse'):.6g}, "
            f"bias={metrics.get('bias'):.6g}, median basin NSE={metrics.get('median_per_basin_nse'):.6g}, "
            f"median basin KGE={metrics.get('median_per_basin_kge'):.6g}"
        )
    if pilot:
        lines.extend(["", "Pilot metrics are not benchmark-valid because training uses a short epoch override."])
    _report_path(output_dir, seed, pilot=pilot).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _print_status(args: argparse.Namespace) -> int:
    output_dir = args.output_dir.resolve()
    print(f"status output_dir: {_relative(output_dir)}")
    print(f"seed: {args.seed}")
    print(f"mode: {'pilot' if args.pilot else 'full'}")
    for model_key in _model_keys(args.model):
        config_path = _config_path(model_key, args.seed)
        run_dir = _model_run_dir(output_dir, model_key, args.seed)
        model_dir = run_dir / "model"
        raw = OmegaConf.load(config_path) if config_path.exists() else {}
        names = _checkpoint_names_from_config(raw) if config_path.exists() else []
        checkpoint_epochs = _checkpoint_epochs(model_dir, names)
        trainer_epochs = _trainer_state_epochs(model_dir)
        prediction_path = _expected_prediction_path(output_dir, model_key, args.seed, pilot=args.pilot)
        print("")
        print(f"[{model_key}]")
        print(f"  config: {_relative(config_path)} exists={config_path.exists()}")
        print(f"  run_dir: {_relative(run_dir)} exists={run_dir.exists()}")
        print(f"  model_dir: {_relative(model_dir)} exists={model_dir.exists()}")
        print(f"  checkpoint_names: {', '.join(names) if names else '(unknown)'}")
        print(f"  checkpoint_epochs: {checkpoint_epochs}")
        print(f"  trainer_state_epochs: {trainer_epochs}")
        print(f"  latest_complete_checkpoint: {_latest_complete_checkpoint(model_dir, names)}")
        print(f"  latest_resumable_checkpoint: {_latest_resumable_checkpoint(model_dir, names)}")
        print(f"  prediction_export: {_relative(prediction_path)} exists={prediction_path.exists()}")
    alignment_path = _alignment_report_path(output_dir, args.seed, pilot=args.pilot)
    metrics_path = _metrics_path(output_dir, args.seed, pilot=args.pilot)
    summary_path = _summary_path(output_dir, args.seed, pilot=args.pilot)
    print("")
    print(f"alignment_report: {_relative(alignment_path)} exists={alignment_path.exists()}")
    print(f"metrics_csv: {_relative(metrics_path)} exists={metrics_path.exists()}")
    print(f"summary_json: {_relative(summary_path)} exists={summary_path.exists()}")
    return 0


def _apply_overrides(
    raw: Any,
    *,
    model_key: str,
    seed: int,
    output_dir: Path,
    device: str,
    max_epochs: int | None,
    pilot: bool,
    resume_epoch: int,
) -> Any:
    device_name, gpu_id = _parse_device(device)
    run_dir = _model_run_dir(output_dir, model_key, seed)
    epochs = int(max_epochs) if max_epochs is not None else int(raw["train"]["epochs"])
    if pilot and max_epochs is None:
        epochs = 5

    OmegaConf.update(raw, "seed", int(seed), merge=True)
    OmegaConf.update(raw, "device", device_name, merge=True)
    OmegaConf.update(raw, "gpu_id", int(gpu_id), merge=True)
    OmegaConf.update(raw, "output_dir", str(run_dir), merge=True)
    OmegaConf.update(raw, "model_dir", str(run_dir / "model"), merge=True)
    OmegaConf.update(raw, "plot_dir", str(run_dir / "plot"), merge=True)
    OmegaConf.update(raw, "sim_dir", str(run_dir / "sim"), merge=True)
    OmegaConf.update(raw, "train.epochs", int(epochs), merge=True)
    OmegaConf.update(raw, "train.start_epoch", int(resume_epoch), merge=True)
    OmegaConf.update(raw, "test.test_epoch", int(epochs), merge=True)
    if pilot or max_epochs is not None:
        OmegaConf.update(raw, "train.save_epoch", 1, merge=True)
    return raw


def _load_config_with_overrides(
    config_path: Path,
    *,
    model_key: str,
    seed: int,
    output_dir: Path,
    device: str,
    max_epochs: int | None,
    pilot: bool,
    resume_epoch: int,
) -> dict[str, Any]:
    source_path = EXTERNAL_REPO / "src"
    if str(source_path) not in sys.path:
        sys.path.insert(0, str(source_path))
    from dmg.core.utils import initialize_config

    raw = OmegaConf.load(config_path)
    raw = _apply_overrides(
        raw,
        model_key=model_key,
        seed=seed,
        output_dir=output_dir,
        device=device,
        max_epochs=max_epochs,
        pilot=pilot,
        resume_epoch=resume_epoch,
    )
    config_copy = output_dir / f"{model_key}_{'pilot' if pilot else 'full'}_seed{seed}_resolved_config.yaml"
    config_copy.parent.mkdir(parents=True, exist_ok=True)
    config_copy.write_text(OmegaConf.to_yaml(raw, resolve=False), encoding="utf-8")
    cfg = initialize_config(raw, make_dirs=False)
    for key in ("output_dir", "model_dir", "plot_dir", "sim_dir"):
        Path(cfg[key]).mkdir(parents=True, exist_ok=True)
    return cfg


def _run_training(config: dict[str, Any]) -> None:
    from dmg import ModelHandler
    from dmg.core.utils import import_data_loader, import_trainer, set_randomseed

    set_randomseed(int(config["seed"]))
    model = ModelHandler(config, verbose=True)
    data_loader_cls = import_data_loader(config["data_loader"])
    data_loader = data_loader_cls(config, test_split=True, overwrite=False)
    trainer_cls = import_trainer(config["trainer"])
    trainer = trainer_cls(
        config,
        model,
        train_dataset=data_loader.train_dataset,
        eval_dataset=data_loader.eval_dataset,
        verbose=True,
    )
    trainer.train()


def _export(config: dict[str, Any], model_key: str, output_dir: Path, *, pilot: bool) -> dict[str, Any]:
    from dmg.core.data.loaders import HydroLoader

    loader = HydroLoader(config, test_split=True, overwrite=False)
    prediction = _forward_eval(config, loader.eval_dataset, load_epoch=int(config["train"]["epochs"]))
    path = _expected_prediction_path(output_dir, model_key, int(config["seed"]), pilot=pilot)
    summary = _flatten_export(model_key, int(config["seed"]), config, loader.eval_dataset, prediction, path)
    summary["seed"] = int(config["seed"])
    summary["metrics"].update(_metric_median_per_basin(path))
    return summary


def _write_log(payload: dict[str, Any]) -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = LOG_DIR / f"dmg_aligned_seed{payload['seed']}_{payload['mode']}_{stamp}.json"
    _write_json(path, payload)
    return path


def run(args: argparse.Namespace) -> int:
    missing = _missing_packages()
    if missing:
        print("missing packages: " + ", ".join(missing))
        return 2
    source_path = EXTERNAL_REPO / "src"
    if str(source_path) not in sys.path:
        sys.path.insert(0, str(source_path))

    if args.status:
        return _print_status(args)

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_models = _model_keys(args.model)
    summaries: dict[str, Any] = {}
    model_logs: list[dict[str, Any]] = []
    start = time.monotonic()
    started_at = _utc_now()
    mode = "pilot" if args.pilot else "full"

    for model_key in selected_models:
        config_path = _config_path(model_key, args.seed)
        if not config_path.exists():
            raise FileNotFoundError(f"missing config for {model_key}: {config_path}")

        expected_export = _expected_prediction_path(output_dir, model_key, args.seed, pilot=args.pilot)
        if args.skip_existing and expected_export.exists():
            print(f"skipping {model_key}; export exists: {_relative(expected_export)}")
            arrays = _load_npz(expected_export)
            metrics = _metric_values(arrays["observed_q_mm_d"], arrays["qsim_mm_d"])
            metrics.update(_metric_median_per_basin(expected_export))
            summaries[model_key] = {
                "path": _relative(expected_export),
                "seed": int(args.seed),
                "sample_count": int(arrays["basin_id"].shape[0]),
                "basin_count": int(len(np.unique(arrays["basin_id"]))),
                "date_start": str(arrays["date"][0]),
                "date_end": str(arrays["date"][-1]),
                "metrics": metrics,
                "skipped_existing": True,
            }
            model_logs.append({"model": model_key, "skipped_existing": True, "export": _relative(expected_export)})
            continue

        raw = OmegaConf.load(config_path)
        run_dir = _model_run_dir(output_dir, model_key, args.seed)
        model_dir = run_dir / "model"
        checkpoint_names = _checkpoint_names_from_config(raw)
        resume_epoch = 0
        if args.resume:
            latest = _latest_resumable_checkpoint(model_dir, checkpoint_names)
            if latest is None:
                print(
                    f"resume requested for {model_key}, but no complete model checkpoint plus trainer_state was found in "
                    f"{_relative(model_dir)}"
                )
                return 3
            resume_epoch = latest

        config = _load_config_with_overrides(
            config_path,
            model_key=model_key,
            seed=args.seed,
            output_dir=output_dir,
            device=args.device,
            max_epochs=args.max_epochs,
            pilot=args.pilot,
            resume_epoch=resume_epoch,
        )
        target_epoch = int(config["train"]["epochs"])
        if args.resume and resume_epoch >= target_epoch:
            print(f"{model_key} already has resumable epoch {resume_epoch} >= target epoch {target_epoch}; exporting only")
        else:
            print(
                f"training {model_key}: mode={mode} seed={args.seed} device={args.device} "
                f"epochs={target_epoch} start_epoch={resume_epoch}"
            )
            train_start = time.monotonic()
            _run_training(config)
            train_seconds = time.monotonic() - train_start
            model_logs.append(
                {
                    "model": model_key,
                    "trained": True,
                    "train_seconds": train_seconds,
                    "config": _relative(config_path),
                    "output_dir": _relative(Path(config["output_dir"])),
                    "model_dir": _relative(Path(config["model_dir"])),
                    "target_epoch": target_epoch,
                    "resume_epoch": resume_epoch,
                }
            )

        print(f"exporting {model_key}: {_relative(expected_export)}")
        summary = _export(config, model_key, output_dir, pilot=args.pilot)
        summaries[model_key] = summary
        metrics = summary["metrics"]
        print(
            f"{model_key} metrics: NSE={metrics['nse']:.6g} KGE={metrics['kge']:.6g} "
            f"MAE={metrics['mae']:.6g} RMSE={metrics['rmse']:.6g} "
            f"median_basin_NSE={metrics['median_per_basin_nse']:.6g}"
        )

    alignment = _write_alignment_report(output_dir, summaries, args.seed, pilot=args.pilot)
    _write_metrics_csv(_metrics_path(output_dir, args.seed, pilot=args.pilot), summaries)
    _write_json(_summary_path(output_dir, args.seed, pilot=args.pilot), summaries)
    _write_report(output_dir, summaries, args.seed, pilot=args.pilot)

    runtime_seconds = time.monotonic() - start
    log_payload = {
        "started_at": started_at,
        "ended_at": _utc_now(),
        "runtime_seconds": runtime_seconds,
        "mode": mode,
        "seed": int(args.seed),
        "device": args.device,
        "model_selection": args.model,
        "output_dir": _relative(output_dir),
        "max_epochs": args.max_epochs,
        "resume": bool(args.resume),
        "skip_existing": bool(args.skip_existing),
        "models": model_logs,
        "summaries": summaries,
        "alignment": alignment,
    }
    log_path = _write_log(log_payload)
    _write_json(output_dir / "runtime_log.json", log_payload)

    print(f"wrote metrics: {_relative(_metrics_path(output_dir, args.seed, pilot=args.pilot))}")
    if alignment is not None:
        print(f"wrote alignment report: {_relative(_alignment_report_path(output_dir, args.seed, pilot=args.pilot))}")
    else:
        print("alignment report skipped; both model exports were not available")
    print(f"wrote report: {_relative(_report_path(output_dir, args.seed, pilot=args.pilot))}")
    print(f"wrote log: {_relative(log_path)}")
    print(f"runtime_seconds: {runtime_seconds:.1f}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(CLI_MODEL_TO_KEYS), default="both")
    parser.add_argument("--seed", type=int, default=111)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--pilot", action="store_true", help="Use full 531-basin data with short pilot epochs.")
    parser.add_argument("--max-epochs", type=int, default=None, help="Override train.epochs and test.test_epoch.")
    parser.add_argument("--resume", action="store_true", help="Resume from a complete dMG checkpoint/trainer state pair.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip model work when the expected export already exists.")
    parser.add_argument("--status", action="store_true", help="Print configs/checkpoints/exports/metrics status and exit.")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = DEFAULT_PILOT_OUTPUT_DIR if args.pilot else DEFAULT_FULL_OUTPUT_DIR
    if args.max_epochs is not None and args.max_epochs < 1:
        parser.error("--max-epochs must be >= 1")
    started_at = _utc_now()
    start = time.monotonic()
    try:
        return run(args)
    except Exception as exc:
        output_dir = args.output_dir.resolve()
        payload = {
            "started_at": started_at,
            "ended_at": _utc_now(),
            "runtime_seconds": time.monotonic() - start,
            "status": "failed",
            "error": str(exc),
            "mode": "pilot" if args.pilot else "full",
            "seed": int(args.seed),
            "device": args.device,
            "model_selection": args.model,
            "output_dir": _relative(output_dir),
            "max_epochs": args.max_epochs,
            "resume": bool(args.resume),
            "skip_existing": bool(args.skip_existing),
            "status_only": bool(args.status),
        }
        log_path = _write_log(payload)
        _write_json(output_dir / "runtime_log_failed.json", payload)
        print(f"wrote failure log: {_relative(log_path)}", file=sys.stderr)
        print(f"run_dmg_aligned_full_seed failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
