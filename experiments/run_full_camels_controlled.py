import argparse
import csv
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML

from evaluate_quantile_runs import _evaluate_run
from neuralhydrology.modelzoo import get_model
from neuralhydrology.utils.config import Config


METRIC_COLUMNS = [
    "mean_pinball",
    "q05_q95_cov",
    "q10_q90_cov",
    "q05_q95_width",
    "q10_q90_width",
    "q50_mae",
    "high_q05_q95_cov",
    "high_q50_mae",
    "high_mean_pinball",
]


def _load_yaml(path: Path) -> dict[str, Any]:
    yaml = YAML(typ="safe")
    with path.open("r", encoding="utf-8") as fp:
        return yaml.load(fp)


def _write_yaml(path: Path, data: dict[str, Any]) -> None:
    yaml = YAML()
    yaml.default_flow_style = False
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        yaml.dump(data, fp)


def _available_camels_basins(data_dir: Path, forcing: str) -> list[str]:
    forcing_dir = data_dir / "basin_mean_forcing" / forcing
    streamflow_dir = data_dir / "usgs_streamflow"
    forcing_basins = {path.name.split("_")[0] for path in forcing_dir.rglob("*_forcing_leap.txt")}
    streamflow_basins = {path.name.split("_")[0] for path in streamflow_dir.rglob("*_streamflow_qc.txt")}
    return sorted(forcing_basins & streamflow_basins)


def _write_basin_list(config_path: Path, basin_list_path: Path) -> int:
    cfg = _load_yaml(config_path)
    data_dir = Path(cfg["data_dir"])
    forcing = cfg["forcings"][0]
    basins = _available_camels_basins(data_dir=data_dir, forcing=forcing)
    if not basins:
        raise RuntimeError(f"No basins found with both {forcing} forcing and streamflow files in {data_dir}.")

    basin_list_path.parent.mkdir(parents=True, exist_ok=True)
    basin_list_path.write_text("\n".join(basins) + "\n", encoding="utf-8")
    return len(basins)


def _seed_config(base_config: Path, seed: int) -> Path:
    cfg = _load_yaml(base_config)
    current_seed = cfg.get("seed")
    if current_seed == seed:
        return base_config

    cfg["seed"] = seed
    cfg["experiment_name"] = re.sub(r"seed\d+", f"seed{seed}", cfg["experiment_name"])
    if f"seed{seed}" not in cfg["experiment_name"]:
        cfg["experiment_name"] = f"{cfg['experiment_name']}_seed{seed}"

    output_path = base_config.parent / f"{Path(cfg['experiment_name']).name}.yml"
    _write_yaml(output_path, cfg)
    return output_path


def _extract_run_dir(output: str) -> Path:
    match = re.search(r"Folder structure created at (.+)", output)
    if not match:
        raise RuntimeError("Could not find run directory in training output.")
    return Path(match.group(1).strip())


def _train(config_path: Path) -> tuple[Path, float]:
    command = [
        sys.executable,
        "-m",
        "neuralhydrology.nh_run",
        "train",
        "--config-file",
        str(config_path),
    ]
    start = time.perf_counter()
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    runtime_seconds = time.perf_counter() - start
    return _extract_run_dir(completed.stdout + completed.stderr), runtime_seconds


def _parameter_counts(run_dir: Path) -> dict[str, int]:
    cfg = Config(run_dir / "config.yml")
    model = get_model(cfg)
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "frozen_parameters": total - trainable,
    }


def _model_variant(cfg: Config) -> str:
    if cfg.model == "quantumlstm" and cfg.freeze_quantum_layer:
        return "quantumlstm_frozen"
    return cfg.model


def _physical_metrics(run_dir: Path, period: str, batch_size: int) -> dict[str, Any]:
    result = _evaluate_run(run_dir=run_dir, period=period, batch_size=batch_size, inverse_transform=True)
    for metrics in result["metric_sets"]:
        if metrics["space"] == "physical":
            return metrics
    raise RuntimeError(f"No physical metrics returned for {run_dir}.")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "model",
        "seed",
        "run_dir",
        "train_runtime_seconds",
        "basin_count",
        "total_parameters",
        "trainable_parameters",
        "frozen_parameters",
        *METRIC_COLUMNS,
    ]
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _read_existing_csv(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            parsed = {
                "model": row["model"],
                "seed": int(row["seed"]),
                "run_dir": row["run_dir"],
                "train_runtime_seconds": float(row["train_runtime_seconds"]),
                "basin_count": int(row["basin_count"]),
                "total_parameters": int(row["total_parameters"]),
                "trainable_parameters": int(row["trainable_parameters"]),
                "frozen_parameters": int(row["frozen_parameters"]),
            }
            for metric in METRIC_COLUMNS:
                parsed[metric] = float(row[metric])
            rows.append(parsed)
    return rows


def _format_float(value: float) -> str:
    return f"{value:.6f}"


def _print_table(rows: list[dict[str, Any]]) -> None:
    columns = [
        "seed",
        "model",
        "mean_pinball",
        "q50_mae",
        "q05_q95_cov",
        "q05_q95_width",
        "high_q05_q95_cov",
        "high_q50_mae",
        "high_mean_pinball",
        "train_runtime_seconds",
        "run_dir",
    ]
    print(" | ".join(columns))
    print(" | ".join("-" * len(column) for column in columns))
    for row in rows:
        values = []
        for column in columns:
            value = row[column]
            values.append(_format_float(value) if isinstance(value, float) else str(value))
        print(" | ".join(values))


def _print_summary(rows: list[dict[str, Any]]) -> None:
    if len(rows) <= 1:
        return
    print()
    print("mean +/- std by model")
    columns = ["model"]
    for metric in METRIC_COLUMNS:
        columns.extend([f"{metric}_mean", f"{metric}_std"])
    print(" | ".join(columns))
    print(" | ".join("-" * len(column) for column in columns))
    for model in sorted({row["model"] for row in rows}):
        model_rows = [row for row in rows if row["model"] == model]
        values = [model]
        for metric in METRIC_COLUMNS:
            metric_values = [float(row[metric]) for row in model_rows]
            values.append(_format_float(statistics.mean(metric_values)))
            values.append(_format_float(statistics.stdev(metric_values)) if len(metric_values) > 1 else "nan")
        print(" | ".join(values))

    print()
    print("metric ranking by mean")
    for metric in ["mean_pinball", "q50_mae", "high_mean_pinball"]:
        model_means = []
        for model in sorted({row["model"] for row in rows}):
            model_rows = [row for row in rows if row["model"] == model]
            model_means.append((model, statistics.mean(float(row[metric]) for row in model_rows)))
        ranking = ", ".join(f"{model}={value:.6f}" for model, value in sorted(model_means, key=lambda item: item[1]))
        print(f"{metric}: {ranking}")

    runtimes = [row["train_runtime_seconds"] for row in rows]
    print(f"mean training runtime seconds: {statistics.mean(runtimes):.2f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", type=Path, default=[
        Path("experiments/configs/full_camels/classicallstm_full_camels_seed111.yml"),
        Path("experiments/configs/full_camels/quantumlstm_full_camels_seed111.yml"),
        Path("experiments/configs/full_camels/quantumlstm_frozen_full_camels_seed111.yml"),
    ])
    parser.add_argument("--seeds", nargs="+", type=int, default=[111])
    parser.add_argument("--basin-list", type=Path,
                        default=Path("experiments/basin_lists/camels_full_available.txt"))
    parser.add_argument("--include-existing-csv", nargs="*", type=Path, default=[])
    parser.add_argument("--output-csv", type=Path,
                        default=Path("experiments/results/full_camels_multiseed_metrics.csv"))
    parser.add_argument("--period", choices=["train", "validation", "test"], default="validation")
    parser.add_argument("--eval-batch-size", type=int, default=64)
    args = parser.parse_args()

    basin_count = _write_basin_list(config_path=args.configs[0], basin_list_path=args.basin_list)
    print(f"basin list: {args.basin_list}")
    print(f"number of basins: {basin_count}")

    rows = []
    seen = set()
    for existing_csv in args.include_existing_csv:
        for row in _read_existing_csv(existing_csv):
            key = (row["model"], row["seed"], row["run_dir"])
            if key not in seen:
                rows.append(row)
                seen.add(key)

    for seed in args.seeds:
        for base_config_path in args.configs:
            config_path = _seed_config(base_config=base_config_path, seed=seed)
            cfg = Config(config_path)
            variant = _model_variant(cfg)
            print(f"training model={variant} seed={seed} config={config_path}")
            run_dir, runtime_seconds = _train(config_path)
            print(f"completed model={variant} seed={seed} run_dir={run_dir} runtime_seconds={runtime_seconds:.2f}")

            metrics = _physical_metrics(run_dir=run_dir, period=args.period, batch_size=args.eval_batch_size)
            row = {
                "model": variant,
                "seed": cfg.as_dict().get("seed"),
                "run_dir": str(run_dir),
                "train_runtime_seconds": runtime_seconds,
                "basin_count": basin_count,
                **_parameter_counts(run_dir),
                "mean_pinball": metrics["mean_pinball_loss"],
                "q05_q95_cov": metrics["q05_q95_coverage"],
                "q10_q90_cov": metrics["q10_q90_coverage"],
                "q05_q95_width": metrics["q05_q95_width"],
                "q10_q90_width": metrics["q10_q90_width"],
                "q50_mae": metrics["q50_mae"],
                "high_q05_q95_cov": metrics["high_q05_q95_coverage"],
                "high_q50_mae": metrics["high_q50_mae"],
                "high_mean_pinball": metrics["high_mean_pinball_loss"],
            }
            key = (row["model"], row["seed"], row["run_dir"])
            if key not in seen:
                rows.append(row)
                seen.add(key)

    _write_csv(args.output_csv, rows)
    print()
    print(f"metrics csv: {args.output_csv}")
    _print_table(rows)
    _print_summary(rows)


if __name__ == "__main__":
    main()
