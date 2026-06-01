import argparse
import csv
import math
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
    path.parent.mkdir(parents=True, exist_ok=True)
    yaml = YAML()
    yaml.default_flow_style = False
    with path.open("w", encoding="utf-8") as fp:
        yaml.dump(data, fp)


def _seed_config(base_config: Path, seed: int, output_dir: Path) -> Path:
    cfg = _load_yaml(base_config)
    base_name = cfg["experiment_name"]
    cfg["seed"] = seed
    cfg["experiment_name"] = f"{base_name}_seed{seed}"
    path = output_dir / f"{cfg['experiment_name']}.yml"
    _write_yaml(path, cfg)
    return path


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


def _count_trainable_parameters(run_dir: Path) -> int:
    cfg = Config(run_dir / "config.yml")
    model = get_model(cfg)
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def _physical_metrics(run_dir: Path, period: str, batch_size: int) -> dict[str, Any]:
    result = _evaluate_run(run_dir=run_dir, period=period, batch_size=batch_size, inverse_transform=True)
    for metrics in result["metric_sets"]:
        if metrics["space"] == "physical":
            return metrics
    raise RuntimeError(f"No physical metrics returned for {run_dir}")


def _format_float(value: float) -> str:
    if math.isnan(value):
        return "nan"
    return f"{value:.6f}"


def _print_table(rows: list[dict[str, Any]]) -> None:
    columns = [
        "seed",
        "model",
        "mean_pinball",
        "q05_q95_cov",
        "q10_q90_cov",
        "q05_q95_width",
        "q10_q90_width",
        "q50_mae",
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
    print()
    print("summary by model")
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


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "seed",
        "model",
        "run_dir",
        "train_runtime_seconds",
        "trainable_parameters",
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
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[111, 222, 333])
    parser.add_argument("--quantum-base-config", type=Path,
                        default=Path("experiments/configs/quantumlstm_camels_50_controlled.yml"))
    parser.add_argument("--classical-base-config", type=Path,
                        default=Path("experiments/configs/classicallstm_camels_50_controlled.yml"))
    parser.add_argument("--generated-config-dir", type=Path,
                        default=Path("experiments/configs/generated_multiseed"))
    parser.add_argument("--output-csv", type=Path,
                        default=Path("experiments/results/controlled_50_multiseed_metrics.csv"))
    parser.add_argument("--period", choices=["train", "validation", "test"], default="validation")
    parser.add_argument("--eval-batch-size", type=int, default=64)
    args = parser.parse_args()

    rows = []
    base_configs = [
        ("quantumlstm", args.quantum_base_config),
        ("classicallstm", args.classical_base_config),
    ]

    for seed in args.seeds:
        for model_name, base_config in base_configs:
            config_path = _seed_config(base_config=base_config, seed=seed, output_dir=args.generated_config_dir)
            print(f"training model={model_name} seed={seed} config={config_path}")
            run_dir, runtime_seconds = _train(config_path)
            print(f"completed model={model_name} seed={seed} run_dir={run_dir} runtime_seconds={runtime_seconds:.2f}")

            metrics = _physical_metrics(run_dir=run_dir, period=args.period, batch_size=args.eval_batch_size)
            row = {
                "seed": seed,
                "model": model_name,
                "run_dir": str(run_dir),
                "train_runtime_seconds": runtime_seconds,
                "trainable_parameters": _count_trainable_parameters(run_dir),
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
            rows.append(row)

    _write_csv(args.output_csv, rows)
    print()
    print(f"aggregate csv: {args.output_csv}")
    _print_table(rows)
    _print_summary(rows)


if __name__ == "__main__":
    main()
