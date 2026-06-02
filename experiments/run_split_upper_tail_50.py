import argparse
import csv
import statistics
from pathlib import Path
from typing import Any

from run_full_camels_controlled import (
    METRIC_COLUMNS,
    _format_float,
    _model_variant,
    _parameter_counts,
    _physical_metrics,
    _seed_config,
    _train,
)
from neuralhydrology.utils.config import Config


def _count_basins(path: Path) -> int:
    return len([line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()])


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", type=Path, default=[
        Path("experiments/configs/splitupperclassicallstm_camels_50.yml"),
        Path("experiments/configs/splitupperquantumfrozenlstm_camels_50.yml"),
        Path("experiments/configs/splitupperrandompairfeaturelstm_camels_50.yml"),
    ])
    parser.add_argument("--seeds", nargs="+", type=int, default=[111, 222, 333])
    parser.add_argument("--basin-list", type=Path,
                        default=Path("experiments/basin_lists/camels_50_basin_diagnostic.txt"))
    parser.add_argument("--output-csv", type=Path,
                        default=Path("experiments/results/split_upper_tail_50_metrics.csv"))
    parser.add_argument("--period", choices=["train", "validation", "test"], default="validation")
    parser.add_argument("--eval-batch-size", type=int, default=64)
    args = parser.parse_args()

    basin_count = _count_basins(args.basin_list)
    print(f"basin list: {args.basin_list}")
    print(f"number of basins: {basin_count}")

    rows = []
    for seed in args.seeds:
        for base_config_path in args.configs:
            config_path = _seed_config(base_config=base_config_path, seed=seed)
            cfg = Config(config_path)
            variant = _model_variant(cfg)
            print(f"training model={variant} seed={seed} config={config_path}")
            run_dir, runtime_seconds = _train(config_path)
            print(f"completed model={variant} seed={seed} run_dir={run_dir} runtime_seconds={runtime_seconds:.2f}")

            metrics = _physical_metrics(run_dir=run_dir, period=args.period, batch_size=args.eval_batch_size)
            rows.append({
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
            })

    _write_csv(args.output_csv, rows)
    print()
    print(f"metrics csv: {args.output_csv}")
    _print_table(rows)
    _print_summary(rows)


if __name__ == "__main__":
    main()
