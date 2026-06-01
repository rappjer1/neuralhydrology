import argparse
import csv
import math
import statistics
from pathlib import Path
from typing import Any

from run_controlled_multiseed import METRIC_COLUMNS, _format_float, _load_yaml, _physical_metrics, _train, _write_yaml
from neuralhydrology.modelzoo import get_model
from neuralhydrology.utils.config import Config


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


def _frozen_seed_config(base_config: Path, seed: int, output_dir: Path) -> Path:
    cfg = _load_yaml(base_config)
    cfg["seed"] = seed
    cfg["freeze_quantum_layer"] = True
    cfg["experiment_name"] = f"{cfg['experiment_name']}_frozen_seed{seed}"
    path = output_dir / f"{cfg['experiment_name']}.yml"
    _write_yaml(path, cfg)
    return path


def _load_existing_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            parsed = {
                "seed": int(row["seed"]),
                "model": row["model"],
                "run_dir": row["run_dir"],
                "train_runtime_seconds": float(row["train_runtime_seconds"]),
                "total_parameters": int(row["trainable_parameters"]),
                "trainable_parameters": int(row["trainable_parameters"]),
                "frozen_parameters": 0,
            }
            for metric in METRIC_COLUMNS:
                parsed[metric] = float(row[metric])
            rows.append(parsed)
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "seed",
        "model",
        "run_dir",
        "train_runtime_seconds",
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
        "high_mean_pinball",
        "trainable_parameters",
        "frozen_parameters",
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


def _print_trainable_vs_frozen(rows: list[dict[str, Any]]) -> None:
    trainable_rows = {row["seed"]: row for row in rows if row["model"] == "quantumlstm"}
    frozen_rows = {row["seed"]: row for row in rows if row["model"] == "quantumlstm_frozen"}
    shared_seeds = sorted(set(trainable_rows).intersection(frozen_rows))
    if not shared_seeds:
        return

    print()
    print("trainable quantum minus frozen quantum")
    columns = ["seed", "mean_pinball_delta", "q50_mae_delta", "high_mean_pinball_delta"]
    print(" | ".join(columns))
    print(" | ".join("-" * len(column) for column in columns))
    for seed in shared_seeds:
        trainable = trainable_rows[seed]
        frozen = frozen_rows[seed]
        values = [
            str(seed),
            _format_float(trainable["mean_pinball"] - frozen["mean_pinball"]),
            _format_float(trainable["q50_mae"] - frozen["q50_mae"]),
            _format_float(trainable["high_mean_pinball"] - frozen["high_mean_pinball"]),
        ]
        print(" | ".join(values))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[111, 222, 333])
    parser.add_argument("--quantum-base-config", type=Path,
                        default=Path("experiments/configs/quantumlstm_camels_50_controlled.yml"))
    parser.add_argument("--existing-multiseed-csv", type=Path,
                        default=Path("experiments/results/controlled_50_multiseed_metrics.csv"))
    parser.add_argument("--generated-config-dir", type=Path,
                        default=Path("experiments/configs/generated_frozen_quantum"))
    parser.add_argument("--output-csv", type=Path,
                        default=Path("experiments/results/controlled_50_freeze_ablation_metrics.csv"))
    parser.add_argument("--period", choices=["train", "validation", "test"], default="validation")
    parser.add_argument("--eval-batch-size", type=int, default=64)
    args = parser.parse_args()

    rows = _load_existing_rows(args.existing_multiseed_csv)

    for seed in args.seeds:
        config_path = _frozen_seed_config(args.quantum_base_config, seed=seed, output_dir=args.generated_config_dir)
        print(f"training model=quantumlstm_frozen seed={seed} config={config_path}")
        run_dir, runtime_seconds = _train(config_path)
        print(f"completed model=quantumlstm_frozen seed={seed} run_dir={run_dir} runtime_seconds={runtime_seconds:.2f}")

        metrics = _physical_metrics(run_dir=run_dir, period=args.period, batch_size=args.eval_batch_size)
        row = {
            "seed": seed,
            "model": "quantumlstm_frozen",
            "run_dir": str(run_dir),
            "train_runtime_seconds": runtime_seconds,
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
        rows.append(row)

    _write_csv(args.output_csv, rows)
    print()
    print(f"aggregate csv: {args.output_csv}")
    _print_table(rows)
    _print_summary(rows)
    _print_trainable_vs_frozen(rows)


if __name__ == "__main__":
    main()
