from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent

DEFAULT_CACHE_DIR = Path("experiments/results/rating_curve_uncertainty/prediction_cache")
DEFAULT_OUTPUT_DIR = Path("experiments/results/rating_curve_uncertainty/full_eval_cached")
DEFAULT_BASIN_FILE = Path("examples/06-Finetuning/531_basin_list.txt")
DEFAULT_FIGURE_DIR = Path("experiments/figures/rating_curve_uncertainty/full_eval_cached")
DEFAULT_QUANTILE_MODELS = ["classicallstm", "quantumlstm", "quantumlstm_frozen", "randompairfeaturelstm"]
DEFAULT_QUANTILE_SEEDS = [111, 222, 333]
DETERMINISTIC_SCENARIOS = ["original", "tail_flatten_20", "tail_amplify_20", "tail_amplify_50"]
STOCHASTIC_SCENARIOS = ["tail_stochastic_moderate", "tail_stochastic_strong"]


def _path(value: Path) -> str:
    return str(value)


def _display_cmd(cmd: list[str]) -> str:
    return subprocess.list2cmdline([str(part) for part in cmd])


def _run(cmd: list[str], dry_run: bool) -> None:
    print(_display_cmd(cmd), flush=True)
    if dry_run:
        return
    subprocess.run([str(part) for part in cmd], cwd=ROOT, check=True)


def _quantile_models_for_count(models: list[str]) -> list[str]:
    return DEFAULT_QUANTILE_MODELS if "all" in models else models


def _selected_model_count(args: argparse.Namespace) -> int:
    if args.models != ["all"]:
        return len(args.models)

    registry = args.cache_dir / "cache_registry.csv"
    if registry.exists():
        with registry.open("r", newline="", encoding="utf-8") as fp:
            rows = list(csv.DictReader(fp))
        keys = {
            (row["period"], row["model_name"], row["seed"])
            for row in rows
            if row.get("period") in set(args.periods)
        }
        if keys:
            per_period = {}
            for period, model, seed in keys:
                per_period.setdefault(period, set()).add((model, seed))
            return max(len(value) for value in per_period.values())

    quantile_models = _quantile_models_for_count(args.quantile_models)
    return 1 + len(quantile_models) * len(args.quantile_seeds)


def _print_plan_counts(args: argparse.Namespace) -> None:
    model_count = _selected_model_count(args)
    period_count = len(args.periods)
    deterministic = period_count * model_count * len(DETERMINISTIC_SCENARIOS)
    stochastic = period_count * model_count * len(STOCHASTIC_SCENARIOS) * args.stochastic_realizations
    print(f"planned_model_count_per_period={model_count}", flush=True)
    print(f"planned_period_count={period_count}", flush=True)
    print(f"planned_deterministic_jobs={deterministic}", flush=True)
    print(f"planned_stochastic_jobs={stochastic}", flush=True)
    print(f"planned_total_jobs={deterministic + stochastic}", flush=True)


def _build_cache_cmd(args: argparse.Namespace) -> list[str]:
    cmd = [
        args.python,
        _path(SCRIPT_DIR / "build_prediction_cache.py"),
        "--periods",
        *args.periods,
        "--basin-file",
        _path(args.basin_file),
        "--cache-dir",
        _path(args.cache_dir),
        "--quantile-models",
        *args.quantile_models,
        "--quantile-seeds",
        *[str(seed) for seed in args.quantile_seeds],
        "--batch-size",
        str(args.batch_size),
        "--device",
        args.device,
    ]
    if args.overwrite:
        cmd.append("--overwrite")
    return cmd


def _eval_cmd(args: argparse.Namespace, scenarios: list[str], stochastic: bool) -> list[str]:
    cmd = [
        args.python,
        _path(SCRIPT_DIR / "evaluate_observation_uncertainty_from_cache.py"),
        "--cache-dir",
        _path(args.cache_dir),
        "--output-dir",
        _path(args.output_dir),
        "--periods",
        *args.periods,
        "--scenarios",
        *scenarios,
        "--models",
        *args.models,
        "--basin-file",
        _path(args.basin_file),
    ]
    if stochastic:
        cmd.extend(["--stochastic-realizations", str(args.stochastic_realizations)])
    if args.max_jobs is not None:
        cmd.extend(["--max-jobs", str(args.max_jobs)])
    if args.overwrite:
        cmd.append("--overwrite")
    if args.list_missing:
        cmd.append("--list-missing")
    return cmd


def _aggregate_cmd(args: argparse.Namespace) -> list[str]:
    return [
        args.python,
        _path(SCRIPT_DIR / "evaluate_observation_uncertainty_from_cache.py"),
        "--cache-dir",
        _path(args.cache_dir),
        "--output-dir",
        _path(args.output_dir),
        "--aggregate-only",
    ]


def _audit_cmd(args: argparse.Namespace) -> list[str]:
    return [
        args.python,
        _path(SCRIPT_DIR / "audit_perturbation_sensitivity.py"),
        "--input-dir",
        _path(args.output_dir),
    ]


def _plot_cmd(args: argparse.Namespace) -> list[str]:
    return [
        args.python,
        _path(SCRIPT_DIR / "plot_perturbation_sensitivity.py"),
        "--input-dir",
        _path(args.output_dir),
        "--fig-dir",
        _path(args.fig_dir),
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-cache", action="store_true")
    parser.add_argument("--run-deterministic", action="store_true")
    parser.add_argument("--run-stochastic", action="store_true")
    parser.add_argument("--stochastic-realizations", type=int, default=5)
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--only-missing", action="store_true")
    parser.add_argument("--list-missing", action="store_true")
    parser.add_argument("--max-jobs", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--basin-file", type=Path, default=DEFAULT_BASIN_FILE)
    parser.add_argument("--fig-dir", "--figure-dir", dest="fig_dir", type=Path, default=DEFAULT_FIGURE_DIR)
    parser.add_argument("--periods", nargs="+", default=["validation", "test"], choices=["validation", "test"])
    parser.add_argument("--models", nargs="+", default=["all"])
    parser.add_argument("--quantile-models", nargs="+", default=["all"])
    parser.add_argument("--quantile-seeds", nargs="+", type=int, default=DEFAULT_QUANTILE_SEEDS)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-audit-plots", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not any([args.build_cache, args.run_deterministic, args.run_stochastic, args.aggregate_only]):
        if args.dry_run or args.list_missing:
            args.run_deterministic = True
            args.run_stochastic = True
        else:
            raise SystemExit("Select at least one stage: --build-cache, --run-deterministic, --run-stochastic, or --aggregate-only.")

    if args.dry_run:
        _print_plan_counts(args)

    if args.build_cache:
        _run(_build_cache_cmd(args), args.dry_run)

    if args.aggregate_only:
        _run(_aggregate_cmd(args), args.dry_run)
        if not args.skip_audit_plots:
            _run(_audit_cmd(args), args.dry_run)
            _run(_plot_cmd(args), args.dry_run)
        return

    ran_eval = False
    if args.run_deterministic:
        _run(_eval_cmd(args, DETERMINISTIC_SCENARIOS, stochastic=False), args.dry_run)
        ran_eval = True
    if args.run_stochastic:
        _run(_eval_cmd(args, STOCHASTIC_SCENARIOS, stochastic=True), args.dry_run)
        ran_eval = True

    if args.list_missing:
        return

    if ran_eval:
        _run(_aggregate_cmd(args), args.dry_run)
        if not args.skip_audit_plots:
            _run(_audit_cmd(args), args.dry_run)
            _run(_plot_cmd(args), args.dry_run)


if __name__ == "__main__":
    main()
