"""Inventory training sufficiency and propose longer-run options.

This script is intentionally read-only with respect to model artifacts. It
inspects existing dMG-aligned and leave-one-region-out outputs, estimates
runtime from logs where possible, and writes a planning report. It does not
launch training or perturbation evaluation.
"""

from __future__ import annotations

import csv
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
NH_PYTHON = r"R:\Code\Envs\nh_quantum\python.exe"
DHBV_PYTHON = r"R:\Code\Envs\dhbv_generic\python.exe"

DMG_RESULTS = ROOT / "experiments" / "results" / "dmg_aligned_benchmark"
DMG_CACHE = ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "prediction_cache_dmg_aligned_epoch20"
DMG_EVAL = ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "full_eval_dmg_aligned_epoch20"
DMG_CONFIGS = ROOT / "experiments" / "configs" / "dmg_aligned"
DMG_LOGS = DMG_RESULTS / "logs"

REGION_RUNS = ROOT / "experiments" / "runs" / "region_holdout"
REGION_CACHE = ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "prediction_cache_region_holdout_epoch3"
REGION_EVAL = ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "full_eval_region_holdout_epoch3"
REGION_CONFIGS = ROOT / "experiments" / "configs" / "region_holdout"
REGION_LOGS = ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "region_holdout" / "logs"

OUT_DIR = ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "training_sufficiency"
FIG_DIR = ROOT / "experiments" / "figures" / "rating_curve_uncertainty" / "training_sufficiency"

INVENTORY_CSV = OUT_DIR / "training_sufficiency_inventory.csv"
REPORT_MD = OUT_DIR / "training_sufficiency_report.md"
RECOMMENDATION_JSON = OUT_DIR / "training_sufficiency_recommendation.json"
COMMANDS_PS1 = OUT_DIR / "proposed_training_commands.ps1"


@dataclass
class RunInventory:
    experiment_block: str
    model: str
    seed: str
    region: str = ""
    config_path: str = ""
    expected_default_epochs: str = ""
    completed_epochs: str = ""
    latest_checkpoint: str = ""
    prediction_exists: str = "false"
    baseline_metrics_available: str = "false"
    perturbation_eval_status: str = ""
    runtime_seconds: str = ""
    runtime_seconds_per_epoch: str = ""
    run_dir: str = ""
    log_file: str = ""
    notes: str = ""

    def asdict(self) -> dict[str, str]:
        return {
            "experiment_block": self.experiment_block,
            "model": self.model,
            "seed": self.seed,
            "region": self.region,
            "config_path": self.config_path,
            "expected_default_epochs": self.expected_default_epochs,
            "completed_epochs": self.completed_epochs,
            "latest_checkpoint": self.latest_checkpoint,
            "prediction_exists": self.prediction_exists,
            "baseline_metrics_available": self.baseline_metrics_available,
            "perturbation_eval_status": self.perturbation_eval_status,
            "runtime_seconds": self.runtime_seconds,
            "runtime_seconds_per_epoch": self.runtime_seconds_per_epoch,
            "run_dir": self.run_dir,
            "log_file": self.log_file,
            "notes": self.notes,
        }


def rel(path: Path | str | None) -> str:
    if path is None or str(path) == "":
        return ""
    path = Path(path)
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except Exception:
        return str(path)


def read_text(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def read_log_text(path: Path) -> str:
    if not path.exists():
        return ""
    data = path.read_bytes()
    if data.startswith(b"\xff\xfe") or data.startswith(b"\xfe\xff"):
        return data.decode("utf-16", errors="replace")
    if data[:200].count(b"\x00") > 10:
        return data.decode("utf-16le", errors="replace")
    return data.decode("utf-8", errors="replace")


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else [
        "experiment_block",
        "model",
        "seed",
        "region",
        "config_path",
        "expected_default_epochs",
        "completed_epochs",
        "latest_checkpoint",
        "prediction_exists",
        "baseline_metrics_available",
        "perturbation_eval_status",
        "runtime_seconds",
        "runtime_seconds_per_epoch",
        "run_dir",
        "log_file",
        "notes",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_first_epoch_value(config_text: str) -> int | None:
    for line in config_text.splitlines():
        match = re.match(r"^\s*epochs:\s*(\d+)\s*$", line)
        if match:
            return int(match.group(1))
    return None


def parse_scalar(config_text: str, key: str) -> str:
    pattern = re.compile(rf"^\s*{re.escape(key)}:\s*(.+?)\s*$", re.MULTILINE)
    match = pattern.search(config_text)
    return match.group(1).strip() if match else ""


def dgm_checkpoint_epochs(model_dir: Path) -> tuple[int, Path | None]:
    if not model_dir.exists():
        return 0, None
    grouped: dict[str, set[int]] = defaultdict(set)
    latest_path: Path | None = None
    latest_epoch = 0
    for path in model_dir.glob("*_ep*.pt"):
        match = re.match(r"(?P<prefix>.+)_ep(?P<epoch>\d+)\.pt$", path.name)
        if not match:
            continue
        epoch = int(match.group("epoch"))
        grouped[match.group("prefix")].add(epoch)
        if epoch >= latest_epoch:
            latest_epoch = epoch
            latest_path = path
    if not grouped:
        return 0, None
    common = set.intersection(*grouped.values()) if len(grouped) > 1 else next(iter(grouped.values()))
    if common:
        epoch = max(common)
        for path in model_dir.glob(f"*_ep{epoch}.pt"):
            return epoch, path
    return latest_epoch, latest_path


def nh_checkpoint_epochs(run_dir: Path | None) -> tuple[int, Path | None]:
    if run_dir is None or not run_dir.exists():
        return 0, None
    latest_epoch = 0
    latest_path: Path | None = None
    for path in run_dir.glob("model_epoch*.pt"):
        match = re.match(r"model_epoch(\d+)\.pt$", path.name)
        if match and int(match.group(1)) >= latest_epoch:
            latest_epoch = int(match.group(1))
            latest_path = path
    return latest_epoch, latest_path


def latest_region_run_dir(experiment_name: str) -> Path | None:
    if not REGION_RUNS.exists():
        return None
    candidates = [path for path in REGION_RUNS.glob(f"{experiment_name}_*") if path.is_dir()]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def load_dmg_run_summaries() -> dict[tuple[str, int], dict[str, Any]]:
    summaries: dict[tuple[str, int], dict[str, Any]] = {}
    if not DMG_LOGS.exists():
        return summaries
    for path in sorted(DMG_LOGS.glob("dmg_aligned_seed*_full_*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        seed = int(payload.get("seed", 0))
        for item in payload.get("models", []):
            model = str(item.get("model", ""))
            if not model:
                continue
            current = summaries.get((model, seed))
            if current is None or float(payload.get("runtime_seconds", 0)) >= float(current.get("runtime_seconds", 0)):
                item_copy = dict(item)
                item_copy["runtime_seconds"] = payload.get("runtime_seconds")
                item_copy["summary_path"] = path
                item_copy["summary_metrics"] = payload.get("summaries", {}).get(model, {}).get("metrics", {})
                summaries[(model, seed)] = item_copy
    return summaries


def prediction_exists_for_dmg(model: str, seed: int) -> bool:
    return (DMG_CACHE / f"dmg_simulation__{model}__seed{seed}.npz").exists()


def prediction_exists_for_region(model: str, region: int, seed: int) -> bool:
    return (REGION_CACHE / f"region{region}_heldout__{model}__seed{seed}.npz").exists()


def perturbation_status(eval_dir: Path) -> str:
    if not eval_dir.exists():
        return "missing"
    registry = eval_dir / "job_registry.csv"
    if registry.exists():
        rows = read_csv_rows(registry)
        if rows:
            statuses = defaultdict(int)
            for row in rows:
                statuses[row.get("status", "unknown")] += 1
            return ", ".join(f"{key}={value}" for key, value in sorted(statuses.items()))
        return "registry present, no rows"
    summary = eval_dir / "observation_uncertainty_summary.md"
    if summary.exists():
        return "summary present"
    csv_count = len(list(eval_dir.glob("*.csv")))
    return f"{csv_count} csv files present" if csv_count else "directory present, no registry"


def collect_dmg_inventory() -> list[RunInventory]:
    rows: list[RunInventory] = []
    baseline_rows = read_csv_rows(DMG_CACHE / "baseline_metrics_by_seed_and_ensemble.csv")
    baseline_keys = {(row.get("model_name", ""), row.get("seed", "")) for row in baseline_rows}
    summaries = load_dmg_run_summaries()
    for model in ["dmg_lstm", "dhbv"]:
        for seed in [111, 222, 333]:
            config_path = DMG_CONFIGS / f"{model}_full_seed{seed}.yaml"
            config_text = read_text(config_path)
            default_epochs = parse_first_epoch_value(config_text)
            output_dir = DMG_RESULTS / f"full_seed{seed}_epoch20" / "runs" / model / f"seed{seed}"
            model_dir = output_dir / "model"
            completed, checkpoint = dgm_checkpoint_epochs(model_dir)
            summary = summaries.get((model, seed), {})
            train_seconds = summary.get("train_seconds")
            target_epoch = summary.get("target_epoch") or completed or 20
            per_epoch = ""
            if train_seconds and target_epoch:
                per_epoch = f"{float(train_seconds) / float(target_epoch):.1f}"
            rows.append(
                RunInventory(
                    experiment_block="dmg_aligned_epoch20",
                    model=model,
                    seed=str(seed),
                    config_path=rel(config_path),
                    expected_default_epochs=str(default_epochs or ""),
                    completed_epochs=str(completed),
                    latest_checkpoint=rel(checkpoint),
                    prediction_exists=str(prediction_exists_for_dmg(model, seed)).lower(),
                    baseline_metrics_available=str((model, str(seed)) in baseline_keys).lower(),
                    perturbation_eval_status=perturbation_status(DMG_EVAL),
                    runtime_seconds=f"{float(train_seconds):.1f}" if train_seconds else "",
                    runtime_seconds_per_epoch=per_epoch,
                    run_dir=rel(output_dir),
                    log_file=rel(summary.get("summary_path")) if summary.get("summary_path") else "",
                    notes="epoch20 override; default config remains longer",
                )
            )
    return rows


def parse_region_config_name(path: Path) -> tuple[str, int, int] | None:
    match = re.match(r"(?P<model>standard_cudalstm|classicallstm)_region(?P<region>\d+)_seed(?P<seed>\d+)\.yml$", path.name)
    if not match:
        return None
    return match.group("model"), int(match.group("region")), int(match.group("seed"))


TIMESTAMP_RE = re.compile(r"(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d{3}:")
TRAIN_LOSS_RE = re.compile(r"Epoch (?P<epoch>\d+) average loss: avg_loss: (?P<loss>[-+0-9.eE]+)")
VAL_LOSS_RE = re.compile(
    r"Epoch (?P<epoch>\d+) average validation loss: (?P<loss>[-+0-9.eE]+).*?NSE: (?P<nse>[-+0-9.eE]+)"
)


def parse_region_learning_curve(output_log: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not output_log.exists():
        return rows
    current_ts: datetime | None = None
    for line in read_log_text(output_log).splitlines():
        ts_match = TIMESTAMP_RE.search(line)
        if ts_match:
            current_ts = datetime.strptime(ts_match.group("ts"), "%Y-%m-%d %H:%M:%S")
        train_match = TRAIN_LOSS_RE.search(line)
        if train_match:
            rows.append(
                {
                    "epoch": int(train_match.group("epoch")),
                    "train_loss": float(train_match.group("loss")),
                    "validation_loss": math.nan,
                    "validation_nse": math.nan,
                    "timestamp": current_ts,
                }
            )
            continue
        val_match = VAL_LOSS_RE.search(line)
        if val_match:
            epoch = int(val_match.group("epoch"))
            found = None
            for row in rows:
                if row["epoch"] == epoch:
                    found = row
            if found is None:
                found = {
                    "epoch": epoch,
                    "train_loss": math.nan,
                    "validation_loss": math.nan,
                    "validation_nse": math.nan,
                    "timestamp": current_ts,
                }
                rows.append(found)
            found["validation_loss"] = float(val_match.group("loss"))
            found["validation_nse"] = float(val_match.group("nse"))
            found["timestamp"] = current_ts
    return sorted(rows, key=lambda row: row["epoch"])


def estimate_runtime_from_output_log(output_log: Path, completed_epochs: int) -> tuple[float | None, float | None]:
    rows = parse_region_learning_curve(output_log)
    times = [row.get("timestamp") for row in rows if row.get("timestamp") is not None]
    if len(times) >= 2 and completed_epochs > 0:
        seconds = (max(times) - min(times)).total_seconds()
        return seconds, seconds / completed_epochs
    return None, None


def collect_region_inventory() -> list[RunInventory]:
    rows: list[RunInventory] = []
    baseline_rows = read_csv_rows(REGION_CACHE / "region_holdout_baseline_metrics.csv")
    baseline_keys = {
        (row.get("model_name", ""), row.get("region", ""), row.get("seed", ""))
        for row in baseline_rows
        if row.get("seed") != "ensemble"
    }
    for config_path in sorted(REGION_CONFIGS.glob("*.yml")):
        parsed = parse_region_config_name(config_path)
        if parsed is None:
            continue
        model, region, seed = parsed
        text = read_text(config_path)
        default_epochs = parse_first_epoch_value(text)
        experiment_name = parse_scalar(text, "experiment_name")
        run_dir = latest_region_run_dir(experiment_name)
        completed, checkpoint = nh_checkpoint_epochs(run_dir)
        output_log = run_dir / "output.log" if run_dir else Path()
        runtime_seconds, per_epoch = estimate_runtime_from_output_log(output_log, completed)
        log_file = REGION_LOGS / f"{model}_region{region}_seed{seed}.log"
        if not log_file.exists():
            dated = sorted(REGION_LOGS.glob(f"{model}_region{region}_seed{seed}_*.log"))
            log_file = dated[-1] if dated else Path()
        notes = ""
        if model == "classicallstm":
            notes = "validation disabled in config; train loss only"
        rows.append(
            RunInventory(
                experiment_block="region_holdout_epoch3",
                model=model,
                seed=str(seed),
                region=str(region),
                config_path=rel(config_path),
                expected_default_epochs=str(default_epochs or ""),
                completed_epochs=str(completed),
                latest_checkpoint=rel(checkpoint),
                prediction_exists=str(prediction_exists_for_region(model, region, seed)).lower(),
                baseline_metrics_available=str((model, str(region), str(seed)) in baseline_keys).lower(),
                perturbation_eval_status=perturbation_status(REGION_EVAL),
                runtime_seconds=f"{runtime_seconds:.1f}" if runtime_seconds is not None else "",
                runtime_seconds_per_epoch=f"{per_epoch:.1f}" if per_epoch is not None else "",
                run_dir=rel(run_dir),
                log_file=rel(log_file) if log_file else "",
                notes=notes,
            )
        )
    return rows


DMG_LOSS_RE = re.compile(r"Epoch (?P<epoch>\d+), batch (?P<batch>\d+) \| loss: (?P<loss>[-+0-9.eE]+)")


def parse_dmg_log_losses(path: Path) -> list[dict[str, Any]]:
    grouped: dict[int, list[float]] = defaultdict(list)
    if not path.exists():
        return []
    for line in read_log_text(path).splitlines():
        match = DMG_LOSS_RE.search(line)
        if match:
            grouped[int(match.group("epoch"))].append(float(match.group("loss")))
    rows = []
    for epoch, values in sorted(grouped.items()):
        if values:
            rows.append({"epoch": epoch, "loss": sum(values) / len(values)})
    return rows


def select_dmg_training_logs() -> dict[tuple[str, int], Path]:
    selected: dict[tuple[str, int], Path] = {}
    if not DMG_LOGS.exists():
        return selected
    for path in DMG_LOGS.glob("dmg_aligned_*_seed*_epoch20_*.log"):
        match = re.match(r"dmg_aligned_(?P<kind>lstm|dhbv)_seed(?P<seed>\d+)_epoch20_", path.name)
        if not match:
            continue
        model = "dmg_lstm" if match.group("kind") == "lstm" else "dhbv"
        key = (model, int(match.group("seed")))
        if key not in selected or path.stat().st_size > selected[key].stat().st_size:
            selected[key] = path
    return selected


def try_import_matplotlib():
    try:
        import matplotlib.pyplot as plt  # type: ignore

        return plt
    except Exception:
        return None


def plot_dmg_learning_curves() -> tuple[Path | None, Path | None, str]:
    plt = try_import_matplotlib()
    if plt is None:
        return None, None, "matplotlib unavailable"
    logs = select_dmg_training_logs()
    curves = {key: parse_dmg_log_losses(path) for key, path in logs.items()}
    curves = {key: rows for key, rows in curves.items() if rows}
    if not curves:
        return None, None, "no per-epoch dMG losses found"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=False)
    colors = {111: "#4C78A8", 222: "#72B7B2", 333: "#F58518"}
    for ax, model in zip(axes, ["dmg_lstm", "dhbv"]):
        for (curve_model, seed), rows in sorted(curves.items()):
            if curve_model != model:
                continue
            ax.plot([row["epoch"] for row in rows], [row["loss"] for row in rows], marker="o", lw=1.5, label=f"seed {seed}", color=colors.get(seed))
        ax.set_title(model.replace("_", " "))
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Mean training loss")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("dMG-aligned epoch-20 training loss traces")
    fig.tight_layout()
    pdf = FIG_DIR / "dmg_learning_curves.pdf"
    png = FIG_DIR / "dmg_learning_curves.png"
    fig.savefig(pdf)
    fig.savefig(png, dpi=300)
    plt.close(fig)
    return pdf, png, "wrote dMG training loss curves"


def plot_region_learning_curves(region_rows: list[RunInventory]) -> tuple[Path | None, Path | None, str]:
    plt = try_import_matplotlib()
    if plt is None:
        return None, None, "matplotlib unavailable"
    curves: list[tuple[str, str, str, list[dict[str, Any]]]] = []
    for row in region_rows:
        if not row.run_dir:
            continue
        output_log = ROOT / row.run_dir / "output.log"
        curve = parse_region_learning_curve(output_log)
        if curve:
            curves.append((row.model, row.region, row.seed, curve))
    if not curves:
        return None, None, "no region-holdout learning curves found"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    for model, region, seed, curve in curves:
        epochs = [entry["epoch"] for entry in curve]
        train = [entry["train_loss"] for entry in curve]
        label = f"R{region} s{seed}"
        ax = axes[0] if model == "standard_cudalstm" else axes[1]
        ax.plot(epochs, train, color="#4C78A8" if model == "standard_cudalstm" else "#72B7B2", alpha=0.35, lw=1.0)
        if model == "standard_cudalstm":
            val = [entry["validation_nse"] for entry in curve]
            if any(math.isfinite(value) for value in val):
                ax.plot(epochs, val, color="#F58518", alpha=0.25, lw=1.0, linestyle="--")
        if label == "R1 s111":
            ax.plot([], [], color="#4C78A8", label="train loss")
            if model == "standard_cudalstm":
                ax.plot([], [], color="#F58518", linestyle="--", label="validation NSE")
    axes[0].set_title("standard CudaLSTM region holdout")
    axes[1].set_title("classical quantile LSTM region holdout")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Loss or NSE")
    axes[1].set_ylabel("Training loss")
    fig.suptitle("Region-holdout epoch-3 learning traces")
    fig.tight_layout()
    pdf = FIG_DIR / "region_holdout_learning_curves.pdf"
    png = FIG_DIR / "region_holdout_learning_curves.png"
    fig.savefig(pdf)
    fig.savefig(png, dpi=300)
    plt.close(fig)
    return pdf, png, "wrote region-holdout learning curves"


def mean_float(values: list[str]) -> float | None:
    nums = []
    for value in values:
        try:
            num = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(num):
            nums.append(num)
    if not nums:
        return None
    return sum(nums) / len(nums)


def runtime_estimates(inventory: list[RunInventory]) -> dict[str, Any]:
    dmg_rows = [row for row in inventory if row.experiment_block == "dmg_aligned_epoch20"]
    region_rows = [row for row in inventory if row.experiment_block == "region_holdout_epoch3"]
    dmg_per_epoch = {
        "dmg_lstm": mean_float([row.runtime_seconds_per_epoch for row in dmg_rows if row.model == "dmg_lstm"]),
        "dhbv": mean_float([row.runtime_seconds_per_epoch for row in dmg_rows if row.model == "dhbv"]),
    }
    region_per_epoch = {
        "standard_cudalstm": mean_float([row.runtime_seconds_per_epoch for row in region_rows if row.model == "standard_cudalstm"]),
        "classicallstm": mean_float([row.runtime_seconds_per_epoch for row in region_rows if row.model == "classicallstm"]),
    }

    def hours(seconds: float | None) -> float | None:
        if seconds is None:
            return None
        return seconds / 3600.0

    estimates: dict[str, Any] = {
        "dmg_seconds_per_epoch": dmg_per_epoch,
        "region_seconds_per_epoch": region_per_epoch,
    }
    estimates["option_1a_dmg_100_hours_new_dir"] = hours(
        3 * 100 * (dmg_per_epoch["dmg_lstm"] or 0)
        + 3 * 100 * (dmg_per_epoch["dhbv"] or 0)
    )
    estimates["option_1b_dmg_defaults_hours_new_dir"] = hours(
        3 * 300 * (dmg_per_epoch["dmg_lstm"] or 0)
        + 3 * 100 * (dmg_per_epoch["dhbv"] or 0)
    )
    estimates["option_2a_region_20_hours_new_dir"] = hours(
        7 * 3 * 20 * (region_per_epoch["standard_cudalstm"] or 0)
        + 7 * 3 * 20 * (region_per_epoch["classicallstm"] or 0)
    )
    estimates["option_2b_region_50_hours_new_dir"] = hours(
        7 * 3 * 50 * (region_per_epoch["standard_cudalstm"] or 0)
        + 7 * 3 * 50 * (region_per_epoch["classicallstm"] or 0)
    )
    estimates["option_2c_region_main20_hours_new_dir"] = estimates["option_2a_region_20_hours_new_dir"]
    opt3 = 0.0
    for key in ["option_1a_dmg_100_hours_new_dir", "option_2a_region_20_hours_new_dir"]:
        if estimates[key] is not None:
            opt3 += estimates[key]
    estimates["option_3_minimal_full_robustness_hours_new_dir"] = opt3
    return estimates


def plot_runtime_estimates(estimates: dict[str, Any]) -> tuple[Path | None, Path | None, str]:
    plt = try_import_matplotlib()
    if plt is None:
        return None, None, "matplotlib unavailable"
    labels = [
        "dMG to 100",
        "dMG defaults",
        "Region to 20",
        "Region to 50",
        "dMG100 + Region20",
    ]
    keys = [
        "option_1a_dmg_100_hours_new_dir",
        "option_1b_dmg_defaults_hours_new_dir",
        "option_2a_region_20_hours_new_dir",
        "option_2b_region_50_hours_new_dir",
        "option_3_minimal_full_robustness_hours_new_dir",
    ]
    values = [estimates.get(key) for key in keys]
    if not any(value is not None and value > 0 for value in values):
        return None, None, "runtime estimates unavailable"
    values = [0 if value is None else float(value) for value in values]
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    bars = ax.bar(labels, values, color=["#4C78A8", "#4C78A8", "#72B7B2", "#72B7B2", "#F58518"])
    ax.set_ylabel("Estimated GPU hours")
    ax.set_title("Approximate continuation runtime from existing logs")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", rotation=20)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.1f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    pdf = FIG_DIR / "training_runtime_estimates.pdf"
    png = FIG_DIR / "training_runtime_estimates.png"
    fig.savefig(pdf)
    fig.savefig(png, dpi=300)
    plt.close(fig)
    return pdf, png, "wrote runtime estimate figure"


def summarize_counts(inventory: list[RunInventory]) -> dict[str, Any]:
    counts: dict[str, Any] = {}
    for block in ["dmg_aligned_epoch20", "region_holdout_epoch3"]:
        rows = [row for row in inventory if row.experiment_block == block]
        counts[block] = {
            "runs": len(rows),
            "prediction_files": sum(row.prediction_exists == "true" for row in rows),
            "baseline_metrics": sum(row.baseline_metrics_available == "true" for row in rows),
            "completed_epoch_min": min((int(row.completed_epochs or 0) for row in rows), default=0),
            "completed_epoch_max": max((int(row.completed_epochs or 0) for row in rows), default=0),
            "models": sorted({row.model for row in rows}),
            "seeds": sorted({row.seed for row in rows}),
        }
        if block == "region_holdout_epoch3":
            counts[block]["regions"] = sorted({row.region for row in rows}, key=int)
    return counts


def estimate_disk_cost() -> dict[str, str]:
    def size_gb(paths: list[Path]) -> float:
        total = 0
        for base in paths:
            if base.exists():
                for path in base.rglob("*"):
                    if path.is_file():
                        total += path.stat().st_size
        return total / (1024**3)

    dmg_epoch20 = size_gb([DMG_RESULTS / "full_seed111_epoch20", DMG_RESULTS / "full_seed222_epoch20", DMG_RESULTS / "full_seed333_epoch20"])
    region_epoch3 = size_gb([REGION_RUNS])
    return {
        "dmg_epoch20_outputs_gb": f"{dmg_epoch20:.2f}",
        "region_epoch3_runs_gb": f"{region_epoch3:.2f}",
        "disk_note": "Longer training disk cost scales mostly with saved checkpoints; caches add hundreds of MB per ensemble import/evaluation.",
    }


def training_options(estimates: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "option": "Option 0",
            "name": "No new training",
            "jobs": 0,
            "existing_completed_jobs": "all current result jobs retained",
            "new_jobs_required": 0,
            "gpu_hours": 0,
            "reviewer_concern_reduction": "low to moderate; depends on moving/softening supporting blocks",
            "risks": "Reviewer may still object if dMG or region-holdout remains central.",
            "manuscript_impact": "Move dMG and leave-one-region-out to supplement or keep as explicitly diagnostic.",
        },
        {
            "option": "Option 1A",
            "name": "Strengthen dMG only to 100 epochs for both families",
            "jobs": 6,
            "existing_completed_jobs": 6,
            "new_jobs_required": 6,
            "gpu_hours": estimates.get("option_1a_dmg_100_hours_new_dir"),
            "reviewer_concern_reduction": "moderate to high for dMG robustness claims",
            "risks": "dMG LSTM documented default is 300 epochs, so 100 is stronger but still not default for LSTM.",
            "manuscript_impact": "Rebuild dMG ensemble caches, rerun dMG perturbation evaluation, update dMG table/figures.",
        },
        {
            "option": "Option 1B",
            "name": "Strengthen dMG to documented defaults: LSTM 300 / dHBV 100",
            "jobs": 6,
            "existing_completed_jobs": 6,
            "new_jobs_required": 6,
            "gpu_hours": estimates.get("option_1b_dmg_defaults_hours_new_dir"),
            "reviewer_concern_reduction": "high for dMG benchmark objections",
            "risks": "Highest dMG runtime; may expose threshold-basis caveat as the next reviewer concern.",
            "manuscript_impact": "Could remove 20-epoch caveat for dMG; still must mention dMG threshold basis.",
        },
        {
            "option": "Option 2A",
            "name": "Strengthen leave-one-region-out to 20 epochs",
            "jobs": 42,
            "existing_completed_jobs": 42,
            "new_jobs_required": 42,
            "gpu_hours": estimates.get("option_2a_region_20_hours_new_dir"),
            "reviewer_concern_reduction": "moderate for spatial-generalization diagnostic",
            "risks": "Resume support and runtime need a pilot; classic quantile validation curves are limited.",
            "manuscript_impact": "Rebuild held-out caches and region-holdout perturbation figures/tables.",
        },
        {
            "option": "Option 2B",
            "name": "Strengthen leave-one-region-out to 50 epochs",
            "jobs": 42,
            "existing_completed_jobs": 42,
            "new_jobs_required": 42,
            "gpu_hours": estimates.get("option_2b_region_50_hours_new_dir"),
            "reviewer_concern_reduction": "high if region-holdout remains in main text",
            "risks": "Large runtime; may be disproportionate because region-holdout is supporting material.",
            "manuscript_impact": "Could keep leave-one-region-out in main text with fewer undertraining caveats.",
        },
        {
            "option": "Option 3",
            "name": "Full robustness upgrade",
            "jobs": 48,
            "existing_completed_jobs": 48,
            "new_jobs_required": 48,
            "gpu_hours": estimates.get("option_3_minimal_full_robustness_hours_new_dir"),
            "reviewer_concern_reduction": "highest",
            "risks": "Highest runtime and manuscript churn; still leaves stylized perturbation caveats.",
            "manuscript_impact": "Regenerate dMG and region-holdout caches, evaluations, figures, and text.",
        },
    ]


def fmt_hours(value: Any) -> str:
    if value is None:
        return "unknown"
    try:
        return f"{float(value):.1f}"
    except (TypeError, ValueError):
        return str(value)


def write_commands() -> None:
    COMMANDS_PS1.parent.mkdir(parents=True, exist_ok=True)
    text = f"""# Proposed continuation commands only. Do not run unless explicitly requested.

$NhPython = "{NH_PYTHON}"
$DhbvPython = "{DHBV_PYTHON}"

# Pilot 1: dMG rerun pilot to 50 epochs for seed111, both model families.
# This checks whether epoch20 metrics and perturbation sensitivity are stable before scaling.
& $DhbvPython experiments\\dhbv\\run_dmg_aligned_full_seed.py --model both --seed 111 --device cuda:0 --max-epochs 50 --skip-existing --output-dir experiments\\results\\dmg_aligned_benchmark\\full_seed111_epoch50

# If Pilot 1 passes, launch dMG 100-epoch seed-ensemble reruns in new output directories.
foreach ($Seed in 111,222,333) {{
  & $DhbvPython experiments\\dhbv\\run_dmg_aligned_full_seed.py --model both --seed $Seed --device cuda:0 --max-epochs 100 --skip-existing --output-dir experiments\\results\\dmg_aligned_benchmark\\full_seed$Seed`_epoch100
}}

# Pilot 2: region-holdout continuation pilot to 20 epochs.
# Suggested regions: 3 or 5 for lower baseline skill, and 7 for event sensitivity.
& $NhPython experiments\\rating_curve_uncertainty\\run_region_holdout_full.py --execute --models standard_cudalstm classicallstm --regions 3 7 --seeds 111 --epochs 20 --device cuda:0 --skip-existing --max-runs 4

# If Pilot 2 passes, launch all region-holdout epoch20 continuation runs.
& $NhPython experiments\\rating_curve_uncertainty\\run_region_holdout_full.py --execute --models standard_cudalstm classicallstm --regions 1 2 3 4 5 6 7 --seeds 111 222 333 --epochs 20 --device cuda:0 --skip-existing
"""
    COMMANDS_PS1.write_text(text, encoding="utf-8")


def write_recommendation(estimates: dict[str, Any], counts: dict[str, Any], disk: dict[str, str]) -> None:
    payload = {
        "recommendation": "Run a dMG rerun pilot and region-holdout continuation pilot before any full longer training. Prioritize dMG if it remains in the main text; move leave-one-region-out to supplement unless epoch20 pilot is run.",
        "classification": {
            "main_neuralhydrology_cached_ensemble": "no retraining needed",
            "dmg_aligned_epoch20": "recommended if kept in main text as model-family robustness evidence; optional if clearly framed as diagnostic",
            "region_holdout_epoch3": "recommended if kept in main text as spatial-generalization evidence; optional if moved to supplement",
        },
        "decision_gates": {
            "dmg_small_baseline_change": "median NSE change < 0.03",
            "event_pattern_stable": "event peak-error shift pattern correlation > 0.9 and scenario ordering unchanged",
            "ranking_secondary": "ranking heatmap changes do not override stable metric-shift heatmaps",
        },
        "runtime_estimates": estimates,
        "counts": counts,
        "disk": disk,
        "next_command": f"{DHBV_PYTHON} experiments\\dhbv\\run_dmg_aligned_full_seed.py --model both --seed 111 --device cuda:0 --max-epochs 50 --skip-existing --output-dir experiments\\results\\dmg_aligned_benchmark\\full_seed111_epoch50",
    }
    RECOMMENDATION_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_report(
    inventory: list[RunInventory],
    estimates: dict[str, Any],
    counts: dict[str, Any],
    disk: dict[str, str],
    figure_notes: list[str],
) -> None:
    options = training_options(estimates)
    lines: list[str] = []
    lines.extend(
        [
            "# Training Sufficiency Plan",
            "",
            f"Generated: {datetime.now().isoformat(timespec='seconds')}",
            "",
            "This report inspects existing artifacts only. It does not launch training, rerun perturbation evaluation, or modify raw data.",
            "",
            "## Current State",
            "",
            "### dMG-aligned benchmark",
            "",
            f"- Runs inventoried: {counts['dmg_aligned_epoch20']['runs']}",
            f"- Models: {', '.join(counts['dmg_aligned_epoch20']['models'])}",
            f"- Seeds: {', '.join(counts['dmg_aligned_epoch20']['seeds'])}",
            f"- Completed epoch range: {counts['dmg_aligned_epoch20']['completed_epoch_min']} to {counts['dmg_aligned_epoch20']['completed_epoch_max']}",
            f"- Prediction files present: {counts['dmg_aligned_epoch20']['prediction_files']}/{counts['dmg_aligned_epoch20']['runs']}",
            f"- Baseline metric rows present: {counts['dmg_aligned_epoch20']['baseline_metrics']}/{counts['dmg_aligned_epoch20']['runs']}",
            f"- Perturbation evaluation status: {perturbation_status(DMG_EVAL)}",
            "- Default config epochs: dMG LSTM 300; dHBV 100. The current comparison uses a 20-epoch override.",
            "",
            "### Leave-one-region-out NeuralHydrology benchmark",
            "",
            f"- Runs inventoried: {counts['region_holdout_epoch3']['runs']}",
            f"- Models: {', '.join(counts['region_holdout_epoch3']['models'])}",
            f"- Seeds: {', '.join(counts['region_holdout_epoch3']['seeds'])}",
            f"- Regions: {', '.join(counts['region_holdout_epoch3']['regions'])}",
            f"- Completed epoch range: {counts['region_holdout_epoch3']['completed_epoch_min']} to {counts['region_holdout_epoch3']['completed_epoch_max']}",
            f"- Prediction files present: {counts['region_holdout_epoch3']['prediction_files']}/{counts['region_holdout_epoch3']['runs']}",
            f"- Baseline metric rows present: {counts['region_holdout_epoch3']['baseline_metrics']}/{counts['region_holdout_epoch3']['runs']}",
            f"- Perturbation evaluation status: {perturbation_status(REGION_EVAL)}",
            "- Current configs target 3 epochs. This is diagnostic, not a fully trained regional benchmark.",
            "",
            "### Main NeuralHydrology cached ensemble experiment",
            "",
            "- Classification: no retraining needed for the current target-uncertainty thesis, assuming the existing ensemble runs remain the main analysis.",
            "- Reason: the main experiment is based on already established cached NeuralHydrology ensemble predictions. The current reviewer risk is concentrated in supporting dMG and leave-one-region-out blocks.",
            "",
            "## Undertraining Risks",
            "",
            "- dMG-aligned epoch20 block: optional robustness improvement if it remains a same-target diagnostic; recommended if kept in the main text as model-family robustness evidence; required only for strong dMG benchmark claims.",
            "- Leave-one-region-out epoch3 block: optional if supplemental; recommended if kept in main text as spatial-generalization evidence; required only for strong regional benchmark/generalization claims.",
            "- Main NeuralHydrology cached ensemble: no retraining needed unless the manuscript makes new claims beyond evaluation-time target perturbation sensitivity.",
            "",
            "## Runtime Estimates",
            "",
            f"- dMG LSTM seconds/epoch: {estimates['dmg_seconds_per_epoch'].get('dmg_lstm'):.1f}" if estimates["dmg_seconds_per_epoch"].get("dmg_lstm") else "- dMG LSTM seconds/epoch: unknown",
            f"- dHBV seconds/epoch: {estimates['dmg_seconds_per_epoch'].get('dhbv'):.1f}" if estimates["dmg_seconds_per_epoch"].get("dhbv") else "- dHBV seconds/epoch: unknown",
            f"- standard CudaLSTM region-holdout seconds/epoch: {estimates['region_seconds_per_epoch'].get('standard_cudalstm'):.1f}" if estimates["region_seconds_per_epoch"].get("standard_cudalstm") else "- standard CudaLSTM region-holdout seconds/epoch: unknown",
            f"- classical quantile LSTM region-holdout seconds/epoch: {estimates['region_seconds_per_epoch'].get('classicallstm'):.1f}" if estimates["region_seconds_per_epoch"].get("classicallstm") else "- classical quantile LSTM region-holdout seconds/epoch: unknown",
            f"- Option 1A dMG to 100 epochs, new-output-dir estimate: {fmt_hours(estimates.get('option_1a_dmg_100_hours_new_dir'))} GPU hours",
            f"- Option 1B dMG defaults, new-output-dir estimate: {fmt_hours(estimates.get('option_1b_dmg_defaults_hours_new_dir'))} GPU hours",
            f"- Option 2A region-holdout to 20 epochs, new-output-dir estimate: {fmt_hours(estimates.get('option_2a_region_20_hours_new_dir'))} GPU hours",
            f"- Option 2B region-holdout to 50 epochs, new-output-dir estimate: {fmt_hours(estimates.get('option_2b_region_50_hours_new_dir'))} GPU hours",
            f"- Existing dMG epoch20 output size: {disk['dmg_epoch20_outputs_gb']} GB",
            f"- Existing region-holdout epoch3 run size: {disk['region_epoch3_runs_gb']} GB",
            "",
            "These estimates assume new output directories to preserve existing epoch-20 and epoch-3 outputs. They are approximate because data loading, validation, and checkpoint writes vary by run.",
            "",
            "## Training Options",
            "",
        ]
    )
    for option in options:
        lines.extend(
            [
                f"### {option['option']}: {option['name']}",
                "",
                f"- Training jobs: {option['jobs']}",
                f"- Existing completed jobs: {option['existing_completed_jobs']}",
                f"- New jobs required: {option['new_jobs_required']}",
                f"- Approximate GPU hours: {fmt_hours(option['gpu_hours'])}",
                f"- Expected reduction in reviewer concern: {option['reviewer_concern_reduction']}",
                f"- Risks: {option['risks']}",
                f"- Figure/table impact: {option['manuscript_impact']}",
                "",
            ]
        )
    lines.extend(
        [
            "## Learning Curve and Convergence Diagnostics",
            "",
            *[f"- {note}" for note in figure_notes],
            "- dMG per-batch losses were summarized by epoch where large logs were available.",
            "- Region-holdout standard CudaLSTM validation NSE is available for existing epoch-3 runs.",
            "- Region-holdout classical quantile LSTM validation curves are limited because validation is disabled in those configs.",
            "- Convergence cannot be fully assessed from epoch-3 or epoch-20 endpoints alone; continuation pilots are the lower-risk next step.",
            "",
            "## Proposed Continuation Pilots",
            "",
            "### Pilot 1: dMG rerun pilot",
            "",
            "Run seed111 for both dMG LSTM and dHBV to 50 epochs in a new output directory, then compare baseline metrics and perturbation sensitivity against epoch20.",
            "",
            "```powershell",
            f"{DHBV_PYTHON} experiments\\dhbv\\run_dmg_aligned_full_seed.py --model both --seed 111 --device cuda:0 --max-epochs 50 --skip-existing --output-dir experiments\\results\\dmg_aligned_benchmark\\full_seed111_epoch50",
            "```",
            "",
            "### Pilot 2: region-holdout continuation pilot",
            "",
            "Run regions 3 and 7 for both model families, seed111, to 20 epochs. Region 3 is a lower-skill diagnostic region and Region 7 had high event sensitivity.",
            "",
            "```powershell",
            f"{NH_PYTHON} experiments\\rating_curve_uncertainty\\run_region_holdout_full.py --execute --models standard_cudalstm classicallstm --regions 3 7 --seeds 111 --epochs 20 --device cuda:0 --skip-existing --max-runs 4",
            "```",
            "",
            "## Decision Criteria",
            "",
            "### dMG",
            "",
            "- If epoch100/default median NSE changes by less than 0.03 from epoch20 and event peak-error scenario ordering is unchanged, keep the current dMG result and report epoch20 as sufficient for robustness.",
            "- If baseline metrics improve substantially but perturbation-sensitivity patterns remain similar, update the manuscript with longer-run results.",
            "- If model rankings or sensitivity conclusions change, replace the dMG section.",
            "",
            "### Leave-one-region-out",
            "",
            "- If epoch20/50 retains the same qualitative event-sensitivity pattern, keep it in the main text or supplement depending on manuscript length.",
            "- If epoch3 is unstable, replace it with the longer run or move epoch3 to supplement.",
            "- If cost is high and results are not central, move leave-one-region-out to supplement.",
            "",
            "Quantitative gates: median NSE change < 0.03 is small; event peak-error shift pattern correlation > 0.9 is stable; unchanged scenario ordering is stable; ranking-change heatmaps remain secondary if metric-shift heatmaps are stable.",
            "",
            "## How Longer Training Would Affect Manuscript Claims",
            "",
            "- dMG: default-length training would allow removing the phrase '20-epoch' from the dMG benchmark. A 100-epoch same-count schedule would reduce but not eliminate that caveat for the LSTM default.",
            "- Model-family robustness: longer dMG training would support stronger dMG LSTM versus dHBV robustness language, especially if sensitivity patterns remain stable.",
            "- Leave-one-region-out: epoch20/50 would make it more defensible to keep the region-holdout block in the main text as spatial-generalization evidence.",
            "- Figures/tables to regenerate: dMG prediction caches, dMG ensemble cache, dMG perturbation evaluation, dMG baseline and sensitivity figures/tables; region-holdout prediction caches, held-out ensemble caches, perturbation evaluation, baseline and event-sensitivity figures/tables.",
            "- Caveats that remain even after longer training: perturbations are stylized target-sensitivity scenarios; rating curves are not directly estimated; dMG threshold basis differs unless reworked; evaluation-only design does not test training with perturbed labels.",
            "",
            "## Recommendation",
            "",
            "Do not launch full longer training yet. Run Pilot 1 first if the dMG block remains in the main text. Run Pilot 2 only if leave-one-region-out remains in the main text rather than supplement. If speed matters, Option 0 is scientifically acceptable if the manuscript softens the supporting blocks and keeps the main thesis on the established NeuralHydrology ensemble.",
            "",
            "Next exact command:",
            "",
            "```powershell",
            f"{DHBV_PYTHON} experiments\\dhbv\\run_dmg_aligned_full_seed.py --model both --seed 111 --device cuda:0 --max-epochs 50 --skip-existing --output-dir experiments\\results\\dmg_aligned_benchmark\\full_seed111_epoch50",
            "```",
            "",
            "## Output Files",
            "",
            f"- Inventory CSV: `{rel(INVENTORY_CSV)}`",
            f"- Recommendation JSON: `{rel(RECOMMENDATION_JSON)}`",
            f"- Proposed commands: `{rel(COMMANDS_PS1)}`",
            f"- Figures: `{rel(FIG_DIR)}`",
            "",
        ]
    )
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    dmg_rows = collect_dmg_inventory()
    region_rows = collect_region_inventory()
    inventory = dmg_rows + region_rows
    write_csv(INVENTORY_CSV, [row.asdict() for row in inventory])

    estimates = runtime_estimates(inventory)
    counts = summarize_counts(inventory)
    disk = estimate_disk_cost()

    figure_notes = []
    for pdf, png, note in [
        plot_dmg_learning_curves(),
        plot_region_learning_curves(region_rows),
        plot_runtime_estimates(estimates),
    ]:
        if pdf and png:
            figure_notes.append(f"{note}: `{rel(pdf)}`, `{rel(png)}`")
        else:
            figure_notes.append(note)

    write_commands()
    write_recommendation(estimates, counts, disk)
    write_report(inventory, estimates, counts, disk, figure_notes)

    print(f"wrote {rel(INVENTORY_CSV)}")
    print(f"wrote {rel(REPORT_MD)}")
    print(f"wrote {rel(RECOMMENDATION_JSON)}")
    print(f"wrote {rel(COMMANDS_PS1)}")
    for note in figure_notes:
        print(note)
    print("recommendation: run dMG seed111 rerun pilot before any full longer training")
    print(
        "next command: "
        f"{DHBV_PYTHON} experiments\\dhbv\\run_dmg_aligned_full_seed.py --model both --seed 111 "
        "--device cuda:0 --max-epochs 50 --skip-existing "
        "--output-dir experiments\\results\\dmg_aligned_benchmark\\full_seed111_epoch50"
    )


if __name__ == "__main__":
    main()
