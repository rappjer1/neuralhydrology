"""Dry-run/status and optional execution for the region-holdout pilot."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML


ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "experiments" / "configs" / "region_holdout"
RESULT_DIR = ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "region_holdout"
LOG_DIR = RESULT_DIR / "logs"
DEFAULT_REGIONS = list(range(1, 8))


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def load_yaml(path: Path) -> dict[str, Any]:
    yaml = YAML(typ="safe")
    with path.open("r", encoding="utf-8") as fp:
        return yaml.load(fp)


def config_path(region: int, seed: int) -> Path:
    return CONFIG_DIR / f"standard_cudalstm_region{region}_seed{seed}.yml"


def latest_run_dir(experiment_name: str, run_root: Path) -> Path | None:
    candidates = sorted(run_root.glob(f"{experiment_name}_*"), key=lambda path: path.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


def completed_epoch(run_dir: Path | None) -> int:
    if run_dir is None:
        return 0
    epochs = []
    for path in run_dir.glob("model_epoch*.pt"):
        suffix = path.stem.replace("model_epoch", "")
        if suffix.isdigit():
            epochs.append(int(suffix))
    return max(epochs) if epochs else 0


def validation_epoch(run_dir: Path | None) -> int:
    if run_dir is None:
        return 0
    epochs = []
    validation_dir = run_dir / "validation"
    for path in validation_dir.glob("model_epoch*"):
        suffix = path.name.replace("model_epoch", "")
        if suffix.isdigit():
            epochs.append(int(suffix))
    return max(epochs) if epochs else 0


def latest_log_file(experiment_name: str) -> Path | None:
    candidates = sorted(LOG_DIR.glob(f"{experiment_name}*.log"), key=lambda path: path.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


def log_returncode(log_path: Path | None) -> int | None:
    if log_path is None or not log_path.exists():
        return None
    try:
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
    except OSError:
        return None
    for line in reversed(tail):
        if line.startswith("returncode="):
            value = line.split("=", 1)[1].strip()
            if value.lstrip("-").isdigit():
                return int(value)
    return None


def row_status(checkpoint_epoch: int, validation_done_epoch: int, target_epochs: int, run_dir: Path | None, log_path: Path | None) -> str:
    if checkpoint_epoch >= target_epochs:
        return "complete"
    returncode = log_returncode(log_path)
    if returncode is not None and returncode != 0:
        return "failed"
    if run_dir is not None and validation_done_epoch >= target_epochs:
        return "validation_complete_checkpoint_missing"
    if run_dir is not None and (checkpoint_epoch > 0 or validation_done_epoch > 0):
        return "partial"
    if run_dir is not None:
        return "started"
    return "missing"


def build_queue(regions: list[int], seed: int, device: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    gpu = device.split(":", 1)[1] if device.startswith("cuda:") else "-1"
    for region in regions:
        cfg_path = config_path(region, seed)
        if not cfg_path.exists():
            raise FileNotFoundError(f"Missing pilot config: {cfg_path}")
        cfg = load_yaml(cfg_path)
        run_root = (ROOT / cfg["run_dir"]).resolve()
        run_dir = latest_run_dir(str(cfg["experiment_name"]), run_root)
        checkpoint_epoch = completed_epoch(run_dir)
        validation_done_epoch = validation_epoch(run_dir)
        target_epochs = int(cfg["epochs"])
        log_path = latest_log_file(str(cfg["experiment_name"]))
        status = row_status(checkpoint_epoch, validation_done_epoch, target_epochs, run_dir, log_path)
        rows.append(
            {
                "model": "standard_cudalstm",
                "region": region,
                "seed": seed,
                "config_file": rel(cfg_path),
                "experiment_name": cfg["experiment_name"],
                "target_epochs": target_epochs,
                "completed_epoch": checkpoint_epoch,
                "latest_epoch": checkpoint_epoch,
                "validation_epoch": validation_done_epoch,
                "status": status,
                "run_dir": rel(run_dir) if run_dir else "",
                "log_file": rel(log_path) if log_path else "",
                "command": f"{sys.executable} -m neuralhydrology.nh_run train --config-file {rel(cfg_path)} --gpu {gpu}",
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "model",
        "region",
        "seed",
        "config_file",
        "experiment_name",
        "target_epochs",
        "completed_epoch",
        "latest_epoch",
        "validation_epoch",
        "status",
        "run_dir",
        "log_file",
        "command",
    ]
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_status(rows: list[dict[str, Any]], queue_path: Path) -> Path:
    path = RESULT_DIR / "region_holdout_pilot_status.md"
    complete = sum(1 for row in rows if row["status"] == "complete")
    lines = [
        "# Region Holdout Pilot Status",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        f"- Queue file: `{rel(queue_path)}`",
        f"- Pilot runs: {len(rows)}",
        f"- Complete: {complete}",
        f"- Pending or partial: {len(rows) - complete}",
        "",
        "| Region | Status | Checkpoint epoch | Validation epoch | Target epochs | Run dir | Log | Config |",
        "|---:|---|---:|---:|---:|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['region']} | {row['status']} | {row['latest_epoch']} | {row['validation_epoch']} | {row['target_epochs']} | "
            f"`{row['run_dir']}` | `{row['log_file']}` | `{row['config_file']}` |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_plan(rows: list[dict[str, Any]]) -> Path:
    path = RESULT_DIR / "region_holdout_plan.md"
    pilot_command = (
        "R:\\Code\\Envs\\nh_quantum\\python.exe "
        "experiments\\rating_curve_uncertainty\\run_region_holdout_pilot.py "
        "--execute --regions 1 2 3 4 5 6 7 --seed 111 --device cuda:0"
    )
    full_command = (
        "R:\\Code\\Envs\\nh_quantum\\python.exe "
        "experiments\\rating_curve_uncertainty\\run_region_holdout_full.py "
        "--models standard_cudalstm classicallstm --regions 1 2 3 4 5 6 7 "
        "--seeds 111 222 333 --device cuda:0 --skip-existing"
    )
    lines = [
        "# Region Holdout Plan",
        "",
        "This is a leave-one-Feng-region-out test. Each fold trains on all canonical CAMELS-US basins outside one Feng-style HUC2 region and evaluates on basins inside the held-out region.",
        "",
        "This differs from the current post hoc regional summaries, which stratify metrics after training on the full experiment domain. Here, the held-out region is spatially unseen during model fitting and model-selection validation.",
        "",
        "Perturbation thresholds for the intended full evaluation should use `heldout_basin_historical_train_period`: thresholds for held-out basins are computed from held-out basin historical observations during the model-training calendar period. These observations define target perturbation scenarios only; they are not used for model fitting.",
        "",
        "## Compute Cost",
        "",
        f"- Pilot runs queued: {len(rows)} standard CudaLSTM seed111 runs.",
        "- Full run count: 42 trainings = 7 regions x 2 model families x 3 seeds.",
        "- Runs are queued sequentially; no parallel GPU jobs are launched by default.",
        "",
        "## Next Commands",
        "",
        "Dry-run/status:",
        "",
        "```powershell",
        "R:\\Code\\Envs\\nh_quantum\\python.exe experiments\\rating_curve_uncertainty\\run_region_holdout_pilot.py --regions 1 2 3 4 5 6 7 --seed 111 --device cuda:0",
        "```",
        "",
        "Pilot training after approval:",
        "",
        "```powershell",
        pilot_command,
        "```",
        "",
        "Full training after pilot success:",
        "",
        "```powershell",
        full_command,
        "```",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def run_one(row: dict[str, Any], dry_run: bool) -> None:
    if dry_run:
        print(f"DRY RUN: {row['command']}")
        return
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{row['experiment_name']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    command = [
        sys.executable,
        "-m",
        "neuralhydrology.nh_run",
        "train",
        "--config-file",
        row["config_file"],
    ]
    if " --gpu " in row["command"]:
        command.extend(["--gpu", row["command"].rsplit(" --gpu ", 1)[1]])
    start = time.perf_counter()
    print(f"launching region {row['region']}: {' '.join(command)}")
    print(f"log file: {log_path}")
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"start={datetime.now().isoformat(timespec='seconds')}\n")
        log.write(f"command={' '.join(command)}\n\n")
        log.flush()
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(f"[region {row['region']}] {line}", end="", flush=True)
            log.write(line)
            log.flush()
        returncode = process.wait()
        log.write(f"\nend={datetime.now().isoformat(timespec='seconds')}\n")
        log.write(f"runtime_seconds={time.perf_counter() - start:.2f}\n")
        log.write(f"returncode={returncode}\n")
    if returncode != 0:
        raise RuntimeError(f"Training failed for {row['experiment_name']}; see {log_path}")
    cfg = load_yaml((ROOT / row["config_file"]).resolve())
    run_dir = latest_run_dir(str(row["experiment_name"]), (ROOT / cfg["run_dir"]).resolve())
    latest_epoch = completed_epoch(run_dir)
    if latest_epoch < int(row["target_epochs"]):
        raise RuntimeError(
            f"Training returned successfully but latest root checkpoint is epoch {latest_epoch}/"
            f"{row['target_epochs']} for {row['experiment_name']}; see {log_path}"
        )


def write_queue_and_status(rows: list[dict[str, Any]]) -> tuple[Path, Path, Path]:
    queue_path = RESULT_DIR / "region_holdout_pilot_queue.csv"
    write_csv(queue_path, rows)
    status_path = write_status(rows, queue_path)
    plan_path = write_plan(rows)
    return queue_path, status_path, plan_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regions", nargs="+", type=int, default=DEFAULT_REGIONS)
    parser.add_argument("--seed", type=int, default=111)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true", help="Skip any region with an existing run directory.")
    parser.add_argument("--max-runs", type=int, default=None, help="Maximum number of missing/partial regions to launch.")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--execute", action="store_true", help="Actually launch training. Omit for queue/status only.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = build_queue(args.regions, args.seed, args.device)
    queue_path, status_path, plan_path = write_queue_and_status(rows)
    print(f"wrote queue: {queue_path}")
    print(f"wrote status: {status_path}")
    print(f"wrote plan: {plan_path}")
    for row in rows:
        print(
            f"region {row['region']}: {row['status']} checkpoint "
            f"{row['latest_epoch']}/{row['target_epochs']} validation {row['validation_epoch']}/{row['target_epochs']}"
        )
    if not args.execute:
        return

    launched = 0
    failed: list[int] = []
    for row in rows:
        if row["status"] == "complete":
            print(f"skipping complete run: {row['experiment_name']}")
            continue
        if args.skip_existing and row["run_dir"]:
            print(f"skipping existing non-complete run: {row['experiment_name']} ({row['status']})")
            continue
        if args.max_runs is not None and launched >= args.max_runs:
            print(f"max-runs reached: {args.max_runs}")
            break
        try:
            run_one(row, dry_run=args.dry_run)
        except Exception as exc:
            failed.append(int(row["region"]))
            print(f"region {row['region']} failed: {exc}", flush=True)
            if not args.dry_run:
                break
        finally:
            launched += 1
            rows = build_queue(args.regions, args.seed, args.device)
            write_queue_and_status(rows)

    final_rows = build_queue(args.regions, args.seed, args.device)
    write_queue_and_status(final_rows)
    completed = [int(row["region"]) for row in final_rows if row["status"] == "complete"]
    missing_epochs = {
        int(row["region"]): int(row["target_epochs"]) - int(row["latest_epoch"])
        for row in final_rows
        if int(row["latest_epoch"]) < int(row["target_epochs"])
    }
    print("final pilot summary:")
    print(f"  completed regions: {completed}")
    print(f"  failed regions: {failed}")
    print(f"  missing epochs: {missing_epochs}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
