"""Queue, status, and explicit sequential execution for full region-holdout runs."""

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
DEFAULT_MODELS = ["standard_cudalstm", "classicallstm"]
DEFAULT_REGIONS = list(range(1, 8))
DEFAULT_SEEDS = [111, 222, 333]
CHECKPOINT_TEMPLATE = "model_epoch{epoch:03d}.pt"


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def load_yaml(path: Path) -> dict[str, Any]:
    yaml = YAML(typ="safe")
    with path.open("r", encoding="utf-8") as fp:
        return yaml.load(fp)


def write_yaml(path: Path, data: dict[str, Any]) -> None:
    yaml = YAML()
    yaml.default_flow_style = False
    yaml.indent(mapping=2, sequence=4, offset=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        yaml.dump(data, fp)


def config_path(model: str, region: int, seed: int) -> Path:
    return CONFIG_DIR / f"{model}_region{region}_seed{seed}.yml"


def runtime_config_path(model: str, region: int, seed: int, epochs: int | None, device: str | None) -> Path:
    suffix = []
    if epochs is not None:
        suffix.append(f"epoch{epochs}")
    if device is not None:
        suffix.append(device.replace(":", ""))
    if not suffix:
        return config_path(model, region, seed)
    return CONFIG_DIR / "runtime" / f"{model}_region{region}_seed{seed}_{'_'.join(suffix)}.yml"


def maybe_write_runtime_config(base_path: Path, model: str, region: int, seed: int, epochs: int | None, device: str | None) -> Path:
    cfg = load_yaml(base_path)
    changed = False
    if epochs is not None and int(cfg.get("epochs", epochs)) != epochs:
        cfg["epochs"] = epochs
        changed = True
    if device is not None and str(cfg.get("device", "")) != device:
        cfg["device"] = device
        changed = True
    if not changed:
        return base_path
    suffix = []
    if epochs is not None:
        suffix.append(f"epoch{epochs}")
    if device is not None:
        suffix.append(device.replace(":", ""))
    if suffix:
        cfg["experiment_name"] = f"{cfg['experiment_name']}_{'_'.join(suffix)}"
    out_path = runtime_config_path(model, region, seed, epochs, device)
    write_yaml(out_path, cfg)
    return out_path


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


def expected_checkpoint_path(run_dir: Path | None, epoch: int) -> Path | None:
    if run_dir is None:
        return None
    return run_dir / CHECKPOINT_TEMPLATE.format(epoch=epoch)


def latest_log_file(experiment_name: str) -> Path | None:
    candidates = sorted(LOG_DIR.glob(f"{experiment_name}_*.log"), key=lambda path: path.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


def log_returncode(log_path: Path | None) -> int | None:
    if log_path is None or not log_path.exists():
        return None
    try:
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
    except OSError:
        return None
    for line in reversed(tail):
        if line.startswith("returncode="):
            value = line.split("=", 1)[1].strip()
            if value.lstrip("-").isdigit():
                return int(value)
    return None


def row_status(run_dir: Path | None, log_path: Path | None, latest_epoch: int, target_epochs: int) -> str:
    checkpoint = expected_checkpoint_path(run_dir, target_epochs)
    if checkpoint is not None and checkpoint.exists():
        return "completed"
    returncode = log_returncode(log_path)
    if returncode is not None and returncode != 0:
        return "failed"
    if run_dir is None:
        return "missing"
    if latest_epoch > 0:
        return "partial"
    return "started"


def status_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    completed = sum(1 for row in rows if row["status"] == "completed")
    failed = sum(1 for row in rows if row["status"] == "failed")
    missing = len(rows) - completed - failed
    return {"completed": completed, "failed": failed, "missing": missing}


def build_queue(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model in args.models:
        for region in args.regions:
            for seed in args.seeds:
                base_path = config_path(model, region, seed)
                if not base_path.exists():
                    raise FileNotFoundError(f"Missing config: {base_path}")
                cfg_path = maybe_write_runtime_config(base_path, model, region, seed, args.epochs, args.device)
                cfg = load_yaml(cfg_path)
                run_root = (ROOT / cfg["run_dir"]).resolve()
                run_dir = latest_run_dir(str(cfg["experiment_name"]), run_root)
                done_epoch = completed_epoch(run_dir)
                target_epochs = int(cfg["epochs"])
                log_path = latest_log_file(str(cfg["experiment_name"]))
                checkpoint_path = expected_checkpoint_path(run_dir, target_epochs)
                status = row_status(run_dir, log_path, done_epoch, target_epochs)
                rows.append(
                    {
                        "model": model,
                        "region": region,
                        "seed": seed,
                        "config_file": rel(cfg_path),
                        "experiment_name": cfg["experiment_name"],
                        "target_epochs": target_epochs,
                        "completed_epoch": done_epoch,
                        "latest_epoch": done_epoch,
                        "status": status,
                        "run_dir": rel(run_dir) if run_dir else "",
                        "expected_checkpoint": rel(checkpoint_path) if checkpoint_path else "",
                        "log_file": rel(log_path) if log_path else "",
                        "command": subprocess.list2cmdline(
                            [
                                sys.executable,
                                "-m",
                                "neuralhydrology.nh_run",
                                "train",
                                "--config-file",
                                rel(cfg_path),
                            ]
                        ),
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
        "status",
        "run_dir",
        "expected_checkpoint",
        "log_file",
        "command",
    ]
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_status(rows: list[dict[str, Any]], queue_path: Path) -> Path:
    path = RESULT_DIR / "region_holdout_full_status.md"
    counts = status_counts(rows)
    lines = [
        "# Region Holdout Full Status",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        f"- Queue file: `{rel(queue_path)}`",
        f"- Selected run count: {len(rows)}",
        f"- Completed count: {counts['completed']}",
        f"- Missing or incomplete count: {counts['missing']}",
        f"- Failed count: {counts['failed']}",
        "- Pilot/full distinction: epoch-3 pilot runs are counted as completed only when the selected config targets epoch 3 and its experiment name matches the selected full-queue config. Epoch overrides use separate runtime config names and do not count epoch-3 pilot outputs as full-run completions.",
        "",
        "| Model | Region | Seed | Status | Latest epoch | Target epochs | Run dir | Log file | Config |",
        "|---|---:|---:|---|---:|---:|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['region']} | {row['seed']} | {row['status']} | "
            f"{row['latest_epoch']} | {row['target_epochs']} | `{row['run_dir']}` | "
            f"`{row['log_file']}` | `{row['config_file']}` |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_plan(rows: list[dict[str, Any]]) -> Path:
    path = RESULT_DIR / "region_holdout_full_plan.md"
    lines = [
        "# Region Holdout Full Plan",
        "",
        "This runner is status-only unless `--execute` is passed. Training jobs are launched sequentially so no parallel GPU jobs are created.",
        "",
        f"- Selected run count: {len(rows)}",
        "- Config directory: `experiments/configs/region_holdout/`",
        "- Log directory: `experiments/results/rating_curve_uncertainty/region_holdout/logs/`",
        "",
        "Default status command:",
        "",
        "```powershell",
        "R:\\Code\\Envs\\nh_quantum\\python.exe experiments\\rating_curve_uncertainty\\run_region_holdout_full.py --models standard_cudalstm classicallstm --regions 1 2 3 4 5 6 7 --seeds 111 222 333 --device cuda:0 --skip-existing",
        "```",
        "",
        "Execution command:",
        "",
        "```powershell",
        "R:\\Code\\Envs\\nh_quantum\\python.exe experiments\\rating_curve_uncertainty\\run_region_holdout_full.py --execute --models standard_cudalstm classicallstm --regions 1 2 3 4 5 6 7 --seeds 111 222 333 --device cuda:0 --skip-existing",
        "```",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_queue_status_plan(rows: list[dict[str, Any]]) -> tuple[Path, Path, Path]:
    queue_path = RESULT_DIR / "region_holdout_full_queue.csv"
    write_csv(queue_path, rows)
    status_path = write_status(rows, queue_path)
    plan_path = write_plan(rows)
    return queue_path, status_path, plan_path


def command_parts(row: dict[str, Any]) -> list[str]:
    return [
        sys.executable,
        "-m",
        "neuralhydrology.nh_run",
        "train",
        "--config-file",
        row["config_file"],
    ]


def run_one(row: dict[str, Any], dry_run: bool = False) -> Path | None:
    if dry_run:
        print(f"DRY RUN: {row['command']}")
        return None
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOG_DIR / f"{row['experiment_name']}_{timestamp}.log"
    command = command_parts(row)
    start = time.perf_counter()
    print(f"launching {row['model']} region {row['region']} seed {row['seed']}")
    print(f"command: {subprocess.list2cmdline(command)}")
    print(f"log file: {log_path}")
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"start={datetime.now().isoformat(timespec='seconds')}\n")
        log.write(f"model={row['model']}\n")
        log.write(f"region={row['region']}\n")
        log.write(f"seed={row['seed']}\n")
        log.write(f"target_epochs={row['target_epochs']}\n")
        log.write(f"config_file={row['config_file']}\n")
        log.write(f"command={subprocess.list2cmdline(command)}\n\n")
        log.flush()
        completed = subprocess.run(command, cwd=ROOT, text=True, stdout=log, stderr=subprocess.STDOUT)
        log.write(f"\nend={datetime.now().isoformat(timespec='seconds')}\n")
        log.write(f"runtime_seconds={time.perf_counter() - start:.2f}\n")
        log.write(f"returncode={completed.returncode}\n")
    if completed.returncode != 0:
        raise RuntimeError(f"Training failed for {row['experiment_name']}; see {log_path}")
    cfg = load_yaml((ROOT / row["config_file"]).resolve())
    run_dir = latest_run_dir(str(cfg["experiment_name"]), (ROOT / cfg["run_dir"]).resolve())
    checkpoint = expected_checkpoint_path(run_dir, int(row["target_epochs"]))
    if checkpoint is None or not checkpoint.exists():
        latest_epoch = completed_epoch(run_dir)
        raise RuntimeError(
            f"Training returned successfully but expected checkpoint is missing for {row['experiment_name']}: "
            f"{rel(checkpoint) if checkpoint else 'no run_dir'}; latest epoch is {latest_epoch}."
        )
    return log_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=DEFAULT_MODELS)
    parser.add_argument("--regions", nargs="+", type=int, default=DEFAULT_REGIONS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true", help="Reserved for future checkpoint resume handling.")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--max-runs", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true", help="Actually launch training. Omit for queue/status only.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.resume:
        print("resume requested: automatic resume is not supported by this runner; partial runs will not be resumed silently.")
    rows = build_queue(args)
    queue_path, status_path, plan_path = write_queue_status_plan(rows)
    counts = status_counts(rows)
    print(f"wrote queue: {queue_path}")
    print(f"wrote status: {status_path}")
    print(f"wrote plan: {plan_path}")
    print(f"selected run count: {len(rows)}")
    print(f"completed count: {counts['completed']}")
    print(f"missing count: {counts['missing']}")
    print(f"failed count: {counts['failed']}")
    if args.status:
        return
    if not args.execute:
        print("Dry run only. Add --execute to start training.")
        if args.dry_run:
            for row in rows:
                if row["status"] != "completed":
                    print(f"DRY RUN: {row['command']}")
        return

    if args.resume:
        partial = [row for row in rows if row["status"] in {"partial", "started"}]
        if partial:
            print("Resume was requested, but this runner cannot resume partial NeuralHydrology runs automatically.")
            print("Partial runs:")
            for row in partial:
                print(f"  {row['model']} region {row['region']} seed {row['seed']}: {row['run_dir']}")
            raise SystemExit(2)

    runnable = [row for row in rows if row["status"] != "completed"]
    if args.skip_existing:
        runnable = [row for row in runnable if not row["run_dir"] and row["status"] != "failed"]
    if args.max_runs is not None:
        runnable = runnable[: args.max_runs]
    if not runnable:
        print("No missing runs selected for execution.")
        return

    launched = 0
    failed: list[str] = []
    for row in runnable:
        if args.dry_run:
            run_one(row, dry_run=True)
            launched += 1
            continue
        try:
            run_one(row)
            launched += 1
        except Exception as exc:
            failed.append(f"{row['model']} region {row['region']} seed {row['seed']}")
            print(f"failed: {failed[-1]}: {exc}", flush=True)
            break
        finally:
            rows = build_queue(args)
            write_queue_status_plan(rows)

    final_rows = build_queue(args)
    write_queue_status_plan(final_rows)
    final_counts = status_counts(final_rows)
    missing_epochs = {
        f"{row['model']}_region{row['region']}_seed{row['seed']}": int(row["target_epochs"]) - int(row["latest_epoch"])
        for row in final_rows
        if row["status"] != "completed"
    }
    completed_runs = [
        f"{row['model']}_region{row['region']}_seed{row['seed']}"
        for row in final_rows
        if row["status"] == "completed"
    ]
    print("final full-run summary:")
    print(f"  launched runs: {launched}")
    print(f"  completed regions/runs: {completed_runs}")
    print(f"  failed runs: {failed}")
    print(f"  completed count: {final_counts['completed']}")
    print(f"  missing count: {final_counts['missing']}")
    print(f"  failed count: {final_counts['failed']}")
    print(f"  missing epochs: {missing_epochs}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
