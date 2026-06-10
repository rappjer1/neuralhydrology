"""Generate NeuralHydrology configs for leave-one-region-out experiments."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML


ROOT = Path(__file__).resolve().parents[2]
REGION_LIST_DIR = ROOT / "experiments" / "basin_lists" / "region_holdout"
OUTPUT_DIR = ROOT / "experiments" / "configs" / "region_holdout"
RESULT_DIR = ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "region_holdout"
RUN_DIR = "experiments/runs/region_holdout"

TEMPLATES = {
    "standard_cudalstm": ROOT / "experiments" / "configs" / "standard_lstm" / "standard_cudalstm_camels_static_seed111.yml",
    "classicallstm": ROOT / "experiments" / "configs" / "standard_quantile" / "classicallstm_standard_quantile_lastn_seed111.yml",
}
DEFAULT_MODELS = ["standard_cudalstm", "classicallstm"]
DEFAULT_REGIONS = list(range(1, 8))
DEFAULT_SEEDS = [111, 222, 333]
QUANTILE_KEYS_TO_REMOVE = [
    "quantum_latent_dim",
    "quantum_n_qubits",
    "quantum_n_layers",
    "quantum_backend",
    "quantum_shots",
    "freeze_quantum_layer",
]


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT)).replace("\\", "/")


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


def count_basin_file(path: Path) -> int:
    return sum(1 for line in path.read_text().splitlines() if line.strip())


def train_file(region: int) -> Path:
    return REGION_LIST_DIR / f"region{region}_train_basins.txt"


def heldout_file(region: int) -> Path:
    return REGION_LIST_DIR / f"region{region}_heldout_basins.txt"


def config_name(model: str, region: int, seed: int) -> str:
    return f"{model}_region{region}_seed{seed}"


def config_path(model: str, region: int, seed: int) -> Path:
    return OUTPUT_DIR / f"{config_name(model, region, seed)}.yml"


def update_config(
    template: dict[str, Any],
    model: str,
    region: int,
    seed: int,
    epochs: int | None,
    device: str,
) -> dict[str, Any]:
    cfg = dict(template)
    name = config_name(model, region, seed)
    train_count = count_basin_file(train_file(region))
    cfg["experiment_name"] = name
    cfg["run_dir"] = RUN_DIR
    cfg["seed"] = seed
    cfg["device"] = device
    cfg["train_basin_file"] = rel(train_file(region))
    cfg["validation_basin_file"] = rel(train_file(region))
    cfg["test_basin_file"] = rel(heldout_file(region))
    if epochs is not None:
        cfg["epochs"] = epochs
    if model == "standard_cudalstm":
        cfg["model"] = "cudalstm"
        if int(cfg.get("validate_every", 0)) > 0:
            cfg["validate_n_random_basins"] = train_count
    elif model == "classicallstm":
        cfg["model"] = "classicallstm"
        cfg["loss"] = "PinballLoss"
        cfg["quantiles"] = [0.05, 0.1, 0.5, 0.9, 0.95]
        cfg["monotonic_quantiles"] = True
        cfg["head_predict_last_n_only"] = True
        for key in QUANTILE_KEYS_TO_REMOVE:
            cfg.pop(key, None)
    else:
        raise ValueError(f"Unsupported model: {model}")
    return cfg


def write_manifest(rows: list[dict[str, Any]]) -> Path:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULT_DIR / "region_holdout_config_manifest.csv"
    columns = [
        "model",
        "region",
        "seed",
        "config_file",
        "experiment_name",
        "train_basin_file",
        "validation_basin_file",
        "test_basin_file",
        "train_basin_count",
        "heldout_basin_count",
        "epochs",
        "device",
    ]
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_generation_summary(rows: list[dict[str, Any]], manifest_path: Path) -> Path:
    path = RESULT_DIR / "region_holdout_config_summary.md"
    lines = [
        "# Region Holdout Config Summary",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        f"- Config directory: `{OUTPUT_DIR.relative_to(ROOT)}`",
        f"- Manifest: `{manifest_path.relative_to(ROOT)}`",
        f"- Config count: {len(rows)}",
        f"- Models: {', '.join(sorted(set(str(row['model']) for row in rows)))}",
        f"- Seeds: {', '.join(str(seed) for seed in sorted(set(int(row['seed']) for row in rows)))}",
        f"- Regions: {', '.join(str(region) for region in sorted(set(int(row['region']) for row in rows)))}",
        "",
        "Validation basin files are set to the training-region basin files. Held-out region basins are used only for test/evaluation.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=DEFAULT_MODELS)
    parser.add_argument("--regions", nargs="+", type=int, default=DEFAULT_REGIONS, choices=DEFAULT_REGIONS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--epochs", type=int, default=None, help="Override template epochs.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    global OUTPUT_DIR
    OUTPUT_DIR = args.output_dir.resolve()
    rows: list[dict[str, Any]] = []
    templates = {model: load_yaml(path) for model, path in TEMPLATES.items()}
    for model in args.models:
        for region in args.regions:
            if not train_file(region).exists() or not heldout_file(region).exists():
                raise FileNotFoundError(f"Missing basin lists for region {region}; run build_region_holdout_basin_lists.py first.")
            train_count = count_basin_file(train_file(region))
            heldout_count = count_basin_file(heldout_file(region))
            for seed in args.seeds:
                cfg = update_config(templates[model], model, region, seed, args.epochs, args.device)
                out_path = config_path(model, region, seed)
                write_yaml(out_path, cfg)
                rows.append(
                    {
                        "model": model,
                        "region": region,
                        "seed": seed,
                        "config_file": rel(out_path),
                        "experiment_name": cfg["experiment_name"],
                        "train_basin_file": cfg["train_basin_file"],
                        "validation_basin_file": cfg["validation_basin_file"],
                        "test_basin_file": cfg["test_basin_file"],
                        "train_basin_count": train_count,
                        "heldout_basin_count": heldout_count,
                        "epochs": cfg["epochs"],
                        "device": cfg["device"],
                    }
                )
    manifest_path = write_manifest(rows)
    summary_path = write_generation_summary(rows, manifest_path)
    print(f"wrote configs: {OUTPUT_DIR}")
    print(f"wrote manifest: {manifest_path}")
    print(f"wrote summary: {summary_path}")
    print(f"config count: {len(rows)}")


if __name__ == "__main__":
    main()
