"""Create local self-contained dMG-aligned benchmark configs."""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_REPO = ROOT / "external" / "generic_deltamodel"
DEFAULT_OUTPUT_DIR = ROOT / "experiments" / "configs" / "dmg_aligned"
DEFAULT_RUN_ROOT = ROOT / "experiments" / "results" / "dmg_aligned_benchmark" / "runs"
DEFAULT_BUNDLE = ROOT / "data" / "external" / "dmg_camels" / "1-camels"
SOURCE_CONFIGS = {
    "dmg_lstm": EXTERNAL_REPO / "example" / "conf" / "config_lstm.yaml",
    "dhbv": EXTERNAL_REPO / "example" / "conf" / "config_dhbv.yaml",
}
OBS_CONFIG = EXTERNAL_REPO / "example" / "conf" / "observations" / "camels_531.yaml"
SEEDS = [111, 222, 333]


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _load(path: Path) -> dict[str, Any]:
    return OmegaConf.to_container(OmegaConf.load(path), resolve=False)


def _load_subset_values(path: Path) -> list[int]:
    text = path.read_text(encoding="utf-8").strip()
    try:
        values = json.loads(text)
    except json.JSONDecodeError:
        values = [item.strip().strip(",") for item in text.strip("[]").replace("\n", ",").split(",")]
    return [int(value) for value in values if str(value).strip()]


def _write_subset(source_subset: Path, output_dir: Path, basin_count: int) -> Path:
    selected = _load_subset_values(source_subset)[:basin_count]
    subset_path = output_dir / f"dmg_aligned_smoke_{basin_count}_basins.json"
    subset_path.write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    return subset_path


def _bundle_paths(bundle: Path) -> dict[str, str]:
    return {
        "data_path": str((bundle / "camels_daymetv2").resolve()),
        "gage_info": str((bundle / "gage_id.npy").resolve()),
        "subset_path": str((bundle / "531sub_id.txt").resolve()),
    }


def _prepare_config(
    model_key: str,
    source: dict[str, Any],
    obs: dict[str, Any],
    *,
    seed: int,
    smoke: bool,
    subset_path: Path,
    bundle: Path,
    run_root: Path,
    device: str,
) -> dict[str, Any]:
    cfg = copy.deepcopy(source)
    cfg.pop("defaults", None)
    cfg["mode"] = "train"
    cfg["seed"] = seed
    cfg["device"] = device
    cfg["gpu_id"] = 0
    cfg["cache_states"] = False
    cfg["data_loader"] = "HydroLoader"
    cfg["data_sampler"] = "HydroSampler"
    cfg["trainer"] = "Trainer"
    cfg["output_dir"] = str((run_root / ("smoke" if smoke else "full_seed111") / model_key / f"seed{seed}").resolve())
    cfg["model_dir"] = str((Path(cfg["output_dir"]) / "model").resolve())
    cfg["plot_dir"] = str((Path(cfg["output_dir"]) / "plot").resolve())
    cfg["sim_dir"] = str((Path(cfg["output_dir"]) / "sim").resolve())
    cfg["observations"] = dict(obs)
    cfg["observations"].update(_bundle_paths(bundle))
    cfg["observations"]["subset_path"] = str(subset_path.resolve())
    cfg["train"]["start_time"] = "1999/10/01"
    cfg["train"]["end_time"] = "2008/09/30"
    cfg["test"]["start_time"] = "1989/10/01"
    cfg["test"]["end_time"] = "1999/09/30"
    cfg["sim"]["start_time"] = "1989/10/01"
    cfg["sim"]["end_time"] = "1999/09/30"
    cfg["model"]["warmup"] = 365
    cfg["model"]["rho"] = 365
    cfg["model"]["output_unit"] = "mm/d"
    if smoke:
        cfg["train"]["epochs"] = 1
        cfg["train"]["save_epoch"] = 1
        cfg["train"]["batch_size"] = 5
        cfg["test"]["batch_size"] = 5
        cfg["sim"]["batch_size"] = 5
        cfg["test"]["test_epoch"] = 1
        if device == "cpu":
            cfg["model"]["nn"]["name"] = "LstmModel"
            cfg["model"]["nn"]["hidden_size"] = min(int(cfg["model"]["nn"].get("hidden_size", 64)), 64)
            cfg["model"]["nn"]["dropout"] = 0.0
    else:
        cfg["test"]["test_epoch"] = int(cfg["train"]["epochs"])
    return cfg


def _write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config=OmegaConf.create(payload), f=path)


def create(args: argparse.Namespace) -> int:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    obs = _load(OBS_CONFIG)
    bundle = args.bundle.resolve()
    required = [bundle / "camels_daymetv2", bundle / "gage_id.npy", bundle / "531sub_id.txt"]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing dMG bundle paths: " + ", ".join(missing))
    smoke_subset = _write_subset(bundle / "531sub_id.txt", args.output_dir, args.smoke_basin_count)
    source_configs = {key: _load(path) for key, path in SOURCE_CONFIGS.items()}
    written: list[Path] = []
    for seed in SEEDS:
        for model_key, source in source_configs.items():
            if seed == 111:
                smoke_cfg = _prepare_config(
                    model_key,
                    source,
                    obs,
                    seed=seed,
                    smoke=True,
                    subset_path=smoke_subset,
                    bundle=bundle,
                    run_root=args.run_root,
                    device=args.smoke_device,
                )
                smoke_name = "dmg_lstm_smoke_seed111.yaml" if model_key == "dmg_lstm" else "dhbv_smoke_seed111.yaml"
                path = args.output_dir / smoke_name
                _write_yaml(path, smoke_cfg)
                written.append(path)
                full_cfg = _prepare_config(
                    model_key,
                    source,
                    obs,
                    seed=seed,
                    smoke=False,
                    subset_path=bundle / "531sub_id.txt",
                    bundle=bundle,
                    run_root=args.run_root,
                    device=args.full_device,
                )
                full_name = "dmg_lstm_full_seed111.yaml" if model_key == "dmg_lstm" else "dhbv_full_seed111.yaml"
                path = args.output_dir / full_name
                _write_yaml(path, full_cfg)
                written.append(path)
            else:
                full_cfg = _prepare_config(
                    model_key,
                    source,
                    obs,
                    seed=seed,
                    smoke=False,
                    subset_path=bundle / "531sub_id.txt",
                    bundle=bundle,
                    run_root=args.run_root,
                    device=args.full_device,
                )
                full_name = f"{model_key}_full_seed{seed}.yaml"
                path = args.output_dir / full_name
                _write_yaml(path, full_cfg)
                written.append(path)
    manifest = {
        "created_configs": [_relative(path) for path in written],
        "smoke_subset": _relative(smoke_subset),
        "bundle": _relative(bundle),
        "note": "Seed222/333 configs are generated for later use only; do not train until seed111 succeeds.",
    }
    (args.output_dir / "config_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for path in written:
        print(f"wrote {_relative(path)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--smoke-basin-count", type=int, default=5)
    parser.add_argument("--smoke-device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--full-device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    return create(args)


if __name__ == "__main__":
    raise SystemExit(main())
