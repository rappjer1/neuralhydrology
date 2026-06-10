"""Inspect dMG LSTM and dHBV training/evaluation alignment.

The script is read-only with respect to the external dMG checkout. It writes a
markdown report for the dMG-aligned benchmark plan.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_REPO = ROOT / "external" / "generic_deltamodel"
DEFAULT_OUTPUT_DIR = ROOT / "experiments" / "results" / "dmg_aligned_benchmark"
CONFIGS = {
    "dmg_lstm": EXTERNAL_REPO / "example" / "conf" / "config_lstm.yaml",
    "dhbv": EXTERNAL_REPO / "example" / "conf" / "config_dhbv.yaml",
}
NOTEBOOKS = {
    "dmg_lstm": EXTERNAL_REPO / "example" / "hydrology" / "example_lstm.ipynb",
    "dhbv": EXTERNAL_REPO / "example" / "hydrology" / "example_dhbv.ipynb",
}
OBS_CONFIG = EXTERNAL_REPO / "example" / "conf" / "observations" / "camels_531.yaml"
DMG_BUNDLE = ROOT / "data" / "external" / "dmg_camels" / "1-camels"


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _load_config(path: Path) -> dict[str, Any]:
    return OmegaConf.to_container(OmegaConf.load(path), resolve=False)


def _load_notebook_text(path: Path) -> str:
    payload = json.loads(path.read_text(encoding="utf-8"))
    parts: list[str] = []
    for cell in payload.get("cells", []):
        source = cell.get("source", [])
        if isinstance(source, list):
            parts.append("".join(source))
        else:
            parts.append(str(source))
    return "\n".join(parts)


def _find_urls(text: str) -> list[str]:
    return sorted(set(re.findall(r"https?://[^\s)'\"`]+", text)))


def _section_for_config(name: str, config: dict[str, Any], notebook_text: str, obs: dict[str, Any]) -> list[str]:
    model = config["model"]
    nn = model.get("nn") or {}
    phy = model.get("phy") or {}
    train = config["train"]
    test = config["test"]
    sim = config["sim"]
    urls = _find_urls(notebook_text)
    lines = [
        f"## {name}",
        "",
        f"- Config: `{_relative(CONFIGS[name])}`",
        f"- Notebook: `{_relative(NOTEBOOKS[name])}`",
        f"- Mode default: `{config.get('mode')}`",
        f"- Seed default: `{config.get('seed')}`",
        f"- Train period: `{train['start_time']}` to `{train['end_time']}`",
        f"- Test period: `{test['start_time']}` to `{test['end_time']}`",
        f"- Sim period: `{sim['start_time']}` to `{sim['end_time']}`",
        f"- Warmup/rho: `{model.get('warmup')}` / `{model.get('rho')}`",
        f"- Target: `{train['target']}`",
        f"- Observation target unit: `{obs.get('target_unit')}`",
        f"- Model output unit: `{model.get('output_unit')}`",
        f"- NN architecture: `{nn.get('name')}`, hidden size `{nn.get('hidden_size')}`, dropout `{nn.get('dropout')}`",
        f"- Physics model: `{phy.get('name') if phy else None}`",
        f"- NN forcings: `{', '.join(nn.get('forcings', []))}`",
        f"- Physics forcings: `{', '.join(phy.get('forcings', [])) if phy else ''}`",
        f"- Static attributes: `{len(nn.get('attributes', []))}`",
        f"- Optimizer/loss: `{train['optimizer']['name']}` / `{train['loss_function']['name']}`",
        f"- Epochs/save epoch: `{train['epochs']}` / `{train.get('save_epoch')}`",
        f"- Batch sizes train/test/sim: `{train['batch_size']}` / `{test['batch_size']}` / `{sim['batch_size']}`",
        f"- Model dir default: `{config.get('model_dir')}`",
    ]
    if urls:
        lines.append(f"- Referenced URLs: `{'; '.join(urls)}`")
    lines.append("")
    return lines


def inspect(args: argparse.Namespace) -> int:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    configs = {name: _load_config(path) for name, path in CONFIGS.items()}
    notebooks = {name: _load_notebook_text(path) for name, path in NOTEBOOKS.items()}
    obs = _load_config(OBS_CONFIG)

    lstm = configs["dmg_lstm"]
    dhbv = configs["dhbv"]
    aligned = {
        "train_period": lstm["train"]["start_time"] == dhbv["train"]["start_time"]
        and lstm["train"]["end_time"] == dhbv["train"]["end_time"],
        "test_period": lstm["test"]["start_time"] == dhbv["test"]["start_time"]
        and lstm["test"]["end_time"] == dhbv["test"]["end_time"],
        "sim_period": lstm["sim"]["start_time"] == dhbv["sim"]["start_time"]
        and lstm["sim"]["end_time"] == dhbv["sim"]["end_time"],
        "warmup": lstm["model"].get("warmup") == dhbv["model"].get("warmup"),
        "rho": lstm["model"].get("rho") == dhbv["model"].get("rho"),
        "output_unit": lstm["model"].get("output_unit") == dhbv["model"].get("output_unit"),
    }

    lines = [
        "# dMG LSTM/dHBV Training Inspection",
        "",
        f"- External repo: `{_relative(EXTERNAL_REPO)}`",
        "- External commit: `94d3ac0ca7d8b066d6eaa642c0793d52e37c613f`",
        f"- Observation config: `{_relative(OBS_CONFIG)}`",
        f"- dMG bundle target: `{_relative(DMG_BUNDLE)}`",
        "",
        "## Alignment Status",
        "",
    ]
    for key, value in aligned.items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(
        [
            "",
            "The default configs are aligned on train/test/sim dates, warmup, rho, and output unit. They are not identical in model inputs or target name: the LSTM target is `runoff`; dHBV target is `streamflow`. In dMG, both are streamflow-derived targets converted from CAMELS `ft3/s` to `mm/day` for evaluation/export.",
            "",
        ]
    )
    lines.extend(_section_for_config("dmg_lstm", lstm, notebooks["dmg_lstm"], obs))
    lines.extend(_section_for_config("dhbv", dhbv, notebooks["dhbv"], obs))
    lines.extend(
        [
            "## Required Overrides",
            "",
            "- Set `observations.data_path`, `observations.gage_info`, and `observations.subset_path` to `data/external/dmg_camels/1-camels/` paths.",
            "- Use a shared derived subset file for 5-basin smoke and `531sub_id.txt` for full seed111.",
            "- Set seed to `111` for both configs.",
            "- Set output/model/plot/sim directories under `experiments/results/dmg_aligned_benchmark/runs/`.",
            "- Use `cuda`/`gpu_id: 0` for full configs; smoke configs may use `LstmModel` on CPU if CUDA/CuDNN training is not requested.",
            "- Keep `model.output_unit: mm/d` and export flattened predictions as `observed_q_mm_d` and `qsim_mm_d`.",
            "- For LSTM, apply dMG `denorm_fn` to `runoff` predictions before export.",
            "- For dHBV, export `Hbv.streamflow` directly.",
            "",
            "## Benchmark Gate",
            "",
            "Proceed to full seed111 only after the smoke runner proves that both exports have identical basin/date/sample rows and identical observed targets.",
            "",
        ]
    )
    report = args.output_dir / "dmg_training_inspection.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote inspection report: {_relative(report)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    return inspect(args)


if __name__ == "__main__":
    raise SystemExit(main())
