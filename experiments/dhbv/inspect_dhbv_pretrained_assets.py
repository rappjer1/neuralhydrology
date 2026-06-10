"""Inspect local and remote dHBV pretrained asset availability.

This script is intentionally read-only except for writing the inspection report
under experiments/results/dhbv. It does not download assets, train models, or
write rating-curve prediction-cache files.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_REPO = ROOT / "external" / "generic_deltamodel"
DEFAULT_REPORT = ROOT / "experiments" / "results" / "dhbv" / "pretrained_asset_report.md"
TEXT_SUFFIXES = {".md", ".yaml", ".yml", ".ipynb", ".py", ".txt"}
URL_RE = re.compile(r"https?://[^\s\"')\\]+")
CHECKPOINT_PATTERNS = (
    "*.pt",
    "*.pth",
    "*.ckpt",
    "model_epoch*",
    "best_model*",
)
STAT_PATTERNS = (
    "normalization_statistics.json",
    "stats.json",
)
EXPECTED_DHBV = {
    "config": "external/generic_deltamodel/example/conf/config_dhbv.yaml",
    "notebook": "external/generic_deltamodel/example/hydrology/example_dhbv.ipynb",
    "url": "https://mhpi-spatial.s3.us-east-2.amazonaws.com/mhpi-release/models/2-dhbv.zip",
    "checkpoint_candidates": ["hbv_ep50.pt", "hbv_ep100.pt"],
    "normalization_statistics": "normalization_statistics.json",
    "model_handler_name": "Hbv",
    "nn_name": "CudnnLstmModel",
    "cpu_alternative": "LstmModel, but not checkpoint-compatible unless trained with that architecture",
    "test_epoch": 50,
    "target": "streamflow",
    "output_unit": "mm/d",
}
EXPECTED_LSTM = {
    "config": "external/generic_deltamodel/example/conf/config_lstm.yaml",
    "notebook": "external/generic_deltamodel/example/hydrology/example_lstm.ipynb",
    "config_url": "https://mhpi-spatial.s3.us-east-2.amazonaws.com/mhpi-release/models/1-lstm.zip",
    "notebook_url": "https://mhpi-spatial.s3.us-east-2.amazonaws.com/mhpi-release/models/1-lstm_trained.zip",
    "checkpoint": "cudnnlstmmodel_ep300.pt",
    "normalization_statistics": "normalization_statistics.json",
    "nn_name": "CudnnLstmModel",
    "test_epoch": 300,
    "target": "runoff",
    "output_unit": "mm/d",
}


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _repo_commit() -> str:
    if not EXTERNAL_REPO.exists():
        return "missing external repo"
    try:
        result = subprocess.run(
            ["git", "-C", str(EXTERNAL_REPO), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception as exc:  # pragma: no cover - defensive reporting
        return f"unavailable ({exc})"
    return result.stdout.strip()


def _find_files(root: Path, patterns: tuple[str, ...]) -> list[Path]:
    if not root.exists():
        return []
    found: list[Path] = []
    for pattern in patterns:
        found.extend(path for path in root.rglob(pattern) if path.is_file())
    return sorted(set(found), key=lambda path: str(path).lower())


def _discover_urls(root: Path) -> dict[str, list[str]]:
    urls_by_file: dict[str, list[str]] = {}
    if not root.exists():
        return urls_by_file
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        urls = sorted(set(URL_RE.findall(text)))
        urls = [
            url.rstrip(".,`")
            for url in urls
            if "mhpi-release" in url.lower()
            or "s3" in url.lower()
            or "aws" in url.lower()
            or "sharepoint" in url.lower()
        ]
        if urls:
            urls_by_file[_relative(path)] = urls
    return urls_by_file


def _candidate_asset_roots(extra_roots: list[Path]) -> list[Path]:
    roots = [
        ROOT / "data" / "external" / "dmg_pretrained",
        ROOT / "data" / "external" / "dmg_pretrained" / "2-dhbv",
        ROOT / "experiments" / "results" / "dhbv" / "pretrained_assets",
    ]
    roots.extend(extra_roots)
    unique: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        resolved = root.resolve()
        if resolved not in seen:
            unique.append(resolved)
            seen.add(resolved)
    return unique


def _discover_asset_dirs(roots: list[Path]) -> list[dict[str, object]]:
    asset_dirs: dict[Path, dict[str, object]] = {}
    for root in roots:
        if not root.exists():
            continue
        for stats in root.rglob("normalization_statistics.json"):
            ckpts = sorted(stats.parent.glob("hbv_ep*.pt"), key=lambda path: path.name)
            asset_dirs[stats.parent] = {
                "asset_dir": stats.parent,
                "normalization_statistics": stats,
                "checkpoints": ckpts,
                "has_ep50": any(path.name == "hbv_ep50.pt" for path in ckpts),
                "has_ep100": any(path.name == "hbv_ep100.pt" for path in ckpts),
            }
    return sorted(asset_dirs.values(), key=lambda item: str(item["asset_dir"]).lower())


def _format_path_list(paths: list[Path]) -> list[str]:
    return [f"- `{_relative(path)}`" for path in paths] or ["- none found"]


def _build_report(args: argparse.Namespace) -> tuple[str, dict[str, object]]:
    extra_roots = [path.resolve() for path in args.asset_root]
    candidate_roots = _candidate_asset_roots(extra_roots)
    local_checkpoints_external = _find_files(EXTERNAL_REPO, CHECKPOINT_PATTERNS)
    local_stats_external = _find_files(EXTERNAL_REPO, STAT_PATTERNS)
    local_checkpoints_assets: list[Path] = []
    local_stats_assets: list[Path] = []
    for root in candidate_roots:
        local_checkpoints_assets.extend(_find_files(root, CHECKPOINT_PATTERNS))
        local_stats_assets.extend(_find_files(root, STAT_PATTERNS))
    local_checkpoints_assets = sorted(set(local_checkpoints_assets), key=lambda path: str(path).lower())
    local_stats_assets = sorted(set(local_stats_assets), key=lambda path: str(path).lower())
    remote_urls = _discover_urls(EXTERNAL_REPO)
    asset_dirs = _discover_asset_dirs(candidate_roots)
    compatible_asset_dirs = [
        item for item in asset_dirs if item["normalization_statistics"] and item["checkpoints"]
    ]

    lines = [
        "# dHBV Pretrained Asset Report",
        "",
        f"Generated: `{datetime.now(timezone.utc).isoformat(timespec='seconds')}`",
        f"External repo: `{_relative(EXTERNAL_REPO)}`",
        f"External commit: `{_repo_commit()}`",
        "",
        "## dHBV 1.0 Expected Assets",
        "",
        f"- Config: `{EXPECTED_DHBV['config']}`",
        f"- Notebook: `{EXPECTED_DHBV['notebook']}`",
        f"- Remote archive: `{EXPECTED_DHBV['url']}`",
        f"- Required checkpoint: `{EXPECTED_DHBV['checkpoint_candidates'][0]}` for `test.test_epoch=50`",
        f"- Alternate checkpoint mentioned by notebook: `{EXPECTED_DHBV['checkpoint_candidates'][1]}`",
        f"- Required normalization stats: `{EXPECTED_DHBV['normalization_statistics']}`",
        f"- Model handler checkpoint name: `{EXPECTED_DHBV['model_handler_name']}` -> `hbv_ep{{epoch}}.pt`",
        f"- Expected NN architecture: `{EXPECTED_DHBV['nn_name']}`",
        f"- CPU alternative: `{EXPECTED_DHBV['cpu_alternative']}`",
        f"- Target/output: `{EXPECTED_DHBV['target']}` in `{EXPECTED_DHBV['output_unit']}`",
        "",
        "## Local Checkpoint Files Under External Repo",
        "",
        *_format_path_list(local_checkpoints_external),
        "",
        "## Local Normalization/Stats Files Under External Repo",
        "",
        *_format_path_list(local_stats_external),
        "",
        "## Local Candidate Asset Roots",
        "",
    ]
    for root in candidate_roots:
        lines.append(f"- `{_relative(root)}` exists=`{root.exists()}`")
    lines.extend(["", "## Local Checkpoint Files Under Candidate Asset Roots", ""])
    lines.extend(_format_path_list(local_checkpoints_assets))
    lines.extend(["", "## Local Normalization/Stats Files Under Candidate Asset Roots", ""])
    lines.extend(_format_path_list(local_stats_assets))
    lines.extend(["", "## Compatible Local dHBV Asset Directories", ""])
    if compatible_asset_dirs:
        for item in compatible_asset_dirs:
            checkpoints = ", ".join(path.name for path in item["checkpoints"])
            lines.append(
                f"- `{_relative(item['asset_dir'])}`: checkpoints=`{checkpoints}`, "
                f"stats=`{_relative(item['normalization_statistics'])}`"
            )
    else:
        lines.append("- none found")

    lines.extend(["", "## Remote URLs Found", ""])
    if remote_urls:
        for path, urls in sorted(remote_urls.items()):
            lines.append(f"- `{path}`")
            for url in urls:
                lines.append(f"  - `{url}`")
    else:
        lines.append("- none found")

    lines.extend(
        [
            "",
            "## dMG LSTM Path",
            "",
            f"- Config: `{EXPECTED_LSTM['config']}`",
            f"- Notebook: `{EXPECTED_LSTM['notebook']}`",
            f"- Config archive reference: `{EXPECTED_LSTM['config_url']}`",
            f"- Notebook archive reference: `{EXPECTED_LSTM['notebook_url']}`",
            f"- Required checkpoint: `{EXPECTED_LSTM['checkpoint']}`",
            f"- Required normalization stats: `{EXPECTED_LSTM['normalization_statistics']}`",
            f"- Expected NN architecture: `{EXPECTED_LSTM['nn_name']}`",
            f"- Target/output: `{EXPECTED_LSTM['target']}` in `{EXPECTED_LSTM['output_unit']}` after denormalization",
            f"- Uses same dMG CAMELS bundle and `camels_531`/`camels_671` observation configs: `true`",
            "",
            "## Conclusion",
            "",
        ]
    )
    if compatible_asset_dirs:
        lines.append("Pretrained dHBV files are present locally in at least one candidate asset directory.")
        lines.append("Use `run_dhbv_pretrained_smoke.py --asset-dir <that directory>` for the next smoke.")
    else:
        lines.append("Pretrained dHBV files are available remotely but are not present locally in the inspected asset roots.")
        lines.append("Download and extract the dHBV 1.0 archive before pretrained inference can be attempted.")
    lines.append("")

    summary = {
        "external_checkpoints": local_checkpoints_external,
        "external_stats": local_stats_external,
        "asset_checkpoints": local_checkpoints_assets,
        "asset_stats": local_stats_assets,
        "remote_urls": remote_urls,
        "compatible_asset_dirs": compatible_asset_dirs,
    }
    return "\n".join(lines), summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, action="append", default=[], help="Additional local root to inspect for extracted dHBV pretrained assets.")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    report, summary = _build_report(args)
    out_path = args.report.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_text(report, encoding="utf-8")
    os.replace(tmp_path, out_path)

    print(f"wrote pretrained asset report: {_relative(out_path)}")
    print("discovered local checkpoint files:")
    for path in summary["external_checkpoints"] + summary["asset_checkpoints"]:
        print(f"  {_relative(path)}")
    if not summary["external_checkpoints"] and not summary["asset_checkpoints"]:
        print("  none found")
    print("discovered remote dHBV URL:")
    print(f"  {EXPECTED_DHBV['url']}")
    print(f"expected architecture/config: {EXPECTED_DHBV['nn_name']} via {EXPECTED_DHBV['config']}")
    print(f"expected normalization statistics: {EXPECTED_DHBV['normalization_statistics']} in model_dir")
    if summary["compatible_asset_dirs"]:
        print("assets present locally: yes")
        for item in summary["compatible_asset_dirs"]:
            print(f"  {_relative(item['asset_dir'])}")
    else:
        print("assets present locally: no")
        print("missing: hbv_ep50.pt or hbv_ep100.pt plus normalization_statistics.json in a common asset directory")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
