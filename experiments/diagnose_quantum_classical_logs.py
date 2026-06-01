import argparse
import math
import re
from pathlib import Path


def _latest_run(pattern: str) -> Path:
    runs = sorted(Path("experiments/runs").glob(pattern))
    if not runs:
        raise FileNotFoundError(f"No run directories match experiments/runs/{pattern}")
    return runs[-1]


def _extract_last_value(pattern: str, text: str) -> str:
    matches = re.findall(pattern, text, flags=re.MULTILINE)
    return matches[-1] if matches else "missing"


def _parse_losses(text: str) -> list[tuple[int, float]]:
    losses = []
    pattern = re.compile(r"Epoch (\d+) average loss: .*?avg_total_loss: ([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)")
    for epoch, loss in pattern.findall(text):
        losses.append((int(epoch), float(loss)))
    return losses


def _report(run_dir: Path) -> None:
    log_path = run_dir / "output.log"
    text = log_path.read_text(encoding="utf-8")
    losses = _parse_losses(text)
    finite = all(math.isfinite(loss) for _, loss in losses)
    config_line_prefix = r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}: "

    print(f"run directory: {run_dir}")
    print(f"model name: {_extract_last_value(config_line_prefix + r'model: (.+)$', text)}")
    print(f"selected device: {_extract_last_value(r'^.* ### Device (.+?) will be used for training$', text)}")
    print(f"quantiles: {_extract_last_value(config_line_prefix + r'quantiles: (.+)$', text)}")
    print(f"monotonic_quantiles: {_extract_last_value(config_line_prefix + r'monotonic_quantiles: (.+)$', text)}")
    print(f"loss type: {_extract_last_value(config_line_prefix + r'loss: (.+)$', text)}")
    print(f"losses finite: {finite}")
    for epoch, loss in losses:
        print(f"epoch {epoch} avg_total_loss: {loss:.5f}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quantum-run-dir", type=Path)
    parser.add_argument("--classical-run-dir", type=Path)
    args = parser.parse_args()

    quantum_run_dir = args.quantum_run_dir or _latest_run("quantumlstm_camels_50_diagnostic_*")
    classical_run_dir = args.classical_run_dir or _latest_run("classicallstm_camels_50_diagnostic_*")

    _report(quantum_run_dir)
    _report(classical_run_dir)


if __name__ == "__main__":
    main()
