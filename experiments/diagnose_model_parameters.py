import argparse
from pathlib import Path

import torch

from neuralhydrology.modelzoo import get_model
from neuralhydrology.utils.config import Config


def _latest_checkpoint(run_dir: Path) -> Path:
    checkpoints = sorted(run_dir.glob("model_epoch*.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"No model_epoch*.pt checkpoint found in {run_dir}")
    return checkpoints[-1]


def _count_trainable_parameters(module: torch.nn.Module) -> int:
    return sum(param.numel() for param in module.parameters() if param.requires_grad)


def _count_frozen_parameters(module: torch.nn.Module) -> int:
    return sum(param.numel() for param in module.parameters() if not param.requires_grad)


def _count_total_parameters(module: torch.nn.Module) -> int:
    return sum(param.numel() for param in module.parameters())


def _group_counts(model: torch.nn.Module) -> dict[str, int]:
    counts = {
        "total": _count_total_parameters(model),
        "total.trainable": _count_trainable_parameters(model),
        "total.frozen": _count_frozen_parameters(model),
    }
    for name in ["embedding_net", "lstm", "head"]:
        module = getattr(model, name, None)
        if module is not None:
            counts[name] = _count_total_parameters(module)
            counts[f"{name}.trainable"] = _count_trainable_parameters(module)
            counts[f"{name}.frozen"] = _count_frozen_parameters(module)

    head = getattr(model, "head", None)
    if head is not None:
        quantum_layer = getattr(head, "quantum_layer", None)
        classical_layer = getattr(head, "classical_layer", None)
        random_feature_layer = getattr(head, "random_feature_layer", None)
        projection = getattr(head, "projection", None)
        output_layer = getattr(head, "output_layer", None)
        if projection is not None:
            counts["head.projection"] = _count_total_parameters(projection)
            counts["head.projection.trainable"] = _count_trainable_parameters(projection)
            counts["head.projection.frozen"] = _count_frozen_parameters(projection)
        if quantum_layer is not None:
            counts["head.quantum_layer"] = _count_total_parameters(quantum_layer)
            counts["head.quantum_layer.trainable"] = _count_trainable_parameters(quantum_layer)
            counts["head.quantum_layer.frozen"] = _count_frozen_parameters(quantum_layer)
        if classical_layer is not None:
            counts["head.classical_layer"] = _count_total_parameters(classical_layer)
            counts["head.classical_layer.trainable"] = _count_trainable_parameters(classical_layer)
            counts["head.classical_layer.frozen"] = _count_frozen_parameters(classical_layer)
        if random_feature_layer is not None:
            counts["head.random_feature_layer"] = _count_total_parameters(random_feature_layer)
            counts["head.random_feature_layer.trainable"] = _count_trainable_parameters(random_feature_layer)
            counts["head.random_feature_layer.frozen"] = _count_frozen_parameters(random_feature_layer)
        if output_layer is not None:
            counts["head.output_layer"] = _count_total_parameters(output_layer)
            counts["head.output_layer.trainable"] = _count_trainable_parameters(output_layer)
            counts["head.output_layer.frozen"] = _count_frozen_parameters(output_layer)

    return counts


def _report(run_dir: Path) -> None:
    cfg = Config(run_dir / "config.yml")
    cfg_dict = cfg.as_dict()
    model = get_model(cfg)
    checkpoint_path = _latest_checkpoint(run_dir)
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))

    print(f"run directory: {run_dir}")
    print(f"checkpoint: {checkpoint_path.name}")
    print(f"model name: {cfg.model}")
    print(f"seed: {cfg_dict.get('seed')}")
    print(f"hidden_size: {cfg.hidden_size}")
    print(f"epochs: {cfg.epochs}")
    print(f"batch_size: {cfg.batch_size}")
    print(f"learning_rate: {cfg.learning_rate}")
    print(f"seq_length: {cfg.seq_length}")
    print(f"predict_last_n: {cfg.predict_last_n}")
    print(f"quantiles: {cfg.quantiles}")
    print(f"monotonic_quantiles: {cfg.monotonic_quantiles}")
    print(f"freeze_quantum_layer: {cfg.freeze_quantum_layer}")
    for name, count in _group_counts(model).items():
        print(f"parameters {name}: {count}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dirs", nargs="+", type=Path)
    args = parser.parse_args()

    for run_dir in args.run_dirs:
        _report(run_dir)


if __name__ == "__main__":
    main()
