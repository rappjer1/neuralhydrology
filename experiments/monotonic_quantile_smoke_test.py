import torch

from neuralhydrology.modelzoo.classical_head import ClassicalQuantileHead
from neuralhydrology.modelzoo.quantum_head import QuantumQuantileHead


def _crossing_rate(y_hat: torch.Tensor, n_targets: int, n_quantiles: int) -> float:
    y_hat = y_hat.reshape(*y_hat.shape[:-1], n_targets, n_quantiles)
    violations = y_hat[..., :-1] > y_hat[..., 1:]
    return violations.float().mean().item()


def _run_head(name: str, head_cls) -> None:
    torch.manual_seed(42)
    hidden = torch.randn(3, 7, 16)
    quantiles = [0.05, 0.1, 0.5, 0.9, 0.95]

    raw_head = head_cls(n_in=16,
                        n_targets=1,
                        quantiles=quantiles,
                        latent_dim=4,
                        monotonic_quantiles=False)
    monotonic_head = head_cls(n_in=16,
                              n_targets=1,
                              quantiles=quantiles,
                              latent_dim=4,
                              monotonic_quantiles=True)

    raw_y_hat = raw_head(hidden)["y_hat"]
    monotonic_y_hat = monotonic_head(hidden)["y_hat"]
    raw_crossing_rate = _crossing_rate(raw_y_hat, n_targets=1, n_quantiles=len(quantiles))
    monotonic_crossing_rate = _crossing_rate(monotonic_y_hat, n_targets=1, n_quantiles=len(quantiles))

    print(f"{name} raw y_hat shape: {raw_y_hat.shape}")
    print(f"{name} monotonic y_hat shape: {monotonic_y_hat.shape}")
    print(f"{name} raw crossing violation rate: {raw_crossing_rate:.6f}")
    print(f"{name} monotonic crossing violation rate: {monotonic_crossing_rate:.6f}")
    if monotonic_crossing_rate != 0.0:
        raise RuntimeError(f"{name} monotonic crossing violation rate must be 0.")


def main() -> None:
    _run_head("QuantumQuantileHead", QuantumQuantileHead)
    _run_head("ClassicalQuantileHead", ClassicalQuantileHead)


if __name__ == "__main__":
    main()
