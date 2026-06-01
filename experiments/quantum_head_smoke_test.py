import torch
import torch.nn as nn

from neuralhydrology.modelzoo.quantum_head import QuantumQuantileHead


def main() -> None:
    torch.manual_seed(42)

    batch_size = 3
    sequence_length = 7
    hidden_size = 64
    n_targets = 1
    quantiles = [0.05, 0.1, 0.5, 0.9, 0.95]

    model = QuantumQuantileHead(n_in=hidden_size, n_targets=n_targets, quantiles=quantiles)
    hidden = torch.randn(batch_size, sequence_length, hidden_size)

    output = model(hidden)
    target = torch.randn_like(output["y_hat"])
    loss = nn.functional.mse_loss(output["y_hat"], target)
    loss.backward()

    missing_gradient_params = 0
    nan_gradient_params = 0
    for param in model.parameters():
        if not param.requires_grad:
            continue
        if param.grad is None:
            missing_gradient_params += 1
        elif torch.isnan(param.grad).any():
            nan_gradient_params += 1

    print(f"y_hat shape: {output['y_hat'].shape}")
    print(f"quantum_features shape: {output['quantum_features'].shape}")
    print(f"loss: {loss.item():.8f}")
    print(f"missing-gradient param count: {missing_gradient_params}")
    print(f"NaN-gradient param count: {nan_gradient_params}")


if __name__ == "__main__":
    main()
