import torch

from neuralhydrology.training import get_loss_obj
from neuralhydrology.utils.config import Config


def main() -> None:
    cfg = Config(
        {
            "loss": "PinballLoss",
            "target_variables": ["streamflow"],
            "predict_last_n": 2,
            "quantiles": [0.05, 0.1, 0.5, 0.9, 0.95],
        }
    )
    loss_obj = get_loss_obj(cfg)

    y_hat = torch.randn(3, 4, 5, requires_grad=True)
    y = torch.randn(3, 4, 1)
    y[0, -1, 0] = torch.nan

    loss, components = loss_obj({"y_hat": y_hat}, {"y": y})
    loss.backward()

    print(f"loss class: {loss_obj.__class__.__name__}")
    print(f"loss finite: {torch.isfinite(loss).item()}")
    print(f"loss: {loss.item():.8f}")
    print(f"component keys: {sorted(components.keys())}")
    print(f"y_hat grad missing: {y_hat.grad is None}")
    print(f"y_hat grad NaN count: {torch.isnan(y_hat.grad).sum().item()}")


if __name__ == "__main__":
    main()
