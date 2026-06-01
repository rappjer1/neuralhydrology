from typing import Optional

import pennylane as qml
import torch
import torch.nn as nn


class VariationalQuantumLayer(nn.Module):
    """PennyLane-backed variational quantum layer for sequence tensors."""

    def __init__(self,
                 latent_dim: int = 4,
                 n_qubits: int = 4,
                 n_layers: int = 2,
                 backend: str = "default.qubit",
                 shots: Optional[int] = None):
        super(VariationalQuantumLayer, self).__init__()

        if latent_dim != n_qubits:
            raise ValueError(f"latent_dim must equal n_qubits, got latent_dim={latent_dim} and n_qubits={n_qubits}.")

        self.latent_dim = latent_dim
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.backend = backend
        self.shots = shots

        wires = range(self.n_qubits)
        dev = qml.device(self.backend, wires=self.n_qubits, shots=self.shots)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(inputs: torch.Tensor, weights: torch.Tensor):
            qml.AngleEmbedding(inputs, wires=wires, rotation="Y")
            qml.StronglyEntanglingLayers(weights, wires=wires)
            return [qml.expval(qml.PauliZ(wire)) for wire in wires]

        weight_shapes = {"weights": (self.n_layers, self.n_qubits, 3)}
        self.torch_layer = qml.qnn.TorchLayer(circuit, weight_shapes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the quantum layer.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape [batch, sequence, latent_dim].

        Returns
        -------
        torch.Tensor
            Quantum features of shape [batch, sequence, n_qubits].
        """
        if x.ndim != 3:
            raise ValueError(f"Expected input shape [batch, sequence, latent_dim], got {tuple(x.shape)}.")
        if x.shape[-1] != self.latent_dim:
            raise ValueError(f"Expected latent_dim={self.latent_dim}, got last dimension {x.shape[-1]}.")

        batch_size, sequence_length, _ = x.shape
        bounded_x = torch.tanh(x) * torch.pi
        flat_x = bounded_x.reshape(batch_size * sequence_length, self.latent_dim)

        quantum_features = self.torch_layer(flat_x)
        expected_shape = (batch_size * sequence_length, self.n_qubits)
        if tuple(quantum_features.shape) != expected_shape:
            raise RuntimeError(f"Expected quantum layer output shape {expected_shape}, got {tuple(quantum_features.shape)}.")

        quantum_features = quantum_features.reshape(batch_size, sequence_length, self.n_qubits)
        return quantum_features.to(dtype=x.dtype)
