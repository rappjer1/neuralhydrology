from typing import Dict

import torch
import torch.nn as nn

from neuralhydrology.modelzoo.basemodel import BaseModel
from neuralhydrology.modelzoo.inputlayer import InputLayer
from neuralhydrology.modelzoo.quantum_head import QuantumQuantileHead
from neuralhydrology.utils.config import Config


class QuantumLSTM(BaseModel):
    """Minimal LSTM model with a variational quantum quantile head.

    This model follows the standard ``CudaLSTM`` structure but replaces the regular model head with
    ``QuantumQuantileHead``. The recurrent hidden state is preserved and concatenated with quantum features inside the
    head.

    Parameters
    ----------
    cfg : Config
        The run configuration.
    """

    module_parts = ['embedding_net', 'lstm', 'head']

    def __init__(self, cfg: Config):
        super(QuantumLSTM, self).__init__(cfg=cfg)

        if cfg.quantum_backend != "default.qubit":
            raise ValueError("QuantumLSTM currently supports only the analytic PennyLane 'default.qubit' backend.")
        if cfg.quantum_shots is not None:
            raise ValueError("QuantumLSTM currently supports analytic execution only; quantum_shots must be None.")

        target_variables = cfg.target_variables
        n_targets = len(target_variables) if isinstance(target_variables, list) else 1

        self.embedding_net = InputLayer(cfg)

        self.lstm = nn.LSTM(input_size=self.embedding_net.output_size, hidden_size=cfg.hidden_size)

        self.dropout = nn.Dropout(p=cfg.output_dropout)

        self.head = QuantumQuantileHead(n_in=cfg.hidden_size,
                                        n_targets=n_targets,
                                        quantiles=cfg.quantiles,
                                        latent_dim=cfg.quantum_latent_dim,
                                        n_qubits=cfg.quantum_n_qubits,
                                        n_quantum_layers=cfg.quantum_n_layers,
                                        backend=cfg.quantum_backend,
                                        shots=cfg.quantum_shots,
                                        dropout=0.0,
                                        monotonic_quantiles=cfg.monotonic_quantiles,
                                        freeze_quantum_layer=cfg.freeze_quantum_layer)

        self._reset_parameters()

    def _reset_parameters(self):
        """Special initialization of certain model weights."""
        if self.cfg.initial_forget_bias is not None:
            self.lstm.bias_hh_l0.data[self.cfg.hidden_size:2 * self.cfg.hidden_size] = self.cfg.initial_forget_bias

    def _head_input(self, lstm_output: torch.Tensor) -> torch.Tensor:
        if not self.cfg.head_predict_last_n_only:
            return lstm_output
        predict_last_n = self.cfg.predict_last_n
        if not isinstance(predict_last_n, int):
            if len(predict_last_n) != 1:
                raise ValueError("head_predict_last_n_only currently supports only single-frequency predict_last_n.")
            predict_last_n = list(predict_last_n.values())[0]
        return lstm_output[:, -predict_last_n:, :]

    def forward(self, data: dict[str, torch.Tensor | dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """Perform a forward pass on the QuantumLSTM model.

        Parameters
        ----------
        data : dict[str, torch.Tensor | dict[str, torch.Tensor]]
            Dictionary, containing input features as key-value pairs.

        Returns
        -------
        Dict[str, torch.Tensor]
            Model outputs and intermediate states as a dictionary.
                - ``y_hat``: predictions of shape [batch size, sequence length, n_targets * n_quantiles].
                - ``quantum_features``: quantum features of shape [batch size, sequence length, n_qubits].
                - ``h_n``: hidden state at the last time step of shape [batch size, 1, hidden size].
                - ``c_n``: cell state at the last time step of shape [batch size, 1, hidden size].
        """
        x_d = self.embedding_net(data)
        lstm_output, (h_n, c_n) = self.lstm(input=x_d)

        lstm_output = lstm_output.transpose(0, 1)
        h_n = h_n.transpose(0, 1)
        c_n = c_n.transpose(0, 1)

        pred = {'lstm_output': lstm_output, 'h_n': h_n, 'c_n': c_n}
        pred.update(self.head(self.dropout(self._head_input(lstm_output))))

        return pred
