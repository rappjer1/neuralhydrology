from typing import Dict

import torch
import torch.nn as nn

from neuralhydrology.modelzoo.basemodel import BaseModel
from neuralhydrology.modelzoo.classical_head import ClassicalQuantileHead
from neuralhydrology.modelzoo.inputlayer import InputLayer
from neuralhydrology.utils.config import Config


class ClassicalLSTM(BaseModel):
    """Minimal LSTM model with a classical projection quantile head."""

    module_parts = ['embedding_net', 'lstm', 'head']

    def __init__(self, cfg: Config):
        super(ClassicalLSTM, self).__init__(cfg=cfg)

        target_variables = cfg.target_variables
        n_targets = len(target_variables) if isinstance(target_variables, list) else 1

        self.embedding_net = InputLayer(cfg)

        self.lstm = nn.LSTM(input_size=self.embedding_net.output_size, hidden_size=cfg.hidden_size)

        self.dropout = nn.Dropout(p=cfg.output_dropout)

        self.head = ClassicalQuantileHead(n_in=cfg.hidden_size,
                                          n_targets=n_targets,
                                          quantiles=cfg.quantiles,
                                          latent_dim=cfg.quantum_latent_dim,
                                          n_features=cfg.quantum_n_qubits,
                                          n_layers=cfg.quantum_n_layers,
                                          dropout=0.0,
                                          monotonic_quantiles=cfg.monotonic_quantiles)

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
        """Perform a forward pass on the ClassicalLSTM model."""
        x_d = self.embedding_net(data)
        lstm_output, (h_n, c_n) = self.lstm(input=x_d)

        lstm_output = lstm_output.transpose(0, 1)
        h_n = h_n.transpose(0, 1)
        c_n = c_n.transpose(0, 1)

        pred = {'lstm_output': lstm_output, 'h_n': h_n, 'c_n': c_n}
        pred.update(self.head(self.dropout(self._head_input(lstm_output))))

        return pred
