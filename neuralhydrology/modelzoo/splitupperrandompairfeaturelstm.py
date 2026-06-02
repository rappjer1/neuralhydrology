from typing import Dict

import torch
import torch.nn as nn

from neuralhydrology.modelzoo.basemodel import BaseModel
from neuralhydrology.modelzoo.inputlayer import InputLayer
from neuralhydrology.modelzoo.split_upper_tail_head import SplitUpperTailQuantileHead
from neuralhydrology.utils.config import Config


class SplitUpperRandomPairFeatureLSTM(BaseModel):
    """LSTM with a split upper-tail head and frozen pairwise random features for q90/q95 increments."""

    module_parts = ['embedding_net', 'lstm', 'head']

    def __init__(self, cfg: Config):
        super(SplitUpperRandomPairFeatureLSTM, self).__init__(cfg=cfg)

        target_variables = cfg.target_variables
        n_targets = len(target_variables) if isinstance(target_variables, list) else 1

        self.embedding_net = InputLayer(cfg)
        self.lstm = nn.LSTM(input_size=self.embedding_net.output_size, hidden_size=cfg.hidden_size)
        self.dropout = nn.Dropout(p=cfg.output_dropout)
        self.head = SplitUpperTailQuantileHead(n_in=cfg.hidden_size,
                                               n_targets=n_targets,
                                               quantiles=cfg.quantiles,
                                               feature_type="random_pair",
                                               latent_dim=cfg.random_pair_feature_latent_dim,
                                               n_features=cfg.random_pair_feature_n_features,
                                               random_seed=cfg.random_pair_feature_seed,
                                               dropout=0.0)
        self._reset_parameters()

    def _reset_parameters(self):
        if self.cfg.initial_forget_bias is not None:
            self.lstm.bias_hh_l0.data[self.cfg.hidden_size:2 * self.cfg.hidden_size] = self.cfg.initial_forget_bias

    def forward(self, data: dict[str, torch.Tensor | dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        x_d = self.embedding_net(data)
        lstm_output, (h_n, c_n) = self.lstm(input=x_d)
        lstm_output = lstm_output.transpose(0, 1)
        h_n = h_n.transpose(0, 1)
        c_n = c_n.transpose(0, 1)

        pred = {'lstm_output': lstm_output, 'h_n': h_n, 'c_n': c_n}
        pred.update(self.head(self.dropout(lstm_output)))
        return pred
