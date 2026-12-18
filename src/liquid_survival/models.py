from __future__ import annotations

from typing import Literal

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class OptionalLiquidDependencyError(ImportError):
    pass


def _last_valid(sequence: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    row = torch.arange(sequence.shape[0], device=sequence.device)
    column = lengths.to(sequence.device) - 1
    return sequence[row, column]


def _with_log_timespan(features: torch.Tensor, timespans: torch.Tensor) -> torch.Tensor:
    return torch.cat([features, torch.log1p(timespans).unsqueeze(-1)], dim=-1)


class GRUDeltaTSurvival(nn.Module):
    """Sequence-matched GRU baseline with an explicit log-Δt input channel."""

    def __init__(self, input_dim: int, hidden_dim: int, bins: int, dropout: float = 0.1):
        super().__init__()
        self.encoder = nn.GRU(input_dim + 1, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.hazard_head = nn.Linear(hidden_dim, bins)

    def forward(
        self,
        features: torch.Tensor,
        timespans: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        inputs = _with_log_timespan(features, timespans)
        packed = pack_padded_sequence(
            inputs,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, hidden = self.encoder(packed)
        return self.hazard_head(self.dropout(hidden[-1]))


class MatchedGRUSurvival(GRUDeltaTSurvival):
    """GRU with identical SMART values, missingness mask and known/unknown model ID."""
    accepts_mask = True
    accepts_group = True

    def __init__(self,input_dim,hidden_dim,bins,dropout=.1):
        super().__init__(2*input_dim+4,hidden_dim,bins,dropout)

    def forward(self,features,timespans,lengths,sensor_mask=None,group_ids=None):
        mask=torch.ones_like(features) if sensor_mask is None else sensor_mask
        if group_ids is None:group_ids=torch.full((len(features),),3,device=features.device,dtype=torch.long)
        group=torch.nn.functional.one_hot(group_ids,num_classes=4).to(features.dtype)
        group=group[:,None,:].expand(-1,features.shape[1],-1)
        return super().forward(torch.cat([features,mask,group],dim=-1),timespans,lengths)


