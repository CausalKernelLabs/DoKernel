import math

import torch
from torch import Tensor, nn


class HistogramHead(nn.Module):
    def __init__(self, width: int, bins: int, bound: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.linear = nn.Linear(width, bins)
        self.bins = bins
        self.bound = bound
        self.bin_width = 2.0 * bound / (bins - 1)
        self.register_buffer("centres", -bound + torch.arange(bins) * self.bin_width)

    def forward(self, features: Tensor) -> Tensor:
        return self.linear(self.norm(features))

    def bin_index(self, y: Tensor) -> Tensor:
        position = (y.clamp(-self.bound, self.bound) + self.bound) / self.bin_width
        return position.round().long().clamp(0, self.bins - 1)

    def log_density(self, logits: Tensor, y: Tensor) -> Tensor:
        log_probabilities = torch.log_softmax(logits, dim=-1)
        chosen = log_probabilities.gather(-1, self.bin_index(y).unsqueeze(-1)).squeeze(-1)
        return chosen - math.log(self.bin_width)

    def mean(self, logits: Tensor) -> Tensor:
        return torch.softmax(logits, dim=-1) @ self.centres

    def quantile(self, logits: Tensor, q: float) -> Tensor:
        cumulative = torch.softmax(logits, dim=-1).cumsum(dim=-1)
        index = (cumulative < q).sum(dim=-1).clamp(max=self.bins - 1)
        return self.centres[index]

    def loss(self, logits: Tensor, scored: Tensor, selected: Tensor) -> Tensor:
        weight = selected.to(logits.dtype)
        total = -(self.log_density(logits, scored) * weight).sum()
        return total / weight.sum().clamp_min(1.0)
