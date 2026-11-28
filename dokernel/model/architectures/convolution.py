from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from ..settings import ModelSettings

FEATURE, TARGET_SHOWN, TARGET_ASKED = 0, 1, 2  # kinds of cell


class ConvolutionLayer(nn.Module):
    def __init__(
        self,
        width: int,
        heads: int,
        feedforward: int,
        dropout: float,
        kernel: int,
        columns: int,
    ) -> None:
        super().__init__()
        self.norm_grid = nn.LayerNorm(width)
        self.grid = nn.Conv2d(width, width, kernel, padding=kernel // 2, groups=width)
        self.norm_columns = nn.LayerNorm(width)
        self.columns = nn.Linear(columns, columns)  # every slot reads every slot of its row
        self.norm_rows = nn.LayerNorm(width)
        self.rows = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.norm_feedforward = nn.LayerNorm(width)
        self.feedforward = nn.Sequential(
            nn.Linear(width, feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward, width),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, cells: Tensor, absent: Tensor) -> Tensor:
        B, n, C, width = cells.shape
        keep = (~absent).to(cells.dtype)[:, None, :, None]  # [B, 1, C, 1]
        grid = (self.norm_grid(cells) * keep).permute(0, 3, 1, 2)  # [B, width, n, C]
        mixed = self.grid(grid).permute(0, 2, 3, 1) * keep
        cells = cells + self.dropout(mixed)
        across = (self.norm_columns(cells) * keep).transpose(2, 3)  # [B, n, width, C]
        mixed = self.columns(across).transpose(2, 3) * keep
        cells = cells + self.dropout(mixed)
        columns = cells.transpose(1, 2).reshape(B * C, n, width)  # the cells of one column
        normed = self.norm_rows(columns)
        mixed, _ = self.rows(normed, normed, normed, need_weights=False)
        cells = (columns + self.dropout(mixed)).reshape(B, C, n, width).transpose(1, 2)
        return cells + self.dropout(self.feedforward(self.norm_feedforward(cells)))


class DoKernelConvolutionArchitecture(nn.Module):
    any_width = False

    def __init__(self, max_features: int, settings: ModelSettings) -> None:
        super().__init__()
        width = settings.width
        self.max_features = max_features
        self.embed_value = nn.Linear(1, width)  # a cell's number, feature or target
        self.embed_shift = nn.Linear(1, width, bias=False)  # dx of an intervened cell; 0 adds nothing
        self.kind = nn.Embedding(3, width)  # FEATURE, TARGET_SHOWN, TARGET_ASKED
        self.period = nn.Embedding(2, width)  # before / after, for two-period tables
        feedforward = settings.feedforward or 2 * width
        self.layers = nn.ModuleList(
            ConvolutionLayer(
                width,
                settings.heads,
                feedforward,
                settings.dropout,
                settings.kernel,
                max_features + 1,
            )
            for _ in range(settings.layers)
        )

    def tokens(
        self,
        x: Tensor,
        shown: Tensor,
        y: Tensor,
        asked: Tensor,
        shift: Tensor | None = None,
        period: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        B, n, _ = x.shape
        shown_cells = shown.unsqueeze(1).expand(-1, n, -1).to(x.dtype)  # [B, n, F], 1 where readable
        features = self.embed_value((x * shown_cells).unsqueeze(-1)) + self.kind.weight[FEATURE]

        if shift is not None:
            push = shift.unsqueeze(1) * asked.unsqueeze(-1).to(x.dtype) * shown_cells  # asked rows only
            features = features + self.embed_shift(push.unsqueeze(-1))
        evidence = (~asked).unsqueeze(-1).to(x.dtype)  # 1 where the target is given
        target = self.embed_value(y.unsqueeze(-1)) * evidence + self.kind(asked.long() + TARGET_SHOWN)
        cells = torch.cat([features, target.unsqueeze(2)], dim=2)
        if period is not None:  # every cell of a row knows which period the row is from
            cells = cells + self.period(period.long()).unsqueeze(2)
        target_slot = torch.zeros(B, 1, dtype=torch.bool, device=shown.device)  # always there
        return cells, torch.cat([~shown, target_slot], dim=1)

    def forward(
        self,
        x: Tensor,
        shown: Tensor,
        y: Tensor,
        asked: Tensor,
        shift: Tensor | None = None,
        period: Tensor | None = None,
    ) -> Tensor:
        cells, absent = self.tokens(x, shown, y, asked, shift, period)
        for layer in self.layers:
            cells = layer(cells, absent)
        return cells
