from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .cell import FEATURE, TARGET_SHOWN

if TYPE_CHECKING:
    from ..settings import ModelSettings

KEPT_ROWS = 16  # rows of every table, evenly spaced, whose causal weights are kept after a pass


class CausalLayer(nn.Module):
    """Columns talk, one head of them the causal head; the push follows that head; rows talk; every cell thinks."""

    def __init__(
        self, width: int, heads: int, feedforward: int, dropout: float, push_width: int, causal_width: int | None = None
    ) -> None:
        super().__init__()
        self.heads = heads
        self.head = width // heads  # the size of one head's query, key and value
        self.norm_columns = nn.LayerNorm(width)
        # Every cell's query, key and value. With causal_width the causal head has a query and a key of its own,
        # of that size, and `project` makes the query and the key of the other heads only; the values are for every head.
        self.keyed = width if causal_width is None else width - self.head  # the query numbers `project` makes, and as many key numbers
        self.project = nn.Linear(width, 2 * self.keyed + width)
        self.causal_query = nn.Linear(width, causal_width) if causal_width else None
        self.causal_key = nn.Linear(width, causal_width) if causal_width else None
        self.merge = nn.Linear(width, width)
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
        # The push stream. No map of it has a bias and GELU(0) = 0, so zero stays zero.
        self.hand_on = nn.Linear(push_width, push_width, bias=False)  # what a cell that holds a push hands to the cells that read it
        self.sender = nn.Linear(width, push_width)  # the sending cell's state shapes what it hands on
        self.receiver = nn.Linear(width, push_width)  # the reading cell's state shapes what arrives
        self.settle = nn.Sequential(
            nn.Linear(push_width, 2 * push_width, bias=False),
            nn.GELU(),
            nn.Linear(2 * push_width, push_width, bias=False),
        )

    def forward(
        self, cells: Tensor, push: Tensor | None, absent: Tensor, keep: Tensor
    ) -> tuple[Tensor, Tensor | None, Tensor]:
        """cells: [B, n, C, width]. push: [B, n, C, push width], or None when the table has no push.
        absent: [B, C] bool, True for slots not shown. keep: the rows whose causal weights are returned.
        Returns the cells, the push stream, and the causal weights of the kept rows, [B, len(keep), C, C]."""
        B, n, C, width = cells.shape
        rows = cells.reshape(B * n, C, width)  # the cells of one row are one sequence
        state = self.norm_columns(rows)
        query, key, value = (
            part.reshape(B * n, C, part.shape[-1] // self.head, self.head).transpose(1, 2)  # [rows, heads, C, head size]
            for part in self.project(state).split([self.keyed, self.keyed, width], dim=-1)
        )
        if self.causal_query is None:  # the causal head is the first head, the same size as the others
            asks, offers, query, key = query[:, 0], key[:, 0], query[:, 1:], key[:, 1:]
        else:  # its own query and key; `project` made those of the other heads only
            asks, offers = self.causal_query(state), self.causal_key(state)
        hidden = absent.unsqueeze(1).expand(B, n, C).reshape(B * n, 1, C)  # cells that may not be read
        scores = asks @ offers.transpose(1, 2) / math.sqrt(asks.shape[-1])
        causal = torch.softmax(scores.masked_fill(hidden, float("-inf")), dim=-1)  # [rows, C, C]: row i, where cell i reads from
        mixed = causal @ value[:, 0]
        if self.heads > 1:  # the other heads, in the fast form: their weights are not needed
            free = F.scaled_dot_product_attention(query, key, value[:, 1:], attn_mask=~hidden.unsqueeze(1))
            mixed = torch.cat([mixed, free.transpose(1, 2).reshape(B * n, C, -1)], dim=-1)
        cells = (rows + self.dropout(self.merge(mixed))).reshape(B, n, C, width)

        if push is not None:  # the push moves along the causal head only, shaped by the two cells' states
            stream = push.reshape(B * n, C, -1)
            arrived = causal.to(stream.dtype) @ (self.hand_on(stream) * torch.tanh(self.sender(state)))
            stream = stream + arrived * torch.tanh(self.receiver(state))
            push = (stream + self.settle(stream)).reshape(B, n, C, -1)

        columns = cells.transpose(1, 2).reshape(B * C, n, width)  # the cells of one column
        normed = self.norm_rows(columns)
        mixed, _ = self.rows(normed, normed, normed, need_weights=False)
        cells = (columns + self.dropout(mixed)).reshape(B, C, n, width).transpose(1, 2)
        cells = cells + self.dropout(self.feedforward(self.norm_feedforward(cells)))
        return cells, push, causal.reshape(B, n, C, C)[:, keep]


class DoKernelCausalArchitecture(nn.Module):
    """The cell architecture with a causal head and a push stream.

    The causal head is the first head of the attention between the cells of a
    row. Its weights form a matrix per row: row i says where cell i reads from.
    A push does not go into the pushed cell. It starts in a second, smaller
    vector per cell, which moves only along the causal head, and what arrives at
    the target cell after the last layer is added to that cell. Thus a push can
    change the answer only by a route through the causal head, one arrow per
    layer, and a table without a push gives the answer of the cells alone.
    """

    any_width = True  # no weight is tied to a slot's position, as in cell.py

    def __init__(self, max_features: int, settings: ModelSettings) -> None:
        super().__init__()
        width = settings.width
        self.max_features = max_features
        self.push_width = max(4, width // 4)
        self.embed_value = nn.Linear(1, width)  # a cell's number, feature or target
        self.embed_shift = nn.Linear(1, self.push_width, bias=False)  # dx of a pushed cell, into the push stream; 0 adds nothing
        self.kind = nn.Embedding(3, width)  # FEATURE, TARGET_SHOWN, TARGET_ASKED
        self.period = nn.Embedding(2, width)  # before / after, for two-period tables
        feedforward = settings.feedforward or 2 * width
        self.layers = nn.ModuleList(
            CausalLayer(width, settings.heads, feedforward, settings.dropout, self.push_width, settings.causal_width)
            for _ in range(settings.layers)
        )
        self.deliver = nn.Linear(self.push_width, width, bias=False)  # the push that arrived at the target, into the target cell
        self.attention: list[Tensor] = []  # the causal head's weights of the last pass: per layer [B, kept rows, C, C]

    def tokens(self, x: Tensor, shown: Tensor, y: Tensor, asked: Tensor, period: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """The grid of cells [B, n, slots + 1, width], without the push, and the mask of slots that are not shown."""
        B, n, _ = x.shape
        shown_cells = shown.unsqueeze(1).expand(-1, n, -1).to(x.dtype)  # [B, n, F], 1 where readable
        features = self.embed_value((x * shown_cells).unsqueeze(-1)) + self.kind.weight[FEATURE]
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
        """The grid of cells after the last layer, [B, n, slots + 1, width]; the target cell holds the push that arrived."""
        cells, absent = self.tokens(x, shown, y, asked, period)
        B, n, C, _ = cells.shape
        push = None
        if shift is not None and bool((shift != 0).any()):
            dx = shift.unsqueeze(1) * asked.unsqueeze(-1).to(cells.dtype) * shown.unsqueeze(1).to(cells.dtype)  # asked rows only
            start = self.embed_shift(dx.to(cells.dtype).unsqueeze(-1))  # [B, n, F, push width]
            push = torch.cat([start, start.new_zeros(B, n, 1, self.push_width)], dim=2)  # the target cell starts empty
        keep = torch.linspace(0, n - 1, min(n, KEPT_ROWS), device=cells.device).round().long()
        self.attention = []
        for layer in self.layers:
            cells, push, kept = layer(cells, push, absent, keep)
            self.attention.append(kept)
        if push is None:
            return cells
        target = cells[:, :, -1] + self.deliver(push[:, :, -1]).to(cells.dtype)
        return torch.cat([cells[:, :, :-1], target.unsqueeze(2)], dim=2)
