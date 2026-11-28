from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from torch import Tensor

from . import contract


@dataclass
class Table:
    columns: tuple[str, ...]  # feature columns, in slot order
    target: str
    x: Tensor
    shown: Tensor
    y: Tensor
    centre: pd.Series
    scale: pd.Series

    def slot(self, column: str) -> int:
        return self.columns.index(column)


def moments(reference: pd.DataFrame, columns: list[str]) -> tuple[pd.Series, pd.Series]:
    centre = reference[columns].mean()
    scale = reference[columns].std(ddof=contract.DDOF).fillna(0.0)
    return centre, scale.where(scale > contract.SCALE_FLOOR, 1.0)


def check(frame: pd.DataFrame, columns: list[str], what: str = "table") -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"columns missing from the {what}: {missing}")
    text = [c for c in columns if not (is_numeric_dtype(frame[c]) or is_bool_dtype(frame[c]))]
    if text:
        raise ValueError(f"columns of the {what} that are not numeric: {text}; encode them as numbers first")
    values = frame[columns].to_numpy(dtype=float)
    bad = [c for c, column in zip(columns, values.T) if not np.isfinite(column).all()]
    if bad:
        raise ValueError(f"columns of the {what} with missing or infinite values: {bad}; drop or fill those rows first")


def table(
    frame: pd.DataFrame,
    columns: tuple[str, ...] | list[str],
    *,
    target: str,
    slots: int,
    clip: float,
    decimals: int | None = contract.DECIMALS,
    reference: pd.DataFrame | None = None,
) -> Table:
    columns = tuple(columns)
    if target not in columns:
        raise ValueError(f"target {target!r} must be one of the columns")
    features = tuple(c for c in columns if c != target)
    if len(features) > slots:
        raise ValueError(f"{len(features)} features do not fit {slots} slots; choose fewer columns")
    check(frame, list(columns))
    if reference is not None:
        check(reference, list(columns), "reference")
    centre, scale = moments(frame if reference is None else reference, list(columns))
    standardized = ((frame[list(columns)] - centre) / scale).clip(-clip, clip)
    if decimals is not None:
        standardized = standardized.round(decimals)
    dtype = getattr(torch, contract.DTYPE)
    x = torch.zeros(1, len(frame), slots, dtype=dtype)
    x[0, :, : len(features)] = torch.tensor(standardized[list(features)].to_numpy(), dtype=dtype)
    shown = torch.zeros(1, slots, dtype=torch.bool)
    shown[0, : len(features)] = True
    y = torch.tensor(standardized[target].to_numpy(), dtype=dtype).unsqueeze(0)
    return Table(features, target, x, shown, y, centre, scale)
