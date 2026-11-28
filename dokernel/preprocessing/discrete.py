"""Discrete columns spread into continuous ones.

A column holding nothing but 0s and 1s standardizes into two spikes - nothing
like the continuous tables the model trained on. to_continuous() spreads each
spike into a cloud: every 1 becomes a value above the 0.5 boundary, every 0 a
value below it, and a band of `margin` either side of the boundary stays empty,
so the clouds are linearly separable by construction and a threshold at 0.5
recovers the original bits exactly. Two cloud shapes, picked by Spread.kind:

    sigmoid  noise drawn around ±scale in logit space, pushed through
             1/(1 + e^-z): saturating clouds hugging 0 and 1, the shape a
             smooth gate would produce
    kernel   each bit nudged toward the boundary by |noise|: clouds filling
             [0, 0.5 - margin] and [0.5 + margin, 1]

NaNs stay where they were, every non-binary column is untouched, and a
constant column is left alone - spreading it would invent variation the data
never had. The same seed gives the same frame, so cached results built on a
spread table stay reproducible. Spread(kind="none") leaves the frame as it
came - the off switch a settings file can hold.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Spread:
    kind: str = "sigmoid"
    scale: float = 2.0
    width: float = 0.5
    margin: float = 0.05


def binary_columns(frame: pd.DataFrame) -> list[str]:
    names = []
    for name in frame.columns:
        values = frame[name].dropna()
        if len(values) and values.isin((0.0, 1.0)).all() and values.nunique() == 2:
            names.append(name)
    return names


def spread_bits(bits: np.ndarray, settings: Spread, rng: np.random.Generator) -> np.ndarray:
    values = np.asarray(bits, dtype=float)
    spread = np.full_like(values, np.nan)
    good = ~np.isnan(values)
    signs = 2.0 * values[good] - 1.0  # 1 -> +1, 0 -> -1
    noise = rng.normal(0.0, settings.width, size=signs.shape)
    if settings.kind == "sigmoid":
        # z around ±scale; |z| floored at the margin's logit so the band stays empty
        nearest = np.log((0.5 + settings.margin) / (0.5 - settings.margin))
        z = signs * np.maximum(signs * (signs * settings.scale + noise), nearest)
        spread[good] = 1.0 / (1.0 + np.exp(-z))
    elif settings.kind == "kernel":
        inward = np.clip(np.abs(noise), 0.0, 0.5 - settings.margin)
        spread[good] = values[good] - signs * inward
    else:
        raise ValueError(f"unknown spread kind {settings.kind!r}; use 'sigmoid' or 'kernel'")
    return spread


def to_continuous(frame: pd.DataFrame, columns: list[str] | None = None,
                  settings: Spread = Spread(), seed: int = 0) -> pd.DataFrame:
    if settings.kind == "none":
        return frame.copy()
    rng = np.random.default_rng(seed)
    out = frame.copy()
    for name in binary_columns(frame) if columns is None else columns:
        out[name] = spread_bits(frame[name].to_numpy(dtype=float), settings, rng)
    return out
