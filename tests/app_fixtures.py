from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from dokernel import DoKernel
from dokernel.app import Session

WEIGHTS = {"heat": 0.8, "load": -0.4, "age": 0.1}


class World(nn.Module):
    any_width = True

    def __init__(self, weights: list[float], max_features: int = 8, bound: float = 10.0, bins: int = 201) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))
        self.weights = torch.tensor(weights, dtype=torch.float32)
        self.max_features = max_features
        self.bound = bound
        self.centres = torch.linspace(-bound, bound, bins)
        self.calls = 0

    def forward(self, x, shown, y, asked, shift=None):
        self.calls += 1
        pushed = x if shift is None else x + shift.unsqueeze(1) * asked.unsqueeze(-1)
        answer = (pushed * self.weights[: x.shape[2]]).sum(dim=-1, keepdim=True)
        return -1e4 * (self.centres - answer) ** 2

    def mean(self, logits):
        return logits.softmax(dim=-1) @ self.centres


def plant(rows: int = 120, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "machine": [f"M-{k:03d}" for k in range(rows)],
        "heat": rng.normal(60, 8, rows).round(1),
        "load": rng.normal(200, 30, rows).round(0),
        "age": rng.uniform(0, 12, rows).round(2),
        "site": np.resize(["north", "south", "east"], rows),
    })
    frame["breakdowns"] = (40 + 0.5 * frame["heat"] - 0.05 * frame["load"] + rng.normal(0, 2, rows)).round(2)
    return frame


def write(folder: Path, frame: pd.DataFrame | None = None, name: str = "plant.csv") -> Path:
    path = Path(folder) / name
    (plant() if frame is None else frame).to_csv(path, index=False)
    return path


def world() -> DoKernel:
    return DoKernel(World(list(WEIGHTS.values())), device="cpu")


def session(folder: Path, model=None, opened: bool = True) -> Session:
    made = Session(model or world(), folder=Path(folder) / "home")
    if opened:
        made.open(write(folder))
    return made
