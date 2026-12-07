from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from typing import Any

from .architectures import Architecture

CLIP_Z = 6.0


@dataclass(frozen=True)
class ModelSettings:
    architecture: Architecture = Architecture.CELL
    width: int = 128
    layers: int = 4
    heads: int = 4
    feedforward: int | None = None  # default: 2 * width
    bins: int = 200
    bound: float = CLIP_Z
    dropout: float = 0.0
    kernel: int = 3  # convolution architecture: its window over the grid, odd
    causal_width: int | None = None  # causal architecture: the size of the causal head's own query and key; default: a head's share, width / heads

    def __post_init__(self) -> None:
        # A settings file names the architecture as text; an unknown name is a ValueError.
        object.__setattr__(self, "architecture", Architecture(self.architecture))
        if min(self.width, self.layers, self.heads) < 1:
            raise ValueError("width, layers and heads must be positive")
        if self.bins < 2:
            raise ValueError("bins must be at least 2: the centres run from -bound to bound")
        if self.width % self.heads:
            raise ValueError("width must be a multiple of heads")
        if self.feedforward is not None and self.feedforward < 1:
            raise ValueError("feedforward must be positive")
        if not self.bound > 0:
            raise ValueError("bound must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must lie in [0, 1)")
        if self.kernel < 1 or self.kernel % 2 == 0:
            raise ValueError("kernel must be a positive odd integer")
        if self.causal_width is not None:
            if self.causal_width < 1:
                raise ValueError("causal_width must be positive")
            if self.architecture != Architecture.CAUSAL:  # the setting would do nothing and say nothing
                raise ValueError(f'causal_width is for the "causal" architecture, not "{self.architecture}"')

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> ModelSettings:
        known = {field.name for field in fields(cls)}
        unknown = sorted(set(mapping) - known)
        if unknown:
            raise TypeError(f"unknown model settings: {', '.join(unknown)}")
        return cls(**dict(mapping))

    def to_mapping(self) -> dict[str, Any]:
        values = asdict(self)
        values["architecture"] = self.architecture.value
        if self.causal_width is None:  # written only when set, so the settings of every other model read as they did before it existed
            del values["causal_width"]
        return values
