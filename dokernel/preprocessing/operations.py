from __future__ import annotations

import enum
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, fields, is_dataclass
from statistics import NormalDist
from typing import ClassVar

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from .discrete import Spread, binary_columns, to_continuous


class TransformType(enum.Flag):
    ROW = enum.auto()
    COLUMN = enum.auto()


OPERATIONS: dict[str, type[TableTransformOperation]] = {}


@dataclass
class Applied:
    frame: pd.DataFrame
    note: str = ""


def numeric(column: pd.Series) -> bool:
    return bool(is_numeric_dtype(column) or is_bool_dtype(column))


@dataclass(frozen=True, kw_only=True)
class TableTransformOperation(ABC):
    type: ClassVar[TransformType]
    columns: tuple[str, ...] | None = None
    reason: str = ""

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        kind = getattr(cls, "type", None)
        if not isinstance(kind, TransformType) or not kind:
            raise TypeError(f"{cls.__name__} must set type to TransformType.ROW, TransformType.COLUMN or both")
        OPERATIONS[cls.__name__] = cls

    def __post_init__(self):
        if self.columns is not None:
            object.__setattr__(self, "columns", (self.columns,) if isinstance(self.columns, str) else tuple(self.columns))

    @property
    def name(self) -> str:
        return self.__class__.__name__

    @abstractmethod
    def apply(self, frame: pd.DataFrame, seed: int = 0) -> Applied:
        ...

    def to_mapping(self) -> dict:
        plain: dict = {"operation": self.name}
        for item in fields(self):
            value = getattr(self, item.name)
            plain[item.name] = asdict(value) if is_dataclass(value) else list(value) if isinstance(value, tuple) else value
        return plain

    @classmethod
    def from_mapping(cls, mapping: dict) -> TableTransformOperation:
        given = dict(mapping)
        name = given.pop("operation", None)
        if name not in OPERATIONS:
            raise ValueError(f"unknown operation {name!r}; the operations are {sorted(OPERATIONS)}")
        return OPERATIONS[name](**given)

    def _require_columns(self, frame: pd.DataFrame, columns: list[str] | tuple[str, ...]) -> None:
        missing = [c for c in columns if c not in frame.columns]
        if missing:
            raise ValueError(f"{self.name}: columns missing from the table: {missing}")

    def _select_columns(self, frame: pd.DataFrame) -> list[str]:
        if self.columns is None:
            return list(frame.columns)
        self._require_columns(frame, self.columns)
        return list(self.columns)

    def _require_numbers(self, frame: pd.DataFrame, columns: list[str], complete: bool = False) -> None:
        text = [c for c in columns if not numeric(frame[c])]
        if text:
            raise ValueError(f"{self.name} needs columns of numbers; these are not: {text}; use NonNumericRemoval first")
        bad = [c for c in columns if not np.isfinite(frame[c].to_numpy(dtype=float)).all()] if complete else []
        if bad:
            raise ValueError(f"{self.name} needs complete columns; these have missing or infinite values: {bad}; use MissingValueRemoval first")


@dataclass(frozen=True, kw_only=True)
class MissingValueRemoval(TableTransformOperation):
    type = TransformType.ROW

    def apply(self, frame: pd.DataFrame, seed: int = 0) -> Applied:
        values = frame[self._select_columns(frame)]
        numbers = values[[c for c in values.columns if numeric(values[c])]]
        bad = (values.isna().any(axis=1) | np.isinf(numbers.to_numpy(dtype=float, na_value=np.nan)).any(axis=1)).to_numpy()
        if not bad.any():
            return Applied(frame)
        return Applied(frame.loc[~bad], f"removed {int(bad.sum())} of {len(frame)} rows with a missing or infinite value")


@dataclass(frozen=True, kw_only=True)
class GroupMean(TableTransformOperation):
    type = TransformType.ROW
    by: str
    size: int = 50

    def __post_init__(self):
        super().__post_init__()
        if self.columns is not None:
            raise ValueError("GroupMean replaces whole rows; it takes no columns")
        if self.size < 1:
            raise ValueError(f"size is {self.size}; a set has 1 row or more")

    def apply(self, frame: pd.DataFrame, seed: int = 0) -> Applied:
        self._require_columns(frame, [self.by])
        self._require_numbers(frame, list(frame.columns))

        shuffled = frame.sample(frac=1.0, random_state=seed)
        batch_ids = shuffled.groupby(self.by).cumcount() // self.size
        group_values = shuffled[self.by].to_numpy()
        batches = shuffled.groupby([group_values, batch_ids.to_numpy()])

        full_batches = batches.size().eq(self.size)
        means = batches.mean().loc[full_batches].copy()

        if means.empty:
            raise ValueError(
                f"no value of {self.by!r} has {self.size} rows; "
                "GroupMean needs a column with few values"
            )

        means[self.by] = means.index.get_level_values(0)

        unused_rows = len(frame) - len(means) * self.size
        note = (
            f"replaced {len(frame)} rows with {len(means)} means of {self.size} rows "
            f"that have the same {self.by!r}; {unused_rows} rows filled no set"
        )
        return Applied(means.reset_index(drop=True), note)


@dataclass(frozen=True, kw_only=True)
class NearestNeighbourMatch(TableTransformOperation):
    type = TransformType.ROW

    by: str

    def apply(self, frame: pd.DataFrame, seed: int = 0) -> Applied:
        self._require_columns(frame, [self.by])
        compared = [c for c in self._select_columns(frame) if c != self.by]
        self._require_numbers(frame, compared, complete=True)
        counts = frame[self.by].value_counts()
        if len(counts) != 2:
            raise ValueError(f"{self.by!r} has {len(counts)} values; {self.name} needs 2")
        few, many = sorted(sorted(counts.index, reverse=True), key=lambda value: counts[value])
        ranks = frame[compared].rank(pct=True)
        spread = ranks.std()
        ranks = (ranks / spread).loc[:, (spread > 0).to_numpy()].to_numpy()
        if not ranks.shape[1]:
            raise ValueError(f"{self.name} has no column to compare the rows on: {compared} do not vary")
        whole = np.flatnonzero((frame[self.by] == few).to_numpy())
        rest = np.random.default_rng(seed).permutation(np.flatnonzero((frame[self.by] == many).to_numpy()))
        others = ranks[rest]
        nearest = {int(rest[((others - ranks[row]) ** 2).sum(axis=1).argmin()]) for row in whole}
        note = (f"kept {len(whole)} rows where {self.by!r} is {few} and the {len(nearest)} most alike rows where it is {many}, "
                f"of {len(frame)} rows")
        return Applied(frame.iloc[np.sort([*whole, *nearest])], note)


@dataclass(frozen=True, kw_only=True)
class NonNumericRemoval(TableTransformOperation):
    type = TransformType.COLUMN

    def apply(self, frame: pd.DataFrame, seed: int = 0) -> Applied:
        text = [c for c in self._select_columns(frame) if not numeric(frame[c])]
        if not text:
            return Applied(frame)
        return Applied(frame.drop(columns=text), f"removed {len(text)} columns that are not numbers: {text}")


@dataclass(frozen=True, kw_only=True)
class SizeLimit(TableTransformOperation):
    type = TransformType.COLUMN

    max_columns: int

    def apply(self, frame: pd.DataFrame, seed: int = 0) -> Applied:
        removable = self._select_columns(frame)
        excess = len(frame.columns) - self.max_columns
        if excess <= 0:
            return Applied(frame)
        if excess > len(removable):
            raise ValueError(f"the table has {len(frame.columns)} columns and {self.name} can remove {len(removable)}; it cannot get to {self.max_columns}")
        over = removable[len(removable) - excess:]
        return Applied(frame.drop(columns=over), f"removed {len(over)} columns to keep {self.max_columns}: {over}")


@dataclass(frozen=True, kw_only=True)
class NearConstantRemoval(TableTransformOperation):
    type = TransformType.COLUMN

    share: float = 0.95

    def __post_init__(self):
        super().__post_init__()
        if not 0.0 < self.share <= 1.0:
            raise ValueError(f"share is {self.share}; it is above 0 and at most 1")

    def apply(self, frame: pd.DataFrame, seed: int = 0) -> Applied:
        columns = self._select_columns(frame)
        top = {c: frame[c].value_counts(normalize=True, dropna=False).iloc[0] for c in columns} if len(frame) else {}
        near = [c for c in top if top[c] >= self.share]
        if not near:
            return Applied(frame)
        found = ", ".join(f"{c} ({top[c]:.0%})" for c in near)
        return Applied(frame.drop(columns=near), f"removed {len(near)} columns where one value fills {self.share:.0%} of the rows or more: {found}")


@dataclass(frozen=True, kw_only=True)
class UnitRank(TableTransformOperation):
    type = TransformType.COLUMN

    def apply(self, frame: pd.DataFrame, seed: int = 0) -> Applied:
        columns = self._select_columns(frame)
        if not columns:
            return Applied(frame)
        self._require_numbers(frame, columns)
        out = frame.copy()
        out[columns] = frame[columns].rank(pct=True)
        return Applied(out, f"replaced {len(columns)} columns with their rank share: {columns}")


@dataclass(frozen=True, kw_only=True)
class SkewedDistributionUnitRank(TableTransformOperation):
    type = TransformType.COLUMN

    distinct_values: int = 10
    standard_deviations: float = 6.0
    zero_share: float = 0.3

    def apply(self, frame: pd.DataFrame, seed: int = 0) -> Applied:
        columns = self._select_columns(frame)
        self._require_numbers(frame, columns)
        skewed = [c for c in columns if self._skewed(frame[c].astype(float))]
        return UnitRank(columns=skewed).apply(frame, seed)

    def _skewed(self, column: pd.Series) -> bool:
        if column.nunique() <= self.distinct_values:
            return False
        far = (column - column.mean()).abs().max() > self.standard_deviations * column.std()
        many_zeros = (column == 0).mean() > self.zero_share
        return bool(far or many_zeros)


@dataclass(frozen=True, kw_only=True)
class NormalDistributionCurveMap(TableTransformOperation):
    type = TransformType.COLUMN

    def apply(self, frame: pd.DataFrame, seed: int = 0) -> Applied:
        columns = self._select_columns(frame)
        if not columns or not len(frame):
            return Applied(frame)
        self._require_numbers(frame, columns, complete=True)
        rows = len(frame)
        curve = np.array([NormalDist().inv_cdf((place + 0.5) / rows) for place in range(rows)])
        order = np.random.default_rng(seed).permutation(rows)
        out = frame.copy()
        for name in columns:
            place = np.empty(rows, dtype=int)
            place[order[np.argsort(frame[name].to_numpy(dtype=float)[order], kind="stable")]] = np.arange(rows)
            out[name] = curve[place]
        return Applied(out, f"put {len(columns)} columns on the normal distribution curve by rank: {columns}")


@dataclass(frozen=True, kw_only=True)
class ToContinuous(TableTransformOperation):
    type = TransformType.COLUMN

    settings: Spread = Spread()

    def __post_init__(self):
        super().__post_init__()
        if isinstance(self.settings, dict):
            object.__setattr__(self, "settings", Spread(**self.settings))

    def apply(self, frame: pd.DataFrame, seed: int = 0) -> Applied:
        bits = binary_columns(frame[self._select_columns(frame)])
        if not bits or self.settings.kind == "none":
            return Applied(frame)
        out = to_continuous(frame, bits, self.settings, seed)
        return Applied(out, f"spread {len(bits)} columns of 0 and 1 into continuous values ({self.settings.kind}): {bits}")
