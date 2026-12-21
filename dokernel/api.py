from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import hub
from .predict import answers, device_for, means
from .preprocessing import Table, table
from .preprocessing.operations import GroupMean, MissingValueRemoval, NearConstantRemoval, NonNumericRemoval, SkewedDistributionUnitRank

MIN_ROWS = 10  # fewer rows than this leave too little evidence to ask anything of
PUSHES = (-2.0, -1.0, -0.5, 0.5, 1.0, 2.0)  # attribute(): the pushes tried on every column, in its standard deviations
GROUPS = 8  # set(): the asked rows are pushed in this many groups along the values of the column
CLOSE = 1.5  # two_way(): the two answers are close when the larger is less than this many times the smaller
PREPROCESSING = (NonNumericRemoval(), MissingValueRemoval())
COLUMN_STEP = (NearConstantRemoval, SkewedDistributionUnitRank)
SET_SIZE = 50
MIN_SETS = 512
SMALL = 0.1  # two_way(): a larger answer below this, in standard deviations, is no move either way, so the two are not compared


@dataclass(frozen=True)
class Effect:
    outcome: str
    column: str
    change: float  # the push, in the column's own units
    change_sd: float  # the same push in the column's standard deviations
    effect: float  # the predicted move of the outcome, in its own units
    effect_sd: float  # the same move in the outcome's standard deviations
    spread: float  # standard deviation of `effect` across the repeats; 0 with one repeat
    baseline: float  # the predicted outcome of the asked rows with no push
    rows: int  # rows of the pool
    asked: int  # of which asked, averaged over the repeats

    def __str__(self) -> str:
        return (
            f"do({self.column} {self.change:+g}) moves {self.outcome} by {self.effect:+.4g} "
            f"(±{self.spread:.2g} across repeats), from {self.baseline:.4g}"
        )


@dataclass(frozen=True)
class Setting:
    outcome: str
    column: str
    value: float  # the value the column is set to, in its own units
    change: float  # the average change that takes the asked rows there, in the column's own units
    change_sd: float  # the largest push sent, in the column's standard deviations
    effect: float  # the predicted move of the outcome, in its own units
    effect_sd: float  # the same move in the outcome's standard deviations
    spread: float  # standard deviation of `effect` across the repeats; 0 with one repeat
    baseline: float  # the predicted outcome of the asked rows with no push
    rows: int  # rows of the pool
    asked: int  # of which asked, averaged over the repeats
    grid: np.ndarray | None = None  # with curves: values of the outcome, in its own units
    before: np.ndarray | None = None  # the predicted probability of each value with no push
    after: np.ndarray | None = None  # and with the column set

    def __str__(self) -> str:
        return (
            f"do({self.column} = {self.value:g}) moves {self.outcome} by {self.effect:+.4g} "
            f"(±{self.spread:.2g} across repeats), from {self.baseline:.4g}"
        )


@dataclass(frozen=True)
class TwoWay:
    outcome: str
    column: str
    push_sd: float  # the size of each push, in the standard deviations of the pushed column
    effect_sd: float  # the column is pushed: the predicted move of the outcome, in its standard deviations
    reverse_sd: float  # the outcome is pushed: the predicted move of the column, in its standard deviations
    ratio: float  # the larger of the two sizes divided by the smaller; inf when the smaller is zero
    close: bool  # the two answers are about the same size: the model cannot tell which column moves the other

    def __str__(self) -> str:
        verdict = "close: no direction" if self.close else "not close"
        return (
            f"a push of {self.push_sd:g} sd: {self.column} moves {self.outcome} by {self.effect_sd:+.3g} sd, "
            f"{self.outcome} moves {self.column} by {self.reverse_sd:+.3g} sd ({verdict})"
        )


@dataclass
class Probe:
    moves: np.ndarray  
    moves_sd: np.ndarray  
    pushes_sd: np.ndarray 
    clipped: np.ndarray  
    baselines: np.ndarray
    scales: dict[str, np.ndarray] 
    rows: int  
    asked: float


def draw(frame: pd.DataFrame, seed: tuple[int, ...], max_rows: int, hide: float) -> tuple[pd.DataFrame, np.ndarray]:
    rows = min(max_rows, len(frame))
    pool = frame.iloc[np.random.default_rng([*seed, 0]).choice(len(frame), rows, replace=False)].reset_index(drop=True)
    asked = np.random.default_rng([*seed, 1]).random(rows) < hide
    asked[0], asked[-2:] = True, False
    return pool, asked


def row_groups(values: np.ndarray, groups: int) -> list[np.ndarray]:
    distinct = np.unique(values)
    if len(distinct) <= max(groups, 1):
        return [np.flatnonzero(values == value) for value in distinct]
    return [part for part in np.array_split(np.argsort(values, kind="stable"), groups) if len(part)]


def crossing(pushes: np.ndarray, moves: np.ndarray, wanted: float) -> float:
    candidates = []
    for side in (1.0, -1.0):
        chosen = sorted((p, m) for p, m in zip(pushes * side, moves) if p > 0)
        before_push, before_move = 0.0, 0.0
        for push, move in chosen:
            low, high = min(before_move, move), max(before_move, move)
            if low <= wanted <= high and move != before_move:
                candidates.append(side * (before_push + (wanted - before_move) * (push - before_push) / (move - before_move)))
                break
            before_push, before_move = push, move
    return min(candidates, key=abs) if candidates else float("nan")


class DoKernel:
    def __init__(self, model, device: str | torch.device = "auto") -> None:
        self.device = device_for(device) if isinstance(device, str) else device
        self.model = model.to(self.device).eval()

    @classmethod
    def from_pretrained(cls, source: str | Path | None = None, *, revision: str | None = None, device: str = "auto") -> DoKernel:
        return cls(hub.load(source, revision=revision), device=device)

    @property
    def max_features(self) -> int:
        return self.model.max_features

    @property
    def bound(self) -> float:
        return float(self.model.bound)

    def _preprocess(self, data: pd.DataFrame, outcome: str, columns: list[str] | None, seed: int,
                    causes: list[str] | None = None, group_by: str | None = None) -> pd.DataFrame:
        chosen = list(data.columns) if columns is None else list(columns)
        if outcome not in chosen:
            raise ValueError(f"outcome {outcome!r} is not one of the columns")
        data = data[chosen]
        for operation in PREPROCESSING:
            data = operation.apply(data, seed).frame
        if outcome not in data.columns:
            raise ValueError(f"outcome {outcome!r} is not numeric; encode it as numbers first")
        if group_by is not None and self._fills_sets(data, outcome, group_by):
            data = GroupMean(by=group_by, size=SET_SIZE).apply(data, seed).frame
        elif causes is not None:
            for operation in COLUMN_STEP:
                known = [c for c in data.columns if c != outcome and c not in causes]
                data = operation(columns=known).apply(data, seed).frame
        if len(data) < MIN_ROWS:
            raise ValueError(f"the table has {len(data)} rows; at least {MIN_ROWS} are needed")
        return data

    @staticmethod
    def _fills_sets(data: pd.DataFrame, outcome: str, group_by: str) -> bool:
        if group_by not in data.columns or group_by == outcome or data[outcome].nunique() != 2:
            return False
        return int((data[group_by].value_counts() // SET_SIZE).sum()) >= MIN_SETS

    def _table(self, pool: pd.DataFrame, columns: list[str], outcome: str) -> Table:
        features = len(columns) - 1
        slots = features if getattr(self.model, "any_width", False) and features <= self.max_features else self.max_features
        return table(pool, columns, target=outcome, slots=slots, clip=self.bound)

    def _probe(
        self,
        data: pd.DataFrame,
        chosen: list[str],
        outcome: str,
        pushes: list[tuple[str, float]],
        *,
        in_sd: bool,
        clip: bool,
        repeats: int,
        seed: int,
        max_rows: int,
        hide: float,
        batch_size: int,
    ) -> Probe:
        repeats, count = max(1, repeats), len(pushes)
        moves_sd, sent = np.zeros((repeats, count)), np.zeros((repeats, count))
        moves, baselines, asked_rows = np.zeros((repeats, count)), np.zeros(repeats), np.zeros(repeats)
        clipped = np.zeros(count, dtype=bool)
        scales = {name: np.zeros(repeats) for name in chosen}
        rows = 0
        for repeat in range(repeats):
            pool, asked = draw(data[chosen], (seed, repeat), max_rows, hide)
            built = self._table(pool, chosen, outcome)
            shifts = torch.zeros(1 + count, built.x.shape[2])
            for k, (name, size) in enumerate(pushes):
                push = float(size) if in_sd else float(size) / float(built.scale[name])
                if abs(push) > self.bound:
                    if not clip:
                        raise ValueError(
                            f"a change of {size:g} is {push:+.1f} standard deviations of {name!r}; "
                            f"the model reads pushes up to ±{self.bound:g}"
                        )
                    push, clipped[k] = float(np.sign(push)) * self.bound, True
                shifts[1 + k, built.slot(name)] = push
                sent[repeat, k] = push
            answers = means(self.model, built.x, built.shown, built.y, torch.tensor(asked), shifts, batch_size).numpy().astype(float)
            centre, scale = float(built.centre[outcome]), float(built.scale[outcome])
            moves_sd[repeat] = answers[1:] - answers[0]
            moves[repeat] = moves_sd[repeat] * scale
            baselines[repeat] = answers[0] * scale + centre
            asked_rows[repeat] = int(asked.sum())
            for name in chosen:
                scales[name][repeat] = float(built.scale[name])
            rows = len(pool)
        return Probe(moves, moves_sd, sent, clipped, baselines, scales, rows, float(asked_rows.mean()))


    def intervene(
        self,
        data: pd.DataFrame,
        *,
        outcome: str,
        column: str,
        change: float,
        columns: list[str] | None = None,
        repeats: int = 3,
        seed: int = 0,
        max_rows: int = 512,
        hide: float = 0.2,
        batch_size: int = 4,
    ) -> Effect:
        data = self._preprocess(data, outcome, columns, seed, causes=[column], group_by=column)
        chosen = list(data.columns)
        if column not in chosen or column == outcome:
            raise ValueError(f"column {column!r} must be one of the columns and not the outcome")
        probe = self._probe(data, chosen, outcome, [(column, change)], in_sd=False, clip=False,
                            repeats=repeats, seed=seed, max_rows=max_rows, hide=hide, batch_size=batch_size)
        effects = probe.moves[:, 0]
        return Effect(
            outcome=outcome,
            column=column,
            change=float(change),
            change_sd=float(probe.pushes_sd[:, 0].mean()),
            effect=float(effects.mean()),
            effect_sd=float(probe.moves_sd[:, 0].mean()),
            spread=float(effects.std(ddof=1)) if len(effects) > 1 else 0.0,
            baseline=float(probe.baselines.mean()),
            rows=probe.rows,
            asked=int(round(probe.asked)),
        )

    def effects(
        self,
        data: pd.DataFrame,
        *,
        outcome: str,
        changes: Mapping[str, float],
        columns: list[str] | None = None,
        clip: bool = False,
        repeats: int = 3,
        seed: int = 0,
        max_rows: int = 512,
        hide: float = 0.2,
        batch_size: int = 4,
    ) -> pd.DataFrame:
        """What does each of several pushes do to the outcome, one at a time?

        `changes` maps a column to its push, in the column's own units. Every
        push is asked on its own, of the same rows, so the answers compare like
        with like. One row per column comes back, in the order given:

            change      the push, in the column's own units
            change_sd   the push as sent, in the column's standard deviations
            effect      the predicted move of the outcome, in its own units
            effect_sd   the same move in the outcome's standard deviations
            spread      standard deviation of `effect` across the repeats
            clipped     whether the push was cut back to the model's bound

        A push larger than the model's bound is an error unless `clip`, which
        cuts it back to the bound and says so in `clipped`.
        """
        data = self._preprocess(data, outcome, columns, seed, causes=list(changes))
        chosen = list(data.columns)
        pushed = list(changes)
        bad = [name for name in pushed if name not in chosen or name == outcome]
        if bad:
            raise ValueError(f"columns to push must be among the columns and not the outcome: {bad}")
        if not pushed:
            raise ValueError("no changes were given")
        probe = self._probe(data, chosen, outcome, [(name, float(changes[name])) for name in pushed], in_sd=False, clip=clip,
                            repeats=repeats, seed=seed, max_rows=max_rows, hide=hide, batch_size=batch_size)
        several = len(probe.moves) > 1
        result = pd.DataFrame({
            "column": pushed,
            "change": [float(changes[name]) for name in pushed],
            "change_sd": probe.pushes_sd.mean(axis=0),
            "effect": probe.moves.mean(axis=0),
            "effect_sd": probe.moves_sd.mean(axis=0),
            "spread": probe.moves.std(axis=0, ddof=1) if several else np.zeros(len(pushed)),
            "clipped": probe.clipped,
        })
        result.attrs.update(outcome=outcome, baseline=float(probe.baselines.mean()), rows=probe.rows)
        return result

    def two_way(
        self,
        data: pd.DataFrame,
        *,
        outcome: str,
        column: str,
        push_sd: float = 2.0,
        close: float = CLOSE,
        small: float = SMALL,
        columns: list[str] | None = None,
        repeats: int = 3,
        seed: int = 0,
        max_rows: int = 512,
        hide: float = 0.2,
        batch_size: int = 4,
    ) -> TwoWay:
        """Can the model tell which of two columns moves the other?

        The model is asked two questions on the same rows. First the column is
        pushed and the outcome is read. Then the outcome is pushed and the
        column is read. Each push is `push_sd` standard deviations of the
        pushed column, and each answer is half of the answer to the push up
        minus the answer to the push down, in standard deviations of the
        column that is read.

        In a table where one of the two moves the other, only one of the two
        answers is a true move. A model that reads only the link between the
        two columns gives about the same size to both. So when the larger
        answer is less than `close` times the smaller, the answers are close
        and the model cannot tell the direction: an effect of the column on
        the outcome is then not a safe answer. Two answers that are both
        below `small` are no move either way and are not called close.
        """
        chosen = list(self._preprocess(data, outcome, columns, seed).columns)
        if column not in chosen or column == outcome:
            raise ValueError(f"column {column!r} must be one of the columns and not the outcome")
        row = self.two_ways(data, outcome=outcome, asked=[column], push_sd=push_sd, close=close, small=small, columns=columns,
                            repeats=repeats, seed=seed, max_rows=max_rows, hide=hide, batch_size=batch_size).iloc[0]
        return TwoWay(outcome=outcome, column=column, push_sd=float(push_sd), effect_sd=float(row["effect_sd"]), reverse_sd=float(row["reverse_sd"]),
                      ratio=float(row["ratio"]), close=bool(row["close"]))

    def two_ways(
        self,
        data: pd.DataFrame,
        *,
        outcome: str,
        asked: list[str] | None = None,
        push_sd: float = 2.0,
        close: float = CLOSE,
        small: float = SMALL,
        columns: list[str] | None = None,
        repeats: int = 3,
        seed: int = 0,
        max_rows: int = 512,
        hide: float = 0.2,
        batch_size: int = 4,
    ) -> pd.DataFrame:
        """`two_way()` for several columns: one row per column of `asked` (default: every column but the outcome).

            effect_sd    the column is pushed: the predicted move of the outcome, in its standard deviations
            reverse_sd   the outcome is pushed: the predicted move of the column, in its standard deviations
            ratio        the larger of the two sizes divided by the smaller; inf when the smaller is zero
            close        the two answers are about the same size: the model cannot tell which column moves the other

        The pushes of the columns are asked together, of one table with the outcome hidden. The push of the outcome
        needs each column hidden in its turn, so it is one more table for each column.
        """
        data = self._preprocess(data, outcome, columns, seed, causes=None if asked is None else list(asked))
        chosen = list(data.columns)
        names = [name for name in chosen if name != outcome] if asked is None else list(asked)
        bad = [name for name in names if name not in chosen or name == outcome]
        if bad:
            raise ValueError(f"columns to ask must be among the columns and not the outcome: {bad}")
        if not names:
            raise ValueError("no columns were given")
        size = float(push_sd)
        if not 0 < size <= self.bound:
            raise ValueError(f"the push must be above 0 and at most {self.bound:g} standard deviations")
        if float(close) < 1:
            raise ValueError("close is a ratio of the larger answer to the smaller, so it is 1 or more")

        def halves(read: str, pushed: list[str]) -> np.ndarray:  # for each pushed column: half of the answer to the push up minus the answer to the push down
            probe = self._probe(data, chosen, read, [(name, sign * size) for name in pushed for sign in (1.0, -1.0)], in_sd=True, clip=False,
                                repeats=repeats, seed=seed, max_rows=max_rows, hide=hide, batch_size=batch_size)
            moves = probe.moves_sd.mean(axis=0)
            return (moves[0::2] - moves[1::2]) / 2

        effect = halves(outcome, names)
        reverse = np.array([halves(name, [outcome])[0] for name in names])
        larger, smaller = np.maximum(np.abs(effect), np.abs(reverse)), np.minimum(np.abs(effect), np.abs(reverse))
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(smaller > 0, larger / smaller, np.inf)
        result = pd.DataFrame({"column": names, "effect_sd": effect, "reverse_sd": reverse, "ratio": ratio,
                               "close": (larger >= float(small)) & (larger < float(close) * smaller)})
        result.attrs.update(outcome=outcome, push_sd=size)
        return result

    def attribute(
        self,
        data: pd.DataFrame,
        *,
        outcome: str,
        change: float,
        relative: bool = True,
        columns: list[str] | None = None,
        pushes: tuple[float, ...] = PUSHES,
        repeats: int = 3,
        seed: int = 0,
        max_rows: int = 512,
        hide: float = 0.2,
        batch_size: int = 4,
    ) -> pd.DataFrame:

        data = self._preprocess(data, outcome, columns, seed)
        chosen = list(data.columns)
        features = [c for c in chosen if c != outcome]
        if not features:
            raise ValueError("the table needs at least one column besides the outcome")
        tried = np.asarray(sorted(set(float(p) for p in pushes)), dtype=float)
        if len(tried) == 0 or (tried == 0).any() or (np.abs(tried) > self.bound).any():
            raise ValueError(f"pushes must be non-zero and within ±{self.bound:g} standard deviations")
        mean = float(data[outcome].mean())
        if relative and abs(mean) <= 1e-9 * max(1.0, float(data[outcome].abs().max())):
            raise ValueError(f"the mean of {outcome!r} is zero, so a relative change has no size; give the change in its own units with relative=False")
        wanted = float(change) * mean if relative else float(change)
        if wanted == 0:
            raise ValueError("the requested change is zero")

        probe = self._probe(data, chosen, outcome, [(name, float(push)) for name in features for push in tried], in_sd=True, clip=False,
                            repeats=repeats, seed=seed, max_rows=max_rows, hide=hide, batch_size=batch_size)
        moves = probe.moves.reshape(len(probe.moves), len(features), len(tried))  # the outcome's move, in its own units
        response = moves.mean(axis=0)
        slopes = (moves * tried).sum(axis=2) / float((tried**2).sum())  # per repeat and column: least squares through zero
        records = []
        for i, name in enumerate(features):
            needed, scale = crossing(tried, response[i], wanted), float(probe.scales[name].mean())
            records.append({
                "column": name,
                "needed_change": needed * scale,
                "needed_change_sd": needed,
                "reachable": bool(np.isfinite(needed)),
                "effect_per_unit": float(slopes[:, i].mean() / scale),
                "effect_per_sd": float(slopes[:, i].mean()),
                "largest_move": float(np.sign(wanted) * np.max(np.sign(wanted) * response[i])),
                "spread": float(slopes[:, i].std(ddof=1)) if len(slopes) > 1 else 0.0,
            })
        result = pd.DataFrame.from_records(records)
        order = np.lexsort((-(np.sign(wanted) * result["largest_move"]).to_numpy(), result["needed_change_sd"].abs().fillna(np.inf).to_numpy(), ~result["reachable"].to_numpy()))
        result = result.iloc[order].reset_index(drop=True)
        result.attrs.update(outcome=outcome, requested_move=wanted, relative_change=float(change) if relative else None, pushes=tuple(tried.tolist()))
        return result

    def _ask_set(self, pool: pd.DataFrame, asked: np.ndarray, chosen: list[str], outcome: str, column: str, value: float,
                 groups: int, batch_size: int, curves: bool):
        built = self._table(pool, chosen, outcome)
        scale = float(built.scale[column])
        values = pool[column].to_numpy(dtype=float)[np.flatnonzero(asked)]
        parts = row_groups(values, groups)
        shifts = torch.zeros(1 + len(parts), built.x.shape[2])
        largest = 0.0
        for k, part in enumerate(parts):
            push = (float(value) - float(values[part].mean())) / scale
            if abs(push) > self.bound:
                raise ValueError(
                    f"setting {column!r} to {value:g} is {push:+.1f} standard deviations away for some rows; "
                    f"the model reads pushes up to ±{self.bound:g}"
                )
            shifts[1 + k, built.slot(column)] = push
            largest = max(largest, abs(push))
        got = answers(self.model, built.x, built.shown, built.y, torch.tensor(asked), shifts, batch_size, histograms=curves)
        rows, masses = (got[0].numpy().astype(float), got[1].numpy().astype(float)) if curves else (got.numpy().astype(float), None)
        before, after = rows[0], np.empty(len(values))
        for k, part in enumerate(parts):
            after[part] = rows[1 + k, part]
        mass_before = mass_after = None
        if masses is not None:
            mass_before = masses[0].mean(axis=0)
            mass_after = sum(masses[1 + k, part].sum(axis=0) for k, part in enumerate(parts)) / len(values)
        return built, values, before, after, largest, mass_before, mass_after

    def set(
        self,
        data: pd.DataFrame,
        *,
        outcome: str,
        column: str,
        value: float,
        columns: list[str] | None = None,
        groups: int = GROUPS,
        repeats: int = 3,
        seed: int = 0,
        max_rows: int = 512,
        hide: float = 0.2,
        batch_size: int = 4,
        curves: bool = False,
    ) -> Setting:
        data = self._preprocess(data, outcome, columns, seed, causes=[column], group_by=column)
        chosen = list(data.columns)
        if column not in chosen or column == outcome:
            raise ValueError(f"column {column!r} must be one of the columns and not the outcome")
        repeats = max(1, repeats)
        effects, effects_sd, baselines, changes, asked_rows = (np.zeros(repeats) for _ in range(5))
        centres, scales = np.zeros(repeats), np.zeros(repeats)
        largest, rows, mass_before, mass_after = 0.0, 0, 0.0, 0.0
        for repeat in range(repeats):
            pool, asked = draw(data[chosen], (seed, repeat), max_rows, hide)
            built, values, before, after, push, m_before, m_after = self._ask_set(pool, asked, chosen, outcome, column, value, groups, batch_size, curves)
            centres[repeat], scales[repeat] = float(built.centre[outcome]), float(built.scale[outcome])
            effects_sd[repeat] = float((after - before).mean())
            effects[repeat] = effects_sd[repeat] * scales[repeat]
            baselines[repeat] = float(before.mean()) * scales[repeat] + centres[repeat]
            changes[repeat] = float(value) - float(values.mean())
            asked_rows[repeat] = len(values)
            largest, rows = max(largest, push), len(pool)
            if curves:
                mass_before, mass_after = mass_before + m_before / repeats, mass_after + m_after / repeats
        grid = None
        if curves:
            grid = self.model.centres.detach().cpu().numpy().astype(float) * float(scales.mean()) + float(centres.mean())
        return Setting(
            outcome=outcome,
            column=column,
            value=float(value),
            change=float(changes.mean()),
            change_sd=float(largest),
            effect=float(effects.mean()),
            effect_sd=float(effects_sd.mean()),
            spread=float(effects.std(ddof=1)) if repeats > 1 else 0.0,
            baseline=float(baselines.mean()),
            rows=rows,
            asked=int(round(float(asked_rows.mean()))),
            grid=grid,
            before=mass_before if curves else None,
            after=mass_after if curves else None,
        )

    def set_rows(
        self,
        data: pd.DataFrame,
        *,
        outcome: str,
        column: str,
        value: float,
        rows: list,
        columns: list[str] | None = None,
        groups: int = GROUPS,
        seed: int = 0,
        max_rows: int = 512,
        batch_size: int = 4,
    ) -> pd.DataFrame:
        data = self._preprocess(data, outcome, columns, seed, causes=[column])
        chosen = list(data.columns)
        if column not in chosen or column == outcome:
            raise ValueError(f"column {column!r} must be one of the columns and not the outcome")
        wanted = list(dict.fromkeys(rows))
        if not wanted:
            return pd.DataFrame({"before": [], "after": []})
        removed = [row for row in wanted if row not in data.index]
        if removed:
            raise ValueError(f"rows {removed} are not in the table after preprocessing")
        others = data[chosen].drop(index=wanted)
        if len(others) < 2:
            raise ValueError("the table needs at least two rows besides the ones asked")
        if len(wanted) > max_rows - 2:
            raise ValueError(f"{len(wanted)} rows are asked; at most {max_rows - 2} can be asked at once")
        kept = np.random.default_rng([seed, 2]).choice(len(others), min(len(others), max_rows - len(wanted)), replace=False)
        pool = pd.concat([others.iloc[np.sort(kept)], data.loc[wanted, chosen]], ignore_index=True)
        asked = np.zeros(len(pool), dtype=bool)
        asked[len(pool) - len(wanted):] = True
        built, _, before, after, _, _, _ = self._ask_set(pool, asked, chosen, outcome, column, value, groups, batch_size, False)
        centre, scale = float(built.centre[outcome]), float(built.scale[outcome])
        return pd.DataFrame({"before": before * scale + centre, "after": after * scale + centre}, index=wanted)

    def answer(self, query, table: pd.DataFrame, **options):
        from .ask import answer, parse_query

        return answer(self, parse_query(query), table, **options)
