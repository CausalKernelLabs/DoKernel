from __future__ import annotations

import json
import math
import os
import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

STATE = "session.json"
CACHE = "influence.json"
FILES = "files"
CURVE_POINTS = 80  # points of each curve sent to the page
BASELINE_ROWS = 10  # explain(): as MIN_ROWS in dokernel.api, the fewest baseline rows the model can be asked on
TAIL = 0.002  # the share of the two distributions cut from each end of the curves
SCORES = 2  # the rules behind the kept influence scores; a file kept under other rules is made again (2: a column whose two answers are close abstains)


class Refused(Exception):
    pass


class Abstain(Exception):
    pass


def home() -> Path:
    return Path(os.environ.get("DOK_HOME") or Path.home() / ".dokernel")


def letter(index: int) -> str:
    name = ""
    index += 1
    while index:
        index, rest = divmod(index - 1, 26)
        name = chr(65 + rest) + name
    return name


def plain(value):
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if value is None or isinstance(value, (int, bool, str)):
        return value
    return None if pd.isna(value) else str(value)


def decimals(values: np.ndarray) -> int:
    values = values[np.isfinite(values)][:500]
    for places in (0, 1, 2):
        if np.allclose(values, np.round(values, places), atol=1e-9):
            return places
    return 2


def unclear(name: str, outcome: str, push_sd: float, effect_sd: float, reverse_sd: float) -> str:
    return (
        f"the model cannot tell if {name} moves {outcome} or {outcome} moves {name}: for a push of {push_sd:g} standard "
        f"deviations each way, its two answers are close ({abs(effect_sd):.2f} and {abs(reverse_sd):.2f} standard deviations)"
    )


def step(low: float, high: float, places: int) -> float:
    if places == 0 and high - low <= 200:
        return 1.0
    raw = (high - low) / 100 or 1.0
    size = 10 ** math.floor(math.log10(raw))
    return float(next(size * k for k in (1, 2, 5, 10) if size * k >= raw))


class Session:
    def __init__(self, model=None, *, folder: Path | None = None, seed: int = 0) -> None:
        self._model = model
        self.folder = Path(folder) if folder else home()
        self.seed = seed
        self.lock = threading.RLock()
        self.state = {"file": None, "outcome": None, "suppressed": [], "treatment": None, "value": None}
        self._frame: tuple[str, float, pd.DataFrame] | None = None
        self._ways: dict[str, object] = {}  # the two answers of model.two_way for a column, kept while the table and the question stay the same
        path = self.folder / STATE
        if path.exists():
            self.state.update(json.loads(path.read_text()))

    @property
    def model(self):
        with self.lock:
            if callable(self._model) and not hasattr(self._model, "set"):
                self._model = self._model()
            if self._model is None:
                raise Refused("no model is loaded")
            return self._model

    def save(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / STATE).write_text(json.dumps(self.state, indent=1) + "\n")

    @property
    def frame(self) -> pd.DataFrame:
        file = self.state["file"]
        if not file:
            raise Refused("no file is open")
        path = Path(file)
        if not path.exists():
            raise Refused(f"{path} is no longer there")
        stamp = path.stat().st_mtime
        if self._frame is None or self._frame[:2] != (file, stamp):
            self._frame = (file, stamp, pd.read_csv(path))
        return self._frame[2]

    def numeric(self, name: str) -> bool:
        series = self.frame[name]
        return bool(is_numeric_dtype(series) or is_bool_dtype(series))

    def open(self, path: str | Path, outcome: str | None = None) -> dict:
        with self.lock:
            path = Path(path).expanduser().resolve()
            if not path.is_file():
                raise Refused(f'cannot open "{path}"')
            try:
                frame = pd.read_csv(path)
            except Exception as error:
                raise Refused(f'"{path.name}" is not a table this can read: {error}') from error
            numbers = [c for c in frame.columns if is_numeric_dtype(frame[c]) or is_bool_dtype(frame[c])]
            if outcome is None:
                if not numbers:
                    raise Refused(f'"{path.name}" has no numeric column to use as the outcome')
                outcome = numbers[-1]
            elif outcome not in frame.columns:
                raise Refused(f'no column "{outcome}"')
            elif outcome not in numbers:
                raise Refused(f"{outcome} is not numeric, so it cannot be the outcome")
            self._frame = (str(path), path.stat().st_mtime, frame)
            self.state = {"file": str(path), "outcome": outcome, "suppressed": [], "treatment": None, "value": None}
            self.save()
            return self.describe()

    def upload(self, name: str, content: bytes) -> dict:
        safe = Path(name).name or "table.csv"
        if not safe.lower().endswith(".csv"):
            raise Refused("only CSV files can be opened")
        folder = self.folder / FILES
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / safe
        path.write_bytes(content)
        try:
            return self.open(path)
        except Refused:
            path.unlink(missing_ok=True)
            raise

    def columns(self) -> list[dict]:
        frame, outcome, suppressed = self.frame, self.state["outcome"], set(self.state["suppressed"])
        described = []
        for index, name in enumerate(frame.columns):
            entry = {"letter": letter(index), "name": str(name), "kind": "text", "suppressed": name in suppressed}
            if self.numeric(name):
                values = frame[name].to_numpy(dtype=float)
                kept = values[np.isfinite(values)]
                places = decimals(values)
                low, high = (float(kept.min()), float(kept.max())) if len(kept) else (0.0, 0.0)
                entry.update(
                    kind="outcome" if name == outcome else "cause",
                    decimals=places, min=low, max=high, step=step(low, high, places),
                    mean=float(kept.mean()) if len(kept) else None,
                    sd=float(kept.std(ddof=1)) if len(kept) > 1 else 0.0,
                )
            described.append(entry)
        return described

    def describe(self) -> dict:
        with self.lock:
            if not self.state["file"]:
                return {"file": None, "columns": [], **{k: self.state[k] for k in ("outcome", "suppressed", "treatment", "value")}}
            frame = self.frame
            path = Path(self.state["file"])
            return {
                "file": {"name": path.name, "path": str(path), "rows": len(frame), "columns": len(frame.columns)},
                "outcome": self.state["outcome"],
                "suppressed": list(self.state["suppressed"]),
                "treatment": self.state["treatment"],
                "value": self.state["value"],
                "columns": self.columns(),
            }

    def rows(self, start: int = 0, count: int = 200) -> dict:
        with self.lock:
            frame = self.frame
            start = max(0, int(start))
            part = frame.iloc[start : start + max(0, min(int(count), 2000))]
            return {"start": start, "total": len(frame), "rows": [[plain(v) for v in row] for row in part.itertuples(index=False, name=None)]}


    def find(self, key: str) -> str:
        frame = self.frame
        text = str(key).strip()
        if text in frame.columns:
            return text
        lowered = {str(c).lower(): c for c in frame.columns}
        if text.lower() in lowered:
            return lowered[text.lower()]
        parts = text.upper().split(":")
        if len(parts) in (1, 2) and len(set(parts)) == 1:
            for index, name in enumerate(frame.columns):
                if letter(index) == parts[0]:
                    return name
        raise Refused(f'no column "{text}"')

    def cause(self, key: str, verb: str) -> str:
        name = self.find(key)
        if name == self.state["outcome"]:
            raise Refused(f"{name} is the outcome, it cannot be {verb}")
        return name

    def readable(self, needed: str | None = None) -> tuple[pd.DataFrame, list[str], int]:
        frame, outcome = self.frame, self.state["outcome"]
        off = set(self.state["suppressed"]) - {needed}
        features = [c for c in frame.columns if c != outcome and c not in off and self.numeric(c)]
        room = self.model.max_features
        if len(features) > room:
            features = ([needed] if needed else []) + [c for c in features if c != needed][: room - (1 if needed else 0)]
        columns = [*features, outcome]
        kept = frame[columns].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
        return kept, columns, len(frame) - len(kept)

    def suppress(self, key: str) -> dict:
        with self.lock:
            name = self.cause(key, "suppressed")
            if not self.numeric(name):
                raise Refused(f"{name} is a text column, which the model does not read anyway")
            changed = name not in self.state["suppressed"]
            if changed:
                self.state["suppressed"].append(name)
                if self.state["treatment"] == name:
                    self.state["treatment"], self.state["value"] = None, None
                self.save()
            return {"column": name, "letter": self.letter_of(name), "suppressed": True, "changed": changed}

    def restore(self, key: str) -> dict:
        with self.lock:
            name = self.cause(key, "restored")
            changed = name in self.state["suppressed"]
            if changed:
                self.state["suppressed"].remove(name)
                self.save()
            return {"column": name, "letter": self.letter_of(name), "suppressed": False, "changed": changed}

    def reset(self) -> dict:
        with self.lock:
            self.state.update(suppressed=[], treatment=None, value=None)
            self.save()
            return self.describe()

    def letter_of(self, name: str) -> str:
        return letter(list(self.frame.columns).index(name))

    def influence(self, key: str | None = None) -> dict:
        with self.lock:
            frame, outcome = self.frame, self.state["outcome"]
            only = self.cause(key, "scored") if key else None
            names = [c for c in frame.columns if c != outcome and (only is None or c == only)]
            stamp = [self.state["file"], Path(self.state["file"]).stat().st_mtime, outcome, sorted(self.state["suppressed"]), self.seed, SCORES]
            cache = self.folder / CACHE
            scores: dict[str, dict] | None = None
            if cache.exists():
                saved = json.loads(cache.read_text())
                scores = saved["scores"] if saved.get("stamp") == stamp else None
            if scores is None:
                scores = self._score()
                self.folder.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps({"stamp": stamp, "scores": scores}))
            scale = float(frame[outcome].std(ddof=1)) or 1.0
            return {
                "outcome": outcome,
                "outcome_sd": scale,
                "treatment": self.state["treatment"],
                "columns": [{"name": str(c), "letter": self.letter_of(c), **scores[str(c)]} for c in names],
            }

    def _score(self) -> dict[str, dict]:
        frame, outcome = self.frame, self.state["outcome"]
        scores: dict[str, dict] = {}
        for name in frame.columns:
            if name == outcome:
                continue
            if not self.numeric(name):
                scores[str(name)] = {"state": "abstain", "reason": "a text column: the model reads numbers"}
            elif name in self.state["suppressed"]:
                scores[str(name)] = {"state": "off"}
        try:
            kept, columns, _ = self.readable()
            spreads = {c: float(kept[c].std(ddof=1)) for c in columns if c != outcome}
            asked = {c: s for c, s in spreads.items() if s > 0}
            for name in spreads.keys() - asked.keys():
                scores[str(name)] = {"state": "abstain", "reason": "the column never changes"}
            if asked:
                table = self.model.effects(kept, outcome=outcome, changes=asked, columns=columns, seed=self.seed)
                both = self.model.two_ways(kept, outcome=outcome, asked=list(asked), columns=columns, seed=self.seed)  # as `_direction` asks for one column
                close = {row.column: row for row in both.itertuples(index=False) if row.close}
                scale = float(kept[outcome].std(ddof=1)) or 1.0
                for row in table.itertuples(index=False):
                    if row.column in close:
                        way = close[row.column]
                        scores[str(row.column)] = {"state": "abstain", "reason": unclear(row.column, outcome, both.attrs["push_sd"], way.effect_sd, way.reverse_sd)}
                        continue
                    scores[str(row.column)] = {
                        "state": "ok", "effect": float(row.effect), "spread": float(row.spread),
                        "effect_sd": float(row.effect) / scale, "spread_sd": float(row.spread) / scale,
                    }
        except ValueError as error:
            for name in frame.columns:
                if name != outcome and str(name) not in scores:
                    scores[str(name)] = {"state": "abstain", "reason": str(error)}
        for name in frame.columns:
            if name != outcome and str(name) not in scores:
                scores[str(name)] = {"state": "abstain", "reason": f"the model reads at most {self.model.max_features} columns"}
        return scores

    def do(self, key: str, value, *, quick: bool = False, rows: list[int] | None = None) -> dict:
        with self.lock:
            name = self.cause(key, "set")
            try:
                value = float(value)
            except (TypeError, ValueError):
                raise Refused(f'"{value}" is not a number') from None
            if not math.isfinite(value):
                raise Refused(f'"{value}" is not a number')
            restored = name in self.state["suppressed"]
            if restored:
                self.state["suppressed"].remove(name)
            answer = {"column": name, "letter": self.letter_of(name), "value": value, "outcome": self.state["outcome"],
                      "quick": bool(quick), "restored": restored}
            try:
                answer.update(self._set(name, value, quick, rows))
            except Abstain as why:
                answer["abstain"] = str(why)
            if not quick:
                if "abstain" not in answer:
                    self.state["treatment"], self.state["value"] = name, value
                self.save()
            return answer

    def rows_under(self, key: str, value, rows: list[int]) -> dict:
        with self.lock:
            name = self.cause(key, "set")
            try:
                value = float(value)
            except (TypeError, ValueError):
                raise Refused(f'"{value}" is not a number') from None
            try:
                if not self.numeric(name):
                    raise Abstain(f"{name} is a text column: the model reads numbers")
                kept, columns, _ = self.readable(name)
                return {"per_row": self._rows(kept, columns, name, value, rows)}
            except (Abstain, ValueError):
                return {"per_row": {}}

    def _rows(self, kept: pd.DataFrame, columns: list[str], name: str, value: float, rows: list[int] | None) -> dict:
        wanted = [int(r) for r in rows or [] if int(r) in kept.index][:200]
        if not wanted:
            return {}
        moved = self.model.set_rows(kept, outcome=self.state["outcome"], column=name, value=value, rows=wanted, columns=columns, seed=self.seed)
        return {str(index): {"before": float(row.before), "after": float(row.after)} for index, row in zip(moved.index, moved.itertuples(index=False))}

    def _set(self, name: str, value: float, quick: bool, rows: list[int] | None) -> dict:
        if not self.numeric(name):
            raise Abstain(f"{name} is a text column: the model reads numbers")
        outcome = self.state["outcome"]
        kept, columns, left_out = self.readable(name)
        if kept.empty:
            raise Abstain("no row has a value in every column the model reads")
        low, high = float(kept[name].min()), float(kept[name].max())
        if not low <= value <= high:
            raise Abstain(f"{name} = {value:g} is outside the data, which runs from {low:g} to {high:g}")
        try:
            self._direction(kept, columns, name, quick)
            setting = self.model.set(kept, outcome=outcome, column=name, value=value, columns=columns, seed=self.seed,
                                     repeats=1 if quick else 3, groups=4 if quick else 8, curves=not quick)
            per_row = self._rows(kept, columns, name, value, rows) if rows and not quick else None
        except ValueError as error:
            raise Abstain(str(error)) from error
        observed = float(kept[outcome].mean())
        expected = observed + setting.effect
        return {
            "observed": observed,
            "expected": expected,
            "change": setting.effect,
            "spread": setting.spread,
            "band": None if quick else [expected - 2 * setting.spread, expected + 2 * setting.spread],
            "push_sd": setting.change_sd,
            "rows_read": setting.rows,
            "asked": setting.asked,
            "left_out": left_out,
            "columns_read": [c for c in columns if c != outcome],
            "curves": None if setting.grid is None else curves(setting.grid, setting.before, setting.after),
            "per_row": per_row,
        }

    def _direction(self, kept: pd.DataFrame, columns: list[str], name: str, quick: bool) -> None:
        """Abstain when the model cannot tell which of the column and the outcome moves the other.

        The model is asked a push of the column and a push of the outcome (`DoKernel.two_way`). Two answers of about
        the same size are what a reader of the link alone gives, so an effect of the column is then not a safe answer.
        The two answers do not depend on the value that is set, so they are asked once for a column and kept. A quick
        answer asks nothing: it abstains only if the last full answer for the column did.
        """
        outcome = self.state["outcome"]
        key = json.dumps([self.state["file"], Path(self.state["file"]).stat().st_mtime, outcome, sorted(self.state["suppressed"]), self.seed, name])
        if key not in self._ways:
            if quick:
                return
            self._ways[key] = self.model.two_way(kept, outcome=outcome, column=name, columns=columns, seed=self.seed)
        both = self._ways[key]
        if both.close:
            raise Abstain(unclear(name, outcome, both.push_sd, both.effect_sd, both.reverse_sd))

    def explain(self, first, last) -> dict:
        """Why is the outcome different in the rows `first` to `last`? All other rows are the baseline.

        The rows are positions in the table, from 0. Each column's own change between the baseline rows and
        the range is pushed on the baseline rows, one column at a time; what the model says that does to the
        outcome is the column's part of the change. This is the arithmetic of `ask.run.against_baseline`.
        """
        with self.lock:
            total = len(self.frame)
            try:
                first, last = sorted((int(first), int(last)))
            except (TypeError, ValueError):
                raise Refused("a range of rows needs its first and its last row") from None
            if last < 0 or first >= total:
                raise Refused(f"the table has no rows {first} to {last}")
            first, last = max(first, 0), min(last, total - 1)
            answer = {"first": first, "last": last, "outcome": self.state["outcome"]}
            try:
                answer.update(self._explain(first, last))
            except Abstain as why:
                answer["abstain"] = str(why)
            return answer

    def _explain(self, first: int, last: int) -> dict:
        frame, outcome = self.frame, self.state["outcome"]
        kept, columns, left_out = self.readable()
        inside = (kept.index >= first) & (kept.index <= last)
        window, baseline = kept[inside], kept[~inside]
        if window.empty:
            raise Abstain("no row of the range has a value in every column the model reads")
        if len(baseline) < BASELINE_ROWS:
            raise Abstain(f"the range leaves {len(baseline)} rows as the baseline, and at least {BASELINE_ROWS} are needed")
        level, observed = float(baseline[outcome].mean()), float(window[outcome].mean())
        change = observed - level
        spread = float(baseline[outcome].std(ddof=1))
        if abs(change) <= 1e-9 * max(1.0, abs(level)):
            raise Abstain(f"the mean of {outcome} is the same in the range and in the other rows, so there is no change to explain")
        if not spread > 0:
            raise Abstain(f"{outcome} never changes in the baseline rows")

        parts: dict[str, dict] = {}
        moved: dict[str, float] = {}
        for name in columns:
            if name == outcome:
                continue
            move = float(window[name].mean()) - float(baseline[name].mean())
            if move != 0 and not float(baseline[name].std(ddof=1)) > 0:
                parts[name] = {"state": "abstain", "move": move, "reason": "the column never changes in the baseline rows"}
                continue
            parts[name] = {"state": "ok", "move": move, "effect": 0.0, "spread": 0.0, "share": 0.0, "clipped": False}
            if move != 0:
                moved[name] = move
        rows_read = len(baseline)
        if moved:
            try:
                table = self.model.effects(baseline, outcome=outcome, changes=moved, columns=columns, clip=True, seed=self.seed)
            except ValueError as error:
                raise Abstain(str(error)) from error
            rows_read = int(table.attrs["rows"])
            for row in table.itertuples(index=False):
                parts[row.column].update(effect=float(row.effect), spread=float(row.spread), share=float(row.effect) / change, clipped=bool(row.clipped))
        for name in frame.columns:
            if name == outcome or name in parts:
                continue
            if not self.numeric(name):
                parts[name] = {"state": "abstain", "reason": "a text column: the model reads numbers"}
            elif name in self.state["suppressed"]:
                parts[name] = {"state": "off"}
            else:
                parts[name] = {"state": "abstain", "reason": f"the model reads at most {self.model.max_features} columns"}

        explained = sum(part.get("effect", 0.0) for part in parts.values())
        return {
            "rows": len(window),
            "baseline_rows": len(baseline),
            "rows_read": rows_read,
            "left_out": left_out,
            "baseline": level,
            "observed": observed,
            "change": change,
            "relative": change / level if level else None,
            "noise": spread * math.sqrt(1 / len(window) + 1 / len(baseline)),  # what the difference of the two means is by chance
            "explained": explained,
            "rest": change - explained,
            "columns": [{"name": str(c), "letter": self.letter_of(c), **parts[c]} for c in frame.columns if c != outcome],
        }


def curves(grid: np.ndarray, before: np.ndarray, after: np.ndarray) -> dict:
    both = np.cumsum(before + after) / max(float((before + after).sum()), 1e-12)
    low = max(int(np.searchsorted(both, TAIL)) - 2, 0)
    high = min(int(np.searchsorted(both, 1 - TAIL)) + 3, len(grid))
    grid, before, after = grid[low:high], before[low:high], after[low:high]
    if len(grid) > CURVE_POINTS:
        size = math.ceil(len(grid) / CURVE_POINTS)
        cut = len(grid) - len(grid) % size
        grid = grid[:cut].reshape(-1, size).mean(axis=1)
        before, after = before[:cut].reshape(-1, size).sum(axis=1), after[:cut].reshape(-1, size).sum(axis=1)
    return {"x": [float(v) for v in grid], "before": [float(v) for v in before], "after": [float(v) for v in after]}
