from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import date

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from .prompt import EXAMPLES, SYSTEM, describe, user_turn
from .schema import ANSWERED, Answer, CausalQuery, Filter, RankedCause, query_schema

LLM = Callable[[str, str, "dict | None"], str]

MIN_ROWS = 10  # as in dokernel.api: fewer rows leave too little evidence to ask anything of

NARRATOR = (
    "You explain a causal model's answer to a business user in two or three plain sentences. State the estimate and its uncertainty, "
    "name the assumptions listed under clarifications, and if the model abstained say the data cannot answer and why. No jargon."
)


def parse_query(reply: CausalQuery | Mapping | str, *, columns: list[str] | None = None, y: str | None = None) -> CausalQuery:
    """The CausalQuery an AI model's reply holds: JSON text (a ``` fence around it
    is tolerated), a mapping, or a query already built. A reply that does not
    follow the schema raises ValueError, naming the fields at fault.

    With `columns`, the table's column names, a column the query invented is
    listed in its clarifications, and an invented outcome is replaced by `y`."""
    if isinstance(reply, CausalQuery):
        query = reply
    elif isinstance(reply, Mapping):
        query = CausalQuery.model_validate(dict(reply))
    else:
        text = str(reply).strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else ""
            text = text.rsplit("```", 1)[0]
        query = CausalQuery.model_validate_json(text.strip())
    if columns is not None:
        unknown = sorted(query.columns_used() - set(columns))
        if unknown:
            query.clarifications.append(f"These columns are not in the table and must be fixed before running: {', '.join(unknown)}")
        if y is not None and query.outcome not in columns:
            query.outcome = y
    return query


def numeric(table: pd.DataFrame, column: str) -> bool:
    return bool(is_numeric_dtype(table[column]) or is_bool_dtype(table[column]))


def matches(table: pd.DataFrame, condition: Filter) -> pd.Series:
    """The rows one restriction keeps. A numeric column is compared as numbers,
    any other as text, so line == "L4" and age < 30 both read as written."""
    series, value = table[condition.column], condition.value
    if condition.op == "in":
        wanted = value if isinstance(value, list) else [value]
        return series.astype(str).isin([text(item) for item in wanted])
    if numeric(table, condition.column) and not isinstance(value, list):
        try:
            value = float(value)
        except ValueError:
            series, value = series.astype(str), text(value)
    else:
        series, value = series.astype(str), text(value)
    if condition.op == "==":
        return series == value
    if condition.op == "!=":
        return series != value
    if condition.op == ">":
        return series > value
    if condition.op == "<":
        return series < value
    if condition.op == ">=":
        return series >= value
    return series <= value


def text(value) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def in_scope(table: pd.DataFrame, scope: list[Filter]) -> pd.Series:
    keep = pd.Series(True, index=table.index)
    for condition in scope:
        keep &= matches(table, condition).fillna(False)
    return keep


def in_period(table: pd.DataFrame, column: str, start: str, end: str) -> pd.Series:
    times = pd.to_datetime(table[column], errors="coerce", format="mixed")
    return (times >= pd.Timestamp(start)) & (times < pd.Timestamp(end) + pd.Timedelta(days=1))

def answer(model, query: CausalQuery, table: pd.DataFrame, **options) -> Answer:
    notes: list[str] = []

    def abstain(reason: str) -> Answer:
        return Answer(task=query.task, abstained=True, notes=" ".join([*notes, reason]))

    unknown = sorted(query.columns_used() - set(table.columns))
    if unknown:
        return abstain(f"The query names columns the table does not have: {', '.join(unknown)}.")
    if query.task not in ANSWERED:
        return abstain(f"DoKernel does not answer {query.task} questions yet; it answers {' and '.join(ANSWERED)} questions.")
    if not numeric(table, query.outcome):
        return abstain(f"The outcome {query.outcome!r} is not a numeric column.")
    if query.exogenous or query.forbidden_edges:
        notes.append("The model takes no hints about structure, so the query's exogenous columns and forbidden edges were not used.")
    if query.outcome_aggregation not in ("mean", "rate", "none", "sum"):
        notes.append(f"The {query.outcome_aggregation!r} aggregation is not supported; the answer is about the mean of {query.outcome}.")

    rows = table[in_scope(table, query.scope)]
    if query.task == "intervention":
        return intervention(model, query, rows, notes, abstain, options)
    return attribution(model, query, rows, notes, abstain, options)


def periods(query: CausalQuery, rows: pd.DataFrame) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    time = query.time
    window = baseline = None
    if time.column and time.window_start and time.window_end:
        window = rows[in_period(rows, time.column, time.window_start, time.window_end)]
    if time.column and time.baseline_start and time.baseline_end:
        baseline = rows[in_period(rows, time.column, time.baseline_start, time.baseline_end)]
    return window, baseline


def readable(model, query: CausalQuery, rows: pd.DataFrame, needed: list[str], notes: list[str]) -> list[str]:
    skip = {query.outcome, *needed, query.time.column, query.unit_column}
    offered = [c for c in dict.fromkeys(query.covariates) if c not in skip]
    usable = [c for c in offered if numeric(rows, c)]
    if len(usable) < len(offered):
        notes.append(f"Left out because they are not numeric: {', '.join(c for c in offered if c not in usable)}.")
    room = max(0, model.max_features - len(needed))
    if len(usable) > room:
        notes.append(f"Left out because the model reads at most {model.max_features} columns besides the outcome: {', '.join(usable[room:])}.")
    return [query.outcome, *needed, *usable[:room]]


def complete(frame: pd.DataFrame, columns: list[str], what: str, notes: list[str]) -> pd.DataFrame:
    kept = frame[columns].dropna()
    if len(kept) < len(frame):
        notes.append(f"{len(frame) - len(kept)} rows of the {what} with missing values were left out.")
    return kept


def intervention(model, query: CausalQuery, rows: pd.DataFrame, notes: list[str], abstain, options: dict) -> Answer:
    step = query.intervention
    treatment = step.column if step else query.treatment
    if step is None or not treatment:
        return abstain("The query names no intervention to apply.")
    if treatment == query.outcome or not numeric(rows, treatment):
        return abstain(f"The column to change, {treatment!r}, must be numeric and not the outcome.")
    window, baseline = periods(query, rows)
    columns = readable(model, query, rows, [treatment], notes)
    frame = complete(rows if window is None else window, columns, "rows in scope", notes)
    if len(frame) < MIN_ROWS:
        return abstain(f"Only {len(frame)} rows match the question's scope; at least {MIN_ROWS} are needed.")

    level = float(frame[treatment].mean())
    if step.kind == "relative":
        change = step.magnitude * level
        notes.append(f"The {step.magnitude:+.1%} change was applied as the same amount to every row: {change:+.4g}, that share of the mean of {treatment}.")
    elif step.kind == "absolute":
        change = step.magnitude
    elif step.kind == "set":
        change = step.magnitude - level
        notes.append(f"Setting {treatment} to {step.magnitude:g} was applied as its average change, {change:+.4g} on every row.")
    else:  # hold the column at its value in the baseline period
        if baseline is None or baseline[treatment].dropna().empty:
            return abstain(f"The question holds {treatment} at its baseline value, but gives no baseline period with rows in it.")
        change = float(baseline[treatment].mean()) - level
        notes.append(f"Holding {treatment} at its baseline level was applied as a change of {change:+.4g} on every row.")
    if change == 0:
        return Answer(task=query.task, estimate=0.0, interval=[0.0, 0.0], notes=" ".join([*notes, f"The intervention does not change {treatment}."]))

    try:
        effect = model.intervene(frame, outcome=query.outcome, column=treatment, change=change, columns=columns, **options)
    except ValueError as error:
        return abstain(f"The model could not be asked: {error}.")
    total = len(frame) if query.outcome_aggregation == "sum" else 1.0
    estimate, spread = effect.effect * total, effect.spread * total
    measure = f"the total of {query.outcome} over the {len(frame)} rows in scope" if query.outcome_aggregation == "sum" else f"the mean of {query.outcome}"
    notes.append(
        f"The estimate is the predicted change in {measure}, in its own units, for a change of {change:+.4g} in {treatment} "
        f"({effect.change_sd:+.2f} of its standard deviations), read on {effect.rows} rows. It is a total effect."
    )
    return Answer(task=query.task, estimate=estimate, interval=[estimate - 2 * spread, estimate + 2 * spread], notes=" ".join(notes))


def attribution(model, query: CausalQuery, rows: pd.DataFrame, notes: list[str], abstain, options: dict) -> Answer:
    outcome = query.outcome
    skip = {outcome, query.time.column, query.unit_column}
    named = [c for c in dict.fromkeys(query.candidate_causes) if c not in skip] or [c for c in rows.columns if c not in skip and numeric(rows, c)]
    candidates = [c for c in named if numeric(rows, c)]
    if len(candidates) < len(named):
        notes.append(f"Candidate causes left out because they are not numeric: {', '.join(c for c in named if c not in candidates)}.")
    if len(candidates) > model.max_features:
        notes.append(f"Candidate causes left out because the model reads at most {model.max_features} columns: {', '.join(candidates[model.max_features:])}.")
        candidates = candidates[: model.max_features]
    if not candidates:
        return abstain("The query leaves no numeric column to test as a cause.")
    columns = readable(model, query, rows, candidates, notes)
    window, baseline = periods(query, rows)

    if window is not None and baseline is not None:
        before, after = complete(baseline, columns, "baseline period", notes), complete(window, columns, "window", notes)
        if len(before) >= MIN_ROWS and len(after) >= 1:
            return against_baseline(model, query, before, after, candidates, columns, notes, abstain, options)
        notes.append(f"The baseline period has {len(before)} usable rows and the window {len(after)}; too few to compare the two periods.")

    if query.observed_change is None:
        return abstain("The question gives neither a baseline period to compare with nor the size of the change, so there is nothing to explain.")
    frame = complete(rows if window is None else window, columns, "rows in scope", notes)
    if len(frame) < MIN_ROWS:
        return abstain(f"Only {len(frame)} rows match the question's scope; at least {MIN_ROWS} are needed.")
    try:
        result = model.attribute(frame, outcome=outcome, change=query.observed_change, relative=True, columns=columns, **options)
    except ValueError as error:
        return abstain(f"The model could not be asked: {error}.")
    result = result[result["column"].isin(candidates)]
    ranked = [
        RankedCause(column=row.column, needed_change=float(row.needed_change) if row.reachable else None, effect_per_unit=float(row.effect_per_unit))
        for row in result.itertuples()
    ]
    notes.append(
        f"The question gives no baseline period to compare with, so this ranks the columns that can produce a {query.observed_change:+.1%} change "
        f"in {outcome} by how large a change each would need (needed_change; null when none of the tried changes reaches it). "
        "It does not say which column actually moved. Effects are total effects."
    )
    return Answer(task=query.task, ranked_causes=ranked, notes=" ".join(notes))


def against_baseline(model, query: CausalQuery, before: pd.DataFrame, after: pd.DataFrame, candidates: list[str], columns: list[str],
                     notes: list[str], abstain, options: dict) -> Answer:
    outcome = query.outcome
    level = float(before[outcome].mean())
    observed = float(after[outcome].mean()) - level
    if observed == 0:
        return abstain(f"The mean of {outcome} is the same in the window and in the baseline period, so there is no change to explain.")
    changes = {c: float(after[c].mean()) - float(before[c].mean()) for c in candidates}
    moved = {c: change for c, change in changes.items() if change != 0}
    contributions: dict[str, float] = {c: 0.0 for c in candidates}
    if moved:
        try:
            effects = model.effects(before, outcome=outcome, changes=moved, columns=columns, clip=True, **options)
        except ValueError as error:
            return abstain(f"The model could not be asked: {error}.")
        contributions.update({row.column: float(row.effect) for row in effects.itertuples()})
        cut = [row.column for row in effects.itertuples() if row.clipped]
        if cut:
            notes.append(f"The change in {', '.join(cut)} is larger than the model reads and was cut back to its limit, so its share is understated.")
    ranked = sorted(
        (RankedCause(column=c, share=contributions[c] / observed, change=changes[c], contribution=contributions[c]) for c in candidates),
        key=lambda cause: -abs(cause.share),
    )
    relative = f" ({observed / level:+.1%})" if level else ""
    notes.append(f"Compared {len(after)} rows of the window with {len(before)} rows of the baseline period: the mean of {outcome} changed by {observed:+.4g}{relative}.")
    if query.observed_change is not None and level and abs(observed / level - query.observed_change) > 0.02:
        notes.append(f"The question states a change of {query.observed_change:+.1%}; the table shows {observed / level:+.1%}.")
    notes.append(
        "Each share is the model's estimate of what that column's own change between the two periods did to the outcome, asked one column at a time "
        "on the baseline rows. Effects are total effects, so a column that acts through another shares its credit with it, and the shares need not "
        "add to 1; unexplained_share is what is left."
    )
    return Answer(task=query.task, estimate=observed, ranked_causes=ranked, unexplained_share=1.0 - sum(c.share for c in ranked), notes=" ".join(notes))


def ask(question: str, *, y: str, dictionary: str, llm: LLM, today: date | str | None = None, columns: list[str] | None = None) -> CausalQuery:
    reply = llm(SYSTEM, user_turn(question, y, dictionary, today or date.today()), query_schema())
    return parse_query(reply, columns=columns, y=y)


def narration(question: str, query: CausalQuery, answer: Answer) -> tuple[str, str]:
    return NARRATOR, f"Question: {question}\nQuery: {query.model_dump_json()}\nAnswer: {answer.model_dump_json()}"


def narrate(question: str, query: CausalQuery, answer: Answer, *, llm: LLM) -> str:
    """Turn DoKernel's answer into sentences for the user."""
    system, user = narration(question, query, answer)
    return llm(system, user, None).strip()


def run(question: str, table: pd.DataFrame, y: str, *, llm: LLM, model=None, today: date | str | None = None, **options) -> tuple[CausalQuery, Answer | None, str | None]:
    query = ask(question, y=y, dictionary=describe(table, y), llm=llm, today=today, columns=list(table.columns))
    if model is None:
        return query, None, None
    result = answer(model, query, table, **options)
    return query, result, narrate(question, query, result, llm=llm)


def selftest(llm: LLM, log=print) -> bool:
    """Run every example question through the AI model and compare the fields."""
    ok = True
    for k, example in enumerate(EXAMPLES, 1):
        columns = [line.split(":")[0].lstrip("- ") for line in example.columns.splitlines()]
        got = ask(example.question, y=example.y, dictionary=example.columns, llm=llm, today=example.today, columns=columns)
        want = example.query
        checks = {
            "task": got.task == want.task,
            "outcome": got.outcome == want.outcome,
            "treatment": got.treatment == want.treatment,
            "scope": {f.column for f in got.scope} == {f.column for f in want.scope},
            "window": (got.time.window_start, got.time.window_end) == (want.time.window_start, want.time.window_end),
            "intervention": (got.intervention is not None and (got.intervention.kind, got.intervention.magnitude) == (want.intervention.kind, want.intervention.magnitude)) if want.intervention else got.intervention is None,
        }
        failed = [name for name, passed in checks.items() if not passed]
        ok &= not failed
        log(f"[{'ok' if not failed else 'FAIL'}] example {k}: {example.question}" + (f"   mismatched: {', '.join(failed)}" if failed else ""))
        if failed:
            log("   got: " + got.model_dump_json())
    return ok
