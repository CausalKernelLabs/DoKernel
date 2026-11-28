from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Task = Literal["attribution", "direction", "intervention", "counterfactual", "forecast"]
Aggregation = Literal["none", "sum", "mean", "count", "rate"]
AnswerFormat = Literal["ranked_causes", "direction_probability", "effect_size", "counterfactual_value", "expected_value"]

ANSWERED: tuple[str, ...] = ("intervention", "attribution")  # the tasks the released model answers


class Strict(BaseModel):
    """A part of the query: every field is required and none may be added, which
    is what the strict structured-output modes of AI providers expect."""

    model_config = ConfigDict(extra="forbid")


class Filter(Strict):
    """A row restriction such as line == L4 or age < 30."""

    column: str
    op: Literal["==", "!=", ">", "<", ">=", "<=", "in"]
    value: str | float | list[str]


class TimeScope(Strict):
    column: str | None = Field(description="The time column, null when the table has none.")
    granularity: Literal["row", "hour", "day", "week", "month", "quarter", "year"]
    window_start: str | None = Field(description="ISO date. The period the question asks about.")
    window_end: str | None
    baseline_start: str | None = Field(description="ISO date. The period an observed change is compared with.")
    baseline_end: str | None
    horizon_start: str | None = Field(description="ISO date. The future period a forecast targets.")
    horizon_end: str | None


class Intervention(Strict):
    """A column do-operation."""

    column: str
    kind: Literal["relative", "absolute", "set", "baseline"] = Field(
        description="relative: fraction of the current value (+2% is 0.02). absolute: same units as the column. "
        "set: fix the column to magnitude. baseline: hold the column at its value in the baseline period (magnitude 0)."
    )
    magnitude: float


class Edge(Strict):
    cause: str
    effect: str


class CausalQuery(Strict):
    task: Task
    outcome: str = Field(description="Y unless the question clearly asks about another column.")
    outcome_aggregation: Aggregation
    treatment: str | None = Field(description="The lever for intervention, counterfactual and direction tasks.")
    intervention: Intervention | None
    candidate_causes: list[str] = Field(description="Attribution: columns the model should test as causes of the outcome.")
    covariates: list[str] = Field(description="Columns the model may adjust for. Not the treatment or the outcome.")
    observed_change: float | None = Field(description="The change the question states, as a fraction. Negative for reductions.")
    scope: list[Filter]
    time: TimeScope
    unit_column: str | None = Field(description="Column identifying the unit of analysis: line, product, customer, policy.")
    exogenous: list[str] = Field(description="Columns nothing in the table causes: time, identifiers, external conditions.")
    forbidden_edges: list[Edge] = Field(description="Edges the domain rules out, e.g. the outcome does not cause a lever the business sets.")
    answer_format: AnswerFormat
    clarifications: list[str] = Field(description="Every assumption made that the user should confirm.")
    paraphrase: str = Field(description="One sentence restating the question as understood.")

    def columns_used(self) -> set[str]:
        used = {self.outcome, *self.candidate_causes, *self.covariates, *self.exogenous}
        used |= {f.column for f in self.scope} | {e.cause for e in self.forbidden_edges} | {e.effect for e in self.forbidden_edges}
        for column in (self.treatment, self.unit_column, self.time.column, self.intervention.column if self.intervention else None):
            if column:
                used.add(column)
        return used


def query_schema() -> dict[str, Any]:
    """The JSON Schema of a CausalQuery: what to hand an AI model as the shape its reply must have."""
    return CausalQuery.model_json_schema()

class RankedCause(BaseModel):
    column: str
    share: float | None = Field(default=None, description="With a baseline period: the share of the outcome's observed change that this column's own change accounts for. May be negative, and the shares need not add to 1.")
    change: float | None = Field(default=None, description="With a baseline period: how much this column itself changed between the baseline and the window, in its own units.")
    contribution: float | None = Field(default=None, description="With a baseline period: the move of the outcome that this column's change accounts for, in the outcome's units.")
    needed_change: float | None = Field(default=None, description="Without a baseline period: the change in this column, in its own units, that would produce the stated change in the outcome. Null when no tried change reaches it.")
    effect_per_unit: float | None = Field(default=None, description="The outcome's move per unit of this column.")
    probability: float | None = Field(default=None, description="P(column causes the outcome). The released model does not give one, so this is null.")


class Answer(BaseModel):
    task: Task
    estimate: float | None = Field(default=None, description="Intervention: the predicted change in the outcome. Attribution with a baseline period: the outcome's observed change between the periods.")
    interval: list[float] | None = Field(default=None, description="A band around the estimate: two standard deviations of the answers across repeated draws of the rows. Not a confidence interval.")
    ranked_causes: list[RankedCause] | None = None
    unexplained_share: float | None = Field(default=None, description="Attribution with a baseline period: the share of the observed change that the candidate causes do not account for.")
    direction_probability: float | None = None
    abstained: bool = False
    notes: str = ""
