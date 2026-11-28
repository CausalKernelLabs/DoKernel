from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from .schema import CausalQuery, Edge, Filter, Intervention, TimeScope

# ---------------------------------------------------------------------------
# What the LLM sees about the table.
# ---------------------------------------------------------------------------


def describe(table: pd.DataFrame, y: str, samples: int = 5) -> str:
    if y not in table.columns:
        raise ValueError(f"Y column {y!r} is not in the table: {list(table.columns)}")
    lines = [f"rows: {len(table)}"]
    for column in table.columns:
        series = table[column]
        if pd.api.types.is_numeric_dtype(series):
            kind = "numeric"
            detail = f"min {series.min():g}, max {series.max():g}"
        else:
            parsed = pd.to_datetime(series.dropna().head(50).astype(str), errors="coerce", format="mixed")
            kind = "date" if pd.api.types.is_datetime64_any_dtype(series) or parsed.notna().mean() > 0.8 else "text"
            values = series.dropna().astype(str).unique()[:samples]
            detail = "e.g. " + ", ".join(values)
        tag = "   <- Y, the outcome" if column == y else ""
        lines.append(f"- {column}: {kind}, {series.nunique()} distinct, {detail}{tag}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Prompt: what the foundation model can do, the rules, and worked examples.
# ---------------------------------------------------------------------------

RULES = """You translate a user's question about a table into a query for a causal foundation model. The table can come from any field: business, finance, science, medicine, engineering.

The foundation model takes a table whose columns are named, one column designated as the outcome Y, and a query in the CausalQuery schema. It can:
- attribution: rank which columns caused an observed change in the outcome within a scope and time window, against a baseline period
- direction: decide whether a column causes the outcome or the reverse
- intervention: estimate the effect on the outcome of a do-operation on a treatment column
- counterfactual: estimate what the outcome would have been under a different treatment value for the rows in scope
- forecast: estimate the expected outcome in a future period from the causal structure it learns

Rules:
1. Use only column names from the data dictionary, spelled exactly. Never invent a column. If the question refers to something with no column, leave it out and say so in clarifications.
2. The outcome is Y unless the question clearly asks about another column; then use that column and say so in clarifications.
3. Resolve relative periods ("last month", "Q2", "the 3rd month of the year") into ISO dates using today's date. The period the question asks about goes in window_start/window_end; the period an observed change is compared with goes in baseline_*; a forecast's target period goes in horizon_*.
4. Express "what if" questions as an Intervention: relative for percentages (2% is 0.02), absolute for amounts, set for a fixed value, baseline to undo a change. Reductions are negative.
5. Restrictions such as "line 4", "product X", "customers under 30", "well W-12" go in scope, matched to the column whose sample values fit.
6. For attribution, list every column that could plausibly cause the outcome as a candidate, excluding identifiers, time and the outcome itself. The model decides; do not pre-filter.
7. covariates are columns the model may adjust for; exogenous are columns nothing in the table causes.
8. forbidden_edges are edges the domain rules out, for example the outcome does not cause a lever that someone sets (a price, an ad budget, a dose, a temperature set-point).
9. observed_change is the change the question states as a fraction, negative for reductions, null when none is stated.
10. clarifications lists every assumption the user should confirm. paraphrase restates the question in one sentence.

Examples follow. Each shows today's date, the data dictionary, the question and the query."""


@dataclass(frozen=True)
class Example:
    today: str
    y: str
    columns: str
    question: str
    query: CausalQuery


def _time(column: str | None = None, granularity: str = "row", window: tuple[str, str] | None = None, baseline: tuple[str, str] | None = None, horizon: tuple[str, str] | None = None) -> TimeScope:
    w, b, h = window or (None, None), baseline or (None, None), horizon or (None, None)
    return TimeScope(column=column, granularity=granularity, window_start=w[0], window_end=w[1], baseline_start=b[0], baseline_end=b[1], horizon_start=h[0], horizon_end=h[1])


EXAMPLES: tuple[Example, ...] = (
    Example(  # manufacturing
        today="2026-09-21",
        y="productivity",
        columns="- date: date, daily\n- line: text, e.g. L1, L2, L3, L4, L5, L6\n- shift: text, e.g. morning, evening, night\n- productivity: numeric, units per hour   <- Y, the outcome\n- downtime_min: numeric\n- headcount: numeric\n- defect_rate: numeric\n- ambient_temp: numeric\n- material_batch: text",
        question="What caused the 10% reduction in productivity in line 4 last month?",
        query=CausalQuery(
            task="attribution", outcome="productivity", outcome_aggregation="mean", treatment=None, intervention=None,
            candidate_causes=["downtime_min", "headcount", "defect_rate", "ambient_temp", "material_batch"], covariates=["shift"],
            observed_change=-0.10, scope=[Filter(column="line", op="==", value="L4")],
            time=_time("date", "day", window=("2026-08-01", "2026-08-31"), baseline=("2026-07-01", "2026-07-31")),
            unit_column="line", exogenous=["date", "ambient_temp"], forbidden_edges=[], answer_format="ranked_causes",
            clarifications=["Took 'line 4' to be the value L4 in column line", "Took 'last month' to be August 2026, compared with July 2026"],
            paraphrase="Rank the causes of the 10% fall in mean productivity on line L4 in August 2026 relative to July 2026.",
        ),
    ),
    Example(  # sales forecast
        today="2026-09-21",
        y="sales",
        columns="- month: date, monthly\n- product: text, e.g. A, B, X\n- sales: numeric   <- Y, the outcome\n- price: numeric\n- promo_spend: numeric\n- competitor_price: numeric\n- stockouts: numeric",
        question="What is the expected sales of product X in the 3rd month of the year?",
        query=CausalQuery(
            task="forecast", outcome="sales", outcome_aggregation="sum", treatment=None, intervention=None, candidate_causes=[],
            covariates=["price", "promo_spend", "competitor_price", "stockouts"], observed_change=None,
            scope=[Filter(column="product", op="==", value="X")], time=_time("month", "month", horizon=("2027-03-01", "2027-03-31")),
            unit_column="product", exogenous=["month", "competitor_price"], forbidden_edges=[], answer_format="expected_value",
            clarifications=["Took 'the 3rd month of the year' to be March 2027, the next March after today; say if you meant March 2026", "Price, promotion and competitor price are assumed to stay at their latest values"],
            paraphrase="Forecast total sales of product X for March 2027.",
        ),
    ),
    Example(  # marketing
        today="2026-09-21",
        y="revenue",
        columns="- week: date, weekly\n- ad_spend: numeric\n- impressions: numeric\n- web_visits: numeric\n- discount_rate: numeric\n- revenue: numeric   <- Y, the outcome",
        question="What is the expected effect of increasing the ad spend by 2%?",
        query=CausalQuery(
            task="intervention", outcome="revenue", outcome_aggregation="sum", treatment="ad_spend",
            intervention=Intervention(column="ad_spend", kind="relative", magnitude=0.02), candidate_causes=[],
            covariates=["impressions", "web_visits", "discount_rate"], observed_change=None, scope=[], time=_time("week", "week"),
            unit_column=None, exogenous=["week"], forbidden_edges=[Edge(cause="revenue", effect="ad_spend")], answer_format="effect_size",
            clarifications=["No period stated, so the effect is estimated over the whole table", "Assumed the 2% increase applies every week"],
            paraphrase="Estimate the change in weekly revenue if ad spend is raised by 2%.",
        ),
    ),
    Example(  # finance
        today="2026-09-21",
        y="portfolio_return",
        columns="- date: date, daily\n- portfolio_return: numeric   <- Y, the outcome\n- rate_10y: numeric\n- vix: numeric\n- oil_price: numeric\n- usd_index: numeric\n- equity_weight: numeric",
        question="What drove the drawdown in the portfolio in Q2?",
        query=CausalQuery(
            task="attribution", outcome="portfolio_return", outcome_aggregation="mean", treatment=None, intervention=None,
            candidate_causes=["rate_10y", "vix", "oil_price", "usd_index", "equity_weight"], covariates=[], observed_change=None, scope=[],
            time=_time("date", "day", window=("2026-04-01", "2026-06-30"), baseline=("2026-01-01", "2026-03-31")),
            unit_column=None, exogenous=["date", "rate_10y", "vix", "oil_price", "usd_index"], forbidden_edges=[], answer_format="ranked_causes",
            clarifications=["Took Q2 to be April to June 2026, compared with January to March 2026", "The question gives no size for the drawdown"],
            paraphrase="Rank the drivers of the fall in mean daily portfolio return in Q2 2026 relative to Q1 2026.",
        ),
    ),
    Example(  # banking
        today="2026-09-21",
        y="defaulted",
        columns="- quarter: date, quarterly\n- customer_id: text\n- age: numeric\n- income: numeric\n- credit_limit: numeric\n- utilization: numeric\n- defaulted: numeric, 0 or 1   <- Y, the outcome",
        question="If we raise credit limits by 5% for customers under 30, what happens to the default rate?",
        query=CausalQuery(
            task="intervention", outcome="defaulted", outcome_aggregation="rate", treatment="credit_limit",
            intervention=Intervention(column="credit_limit", kind="relative", magnitude=0.05), candidate_causes=[],
            covariates=["income", "utilization", "age"], observed_change=None, scope=[Filter(column="age", op="<", value=30)],
            time=_time("quarter", "quarter"), unit_column="customer_id", exogenous=["quarter", "customer_id", "age"],
            forbidden_edges=[Edge(cause="defaulted", effect="credit_limit")], answer_format="effect_size",
            clarifications=["Default rate taken as the mean of defaulted (0 or 1) over customers under 30"],
            paraphrase="Estimate the change in the default rate among customers under 30 if their credit limits rise by 5%.",
        ),
    ),
    Example(  # insurance, intervention
        today="2026-09-21",
        y="renewed",
        columns="- policy_id: text\n- region: text, e.g. North, South, East, West\n- premium: numeric\n- claim_frequency: numeric\n- claim_severity: numeric\n- tenure_years: numeric\n- renewed: numeric, 0 or 1   <- Y, the outcome",
        question="What is the expected effect of a 3% premium increase on the renewal rate in the North region?",
        query=CausalQuery(
            task="intervention", outcome="renewed", outcome_aggregation="rate", treatment="premium",
            intervention=Intervention(column="premium", kind="relative", magnitude=0.03), candidate_causes=[],
            covariates=["claim_frequency", "claim_severity", "tenure_years"], observed_change=None,
            scope=[Filter(column="region", op="==", value="North")], time=_time(), unit_column="policy_id", exogenous=["policy_id", "region"],
            forbidden_edges=[Edge(cause="renewed", effect="premium")], answer_format="effect_size",
            clarifications=["The table has no time column, so the effect is estimated across all policies in the North region"],
            paraphrase="Estimate the change in the renewal rate for North-region policies if premiums rise by 3%.",
        ),
    ),
    Example(  # insurance, direction
        today="2026-09-21",
        y="premium",
        columns="- policy_id: text\n- region: text, e.g. North, South, East, West\n- premium: numeric   <- Y, the outcome\n- claim_frequency: numeric\n- claim_severity: numeric\n- tenure_years: numeric\n- renewed: numeric, 0 or 1",
        question="Does claim frequency drive premium, or is it the other way round?",
        query=CausalQuery(
            task="direction", outcome="premium", outcome_aggregation="mean", treatment="claim_frequency", intervention=None, candidate_causes=[],
            covariates=["claim_severity", "tenure_years", "region"], observed_change=None, scope=[], time=_time(), unit_column="policy_id",
            exogenous=["policy_id", "region"], forbidden_edges=[], answer_format="direction_probability", clarifications=[],
            paraphrase="Decide whether claim frequency causes premium or premium causes claim frequency.",
        ),
    ),
    Example(  # retail, counterfactual
        today="2026-09-21",
        y="units_sold",
        columns="- date: date, daily\n- store: text\n- product: text, e.g. A, B, C\n- price: numeric\n- promo: numeric, 0 or 1\n- units_sold: numeric   <- Y, the outcome",
        question="Would we have sold more of product B in June if we had not raised its price?",
        query=CausalQuery(
            task="counterfactual", outcome="units_sold", outcome_aggregation="sum", treatment="price",
            intervention=Intervention(column="price", kind="baseline", magnitude=0.0), candidate_causes=[], covariates=["promo", "store"],
            observed_change=None, scope=[Filter(column="product", op="==", value="B")],
            time=_time("date", "day", window=("2026-06-01", "2026-06-30"), baseline=("2026-05-01", "2026-05-31")),
            unit_column="product", exogenous=["date", "store"], forbidden_edges=[Edge(cause="units_sold", effect="price")],
            answer_format="counterfactual_value",
            clarifications=["Took 'not raised' to mean the price held at its May 2026 level", "Took June to be June 2026"],
            paraphrase="Estimate June 2026 unit sales of product B had its price stayed at the May 2026 level.",
        ),
    ),
    Example(  # biotech, a set value
        today="2026-09-21",
        y="titer",
        columns="- batch_id: text\n- cell_line: text, e.g. CHO-K1, CHO-S, HEK293\n- temperature_c: numeric\n- ph: numeric\n- dissolved_oxygen: numeric\n- feed_rate: numeric\n- seed_density: numeric\n- titer: numeric, grams per litre   <- Y, the outcome",
        question="How would titer change for the CHO-K1 batches if we ran them at 33 degrees?",
        query=CausalQuery(
            task="intervention", outcome="titer", outcome_aggregation="mean", treatment="temperature_c",
            intervention=Intervention(column="temperature_c", kind="set", magnitude=33.0), candidate_causes=[],
            covariates=["ph", "dissolved_oxygen", "feed_rate", "seed_density"], observed_change=None,
            scope=[Filter(column="cell_line", op="==", value="CHO-K1")], time=_time(), unit_column="batch_id",
            exogenous=["batch_id", "cell_line"], forbidden_edges=[Edge(cause="titer", effect="temperature_c")], answer_format="effect_size",
            clarifications=["Took '33 degrees' to be temperature_c set to 33 for every CHO-K1 batch", "The table has no time column, so the effect is estimated across all CHO-K1 batches"],
            paraphrase="Estimate the change in mean titer of CHO-K1 batches if temperature_c is set to 33.",
        ),
    ),
    Example(  # oil and gas
        today="2026-09-21",
        y="oil_rate",
        columns="- date: date, daily\n- well: text, e.g. W-07, W-12, W-15\n- oil_rate: numeric, barrels per day   <- Y, the outcome\n- choke_size: numeric\n- tubing_pressure: numeric\n- water_cut: numeric\n- gas_lift_rate: numeric\n- downtime_hours: numeric",
        question="Why did oil production from well W-12 drop 15% over the last two weeks?",
        query=CausalQuery(
            task="attribution", outcome="oil_rate", outcome_aggregation="mean", treatment=None, intervention=None,
            candidate_causes=["choke_size", "tubing_pressure", "water_cut", "gas_lift_rate", "downtime_hours"], covariates=[],
            observed_change=-0.15, scope=[Filter(column="well", op="==", value="W-12")],
            time=_time("date", "day", window=("2026-09-07", "2026-09-20"), baseline=("2026-08-24", "2026-09-06")),
            unit_column="well", exogenous=["date"],
            forbidden_edges=[Edge(cause="oil_rate", effect="choke_size"), Edge(cause="oil_rate", effect="gas_lift_rate")], answer_format="ranked_causes",
            clarifications=["Took 'the last two weeks' to be 7 to 20 September 2026, compared with the two weeks before, 24 August to 6 September 2026", "Took oil production to be the mean daily oil_rate"],
            paraphrase="Rank the causes of the 15% fall in the mean daily oil rate of well W-12 from 7 to 20 September 2026 relative to the two weeks before.",
        ),
    ),
    Example(  # healthcare, an absolute change
        today="2026-09-21",
        y="systolic_bp",
        columns="- patient_id: text\n- age: numeric\n- weight_kg: numeric\n- baseline_bp: numeric\n- dose_mg: numeric\n- adherence: numeric\n- systolic_bp: numeric, at follow-up   <- Y, the outcome",
        question="What would happen to systolic blood pressure in patients over 65 if the dose went up by 10 mg?",
        query=CausalQuery(
            task="intervention", outcome="systolic_bp", outcome_aggregation="mean", treatment="dose_mg",
            intervention=Intervention(column="dose_mg", kind="absolute", magnitude=10.0), candidate_causes=[],
            covariates=["age", "weight_kg", "baseline_bp", "adherence"], observed_change=None, scope=[Filter(column="age", op=">", value=65)],
            time=_time(), unit_column="patient_id", exogenous=["patient_id", "age"],
            forbidden_edges=[Edge(cause="systolic_bp", effect="dose_mg")], answer_format="effect_size",
            clarifications=["Took 'over 65' to be age above 65, not including 65", "The table has no time column, so the effect is estimated across all patients over 65"],
            paraphrase="Estimate the change in mean follow-up systolic blood pressure among patients over 65 if dose_mg rises by 10.",
        ),
    ),
)


def _render_example(k: int, example: Example) -> str:
    return (
        f"### Example {k}\nToday: {example.today}\nY: {example.y}\nData dictionary:\n{example.columns}\n"
        f"Question: {example.question}\nQuery: {example.query.model_dump_json()}"
    )


SYSTEM = RULES + "\n\n" + "\n\n".join(_render_example(k, e) for k, e in enumerate(EXAMPLES, 1))


def user_turn(question: str, y: str, dictionary: str, today: date | str) -> str:
    return f"Today: {today}\nY: {y}\nData dictionary:\n{dictionary}\nQuestion: {question}\nQuery:"
