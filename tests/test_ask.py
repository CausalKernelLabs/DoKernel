from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from dokernel import DoKernel, InterventionModel, ModelSettings, ask, hub
from dokernel.ask import Answer, CausalQuery, Edge, Filter, Intervention, TimeScope
from dokernel.ask.__main__ import main as command_line


class LinearWorld(nn.Module):
    any_width = True

    def __init__(self, weights: list[float], max_features: int = 8, bound: float = 10.0) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))
        self.weights = torch.tensor(weights, dtype=torch.float32)
        self.max_features, self.bound = max_features, bound

    def forward(self, x, shown, y, asked, shift=None):
        pushed = x if shift is None else x + shift.unsqueeze(1) * asked.unsqueeze(-1)
        return (pushed * self.weights[: x.shape[2]]).sum(dim=-1, keepdim=True)

    def mean(self, logits):
        return logits[..., 0]


def world(*weights: float, **options) -> DoKernel:
    return DoKernel(LinearWorld(list(weights), **options), device="cpu")


def plant(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    records = []
    for line in ("L4", "L5"):
        for day in pd.date_range("2026-07-01", "2026-08-31", freq="D"):
            august = day.month == 8 and line == "L4"
            temperature = rng.normal(30.0 if august else 24.0, 2.0)
            headcount = float(rng.integers(8, 14))
            records.append({
                "date": day.strftime("%Y-%m-%d"), "line": line, "shift": rng.choice(["morning", "night"]),
                "temperature": temperature, "headcount": headcount, "downtime": rng.normal(20, 4),
                "productivity": 200 - 2.5 * temperature + 1.5 * headcount + rng.normal(0, 1.5),
            })
    return pd.DataFrame(records)


def time(window=None, baseline=None, column="date", horizon=None) -> TimeScope:
    w, b, h = window or (None, None), baseline or (None, None), horizon or (None, None)
    return TimeScope(column=column, granularity="day", window_start=w[0], window_end=w[1], baseline_start=b[0], baseline_end=b[1], horizon_start=h[0], horizon_end=h[1])


def query(**fields) -> CausalQuery:
    base = dict(
        task="intervention", outcome="productivity", outcome_aggregation="mean", treatment=None, intervention=None, candidate_causes=[],
        covariates=[], observed_change=None, scope=[], time=time(), unit_column=None, exogenous=[], forbidden_edges=[],
        answer_format="effect_size", clarifications=[], paraphrase="",
    )
    return CausalQuery(**{**base, **fields})


AUGUST, JULY = ("2026-08-01", "2026-08-31"), ("2026-07-01", "2026-07-31")


class SchemaTests(unittest.TestCase):
    def test_the_schema_is_strict_enough_for_any_provider(self):
        schema = ask.query_schema()
        objects = [schema, *schema["$defs"].values()]
        self.assertEqual(sorted(schema["$defs"]), ["Edge", "Filter", "Intervention", "TimeScope"])
        for definition in objects:
            self.assertEqual(definition["type"], "object")
            self.assertIs(definition["additionalProperties"], False)
            self.assertEqual(sorted(definition["required"]), sorted(definition["properties"]))
        self.assertEqual(schema["properties"]["task"]["enum"], ["attribution", "direction", "intervention", "counterfactual", "forecast"])
        json.dumps(schema)

    def test_every_example_round_trips_through_json(self):
        self.assertEqual(len(ask.EXAMPLES), 11)
        for example in ask.EXAMPLES:
            with self.subTest(question=example.question):
                again = ask.parse_query(example.query.model_dump_json())
                self.assertEqual(again, example.query)
                self.assertEqual(ask.parse_query(json.loads(example.query.model_dump_json())), example.query)

    def test_the_examples_cover_every_task(self):
        self.assertEqual({example.query.task for example in ask.EXAMPLES}, {"attribution", "direction", "intervention", "counterfactual", "forecast"})
        self.assertEqual(ask.ANSWERED, ("intervention", "attribution"))

    def test_the_examples_cover_every_kind_of_intervention(self):
        kinds = {example.query.intervention.kind for example in ask.EXAMPLES if example.query.intervention}
        self.assertEqual(kinds, {"relative", "absolute", "set", "baseline"})

    def test_every_example_names_only_columns_of_its_own_table(self):
        for example in ask.EXAMPLES:
            with self.subTest(question=example.question):
                listed = [line.split(":")[0].lstrip("- ") for line in example.columns.splitlines()]
                self.assertEqual(len(listed), len(set(listed)))
                self.assertIn(example.y, listed)
                self.assertEqual(example.query.columns_used() - set(listed), set())
                self.assertEqual(sum("<- Y, the outcome" in line for line in example.columns.splitlines()), 1)


class PromptTests(unittest.TestCase):
    def test_the_system_text_is_fixed_and_holds_the_rules_and_examples(self):
        self.assertTrue(ask.SYSTEM.startswith(ask.RULES))
        for k, example in enumerate(ask.EXAMPLES, 1):
            self.assertIn(f"### Example {k}", ask.SYSTEM)
            self.assertIn(example.question, ask.SYSTEM)
            self.assertIn(example.query.model_dump_json(), ask.SYSTEM)

    def test_the_data_dictionary_describes_columns_without_showing_rows(self):
        table = plant()
        dictionary = ask.describe(table, "productivity")
        self.assertIn(f"rows: {len(table)}", dictionary)
        self.assertIn("- line: text, 2 distinct, e.g. L4, L5", dictionary)
        self.assertIn("- date: date,", dictionary)
        self.assertRegex(dictionary, r"- productivity: numeric, \d+ distinct, min .*<- Y, the outcome")
        self.assertEqual(len(dictionary.splitlines()), 1 + len(table.columns))
        with self.assertRaisesRegex(ValueError, "not in the table"):
            ask.describe(table, "nowhere")

    def test_the_user_turn_carries_the_date_the_dictionary_and_the_question(self):
        turn = ask.user_turn("why?", "productivity", "- a: numeric", "2026-09-21")
        self.assertEqual(turn, "Today: 2026-09-21\nY: productivity\nData dictionary:\n- a: numeric\nQuestion: why?\nQuery:")


class ParseTests(unittest.TestCase):
    def reply(self, **fields) -> str:
        return query(**fields).model_dump_json()

    def test_a_reply_in_a_code_fence_is_read(self):
        text = self.reply(treatment="temperature")
        for wrapped in (text, f"```json\n{text}\n```", f"```\n{text}\n```", f"  {text}\n"):
            self.assertEqual(ask.parse_query(wrapped).treatment, "temperature")

    def test_a_reply_that_breaks_the_schema_is_refused_with_the_field_named(self):
        data = json.loads(self.reply())
        for broken, field in (({**data, "task": "prophecy"}, "task"), ({**data, "extra": 1}, "extra"), ({k: v for k, v in data.items() if k != "scope"}, "scope")):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                ask.parse_query(json.dumps(broken))
        with self.assertRaises(ValueError):
            ask.parse_query("I could not work out a query, sorry.")

    def test_invented_columns_are_flagged_and_an_invented_outcome_replaced(self):
        columns = list(plant().columns)
        parsed = ask.parse_query(self.reply(outcome="output", covariates=["humidity", "headcount"]), columns=columns, y="productivity")
        self.assertEqual(parsed.outcome, "productivity")
        self.assertIn("humidity", parsed.clarifications[-1])
        self.assertIn("output", parsed.clarifications[-1])
        self.assertNotIn("headcount", parsed.clarifications[-1])
        self.assertEqual(ask.parse_query(self.reply(covariates=["headcount"]), columns=columns, y="productivity").clarifications, [])


class ScopeTests(unittest.TestCase):
    def test_restrictions_read_as_written(self):
        table = plant()
        cases = (
            ([Filter(column="line", op="==", value="L4")], (table["line"] == "L4")),
            ([Filter(column="line", op="!=", value="L4")], (table["line"] != "L4")),
            ([Filter(column="line", op="in", value=["L4", "L9"])], (table["line"] == "L4")),
            ([Filter(column="headcount", op="<", value=10)], (table["headcount"] < 10)),
            ([Filter(column="headcount", op=">=", value=12.0)], (table["headcount"] >= 12)),
            ([Filter(column="headcount", op="==", value="9")], (table["headcount"] == 9)),
            ([Filter(column="line", op="==", value="L4"), Filter(column="shift", op="==", value="night")], (table["line"] == "L4") & (table["shift"] == "night")),
            ([], pd.Series(True, index=table.index)),
        )
        for scope, expected in cases:
            with self.subTest(scope=scope):
                self.assertTrue((ask.in_scope(table, scope) == expected).all())

    def test_a_number_matches_text_that_holds_it(self):
        table = pd.DataFrame({"line": ["4", "5", "4"], "y": [1.0, 2.0, 3.0]})
        self.assertEqual(ask.in_scope(table, [Filter(column="line", op="==", value=4.0)]).tolist(), [True, False, True])

    def test_a_period_includes_both_of_its_days(self):
        table = plant()
        august = ask.in_period(table, "date", *AUGUST)
        self.assertEqual(int(august.sum()), 2 * 31)
        self.assertEqual(sorted(table.loc[august, "date"])[0], "2026-08-01")
        self.assertEqual(sorted(table.loc[august, "date"])[-1], "2026-08-31")
        stamped = table.assign(date=table["date"] + " 23:30:00")
        self.assertEqual(int(ask.in_period(stamped, "date", *AUGUST).sum()), 2 * 31)


class InterventionAnswerTests(unittest.TestCase):
    def ask(self, table=None, weights=(-0.6, 0.3), **fields) -> Answer:
        fields = {"treatment": "temperature", "covariates": ["headcount"], **fields}
        return world(*weights).answer(query(**fields), plant() if table is None else table)

    def test_an_absolute_change_gives_the_known_effect(self):
        table = plant()
        scale = table.std(numeric_only=True)
        got = self.ask(table, intervention=Intervention(column="temperature", kind="absolute", magnitude=2.0))
        self.assertFalse(got.abstained)
        self.assertAlmostEqual(got.estimate, -0.6 * (2.0 / scale["temperature"]) * scale["productivity"], places=3)
        self.assertAlmostEqual(got.interval[0], got.estimate, places=3)
        self.assertIn("total effect", got.notes)

    def test_relative_set_and_baseline_changes_become_one_amount(self):
        table = plant()
        l4 = table[table["line"] == "L4"]
        scope = [Filter(column="line", op="==", value="L4")]
        scale, level = l4.std(numeric_only=True), float(l4["temperature"].mean())

        def expected(change: float) -> float:
            return -0.6 * (change / scale["temperature"]) * scale["productivity"]

        relative = self.ask(table, scope=scope, intervention=Intervention(column="temperature", kind="relative", magnitude=0.05))
        self.assertAlmostEqual(relative.estimate, expected(0.05 * level), places=3)
        self.assertIn("+5.0%", relative.notes)

        fixed = self.ask(table, scope=scope, intervention=Intervention(column="temperature", kind="set", magnitude=25.0))
        self.assertAlmostEqual(fixed.estimate, expected(25.0 - level), places=3)

        august = l4[l4["date"] >= "2026-08-01"]
        july = l4[l4["date"] < "2026-08-01"]
        held = self.ask(table, scope=scope, time=time(window=AUGUST, baseline=JULY), intervention=Intervention(column="temperature", kind="baseline", magnitude=0.0))
        change = float(july["temperature"].mean() - august["temperature"].mean())
        august_scale = august.std(numeric_only=True)
        self.assertAlmostEqual(held.estimate, -0.6 * (change / august_scale["temperature"]) * august_scale["productivity"], places=3)
        self.assertGreater(held.estimate, 0)

    def test_a_sum_is_the_mean_effect_times_the_rows_in_scope(self):
        step = Intervention(column="temperature", kind="absolute", magnitude=2.0)
        mean = self.ask(intervention=step)
        total = self.ask(intervention=step, outcome_aggregation="sum")
        self.assertAlmostEqual(total.estimate, mean.estimate * len(plant()), places=2)
        self.assertIn("total of productivity", total.notes)

    def test_text_covariates_are_left_out_and_said_so(self):
        got = self.ask(covariates=["headcount", "shift"], intervention=Intervention(column="temperature", kind="absolute", magnitude=2.0))
        self.assertFalse(got.abstained)
        self.assertIn("not numeric: shift", got.notes)

    def test_structural_hints_are_reported_as_unused(self):
        got = self.ask(intervention=Intervention(column="temperature", kind="absolute", magnitude=2.0), exogenous=["date"],
                       forbidden_edges=[Edge(cause="productivity", effect="temperature")])
        self.assertIn("no hints about structure", got.notes)

    def test_what_it_abstains_on(self):
        step = Intervention(column="temperature", kind="absolute", magnitude=2.0)
        cases = (
            (dict(intervention=None), "names no intervention"),
            (dict(intervention=step, scope=[Filter(column="line", op="==", value="L9")]), "Only 0 rows"),
            (dict(intervention=Intervention(column="shift", kind="absolute", magnitude=1.0), treatment="shift"), "must be numeric"),
            (dict(intervention=Intervention(column="temperature", kind="absolute", magnitude=1e6)), "standard deviations"),
            (dict(intervention=Intervention(column="temperature", kind="baseline", magnitude=0.0)), "no baseline period"),
            (dict(intervention=step, covariates=["humidity"]), "does not have: humidity"),
            (dict(intervention=step, outcome="shift"), "not a numeric column"),
        )
        for fields, reason in cases:
            with self.subTest(reason=reason):
                got = self.ask(**fields)
                self.assertTrue(got.abstained)
                self.assertIsNone(got.estimate)
                self.assertIn(reason, got.notes)

    def test_a_change_of_nothing_is_an_effect_of_nothing(self):
        got = self.ask(intervention=Intervention(column="temperature", kind="relative", magnitude=0.0))
        self.assertEqual((got.estimate, got.abstained), (0.0, False))


class UnansweredTaskTests(unittest.TestCase):
    def test_tasks_the_model_does_not_do_are_abstained_on_not_guessed(self):
        for task in ("direction", "counterfactual", "forecast"):
            with self.subTest(task=task):
                got = world(0.5).answer(query(task=task, treatment="temperature"), plant())
                self.assertTrue(got.abstained)
                self.assertEqual(got.task, task)
                self.assertIn(f"does not answer {task} questions yet", got.notes)
                self.assertIsNone(got.estimate)
                self.assertIsNone(got.ranked_causes)

    def test_the_example_queries_of_those_tasks_abstain_too(self):
        table = pd.DataFrame({"month": ["2026-01-01"] * 12, "product": ["X"] * 12, "sales": np.arange(12.0), "price": np.arange(12.0),
                              "promo_spend": np.arange(12.0), "competitor_price": np.arange(12.0), "stockouts": np.arange(12.0)})
        forecast = next(example.query for example in ask.EXAMPLES if example.query.task == "forecast")
        self.assertTrue(world(0.1, 0.1, 0.1, 0.1).answer(forecast, table).abstained)


class AttributionAnswerTests(unittest.TestCase):
    WEIGHTS = (-0.6, 0.3)
    L4 = [Filter(column="line", op="==", value="L4")]

    def ask(self, table=None, **fields) -> Answer:
        fields = {"task": "attribution", "candidate_causes": ["temperature", "headcount"], "answer_format": "ranked_causes", **fields}
        return world(*self.WEIGHTS).answer(query(**fields), plant() if table is None else table)

    def test_against_a_baseline_each_cause_gets_its_share_of_the_observed_change(self):
        table = plant()
        l4 = table[table["line"] == "L4"]
        july, august = l4[l4["date"] < "2026-08-01"], l4[l4["date"] >= "2026-08-01"]
        scale = july.std(numeric_only=True)
        observed = float(august["productivity"].mean() - july["productivity"].mean())
        got = self.ask(table, scope=self.L4, time=time(window=AUGUST, baseline=JULY), observed_change=-0.10)

        self.assertFalse(got.abstained)
        self.assertAlmostEqual(got.estimate, observed, places=6)
        self.assertLess(observed, 0)
        causes = {cause.column: cause for cause in got.ranked_causes}
        for column, weight in zip(("temperature", "headcount"), self.WEIGHTS):
            with self.subTest(column=column):
                change = float(august[column].mean() - july[column].mean())
                contribution = weight * (change / scale[column]) * scale["productivity"]
                self.assertAlmostEqual(causes[column].change, change, places=6)
                self.assertAlmostEqual(causes[column].contribution, contribution, places=3)
                self.assertAlmostEqual(causes[column].share, contribution / observed, places=3)
                self.assertIsNone(causes[column].probability)
                self.assertIsNone(causes[column].needed_change)
        self.assertEqual(got.ranked_causes[0].column, "temperature")
        self.assertGreater(causes["temperature"].share, 0.5)
        self.assertAlmostEqual(got.unexplained_share, 1 - sum(cause.share for cause in got.ranked_causes), places=9)
        self.assertIn("Compared 31 rows of the window with 31 rows of the baseline period", got.notes)
        self.assertIn("shares need not add to 1", got.notes)

    def test_a_stated_change_that_the_table_does_not_show_is_pointed_out(self):
        got = self.ask(scope=self.L4, time=time(window=AUGUST, baseline=JULY), observed_change=-0.50)
        self.assertIn("The question states a change of -50.0%; the table shows", got.notes)
        same = self.ask(scope=self.L4, time=time(window=AUGUST, baseline=JULY), observed_change=None)
        self.assertNotIn("The question states", same.notes)

    def test_a_cause_that_did_not_change_gets_no_share(self):
        table = plant().assign(headcount=10.0)
        got = self.ask(table, scope=self.L4, time=time(window=AUGUST, baseline=JULY))
        causes = {cause.column: cause for cause in got.ranked_causes}
        self.assertEqual((causes["headcount"].change, causes["headcount"].share), (0.0, 0.0))
        self.assertNotEqual(causes["temperature"].share, 0.0)

    def test_a_change_beyond_what_the_model_reads_is_cut_back_and_said_so(self):
        table = plant()
        hot = (table["line"] == "L4") & (table["date"] >= "2026-08-01")
        table.loc[hot, "temperature"] += 500.0
        got = self.ask(table, scope=self.L4, time=time(window=AUGUST, baseline=JULY))
        self.assertFalse(got.abstained)
        self.assertIn("cut back to its limit", got.notes)

    def test_without_a_baseline_the_stated_change_is_probed_for(self):
        table = plant()
        l4 = table[table["line"] == "L4"]
        scale, mean = l4.std(numeric_only=True), float(l4["productivity"].mean())
        got = self.ask(table, scope=self.L4, observed_change=-0.01)
        self.assertFalse(got.abstained)
        self.assertIsNone(got.unexplained_share)
        self.assertIn("does not say which column actually moved", got.notes)
        causes = {cause.column: cause for cause in got.ranked_causes}
        needed = (-0.01 * mean) / (-0.6 * scale["productivity"]) * scale["temperature"]
        self.assertAlmostEqual(causes["temperature"].needed_change, needed, places=2)
        self.assertGreater(causes["temperature"].needed_change, 0)
        self.assertIsNone(causes["temperature"].share)
        self.assertEqual(got.ranked_causes[0].column, "temperature")

    def test_covariates_are_read_but_not_ranked(self):
        got = world(-0.6, 0.3).answer(query(task="attribution", candidate_causes=["temperature"], covariates=["headcount"], scope=self.L4,
                                             time=time(window=AUGUST, baseline=JULY)), plant())
        self.assertEqual([cause.column for cause in got.ranked_causes], ["temperature"])

    def test_no_named_candidates_means_every_numeric_column(self):
        got = world(-0.6, 0.3, 0.0).answer(query(task="attribution", candidate_causes=[], scope=self.L4, time=time(window=AUGUST, baseline=JULY)), plant())
        self.assertEqual({cause.column for cause in got.ranked_causes}, {"temperature", "headcount", "downtime"})

    def test_what_it_abstains_on(self):
        cases = (
            (dict(), "neither a baseline period"),
            (dict(candidate_causes=["shift"]), "no numeric column"),
            (dict(scope=[Filter(column="line", op="==", value="L9")], observed_change=-0.1), "Only 0 rows"),
            (dict(scope=self.L4, time=time(window=AUGUST, baseline=("2025-01-01", "2025-01-31"))), "too few to compare"),
        )
        for fields, reason in cases:
            with self.subTest(reason=reason):
                got = self.ask(**fields)
                self.assertTrue(got.abstained)
                self.assertIn(reason, got.notes)

    def test_too_many_candidates_are_cut_to_what_the_model_reads(self):
        model = DoKernel(LinearWorld([-0.6], max_features=1), device="cpu")
        got = model.answer(query(task="attribution", candidate_causes=["temperature", "headcount"], scope=self.L4, time=time(window=AUGUST, baseline=JULY)), plant())
        self.assertEqual([cause.column for cause in got.ranked_causes], ["temperature"])
        self.assertIn("at most 1 columns: headcount", got.notes)


class AIModelSideTests(unittest.TestCase):
    def setUp(self):
        self.sent: list[tuple[str, str, dict | None]] = []
        self.reply = query(treatment="temperature", covariates=["headcount"], intervention=Intervention(column="temperature", kind="absolute", magnitude=2.0),
                           paraphrase="Estimate the change in productivity if temperature rises by 2.").model_dump_json()

    def llm(self, system: str, user: str, schema: dict | None) -> str:
        self.sent.append((system, user, schema))
        return f"```json\n{self.reply}\n```" if schema else "  Productivity would fall a little.  "

    def test_run_translates_answers_and_narrates(self):
        table = plant()
        got_query, got_answer, sentence = ask.run("What if it gets 2 degrees hotter?", table, "productivity", llm=self.llm, model=world(-0.6, 0.3), today="2026-09-21")
        self.assertEqual(got_query.intervention.magnitude, 2.0)
        self.assertLess(got_answer.estimate, 0)
        self.assertEqual(sentence, "Productivity would fall a little.")

        (system, user, schema), (narrator, told, no_schema) = self.sent
        self.assertEqual(system, ask.SYSTEM)
        self.assertEqual(schema, ask.query_schema())
        self.assertIn("Today: 2026-09-21", user)
        self.assertIn("Question: What if it gets 2 degrees hotter?", user)
        self.assertIn("- temperature: numeric", user)
        self.assertEqual(narrator, ask.NARRATOR)
        self.assertIsNone(no_schema)
        self.assertIn(got_answer.model_dump_json(), told)

    def test_the_ai_model_never_sees_the_rows(self):
        table = plant().assign(secret=[f"customer-{i}" for i in range(len(plant()))])
        ask.run("What if it gets 2 degrees hotter?", table, "productivity", llm=self.llm, model=world(-0.6, 0.3))
        everything = " ".join(part for system, user, _ in self.sent for part in (system, user))
        shown = [name for name in table["secret"] if name in everything]
        self.assertLessEqual(len(shown), 5)
        self.assertNotIn(f"{table['temperature'].iloc[7]:.6f}", everything)

    def test_without_a_model_only_the_query_comes_back(self):
        got_query, got_answer, sentence = ask.run("What if it gets hotter?", plant(), "productivity", llm=self.llm)
        self.assertEqual((got_answer, sentence), (None, None))
        self.assertEqual(len(self.sent), 1)

    def test_answer_accepts_what_the_ai_model_returned_as_it_is(self):
        model = world(-0.6, 0.3)
        from_text = model.answer(self.reply, plant())
        from_mapping = model.answer(json.loads(self.reply), plant())
        self.assertEqual(from_text, from_mapping)
        self.assertFalse(from_text.abstained)

    def test_selftest_passes_on_perfect_replies_and_fails_on_a_wrong_one(self):
        replies = iter(example.query.model_dump_json() for example in ask.EXAMPLES)
        lines: list[str] = []
        self.assertTrue(ask.selftest(lambda system, user, schema: next(replies), log=lines.append))
        self.assertEqual(len(lines), len(ask.EXAMPLES))
        wrong = ask.EXAMPLES[2].query.model_dump_json()
        lines.clear()
        self.assertFalse(ask.selftest(lambda system, user, schema: wrong, log=lines.append))
        self.assertTrue(any(line.startswith("[FAIL]") and "mismatched" in line for line in lines))


class CommandLineTests(unittest.TestCase):
    def test_prompt_prints_the_three_parts_and_answer_runs_a_saved_query(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            plant().to_csv(folder / "plant.csv", index=False)

            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(command_line(["prompt", str(folder / "plant.csv"), "what if it gets hotter?", "--y", "productivity", "--today", "2026-09-21"]), 0)
            printed = out.getvalue()
            for part in ("===== SYSTEM =====", "===== USER =====", "===== REPLY SCHEMA (JSON Schema) =====", "Question: what if it gets hotter?", "Today: 2026-09-21"):
                self.assertIn(part, printed)
            self.assertEqual(json.loads(printed.split("===== REPLY SCHEMA (JSON Schema) =====")[1]), ask.query_schema())

            torch.manual_seed(0)
            hub.save(InterventionModel(4, ModelSettings(width=16, layers=1, heads=2, bins=41, bound=10.0)).eval(), folder / "release", model_version="0.0")
            reply = query(treatment="temperature", covariates=["headcount"], intervention=Intervention(column="temperature", kind="absolute", magnitude=2.0))
            (folder / "query.json").write_text(reply.model_dump_json())
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(command_line(["answer", str(folder / "plant.csv"), str(folder / "query.json"), "--weights", str(folder / "release"), "--device", "cpu"]), 0)
            printed_answer = Answer.model_validate_json(out.getvalue())
            self.assertEqual((printed_answer.task, printed_answer.abstained), ("intervention", False))
            self.assertTrue(np.isfinite(printed_answer.estimate))


if __name__ == "__main__":
    unittest.main()
