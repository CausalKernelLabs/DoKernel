from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from dokernel.app import Refused, Session
from dokernel.app.session import decimals, letter, step
from tests.app_fixtures import WEIGHTS, plant, session, world, write


class Case(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)


class OpenTests(Case):
    def test_a_table_is_described_column_by_column(self):
        described = session(self.folder).describe()
        self.assertEqual(described["file"]["name"], "plant.csv")
        self.assertEqual((described["file"]["rows"], described["file"]["columns"]), (120, 6))
        self.assertEqual(described["outcome"], "breakdowns")
        kinds = {c["name"]: c["kind"] for c in described["columns"]}
        self.assertEqual(kinds, {"machine": "text", "heat": "cause", "load": "cause", "age": "cause", "site": "text", "breakdowns": "outcome"})
        self.assertEqual([c["letter"] for c in described["columns"]], list("ABCDEF"))
        heat = described["columns"][1]
        self.assertEqual(heat["decimals"], 1)
        self.assertLess(heat["min"], heat["mean"])
        self.assertLess(heat["mean"], heat["max"])
        json.dumps(described)

    def test_the_outcome_can_be_named(self):
        made = session(self.folder, opened=False)
        self.assertEqual(made.open(write(self.folder), outcome="age")["outcome"], "age")
        for outcome, complaint in (("nothing", "no column"), ("site", "not numeric")):
            with self.assertRaisesRegex(Refused, complaint):
                made.open(write(self.folder), outcome=outcome)
        with self.assertRaisesRegex(Refused, "cannot open"):
            made.open(self.folder / "absent.csv")

    def test_rows_come_in_slices_that_json_can_hold(self):
        frame = plant()
        frame.loc[2, "load"] = np.nan
        made = session(self.folder, opened=False)
        made.open(write(self.folder, frame))
        part = made.rows(1, 3)
        self.assertEqual((part["start"], part["total"], len(part["rows"])), (1, 120, 3))
        self.assertEqual(part["rows"][0][0], "M-001")
        self.assertIsNone(part["rows"][1][2])
        json.dumps(part)

    def test_nothing_is_open_at_first(self):
        made = session(self.folder, opened=False)
        self.assertIsNone(made.describe()["file"])
        with self.assertRaisesRegex(Refused, "no file is open"):
            made.influence()

    def test_the_state_is_kept_between_sessions(self):
        first = session(self.folder)
        first.suppress("age")
        first.do("heat", 62.0)
        again = Session(world(), folder=self.folder / "home")
        self.assertEqual((again.state["suppressed"], again.state["treatment"], again.state["value"]), (["age"], "heat", 62.0))
        self.assertEqual(again.describe()["file"]["rows"], 120)

    def test_a_dropped_file_is_saved_and_opened(self):
        made = session(self.folder, opened=False)
        described = made.upload("../elsewhere/plant.csv", plant(30).to_csv(index=False).encode())
        self.assertEqual(described["file"]["rows"], 30)
        self.assertEqual(Path(described["file"]["path"]).parent, (self.folder / "home" / "files").resolve())
        with self.assertRaisesRegex(Refused, "only CSV"):
            made.upload("plant.xlsx", b"")

    def test_columns_are_found_by_name_letter_or_range(self):
        made = session(self.folder)
        for key in ("heat", "HEAT", "B", "b", "B:B"):
            self.assertEqual(made.find(key), "heat")
        with self.assertRaisesRegex(Refused, "no column"):
            made.find("B:C")

    def test_small_helpers(self):
        self.assertEqual([letter(k) for k in (0, 25, 26, 27, 701, 702)], ["A", "Z", "AA", "AB", "ZZ", "AAA"])
        self.assertEqual([decimals(np.array(v)) for v in ([1.0, 2.0], [1.5, 2.0], [1.25], [1.234567])], [0, 1, 2, 2])
        self.assertEqual((step(165, 195, 0), step(8, 16, 1), step(0, 5000, 0)), (1.0, 0.1, 50.0))


class InfluenceTests(Case):
    def test_each_column_gets_its_effect_or_the_reason_it_has_none(self):
        made = session(self.folder)
        answer = made.influence()
        by_name = {c["name"]: c for c in answer["columns"]}
        self.assertEqual(list(by_name), ["machine", "heat", "load", "age", "site"])
        for name in ("heat", "load"):
            self.assertEqual(by_name[name]["state"], "ok")
            self.assertAlmostEqual(by_name[name]["effect_sd"], WEIGHTS[name], delta=0.05)
        self.assertEqual(by_name["site"]["state"], "abstain")
        self.assertIn("text column", by_name["site"]["reason"])
        json.dumps(answer)

    def test_a_column_whose_two_answers_are_close_abstains_as_do_does(self):
        made = session(self.folder)  # in this world a push of age and a push of the outcome get the same answer
        age = {c["name"]: c for c in made.influence()["columns"]}["age"]
        self.assertEqual(age["state"], "abstain")
        self.assertNotIn("effect", age)
        self.assertEqual(age["reason"], made.do("age", 5.0)["abstain"])  # the same two answers, the same words
        self.assertIn("cannot tell if age moves breakdowns or breakdowns moves age", age["reason"])

    def test_scores_kept_under_older_rules_are_made_again(self):
        made = session(self.folder)
        made.influence()
        cache = made.folder / "influence.json"
        kept = json.loads(cache.read_text())
        self.assertEqual(kept["stamp"][-1], 2)
        kept["stamp"] = kept["stamp"][:-1]  # as a file from before a column could abstain for its two answers
        kept["scores"]["age"] = {"state": "ok", "effect": 1.0, "spread": 0.0, "effect_sd": 1.0, "spread_sd": 0.0}
        cache.write_text(json.dumps(kept))
        self.assertEqual({c["name"]: c["state"] for c in made.influence()["columns"]}["age"], "abstain")

    def test_it_is_computed_once_until_something_changes(self):
        made = session(self.folder)
        made.influence()
        calls = made.model.model.calls
        made.influence()
        self.assertEqual(made.model.model.calls, calls)
        made.suppress("age")
        answer = made.influence()
        self.assertGreater(made.model.model.calls, calls)
        self.assertEqual({c["name"]: c["state"] for c in answer["columns"]}["age"], "off")
        self.assertEqual([c["name"] for c in made.influence("load")["columns"]], ["load"])

    def test_a_table_too_small_to_ask_abstains(self):
        made = session(self.folder, opened=False)
        made.open(write(self.folder, plant(6)))
        states = {c["name"]: c for c in made.influence()["columns"]}
        self.assertEqual(states["heat"]["state"], "abstain")
        self.assertIn("at least 10", states["heat"]["reason"])


class DoTests(Case):
    def test_setting_a_column_gives_the_known_effect(self):
        made = session(self.folder)
        frame = plant()
        value = float(frame["heat"].mean() + frame["heat"].std())
        answer = made.do("heat", value, rows=[0, 1, 2])
        self.assertNotIn("abstain", answer)
        expected_sd = WEIGHTS["heat"] * 1.0
        self.assertAlmostEqual(answer["change"] / frame["breakdowns"].std(), expected_sd, delta=0.15)
        self.assertAlmostEqual(answer["expected"], answer["observed"] + answer["change"])
        self.assertAlmostEqual(answer["observed"], float(frame["breakdowns"].mean()))
        self.assertLessEqual(answer["band"][0], answer["expected"])
        self.assertEqual(answer["columns_read"], ["heat", "load", "age"])
        self.assertEqual(sorted(answer["per_row"]), ["0", "1", "2"])
        self.assertEqual(len(answer["curves"]["x"]), len(answer["curves"]["after"]))
        self.assertAlmostEqual(sum(answer["curves"]["after"]), 1.0, places=3)
        self.assertEqual((made.state["treatment"], made.state["value"]), ("heat", value))
        json.dumps(answer)

    def test_a_quick_answer_skips_the_extras_and_is_not_saved(self):
        made = session(self.folder)
        answer = made.do("heat", 62.0, quick=True, rows=[0])
        self.assertTrue(answer["quick"])
        self.assertIsNone(answer["band"])
        self.assertIsNone(answer["curves"])
        self.assertIsNone(answer["per_row"])
        self.assertIsNone(made.state["treatment"])

    def test_a_suppressed_column_is_not_read(self):
        made = session(self.folder)
        made.suppress("load")
        self.assertEqual(made.do("heat", 62.0)["columns_read"], ["heat", "age"])
        answer = made.do("load", 200.0)
        self.assertTrue(answer["restored"])
        self.assertEqual(answer["columns_read"], ["heat", "load", "age"])
        self.assertEqual(made.state["suppressed"], [])

    def test_two_close_answers_abstain_and_a_quick_answer_follows_the_last_full_one(self):
        made = session(self.folder)  # in this world a push of age and a push of the outcome get the same answer: 0.1 for each standard deviation
        self.assertNotIn("abstain", made.do("age", 5.0, quick=True))  # a quick answer asks nothing more of the model
        answer = made.do("age", 5.0)
        self.assertIn("cannot tell if age moves breakdowns or breakdowns moves age", answer["abstain"])
        self.assertIn("(0.20 and 0.20 standard deviations)", answer["abstain"])
        self.assertNotIn("expected", answer)
        self.assertIsNone(made.state["treatment"])
        self.assertIn("cannot tell", made.do("age", 6.0, quick=True)["abstain"])  # as the last full answer for the column
        passes = made.model.model.calls
        self.assertIn("cannot tell", made.do("age", 7.0)["abstain"])
        self.assertEqual(made.model.model.calls, passes)  # the two answers do not depend on the value: they are kept
        made.suppress("load")  # another set of columns is another question: it is asked again
        made.do("age", 7.0)
        self.assertGreater(made.model.model.calls, passes)
        self.assertNotIn("abstain", made.do("heat", 62.0))  # 1.6 against the outcome's 0.8: not close

    def test_rows_with_gaps_are_left_out_and_counted(self):
        frame = plant()
        frame.loc[[3, 4], "load"] = np.nan
        made = session(self.folder, opened=False)
        made.open(write(self.folder, frame))
        answer = made.do("heat", 62.0, rows=[2, 3, 5])
        self.assertEqual(answer["left_out"], 2)
        self.assertEqual(sorted(answer["per_row"]), ["2", "5"])

    def test_what_cannot_be_asked_abstains_with_the_reason(self):
        made = session(self.folder)
        for column, value, reason in (("site", 1.0, "text column"), ("heat", 1e6, "outside the data")):
            with self.subTest(column=column):
                answer = made.do(column, value)
                self.assertIn(reason, answer["abstain"])
                self.assertNotIn("expected", answer)
                self.assertIsNone(made.state["treatment"])
        small = Session(world(), folder=self.folder / "small")
        small.open(write(self.folder, plant(6), "small.csv"))
        self.assertIn("at least 10", small.do("heat", float(plant(6)["heat"].mean()))["abstain"])

    def test_what_makes_no_sense_is_refused(self):
        made = session(self.folder)
        for column, value, complaint in (("breakdowns", 1.0, "is the outcome"), ("nothing", 1.0, "no column"), ("heat", "warm", "not a number")):
            with self.assertRaisesRegex(Refused, complaint):
                made.do(column, value)
        with self.assertRaisesRegex(Refused, "text column"):
            made.suppress("site")

    def test_suppress_restore_and_reset(self):
        made = session(self.folder)
        made.do("heat", 62.0)
        self.assertTrue(made.suppress("B")["changed"])
        self.assertFalse(made.suppress("heat")["changed"])
        self.assertIsNone(made.state["treatment"])
        self.assertTrue(made.restore("heat")["changed"])
        self.assertFalse(made.restore("heat")["changed"])
        made.suppress("age")
        self.assertEqual(made.reset()["suppressed"], [])


if __name__ == "__main__":
    unittest.main()


class ExplainTests(Case):
    def shifted(self):
        frame = plant()
        frame.loc[100:, "heat"] += 8.0
        frame.loc[100:, "load"] += 30.0
        frame.loc[100:, "breakdowns"] += 2.5
        made = session(self.folder, opened=False)
        made.open(write(self.folder, frame))
        return made, frame

    def test_each_column_gets_its_part_of_the_change(self):
        made, frame = self.shifted()
        answer = made.explain(100, 119)
        self.assertNotIn("abstain", answer)
        before, after = frame.iloc[:100], frame.iloc[100:]
        self.assertEqual((answer["first"], answer["last"], answer["rows"], answer["baseline_rows"]), (100, 119, 20, 100))
        self.assertAlmostEqual(answer["baseline"], float(before["breakdowns"].mean()))
        self.assertAlmostEqual(answer["observed"], float(after["breakdowns"].mean()))
        self.assertAlmostEqual(answer["change"], answer["observed"] - answer["baseline"])
        self.assertAlmostEqual(answer["relative"], answer["change"] / answer["baseline"])
        self.assertGreater(answer["noise"], 0)
        parts = {part["name"]: part for part in answer["columns"]}
        self.assertEqual(list(parts), ["machine", "heat", "load", "age", "site"])
        self.assertEqual([parts[name]["state"] for name in parts], ["abstain", "ok", "ok", "ok", "abstain"])
        scale = float(before["breakdowns"].std())
        for name in ("heat", "load"):
            move = float(after[name].mean() - before[name].mean())
            known = WEIGHTS[name] * move / float(before[name].std()) * scale
            self.assertAlmostEqual(parts[name]["move"], move)
            self.assertAlmostEqual(parts[name]["effect"], known, delta=0.15 * abs(known))
            self.assertAlmostEqual(parts[name]["share"], parts[name]["effect"] / answer["change"])
        self.assertGreater(parts["heat"]["effect"], 0)
        self.assertLess(parts["load"]["effect"], 0)
        self.assertAlmostEqual(answer["explained"], sum(parts[name]["effect"] for name in ("heat", "load", "age")))
        self.assertAlmostEqual(answer["rest"], answer["change"] - answer["explained"])
        self.assertEqual(made.explain(119, 100)["first"], 100)
        json.dumps(answer)

    def test_a_suppressed_column_is_not_probed(self):
        made, _ = self.shifted()
        made.suppress("load")
        parts = {part["name"]: part for part in made.explain(100, 119)["columns"]}
        self.assertEqual(parts["load"], {"name": "load", "letter": "C", "state": "off"})
        self.assertEqual(parts["heat"]["state"], "ok")

    def test_what_cannot_be_explained_abstains_with_the_reason(self):
        made, frame = self.shifted()
        self.assertIn("at least 10 are needed", made.explain(5, 119)["abstain"])
        frame.loc[100:, "breakdowns"] -= float(frame.loc[100:, "breakdowns"].mean() - frame.loc[:99, "breakdowns"].mean())
        made.open(write(self.folder, frame))
        self.assertIn("no change to explain", made.explain(100, 119)["abstain"])
        frame.loc[:99, "breakdowns"] = 50.0
        made.open(write(self.folder, frame))
        self.assertIn("never changes in the baseline rows", made.explain(100, 119)["abstain"])
        frame = plant()
        frame.loc[:99, "age"] = 3.0
        made.open(write(self.folder, frame))
        age = next(part for part in made.explain(100, 119)["columns"] if part["name"] == "age")
        self.assertEqual((age["state"], age["reason"]), ("abstain", "the column never changes in the baseline rows"))

    def test_a_range_that_is_not_in_the_table_is_refused(self):
        made, _ = self.shifted()
        for first, last in (("a", 3), (None, None), (400, 500)):
            with self.assertRaises(Refused):
                made.explain(first, last)
        self.assertEqual(made.explain(110, 5000)["last"], 119)
