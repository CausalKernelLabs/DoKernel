from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
import torch
from torch import nn

from dokernel import DoKernel, InterventionModel, ModelSettings
from dokernel.api import PUSHES, crossing, draw, row_groups
from dokernel.model import Architecture


class LinearWorld(nn.Module):
    any_width = True

    def __init__(self, weights: list[float], max_features: int = 8, bound: float = 10.0) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))
        self.weights = torch.tensor(weights, dtype=torch.float32)
        self.max_features = max_features
        self.bound = bound
        self.seen: list[tuple[int, ...]] = []

    def forward(self, x, shown, y, asked, shift=None):
        self.seen.append(tuple(x.shape))
        pushed = x if shift is None else x + shift.unsqueeze(1) * asked.unsqueeze(-1)
        return (pushed * self.weights[: x.shape[2]]).sum(dim=-1, keepdim=True)

    def mean(self, logits):
        return logits[..., 0]


WEIGHTS = {"heat": 0.8, "load": -0.4, "age": 0.1, "noise": 0.0}


def data(rows: int = 80, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "heat": rng.normal(60, 8, rows),
        "load": rng.normal(200, 30, rows),
        "age": rng.uniform(0, 12, rows),
        "noise": rng.normal(0, 1, rows),
    })
    frame["breakdowns"] = 40 + 0.5 * frame["heat"] - 0.05 * frame["load"] + rng.normal(0, 2, rows)
    return frame


def world() -> DoKernel:
    return DoKernel(LinearWorld(list(WEIGHTS.values())), device="cpu")


class DrawTests(unittest.TestCase):
    def test_the_pool_is_capped_and_always_has_evidence_and_a_question(self):
        frame = data(300)
        pool, asked = draw(frame, (0, 0), max_rows=50, hide=0.2)
        self.assertEqual(len(pool), 50)
        self.assertTrue(asked[0] and not asked[-2:].any())
        for hide in (0.0, 1.0):
            _, asked = draw(frame, (0, 0), max_rows=50, hide=hide)
            self.assertGreaterEqual(int(asked.sum()), 1)
            self.assertGreaterEqual(int((~asked).sum()), 2)

    def test_the_same_seed_draws_the_same_rows(self):
        frame = data(300)
        first, asked_first = draw(frame, (4, 1), 50, 0.2)
        again, asked_again = draw(frame, (4, 1), 50, 0.2)
        other, _ = draw(frame, (5, 1), 50, 0.2)
        pd.testing.assert_frame_equal(first, again)
        self.assertTrue((asked_first == asked_again).all())
        self.assertFalse(first.equals(other))


class InterveneTests(unittest.TestCase):
    def test_the_effect_is_the_known_one(self):
        frame = data()
        scale = frame.std()
        for column, weight in WEIGHTS.items():
            with self.subTest(column=column):
                change = 0.5 * float(scale[column])
                answer = world().intervene(frame, outcome="breakdowns", column=column, change=change)
                self.assertAlmostEqual(answer.change_sd, 0.5, places=5)
                self.assertAlmostEqual(answer.effect_sd, weight * 0.5, places=5)
                self.assertAlmostEqual(answer.effect, weight * 0.5 * float(scale["breakdowns"]), places=4)
                self.assertAlmostEqual(answer.spread, 0.0, places=4)
                self.assertEqual((answer.outcome, answer.column, answer.rows), ("breakdowns", column, 80))
                self.assertIn("breakdowns", str(answer))

    def test_a_negative_change_moves_the_other_way(self):
        frame = data()
        up = world().intervene(frame, outcome="breakdowns", column="heat", change=4.0)
        down = world().intervene(frame, outcome="breakdowns", column="heat", change=-4.0)
        self.assertAlmostEqual(up.effect, -down.effect, places=4)
        self.assertGreater(up.effect, 0)

    def test_the_same_seed_gives_the_same_answer(self):
        frame = data(400)
        first = world().intervene(frame, outcome="breakdowns", column="heat", change=4.0, max_rows=60, seed=2)
        again = world().intervene(frame, outcome="breakdowns", column="heat", change=4.0, max_rows=60, seed=2)
        self.assertEqual(first, again)
        self.assertEqual(first.rows, 60)

    def test_only_the_named_columns_are_read(self):
        frame = data().assign(label="text", gap=np.nan)
        model = DoKernel(LinearWorld([0.8, -0.4]), device="cpu")
        answer = model.intervene(frame, outcome="breakdowns", column="heat", change=4.0, columns=["heat", "load", "breakdowns"])
        self.assertAlmostEqual(answer.effect_sd, 0.8 * answer.change_sd, places=5)
        self.assertTrue(all(shape[2] == 2 for shape in model.model.seen))

    def test_what_it_refuses(self):
        frame, model = data(), world()
        refused = (
            (dict(outcome="nowhere", column="heat", change=1.0), "outcome"),
            (dict(outcome="breakdowns", column="nowhere", change=1.0), "must be one of the columns"),
            (dict(outcome="breakdowns", column="breakdowns", change=1.0), "not the outcome"),
            (dict(outcome="breakdowns", column="heat", change=1000.0), "standard deviations"),
        )
        for arguments, complaint in refused:
            with self.subTest(arguments=arguments), self.assertRaisesRegex(ValueError, complaint):
                model.intervene(frame, **arguments)
        with self.assertRaisesRegex(ValueError, "at least 10"):
            model.intervene(frame.head(5), outcome="breakdowns", column="heat", change=1.0)
        with self.assertRaisesRegex(ValueError, "not numeric"):
            model.intervene(frame.assign(age="old"), outcome="breakdowns", column="heat", change=1.0)
        with self.assertRaisesRegex(ValueError, "missing or infinite"):
            model.intervene(frame.assign(age=np.nan), outcome="breakdowns", column="heat", change=1.0)
        with self.assertRaisesRegex(ValueError, "do not fit"):
            DoKernel(LinearWorld([0.1, 0.2], max_features=2), device="cpu").intervene(frame, outcome="breakdowns", column="heat", change=1.0)


class CrossingTests(unittest.TestCase):
    PUSHES = np.asarray(PUSHES)

    def test_a_straight_response_is_solved_exactly(self):
        moves = 3.0 * self.PUSHES
        self.assertAlmostEqual(crossing(self.PUSHES, moves, 1.5), 0.5)
        self.assertAlmostEqual(crossing(self.PUSHES, moves, -4.5), -1.5)
        self.assertAlmostEqual(crossing(self.PUSHES, moves, 0.3), 0.1)

    def test_what_no_tried_push_reaches_has_no_answer(self):
        self.assertTrue(np.isnan(crossing(self.PUSHES, 3.0 * self.PUSHES, 7.0)))
        self.assertTrue(np.isnan(crossing(self.PUSHES, 0.0 * self.PUSHES, 1.0)))

    def test_a_bent_response_is_read_segment_by_segment(self):
        moves = np.asarray([-1.0, -1.0, -0.5, 0.5, 2.0, 2.5])
        self.assertAlmostEqual(crossing(self.PUSHES, moves, 1.25), 0.75)
        self.assertAlmostEqual(crossing(self.PUSHES, moves, -0.75), -0.75)
        self.assertTrue(np.isnan(crossing(self.PUSHES, moves, -1.5)))

    def test_the_smaller_push_wins_when_both_sides_reach(self):
        moves = np.asarray([4.0, 1.0, 0.25, 0.5, 2.0, 8.0])
        self.assertAlmostEqual(crossing(self.PUSHES, moves, 1.0), 2 / 3)
        self.assertLess(abs(crossing(self.PUSHES, moves, 1.0)), 1.0)


class AttributeTests(unittest.TestCase):
    def test_every_column_gets_the_known_push(self):
        frame = data()
        scale, mean = frame.std(), float(frame["breakdowns"].mean())
        result = world().attribute(frame, outcome="breakdowns", change=-0.02)
        wanted = -0.02 * mean
        self.assertAlmostEqual(result.attrs["requested_move"], wanted)
        self.assertEqual(result.attrs["outcome"], "breakdowns")
        self.assertEqual(set(result["column"]), set(WEIGHTS))
        rows = result.set_index("column")
        for column, weight in WEIGHTS.items():
            with self.subTest(column=column):
                per_sd = weight * float(scale["breakdowns"])
                self.assertAlmostEqual(rows.loc[column, "effect_per_sd"], per_sd, places=4)
                self.assertAlmostEqual(rows.loc[column, "effect_per_unit"], per_sd / float(scale[column]), places=4)
                self.assertAlmostEqual(rows.loc[column, "spread"], 0.0, places=4)
                needed = wanted / per_sd if weight else np.nan
                if weight and abs(needed) <= max(PUSHES):
                    self.assertTrue(rows.loc[column, "reachable"])
                    self.assertAlmostEqual(rows.loc[column, "needed_change_sd"], needed, places=3)
                    self.assertAlmostEqual(rows.loc[column, "needed_change"], needed * float(scale[column]), places=2)
                else:
                    self.assertFalse(rows.loc[column, "reachable"])
                    self.assertTrue(np.isnan(rows.loc[column, "needed_change"]))

    def test_columns_are_ranked_by_the_smallest_push_needed(self):
        result = world().attribute(data(), outcome="breakdowns", change=-0.02)
        self.assertEqual(result["column"].tolist()[:2], ["heat", "load"])
        self.assertTrue(result["reachable"].tolist() == sorted(result["reachable"], reverse=True))
        reachable = result[result["reachable"]]
        self.assertTrue(reachable["needed_change_sd"].abs().is_monotonic_increasing)
        self.assertEqual(result["column"].tolist()[-1], "noise")
        self.assertLess(reachable.set_index("column").loc["heat", "needed_change"], 0)
        self.assertGreater(reachable.set_index("column").loc["load", "needed_change"], 0)

    def test_a_change_in_the_outcomes_own_units(self):
        frame = data()
        scale = frame.std()
        result = world().attribute(frame, outcome="breakdowns", change=1.0, relative=False).set_index("column")
        self.assertAlmostEqual(result.loc["heat", "needed_change_sd"], 1.0 / (0.8 * float(scale["breakdowns"])), places=3)
        self.assertIsNone(world().attribute(frame, outcome="breakdowns", change=1.0, relative=False).attrs["relative_change"])

    def test_the_same_seed_gives_the_same_table(self):
        frame = data(400)
        first = world().attribute(frame, outcome="breakdowns", change=-0.02, max_rows=60, seed=1)
        again = world().attribute(frame, outcome="breakdowns", change=-0.02, max_rows=60, seed=1)
        pd.testing.assert_frame_equal(first, again)

    def test_what_it_refuses(self):
        frame, model = data(), world()
        centred = frame.assign(breakdowns=frame["breakdowns"] - frame["breakdowns"].mean())
        with self.assertRaisesRegex(ValueError, "relative=False"):
            model.attribute(centred, outcome="breakdowns", change=-0.05)
        with self.assertRaisesRegex(ValueError, "zero"):
            model.attribute(frame, outcome="breakdowns", change=0.0)
        with self.assertRaisesRegex(ValueError, "pushes"):
            model.attribute(frame, outcome="breakdowns", change=-0.05, pushes=(0.0, 1.0))
        with self.assertRaisesRegex(ValueError, "pushes"):
            model.attribute(frame, outcome="breakdowns", change=-0.05, pushes=(50.0,))
        with self.assertRaisesRegex(ValueError, "besides the outcome"):
            model.attribute(frame, outcome="breakdowns", change=-0.05, columns=["breakdowns"])


class RealNetworkTests(unittest.TestCase):
    def test_both_architectures_answer_both_questions(self):
        frame = data(40)
        for architecture in Architecture:
            with self.subTest(architecture=architecture):
                torch.manual_seed(0)
                network = InterventionModel(6, ModelSettings(architecture=architecture, width=16, layers=1, heads=2, bins=41, bound=10.0))
                model = DoKernel(network, device="cpu")
                effect = model.intervene(frame, outcome="breakdowns", column="heat", change=4.0, repeats=2)
                self.assertTrue(np.isfinite([effect.effect, effect.spread, effect.baseline]).all())
                result = model.attribute(frame, outcome="breakdowns", change=-0.05, pushes=(-1.0, 1.0), repeats=2)
                self.assertEqual(len(result), 4)
                self.assertTrue(np.isfinite(result[["effect_per_sd", "effect_per_unit", "largest_move", "spread"]].to_numpy()).all())

    def test_tables_are_cut_to_their_width_only_where_that_changes_nothing(self):
        frame = data(40)
        columns = list(frame.columns)
        for architecture, slots in ((Architecture.CELL, 4), (Architecture.CONVOLUTION, 6)):
            network = InterventionModel(6, ModelSettings(architecture=architecture, width=16, layers=1, heads=2, bins=41, bound=10.0))
            built = DoKernel(network, device="cpu")._table(frame, columns, "breakdowns")
            self.assertEqual(built.x.shape[2], slots, architecture)

    def test_tables_are_clipped_at_the_models_bound(self):
        frame = data(40)
        frame.loc[0, "heat"] = 1e6
        network = InterventionModel(6, ModelSettings(width=16, layers=1, heads=2, bins=41, bound=3.0))
        built = DoKernel(network, device="cpu")._table(frame, list(frame.columns), "breakdowns")
        self.assertEqual(float(built.x.abs().max()), 3.0)


class HistogramWorld(LinearWorld):
    def __init__(self, weights: list[float], bins: int = 201, **options) -> None:
        super().__init__(weights, **options)
        self.centres = torch.linspace(-self.bound, self.bound, bins)

    def forward(self, x, shown, y, asked, shift=None):
        answer = super().forward(x, shown, y, asked, shift)
        return -1e4 * (self.centres - answer) ** 2

    def mean(self, logits):
        return logits.softmax(dim=-1) @ self.centres


class SetTests(unittest.TestCase):
    def test_the_effect_is_the_known_one(self):
        frame = data(300)
        columns = list(frame.columns)
        for column, weight in WEIGHTS.items():
            with self.subTest(column=column):
                value = float(frame[column].mean() + 0.5 * frame[column].std())
                answer = world().set(frame, outcome="breakdowns", column=column, value=value, max_rows=120, repeats=2, seed=3)
                expected, expected_sd = [], []
                for repeat in range(2):
                    pool, asked = draw(frame[columns], (3, repeat), 120, 0.2)
                    scale = pool.std()
                    push = (value - float(pool.loc[asked, column].mean())) / float(scale[column])
                    expected_sd.append(weight * push)
                    expected.append(weight * push * float(scale["breakdowns"]))
                self.assertAlmostEqual(answer.effect_sd, float(np.mean(expected_sd)), places=4)
                self.assertAlmostEqual(answer.effect, float(np.mean(expected)), places=3)
                self.assertEqual((answer.outcome, answer.column, answer.value, answer.rows), ("breakdowns", column, value, 120))
                self.assertIsNone(answer.grid)
                self.assertIn(f"do({column} = ", str(answer))

    def test_every_row_is_pushed_from_where_it_is(self):
        frame = data(200)
        frame["heat"] = np.resize([50.0, 60.0, 70.0], len(frame))
        model = world()
        rows = [3, 4, 5, 10, 11]
        got = model.set_rows(frame, outcome="breakdowns", column="heat", value=65.0, rows=rows, max_rows=100, seed=1)
        self.assertEqual(list(got.index), rows)
        self.assertEqual(list(got.columns), ["before", "after"])
        moved = (got["after"] - got["before"]).to_numpy()
        gaps = 65.0 - frame.loc[rows, "heat"].to_numpy()
        slopes = moved / gaps
        self.assertTrue(np.allclose(slopes, slopes[0], rtol=1e-3))
        self.assertGreater(slopes[0], 0)
        self.assertTrue(all(shape[1] == 100 for shape in model.model.seen))

    def test_rows_with_many_values_are_pushed_in_groups(self):
        values = np.arange(40.0)
        self.assertEqual([len(part) for part in row_groups(values, 8)], [5] * 8)
        self.assertEqual(sorted(np.concatenate(row_groups(values, 8)).tolist()), list(range(40)))
        self.assertEqual(len(row_groups(np.resize([1.0, 2.0, 3.0], 40), 8)), 3)
        self.assertEqual(len(row_groups(values, 1)), 1)

    def test_a_value_beyond_the_models_range_is_refused(self):
        frame = data()
        with self.assertRaisesRegex(ValueError, "standard deviations"):
            world().set(frame, outcome="breakdowns", column="heat", value=1e6)
        with self.assertRaisesRegex(ValueError, "not the outcome"):
            world().set(frame, outcome="breakdowns", column="breakdowns", value=1.0)
        with self.assertRaisesRegex(ValueError, "at most"):
            world().set_rows(frame, outcome="breakdowns", column="heat", value=60.0, rows=list(range(30)), max_rows=20)

    def test_the_curves_are_the_predicted_outcome_before_and_after(self):
        frame = data(300)
        model = DoKernel(HistogramWorld(list(WEIGHTS.values())), device="cpu")
        value = float(frame["heat"].mean() + frame["heat"].std())
        answer = model.set(frame, outcome="breakdowns", column="heat", value=value, max_rows=120, curves=True)
        self.assertEqual((len(answer.grid), len(answer.before), len(answer.after)), (201, 201, 201))
        self.assertAlmostEqual(float(answer.before.sum()), 1.0, places=4)
        self.assertAlmostEqual(float(answer.after.sum()), 1.0, places=4)
        self.assertAlmostEqual(float(answer.grid @ answer.before), answer.baseline, delta=0.02 * abs(answer.baseline))
        self.assertAlmostEqual(float(answer.grid @ (answer.after - answer.before)), answer.effect, delta=0.05 * abs(answer.effect))


if __name__ == "__main__":
    unittest.main()
