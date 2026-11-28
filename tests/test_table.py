from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
import torch

from dokernel import InterventionModel, ModelSettings
from dokernel.preprocessing import moments, table

COLUMNS = ("red", "green", "blue", "pol_1", "pol_2", "current", "ir_1", "vis_1", "ir_2", "vis_2", "ir_3", "vis_3")


def frames(seed: int = 0, rows: int = 200) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)

    def made(green_low: float, green_high: float) -> pd.DataFrame:
        red, blue = rng.uniform(0, 85, rows), rng.uniform(0, 85, rows)
        green = rng.uniform(green_low, green_high, rows)
        pol_1, pol_2 = rng.uniform(-15, 24, rows), rng.uniform(-15, 24, rows)
        light = 3 * red + 2 * green + 4 * blue
        return pd.DataFrame(
            {
                "red": red, "green": green, "blue": blue, "pol_1": pol_1, "pol_2": pol_2,
                "current": 60 + 0.1 * (red + green + blue) + rng.normal(0, 1, rows),
                "ir_1": light * 10 + rng.normal(0, 30, rows), "vis_1": light * 3 + rng.normal(0, 10, rows),
                "ir_2": light * 2 + rng.normal(0, 10, rows), "vis_2": light * 0.5 + rng.normal(0, 3, rows),
                "ir_3": light * 0.5 + rng.normal(0, 3, rows), "vis_3": light * 0.1 + rng.normal(0, 1, rows),
                "timestamp": np.arange(rows),
            }
        )

    return made(0, 85), made(86, 170)


class TableTests(unittest.TestCase):
    def test_reference_is_standardized_and_padded(self):
        reference, _ = frames()
        built = table(reference, COLUMNS, target="vis_1", slots=11, clip=6.0, decimals=None)
        self.assertEqual(tuple(built.x.shape), (1, 200, 11))
        self.assertEqual(tuple(built.y.shape), (1, 200))
        self.assertEqual(int(built.shown.sum()), 11)
        self.assertEqual(built.slot("green"), 1)
        self.assertLess(float(built.x[0].mean(0).abs().max()), 1e-5)
        self.assertLess(float((built.x[0].std(0) - 1).abs().max()), 1e-3)
        self.assertAlmostEqual(float(built.y.mean()), 0.0, places=5)

    def test_values_have_one_decimal_place_by_default(self):
        reference, _ = frames()
        built = table(reference, COLUMNS, target="vis_1", slots=11, clip=6.0)
        exact = table(reference, COLUMNS, target="vis_1", slots=11, clip=6.0, decimals=None)
        for values in (built.x[0, :, :11], built.y[0]):
            self.assertLess(float((values * 10 - torch.round(values * 10)).abs().max()), 1e-3)
        self.assertLess(float((built.x - exact.x).abs().max()), 0.05 + 1e-6)
        self.assertFalse(torch.equal(built.x, exact.x))

    def test_a_pushed_table_shows_its_shift_against_the_reference(self):
        reference, pushed = frames()
        built = table(pushed, COLUMNS, target="vis_1", slots=11, clip=6.0, decimals=None, reference=reference)
        shift = float(built.x[0, :, built.slot("green")].mean())
        expected = (pushed["green"].mean() - reference["green"].mean()) / reference["green"].std()
        self.assertAlmostEqual(shift, expected, places=3)
        self.assertGreater(shift, 3.0)
        self.assertGreater(float(built.y.mean()), 1.0)

    def test_more_slots_only_add_zero_columns(self):
        reference, _ = frames()
        narrow = table(reference, COLUMNS, target="vis_1", slots=11, clip=6.0)
        wide = table(reference, COLUMNS, target="vis_1", slots=59, clip=6.0)
        self.assertTrue(torch.equal(wide.x[:, :, :11], narrow.x))
        self.assertTrue(torch.equal(wide.y, narrow.y))
        self.assertEqual(float(wide.x[:, :, 11:].abs().sum()), 0.0)
        self.assertEqual(wide.shown[0].tolist(), [True] * 11 + [False] * 48)

    def test_a_constant_column_becomes_zeros(self):
        frame = pd.DataFrame({"a": [1.0, 2.0, 4.0, 8.0], "k": [3.0] * 4, "y": [0.0, 1.0, 0.0, 1.0]})
        centre, scale = moments(frame, ["a", "k", "y"])
        self.assertEqual(float(scale["k"]), 1.0)
        built = table(frame, ["a", "k", "y"], target="y", slots=2, clip=6.0)
        self.assertEqual(built.x[0, :, built.slot("k")].tolist(), [0.0] * 4)

    def test_errors_and_model_acceptance(self):
        reference, _ = frames()
        with self.assertRaises(ValueError):
            table(reference, COLUMNS, target="angle_1", slots=11, clip=6.0)
        with self.assertRaises(ValueError):
            table(reference, COLUMNS, target="vis_1", slots=8, clip=6.0)
        with self.assertRaises(ValueError):
            table(reference, (*COLUMNS, "nowhere"), target="vis_1", slots=12, clip=6.0)
        built = table(reference, COLUMNS, target="vis_1", slots=11, clip=6.0)
        model = InterventionModel(11, ModelSettings(width=16, layers=1, heads=2, bins=20)).eval()
        asked = (torch.arange(200) % 2 == 0).unsqueeze(0)
        shift = torch.zeros(1, 11)
        shift[0, built.slot("green")] = 1.0
        with torch.no_grad():
            logits = model(built.x, built.shown, built.y, asked, shift)
        self.assertEqual(tuple(logits.shape), (1, 200, 20))


class RefusalTests(unittest.TestCase):
    def frame(self) -> pd.DataFrame:
        return pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [2.0, 1.0, 4.0, 3.0], "y": [0.5, 1.5, 2.5, 3.5]})

    def test_text_columns_are_refused(self):
        frame = self.frame().assign(b=["low", "high", "low", "high"])
        with self.assertRaisesRegex(ValueError, "not numeric.*'b'"):
            table(frame, ["a", "b", "y"], target="y", slots=2, clip=6.0)

    def test_missing_and_infinite_values_are_refused(self):
        for bad in (np.nan, np.inf):
            frame = self.frame()
            frame.loc[2, "a"] = bad
            with self.assertRaisesRegex(ValueError, "missing or infinite.*'a'"):
                table(frame, ["a", "b", "y"], target="y", slots=2, clip=6.0)

    def test_a_bad_reference_is_refused_too(self):
        reference = self.frame()
        reference.loc[0, "y"] = np.nan
        with self.assertRaisesRegex(ValueError, "reference"):
            table(self.frame(), ["a", "b", "y"], target="y", slots=2, clip=6.0, reference=reference)

    def test_unused_columns_may_hold_anything(self):
        frame = self.frame().assign(label=["w", "x", "y", "z"], gap=[np.nan] * 4)
        built = table(frame, ["a", "b", "y"], target="y", slots=2, clip=6.0)
        self.assertEqual(built.columns, ("a", "b"))

    def test_whole_numbers_and_booleans_are_read_as_numbers(self):
        frame = pd.DataFrame({"n": [1, 2, 3, 4], "on": [True, False, True, True], "y": [1.0, 2.0, 2.0, 5.0]})
        built = table(frame, ["n", "on", "y"], target="y", slots=2, clip=6.0)
        self.assertTrue(torch.isfinite(built.x).all())


if __name__ == "__main__":
    unittest.main()
