from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from dokernel.preprocessing import discrete


def crafted() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    return pd.DataFrame({
        "treat": rng.integers(0, 2, 200).astype(float),
        "married": rng.integers(0, 2, 200).astype(float),
        "age": rng.normal(30, 8, 200),
        "constant": np.zeros(200),
        "with_nan": np.where(rng.random(200) < 0.1, np.nan, rng.integers(0, 2, 200).astype(float)),
    })


class DetectionTests(unittest.TestCase):
    def test_binary_columns_finds_bits_and_leaves_the_rest(self):
        self.assertEqual(discrete.binary_columns(crafted()), ["treat", "married", "with_nan"])


class SpreadTests(unittest.TestCase):
    def test_both_kinds_stay_separable_and_recover_the_bits(self):
        frame = crafted()
        for kind in ("sigmoid", "kernel"):
            settings = discrete.Spread(kind=kind, margin=0.05)
            out = discrete.to_continuous(frame, settings=settings, seed=1)
            for name in ("treat", "married", "with_nan"):
                bits, spread = frame[name].to_numpy(), out[name].to_numpy()
                good = ~np.isnan(bits)
                self.assertTrue(((spread[good] > 0.5) == (bits[good] == 1)).all(), (kind, name))
                self.assertTrue((np.abs(spread[good] - 0.5) >= 0.05 - 1e-12).all(), (kind, name))
                self.assertTrue((spread[good] >= 0).all() and (spread[good] <= 1).all(), (kind, name))
                self.assertGreater(np.std(spread[good & (bits == 1)]), 0.0, (kind, name))

    def test_nans_stay_and_everything_else_is_untouched(self):
        frame = crafted()
        out = discrete.to_continuous(frame, seed=1)
        self.assertTrue((np.isnan(out["with_nan"]) == np.isnan(frame["with_nan"])).all())
        pd.testing.assert_series_equal(out["age"], frame["age"])
        pd.testing.assert_series_equal(out["constant"], frame["constant"])
        pd.testing.assert_series_equal(frame["treat"], crafted()["treat"])

    def test_the_same_seed_gives_the_same_frame(self):
        frame = crafted()
        pd.testing.assert_frame_equal(discrete.to_continuous(frame, seed=3), discrete.to_continuous(frame, seed=3))
        self.assertFalse(discrete.to_continuous(frame, seed=3)["treat"].equals(
            discrete.to_continuous(frame, seed=4)["treat"]))

    def test_explicit_columns_override_detection(self):
        frame = crafted()
        out = discrete.to_continuous(frame, columns=["treat"], seed=1)
        pd.testing.assert_series_equal(out["married"], frame["married"])
        self.assertFalse(out["treat"].equals(frame["treat"]))

    def test_kind_none_spreads_nothing(self):
        frame = crafted()
        pd.testing.assert_frame_equal(
            discrete.to_continuous(frame, settings=discrete.Spread(kind="none"), seed=1), frame)

    def test_an_unknown_kind_is_refused(self):
        with self.assertRaises(ValueError):
            discrete.to_continuous(crafted(), settings=discrete.Spread(kind="banana"), seed=1)


if __name__ == "__main__":
    unittest.main()
