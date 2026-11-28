from __future__ import annotations

import os
import unittest

import numpy as np
import pandas as pd

from dokernel import DoKernel

WEIGHTS = os.environ.get("DOKERNEL_WEIGHTS")


def simulated(rows: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dose = rng.normal(10, 2, rows)
    stress = rng.normal(5, 1, rows)
    response = 20 + 2.0 * dose - 3.0 * stress + rng.normal(0, 1, rows)
    return pd.DataFrame({
        "dose": dose,
        "stress": stress,
        "unrelated": rng.normal(0, 1, rows),
        "echo": 0.5 * response + rng.normal(0, 1, rows),
        "response": response,
    })


@unittest.skipUnless(WEIGHTS, "set DOKERNEL_WEIGHTS to a release folder to run this")
class ReleasedWeightsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = DoKernel.from_pretrained(WEIGHTS)
        cls.frame = simulated()

    def test_pushing_a_cause_moves_the_response_the_right_way(self):
        up = self.model.intervene(self.frame, outcome="response", column="dose", change=2.0)
        down = self.model.intervene(self.frame, outcome="response", column="stress", change=1.0)
        self.assertGreater(up.effect, 2.0, up)
        self.assertLess(up.effect, 6.0, up)
        self.assertLess(down.effect, -1.5, down)
        self.assertGreater(down.effect, -4.5, down)

    def test_pushing_what_is_not_a_cause_moves_it_far_less(self):
        cause = abs(self.model.intervene(self.frame, outcome="response", column="dose", change=2.0).effect_sd)
        for column in ("unrelated", "echo"):
            scale = float(self.frame[column].std())
            other = abs(self.model.intervene(self.frame, outcome="response", column=column, change=scale).effect_sd)
            self.assertLess(other, 0.5 * cause, column)

    def test_attribution_ranks_the_causes_first(self):
        result = self.model.attribute(self.frame, outcome="response", change=-0.05)
        self.assertEqual(set(result["column"].tolist()[:2]), {"dose", "stress"}, result.to_string())


if __name__ == "__main__":
    unittest.main()
