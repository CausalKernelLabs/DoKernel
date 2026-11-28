from __future__ import annotations

import contextlib
import io
import tempfile
import unittest

import torch

from dokernel import InterventionModel, ModelSettings, hub
from examples import quickstart


class QuickstartTests(unittest.TestCase):
    def test_it_runs_on_a_release_folder(self):
        torch.manual_seed(0)
        model = InterventionModel(7, ModelSettings(width=16, layers=2, heads=2, feedforward=24, bins=41, bound=10.0))
        printed = io.StringIO()
        with tempfile.TemporaryDirectory() as folder:
            hub.save(model, folder, model_version="9.99")
            with contextlib.redirect_stdout(printed):
                quickstart.main(folder)
        text = printed.getvalue()
        for column in quickstart.TRUE_EFFECTS:
            self.assertIn(f"do({column} ", text)
        self.assertIn("needed_change", text)

    def test_the_table_holds_the_effects_it_claims(self):
        table = quickstart.machines(rows=20000, seed=1)
        columns = list(quickstart.TRUE_EFFECTS)
        design = torch.tensor(table[columns].to_numpy(), dtype=torch.float64)
        design = torch.cat([design, torch.ones(len(table), 1, dtype=torch.float64)], dim=1)
        fitted = torch.linalg.lstsq(design, torch.tensor(table["breakdowns"].to_numpy(), dtype=torch.float64).unsqueeze(1)).solution[:-1, 0]
        for column, slope in zip(columns, fitted.tolist()):
            self.assertAlmostEqual(slope, quickstart.TRUE_EFFECTS[column], delta=0.01)


if __name__ == "__main__":
    unittest.main()
