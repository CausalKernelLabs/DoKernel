from __future__ import annotations

import math
import unittest
from dataclasses import replace

import torch

from dokernel.model import ARCHITECTURES, Architecture, InterventionModel, ModelSettings

SMALL = ModelSettings(width=16, layers=2, heads=2, bins=24)
FEATURES = 5


def table(seed: int = 0, tables: int = 2, rows: int = 12):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(tables, rows, FEATURES, generator=generator)
    present = torch.ones(tables, FEATURES, dtype=torch.bool)
    present[:, -1] = False
    x[:, :, -1] = 0.0
    y = torch.randn(tables, rows, generator=generator)
    asked = (torch.arange(rows) % 2 == 0).unsqueeze(0).expand(tables, -1).clone()
    return x, present, y, asked


def every_architecture(settings: ModelSettings = SMALL):
    for name in Architecture:
        model = InterventionModel(FEATURES, replace(settings, architecture=name))
        yield name, model.eval()


class SettingsTests(unittest.TestCase):
    def test_architecture_is_named_and_validated(self):
        chosen = ModelSettings.from_mapping({"architecture": "convolution"})
        self.assertIs(chosen.architecture, Architecture.CONVOLUTION)
        with self.assertRaises((TypeError, ValueError)):
            ModelSettings.from_mapping({"architecture": "transformer"})
        with self.assertRaises(ValueError):
            ModelSettings(kernel=2)
        self.assertEqual(set(ARCHITECTURES), set(Architecture))

    def test_settings_round_trip_through_plain_data(self):
        settings = ModelSettings(architecture=Architecture.CELL, width=192, layers=10, heads=12, feedforward=768, bins=201, bound=10.0)
        plain = settings.to_mapping()
        self.assertEqual(plain["architecture"], "cell")
        self.assertEqual(ModelSettings.from_mapping(plain), settings)

    def test_unknown_settings_are_refused(self):
        with self.assertRaisesRegex(TypeError, "unknown model settings: learning_rate"):
            ModelSettings.from_mapping({"width": 32, "learning_rate": 0.1})


class ArchitectureTests(unittest.TestCase):
    def test_shapes_loss_and_gradients(self):
        x, present, y, asked = table()
        for name, model in every_architecture():
            with self.subTest(architecture=name):
                model.train()
                logits = model(x, present, y, asked)
                self.assertEqual(tuple(logits.shape), (2, 12, SMALL.bins))
                loss = model.loss(logits, y, asked)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                self.assertGreater(len(grads), 0)
                self.assertTrue(all(torch.isfinite(g).all() for g in grads))

    def test_absent_slots_are_inert(self):
        x, present, y, asked = table()
        noisy = x.clone()
        noisy[:, :, -1] = 100.0
        for name, model in every_architecture():
            with self.subTest(architecture=name):
                torch.testing.assert_close(
                    model(noisy, present, y, asked), model(x, present, y, asked)
                )

    def test_any_width_architectures_take_fewer_slots(self):
        x, present, y, asked = table()
        shift = torch.zeros(2, FEATURES)
        shift[:, 1] = 0.9
        for name, model in every_architecture():
            with self.subTest(architecture=name):
                self.assertEqual(model.any_width, name is not Architecture.CONVOLUTION)
                if model.any_width:
                    torch.testing.assert_close(
                        model(x[:, :, :-1], present[:, :-1], y, asked, shift[:, :-1]),
                        model(x, present, y, asked, shift),
                    )

    def test_asked_rows_never_see_their_own_target(self):
        x, present, y, asked = table()
        hidden, revealed = y.clone(), y.clone()
        hidden[asked] += 5.0
        revealed[~asked] += 5.0
        for name, model in every_architecture():
            with self.subTest(architecture=name):
                plain = model(x, present, y, asked)
                torch.testing.assert_close(model(x, present, hidden, asked), plain)
                self.assertFalse(torch.allclose(model(x, present, revealed, asked), plain))

    def test_shift_reaches_asked_rows_and_zero_shift_is_no_shift(self):
        x, present, y, asked = table()
        shift = torch.zeros(2, FEATURES)
        shift[:, 1] = 1.5
        for name, model in every_architecture():
            with self.subTest(architecture=name):
                plain = model(x, present, y, asked)
                torch.testing.assert_close(
                    model(x, present, y, asked, torch.zeros(2, FEATURES)), plain
                )
                shifted = model(x, present, y, asked, shift)
                self.assertFalse(torch.allclose(shifted[asked], plain[asked]))

    def test_cell_architecture_ignores_column_order(self):
        x, present, y, asked = table()
        settings = replace(SMALL, architecture=Architecture.CELL)
        model = InterventionModel(FEATURES, settings).eval()
        shift = torch.zeros(2, FEATURES)
        shift[:, 1] = -0.7
        order = torch.tensor([3, 1, 4, 0, 2])
        torch.testing.assert_close(
            model(x[:, :, order], present[:, order], y, asked, shift[:, order]),
            model(x, present, y, asked, shift),
        )

    def test_cell_architecture_is_equivariant_to_row_order(self):
        x, present, y, asked = table()
        settings = replace(SMALL, architecture=Architecture.CELL)
        model = InterventionModel(FEATURES, settings).eval()
        order = torch.randperm(12, generator=torch.Generator().manual_seed(1))
        torch.testing.assert_close(
            model(x[:, order], present, y[:, order], asked[:, order]),
            model(x, present, y, asked)[:, order],
        )


class HeadTests(unittest.TestCase):
    def test_bin_centres_run_from_bound_to_bound(self):
        model = InterventionModel(FEATURES, replace(SMALL, bins=121, bound=6.0))
        self.assertAlmostEqual(model.bin_width, 0.1)
        torch.testing.assert_close(model.centres[[0, 60, 120]], torch.tensor([-6.0, 0.0, 6.0]))
        grid = torch.round(torch.arange(-6.0, 6.05, 0.1), decimals=1)
        torch.testing.assert_close(model.centres[model.head.bin_index(grid)], grid)
        self.assertEqual(model.head.bin_index(torch.tensor([-7.0, 7.0, 0.04, 0.06])).tolist(), [0, 120, 60, 61])
        with self.assertRaises(ValueError):
            ModelSettings(bins=1)

    def test_histogram_readouts(self):
        model = InterventionModel(FEATURES, SMALL)
        logits = torch.full((1, 1, SMALL.bins), -30.0)
        logits[0, 0, 5] = 0.0
        centre = model.centres[5]
        torch.testing.assert_close(model.mean(logits)[0, 0], centre)
        torch.testing.assert_close(model.quantile(logits, 0.5)[0, 0], centre)
        density = float(model.log_density(logits, centre.reshape(1, 1)))
        self.assertAlmostEqual(density, -math.log(model.bin_width), places=3)


if __name__ == "__main__":
    unittest.main()
