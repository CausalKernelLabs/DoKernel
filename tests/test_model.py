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

    def test_causal_width_is_for_the_causal_architecture_and_written_only_when_set(self):
        plain = ModelSettings(architecture="causal", width=16, heads=2).to_mapping()
        self.assertNotIn("causal_width", plain)  # as the settings of a model were before the setting existed
        self.assertNotIn("causal_width", ModelSettings().to_mapping())
        self.assertIsNone(ModelSettings.from_mapping({**plain, "causal_width": None}).causal_width)  # a run's saved settings name it also when unset
        sized = ModelSettings(architecture="causal", width=16, heads=2, causal_width=24)
        self.assertEqual(sized.to_mapping()["causal_width"], 24)
        self.assertEqual(ModelSettings.from_mapping(sized.to_mapping()), sized)
        with self.assertRaisesRegex(ValueError, 'for the "causal" architecture, not "cell"'):
            ModelSettings(causal_width=24)
        with self.assertRaisesRegex(ValueError, "causal_width must be positive"):
            ModelSettings(architecture="causal", causal_width=0)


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


class CausalArchitectureTests(unittest.TestCase):
    """The causal architecture, with the causal head as the first head and with a query and a key of its own."""

    def models(self):
        for causal_width in (None, 12):
            torch.manual_seed(2)
            yield causal_width, InterventionModel(FEATURES, replace(SMALL, architecture=Architecture.CAUSAL, causal_width=causal_width)).eval()

    def test_the_causal_head_reads_the_shown_columns_only(self):
        x, present, y, asked = table()
        for causal_width, model in self.models():
            with self.subTest(causal_width=causal_width):
                model(x, present, y, asked)
                weights = model.architecture.attention
                self.assertEqual(len(weights), SMALL.layers)
                for layer in weights:  # [tables, kept rows, cells, cells]: row i says where cell i reads from
                    self.assertEqual(tuple(layer.shape), (2, 12, FEATURES + 1, FEATURES + 1))
                    torch.testing.assert_close(layer.sum(dim=-1), torch.ones(2, 12, FEATURES + 1))
                    self.assertEqual(float(layer[..., FEATURES - 1].abs().max()), 0.0)  # the slot that is not shown

    def test_the_weights_of_a_long_table_are_kept_for_sixteen_rows(self):
        x, present, y, asked = table(rows=40)
        for causal_width, model in self.models():
            with self.subTest(causal_width=causal_width):
                model(x, present, y, asked)
                self.assertEqual({layer.shape[1] for layer in model.architecture.attention}, {16})

    def test_a_causal_width_changes_the_query_and_the_key_of_the_causal_head_only(self):
        (_, plain), (_, sized) = self.models()
        head = SMALL.width // SMALL.heads
        for layer in plain.architecture.layers:
            self.assertIsNone(layer.causal_query)
            self.assertEqual(layer.project.out_features, 3 * SMALL.width)
        for layer in sized.architecture.layers:
            self.assertEqual((layer.causal_query.out_features, layer.causal_key.out_features), (12, 12))
            self.assertEqual(layer.project.out_features, 2 * (SMALL.width - head) + SMALL.width)

    def test_a_push_changes_the_asked_rows_only(self):
        x, present, y, asked = table()
        shift = torch.zeros(2, FEATURES)
        shift[:, 1] = 1.5
        for causal_width, model in self.models():
            with self.subTest(causal_width=causal_width):
                plain, shifted = model(x, present, y, asked), model(x, present, y, asked, shift)
                self.assertFalse(torch.allclose(shifted[asked], plain[asked]))
                self.assertTrue(torch.equal(shifted[~asked], plain[~asked]))  # the push stream never reaches a row that is not asked

    def test_a_push_on_a_slot_that_is_not_shown_does_nothing(self):
        x, present, y, asked = table()
        shift = torch.zeros(2, FEATURES)
        shift[:, -1] = 1.5
        for causal_width, model in self.models():
            with self.subTest(causal_width=causal_width):
                self.assertTrue(torch.equal(model(x, present, y, asked, shift), model(x, present, y, asked)))

    def test_column_and_row_order(self):
        x, present, y, asked = table()
        shift = torch.zeros(2, FEATURES)
        shift[:, 1] = -0.7
        columns = torch.tensor([3, 1, 4, 0, 2])
        rows = torch.randperm(12, generator=torch.Generator().manual_seed(1))
        for causal_width, model in self.models():
            with self.subTest(causal_width=causal_width):
                answer = model(x, present, y, asked, shift)
                torch.testing.assert_close(model(x[:, :, columns], present[:, columns], y, asked, shift[:, columns]), answer)
                torch.testing.assert_close(model(x[:, rows], present, y[:, rows], asked[:, rows], shift), answer[:, rows])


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
