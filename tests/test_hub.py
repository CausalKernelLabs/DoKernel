from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from dokernel import DoKernel, InterventionModel, ModelSettings, hub
from dokernel.model import Architecture
from dokernel.preprocessing import contract


def small(architecture: Architecture = Architecture.CELL) -> InterventionModel:
    torch.manual_seed(3)
    return InterventionModel(7, ModelSettings(architecture=architecture, width=16, layers=2, heads=2, feedforward=24, bins=41, bound=10.0)).eval()


def question(features: int = 7, rows: int = 14):
    generator = torch.Generator().manual_seed(5)
    x = torch.randn(1, rows, features, generator=generator)
    shown = torch.ones(1, features, dtype=torch.bool)
    y = torch.randn(1, rows, generator=generator)
    asked = (torch.arange(rows) % 3 == 0).unsqueeze(0)
    shift = torch.zeros(1, features)
    shift[0, 2] = 1.0
    return x, shown, y, asked, shift


class ReleaseTests(unittest.TestCase):
    def test_a_saved_model_loads_back_and_answers_the_same(self):
        for architecture in Architecture:
            with self.subTest(architecture=architecture), tempfile.TemporaryDirectory() as folder:
                original = small(architecture)
                hub.save(original, folder, model_version="9.99")
                self.assertEqual(sorted(p.name for p in Path(folder).iterdir()), ["config.json", "model.safetensors"])
                loaded = hub.load(folder)
                self.assertFalse(loaded.training)
                self.assertEqual(loaded.settings, original.settings)
                self.assertEqual(loaded.max_features, original.max_features)
                with torch.no_grad():
                    self.assertTrue(torch.equal(loaded(*question()), original(*question())))

    def test_the_config_holds_only_what_rebuilds_the_network(self):
        with tempfile.TemporaryDirectory() as folder:
            hub.save(small(), folder, model_version="9.99")
            config = json.loads((Path(folder) / "config.json").read_text())
        self.assertEqual(set(config), {"format", "kind", "model_version", "max_features", "model", "preprocessing_version", "preprocessing"})
        self.assertEqual(set(config["model"]), {"architecture", "width", "layers", "heads", "feedforward", "bins", "bound", "dropout", "kernel"})
        self.assertEqual(config["preprocessing_version"], contract.VERSION)
        self.assertEqual(config["preprocessing"], contract.describe())
        self.assertEqual(config["model_version"], "9.99")

    def test_a_causal_model_with_its_own_width_loads_back_and_answers_the_same(self):
        torch.manual_seed(3)
        settings = ModelSettings(architecture=Architecture.CAUSAL, width=16, layers=2, heads=2, feedforward=24, bins=41, bound=10.0, causal_width=12)
        original = InterventionModel(7, settings).eval()
        with tempfile.TemporaryDirectory() as folder:
            hub.save(original, folder, model_version="9.99")
            self.assertEqual(json.loads((Path(folder) / "config.json").read_text())["model"]["causal_width"], 12)
            loaded = hub.load(folder)
        self.assertEqual(loaded.settings, settings)
        with torch.no_grad():
            self.assertTrue(torch.equal(loaded(*question()), original(*question())))

    def test_weights_made_for_another_contract_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            hub.save(small(), folder, model_version="9.99")
            path = Path(folder) / "config.json"
            config = json.loads(path.read_text())
            config["preprocessing_version"] = contract.VERSION + 1
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "preprocessing contract version"):
                hub.load(folder)

    def test_other_files_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            hub.save(small(), folder, model_version="9.99")
            path = Path(folder) / "config.json"
            config = json.loads(path.read_text())
            for key, value, complaint in (("kind", "attribution", "holds a 'attribution' model"), ("format", "other", "not a DoKernel release")):
                path.write_text(json.dumps({**config, key: value}))
                with self.assertRaisesRegex(ValueError, complaint):
                    hub.load(folder)

    def test_weights_that_do_not_fit_the_config_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            hub.save(small(), folder, model_version="9.99")
            path = Path(folder) / "config.json"
            config = json.loads(path.read_text())
            config["model"]["layers"] = 3
            path.write_text(json.dumps(config))
            with self.assertRaises(RuntimeError):
                hub.load(folder)


class SourceTests(unittest.TestCase):
    def test_a_repository_name_is_downloaded_and_a_folder_is_not(self):
        with tempfile.TemporaryDirectory() as folder:
            hub.save(small(), folder, model_version="9.99")
            with mock.patch.object(hub, "_download", return_value=Path(folder)) as download:
                hub.load(folder)
                download.assert_not_called()
                hub.load("some-organization/some-model", revision="v9")
                download.assert_called_once_with("some-organization/some-model", "v9")
                DoKernel.from_pretrained(device="cpu")
                download.assert_called_with(hub.DEFAULT_REPO, None)

    def test_locate_names_the_folder_without_loading(self):
        with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryDirectory() as cache:
            with mock.patch.object(hub, "_download", return_value=Path(cache)) as download:
                self.assertEqual(hub.locate(folder), Path(folder))
                download.assert_not_called()
                self.assertEqual(hub.locate("some-organization/some-model", revision="v9"), Path(cache))
                download.assert_called_once_with("some-organization/some-model", "v9")
                self.assertEqual(hub.locate(), Path(cache))
                download.assert_called_with(hub.DEFAULT_REPO, None)

    def test_from_pretrained_reads_a_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            hub.save(small(), folder, model_version="9.99")
            model = DoKernel.from_pretrained(folder, device="cpu")
        self.assertEqual(model.max_features, 7)
        self.assertEqual(model.bound, 10.0)


if __name__ == "__main__":
    unittest.main()
