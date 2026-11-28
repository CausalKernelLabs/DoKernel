from __future__ import annotations

import importlib.util
import inspect
import json
import unittest
from pathlib import Path

import numpy as np

from dokernel.preprocessing import contract, table

GOLDEN = Path(__file__).resolve().parent / "golden"

MESSAGE = """
PREPROCESSING OUTPUT CHANGED: {what}

The released weights were trained on tables prepared exactly as
tests/golden/expected.json records. Tables prepared any other way are read
wrongly by those weights, and nothing else will warn you.

  * If you did not mean to change preprocessing: undo the change under
    dokernel/preprocessing/.
  * If the change is deliberate: it needs new weights and a maintainer's
    sign-off. Raise VERSION in dokernel/preprocessing/contract.py, run
        python tests/golden/regenerate.py --i-am-changing-the-contract
    and say so in the pull request. Do not regenerate just to make this pass.
"""


def load_generator():
    spec = importlib.util.spec_from_file_location("golden_regenerate", GOLDEN / "regenerate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


generator = load_generator()
INPUTS = generator.read_inputs()
EXPECTED = json.loads((GOLDEN / "expected.json").read_text())


class ContractTests(unittest.TestCase):
    def test_the_contract_is_the_stored_one(self):
        if contract.VERSION != EXPECTED["contract_version"]:
            self.fail(MESSAGE.format(what=f"contract.VERSION is {contract.VERSION} but expected.json was made for version {EXPECTED['contract_version']}"))
        if contract.describe() != EXPECTED["contract"]:
            self.fail(MESSAGE.format(what=f"the contract's constants are {contract.describe()}, stored {EXPECTED['contract']}"))

    def test_the_contract_of_the_first_release(self):
        if contract.VERSION == 1:
            self.assertEqual(contract.describe(), {"decimals": 1, "ddof": 1, "scale_floor": 1e-9, "dtype": "float32"})

    def test_table_rounds_to_the_contract_by_default(self):
        self.assertEqual(inspect.signature(table).parameters["decimals"].default, contract.DECIMALS)

    def test_the_fixed_inputs_are_untouched(self):
        self.assertEqual(generator.inputs_digest(), EXPECTED["inputs_sha256"], "tests/golden/inputs.json was edited; the stored results belong to the original numbers")

    def test_the_fixed_inputs_stay_clear_of_rounding_boundaries(self):
        distance, where = generator.closest_boundary(INPUTS)
        self.assertGreater(distance, generator.MARGIN, f"case {where!r}")


class GoldenTableTests(unittest.TestCase):
    def test_every_case_comes_out_as_stored(self):
        self.assertEqual({case["name"] for case in INPUTS["cases"]}, set(EXPECTED["cases"]))
        for case in INPUTS["cases"]:
            name, stored = case["name"], EXPECTED["cases"][case["name"]]
            with self.subTest(case=name):
                built = generator.build(INPUTS, case)
                used = len(stored["features"])
                rounded = case.get("decimals", contract.DECIMALS) is not None

                def same(what: str, got, want, exact: bool) -> None:
                    got, want = np.asarray(got), np.asarray(want)
                    equal = got.shape == want.shape and (np.array_equal(got, want) if exact else np.allclose(got, want, rtol=1e-6, atol=1e-6))
                    if not equal:
                        shown = [np.round(a.astype(float), 6).tolist() if a.dtype.kind == "f" else a.tolist() for a in (got, want)]
                        self.fail(MESSAGE.format(what=f"case {name!r}, {what}\n  now:    {shown[0]}\n  stored: {shown[1]}"))

                same("the order of the feature columns", list(built.columns), stored["features"], exact=True)
                same("the number of slots", built.x.shape[2], stored["slots"], exact=True)
                same("which slots are shown", built.shown[0].numpy(), stored["shown"], exact=True)
                same("the type of x", str(built.x.dtype), f"torch.{contract.DTYPE}", exact=True)
                same("the type of y", str(built.y.dtype), f"torch.{contract.DTYPE}", exact=True)
                same("the features x", built.x[0, :, :used].numpy(), np.asarray(stored["x"], dtype=np.float32), exact=rounded)
                same("the target y", built.y[0].numpy(), np.asarray(stored["y"], dtype=np.float32), exact=rounded)
                same("the padding (must be zero)", bool((built.x[0, :, used:] == 0).all()), stored["padding_is_zero"], exact=True)
                for moment in ("centre", "scale"):
                    got = getattr(built, moment)
                    same(f"the columns of the {moment}", list(got.index), list(stored[moment]), exact=True)
                    if not np.allclose(got.to_numpy(dtype=float), list(stored[moment].values()), rtol=1e-12, atol=1e-12):
                        self.fail(MESSAGE.format(what=f"case {name!r}, the {moment}\n  now:    {got.to_dict()}\n  stored: {stored[moment]}"))

    def test_the_cases_cover_what_the_contract_promises(self):
        cases = EXPECTED["cases"]
        self.assertEqual(cases["target_first"]["features"], ["a", "b", "c"])
        self.assertEqual(cases["target_in_the_middle"]["features"], ["c", "a"])
        self.assertEqual(cases["padded_to_59_slots"]["slots"], 59)
        self.assertEqual(sum(cases["padded_to_59_slots"]["shown"]), 3)
        self.assertEqual(cases["plain"]["x"], cases["padded_to_59_slots"]["x"])
        self.assertEqual(cases["constant_column"]["scale"]["k"], 1.0)
        self.assertTrue(all(row[1] == 0.0 for row in cases["constant_column"]["x"]))
        clipped = np.asarray(cases["beyond_the_clip"]["x"])
        self.assertEqual(float(np.abs(clipped).max()), 1.2)
        self.assertGreater(float(np.abs(np.asarray(cases["plain"]["x"])).max()), 1.2)
        self.assertNotEqual(cases["separate_reference"]["centre"], {})
        self.assertEqual(cases["separate_reference"]["centre"], cases["plain"]["centre"])
        self.assertNotEqual(cases["no_rounding"]["x"], cases["plain"]["x"])


class GoldenSpreadTests(unittest.TestCase):
    def test_binary_columns_spread_as_stored(self):
        fresh = generator.compute(INPUTS)["spreads"]
        self.assertEqual(set(fresh), set(EXPECTED["spreads"]))
        for name, stored in EXPECTED["spreads"].items():
            with self.subTest(case=name):
                self.assertEqual(list(fresh[name]), list(stored))
                for column, values in stored.items():
                    got = np.asarray([np.nan if v is None else v for v in fresh[name][column]], dtype=float)
                    want = np.asarray([np.nan if v is None else v for v in values], dtype=float)
                    if not np.allclose(got, want, rtol=1e-12, atol=1e-12, equal_nan=True):
                        self.fail(MESSAGE.format(
                            what=f"binary spread {name!r}, column {column!r} (a change in numpy's random stream gives this too)\n"
                                 f"  now:    {got.tolist()}\n  stored: {want.tolist()}"))


if __name__ == "__main__":
    unittest.main()
