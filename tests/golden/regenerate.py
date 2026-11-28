from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from dokernel.preprocessing import Spread, contract, table, to_continuous  # noqa: E402

INPUTS = HERE / "inputs.json"
EXPECTED = HERE / "expected.json"
MARGIN = 1e-6


def read_inputs() -> dict:
    return json.loads(INPUTS.read_text())


def inputs_digest() -> str:
    return hashlib.sha256(INPUTS.read_bytes()).hexdigest()


def frame(inputs: dict, name: str) -> pd.DataFrame:
    return pd.DataFrame(inputs["tables"][name])


def build(inputs: dict, case: dict):
    options = {"decimals": case["decimals"]} if "decimals" in case else {}
    reference = frame(inputs, case["reference"]) if "reference" in case else None
    return table(frame(inputs, case["table"]), case["columns"], target=case["target"], slots=case["slots"], clip=case["clip"], reference=reference, **options)


def numbers(values: np.ndarray, decimals: int | None) -> list:
    exact = np.asarray(values, dtype=np.float64)
    return (exact if decimals is None else np.round(exact, decimals)).tolist()


def compute(inputs: dict) -> dict:
    cases, spreads = {}, {}
    for case in inputs["cases"]:
        built = build(inputs, case)
        used = len(built.columns)
        decimals = case.get("decimals", contract.DECIMALS)
        cases[case["name"]] = {
            "features": list(built.columns),
            "slots": int(built.x.shape[2]),
            "shown": built.shown[0].tolist(),
            "x": numbers(built.x[0, :, :used].numpy(), decimals),
            "padding_is_zero": bool((built.x[0, :, used:] == 0).all()),
            "y": numbers(built.y[0].numpy(), decimals),
            "centre": {name: float(value) for name, value in built.centre.items()},
            "scale": {name: float(value) for name, value in built.scale.items()},
        }
    for case in inputs["spreads"]:
        spread = to_continuous(frame(inputs, case["table"]), columns=case.get("columns"), settings=Spread(**case["settings"]), seed=case["seed"])
        spreads[case["name"]] = {name: [None if np.isnan(v) else float(v) for v in spread[name].to_numpy(dtype=float)] for name in spread.columns}
    return {
        "contract_version": contract.VERSION,
        "contract": contract.describe(),
        "inputs_sha256": inputs_digest(),
        "cases": cases,
        "spreads": spreads,
    }


def closest_boundary(inputs: dict) -> tuple[float, str]:
    closest, where = np.inf, ""
    for case in inputs["cases"]:
        decimals = case.get("decimals", contract.DECIMALS)
        if decimals is None:
            continue
        built = build(inputs, {**case, "decimals": None})
        columns = list(case["columns"])
        standardized = ((frame(inputs, case["table"])[columns] - built.centre) / built.scale).clip(-case["clip"], case["clip"]).to_numpy(dtype=float)
        steps = standardized * 10.0**decimals
        distance = float(np.abs(np.abs(steps - np.floor(steps)) - 0.5).min()) / 10.0**decimals
        if distance < closest:
            closest, where = distance, case["name"]
    return closest, where


def dump(value, level: int = 0) -> str:
    pad = " " * level
    if isinstance(value, dict):
        if not value:
            return "{}"
        inner = ",\n".join(f"{pad} {json.dumps(key)}: {dump(item, level + 1)}" for key, item in value.items())
        return "{\n" + inner + f"\n{pad}}}"
    if isinstance(value, list) and value and isinstance(value[0], list):
        inner = ",\n".join(f"{pad} {json.dumps(row)}" for row in value)
        return "[\n" + inner + f"\n{pad}]"
    return json.dumps(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Recompute the stored results of the preprocessing golden tests.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="compare with expected.json and write nothing")
    group.add_argument("--i-am-changing-the-contract", action="store_true", dest="write", help="overwrite expected.json")
    args = parser.parse_args(argv)

    inputs = read_inputs()
    distance, where = closest_boundary(inputs)
    if distance < MARGIN:
        print(f"case {where!r}: a standardized value is {distance:.1e} from a rounding boundary; the inputs need another table")
        return 1
    fresh = dump(compute(inputs)) + "\n"
    if args.check:
        same = EXPECTED.exists() and EXPECTED.read_text() == fresh
        print("expected.json matches today's code" if same else "expected.json DIFFERS from what today's code produces")
        return 0 if same else 1
    EXPECTED.write_text(fresh)
    print(f"wrote {EXPECTED} for contract version {contract.VERSION}; closest rounding boundary {distance:.1e} away (case {where!r})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
