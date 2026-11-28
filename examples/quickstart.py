from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from dokernel import DoKernel

TRUE_EFFECTS = {"temperature": 0.5, "load": 0.2, "humidity": 0.0}  # the move of breakdowns per unit of each column


def machines(rows: int = 400, seed: int = 0) -> pd.DataFrame:
    """One row per machine. Temperature and load cause breakdowns; humidity does not."""
    rng = np.random.default_rng(seed)
    table = pd.DataFrame({
        "temperature": rng.normal(70.0, 5.0, rows),
        "load": rng.normal(50.0, 10.0, rows),
        "humidity": rng.normal(40.0, 8.0, rows),
    })
    table["breakdowns"] = sum(slope * table[column] for column, slope in TRUE_EFFECTS.items()) + rng.normal(0.0, 1.5, rows)
    return table


def main(source: str | None = None) -> None:
    table = machines()
    model = DoKernel.from_pretrained(source)  # None: the published weights
    print(table)
    print("What will a change do?")
    for column, change in (("temperature", 5.0), ("load", 10.0), ("humidity", 10.0)):
        effect = model.intervene(table, outcome="breakdowns", column=column, change=change)
        print(f"  {effect}   [true effect {TRUE_EFFECTS[column] * change:+g}]")

    print("\nWhat could raise breakdowns by 5%? One row per column, the likeliest first.")
    causes = model.attribute(table, outcome="breakdowns", change=0.05)
    print(causes[["column", "needed_change", "reachable", "effect_per_unit"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
