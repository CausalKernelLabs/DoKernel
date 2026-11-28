"""The ask interface by hand, with any AI model, from the command line.

    python -m dokernel.ask prompt plant.csv --y productivity "what caused the 10% drop on line 4 last month"
    python -m dokernel.ask answer plant.csv query.json --weights path/to/release

`prompt` prints the instructions, the question with the table's data
dictionary, and the JSON Schema of the reply: paste them into any AI model and
save its reply as query.json. `answer` runs that query on the table and prints
DoKernel's Answer as JSON. Neither command contacts an AI model.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from . import SYSTEM, describe, parse_query, query_schema, user_turn


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m dokernel.ask", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    prompt = commands.add_parser("prompt", help="print what to give an AI model")
    prompt.add_argument("csv", help="table with named columns")
    prompt.add_argument("question", help="the question, in plain language")
    prompt.add_argument("--y", required=True, help="the outcome column")
    prompt.add_argument("--today", help="ISO date used to resolve 'last month' and the like (default: today)")

    run = commands.add_parser("answer", help="run a query an AI model returned")
    run.add_argument("csv", help="table with named columns")
    run.add_argument("query", help="file holding the AI model's reply, a CausalQuery as JSON")
    run.add_argument("--weights", help="a release folder on disk (default: download the released weights from Hugging Face)")
    run.add_argument("--device", default="auto")
    run.add_argument("--seed", type=int, default=0)

    args = parser.parse_args(argv)
    table = pd.read_csv(args.csv)

    if args.command == "prompt":
        print("===== SYSTEM =====")
        print(SYSTEM)
        print("\n===== USER =====")
        print(user_turn(args.question, args.y, describe(table, args.y), args.today or date.today()))
        print("\n===== REPLY SCHEMA (JSON Schema) =====")
        print(json.dumps(query_schema(), indent=1))
        return 0

    from ..api import DoKernel

    query = parse_query(Path(args.query).read_text(), columns=list(table.columns))
    model = DoKernel.from_pretrained(args.weights, device=args.device)
    print(model.answer(query, table, seed=args.seed).model_dump_json(indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
