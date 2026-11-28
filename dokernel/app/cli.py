from __future__ import annotations

import argparse
import os
import re
import shlex
import sys

from . import render
from .session import Refused, Session

OK, USAGE, ABSTAINED, UNKNOWN = 0, 2, 3, 127


def execute(words: list[str], session: Session) -> tuple[list[dict], int]:
    verb, args = (words[0], words[1:]) if words else ("help", [])
    try:
        if verb in ("help", "-h", "--help"):
            return render.manual(), OK
        if verb == "open":
            outcome = None
            if "--outcome" in args:
                at = args.index("--outcome")
                if at + 1 >= len(args):
                    return render.error("dok: --outcome needs a column", "dok open machines.csv --outcome breakdowns"), USAGE
                outcome, args = args[at + 1], args[:at] + args[at + 2 :]
            if len(args) != 1:
                return render.error("dok: open needs a file", "dok open machines.csv"), USAGE
            return render.opened(session.open(args[0], outcome)), OK
        if verb == "influence":
            return render.influence(session.influence(args[0] if args else None)), OK
        if verb == "do":
            match = re.fullmatch(r"([^=\s]+)\s*=\s*(.+)", " ".join(args))
            if not match:
                return render.error("dok: do needs column=value", "dok do temperature=75"), USAGE
            answer = session.do(match.group(1), match.group(2).strip().strip('"'))
            return render.effect(answer), ABSTAINED if "abstain" in answer else OK
        if verb in ("suppress", "restore"):
            if len(args) != 1:
                return render.error(f"dok: {verb} needs a column", f"dok {verb} humidity"), USAGE
            return render.switched(getattr(session, verb)(args[0])), OK
        if verb == "serve":
            return render.error("dok: the sheet is already open in this browser"), USAGE
        return render.error(f'dok: unknown command "{verb}"', "dok help"), USAGE
    except Refused as why:
        hint = "dok open <file>" if "no file is open" in str(why) else "dok influence" if "no column" in str(why) else None
        return render.error(f"dok: {why}", hint), USAGE


def run(text: str, session: Session) -> tuple[list[dict], int]:
    try:
        words = shlex.split(text)
    except ValueError:
        return render.error("dok: a quote is left open"), USAGE
    if not words:
        return [], OK
    if words[0] != "dok":
        return render.error(f"{words[0]}: command not found", "dok help"), UNKNOWN
    return execute(words[1:], session)


def load(weights: str | None, device: str):
    def loader():
        from ..api import DoKernel

        return DoKernel.from_pretrained(weights, device=device)

    return loader


def main(argv: list[str] | None = None, out=None) -> int:
    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="dok", add_help=False)
    parser.add_argument("--weights", default=os.environ.get("DOK_WEIGHTS"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--plain", action="store_true")
    args, words = parser.parse_known_args(argv)
    colour = not args.plain and not os.environ.get("NO_COLOR") and getattr(out, "isatty", lambda: False)()
    session = Session(load(args.weights, args.device), seed=args.seed)

    if words and words[0] == "serve":
        from .server import serve

        try:
            if len(words) > 1:
                session.open(words[1])
        except Refused as why:
            print(render.ansi(render.error(f"dok: {why}"), colour), file=out)
            return USAGE
        return serve(session, port=args.port, browser=not args.no_browser)

    blocks, code = execute(words, session)
    text = render.ansi(blocks, colour)
    if text:
        print(text, file=out)
    return code


if __name__ == "__main__":
    sys.exit(main())
