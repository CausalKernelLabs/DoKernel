from __future__ import annotations

import math

MINUS = "−"
CELLS = 21  # cells of the axis a distribution is drawn on
GLYPHS = "▁▂▃▄▅▆▇█"
AXIS = "·" * (CELLS // 2) + "│" + "·" * (CELLS // 2)
EMPTY = "░" * CELLS

HELP = (
    ("dok open <file> [--outcome <column>]", "load a CSV file as the sheet"),
    ("dok influence [column]", "effect of each column on the outcome"),
    ("dok do <column>=<value>", "set a column, estimate the outcome"),
    ("dok suppress <column>", "leave a column out of the model"),
    ("dok restore <column>", "put a suppressed column back"),
    ("dok serve [file]", "open the sheet in the browser"),
)

# The terminal palette of the design tokens, as red, green, blue.
PALETTE = {
    "text": (240, 241, 255), "dim": (163, 168, 208), "faint": (91, 96, 150), "none": (138, 122, 58),
    "green": (111, 227, 182), "blue": (157, 176, 255), "pink": (255, 156, 203), "violet": (196, 174, 255),
    "teal": (111, 218, 218), "coral": (255, 154, 133), "yellow": (255, 212, 74),
}
TAGS = {"tag-abstain": ((27, 27, 58), (255, 212, 74)), "tag-off": ((240, 241, 255), (74, 78, 106)), "tag-on": ((27, 27, 58), (111, 227, 182))}


def span(text, style: str = "") -> dict:
    return {"text": str(text), "style": style}


def signed(value: float, places: int = 2) -> str:
    rounded = round(float(value), places)
    sign = "+" if rounded > 0 else MINUS if rounded < 0 else ""
    return f"{sign}{abs(rounded):.{places}f}"


def places(*values: float) -> int:
    size = max((abs(v) for v in values if v is not None and math.isfinite(v)), default=1.0)
    return 0 if size >= 1000 else 1 if size >= 100 else 2 if size >= 1 else 3


def tone(effect_sd: float) -> str:
    return "dim" if abs(effect_sd) < 0.05 else "teal" if effect_sd < 0 else "coral"


def axis_limit(columns: list[dict]) -> float:
    reach = max((abs(c["effect_sd"]) + c["spread_sd"] for c in columns if c.get("state") == "ok"), default=0.0)
    for limit in (0.1, 0.2, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0):
        if reach <= limit:
            return limit
    return float(math.ceil(reach))


def distribution(effect_sd: float, spread_sd: float, limit: float) -> tuple[int, str]:
    cell = limit / (CELLS // 2)
    middle = max(0, min(CELLS - 1, CELLS // 2 + round(effect_sd / cell)))
    sigma = max(spread_sd / cell, 0.4)
    half = max(1, min(3, math.ceil(1.5 * sigma)))
    peak = min(1.0, 0.75 / sigma)
    glyphs = ""
    for offset in range(-half, half + 1):
        height = peak * math.exp(-0.5 * (offset / sigma) ** 2)
        glyphs += GLYPHS[max(0, min(len(GLYPHS) - 1, round(height * len(GLYPHS)) - 1))]
    start = max(0, min(CELLS - len(glyphs), middle - half))
    return start, glyphs


def error(message: str, hint: str | None = None) -> list[dict]:
    return [{"type": "error", "message": message, "hint": hint}]


def opened(described: dict) -> list[dict]:
    file, outcome = described["file"], described["outcome"]
    where = next(c["letter"] for c in described["columns"] if c["name"] == outcome)
    items = [
        ["loaded", [span(f"{file['rows']:,} rows, {file['columns']} columns")]],
        ["outcome", [span(f"{outcome} (column {where})", "pink bold")]],
    ]
    text = [c["name"] for c in described["columns"] if c["kind"] == "text"]
    if text:
        items.append(["not read", [span(", ".join(text), "dim"), span(" text", "dim")]])
    return [{"type": "kv", "items": items}]


def influence(answer: dict) -> list[dict]:
    limit = axis_limit(answer["columns"])
    rows = []
    for column in answer["columns"]:
        row = {"letter": column["letter"], "name": column["name"], "state": column["state"], "treatment": column["name"] == answer.get("treatment")}
        if column["state"] == "ok":
            start, glyphs = distribution(column["effect_sd"], column["spread_sd"], limit)
            row.update(at=start, glyphs=glyphs, tone=tone(column["effect_sd"]), effect=signed(column["effect_sd"], 2))
        elif column["state"] == "abstain":
            row["note"] = column["reason"]
        rows.append(row)
    label = f"{limit:g}"
    return [{
        "type": "influence", "low": MINUS + label, "high": "+" + label, "rows": rows,
        "note": f"effect on {answer['outcome']} per +1 SD of the column, in SD of {answer['outcome']}",
    }]


def switched(answer: dict) -> list[dict]:
    name = f"{answer['letter']} {answer['column']}"
    if not answer["changed"]:
        return [{"type": "line", "spans": [span(f"{answer['column']} is {'off' if answer['suppressed'] else 'in the model'} already", "dim")]}]
    if answer["suppressed"]:
        return [{"type": "line", "spans": [span("off", "tag-off"), span(name), span("left out of the model for this session", "dim")]}]
    return [{"type": "line", "spans": [span("on", "tag-on"), span(name), span("back in the model", "dim")]}]


def effect(answer: dict) -> list[dict]:
    blocks = []
    if answer.get("restored"):
        blocks += switched({"letter": answer["letter"], "column": answer["column"], "suppressed": False, "changed": True})
    if "abstain" in answer:
        lines = [[span("#ABSTAIN", "tag-abstain"), span(f"do({answer['column']} = {answer['value']:g})")], [span(answer["abstain"], "yellow")]]
        return blocks + [{"type": "panel", "title": "Effect", "tone": "abstain", "lines": lines}]
    digits = places(answer["observed"], answer["expected"])
    change = answer["change"]
    colour = "dim" if round(change, digits) == 0 else "teal" if change < 0 else "coral"
    lines = [[
        span(answer["outcome"], "pink"), span(f"{answer['observed']:.{digits}f}"), span("→", "dim"),
        span(f"{answer['expected']:.{digits}f}", "violet bold"), span(signed(change, digits), f"{colour} bold"),
    ]]
    if answer.get("band"):
        low, high = answer["band"]
        lines.append([span(f"across repeats {low:.{digits}f} to {high:.{digits}f}", "dim")])
    read = f"read {answer['rows_read']:,} rows and {len(answer['columns_read'])} columns"
    if answer.get("left_out"):
        read += f"; {answer['left_out']:,} row{'s' if answer['left_out'] != 1 else ''} with missing values left out"
    lines.append([span(read, "dim")])
    return blocks + [{"type": "panel", "title": "Effect", "tone": "plain", "lines": lines}]


def manual() -> list[dict]:
    return [{"type": "help", "rows": [list(row) for row in HELP]}]


# ----------------------------------------------------------------------------- blocks as text for a shell


def paint(text: str, style: str, colour: bool) -> str:
    if not colour or not style:
        return text
    codes = []
    for name in style.split():
        if name in TAGS:
            (r, g, b), (br, bg, bb) = TAGS[name]
            codes += [f"38;2;{r};{g};{b}", f"48;2;{br};{bg};{bb}", "1"]
            text = f" {text} "
        elif name in PALETTE:
            r, g, b = PALETTE[name]
            codes.append(f"38;2;{r};{g};{b}")
        elif name == "bold":
            codes.append("1")
        elif name == "strike":
            codes.append("9")
    return f"\x1b[{';'.join(codes)}m{text}\x1b[0m" if codes else text


def width(spans: list[dict], colour: bool) -> int:
    return sum(len(s["text"]) + (2 if colour and any(n in TAGS for n in s["style"].split()) else 0) for s in spans) + max(0, len(spans) - 1)


def line(spans: list[dict], colour: bool) -> str:
    return " ".join(paint(s["text"], s["style"], colour) for s in spans)


def ansi(blocks: list[dict], colour: bool = True) -> str:
    out: list[str] = []
    for block in blocks:
        kind = block["type"]
        if kind == "line":
            out.append(line(block["spans"], colour))
        elif kind == "error":
            out.append(paint(block["message"], "coral", colour))
            if block.get("hint"):
                out.append(paint("try", "dim", colour) + " " + paint(block["hint"], "bold", colour))
        elif kind == "kv":
            size = max(len(label) for label, _ in block["items"])
            out += [paint(label.ljust(size), "dim", colour) + "  " + line(spans, colour) for label, spans in block["items"]]
        elif kind == "help":
            size = max(len(command) for command, _ in block["rows"])
            out += [command.ljust(size) + "  " + paint(text, "dim", colour) for command, text in block["rows"]]
        elif kind == "panel":
            inner = max([len(block["title"]) + 2, *(width(spans, colour) for spans in block["lines"])])
            edge = "yellow" if block["tone"] == "abstain" else "violet"
            top = "╭─ " + block["title"] + " " + "─" * (inner - len(block["title"]) - 1) + "╮"
            out.append(paint(top, edge, colour))
            for spans in block["lines"]:
                pad = " " * (inner - width(spans, colour))
                out.append(paint("│", edge, colour) + " " + line(spans, colour) + pad + " " + paint("│", edge, colour))
            out.append(paint("╰" + "─" * (inner + 2) + "╯", edge, colour))
        elif kind == "influence":
            names = max([4, *(len(row["name"]) for row in block["rows"])])
            gap = CELLS - len(block["low"]) - len(block["high"]) - 1
            axis = block["low"] + " " * (gap // 2) + "0" + " " * (gap - gap // 2) + block["high"]
            out.append(paint("col  " + "name".ljust(names) + "  " + axis + "  effect", "dim", colour))
            for row in block["rows"]:
                name = row["name"].ljust(names)
                if row["state"] == "off":
                    cells = [paint(row["letter"].ljust(3), "", colour), paint(name, "dim strike", colour),
                             paint("·" * CELLS, "faint", colour), paint("off", "tag-off", colour), paint("suppressed", "dim", colour)]
                elif row["state"] == "abstain":
                    cells = [row["letter"].ljust(3), paint(name, "blue bold" if row["treatment"] else "", colour),
                             paint(EMPTY, "none", colour), paint("#ABSTAIN", "tag-abstain", colour), paint(row["note"], "yellow", colour)]
                else:
                    end = row["at"] + len(row["glyphs"])
                    drawn = paint(AXIS[: row["at"]], "faint", colour) + paint(row["glyphs"], row["tone"], colour) + paint(AXIS[end:], "faint", colour)
                    cells = [row["letter"].ljust(3), paint(name, "blue bold" if row["treatment"] else "", colour), drawn,
                             paint(row["effect"], f"{row['tone']} bold", colour)]
                out.append("  ".join(cells))
            out.append(paint(block["note"], "dim", colour))
    text = "\n".join(out)
    return text if colour else text.replace(MINUS, "-")


def plain(blocks: list[dict]) -> str:
    return ansi(blocks, colour=False)
