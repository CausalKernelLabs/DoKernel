"""Charts in the DoKernel design system. They need matplotlib: pip install "dokernel[plot]"."""

from __future__ import annotations

import contextlib
import functools
import math
import re
import struct
import zlib
from pathlib import Path
from xml.etree import ElementTree

import pandas as pd

# The design tokens a chart uses (dokernel/app/client/tokens.json); a test keeps them in step.
INK, INK_3, DIM, PAPER, GRID = "#1B1B3A", "#4A4E6A", "#5C607A", "#FFFFFF", "#DADEEC"
UP, UP_TEXT, UP_FILL = "#F06A4F", "#B5361F", 0.28  # raises the outcome: line, text, share of the line in the fill
DOWN, DOWN_TEXT, DOWN_FILL = "#0A7C7C", "#0A6E6E", 0.25  # lowers the outcome
OBSERVED, OBSERVED_FILL = "#D6257F", "#FFD3E6"  # the outcome as measured
COMPUTED, COMPUTED_FILL = "#6A3DE8", 0.22  # a value the model computed
OK = "#19B38A"  # an answer that agrees with what was measured
ZERO = "#8D92B0"  # an answer of nothing, or one that takes no side
PX = 1 / 96  # the tokens are in CSS pixels; a figure is in inches
LINE, RADIUS, DROP = 1.5 * PX, 8 * PX, 3 * PX  # the ink outline, the corner and the hard shadow of a card
EDGE, HEAD, KEY = 0.27, 0.42, 0.3  # inches: the padding inside a card, the title line, the line of the legend
FAMILIES = {"ui": ("Inter", "inter"), "mono": ("JetBrains Mono", "jetbrains-mono"), "title": ("Space Grotesk", "space-grotesk")}
FALLBACK = {"ui": "sans-serif", "mono": "monospace", "title": "sans-serif"}
BUNDLE = Path(__file__).resolve().parent / "app" / "web" / "bundle"  # the fonts the pages ship with
BRAND = Path(__file__).resolve().parent / "app" / "web" / "assets" / "brand"  # the logo the pages ship with
BOX, PAD, GAP = 0.3, 0.13, 0.5  # inches, in a graph: the height of a column's box, the room beside its name, and the height of a row
DASH, BEND, RISE = (0, (4, 2.6)), 0.3, 0.3  # an arrow the graph does not have: its dashes, its bend as a share of its length, and the most it rises, in inches
LOGO, MARK = "dokernel.svg", "mark.svg"  # the mark with the name, and the mark alone for a chart whose title leaves no room
LOGO_HEIGHT, LOGO_GAP = 21 * PX, 14 * PX  # the logo in the head of a card, and the least room between it and the title
SHAPES = ("o", "s", "^", "D", "v")  # the marks of the groups in a chart of the model against a measurement
STACK = 12  # a chart of a trial: the marks that a stack holds at their full size
RING, MARKS = 4.4, (OK, UP)  # a graph on a circle: its height in inches, and the colours of its two groups of marked arrows
SHADES = (OK, ZERO, UP)  # the colours of the groups of thin bars: right, open, wrong
MINUS = "−"

_fonts: dict[str, str] | None = None


def _matplotlib():
    try:
        import matplotlib
        import matplotlib.pyplot  # noqa: F401
    except ImportError as error:
        raise ImportError('charts need matplotlib: pip install "dokernel[plot]"') from error
    return matplotlib


def sfnt(woff: bytes) -> bytes:
    """A WOFF font unpacked into the plain font file inside it, which matplotlib can read."""
    signature, flavor, _, count = struct.unpack(">4sIIH", woff[:14])
    if signature != b"wOFF":
        raise ValueError("not a WOFF font")
    entries = [struct.unpack(">4sIIII", woff[44 + 20 * k : 64 + 20 * k]) for k in range(count)]
    power = 1 << (count.bit_length() - 1)
    header = struct.pack(">IHHHH", flavor, count, power * 16, power.bit_length() - 1, (count - power) * 16)
    records, tables, at = b"", b"", 12 + 16 * count
    for tag, offset, packed, length, checksum in entries:
        data = woff[offset : offset + packed]
        if packed != length:
            data = zlib.decompress(data)
        records += struct.pack(">4sIII", tag, checksum, at, length)
        tables += data + b"\0" * (-length % 4)
        at += length + (-length % 4)
    return header + records + tables


def fonts() -> dict[str, str]:
    """The font to use for each role: the design system's if it can be loaded, else matplotlib's default."""
    global _fonts
    if _fonts is None:
        manager = _matplotlib().font_manager.fontManager
        folder = Path(_matplotlib().get_cachedir()) / "dokernel-fonts"
        chosen = {}
        for role, (name, stem) in FAMILIES.items():
            if name not in {font.name for font in manager.ttflist}:
                try:
                    folder.mkdir(parents=True, exist_ok=True)
                    for packed in sorted(BUNDLE.glob(f"{stem}-latin-*-normal-*.woff")):
                        unpacked = folder / (packed.stem + ".ttf")
                        if not unpacked.exists():
                            unpacked.write_bytes(sfnt(packed.read_bytes()))
                        manager.addfont(str(unpacked))
                except (OSError, ValueError, RuntimeError, struct.error, zlib.error):
                    pass
            chosen[role] = name if name in {font.name for font in manager.ttflist} else FALLBACK[role]
        _fonts = chosen
    return _fonts


def theme() -> dict:
    """The design system as matplotlib settings, for charts of your own: `plt.rcParams.update(plot.theme())`."""
    return {
        "font.family": fonts()["ui"], "font.size": 9.5, "text.color": INK,
        "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": "auto",
        "axes.edgecolor": INK, "axes.linewidth": 0.75, "axes.labelcolor": INK_3, "axes.labelsize": 9.5, "axes.labelpad": 7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.titlesize": 12.5, "axes.titleweight": 700, "axes.titlelocation": "left", "axes.titlepad": 12,
        "xtick.color": INK_3, "xtick.labelsize": 9, "xtick.major.size": 0, "xtick.major.pad": 6,
        "ytick.color": INK, "ytick.labelsize": 10, "ytick.major.size": 0, "ytick.major.pad": 8,
        "grid.color": GRID, "grid.linewidth": 0.75, "legend.frameon": False, "legend.fontsize": 9.5,
    }


@contextlib.contextmanager
def _themed():
    """The theme for the length of one chart. Only the theme's own settings are put back afterwards: a notebook's
    backend switches others on while the first figure is made, and undoing those would hide every later chart."""
    settings, chosen = _matplotlib().rcParams, theme()
    before = {name: settings[name] for name in chosen}
    settings.update(chosen)
    try:
        yield
    finally:
        settings.update(before)


def tint(colour: str, share: float) -> tuple[float, float, float]:
    """A colour at that share over paper, as one solid colour."""
    from matplotlib.colors import to_rgb

    return tuple(share * mark + (1 - share) * ground for mark, ground in zip(to_rgb(colour), to_rgb(PAPER)))


def signed(value: float) -> str:
    size = abs(value)
    text = f"{size:,.0f}" if size >= 100 else f"{size:.1f}" if size >= 10 else f"{size:.2f}"
    if float(text.replace(",", "")) == 0:
        return text
    return ("+" if value > 0 else MINUS) + text


def outline(drawn: str):
    """The `d` of an SVG path as a matplotlib path. Lines and curves only (M L H V Q C Z, either case)."""
    from matplotlib.path import Path as Outline

    points, codes, at, start, command = [], [], (0.0, 0.0), (0.0, 0.0), ""
    parts = re.findall(r"[A-Za-z]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", drawn)
    numbers = {"M": 2, "L": 2, "H": 1, "V": 1, "Q": 4, "C": 6, "Z": 0}
    k = 0
    while k < len(parts):
        if parts[k].isalpha():
            command, k = parts[k], k + 1
        kind, relative = command.upper(), command.islower()
        if kind not in numbers:
            raise ValueError(f"an SVG path command this reader does not know: {command!r}")
        values = [float(value) for value in parts[k : k + numbers[kind]]]
        if len(values) < numbers[kind]:
            raise ValueError("an SVG path that ends in the middle of a command")
        k += numbers[kind]
        if kind == "Z":
            points.append(start)
            codes.append(Outline.CLOSEPOLY)
            at = start
            continue
        if kind == "H":
            pairs = [(values[0] + (at[0] if relative else 0.0), at[1])]
        elif kind == "V":
            pairs = [(at[0], values[0] + (at[1] if relative else 0.0))]
        else:
            pairs = [(x + (at[0] if relative else 0.0), y + (at[1] if relative else 0.0)) for x, y in zip(values[0::2], values[1::2])]
        points.extend(pairs)
        codes.extend({"M": [Outline.MOVETO], "Q": [Outline.CURVE3] * 2, "C": [Outline.CURVE4] * 3}.get(kind, [Outline.LINETO]))
        at = pairs[-1]
        if kind == "M":
            start, command = at, "l" if relative else "L"
    return Outline(points, codes)


@functools.lru_cache(maxsize=None)
def brand(name: str):
    """A drawing from the brand folder: its shapes as (matplotlib path, colour), and its view box (x, y, width, height)."""
    from matplotlib.patches import BoxStyle

    root = ElementTree.parse(BRAND / name).getroot()
    shapes = []

    def read(node, colour):
        colour = node.get("fill", colour)
        tag = node.tag.rsplit("}", 1)[-1]
        if tag == "rect":
            x, y, wide, high = (float(node.get(key, 0)) for key in ("x", "y", "width", "height"))
            shapes.append((BoxStyle.Round(pad=0, rounding_size=float(node.get("rx", 0)))(x, y, wide, high, 1), colour))
        elif tag == "path":
            shapes.append((outline(node.get("d", "")), colour))
        for child in node:
            read(child, colour)

    read(root, "#000000")
    return tuple(shapes), tuple(float(value) for value in root.get("viewBox").split())


def _logo(figure, title) -> None:
    """The DoKernel logo in the head of a card, at the right, level with the title. Left out if the brand file cannot be read."""
    from matplotlib.patches import PathPatch
    from matplotlib.transforms import Affine2D

    width, height = figure.get_size_inches()
    taken = title.get_window_extent().x1 / figure.dpi + LOGO_GAP
    try:
        for name in (LOGO, MARK):
            shapes, (x, y, wide, high) = brand(name)
            scale = LOGO_HEIGHT / high
            left = width - EDGE - wide * scale
            if left >= taken:
                break
        else:
            return
    except (OSError, ValueError, ElementTree.ParseError):
        return
    middle = height - EDGE - title.get_fontsize() / 72 * 0.5
    place = Affine2D().translate(-x, -y).scale(scale, -scale).translate(left, middle + LOGO_HEIGHT / 2) + figure.dpi_scale_trans
    for shape, colour in shapes:
        figure.add_artist(PathPatch(shape, facecolor=colour, edgecolor="none", transform=place, zorder=3))


def _figure(rows: int, row: float, legend: bool, across: int = 1):
    pyplot = _matplotlib().pyplot
    return pyplot.subplots(1, across, sharey=True, figsize=(7, row * rows + 2 * EDGE + HEAD + (KEY if legend else 0) + 0.62))


def _thin(axes) -> None:
    """Where the names of the rows do not fit beside each other, every second one is written, or every third and so on."""
    names = axes.get_xticklabels()
    if not names:
        return
    figure = axes.figure
    wide = max(name.get_window_extent().width for name in names) / figure.dpi
    room = axes.get_position().width * figure.get_size_inches()[0] / len(names)
    every = max(1, math.ceil(1.15 * wide / room))
    for k, name in enumerate(names):
        name.set_visible(k % every == 0)


def _card(figure, axes, title: str, legend: bool, logo: bool, key: float = 1.0, gap: float | None = None) -> None:
    """The window of the design system around a chart: paper, an ink outline, a hard shadow, the title and the logo in its head.
    `key` is the length of a mark in the legend, in letters: 1 for the square of a bar, more for a line. `gap` is the room
    between two charts on one card, in letters; the legend is that of `axes`."""
    from matplotlib.patches import FancyBboxPatch

    width, height = figure.get_size_inches()
    left, top = EDGE / width, 1 - EDGE / height
    figure.tight_layout(pad=0, h_pad=gap, w_pad=gap, rect=(left, (EDGE + DROP) / height, 1 - left, 1 - (EDGE + HEAD + (KEY if legend else 0)) / height))
    head = figure.text(left, top, title, ha="left", va="top", family=fonts()["title"], size=12.5, weight=700, color=INK)
    if legend:
        figure.legend(*axes.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(left, 1 - (EDGE + HEAD - 0.06) / height),
                      ncols=6, borderpad=0, borderaxespad=0, handlelength=key, handleheight=1.0, handletextpad=0.5, columnspacing=1.5)
    figure.patch.set_visible(False)
    shape = f"round,pad=0,rounding_size={RADIUS}"
    for lift, fill, order in ((0.0, INK, -3), (DROP, PAPER, -2)):
        figure.add_artist(FancyBboxPatch(
            (LINE, lift + LINE), width - 2 * LINE, height - DROP - 2 * LINE, boxstyle=shape, transform=figure.dpi_scale_trans,
            facecolor=fill, edgecolor=INK, linewidth=LINE * 72, zorder=order,
        ))
    if logo:
        _logo(figure, head)


def effects(table: pd.DataFrame, *, title: str | None = None, label: str | None = None, logo: bool = True):
    """The table of `DoKernel.effects()` as bars around zero: coral raises the outcome, teal lowers it. Returns the axes.
    `logo=False` leaves the DoKernel logo off the chart."""
    bars = (table.set_index("column")["effect"] if "column" in table.columns else table["effect"]).astype(float).sort_values()
    outcome = table.attrs.get("outcome", "the outcome")
    with _themed():
        figure, axes = _figure(len(bars), 0.44, legend=False)
        for position, value in enumerate(bars):
            if signed(value)[0] == "+":
                line, text, fill = UP, UP_TEXT, tint(UP, UP_FILL)
            elif signed(value)[0] == MINUS:
                line, text, fill = DOWN, DOWN_TEXT, tint(DOWN, DOWN_FILL)
            else:
                line, text, fill = DIM, INK_3, GRID
            axes.barh(position, value, height=0.58, facecolor=fill, edgecolor=line, linewidth=1.3)
            axes.annotate(signed(value), (value, position), xytext=(7 if value >= 0 else -7, 0), textcoords="offset points",
                          ha="left" if value >= 0 else "right", va="center", family=fonts()["mono"], weight=700, size=9.5, color=text)
        axes.set_yticks(range(len(bars)), [str(name) for name in bars.index])
        axes.axvline(0, color=INK, linewidth=0.75)
        axes.margins(x=0.2, y=0.08)
        axes.set_xlabel(label or f"change in {outcome}")
        _card(figure, axes, title or f"What moves {outcome}", legend=False, logo=logo)
    return axes


def compare(table: pd.DataFrame, *, title: str | None = None, label: str | None = None, logo: bool = True, neutral: str = "correlation"):
    """Up to three columns as bars, a group per row. Returns the axes.

    The colour says what a column is. The column called `model`, `predicted` or `dokernel` (if there is none, the last one) is drawn
    in the colour of the model's answers. The column named by `neutral`, by default one called `correlation`, is drawn in
    grey: it is for what the raw table alone would suggest. Any other column is drawn in the colour of a measurement.
    `logo=False` leaves the DoKernel logo off the chart."""
    names = list(table.columns)
    others = [name for name in names if name != neutral]
    if not names or len(others) > 2 or len(names) > 3:
        raise ValueError(f"compare() draws a measurement, the model's answer and, in grey, a column called {neutral!r}: three columns at most")
    model = next((name for name in others if str(name).lower() in ("model", "predicted", "dokernel")), others[-1] if len(others) == 2 else None)
    kinds = {neutral: (DIM, GRID), model: (COMPUTED, tint(COMPUTED, COMPUTED_FILL))}
    styles = [kinds.get(name, (OBSERVED, OBSERVED_FILL)) for name in names]
    thickness = 0.76 / len(table.columns)
    with _themed():
        row = (0.56 if len(names) < 3 else 0.74) * (0.62 if len(table) > 12 else 1.0)  # a long table gets thinner rows
        figure, axes = _figure(len(table), row, legend=True)
        for k, (name, (line, fill)) in enumerate(zip(names, styles)):
            places = [row + (k - (len(table.columns) - 1) / 2) * thickness for row in range(len(table))]
            axes.barh(places, table[name].astype(float), height=thickness * 0.86, facecolor=fill, edgecolor=line, linewidth=1.3, label=str(name))
        axes.set_yticks(range(len(table)), [str(name) for name in table.index])
        axes.invert_yaxis()
        axes.grid(axis="x")
        axes.set_axisbelow(True)
        axes.axvline(0, color=INK, linewidth=0.75)
        axes.xaxis.set_major_formatter(lambda value, _: (f"{value:,.0f}" if float(value).is_integer() else f"{value:,g}").replace("-", MINUS))
        axes.margins(x=0.06, y=min(0.06, 0.6 / len(table)))  # a long table keeps half a row of room, not a share of its length
        if label:
            axes.set_xlabel(label)
        _card(figure, axes, title or "Measured and computed", legend=True, logo=logo)
    return axes


def _gap(axes, start: float, end: float, height: float, name: str, colour: str, below: bool = False, room: float = 1.0) -> None:
    """An arrow between the levels of two arms, with the difference between them written beside it.

    The words are on a ground of paper, so that the line of a mean does not go through them when the two arms are close.
    `room` is the height of a line of words, in marks of a stack."""
    axes.text((start + end) / 2, height + (-0.7 if below else 0.5) * room, f"{name}: {signed(end - start)}", ha="center",
              va="top" if below else "bottom", color=colour, bbox={"facecolor": PAPER, "edgecolor": "none", "pad": 2})
    axes.annotate("", (end, height), (start, height), arrowprops={"arrowstyle": "<->", "color": colour, "shrinkA": 7, "shrinkB": 7})


def trial(table: pd.DataFrame, *, treatment: str, outcome: str, model=None, sizes=(100, 1_000, 10_000), arms=("held back", "treated"),
          unit: str = "unit", source: str = "trial", title: str | None = None, label: str | None = None, logo: bool = True):
    """A trial with two arms, from a table with one row per unit, as two charts on one card. Returns the two axes.

    The top chart shows why rows are put into groups. For the rows as they are and for each of `sizes`, a bar covers the
    middle 95% of the rows of an arm and a line marks their mean. A group is the mean outcome of that many rows of one
    arm, in the order of the table; rows that do not fill a group are left out. The bottom chart shows every group of
    the largest size as a mark, the mean of each arm as a dashed line, and the distance between the two means, which is
    what the trial found. With `sizes=()` there are no groups: the top chart shows the rows as they are, and a mark of
    the bottom chart is the mean of an arm.

    `model` is the model's answer for the two arms, the arm with the lower treatment value first: for each arm, the
    `baseline + effect` of `DoKernel.set()`. `arms` names the two arms in the same order and `unit` says what a row is.
    `source` is the word the chart writes before the distance between the two means: give another word when the two
    arms do not come from a trial. `logo=False` leaves the DoKernel logo off the chart."""
    table = table[[treatment, outcome]].dropna().astype(float)
    if table[treatment].nunique() != 2:
        raise ValueError(f"trial() compares two arms, and {treatment!r} holds {table[treatment].nunique()} values")
    answers = None if model is None else [float(value) for value in model]
    if answers is not None and len(answers) != 2:
        raise ValueError("`model` is the model's answer for each of the two arms")
    rows = [(1, [part for _, part in table.groupby(treatment)[outcome]])]
    for size in sorted(sizes):
        found = table.groupby([treatment, table.groupby(treatment).cumcount() // size])[outcome].agg(["mean", "size"])
        parts = [part for _, part in found.loc[found["size"] == size, "mean"].groupby(level=0)]
        if len(parts) != 2:
            raise ValueError(f"an arm of the table has fewer than {size:,} rows: give smaller `sizes`")
        rows.append((size, parts))
    styles = [("s", DIM, GRID), ("o", OBSERVED, OBSERVED_FILL)]  # the mark, the line and the fill of each arm
    bands = [[part.quantile([0.025, 0.975]).tolist() for part in parts] for _, parts in rows]
    edges = [edge for row in (bands[1:] or bands) for band in row for edge in band]  # with no groups, the scale is that of the rows
    room = 0.125 * (max(edges) - min(edges)) or 1.0
    low, high = min(edges) - room, max(edges) + room  # the scale of the top chart is that of the groups
    beyond = 0.02 * (high - low)  # and it ends close to where the outcome ends: a rate has no room below zero
    low, high = max(low, table[outcome].min() - beyond), min(high, table[outcome].max() + beyond)
    with _themed():
        figure, (top, bottom) = _matplotlib().pyplot.subplots(2, 1, figsize=(7, 0.5 * len(rows) + 5.0), height_ratios=[0.5 * len(rows), 2.0])
        for row, ((_, parts), found) in enumerate(zip(rows, bands)):
            if any(start < low or end > high for start, end in found):  # single rows can lie far outside the scale of the groups
                two = table[outcome].nunique() == 2
                first, last = (table[outcome].min(), table[outcome].max()) if two else (min(start for start, _ in found), max(end for _, end in found))
                note = f"every row is {first:.3g} or {last:.3g}" if two else f"most rows are between {first:.3g} and {last:.3g}"
                top.text(0.02, row, note + ", outside this scale", transform=top.get_yaxis_transform(), va="center", color=INK_3)
                continue
            for k, (part, (start, end), (_, line, fill)) in enumerate(zip(parts, found, styles)):
                place = row + 0.36 * (k - 0.5)
                top.barh(place, end - start, left=start, height=0.28, facecolor=fill, edgecolor=line, linewidth=1.3)
                top.plot([part.mean()] * 2, [place - 0.2, place + 0.2], color=INK, linewidth=2)
        names = [f"{size:,} {unit}{'' if size == 1 else 's'} per row\n{sum(len(part) for part in parts):,} rows" for size, parts in rows]
        top.set_yticks(range(len(rows)), names)
        top.set(xlim=(low, high), ylim=(len(rows) - 0.4, -0.6), xlabel=label or outcome)
        top.grid(axis="x")
        top.set_axisbelow(True)
        top.set_title("Bar: the middle 95% of the rows of an arm. Line: their mean.", loc="left", size=9)

        size, parts = rows[-1]
        if size == 1:  # no groups: single rows lie too far from the means for a zoomed chart, so the mark of an arm is its mean
            parts = [pd.Series([part.mean()], index=[arm]) for arm, part in enumerate(parts)]
        every = pd.concat(parts).sort_values()
        step = (every.iloc[-1] - every.iloc[0]) / 40 or 1.0
        apart = every.drop_duplicates().diff().dropna()
        if len(apart) and apart.min() > step / 2:  # the means lie on a grid about as wide as a stack: each value of the grid has its own stack
            step = float(apart.min())
        level = every.groupby((every / step).round()).cumcount()  # groups with nearly the same mean are stacked
        room = max(1.0, (level.max() + 1) / STACK)  # a taller stack has smaller marks, and the room for the words grows with it
        for part, name, (mark, line, fill) in zip(parts, arms, styles):
            bottom.scatter(part, level.reindex(part.index), marker=mark, s=30 / room, facecolor=fill, edgecolor=line, linewidth=1 / room ** 0.5, label=str(name))
            bottom.axvline(part.mean(), color=INK, linewidth=1, linestyle="--", label="mean of an arm" if part is parts[-1] else None)
        above = level.max() + 1.5 * room
        _gap(bottom, parts[0].mean(), parts[1].mean(), above, source, INK, room=room)
        if answers is not None:
            bottom.scatter(answers, [-2 * room] * 2, marker="o", s=90, facecolor=COMPUTED, edgecolor=INK, zorder=4, label="dokernel")
            _gap(bottom, *answers, -2 * room, "dokernel", COMPUTED, below=True, room=room)
        bottom.set(yticks=[], ylim=((-1 if answers is None else -4.6) * room, above + 2.4 * room), xlabel=label or outcome)
        bottom.grid(axis="x")
        bottom.set_axisbelow(True)
        bottom.set_title("Zoomed: each mark is the mean of an arm" if size == 1 else f"{size:,} {unit}s per row, zoomed: each mark is one row", loc="left", size=9)
        _card(figure, bottom, title or f"What {treatment} does to {outcome}", legend=True, logo=logo, key=1.6, gap=1.6)
    return top, bottom


def match(table: pd.DataFrame, *, measured: str = "measured", model: str = "dokernel", group: str | None = None,
          line: str = "exact match", title: str | None = None, label: str | None = None, logo: bool = True):
    """The model's answers against measurements, a mark for each row of the table. Returns the axes.

    The measurement is read along the bottom and the model's answer up the side, on the same scale. A mark on the dashed
    line is an answer equal to its measurement; the further a mark is from the line, the further the answer is off.
    `measured` and `model` name the two columns. `group` names a column that gives each mark its shape, five shapes at
    most, with a legend. `label` says what the numbers are. `logo=False` leaves the DoKernel logo off the chart.

    Any two columns can be put against each other this way, for example two answers of the model to two questions; `line`
    then says in the legend what the dashed line stands for."""
    across, up = table[measured].astype(float), table[model].astype(float)
    kinds = [None] if group is None else list(dict.fromkeys(table[group]))
    if len(kinds) > len(SHAPES):
        raise ValueError(f"match() has {len(SHAPES)} shapes of mark, and {group!r} holds {len(kinds)} groups")
    least, most = min(across.min(), up.min(), 0.0), max(across.max(), up.max(), 0.0)
    room = 0.08 * (most - least) or 1.0
    low, high = least - room, most + room
    with _themed():
        figure, axes = _matplotlib().pyplot.subplots(figsize=(7, 5.9))
        for shape, kind in zip(SHAPES, kinds):
            rows = slice(None) if kind is None else (table[group] == kind).to_numpy()
            axes.scatter(across[rows], up[rows], marker=shape, s=44, facecolor=tint(COMPUTED, COMPUTED_FILL), edgecolor=COMPUTED, linewidth=1.3,
                         label=None if kind is None else str(kind), zorder=3)
        axes.plot([low, high], [low, high], color=INK, linewidth=1, linestyle="--", label=line)
        axes.axhline(0, color=INK, linewidth=0.75)
        axes.axvline(0, color=INK, linewidth=0.75)
        axes.set(xlim=(low, high), ylim=(low, high), aspect="equal",
                 xlabel=f"{measured}: {label}" if label else str(measured), ylabel=f"{model}: {label}" if label else str(model))
        axes.tick_params(axis="y", labelsize=9, colors=INK_3, pad=6)
        axes.grid(True)
        axes.set_axisbelow(True)
        _card(figure, axes, title or "The model against the measurement", legend=True, logo=logo, key=1.6)
    return axes


def bars(table: pd.DataFrame, *, value: str, group: str | None = None, order=None, width: str | None = None, lines=(),
         rows: str | None = None, title: str | None = None, label: str | None = None, logo: bool = True):
    """One thin upright bar for each row of the table, in the order of the table. Returns the axes.

    It is for a hundred rows or so, where a row has no room for a name. `value` names the column of the heights.
    `group` names a column that colours the bars and goes in the legend: the first group in green, the second in grey
    and the third in coral, so it is for what a model got right, what is open and what it got wrong. `order` lists
    the groups in that order; without it, it is the order in which they first appear. `width` names a column that gives each
    bar its width, for rows that do not count the same; a group then takes the share of the chart that it has of the
    total. `lines` are heights at which a dashed line is drawn across. `label` says what a height is, and `rows` what the bars are and how
    they are ordered. `logo=False` leaves the DoKernel logo off the chart."""
    heights = table[value].astype(float).to_numpy()
    wide = table[width].astype(float).to_numpy() if width else heights * 0 + 1.0
    wide = wide / wide.mean()
    middle = wide.cumsum() - wide / 2 - 0.5
    kinds = [None] if group is None else list(dict.fromkeys([*(order if order is not None else ()), *table[group]]))
    if len(kinds) > len(SHADES):
        raise ValueError(f"bars() has {len(SHADES)} colours, and {group!r} holds {len(kinds)} groups")
    with _themed():
        figure, axes = _figure(1, 3.0, legend=group is not None)
        for colour, kind in zip(SHADES, kinds):
            chosen = [k for k in range(len(table)) if kind is None or table[group].iloc[k] == kind]
            if not chosen:
                continue
            axes.bar(middle[chosen], heights[chosen], width=0.8 * wide[chosen], color=COMPUTED if kind is None else colour, linewidth=0,
                     label=None if kind is None else str(kind))
        for height in lines:
            axes.axhline(height, color=INK_3, linewidth=0.9, linestyle=DASH)
        axes.axhline(0, color=INK, linewidth=0.75)
        axes.spines["bottom"].set_visible(False)
        axes.set_xticks([])
        axes.set_xlim(-0.8, len(table) - 0.2)
        axes.tick_params(axis="y", labelsize=9, colors=INK_3, pad=6)
        axes.grid(axis="y")
        axes.set_axisbelow(True)
        axes.margins(y=0.08)
        if rows:
            axes.set_xlabel(rows)
        if label:
            axes.set_ylabel(label)
        _card(figure, axes, title or str(value), legend=group is not None, logo=logo)
    return axes


def lines(table, *, ranges=None, neutral: str = "correlation", rows: str | None = None,
          title: str | None = None, label: str | None = None, logo: bool = True):
    """Up to three columns as lines over the rows of a table, a mark for each row. Returns the axes.

    `table` is one table, or a mapping from a name to a table for charts side by side on one card: each table is a
    chart with its name above it, all on one scale, and the list of their axes comes back. The tables have the same
    columns. Where the names of the rows do not fit beside each other, every second one is written.

    It is for rows that have an order, such as groups from low to high. The colour says what a column is, as in
    `compare`: the column called `model`, `predicted` or `dokernel` (if there is none, the last one) is drawn in the
    colour of the model's answers, the column named by `neutral` in grey, and any other column in the colour of a
    measurement.

    `ranges` maps a column to the two columns that hold the low end and the high end of its range. A range is drawn as
    an upright bar through the mark, and those two columns are not drawn as lines. `label` says what the numbers are
    and `rows` what the rows are. `logo=False` leaves the DoKernel logo off the chart."""
    several = isinstance(table, dict)
    tables = dict(table) if several else {None: table}
    if not tables:
        raise ValueError("lines() draws at least one table")
    first = next(iter(tables.values()))
    if any(list(found.columns) != list(first.columns) for found in tables.values()):
        raise ValueError("the tables that lines() draws side by side have the same columns")
    ends = {name: tuple(pair) for name, pair in (ranges or {}).items()}
    names = [name for name in first.columns if not any(name in pair for pair in ends.values())]
    others = [name for name in names if name != neutral]
    if not names or len(others) > 2 or len(names) > 3:
        raise ValueError(f"lines() draws a measurement, the model's answer and, in grey, a column called {neutral!r}: three lines at most")
    model = next((name for name in others if str(name).lower() in ("model", "predicted", "dokernel")), others[-1] if len(others) == 2 else None)
    with _themed():
        figure, drawn = _figure(1, 3.2, legend=True, across=len(tables))
        charts = list(drawn) if len(tables) > 1 else [drawn]
        for axes, (heading, found) in zip(charts, tables.items()):
            for k, name in enumerate(names):
                colour = DIM if name == neutral else COMPUTED if name == model else OBSERVED
                places = [row + (k - (len(names) - 1) / 2) * 0.09 for row in range(len(found))]
                if name in ends:
                    low, high = (found[column].astype(float) for column in ends[name])
                    axes.vlines(places, low, high, color=tint(colour, 0.5), linewidth=1.6, zorder=2)
                axes.plot(places, found[name].astype(float), color=colour, linewidth=1.5 if name == neutral else 2.0, marker="o", markersize=7.5,
                          markeredgecolor=PAPER, markeredgewidth=1.5, label=str(name), zorder=3)
            axes.axhline(0, color=INK, linewidth=0.75)
            axes.spines["bottom"].set_visible(False)
            axes.set_xticks(range(len(found)), [str(name) for name in found.index])
            axes.tick_params(axis="x", labelsize=10, colors=INK)
            axes.tick_params(axis="y", labelsize=9, colors=INK_3, pad=6)
            axes.yaxis.set_major_formatter(lambda value, _: (f"{value:,.0f}" if float(value).is_integer() else f"{value:,g}").replace("-", MINUS))
            axes.set_xlim(-0.5, len(found) - 0.5)
            axes.grid(axis="y")
            axes.set_axisbelow(True)
            axes.margins(y=0.08)
            if heading is not None:
                axes.set_title(str(heading), loc="left", size=9)
            if rows:
                axes.set_xlabel(rows)
        if label:
            charts[0].set_ylabel(label)
        _card(figure, charts[0], title or "Measured and computed", legend=True, logo=logo, key=2.2, gap=1.6)
        for axes in charts:
            _thin(axes)
    return charts if several else charts[0]


def _pairs(arrows) -> list[tuple]:
    if isinstance(arrows, pd.DataFrame):
        return [(cause, effect) for cause in arrows.index for effect in arrows.columns if arrows.loc[cause, effect]]
    return [(cause, effect) for cause, effect in arrows]


def layers(arrows) -> list[list]:
    """The columns of a causal graph from left to right, as layers: a column sits one layer after the last of its causes.
    Inside a layer the columns are ordered to keep the arrows from crossing more than they must.

    `arrows` is a list of (cause, effect) pairs, or a table in which a row is a cause of every column where it
    holds something other than zero."""
    pairs = _pairs(arrows)
    names = list(dict.fromkeys(name for pair in pairs for name in pair))
    if not names:
        raise ValueError("a graph needs at least one arrow")
    causes = {name: [cause for cause, effect in pairs if effect == name] for name in names}
    effects = {name: [effect for cause, effect in pairs if cause == name] for name in names}
    depth: dict = {}
    while len(depth) < len(names):
        ready = [name for name in names if name not in depth and all(cause in depth for cause in causes[name])]
        if not ready:
            raise ValueError("a causal graph cannot run in a circle: " + ", ".join(str(name) for name in names if name not in depth))
        depth.update({name: 1 + max((depth[cause] for cause in causes[name]), default=-1) for name in ready})
    order = [[name for name in names if depth[name] == level] for level in range(1 + max(depth.values()))]
    sweeps = [(level, causes) for level in range(1, len(order))] + [(level, effects) for level in range(len(order) - 2, -1, -1)]
    for level, ties in sweeps * 2:
        place = {name: (k + 0.5) / len(layer) for layer in order for k, name in enumerate(layer)}
        order[level].sort(key=lambda name: sum(place[other] for other in ties[name]) / len(ties[name]) if ties[name] else place[name])
    return order


def _blocked(boxes, start, end) -> bool:
    (x, y), (far, high) = start, end
    points = [(x + (far - x) * step / 60, y + (high - y) * step / 60) for step in range(61)]
    return any(box.get_x() < across < box.get_x() + box.get_width() and box.get_y() < up < box.get_y() + box.get_height() for box in boxes for across, up in points)


def graph(arrows, *, title: str | None = None, outcome=None, marked=(), mark: str | None = None, weights=None, logo: bool = True):
    """A causal graph: a box for each column and an arrow from each cause to its effect, causes at the left. Returns the axes.

    `arrows` is a list of (cause, effect) pairs, or a table in which a row is a cause of every column where it
    holds something other than zero. The graph is yours to give: it is what is known about the table, not something the
    model works out. `outcome` names a column to fill in the colour of a measurement.

    `marked` is a list of arrows to draw in the colour of the model's answers, and `mark` says in the legend what they
    stand for. A marked arrow that is in the graph is drawn solid. One that is not is drawn dashed. It is bent where a
    straight line would lie on the arrow the other way round, so an arrow the model reads the wrong way round can sit
    beside the true one, and where a straight line would cross the box of another column.

    `weights` writes a number on an arrow, such as the effect that the model gives for it: a mapping from a
    (cause, effect) pair to the number. The pair is an arrow of the graph or a marked arrow.
    `logo=False` leaves the DoKernel logo off the chart."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    known, extra = _pairs(arrows), list(dict.fromkeys(_pairs(marked)))
    numbers = dict(weights or {})
    undrawn = [pair for pair in numbers if pair not in known and pair not in extra]
    if undrawn:
        raise ValueError("a weight goes on an arrow of the graph or a marked arrow, and these are neither: " + ", ".join(f"{cause} -> {effect}" for cause, effect in undrawn))
    columns = layers(known)
    names = [name for layer in columns for name in layer]
    unknown = [name for pair in extra for name in pair if name not in names]
    if unknown:
        raise ValueError("a marked arrow joins columns of the graph, and these are not in it: " + ", ".join(str(name) for name in dict.fromkeys(unknown)))
    if any(cause == effect for cause, effect in extra):
        raise ValueError("a marked arrow joins two columns, not a column and itself")
    legend = bool(mark and extra)
    with _themed():
        figure, axes = _figure(max(len(layer) for layer in columns), GAP, legend=legend)
        axes.axis("off")
        if legend:
            axes.plot([], [], color=COMPUTED, linewidth=1.8, linestyle="-" if any(pair in known for pair in extra) else (0, (2.4, 1.6)), label=mark)
        _card(figure, axes, title or "What causes what", legend=legend, logo=logo, key=2.4)
        wide, tall = figure.get_size_inches() * axes.get_position().size
        axes.set_xlim(0, wide)
        axes.set_ylim(0, tall)
        words = {name: axes.text(0, 0, str(name), ha="center", va="center", size=10, color=INK, zorder=3) for name in names}
        width = {name: words[name].get_window_extent().width / figure.dpi + 2 * PAD for name in names}
        first, last = max(width[name] for name in columns[0]) / 2 + LINE, wide - max(width[name] for name in columns[-1]) / 2 - LINE
        boxes = {}
        for level, layer in enumerate(columns):
            for k, name in enumerate(layer):
                x, y = first + (last - first) * level / (len(columns) - 1), tall * (1 - (k + 0.5) / len(layer))
                words[name].set_position((x, y))
                line, fill = (OBSERVED, OBSERVED_FILL) if name == outcome else (INK, PAPER)
                boxes[name] = axes.add_patch(FancyBboxPatch(
                    (x - width[name] / 2, y - BOX / 2), width[name], BOX, boxstyle=f"round,pad=0,rounding_size={BOX / 3}",
                    facecolor=fill, edgecolor=line, linewidth=1.3, zorder=2, clip_on=False,
                ))
        for cause, effect in list(dict.fromkeys(known)) + [pair for pair in extra if pair not in known]:
            found, lacking = (cause, effect) in extra, (cause, effect) not in known
            (x, y), (far, high) = words[cause].get_position(), words[effect].get_position()
            middle, length = (y + high) / 2, ((far - x) ** 2 + (high - y) ** 2) ** 0.5
            up = middle >= tall / 2  # bend towards the nearer edge of the card, away from the other arrows
            outward = (1 if up else -1) * (1 if far < x else -1)
            if lacking and _blocked([box for name, box in boxes.items() if name not in (cause, effect)], (x, y), (far, high)):
                bend = outward * 2 * (tall - middle if up else middle) / length  # round the box in its way: as far out as the edge of the card
            elif lacking and ((effect, cause) in known or (effect, cause) in extra):
                bend = outward * min(BEND, 2 * RISE / length)
            else:
                bend = 0
            axes.add_patch(FancyArrowPatch(
                (x, y), (far, high), patchA=boxes[cause], patchB=boxes[effect], shrinkA=0, shrinkB=2,
                arrowstyle="-|>,head_length=0.55,head_width=0.24", mutation_scale=10, connectionstyle=f"arc3,rad={bend}",
                color=COMPUTED if found else INK, linewidth=1.8 if found else 1.0, linestyle=DASH if lacking else "-",
                zorder=1.5 if found else 1, clip_on=False,
            ))
            if (cause, effect) in numbers:
                across = abs(far - x)
                share = 0.5 + (width[cause] - width[effect]) / (4 * across) if across > max(width[cause], width[effect]) else 0.5  # the middle of the part between the two boxes
                bow = 2 * share * (1 - share) * bend  # how far the bent line is from the straight one there
                axes.text(x + share * (far - x) + bow * (high - y), y + share * (high - y) - bow * (far - x), signed(numbers[(cause, effect)]),
                          ha="center", va="center", size=9, color=COMPUTED if found else INK, zorder=4,
                          bbox={"facecolor": PAPER, "edgecolor": "none", "pad": 1.5})
    return axes


def circle(arrows, *, marked=None, title: str | None = None, logo: bool = True):
    """A causal graph with its columns on a circle: a dot for each column and an arrow from each cause to its effect.
    Returns the axes.

    `arrows` is a list of (cause, effect) pairs, or a table in which a row is a cause of every column where it holds
    something other than zero. The columns go round the circle clockwise from the top, in the order given: for a
    table, its rows and then its columns. The arrows of the graph are thin, dashed and grey.

    `marked` maps a name to a list of arrows, which are drawn thick and in colour, with the name in the legend: the
    first group in green, the second in coral. It is for what a model got right and what it got wrong, two groups at
    most. A marked arrow need not be in the graph. `logo=False` leaves the DoKernel logo off the chart."""
    from matplotlib.patches import FancyArrowPatch

    known = list(dict.fromkeys(_pairs(arrows)))
    names = [*arrows.index, *arrows.columns] if isinstance(arrows, pd.DataFrame) else [name for pair in known for name in pair]
    names = list(dict.fromkeys(names))
    if not known:
        raise ValueError("a graph needs at least one arrow")
    groups = {str(name): list(dict.fromkeys(_pairs(pairs))) for name, pairs in (marked or {}).items()}
    if len(groups) > len(MARKS):
        raise ValueError(f"circle() has {len(MARKS)} colours for marked arrows, and {len(groups)} groups were given")
    coloured = [pair for pairs in groups.values() for pair in pairs]
    unknown = [name for pair in coloured for name in pair if name not in names]
    if unknown:
        raise ValueError("a marked arrow joins columns of the graph, and these are not in it: " + ", ".join(str(name) for name in dict.fromkeys(unknown)))
    if any(cause == effect for cause, effect in known + coloured):
        raise ValueError("an arrow joins two columns, not a column and itself")
    plain = [pair for pair in known if pair not in coloured]
    with _themed():
        figure, axes = _figure(1, RING, legend=bool(groups))
        axes.axis("off")
        if groups and plain:
            axes.plot([], [], color=DIM, linewidth=1.0, linestyle=DASH, label="an arrow of the graph")
        for name, colour in zip(groups, MARKS):
            axes.plot([], [], color=colour, linewidth=2.2, label=name)
        _card(figure, axes, title or "What causes what", legend=bool(groups), logo=logo, key=2.4)
        wide, tall = figure.get_size_inches() * axes.get_position().size
        axes.set_xlim(0, wide)
        axes.set_ylim(0, tall)
        radius, place = tall / 2 - 0.34, {}
        for k, name in enumerate(names):
            turn = math.pi / 2 - 2 * math.pi * k / len(names)
            across, up = math.cos(turn), math.sin(turn)
            place[name] = (wide / 2 + radius * across, tall / 2 + radius * up)
            side = "center" if abs(across) < 0.2 else "left" if across > 0 else "right"
            axes.text(wide / 2 + (radius + 0.14) * across, tall / 2 + (radius + 0.14) * up, str(name), ha=side,
                      va="center" if side != "center" else "bottom" if up > 0 else "top", size=10, color=INK, zorder=4)
        axes.scatter(*zip(*place.values()), s=52, color=DIM, zorder=3, clip_on=False)
        styles = [(plain, DIM, 1.0, DASH, 8, 1)] + [(pairs, colour, 2.2, "-", 12, 2) for pairs, colour in zip(groups.values(), MARKS)]
        for pairs, colour, width, dashes, head, order in styles:
            for cause, effect in pairs:
                axes.add_patch(FancyArrowPatch(
                    place[cause], place[effect], shrinkA=5, shrinkB=6, arrowstyle="-|>,head_length=0.55,head_width=0.24", mutation_scale=head,
                    color=colour, linewidth=width, linestyle=dashes, zorder=order, clip_on=False,
                ))
    return axes
