from __future__ import annotations

import json
import re
import struct
import sys
import unittest
import zlib
from pathlib import Path
from unittest import mock

import matplotlib

matplotlib.use("Agg")

import pandas as pd
from matplotlib import pyplot
from matplotlib.colors import to_hex, to_rgb
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path as Outline
from matplotlib.transforms import Bbox

from dokernel import plot

ROOT = Path(__file__).resolve().parents[1]
TOKENS = json.loads((ROOT / "dokernel" / "app" / "client" / "tokens.json").read_text())
COLOURS = {token["name"]: token["value"] for token in TOKENS["color"]["tokens"]}


def css(value: str) -> tuple[str, float]:
    red, green, blue, share = re.fullmatch(r"rgba\((\d+), *(\d+), *(\d+), *([\d.]+)\)", value).groups()
    return f"#{int(red):02X}{int(green):02X}{int(blue):02X}", float(share)


def woff(tables: dict[bytes, bytes], packed: set[bytes]) -> bytes:
    body, records, at = b"", b"", 44 + 20 * len(tables)
    for tag, data in sorted(tables.items()):
        stored = zlib.compress(data) if tag in packed else data
        records += struct.pack(">4sIIII", tag, at, len(stored), len(data), 7)
        body += stored + b"\0" * (-len(stored) % 4)
        at += len(stored) + (-len(stored) % 4)
    return struct.pack(">4sIIHHIHHIIIII", b"wOFF", 0x00010000, at, len(tables), 0, 0, 1, 0, 0, 0, 0, 0, 0) + records + body


def faces(axes) -> list[str]:
    return [to_hex(bar.get_facecolor()).upper() for bar in axes.patches]


def edges(axes) -> list[str]:
    return [to_hex(bar.get_edgecolor()).upper() for bar in axes.patches]


class TokenTests(unittest.TestCase):
    def test_the_colours_are_the_tokens(self):
        named = {"ink": plot.INK, "ink-3": plot.INK_3, "dim": plot.DIM, "paper": plot.PAPER, "grid": plot.GRID, "up": plot.UP, "up-t": plot.UP_TEXT,
                 "down": plot.DOWN, "down-t": plot.DOWN_TEXT, "y": plot.OBSERVED, "y-fill": plot.OBSERVED_FILL, "fx": plot.COMPUTED}
        for name, value in named.items():
            with self.subTest(token=name):
                self.assertEqual(value, COLOURS[name])

    def test_the_fills_are_the_tokens(self):
        for name, colour, share in (("up-fill", plot.UP, plot.UP_FILL), ("down-fill", plot.DOWN, plot.DOWN_FILL), ("fx-fill", plot.COMPUTED, plot.COMPUTED_FILL)):
            with self.subTest(token=name):
                self.assertEqual(css(COLOURS[name]), (colour, share))

    def test_the_card_is_the_tokens(self):
        radius = {token["name"]: token["value"] for token in TOKENS["radius"]["tokens"]}
        shadow = {token["name"]: token["value"] for token in TOKENS["shadow"]["tokens"]}
        self.assertEqual(f"{plot.LINE / plot.PX:g}px", TOKENS["line"]["tokens"][0]["value"])
        self.assertEqual(f"{plot.RADIUS / plot.PX:g}px", radius["r-control"])
        self.assertTrue(shadow["window"].startswith(f"0 {plot.DROP / plot.PX:g}px 0 {plot.INK}"))

    def test_the_fonts_are_the_tokens(self):
        for role, (name, _) in plot.FAMILIES.items():
            with self.subTest(role=role):
                self.assertEqual(TOKENS["type"]["families"][role].split(",")[0].strip("'"), name)


class FontTests(unittest.TestCase):
    def test_a_woff_font_unpacks_into_its_tables(self):
        tables = {b"cmap": b"abcde", b"glyf": b"g" * 400, b"head": b"12345678"}
        font = plot.sfnt(woff(tables, packed={b"glyf"}))
        version, count, search, selector, shift = struct.unpack(">IHHHH", font[:12])
        self.assertEqual((version, count, search, selector, shift), (0x00010000, 3, 32, 1, 16))
        for k, (tag, data) in enumerate(sorted(tables.items())):
            name, checksum, offset, length = struct.unpack(">4sIII", font[12 + 16 * k : 28 + 16 * k])
            self.assertEqual((name, checksum, length), (tag, 7, len(data)))
            self.assertEqual(offset % 4, 0)
            self.assertEqual(font[offset : offset + length], data)

    def test_anything_else_is_refused(self):
        with self.assertRaisesRegex(ValueError, "WOFF"):
            plot.sfnt(b"OTTO" + b"\0" * 60)

    def test_every_bundled_font_unpacks(self):
        packed = sorted(plot.BUNDLE.glob("*.woff"))
        self.assertGreaterEqual(len(packed), 10)
        for path in packed:
            with self.subTest(font=path.name):
                font = plot.sfnt(path.read_bytes())
                count = struct.unpack(">H", font[4:6])[0]
                tags = [font[12 + 16 * k : 16 + 16 * k] for k in range(count)]
                self.assertIn(b"cmap", tags)
                self.assertEqual(tags, sorted(tags))

    def test_the_design_fonts_are_used(self):
        self.assertEqual(plot.fonts(), {role: name for role, (name, _) in plot.FAMILIES.items()})

    def test_a_font_that_cannot_be_loaded_falls_back(self):
        with mock.patch.object(plot, "_fonts", None), mock.patch.dict(plot.FAMILIES, {"ui": ("No Such Font", "no-such-font")}):
            self.assertEqual(plot.fonts()["ui"], "sans-serif")


class OutlineTests(unittest.TestCase):
    def test_a_path_becomes_an_outline(self):
        drawn = plot.outline("M0 0H10V10Q5 15 0 10Z")
        self.assertEqual(drawn.vertices.tolist(), [[0, 0], [10, 0], [10, 10], [5, 15], [0, 10], [0, 0]])
        self.assertEqual(drawn.codes.tolist(), [Outline.MOVETO, Outline.LINETO, Outline.LINETO, Outline.CURVE3, Outline.CURVE3, Outline.CLOSEPOLY])

    def test_small_letters_count_from_the_last_point(self):
        drawn = plot.outline("m1 1l2 0v2h-2zm4 0c1 0 2 1 2 2")
        self.assertEqual(drawn.vertices.tolist(), [[1, 1], [3, 1], [3, 3], [1, 3], [1, 1], [5, 1], [6, 1], [7, 2], [7, 3]])
        self.assertEqual(drawn.codes.tolist()[5:], [Outline.MOVETO] + [Outline.CURVE4] * 3)

    def test_points_after_a_move_are_lines(self):
        drawn = plot.outline("M0 0 5 0 5 5")
        self.assertEqual(drawn.vertices.tolist(), [[0, 0], [5, 0], [5, 5]])
        self.assertEqual(drawn.codes.tolist(), [Outline.MOVETO, Outline.LINETO, Outline.LINETO])

    def test_numbers_may_run_together(self):
        self.assertEqual(plot.outline("M.5-1.5L1e1.25").vertices.tolist(), [[0.5, -1.5], [10, 0.25]])

    def test_an_unknown_command_is_refused(self):
        with self.assertRaisesRegex(ValueError, "does not know"):
            plot.outline("M0 0A5 5 0 0 1 10 10")

    def test_a_path_that_stops_short_is_refused(self):
        with self.assertRaisesRegex(ValueError, "ends in the middle"):
            plot.outline("M0 0L5")


class BrandTests(unittest.TestCase):
    def test_the_logo_is_the_mark_and_the_name(self):
        shapes, box = plot.brand(plot.LOGO)
        self.assertEqual(box, (2.5, -1.5, 293.59, 67.0))
        self.assertEqual([colour for _, colour in shapes], ["#0b0b0b"] * 6 + ["#2f6bff", "#4da3ff", "#8fd0ff", "#0b0b0b"])
        letters = shapes[-1][0]
        self.assertEqual(int((letters.codes == Outline.MOVETO).sum()), int((letters.codes == Outline.CLOSEPOLY).sum()))
        self.assertGreater(letters.get_extents().x0, 64)
        self.assertLess(letters.get_extents().x1, 2.5 + 293.59)

    def test_the_mark_alone_takes_its_colour_from_its_group(self):
        shapes, box = plot.brand(plot.MARK)
        self.assertEqual(box, (0.0, 0.0, 64.0, 64.0))
        self.assertEqual([colour for _, colour in shapes], ["#0b0b0b"] * 6 + ["#2f6bff", "#4da3ff", "#8fd0ff"])
        for shape, _ in shapes:
            self.assertEqual((shape.get_extents().width, shape.get_extents().height), (14.0, 14.0))

    def test_the_squares_of_the_logo_and_of_the_mark_are_the_same(self):
        logo, mark = plot.brand(plot.LOGO)[0], plot.brand(plot.MARK)[0]
        for (one, _), (other, _) in zip(logo, mark):
            self.assertEqual(one.get_extents().bounds, other.get_extents().bounds)


class SignedTests(unittest.TestCase):
    def test_a_number_carries_its_sign(self):
        self.assertEqual(plot.signed(0.314), "+0.31")
        self.assertEqual(plot.signed(-3.268), plot.MINUS + "3.27")
        self.assertEqual(plot.signed(12.34), "+12.3")
        self.assertEqual(plot.signed(-11515.2), plot.MINUS + "11,515")

    def test_nothing_has_no_sign(self):
        self.assertEqual(plot.signed(0.0), "0.00")
        self.assertEqual(plot.signed(-0.001), "0.00")


class ChartTests(unittest.TestCase):
    def tearDown(self):
        pyplot.close("all")

    def effects(self) -> pd.DataFrame:
        table = pd.DataFrame({"column": ["load", "humidity", "temperature"], "effect": [-1.2, 0.0, 2.5], "spread": [0.1, 0.0, 0.2]})
        table.attrs["outcome"] = "breakdowns"
        return table

    def test_effects_draws_a_bar_per_column_smallest_first(self):
        axes = plot.effects(self.effects())
        self.assertEqual([bar.get_width() for bar in axes.patches], [-1.2, 0.0, 2.5])
        self.assertEqual([label.get_text() for label in axes.get_yticklabels()], ["load", "humidity", "temperature"])
        self.assertEqual(axes.get_xlabel(), "change in breakdowns")
        self.assertIn("What moves breakdowns", [text.get_text() for text in axes.figure.texts])

    def test_effects_colours_a_bar_by_its_direction(self):
        axes = plot.effects(self.effects())
        self.assertEqual(edges(axes), [plot.DOWN, plot.DIM, plot.UP])
        self.assertEqual(faces(axes), [to_hex(plot.tint(plot.DOWN, plot.DOWN_FILL)).upper(), plot.GRID, to_hex(plot.tint(plot.UP, plot.UP_FILL)).upper()])
        self.assertEqual([note.get_text() for note in axes.texts], [plot.MINUS + "1.20", "0.00", "+2.50"])
        self.assertEqual([to_hex(note.get_color()).upper() for note in axes.texts], [plot.DOWN_TEXT, plot.INK_3, plot.UP_TEXT])

    def test_effects_takes_a_title_and_a_label(self):
        axes = plot.effects(self.effects(), title="One push each", label="breakdowns a month")
        self.assertEqual(axes.get_xlabel(), "breakdowns a month")
        self.assertIn("One push each", [text.get_text() for text in axes.figure.texts])

    def test_compare_draws_a_pair_per_row(self):
        table = pd.DataFrame({"measured": [10.0, 20.0], "predicted": [9.0, 21.0]}, index=["red", "green"])
        axes = plot.compare(table, title="Sensor", label="change")
        self.assertEqual([bar.get_width() for bar in axes.patches], [10.0, 20.0, 9.0, 21.0])
        self.assertEqual(edges(axes), [plot.OBSERVED] * 2 + [plot.COMPUTED] * 2)
        self.assertEqual([label.get_text() for label in axes.get_yticklabels()], ["red", "green"])
        self.assertEqual([text.get_text() for text in axes.figure.legends[0].get_texts()], ["measured", "predicted"])
        self.assertTrue(axes.yaxis_inverted())

    def test_compare_writes_a_fall_with_a_minus_sign(self):
        axes = plot.compare(pd.DataFrame({"measured": [-80.0], "predicted": [20.0]}, index=["turned"]))
        axes.figure.canvas.draw()
        labels = [label.get_text() for label in axes.get_xticklabels()]
        self.assertTrue(any(label.startswith(plot.MINUS) for label in labels))
        self.assertFalse(any("-" in label for label in labels))

    def test_compare_draws_correlation_in_grey_beside_the_model_and_the_truth(self):
        table = pd.DataFrame({"correlation": [3.0, 1.0], "model": [2.0, 1.5], "truth": [1.0, 2.0]}, index=["a", "b"])
        axes = plot.compare(table)
        self.assertEqual([bar.get_width() for bar in axes.patches], [3.0, 1.0, 2.0, 1.5, 1.0, 2.0])
        self.assertEqual(edges(axes), [plot.DIM] * 2 + [plot.COMPUTED] * 2 + [plot.OBSERVED] * 2)
        self.assertEqual(faces(axes)[:2], [plot.GRID] * 2)
        self.assertEqual([text.get_text() for text in axes.figure.legends[0].get_texts()], ["correlation", "model", "truth"])

    def test_compare_finds_the_model_by_its_name_wherever_it_stands(self):
        axes = plot.compare(pd.DataFrame({"predicted": [2.0], "measured": [1.0]}, index=["a"]))
        self.assertEqual(edges(axes), [plot.COMPUTED, plot.OBSERVED])
        axes = plot.compare(pd.DataFrame({"correlation": [3.0], "model": [2.0]}, index=["a"]))
        self.assertEqual(edges(axes), [plot.DIM, plot.COMPUTED])

    def test_compare_takes_another_name_for_the_grey_column(self):
        axes = plot.compare(pd.DataFrame({"plain": [3.0], "model": [2.0], "trial": [1.0]}, index=["a"]), neutral="plain")
        self.assertEqual(edges(axes), [plot.DIM, plot.COMPUTED, plot.OBSERVED])

    def test_three_bars_get_a_taller_row(self):
        two = plot.compare(pd.DataFrame({"model": [2.0], "truth": [1.0]}, index=["a"])).figure.get_size_inches()[1]
        three = plot.compare(pd.DataFrame({"correlation": [3.0], "model": [2.0], "truth": [1.0]}, index=["a"])).figure.get_size_inches()[1]
        self.assertGreater(three, two)

    def test_compare_refuses_more_than_it_can_colour(self):
        with self.assertRaisesRegex(ValueError, "three columns at most"):
            plot.compare(pd.DataFrame({"a": [1.0], "b": [2.0], "c": [3.0]}))
        with self.assertRaisesRegex(ValueError, "three columns at most"):
            plot.compare(pd.DataFrame({"correlation": [1.0], "a": [1.0], "b": [2.0], "c": [3.0]}))

    def arms(self) -> pd.DataFrame:
        return pd.DataFrame({"arm": [0.0] * 40 + [1.0] * 60, "visit": [float(k) for k in range(40)] + [100.0 + k for k in range(60)]})

    def rare(self) -> pd.DataFrame:
        return pd.DataFrame({"arm": [0.0] * 40 + [1.0] * 60, "visit": [100.0 * (k % 10 == 0) for k in range(40)] + [100.0 * (k % 5 == 0) for k in range(60)]})

    def test_trial_draws_a_bar_per_arm_for_the_rows_and_for_each_size_of_group(self):
        top, _ = plot.trial(self.arms(), treatment="arm", outcome="visit", sizes=(20, 10), unit="user")
        self.assertEqual([label.get_text() for label in top.get_yticklabels()], ["1 user per row\n100 rows", "10 users per row\n10 rows", "20 users per row\n5 rows"])
        self.assertEqual(edges(top), [plot.DIM, plot.OBSERVED] * 3)
        self.assertEqual(faces(top), [plot.GRID, plot.OBSERVED_FILL] * 3)
        for bar, (start, end) in zip(top.patches[2:], [(5.25, 33.75), (105.75, 153.25), (10.0, 29.0), (110.5, 148.5)]):
            self.assertAlmostEqual(bar.get_x(), start)
            self.assertAlmostEqual(bar.get_x() + bar.get_width(), end)
        self.assertEqual([float(line.get_xdata()[0]) for line in top.lines], [19.5, 129.5] * 3)
        self.assertEqual(top.get_xlim(), (5.25 - 18.5, 153.25 + 18.5))
        self.assertEqual(list(top.texts), [])

    def test_trial_says_so_when_single_rows_are_outside_the_scale_of_the_groups(self):
        top, _ = plot.trial(self.rare(), treatment="arm", outcome="visit", sizes=(10, 20))
        self.assertEqual([note.get_text() for note in top.texts], ["every row is 0 or 100, outside this scale"])
        self.assertEqual([(bar.get_x(), bar.get_width()) for bar in top.patches], [(10.0, 0.0), (20.0, 0.0)] * 2)
        self.assertEqual(top.get_xlim(), (8.75, 21.25))

    def test_trial_draws_a_mark_per_group_of_the_largest_size_and_the_gap_between_the_arms(self):
        _, bottom = plot.trial(self.arms(), treatment="arm", outcome="visit", sizes=(10, 20), model=(20.0, 124.0))
        held, treated, model = ([float(x) for x, _ in marks.get_offsets()] for marks in bottom.collections)
        self.assertEqual((held, treated, model), ([9.5, 29.5], [109.5, 129.5, 149.5], [20.0, 124.0]))
        self.assertEqual([to_hex(marks.get_edgecolor()[0]).upper() for marks in bottom.collections], [plot.DIM, plot.OBSERVED, plot.INK])
        self.assertEqual(to_hex(bottom.collections[2].get_facecolor()[0]).upper(), plot.COMPUTED)
        self.assertEqual([(float(line.get_xdata()[0]), line.get_linestyle()) for line in bottom.lines], [(19.5, "--"), (129.5, "--")])
        self.assertEqual([note.get_text() for note in bottom.texts if note.get_text()], ["trial: +110", "dokernel: +104"])
        self.assertEqual([text.get_text() for text in bottom.figure.legends[0].get_texts()], ["held back", "treated", "mean of an arm", "dokernel"])
        self.assertEqual(bottom.get_title(loc="left"), "20 units per row, zoomed: each mark is one row")

    def test_trial_stacks_groups_with_the_same_mean(self):
        _, bottom = plot.trial(self.rare(), treatment="arm", outcome="visit", sizes=(10, 20))
        self.assertEqual([[(float(x), float(y)) for x, y in marks.get_offsets()] for marks in bottom.collections],
                         [[(10.0, 0.0), (10.0, 1.0)], [(20.0, 0.0), (20.0, 1.0), (20.0, 2.0)]])
        self.assertEqual([note.get_text() for note in bottom.texts if note.get_text()], ["trial: +10.0"])
        self.assertEqual([text.get_text() for text in bottom.figure.legends[0].get_texts()], ["held back", "treated", "mean of an arm"])

    def test_trial_takes_names_for_the_arms_a_title_and_a_label(self):
        top, bottom = plot.trial(self.arms(), treatment="arm", outcome="visit", sizes=(10,), arms=("control", "email"), title="An email trial", label="visits")
        self.assertEqual([text.get_text() for text in top.figure.legends[0].get_texts()][:2], ["control", "email"])
        self.assertEqual((top.get_xlabel(), bottom.get_xlabel()), ("visits", "visits"))
        self.assertIn("An email trial", [text.get_text() for text in top.figure.texts])
        top, bottom = plot.trial(self.arms(), treatment="arm", outcome="visit", sizes=(10,))
        self.assertEqual((top.get_xlabel(), bottom.get_xlabel()), ("visit", "visit"))
        self.assertIn("What arm does to visit", [text.get_text() for text in top.figure.texts])

    def test_trial_puts_two_charts_on_one_card_with_room_between_them(self):
        top, bottom = plot.trial(self.arms(), treatment="arm", outcome="visit", sizes=(10, 20), model=(20.0, 124.0), title="A trial")
        figure = top.figure
        figure.canvas.draw()
        self.assertGreater(top.xaxis.label.get_window_extent().y0, bottom.title.get_window_extent().y1)
        self.assertLess(figure.legends[0].get_window_extent().y1, figure.texts[0].get_window_extent().y0)
        self.assertGreater(figure.legends[0].get_window_extent().y0, top.title.get_window_extent().y1)
        self.assertEqual(len(figure.artists), 2 + len(plot.brand(plot.LOGO)[0]))
        self.assertEqual(len(plot.trial(self.arms(), treatment="arm", outcome="visit", sizes=(10,), logo=False)[0].figure.artists), 2)

    def test_trial_refuses_a_table_it_cannot_draw(self):
        table = self.arms()
        with self.assertRaisesRegex(ValueError, "two arms"):
            plot.trial(table.assign(arm=[0.0, 1.0, 2.0, 3.0] * 25), treatment="arm", outcome="visit", sizes=(10,))
        with self.assertRaisesRegex(ValueError, "fewer than 50 rows"):
            plot.trial(table, treatment="arm", outcome="visit", sizes=(10, 50))
        with self.assertRaisesRegex(ValueError, "each of the two arms"):
            plot.trial(table, treatment="arm", outcome="visit", sizes=(10,), model=(1.0,))

    RIVER =[("Henthorn", "New Jumbles Rock"), ("Hodder Place", "New Jumbles Rock"), ("New Jumbles Rock", "Samlesbury")]

    def boxes(self, axes) -> list:
        return [patch for patch in axes.patches if isinstance(patch, FancyBboxPatch)]

    def arrows(self, axes) -> list:
        return [patch for patch in axes.patches if isinstance(patch, FancyArrowPatch)]

    def test_layers_put_a_column_one_step_after_the_last_of_its_causes(self):
        self.assertEqual(plot.layers([("a", "c"), ("b", "c"), ("c", "d"), ("a", "d")]), [["a", "b"], ["c"], ["d"]])

    def test_layers_order_a_layer_by_where_its_causes_stand(self):
        self.assertEqual(plot.layers([("a", "x"), ("b", "y"), ("a", "z")]), [["a", "b"], ["x", "z", "y"]])

    def test_layers_read_a_square_table_from_row_to_column(self):
        table = pd.DataFrame([[0, 1, 1], [0, 0, 1], [0, 0, 0]], index=list("abc"), columns=list("abc"))
        self.assertEqual(plot.layers(table), [["a"], ["b"], ["c"]])

    def test_a_graph_that_runs_in_a_circle_is_refused(self):
        with self.assertRaisesRegex(ValueError, "circle: a, b"):
            plot.layers([("a", "b"), ("b", "a")])
        with self.assertRaisesRegex(ValueError, "at least one arrow"):
            plot.layers([])

    def test_graph_draws_a_box_per_column_and_an_arrow_per_cause(self):
        axes = plot.graph(self.RIVER, title="The river")
        self.assertEqual(len(self.boxes(axes)), 4)
        self.assertEqual(len(self.arrows(axes)), 3)
        self.assertEqual([word.get_text() for word in axes.texts], ["Henthorn", "Hodder Place", "New Jumbles Rock", "Samlesbury"])
        self.assertEqual({to_hex(arrow.get_edgecolor()).upper() for arrow in self.arrows(axes)}, {plot.INK})
        self.assertIn("The river", [text.get_text() for text in axes.figure.texts])
        self.assertEqual(axes.figure.legends, [])

    def test_graph_puts_causes_at_the_left_and_keeps_every_box_on_the_card(self):
        axes = plot.graph(self.RIVER)
        across = {word.get_text(): word.get_position()[0] for word in axes.texts}
        self.assertEqual(across["Henthorn"], across["Hodder Place"])
        self.assertLess(across["Henthorn"], across["New Jumbles Rock"])
        self.assertLess(across["New Jumbles Rock"], across["Samlesbury"])
        (left, right), (bottom, top) = axes.get_xlim(), axes.get_ylim()
        for box in self.boxes(axes):
            self.assertGreaterEqual(box.get_x(), left)
            self.assertLessEqual(box.get_x() + box.get_width(), right)
            self.assertGreaterEqual(box.get_y(), bottom)
            self.assertLessEqual(box.get_y() + box.get_height(), top)

    def test_a_box_is_wide_enough_for_its_name(self):
        axes = plot.graph(self.RIVER)
        for word, box in zip(axes.texts, self.boxes(axes)):
            self.assertGreater(box.get_width(), word.get_window_extent().width / axes.figure.dpi)

    def test_graph_fills_the_outcome_in_the_colour_of_a_measurement(self):
        boxes = self.boxes(plot.graph(self.RIVER, outcome="Samlesbury"))
        self.assertEqual([to_hex(box.get_edgecolor()).upper() for box in boxes], [plot.INK] * 3 + [plot.OBSERVED])
        self.assertEqual([to_hex(box.get_facecolor()).upper() for box in boxes], [plot.PAPER] * 3 + [plot.OBSERVED_FILL])

    def test_a_marked_arrow_is_in_the_colour_of_the_model(self):
        axes = plot.graph(self.RIVER, marked=[("New Jumbles Rock", "Samlesbury")], mark="read well")
        arrows = self.arrows(axes)
        self.assertEqual([to_hex(arrow.get_edgecolor()).upper() for arrow in arrows], [plot.INK, plot.INK, plot.COMPUTED])
        self.assertEqual([arrow.get_connectionstyle().rad for arrow in arrows], [0, 0, 0])
        self.assertGreater(arrows[2].get_linewidth(), arrows[0].get_linewidth())
        self.assertEqual([text.get_text() for text in axes.figure.legends[0].get_texts()], ["read well"])

    def test_a_marked_arrow_that_the_graph_lacks_is_dashed_and_bent(self):
        arrows = self.arrows(plot.graph(self.RIVER, marked=[("Samlesbury", "New Jumbles Rock")], mark="read backwards"))
        self.assertEqual(len(arrows), 4)
        self.assertEqual(to_hex(arrows[3].get_edgecolor()).upper(), plot.COMPUTED)
        self.assertEqual(arrows[3].get_linestyle(), plot.DASH)
        self.assertNotEqual(arrows[3].get_connectionstyle().rad, 0)
        self.assertEqual({arrow.get_linestyle() for arrow in arrows[:3]}, {"-"})

    def test_a_long_bent_arrow_rises_no_higher_than_a_short_one(self):
        bend = abs(self.arrows(plot.graph([("cause", "effect")], marked=[("effect", "cause")]))[1].get_connectionstyle().rad)
        self.assertLess(bend, plot.BEND)

    def test_two_bent_arrows_bend_away_from_each_other(self):
        arrows = self.arrows(plot.graph([("wear", "sound"), ("wear", "current")], marked=[("sound", "wear"), ("current", "wear")]))
        self.assertLess(arrows[2].get_connectionstyle().rad * arrows[3].get_connectionstyle().rad, 0)

    def test_marks_without_a_name_get_no_legend(self):
        self.assertEqual(plot.graph(self.RIVER, marked=[("Henthorn", "New Jumbles Rock")]).figure.legends, [])

    def test_a_marked_arrow_must_join_two_columns_of_the_graph(self):
        with self.assertRaisesRegex(ValueError, "not in it: rain"):
            plot.graph(self.RIVER, marked=[("rain", "Henthorn")])
        with self.assertRaisesRegex(ValueError, "itself"):
            plot.graph(self.RIVER, marked=[("Henthorn", "Henthorn")])

    def test_a_taller_layer_makes_a_taller_graph(self):
        short = plot.graph([("a", "b")]).figure.get_size_inches()[1]
        tall = plot.graph([("a", "d"), ("b", "d"), ("c", "d")]).figure.get_size_inches()[1]
        self.assertGreater(tall, short)

    def test_a_chart_sits_on_a_paper_card_with_nothing_behind_it(self):
        figure = plot.effects(self.effects()).figure
        self.assertFalse(figure.patch.get_visible())
        self.assertEqual([to_hex(card.get_facecolor()).upper() for card in figure.artists[:2]], [plot.INK, plot.PAPER])

    def logo(self, figure) -> Bbox:
        figure.canvas.draw()
        return Bbox.union([part.get_window_extent() for part in figure.artists[2:]])

    def test_a_chart_carries_the_logo_at_the_top_right_of_its_card(self):
        for figure in (plot.effects(self.effects()).figure, plot.compare(pd.DataFrame({"measured": [1.0], "predicted": [2.0]}, index=["red"])).figure):
            with self.subTest(chart=len(figure.legends)):
                self.assertEqual(len(figure.artists), 2 + len(plot.brand(plot.LOGO)[0]))
                drawn, title = self.logo(figure), figure.texts[0].get_window_extent()
                wide, high = figure.get_size_inches() * figure.dpi
                edge = plot.EDGE * figure.dpi
                self.assertAlmostEqual(drawn.x1, wide - edge, delta=2.5)
                shapes, box = plot.brand(plot.LOGO)
                inked = Bbox.union([shape.get_extents() for shape, _ in shapes])
                self.assertAlmostEqual(drawn.height, plot.LOGO_HEIGHT * figure.dpi * inked.height / box[3], delta=1.5)
                self.assertAlmostEqual((drawn.y0 + drawn.y1) / 2, (title.y0 + title.y1) / 2, delta=4)
                self.assertGreater(drawn.x0, title.x1 + plot.LOGO_GAP * figure.dpi - 1)
                self.assertLess(drawn.y1, high - edge + 4)

    def test_the_logo_can_be_left_off(self):
        self.assertEqual(len(plot.effects(self.effects(), logo=False).figure.artists), 2)
        self.assertEqual(len(plot.compare(pd.DataFrame({"measured": [1.0], "predicted": [2.0]}, index=["red"]), logo=False).figure.artists), 2)

    def test_a_longer_title_leaves_room_for_the_mark_and_then_for_nothing(self):
        parts = []
        for length in range(40, 110, 3):
            figure = plot.effects(self.effects(), title="x" * length).figure
            parts.append(len(figure.artists) - 2)
            if parts[-1]:
                self.assertGreater(self.logo(figure).x0, figure.texts[0].get_window_extent().x1)
            pyplot.close(figure)
        self.assertEqual(sorted(set(parts), reverse=True), [len(plot.brand(plot.LOGO)[0]), len(plot.brand(plot.MARK)[0]), 0])
        self.assertEqual(parts, sorted(parts, reverse=True))

    def test_a_brand_file_that_cannot_be_read_leaves_the_logo_off(self):
        self.addCleanup(plot.brand.cache_clear)
        plot.brand.cache_clear()
        with mock.patch.object(plot, "BRAND", ROOT / "no-such-folder"):
            figure = plot.effects(self.effects()).figure
        self.assertEqual(len(figure.artists), 2)

    def test_a_chart_leaves_the_settings_as_they_were(self):
        before = dict(matplotlib.rcParams)
        plot.compare(pd.DataFrame({"measured": [1.0], "predicted": [2.0]}, index=["red"]))
        self.assertEqual(dict(matplotlib.rcParams), before)

    def test_a_chart_keeps_what_the_backend_switched_on_while_it_was_drawn(self):
        subplots = pyplot.subplots

        def first_figure_of_a_notebook(*args, **kwargs):
            matplotlib.interactive(True)
            return subplots(*args, **kwargs)

        self.addCleanup(matplotlib.interactive, matplotlib.is_interactive())
        matplotlib.interactive(False)
        with mock.patch.object(pyplot, "subplots", first_figure_of_a_notebook):
            plot.effects(self.effects())
        self.assertTrue(matplotlib.is_interactive())

    def test_the_theme_is_valid_settings(self):
        with matplotlib.rc_context(plot.theme()):
            self.assertEqual(to_rgb(matplotlib.rcParams["text.color"]), to_rgb(plot.INK))

    def test_without_matplotlib_the_error_names_the_extra(self):
        with mock.patch.dict(sys.modules, {"matplotlib": None}):
            with self.assertRaisesRegex(ImportError, r"dokernel\[plot\]"):
                plot.effects(self.effects())


if __name__ == "__main__":
    unittest.main()
