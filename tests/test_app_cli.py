from __future__ import annotations

import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from dokernel.app import cli, render
from tests.app_fixtures import plant, session, world, write


def words(blocks: list[dict]) -> str:
    return render.plain(blocks)


class RunTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.session = session(self.folder, opened=False)
        self.file = write(self.folder)

    def run_line(self, text: str) -> tuple[str, int, list[dict]]:
        blocks, code = cli.run(text, self.session)
        return words(blocks), code, blocks

    def test_open_says_what_was_loaded(self):
        text, code, blocks = self.run_line(f"dok open {self.file}")
        self.assertEqual(code, cli.OK)
        self.assertEqual(blocks[0]["type"], "kv")
        self.assertIn("120 rows, 6 columns", text)
        self.assertIn("breakdowns (column F)", text)
        self.assertIn("machine, site", text)
        text, code, _ = self.run_line(f"dok open {self.file} --outcome age")
        self.assertIn("age (column D)", text)

    def test_influence_is_one_row_per_column_on_a_shared_axis(self):
        self.run_line(f"dok open {self.file}")
        text, code, blocks = self.run_line("dok influence")
        self.assertEqual(code, cli.OK)
        block = blocks[0]
        self.assertEqual(block["type"], "influence")
        rows = {row["name"]: row for row in block["rows"]}
        self.assertEqual((rows["heat"]["tone"], rows["load"]["tone"]), ("coral", "teal"))
        self.assertTrue(rows["heat"]["effect"].startswith("+"))
        self.assertTrue(rows["load"]["effect"].startswith(render.MINUS))
        self.assertEqual(rows["site"]["state"], "abstain")
        for row in block["rows"]:
            if row["state"] == "ok":
                self.assertLessEqual(row["at"] + len(row["glyphs"]), render.CELLS)
        lines = text.splitlines()
        self.assertEqual(len(lines), 1 + 5 + 1)
        self.assertIn("#ABSTAIN", text)
        self.assertEqual(len(self.run_line("dok influence heat")[2][0]["rows"]), 1)

    def test_do_prints_the_effect_panel(self):
        self.run_line(f"dok open {self.file}")
        text, code, blocks = self.run_line("dok do heat=62")
        self.assertEqual(code, cli.OK)
        self.assertEqual((blocks[-1]["type"], blocks[-1]["title"], blocks[-1]["tone"]), ("panel", "Effect", "plain"))
        self.assertIn("breakdowns", text)
        self.assertIn("across repeats", text)
        self.assertIn("read 120 rows and 3 columns", text)
        self.assertTrue(text.splitlines()[0].startswith("╭─ Effect "))

    def test_abstain_has_its_own_exit_code(self):
        self.run_line(f"dok open {self.file}")
        for line, reason in (("dok do heat=100000", "outside the data"), ("dok do site=1", "text column")):
            text, code, blocks = self.run_line(line)
            self.assertEqual(code, cli.ABSTAINED, line)
            self.assertEqual(blocks[-1]["tone"], "abstain")
            self.assertIn("#ABSTAIN", text)
            self.assertIn(reason, text)

    def test_suppress_and_restore(self):
        self.run_line(f"dok open {self.file}")
        self.assertIn("off C load left out of the model", self.run_line("dok suppress load")[0])
        self.assertIn("load is off already", self.run_line("dok suppress C")[0])
        self.assertIn("off  ", self.run_line("dok influence")[0])
        text, code, blocks = self.run_line("dok do load=200")
        self.assertIn("on C load back in the model", text)
        self.assertEqual(len(blocks), 2)
        self.assertIn("load is in the model already", self.run_line("dok restore load")[0])

    def test_mistakes_are_usage_errors(self):
        for line, complaint, code in (
            ("dok influence", "no file is open", cli.USAGE),
            ("dok do heat", "do needs column=value", cli.USAGE),
            ("dok open", "open needs a file", cli.USAGE),
            ("dok suppress", "suppress needs a column", cli.USAGE),
            ("dok sing", 'unknown command "sing"', cli.USAGE),
            ("dok serve", "already open", cli.USAGE),
            ("ls -la", "ls: command not found", cli.UNKNOWN),
            ('dok open "unclosed', "quote", cli.USAGE),
        ):
            text, got, blocks = self.run_line(line)
            self.assertEqual(got, code, line)
            self.assertEqual(blocks[0]["type"], "error")
            self.assertIn(complaint, text)
        self.run_line(f"dok open {self.file}")
        text, code, _ = self.run_line("dok do nothing=1")
        self.assertEqual(code, cli.USAGE)
        self.assertIn("try dok influence", text)
        self.assertEqual(self.run_line("   "), ("", cli.OK, []))
        self.assertIn("dok do <column>=<value>", self.run_line("dok")[0])
        self.assertIn("dok serve [file]", self.run_line("dok help")[0])


class RenderTests(unittest.TestCase):
    def test_the_shell_text_holds_the_words_of_the_blocks(self):
        answer = {"column": "heat", "letter": "B", "value": 62.0, "outcome": "breakdowns", "observed": 60.123, "expected": 58.5, "change": -1.623,
                  "band": [58.1, 58.9], "rows_read": 120, "columns_read": ["heat", "load"], "left_out": 1}
        blocks = render.effect(answer)
        spans = [s["text"] for spans in blocks[0]["lines"] for s in spans]
        self.assertEqual(spans[:5], ["breakdowns", "60.12", "→", "58.50", render.MINUS + "1.62"])
        coloured, bare = render.ansi(blocks, colour=True), render.ansi(blocks, colour=False)
        self.assertIn("\x1b[", coloured)
        self.assertNotIn("\x1b[", bare)
        self.assertIn("-1.62", bare)
        self.assertNotIn(render.MINUS, bare)
        for text in spans[:4]:
            self.assertIn(text, coloured)
            self.assertIn(text, bare)
        self.assertIn("1 row with missing values", bare)
        widths = {len(line) for line in bare.splitlines()}
        self.assertEqual(len(widths), 1)

    def test_a_tag_has_a_ground_in_colour_and_plain_words_without(self):
        blocks = render.switched({"letter": "C", "column": "load", "suppressed": True, "changed": True})
        self.assertEqual(blocks[0]["spans"][0], {"text": "off", "style": "tag-off"})
        self.assertIn("48;2;", render.ansi(blocks, colour=True))
        self.assertEqual(render.ansi(blocks, colour=False), "off C load left out of the model for this session")

    def test_distributions_stay_on_the_axis(self):
        for effect, spread in ((0.0, 0.0), (0.69, 0.3), (-0.7, 0.01), (5.0, 2.0), (0.2, 0.05)):
            start, glyphs = render.distribution(effect, spread, 0.7)
            self.assertGreaterEqual(start, 0)
            self.assertLessEqual(start + len(glyphs), render.CELLS)
            self.assertIn(len(glyphs), (3, 5, 7))
        self.assertEqual(render.axis_limit([{"state": "ok", "effect_sd": 0.42, "spread_sd": 0.1}, {"state": "off"}]), 0.7)
        self.assertEqual((render.signed(0.004), render.signed(1.5, 1), render.signed(-2, 0)), ("0.00", "+1.5", render.MINUS + "2"))


class MainTests(unittest.TestCase):
    def test_the_command_prints_plain_text_when_not_on_a_terminal(self):
        with tempfile.TemporaryDirectory() as folder:
            file = write(Path(folder))
            with mock.patch.dict(os.environ, {"DOK_HOME": str(Path(folder) / "home")}), mock.patch.object(cli, "load", lambda weights, device: world):
                out = io.StringIO()
                self.assertEqual(cli.main(["open", str(file)], out=out), cli.OK)
                self.assertIn("120 rows", out.getvalue())
                out = io.StringIO()
                self.assertEqual(cli.main(["do", "heat=62"], out=out), cli.OK)
                self.assertNotIn("\x1b[", out.getvalue())
                self.assertIn("Effect", out.getvalue())
                out = io.StringIO()
                self.assertEqual(cli.main(["do", "heat=100000"], out=out), cli.ABSTAINED)
                self.assertEqual(cli.main(["sing"], out=io.StringIO()), cli.USAGE)
                self.assertEqual(cli.main([], out=io.StringIO()), cli.OK)


if __name__ == "__main__":
    unittest.main()
