from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from dokernel.app import server
from tests.app_fixtures import plant, session, write


class ServerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.web = self.folder / "web"
        (self.web / "assets").mkdir(parents=True)
        (self.web / "index.html").write_text("<!doctype html><title>sheet</title>")
        (self.web / "assets" / "app.js").write_text("console.log(1)")
        self.session = session(self.folder)
        self.server = server.make(self.session, port=0, web=self.web)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def call(self, path: str, payload=None, *, body: bytes | None = None, headers: dict | None = None):
        data = body if body is not None else None if payload is None else json.dumps(payload).encode()
        request = urllib.request.Request(self.base + path, data=data, headers=headers or {}, method="POST" if data is not None else "GET")
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.status, response.headers.get_content_type(), response.read()
        except urllib.error.HTTPError as error:
            return error.code, error.headers.get_content_type(), error.read()

    def api(self, path: str, payload=None, **options):
        status, kind, raw = self.call(path, payload, **options)
        self.assertEqual(kind, "application/json")
        return status, json.loads(raw)

    def test_the_session_and_its_rows(self):
        status, described = self.api("/api/session")
        self.assertEqual((status, described["file"]["name"], described["outcome"]), (200, "plant.csv", "breakdowns"))
        status, part = self.api("/api/rows?start=5&count=2")
        self.assertEqual((status, part["start"], len(part["rows"]), part["total"]), (200, 5, 2, 120))

    def test_the_three_questions(self):
        status, answer = self.api("/api/influence")
        self.assertEqual(status, 200)
        self.assertEqual([c["name"] for c in answer["columns"]], ["machine", "heat", "load", "age", "site"])
        status, answer = self.api("/api/do", {"column": "heat", "value": 62, "rows": [0, 1]})
        self.assertEqual((status, sorted(answer["per_row"])), (200, ["0", "1"]))
        self.assertTrue(self.api("/api/do", {"column": "heat", "value": 61, "quick": True})[1]["quick"])
        self.assertEqual(sorted(self.api("/api/rows-under", {"column": "heat", "value": 62, "rows": [7, 8]})[1]["per_row"]), ["7", "8"])
        self.assertEqual(self.api("/api/rows-under", {"column": "site", "value": 1, "rows": [7]})[1]["per_row"], {})
        self.assertIn("outside the data", self.api("/api/do", {"column": "heat", "value": 1e6})[1]["abstain"])
        self.assertTrue(self.api("/api/suppress", {"column": "age"})[1]["changed"])
        self.assertEqual(self.api("/api/session")[1]["suppressed"], ["age"])
        self.assertTrue(self.api("/api/restore", {"column": "age"})[1]["changed"])
        self.assertEqual(self.api("/api/reset", {})[1]["suppressed"], [])

    def test_a_shift_is_explained(self):
        status, answer = self.api("/api/explain", {"first": 100, "last": 119})
        self.assertEqual((status, answer["rows"], answer["baseline_rows"]), (200, 20, 100))
        self.assertEqual([c["name"] for c in answer["columns"]], ["machine", "heat", "load", "age", "site"])
        self.assertIn("abstain", self.api("/api/explain", {"first": 3, "last": 119})[1])
        self.assertEqual(self.api("/api/explain", {"first": "x"})[0], 400)

    def test_a_command_line_comes_back_as_blocks(self):
        status, answer = self.api("/api/command", {"line": "dok do heat=62"})
        self.assertEqual((status, answer["code"], answer["blocks"][-1]["type"]), (200, 0, "panel"))
        self.assertEqual(self.api("/api/command", {"line": "dok do site=1"})[1]["code"], 3)
        self.assertEqual(self.api("/api/command", {"line": "rm -rf /"})[1]["code"], 127)

    def test_open_and_upload(self):
        other = write(self.folder, plant(40), "other.csv")
        self.assertEqual(self.api("/api/open", {"path": str(other)})[1]["file"]["rows"], 40)
        status, described = self.api("/api/upload?name=dropped.csv", body=plant(25).to_csv(index=False).encode())
        self.assertEqual((status, described["file"]["name"], described["file"]["rows"]), (200, "dropped.csv", 25))
        self.assertEqual(self.api("/api/upload?name=notes.txt", body=b"hello")[0], 400)

    def test_mistakes_get_a_reason(self):
        for path, payload, status, reason in (
            ("/api/do", {"column": "nothing", "value": 1}, 400, "no column"),
            ("/api/do", {"column": "breakdowns", "value": 1}, 400, "is the outcome"),
            ("/api/open", {"path": str(self.folder / "absent.csv")}, 400, "cannot open"),
            ("/api/nothing", {}, 404, "no such address"),
            ("/api/nothing", None, 404, "no such address"),
        ):
            got, answer = self.api(path, payload)
            self.assertEqual(got, status, path)
            self.assertIn(reason, answer["error"])
        self.assertEqual(self.api("/api/do", body=b"not json")[0], 400)

    def test_only_this_machine_is_answered(self):
        for headers in ({"Origin": "https://example.com"}, {"Host": "example.com"}):
            self.assertEqual(self.api("/api/session", headers=headers)[0], 403)
            self.assertEqual(self.api("/api/open", {"path": "/etc/hosts"}, headers=headers)[0], 403)
        self.assertEqual(self.api("/api/session", headers={"Origin": "http://localhost:5173"})[0], 200)
        self.assertTrue(server.is_local("127.0.0.1:8765"))
        self.assertTrue(server.is_local("http://[::1]:5173"))
        self.assertFalse(server.is_local("127.0.0.1.example.com"))
        self.assertFalse(server.is_local(None))

    def test_the_pages_are_served_and_nothing_outside_them(self):
        self.assertEqual(self.call("/")[1:], ("text/html", b"<!doctype html><title>sheet</title>"))
        self.assertEqual(self.call("/assets/app.js")[:2], (200, "text/javascript"))
        (self.folder / "secret.txt").write_text("no")
        for path in ("/../secret.txt", "/%2e%2e/secret.txt", "/assets/../../secret.txt", "/absent.js"):
            self.assertEqual(self.call(path)[0], 404, path)

    def test_without_built_pages_it_says_so(self):
        (self.web / "index.html").unlink()
        status, _, raw = self.call("/")
        self.assertEqual(status, 503)
        self.assertIn(b"not built", raw)


class BuiltPagesTests(unittest.TestCase):
    def test_the_built_pages_are_in_the_package_with_every_file_they_load(self):
        import re

        for page in ("index.html", "terminal.html"):
            path = server.WEB / page
            self.assertTrue(path.is_file(), f"{path} is missing: build the client (see CONTRIBUTING.md)")
            loaded = re.findall(r'(?:src|href)="([^"#]+)"', path.read_text())
            self.assertTrue(any(name.endswith(".js") for name in loaded))
            self.assertTrue(any(name.endswith(".css") for name in loaded))
            for name in loaded:
                self.assertFalse(name.startswith(("http:", "https:", "//")), f"{page} loads {name} from outside")
                self.assertTrue((server.WEB / name).is_file(), f"{page} loads {name}, which is not in the package")
        self.assertTrue((server.WEB / "assets" / "brand" / "dokernel.svg").is_file())


if __name__ == "__main__":
    unittest.main()
