from __future__ import annotations

import json
import mimetypes
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from . import cli
from .session import Refused, Session

WEB = Path(__file__).resolve().parent / "web"
LOCAL = {"127.0.0.1", "localhost", "::1"}
MAX_BODY = 200 * 1024 * 1024
TYPES = {".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".html": "text/html", ".svg": "image/svg+xml",
         ".json": "application/json", ".woff2": "font/woff2", ".woff": "font/woff", ".ico": "image/x-icon", ".png": "image/png"}


def is_local(address: str | None) -> bool:
    if not address:
        return False
    host = urlsplit(address if "//" in address else "//" + address).hostname
    return host in LOCAL


class Missing(Exception):
    pass


def handler(session: Session, web: Path = WEB):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "dok"

        def log_message(self, *args) -> None:
            pass

        def reply(self, status: int, body: bytes, kind: str, cache: str = "no-store") -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind + ("; charset=utf-8" if kind.startswith("text/") or kind == "application/json" else ""))
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def json(self, payload, status: int = HTTPStatus.OK) -> None:
            self.reply(status, json.dumps(payload).encode(), "application/json")

        def allowed(self) -> bool:
            origin = self.headers.get("Origin")
            if is_local(self.headers.get("Host")) and (origin is None or is_local(origin)):
                return True
            self.json({"error": "this server answers only the machine it runs on"}, HTTPStatus.FORBIDDEN)
            return False

        def body(self) -> bytes:
            size = int(self.headers.get("Content-Length") or 0)
            if size > MAX_BODY:
                raise Refused(f"the file is larger than {MAX_BODY // (1024 * 1024)} MB")
            return self.rfile.read(size) if size else b""

        def fields(self) -> dict:
            raw = self.body()
            try:
                fields = json.loads(raw or b"{}")
            except ValueError:
                raise Refused("the request is not JSON") from None
            if not isinstance(fields, dict):
                raise Refused("the request is not a JSON object")
            return fields

        def answer(self, work) -> None:
            try:
                self.json(work())
            except Missing:
                self.json({"error": "no such address"}, HTTPStatus.NOT_FOUND)
            except Refused as why:
                self.json({"error": str(why)}, HTTPStatus.BAD_REQUEST)
            except Exception as error:  # noqa: BLE001  the page shows the reason; the server keeps running
                self.json({"error": f"{type(error).__name__}: {error}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

        def file(self, path: str) -> None:
            if not (web / "index.html").is_file():
                self.reply(HTTPStatus.SERVICE_UNAVAILABLE, b"The pages are not built. See CONTRIBUTING.md.", "text/plain")
                return
            target = (web / unquote(path).lstrip("/")).resolve()
            if target.is_dir():
                target = target / "index.html"
            if web.resolve() not in target.parents or not target.is_file():
                self.reply(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
                return
            kind = TYPES.get(target.suffix.lower()) or mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            self.reply(HTTPStatus.OK, target.read_bytes(), kind, "no-cache" if target.suffix == ".html" else "public, max-age=3600")

        def do_GET(self) -> None:
            if not self.allowed():
                return
            address = urlsplit(self.path)
            query = {key: values[-1] for key, values in parse_qs(address.query).items()}
            if not address.path.startswith("/api/"):
                self.file(address.path)
            elif address.path == "/api/session":
                self.answer(session.describe)
            elif address.path == "/api/rows":
                self.answer(lambda: session.rows(int(query.get("start", 0)), int(query.get("count", 200))))
            elif address.path == "/api/influence":
                self.answer(lambda: session.influence(query.get("column") or None))
            else:
                self.answer(self.missing)

        do_HEAD = do_GET

        def missing(self):
            raise Missing

        def do_POST(self) -> None:
            if not self.allowed():
                return
            address = urlsplit(self.path)
            query = {key: values[-1] for key, values in parse_qs(address.query).items()}

            def work():
                if address.path == "/api/upload":
                    return session.upload(query.get("name", "table.csv"), self.body())
                fields = self.fields()
                if address.path == "/api/open":
                    return session.open(str(fields.get("path", "")), fields.get("outcome") or None)
                if address.path == "/api/do":
                    return session.do(str(fields.get("column", "")), fields.get("value"), quick=bool(fields.get("quick")), rows=fields.get("rows") or None)
                if address.path == "/api/explain":
                    return session.explain(fields.get("first"), fields.get("last"))
                if address.path == "/api/rows-under":
                    return session.rows_under(str(fields.get("column", "")), fields.get("value"), fields.get("rows") or [])
                if address.path in ("/api/suppress", "/api/restore"):
                    return getattr(session, address.path.rsplit("/", 1)[1])(str(fields.get("column", "")))
                if address.path == "/api/reset":
                    return session.reset()
                if address.path == "/api/command":
                    blocks, code = cli.run(str(fields.get("line", "")), session)
                    return {"blocks": blocks, "code": code}
                raise Missing

            self.answer(work)

    return Handler


def make(session: Session, port: int = 8765, web: Path = WEB) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", port), handler(session, web))
    server.daemon_threads = True
    return server


def serve(session: Session, port: int = 8765, browser: bool = True) -> int:
    try:
        server = make(session, port)
    except OSError as error:
        print(f"dok: port {port} cannot be used ({error.strerror or error}); try --port {port + 1}")
        return cli.USAGE
    address = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"DoKernel is at {address}  (Ctrl+C stops it)")
    threading.Thread(target=lambda: _warm(session), daemon=True).start()
    if browser:
        threading.Timer(0.4, webbrowser.open, args=(address,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
    return cli.OK


def _warm(session: Session) -> None:
    try:
        session.model
    except Exception:  # noqa: BLE001  the first question will say why
        pass
