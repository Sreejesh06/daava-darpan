"""A small HTTP server for the web pages and their JSON API, on the standard library only."""

from __future__ import annotations

import json
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .app import Checker, WebInputError, doc_kinds, featured, shipped_policies

STATIC = Path(__file__).parent / "static"
PAGES = {
    "/": "index.html",
    "/check": "check.html",
    "/how": "how.html",
    "/real": "real.html",
    "/sources": "sources.html",
}
MAX_BODY = 110 * 1024 * 1024  # 12 photos of 8 MB, base64 encoded, with room to spare
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
}


def _inside(root: Path, rel: str) -> Path | None:
    """root/rel if it stays inside root and is a file, else None."""
    path = (root / rel.lstrip("/")).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError:
        return None
    return path if path.is_file() else None


def make_handler(checker: Checker) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "DaavaDarpan"

        def log_message(self, fmt: str, *args) -> None:  # quieter than the default
            if args and str(args[1]).startswith(("4", "5")):
                super().log_message(fmt, *args)

        def _send(self, status: int, body: bytes, ctype: str, cache: bool = False) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "public, max-age=3600" if cache else "no-store")
            for k, v in SECURITY_HEADERS.items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, data, status: int = 200) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self._send(status, body, "application/json; charset=utf-8")

        def _error(self, status: int, message: str) -> None:
            self._json({"error": message}, status)

        def _file(self, path: Path | None) -> None:
            if path is None:
                self._not_found()
                return
            ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype in ("application/javascript", "image/svg+xml"):
                ctype += "; charset=utf-8"
            self._send(200, path.read_bytes(), ctype, cache=not path.suffix == ".html")

        def _not_found(self) -> None:
            page = STATIC / "404.html"
            body = page.read_bytes() if page.is_file() else b"Not found"
            self._send(404, body, "text/html; charset=utf-8")

        def do_HEAD(self) -> None:
            self.do_GET()

        def do_GET(self) -> None:
            url = urlsplit(self.path)
            path = url.path.rstrip("/") or "/"
            query = parse_qs(url.query)
            try:
                if path in PAGES:
                    self._file(STATIC / PAGES[path])
                elif path.startswith("/static/"):
                    self._file(_inside(STATIC, path.removeprefix("/static/")))
                elif path.startswith("/samples/"):
                    rel = path.removeprefix("/samples/")
                    found = _inside(checker.samples.root, rel)
                    if found is not None and found.suffix.lower() not in (".png", ".jpg"):
                        found = None  # answer keys stay on the server
                    self._file(found)
                elif path == "/api/samples":
                    listing = checker.samples.listing()
                    self._json({"samples": listing, "featured": featured(listing)})
                elif path == "/api/policies":
                    self._json({"policies": shipped_policies(), "kinds": doc_kinds()})
                elif path == "/api/check":
                    self._json(checker.check_sample(query.get("sample", [""])[0]))
                elif path == "/api/report":
                    html = checker.sample_report_html(query.get("sample", [""])[0])
                    self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
                elif path == "/api/status":
                    mode = "live" if checker.live else "recorded" if checker.recordings else None
                    self._json({"reader": mode or "answer_key", "photos": mode is not None})
                else:
                    self._not_found()
            except WebInputError as exc:
                self._error(HTTPStatus.BAD_REQUEST, str(exc))
            except Exception as exc:  # the page shows a sentence, the console keeps the detail
                self.log_error("GET %s failed: %r", self.path, exc)
                self._error(HTTPStatus.INTERNAL_SERVER_ERROR, "Something went wrong on our side.")

        def do_POST(self) -> None:
            if urlsplit(self.path).path != "/api/check":
                self._not_found()
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if not 0 < length <= MAX_BODY:
                self._error(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Those photos are too large together."
                )
                return
            try:
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict) or not isinstance(data.get("photos"), list):
                    raise WebInputError("Send photos as a list.")
                self._json(checker.check_photos(data["photos"], str(data.get("policy", ""))))
            except json.JSONDecodeError:
                self._error(HTTPStatus.BAD_REQUEST, "The request did not arrive whole.")
            except (WebInputError, ValueError) as exc:
                self._error(HTTPStatus.BAD_REQUEST, str(exc))
            except Exception as exc:
                self.log_error("POST failed: %r", exc)
                self._error(HTTPStatus.INTERNAL_SERVER_ERROR, "Something went wrong on our side.")

    return Handler


def serve(checker: Checker, host: str, port: int) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(checker))
