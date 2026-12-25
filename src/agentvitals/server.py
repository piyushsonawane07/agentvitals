"""The local web app, and the single-file reports saved from it. Both are web/app.html: the
server answers its requests, and a report carries its data inside the file."""

from __future__ import annotations

import json
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from urllib.parse import unquote

from .diagnose import by_step, diagnose, diff
from .evals import DataError, compare, summarize
from .store import NotFound, Store


def _brief(e: dict) -> dict:
    return {k: v for k, v in e.items() if k != "items"} | {"summary": summarize(e)}


_verdicts: dict[tuple[str, str], dict | None] = {}


def _worst(store: Store, run: dict) -> dict | None:
    """The most serious finding of a run. A finished run can't change, so it's kept."""
    key = (str(store.path), run["id"])
    if key in _verdicts:
        return _verdicts[key]
    found = [f for f in diagnose(store.run(run["id"])) if f["severity"] != "info"]
    worst = {"severity": found[0]["severity"], "title": found[0]["title"], "more": len(found) - 1} if found else None
    if run["ended"]:
        _verdicts[key] = worst
    return worst


def view(store: Store, parts: list[str]) -> dict:
    match parts:
        case ["runs", *rest] if rest in ([], ["all"]):
            runs = [r | {"worst": _worst(store, r)} for r in store.runs(evals=bool(rest))]
            return {"view": "runs", "runs": runs, "db": str(store.path)}
        case ["run", id]:
            run = store.run(id)
            return {"view": "run", "run": run, "findings": diagnose(run), "steps": by_step(run)}
        case ["diff", a, b]:
            left, right = store.run(a), store.run(b)
            d = diff(left, right)
            for r in (left, right):
                del r["spans"]
            return {"view": "diff", "a": left, "b": right, **d}
        case ["evals"]:
            return {"view": "evals", "evals": [_brief(e) for e in store.evals()], "db": str(store.path)}
        case ["eval", id]:
            e = store.eval(id)
            return {"view": "eval", "eval": e, "summary": summarize(e)}
        case ["compare", a, b]:
            base, new = store.eval(a), store.eval(b)
            return {"view": "compare", "a": _brief(base), "b": _brief(new), **compare(base, new)}
    raise NotFound("no such page")


def page(data: dict | None = None) -> str:
    html = files("agentvitals").joinpath("web/app.html").read_text(encoding="utf-8")
    if data is None:
        return html
    # "<" is escaped so that recorded text can't close the script element it sits in.
    blob = json.dumps(data).replace("<", "\\u003c")
    return html.replace('type="application/json">null<', f'type="application/json">{blob}<', 1)


def file_name(data: dict) -> str:
    match data["view"]:
        case "run":
            parts = ["run", data["run"]["name"], data["run"]["id"]]
        case "eval":
            parts = ["eval", data["eval"]["name"], data["eval"]["id"]]
        case kind:
            parts = [kind, data["a"]["name"], data["b"]["name"]]
    return re.sub(r"[^A-Za-z0-9]+", "-", "-".join(["agentvitals", *parts])).strip("-") + ".html"


class _Handler(BaseHTTPRequestHandler):
    store: Store

    def do_GET(self):
        # Only answer to local names, so a website can't reach the traces by pointing its own
        # domain at 127.0.0.1.
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        if host not in ("127.0.0.1", "localhost"):
            return self._send(403, "text/plain", "open this through 127.0.0.1")
        path = self.path.split("?")[0]
        parts = [unquote(p) for p in path.strip("/").split("/")]
        if path == "/":
            return self._send(200, "text/html", page())
        try:
            if parts[0] == "api":
                return self._send(200, "application/json", json.dumps(view(self.store, parts[1:])))
            if parts[0] == "report" and parts[1:2] not in (["runs"], ["evals"]):
                data = view(self.store, parts[1:])
                return self._send(200, "text/html", page(data), {
                    "Content-Disposition": f'attachment; filename="{file_name(data)}"'})
            return self._send(404, "text/plain", "not found")
        except NotFound as e:
            return self._send(404, "application/json", json.dumps({"error": str(e)}))
        except DataError as e:
            return self._send(400, "application/json", json.dumps({"error": str(e)}))

    def _send(self, code, kind, body, headers=None):
        raw = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(raw)
        except ConnectionError:
            pass  # the tab was closed

    def log_message(self, *args):
        pass


class _Server(ThreadingHTTPServer):
    # On Windows, address reuse would let a second copy silently share the port.
    allow_reuse_address = os.name != "nt"
    daemon_threads = True


def make_server(store: Store, port: int) -> ThreadingHTTPServer:
    handler = type("Handler", (_Handler,), {"store": store})
    return _Server(("127.0.0.1", port), handler)
