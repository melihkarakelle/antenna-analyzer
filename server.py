#!/usr/bin/env python3
"""Antenna Analyzer — local server: static web UI + JSON API (see API.md).

    ./run.sh            → http://127.0.0.1:8812/

Only the standard library and numpy are required; `mlx` (Apple GPU) is used
for the far-field sum when it is installed.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import queue
import threading
import traceback
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"

# All numerical work runs on one dedicated thread (keeps the GPU backend on a
# single thread and stops parallel requests from fighting over the CPU).
_jobs: "queue.Queue" = queue.Queue()


def _worker():
    from core import antennas  # noqa: F401  (imports numpy / mlx on this thread)
    while True:
        fn, fut = _jobs.get()
        try:
            fut.set_result(fn(antennas))
        except BaseException as exc:  # noqa: BLE001
            fut.set_exception(exc)


def compute(fn):
    fut: Future = Future()
    _jobs.put((fn, fut))
    return fut.result()


def _route(path, body):
    if path == "/api/analyze":
        return compute(lambda a: a.analyze(body.get("type"), body.get("params") or {},
                                           body.get("resolution_deg", 2), body.get("backend")))
    if path == "/api/sweep":
        return compute(lambda a: a.sweep(body.get("type"), body.get("params") or {},
                                         body.get("start_mhz"), body.get("stop_mhz"),
                                         body.get("points", 41), body.get("backend")))
    if path == "/api/import":
        return compute(lambda a: a.import_design(body.get("name"), body.get("content")))
    if path == "/api/benchmark":
        return compute(lambda a: a.benchmark(body.get("type"), body.get("params") or {},
                                             body.get("resolution_deg", 1)))
    return None


class Handler(BaseHTTPRequestHandler):
    server_version = "AntenAnaliz/1.0"

    def log_message(self, fmt, *args):  # quiet
        pass

    def _send(self, code, payload, ctype="application/json; charset=utf-8"):
        data = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/presets":
            return self._send(200, compute(lambda a: a.presets_payload()))
        rel = "index.html" if path == "/" else path.lstrip("/")
        target = (WEB / rel).resolve()
        if WEB not in target.parents or not target.is_file():
            return self._send(404, {"ok": False, "error": "Not found"})
        ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if target.suffix == ".js":
            ctype = "text/javascript"
        if ctype.startswith("text/"):
            ctype += "; charset=utf-8"
        self._send(200, target.read_bytes(), ctype)

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length > 5_000_000:
                return self._send(400, {"ok": False, "error": "Request too large."})
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("Expected a JSON object.")
            result = _route(path, body)
            if result is None:
                return self._send(404, {"ok": False, "error": "Not found"})
            self._send(200, result)
        except ValueError as exc:            # UserError and bad input
            self._send(400, {"ok": False, "error": str(exc)})
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._send(500, {"ok": False, "error": f"Server error: {exc}"})


def main():
    ap = argparse.ArgumentParser(description="Antenna Analyzer server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8812)
    args = ap.parse_args()
    threading.Thread(target=_worker, daemon=True).start()
    backends = compute(lambda a: a.presets_payload()["backends"])
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Antenna Analyzer → http://{args.host}:{args.port}/   (backends: {', '.join(backends)})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
