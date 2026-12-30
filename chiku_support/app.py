"""The web page of the tool. It runs on this computer only and answers no other machine."""

import collections
import json
import os
import secrets
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from . import decision, encoder, signals
from .signals import Problem

PAGE = Path(__file__).with_name("page.html")
LARGEST_FILE = 2 << 30
KEPT_RECORDINGS = 8  # features only, in memory, gone when the app stops
HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
    "connect-src 'self'; form-action 'none'; frame-ancestors 'self'",
}


class Handler(BaseHTTPRequestHandler):
    parameters, card = None, None
    recordings, lock = collections.OrderedDict(), threading.Lock()

    def log_message(self, *args):
        pass

    def reply(self, code, body, kind="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        for name, value in HEADERS.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def is_local(self):
        """Refuse other host names and other websites, so that no web page can reach the tool."""
        port = self.server.server_address[1]
        allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in allowed and (
            origin is None or origin.split("//")[-1] in allowed
        )

    def do_GET(self):
        if not self.is_local():
            return self.reply(403, {"error": "local use only"})
        if self.path in ("/", "/index.html"):
            return self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        self.reply(404, {"error": "not found"})

    def do_POST(self):
        if not self.is_local():
            return self.reply(403, {"error": "local use only"})
        try:
            size = int(self.headers.get("Content-Length", 0))
            if self.path == "/eeg":
                return self.reply(200, self.read_eeg(size))
            if self.path == "/score":
                return self.reply(200, self.score(size))
            self.reply(404, {"error": "not found"})
        except Problem as e:
            self.close_connection = True
            self.reply(400, {"error": str(e)})
        except json.JSONDecodeError:
            self.reply(400, {"error": "The answers could not be read."})
        except Exception as e:
            self.close_connection = True
            print("error:", type(e).__name__, file=sys.stderr)  # never the content of a file
            self.reply(
                500,
                {"error": "Something went wrong while reading this recording. Nothing was scored."},
            )

    def read_eeg(self, size):
        if not 256 < size <= LARGEST_FILE:
            raise Problem("This file is empty or larger than 2 GB.")
        handle, path = tempfile.mkstemp(suffix=".edf")  # readable by this user only, removed below
        try:
            with os.fdopen(handle, "wb") as f:
                while size > 0:
                    block = self.rfile.read(min(size, 1 << 20))
                    if not block:
                        raise Problem("The file did not arrive completely. Add it again.")
                    f.write(block)
                    size -= len(block)
            start = time.time()
            eeg = signals.features(path)
        finally:
            os.unlink(path)
        eeg[2]["seconds"] = round(time.time() - start, 1)
        key = secrets.token_urlsafe(16)
        with self.lock:
            self.recordings[key] = eeg
            while len(self.recordings) > KEPT_RECORDINGS:
                self.recordings.popitem(last=False)
        return dict(id=key, info=eeg[2])

    def score(self, size):
        form = json.loads(self.rfile.read(size)) if 0 < size < 10000 else None
        if not isinstance(form, dict):
            raise Problem("The answers could not be read.")
        with self.lock:
            eeg = self.recordings.get(form.get("id"))
        if eeg is None:
            raise Problem("Add the EEG file again.")
        return decision.report(self.parameters, self.card, form, eeg)


def serve(port=8765):
    Handler.parameters, Handler.card = decision.load()
    encoder.embed(
        np.zeros((1, 19, 2000)), np.ones(19, bool)
    )  # load the encoder before the first file
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(
        f"Chiku decision support: http://127.0.0.1:{server.server_address[1]}  (Ctrl+C stops it)",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
