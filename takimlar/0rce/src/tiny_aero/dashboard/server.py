"""Stdlib HTTP server: tails the runtime JSONL log and serves a single static page + JSON/SSE API.

Memory is bounded (deques), only one static file is ever served, and the log is re-opened when it is
truncated or rotated. Nothing here is required by the evaluation pipeline.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Deque, Dict, Optional

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
MAX_LINE = 1 << 20  # ignore absurd lines (1 MiB)
LIVE_PREFIXES = ("icm20948",)  # allow-list: only the real on-board sensor counts as live; anything else is replay


API_SPECTRUM_FRAMES = 120  # frames returned by /api/state (the store keeps up to 240)


def _spectrogram(recs: list) -> dict:
    if not recs:
        return {"freq_edges": [], "frames": []}
    if len(recs) > API_SPECTRUM_FRAMES:  # keep the newest frame, thin evenly
        step = len(recs) / API_SPECTRUM_FRAMES
        recs = [recs[min(len(recs) - 1, int(len(recs) - 1 - i * step))] for i in range(API_SPECTRUM_FRAMES)][::-1]
    last = recs[-1]
    return {
        "freq_edges": last.get("freq_edges", []),
        "frames": [{"t": r.get("t_mono"), "accel": r["accel"], "gyro": r["gyro"],
                    "dom_accel": r.get("dominant_hz_accel"), "dom_gyro": r.get("dominant_hz_gyro")} for r in recs],
    }


class DashboardState:
    """Thread-safe bounded store of the parsed log."""

    def __init__(self, max_windows: int = 600, max_events: int = 200, max_health: int = 600,
                 max_spectra: int = 240):
        self.lock = threading.Lock()
        self.windows: Deque[dict] = deque(maxlen=max_windows)
        self.events: Deque[dict] = deque(maxlen=max_events)
        self.summary: Optional[dict] = None
        self.health: Optional[dict] = None
        self.health_history: Deque[dict] = deque(maxlen=max_health)
        self.explanations: Deque[dict] = deque(maxlen=20)
        self.health_events: Deque[dict] = deque(maxlen=50)
        self.novelty: Deque[dict] = deque(maxlen=50)
        self.spectra: Deque[dict] = deque(maxlen=max_spectra)
        self.device_events: Deque[dict] = deque(maxlen=50)
        self.stimulus: Optional[dict] = None  # last stimulus command record (ADR-0013)
        self.severity: Optional[dict] = None
        self.total_windows = 0
        self.bad_lines = 0
        self.resets = 0
        self.version = 0
        self.updated = None  # wall time of last record

    def reset(self) -> None:
        with self.lock:
            self.windows.clear()
            self.events.clear()
            self.summary = None
            self.health = None
            self.health_history.clear()
            self.explanations.clear()
            self.health_events.clear()
            self.novelty.clear()
            self.spectra.clear()
            self.device_events.clear()
            self.stimulus = None
            self.severity = None
            self.total_windows = 0
            self.resets += 1
            self.version += 1

    def add_line(self, line: str) -> None:
        line = line.strip()
        if not line:
            return
        try:
            rec = json.loads(line)
            kind = rec["kind"]
        except (ValueError, KeyError, TypeError):
            with self.lock:
                self.bad_lines += 1
            return
        if not isinstance(rec, dict):
            return
        with self.lock:
            if kind == "window":
                self.windows.append(rec)
                sev = rec.get("severity")
                self.severity = sev if isinstance(sev, dict) else None
                self.total_windows += 1
            elif kind == "event":
                self.events.append(rec)
            elif kind == "summary":
                self.summary = rec
            elif kind == "health":
                self.health = rec
                self.health_history.append({"t_mono": rec.get("t_mono"), "health_index": rec.get("health_index"),
                                            "sensor_health": rec.get("sensor_health")})
            elif kind == "explanation":
                self.explanations.append(rec)
            elif kind == "health_event" or (kind == "sensor" and "flag" in rec):
                # health.py's gyro-flag event carries its own "kind": "sensor", which overrides the
                # logger's "health_event" tag, so such records arrive as kind "sensor".
                self.health_events.append(rec)
            elif kind == "spectrum":
                if isinstance(rec.get("accel"), list) and isinstance(rec.get("gyro"), list):
                    self.spectra.append(rec)
            elif kind == "device":
                self.device_events.append(rec)
            elif kind == "novelty":
                self.novelty.append(rec)
            elif kind == "stimulus":
                self.stimulus = rec
            else:
                return
            self.version += 1
            self.updated = time.time()

    def snapshot(self) -> Dict:
        with self.lock:
            wins = list(self.windows)
            last = wins[-1] if wins else None
            ev = list(self.events)
            spec = list(self.spectra)
            source = last.get("source") if last else None
            health = self.health
            dev_bl = health.get("device_baseline") if isinstance(health, dict) else None
            return {
                "version": self.version,
                "server_time": time.time(),
                "last_update": self.updated,
                "state": ev[-1]["state"] if ev else ("INITIALIZING" if last is None else "NORMAL"),
                "last_window": last,
                "source": source,
                "is_live": None if source is None else source.startswith(LIVE_PREFIXES),
                "windows": wins,
                "events": ev,
                "summary": self.summary,
                "health": self.health,
                "health_history": list(self.health_history),
                "explanations": list(self.explanations),
                "health_events": list(self.health_events),
                "novelty": list(self.novelty),
                "spectrogram": _spectrogram(spec),
                "severity": self.severity,
                "device_events": list(self.device_events),
                "stimulus": self.stimulus,
                "device_baseline": dev_bl if isinstance(dev_bl, dict) else None,
                "total_windows": self.total_windows,
                "bad_lines": self.bad_lines,
                "log_resets": self.resets,
            }


class LogTailer(threading.Thread):
    """Polls the file, handling not-yet-existing, truncation and rotation (inode change)."""

    def __init__(self, path: str, state: DashboardState, interval: float = 0.25):
        super().__init__(daemon=True, name="log-tailer")
        self.path = path
        self.state = state
        self.interval = interval
        self.stop_event = threading.Event()
        self._fh = None
        self._ino = None
        self._buf = b""

    def _open(self) -> bool:
        try:
            self._fh = open(self.path, "rb")
            self._ino = os.fstat(self._fh.fileno()).st_ino
            self._buf = b""
            return True
        except OSError:
            self._fh = None
            return False

    def poll_once(self) -> None:
        if self._fh is None and not self._open():
            return
        try:
            st = os.stat(self.path)
        except OSError:  # removed (rotation in progress): keep what was written to the old file
            self._drain()
            self._close()
            return
        if st.st_ino != self._ino:  # rotation: finish the old file, keep the history, follow the new file
            self._drain()
            self._close()
            if not self._open():
                return
        elif st.st_size < self._fh.tell():  # truncation: a new run reusing the file -> start over
            self._close()
            self.state.reset()
            if not self._open():
                return
        self._drain()

    def _drain(self) -> None:
        if self._fh is None:
            return
        while True:
            chunk = self._fh.read(1 << 16)
            if not chunk:
                break
            self._buf += chunk
            *lines, self._buf = self._buf.split(b"\n")
            for ln in lines:
                if len(ln) <= MAX_LINE:
                    self.state.add_line(ln.decode("utf-8", "replace"))
            if len(self._buf) > MAX_LINE:
                self._buf = b""

    def _close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            except OSError:
                pass
        self._fh = None
        self._ino = None

    def run(self) -> None:
        while not self.stop_event.is_set():
            try:
                self.poll_once()
            except Exception:  # never let the tailer die
                self._close()
            self.stop_event.wait(self.interval)
        self._close()

    def stop(self) -> None:
        self.stop_event.set()


class Handler(BaseHTTPRequestHandler):
    server_version = "TinyAeroDashboard"
    state: Optional[DashboardState] = None  # set by make_server

    def log_message(self, fmt, *args):  # quiet
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'unsafe-inline'; "
                         "script-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data:")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            try:
                self._send(200, STATIC_INDEX.read_bytes(), "text/html; charset=utf-8")
            except OSError:
                self._send(500, b"index.html missing", "text/plain")
        elif path == "/api/state":
            self._send(200, json.dumps(self.state.snapshot()).encode(), "application/json")
        elif path == "/api/stream":
            self._stream()
        else:
            self._send(404, b"not found", "text/plain")

    def _stream(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        last = -1
        try:
            while not self.server.stopping.is_set():
                snap = self.state.snapshot()
                if snap["version"] != last:
                    last = snap["version"]
                    self.wfile.write(b"data: " + json.dumps(snap).encode() + b"\n\n")
                else:
                    self.wfile.write(b": keepalive\n\n")
                self.wfile.flush()
                self.server.stopping.wait(1.0)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def do_POST(self):  # noqa: N802 - read-only
        self._send(405, b"method not allowed", "text/plain")

    do_PUT = do_DELETE = do_POST  # noqa: N815


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.stopping = threading.Event()


def make_server(log_path: str, host: str = "127.0.0.1", port: int = 8765, max_windows: int = 600,
                poll_interval: float = 0.25):
    """Returns (httpd, tailer, state); caller starts tailer and serves httpd."""
    state = DashboardState(max_windows=max_windows)
    handler = type("BoundHandler", (Handler,), {"state": state})
    httpd = _Server((host, port), handler)
    tailer = LogTailer(log_path, state, poll_interval)
    return httpd, tailer, state


def serve(log_path: str, host: str, port: int, max_windows: int = 600) -> int:
    httpd, tailer, _ = make_server(log_path, host, port, max_windows)
    tailer.start()
    print(f"tiny-aero dashboard on http://{host}:{httpd.server_address[1]}/  (tailing {log_path}; Ctrl+C to stop)")
    try:
        httpd.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.stopping.set()
        tailer.stop()
        httpd.server_close()
    return 0
