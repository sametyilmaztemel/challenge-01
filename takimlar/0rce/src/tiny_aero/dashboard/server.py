"""Stdlib HTTP server: tails the runtime JSONL log and serves a single static page + JSON/SSE API.

Memory is bounded (deques), only one static file is ever served, and the log is re-opened when it is
truncated or rotated. Nothing here is required by the evaluation pipeline.
"""

from __future__ import annotations

import gzip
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
LIVE_MAX_AGE_S = 5.0  # a window older than this (server clock, time it was read) is stale: not live


# /api/state is polled once per second, often through an SSH tunnel: every list it returns is capped and
# thinned so that one update stays small (test_payload_small_for_120s_synthetic_log). The store keeps more.
API_WINDOWS = 150  # newest window records returned (slim form: only what the page plots)
API_SPECTRUM_FRAMES = 60  # spectrogram frames returned (the store keeps up to 240)
API_HEALTH_POINTS = 150  # health-trend points returned, thinned evenly over the stored ~10 min
API_EVENTS = 40  # UAV state-machine transitions returned (slim rows; the page shows at most 40)
API_EVENT_ROWS = 40  # health + novelty + device rows returned COMBINED (the page shows the newest 40 of them)
API_EXPLANATIONS = 1  # the page shows only the newest explanation
STREAM_MAX_S = 300.0  # an SSE stream is closed after this long (the client may reconnect)
MAX_STREAMS = 2  # concurrent SSE streams; more get 503
HANDLER_TIMEOUT_S = 10.0  # socket timeout of every request (a stalled tunnel cannot pin a thread forever)
GZIP_MIN_BYTES = 1024


def _thin(seq: list, n: int) -> list:
    """At most ``n`` items, evenly spaced, always including the newest one."""
    if len(seq) <= n:
        return seq
    step = len(seq) / n
    return [seq[min(len(seq) - 1, int(len(seq) - 1 - i * step))] for i in range(n)][::-1]


def _r(x, nd: int):
    return round(x, nd) if isinstance(x, float) else x


def _quant_hex(frames: list, key: str):
    """Quantise one spectrogram channel to 0..255 over all returned frames (the page colours it on exactly
    that common scale anyway) and pack each frame as a hex string: ~6x smaller than JSON floats."""
    vals = [v for r in frames for v in r[key] if isinstance(v, (int, float)) and v == v]
    lo = min(vals) if vals else 0.0
    hi = max(vals) if vals else 1.0
    span = (hi - lo) or 1.0
    out = []
    for r in frames:
        out.append("".join("%02x" % (max(0, min(255, int(round((v - lo) / span * 255))))
                                     if isinstance(v, (int, float)) and v == v else 0) for v in r[key]))
    return out, [_r(float(lo), 3), _r(float(hi), 3)]


def _spectrogram(recs: list) -> dict:
    if not recs:
        return {"freq_edges": [], "frames": [], "scale": {}}
    recs = _thin(recs, API_SPECTRUM_FRAMES)  # keep the newest frame, thin evenly
    last = recs[-1]
    acc, acc_scale = _quant_hex(recs, "accel")
    gyr, gyr_scale = _quant_hex(recs, "gyro")
    return {
        "freq_edges": [_r(x, 2) for x in last.get("freq_edges", [])],
        "encoding": "hex8",  # each frame: 2 hex digits per bin, 00 = scale[0], ff = scale[1] (log10 power)
        "scale": {"accel": acc_scale, "gyro": gyr_scale},
        "frames": [{"t": _r(r.get("t_mono"), 3), "accel": a, "gyro": g,
                    "dom_accel": _r(r.get("dominant_hz_accel"), 1), "dom_gyro": _r(r.get("dominant_hz_gyro"), 1)}
                   for r, a, g in zip(recs, acc, gyr)],
    }


def _slim_window(w: dict) -> dict:
    p = w.get("probs")
    probs: dict = p if isinstance(p, dict) else {}
    return {"t_mono": _r(w.get("t_mono"), 3), "confidence": _r(w.get("confidence"), 4),
            "p_normal": _r(probs.get("normal"), 4), "valid": w.get("valid")}


REASON_MAX = 120  # characters of a free-text reason returned per row (the table cell is one line anyway)


def _clip(v):
    return v[:REASON_MAX] if isinstance(v, str) else v


def _slim_event(e: dict) -> dict:
    return {k: _clip(_r(e.get(k), 4)) for k in ("t_mono", "state", "previous", "label", "confidence", "reason")}


def _slim_row(e: dict, full: bool) -> dict:
    """One health/novelty/device record with only the fields the page reads. ``top_features`` is kept in
    full (5) only on the record a card details (``full``); table rows need just the first one."""
    keep = ("t_mono", "kind", "flag", "active", "state", "health_index", "reason", "score", "threshold",
            "nearest_class", "cnn_prediction")
    out = {k: _clip(_r(e[k], 4)) for k in keep if k in e}
    tf = e.get("top_features")
    if isinstance(tf, list) and tf:
        out["top_features"] = [{"feature": x.get("feature"), "z": _r(x.get("z"), 2)}
                               for x in tf[:5 if full else 1] if isinstance(x, dict)]
    return out


def _event_rows(lists: Dict[str, list], pinned_state: Dict[str, str], n: int) -> Dict[str, list]:
    """The newest ``n`` rows across all ``lists`` together (that is what the page's table shows), plus,
    per list, its newest record and its newest record in ``pinned_state`` (the cards read those)."""
    keys = []
    for name, recs in lists.items():
        for i, e in enumerate(recs):
            t = e.get("t_mono")
            keys.append((t if isinstance(t, (int, float)) else float("-inf"), name, i))
    chosen = {(name, i) for _, name, i in sorted(keys, key=lambda k: (k[0], k[2]))[-n:]} if n > 0 else set()
    out = {}
    for name, recs in lists.items():
        full_i = None
        if recs:
            chosen.add((name, len(recs) - 1))
            st = pinned_state.get(name)
            hits = [i for i, e in enumerate(recs) if st is not None and e.get("state") == st]
            full_i = hits[-1] if hits else None
            if full_i is not None:
                chosen.add((name, full_i))
        out[name] = [_slim_row(e, i == full_i) for i, e in enumerate(recs) if (name, i) in chosen]
    return out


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
        self.identity: Optional[dict] = None  # newest "identity" record (board, Edge AI, providers, model)
        self.total_windows = 0
        self.bad_lines = 0
        self.resets = 0
        self.version = 0
        self.updated = None  # wall time of last record
        self.window_seen_at = None  # server wall time when the newest window was read
        self.summary_after_window = False  # a summary (end of run) arrived after the newest window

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
            self.identity = None
            self.window_seen_at = None
            self.summary_after_window = False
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
                self.window_seen_at = time.time()
                self.summary_after_window = False
            elif kind == "event":
                self.events.append(rec)
            elif kind == "summary":
                self.summary = rec
                self.summary_after_window = True
            elif kind == "health":
                self.health = rec
                db = rec.get("device_baseline") if isinstance(rec.get("device_baseline"), dict) else {}
                sc, th = db.get("last_score"), db.get("threshold")
                ratio = sc / th if isinstance(sc, (int, float)) and isinstance(th, (int, float)) and th > 0 else None
                self.health_history.append({"t_mono": _r(rec.get("t_mono"), 2),
                                            "health_index": _r(rec.get("health_index"), 2),
                                            "dev_ratio": _r(ratio, 3)})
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
            elif kind == "identity":
                self.identity = rec
            else:
                return
            self.version += 1
            self.updated = time.time()

    def snapshot(self) -> Dict:
        """What /api/state returns: the newest values plus capped, thinned history (see API_* caps)."""
        with self.lock:
            wins = list(self.windows)
            last = wins[-1] if wins else None
            ev = list(self.events)
            spec = list(self.spectra)
            source = last.get("source") if last else None
            health = self.health
            dev_bl = health.get("device_baseline") if isinstance(health, dict) else None
            now = time.time()
            onboard = source is not None and str(source).startswith(LIVE_PREFIXES)
            fresh = self.window_seen_at is not None and now - self.window_seen_at <= LIVE_MAX_AGE_S
            # live = on-board sensor AND the run has not ended AND windows are still arriving; an archived
            # board log (ended, or simply old) is a recording and must never show as LIVE
            live_reason = None
            if onboard and self.summary_after_window:
                live_reason = "ended"
            elif onboard and not fresh:
                live_reason = "stale"
            rows = _event_rows({"health_events": list(self.health_events), "novelty": list(self.novelty),
                                "device_events": list(self.device_events)},
                               {"novelty": "NOVEL_PATTERN", "device_events": "DEVICE_ANOMALY"}, API_EVENT_ROWS)
            return {
                "version": self.version,
                "server_time": now,
                "last_update": self.updated,
                "state": ev[-1]["state"] if ev else ("INITIALIZING" if last is None else "NORMAL"),
                "last_window": last,
                "source": source,
                # allow-list on the WINDOW source: replay, synthetic and dry-run ("dryrun-sim:") are never live
                "is_live": None if source is None else (onboard and live_reason is None),
                "not_live_reason": None if source is None or (onboard and live_reason is None)
                else (live_reason or "replay"),
                "identity": self.identity,
                "windows": [_slim_window(w) for w in wins[-API_WINDOWS:]],
                "windows_in_store": len(wins),
                "events": [_slim_event(e) for e in ev[-API_EVENTS:]],
                "summary": self.summary,
                "health": self.health,
                "health_history": _thin(list(self.health_history), API_HEALTH_POINTS),
                "explanations": list(self.explanations)[-API_EXPLANATIONS:],
                "health_events": rows["health_events"],
                "novelty": rows["novelty"],
                "spectrogram": _spectrogram(spec),
                "severity": self.severity,
                "device_events": rows["device_events"],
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
    timeout = HANDLER_TIMEOUT_S  # socket timeout for reads and writes of every request

    def log_message(self, fmt, *args):  # quiet
        pass

    def _gzip_ok(self) -> bool:
        acc = self.headers.get("Accept-Encoding", "") if self.headers else ""
        for tok in acc.split(","):
            name, _, params = tok.strip().partition(";")
            if name.strip().lower() == "gzip":
                q = params.replace(" ", "").lower()
                try:
                    return float(q[2:]) > 0 if q.startswith("q=") else True  # "gzip;q=0" refuses it
                except ValueError:
                    return False
        return False

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        gz = code == 200 and len(body) >= GZIP_MIN_BYTES and self._gzip_ok()
        if gz:
            body = gzip.compress(body, compresslevel=5)
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        if gz:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Vary", "Accept-Encoding")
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
            body = json.dumps(self.state.snapshot(), separators=(",", ":")).encode()
            self._send(200, body, "application/json")
        elif path == "/api/stream":
            self._stream()
        else:
            self._send(404, b"not found", "text/plain")

    def _stream(self) -> None:
        """Server-sent events (not used by the page, which polls): bounded in number and in duration."""
        srv: "_Server" = self.server  # type: ignore[assignment]
        state = self.state
        if state is None or not srv.streams.acquire(blocking=False):
            self._send(503, b"too many streams", "text/plain")
            return
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last, end = -1, time.monotonic() + srv.stream_max_s
            while not srv.stopping.is_set() and time.monotonic() < end:
                snap = state.snapshot()
                if snap["version"] != last:
                    last = snap["version"]
                    self.wfile.write(b"data: " + json.dumps(snap, separators=(",", ":")).encode() + b"\n\n")
                else:
                    self.wfile.write(b": keepalive\n\n")
                self.wfile.flush()
                srv.stopping.wait(1.0)
        except (BrokenPipeError, ConnectionResetError, OSError, ValueError):
            pass
        finally:
            srv.streams.release()
            self.close_connection = True

    def do_POST(self):  # noqa: N802 - read-only
        self._send(405, b"method not allowed", "text/plain")

    do_PUT = do_DELETE = do_POST  # noqa: N815


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.stopping = threading.Event()
        self.streams = threading.BoundedSemaphore(MAX_STREAMS)
        self.stream_max_s = STREAM_MAX_S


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
