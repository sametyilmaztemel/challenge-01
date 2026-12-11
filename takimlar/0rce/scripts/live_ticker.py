"""Compact, video-readable view of a live JSONL log (scripts/demo_remote.sh --show).

python3 scripts/live_ticker.py <live.jsonl> [--every 1.0] [--pid PID] [--wait 60] [--stderr live.err]

Follows the log while ``tiny_aero live --quiet --log`` writes it and prints
- at most one status line per ``--every`` seconds (0 = only changes), and
- one line immediately for every change that matters on camera: device-baseline anomaly start/end
  (learn-and-monitor, ADR-0009) and stimulus command changes (ADR-0013). Entering/leaving the confirmed
  ANOMALY state of the classifier is NOT printed as a line (it flickers while the self-test saturates windows);
  the classifier state is part of the status line.
Stops after the ``summary`` record, or when the process ``--pid`` has exited and the log is drained.
Unparsable lines (a partly written last line) are kept until they are complete; broken lines are skipped.
Exit code 0 when a summary record was seen, 3 otherwise (the live run crashed or was killed).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Callable, Optional, TextIO

FSM_LABEL = {"NORMAL": "NORMAL", "SUSPECTED_ANOMALY": "ŞÜPHELİ", "ANOMALY": "ANOMALİ",
             "INITIALIZING": "BAŞLIYOR", "SENSOR_INVALID": "GEÇERSİZ", "UNKNOWN": "BİLİNMİYOR",
             "DEGRADED": "BOZULMUŞ"}


def _now() -> str:
    return time.strftime("%H:%M:%S")


def _stimulus_text(rec: dict) -> str:
    mode = str(rec.get("mode", "?"))
    kind = str(rec.get("stimulus_kind", ""))
    what = ("öz-test, simüle; kart hareket etmiyor" if kind.startswith("selftest")
            else "yazılım enjeksiyonu; fiziksel olay değil" if kind.startswith("inject") else kind)
    if not rec.get("active"):
        return "uyarım kapalı"
    return f"uyarım AÇIK {mode}  ({what})"


class Ticker:
    """Turns log records into a few readable lines. ``out`` receives complete lines."""

    def __init__(self, every_s: float = 1.0, out: Callable[[str], None] = print,
                 clock: Callable[[], float] = time.monotonic, stamp: Callable[[], str] = _now):
        self.every_s = every_s
        self.out = out
        self.clock = clock
        self.stamp = stamp
        self.last_tick: Optional[float] = None
        self.window: Optional[dict] = None
        self.fsm = "INITIALIZING"
        self.device_active = False
        self.score: Optional[float] = None
        self.threshold: Optional[float] = None
        self.stimulus = "uyarım kapalı"
        self.windows = 0
        self.summary: Optional[dict] = None
        self.device_episodes = 0

    def _line(self, text: str) -> None:
        self.out(f"{self.stamp()}  {text}")

    def status(self) -> str:
        w = self.window or {}
        be = str(w.get("backend", "-")).upper()
        dev = "ANOMALİ" if self.device_active else "normal"
        sc = (f"skor {self.score:5.1f}/{self.threshold:.1f}" if self.score is not None and self.threshold
              else "skor -")
        lat = w.get("latency_ms")
        lat_s = f"{lat:.1f} ms" if isinstance(lat, (int, float)) else "-"
        return (f"cihaz {dev:<7} {sc} | sınıf {str(w.get('predicted', '-')):<18} "
                f"({FSM_LABEL.get(self.fsm, self.fsm)}) | {be} {lat_s} | {self.stimulus}")

    def feed(self, rec: dict) -> None:
        kind = rec.get("kind")
        if kind == "window":
            self.window = rec
            self.windows += 1
        elif kind == "health":
            db = rec.get("device_baseline") or {}
            if isinstance(db.get("last_score"), (int, float)):
                self.score = float(db["last_score"])
            if isinstance(db.get("threshold"), (int, float)):
                self.threshold = float(db["threshold"])
        elif kind == "device":
            st = rec.get("state")
            if st == "DEVICE_ANOMALY":
                self.device_active = True
                self.device_episodes += 1
                if isinstance(rec.get("score"), (int, float)):
                    self.score = float(rec["score"])
                if isinstance(rec.get("threshold"), (int, float)):
                    self.threshold = float(rec["threshold"])
                top = rec.get("top_features") or []
                why = f"  en çok: {top[0].get('feature')}" if top and isinstance(top[0], dict) else ""
                self._line(f">>> CİHAZ ANOMALİSİ (öğrenilen normalden sapma) skor {self.score or 0:.1f} > "
                           f"eşik {self.threshold or 0:.1f}{why}")
            elif st == "DEVICE_ANOMALY_END":
                self.device_active = False
                # the end record carries no score today; never show the stale episode score next to "normal"
                end_score = rec.get("score")
                self.score = float(end_score) if isinstance(end_score, (int, float)) else None
                if isinstance(rec.get("threshold"), (int, float)):
                    self.threshold = float(rec["threshold"])
                self._line("<<< cihaz normale döndü")
        elif kind == "stimulus":
            self.stimulus = "uyarım " + (str(rec.get("mode")) if rec.get("active") else "kapalı")
            self._line("~~~ " + _stimulus_text(rec))
        elif kind == "event":
            # classifier state: shown in the status line only (it flickers during a self-test, and on a still
            # board it is out of domain; the headline signal is the device baseline)
            if isinstance(rec.get("state"), str):
                self.fsm = rec["state"]
        elif kind == "summary":
            self.summary = rec
        now = self.clock()
        if self.every_s > 0 and self.window is not None and (
                self.last_tick is None or now - self.last_tick >= self.every_s):
            self.last_tick = now
            self._line(self.status())

    def final(self) -> str:
        s = self.summary
        if not s:
            return (f"özet yok: canlı izleme özet yazmadan bitti ({self.windows} pencere görüldü)")
        be = str(s.get("backend", "-")).upper()
        mean = s.get("infer_mean_ms")
        mean_s = f"{mean:.2f} ms" if isinstance(mean, (int, float)) else "-"
        return (f"özet: {int(s.get('windows') or 0)} pencere, geçersiz {int(s.get('invalid_windows') or 0)}, "
                f"cihaz anomalisi bölümü {self.device_episodes}, arka uç {be}, ortalama çıkarım {mean_s}")


def _alive(pid: Optional[int]) -> bool:
    if pid is None:
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # exists, owned by another user
        return True
    return True


class _SideFile:
    """Echo complete non-JSON lines of the live process's stderr (``[tiny-aero] ...`` start-up lines, errors)."""

    def __init__(self, path: Optional[Path], out: Callable[[str], None]):
        self.path, self.out, self.buf = path, out, ""
        self.fh: Optional[TextIO] = None

    def pump(self, final: bool = False) -> None:
        if self.path is None:
            return
        if self.fh is None:
            try:
                self.fh = open(self.path, encoding="utf-8", errors="replace")
            except FileNotFoundError:
                return
        self.buf += self.fh.read()
        *lines, self.buf = self.buf.split("\n")
        if final and self.buf:
            lines, self.buf = lines + [self.buf], ""
        for ln in lines:
            if ln.strip() and not ln.lstrip().startswith("{"):
                self.out(ln.rstrip())

    def close(self) -> None:
        if self.fh is not None:
            self.fh.close()


def follow(path: Path, ticker: Ticker, pid: Optional[int] = None, wait_s: float = 60.0,
           poll_s: float = 0.1, sleep: Callable[[float], None] = time.sleep,
           side: Optional[_SideFile] = None) -> bool:
    """Feed records until the summary record or until ``pid`` is gone and the file is drained."""
    own_side = side is None
    side = side or _SideFile(None, ticker.out)
    t0 = time.monotonic()
    fh: Optional[TextIO] = None
    try:
        while fh is None:
            side.pump()
            try:
                fh = open(path, encoding="utf-8", errors="replace")
            except FileNotFoundError:
                if not _alive(pid) or time.monotonic() - t0 > wait_s:
                    side.pump(final=True)
                    return False
                sleep(poll_s)
        buf = ""
        with fh:
            while True:
                side.pump()
                alive = _alive(pid)  # sampled BEFORE the read: nothing written after this read is lost
                chunk = fh.read()
                if chunk:
                    buf += chunk
                    *lines, buf = buf.split("\n")
                    for ln in lines:
                        ln = ln.strip()
                        if not ln:
                            continue
                        try:
                            rec = json.loads(ln)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(rec, dict):
                            ticker.feed(rec)
                            if rec.get("kind") == "summary":
                                side.pump(final=not _alive(pid))
                                return True
                    continue
                if not alive:
                    side.pump(final=True)
                    return False
                sleep(poll_s)
    finally:
        if own_side:
            side.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("log")
    ap.add_argument("--every", type=float, default=1.0, help="status line period in seconds (0 = only changes)")
    ap.add_argument("--pid", type=int, default=None, help="stop when this process has exited")
    ap.add_argument("--wait", type=float, default=60.0, help="seconds to wait for the log file to appear")
    ap.add_argument("--stderr", default=None, help="stderr file of the live process: its non-JSON lines are echoed")
    a = ap.parse_args(argv)

    def out(line: str) -> None:
        try:
            print(line, flush=True)
        except BrokenPipeError:  # reader (tee/head) went away: stop quietly
            os._exit(0)

    if a.pid is not None:
        # Ctrl+C stops the live process (it writes its summary); the ticker drains the log and ends with it
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    t = Ticker(every_s=a.every, out=out)
    def err(line: str) -> None:  # terminal only: the take file (stdout) never gets paths or tracebacks
        try:
            print(line, file=sys.stderr, flush=True)
        except BrokenPipeError:
            pass

    side = _SideFile(Path(a.stderr) if a.stderr else None, err)
    ok = follow(Path(a.log), t, pid=a.pid, wait_s=a.wait, side=side)
    if a.pid is not None:  # the live process prints its last lines after the summary record
        for _ in range(50):
            if not _alive(a.pid):
                break
            time.sleep(0.1)
        side.pump(final=True)
    side.close()
    out(t.final())
    return 0 if ok and t.summary else 3


if __name__ == "__main__":
    sys.exit(main())
