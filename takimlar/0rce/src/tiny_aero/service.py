"""Long-running monitoring service (``python -m tiny_aero serve``), ADR-0014.

The same pipeline as ``live`` (sensor thread -> validation -> TIDL/CPU inference -> monitor layers -> JSONL),
packaged for unattended operation on a machine or vehicle:

* JSON configuration file (stdlib only; ``deploy/config.example.json``), validated with clear errors;
* size-based JSONL log rotation (bounded disk use);
* automatic recovery: a sensor or bus failure ends the current run, is logged as a ``service`` record and the
  service reopens sensor and model with exponential back-off (bounded), instead of dying;
* atomic ``status.json`` (state, health, uptime, restarts, backend, last error) for supervisors and humans;
* liveness timer: ``status.json`` keeps being refreshed even when no window completes; ``last_window_age_s``
  grows and the state becomes ``STALLED`` after ``stall_after_s`` (optionally the run is restarted after
  ``stall_restart_s``);
* the model (TIDL probe + session) is opened ONCE and reopened only after the model itself failed;
* optional in-process dashboard (loopback only) and optional MAVLink telemetry (passive, outbound UDP);
* SIGTERM/SIGINT -> clean shutdown, exit code 0 (systemd ``Restart=on-failure`` handles real crashes).

The jury evaluation (``degerlendir.sh``) never uses this module.
"""

from __future__ import annotations

import dataclasses
import gc
import json
import math
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from .contracts import json_safe
from .events import JsonlLogger

DEFAULTS: Dict[str, Any] = {
    "model_dir": None,  # null -> the packaged model/ folder
    "backend": "tidl",
    "allow_cpu_fallback": False,
    "threads": 1,
    "probe_timeout_s": 180.0,  # TIDL availability probe (child process); generous: a service may boot cold
    "device": "/dev/spidev0.3",
    "spi_hz": 1_000_000,
    "imu_read_mode": "poll",  # "fifo": hardware FIFO (docs/SENSOR_INTEGRATION.md), not yet verified on the O1
    "stride": 32,
    "baseline": None,
    "log_dir": "/var/log/tiny-aero",
    "log_max_mb": 20.0,
    "log_keep": 5,
    "status_every_s": 2.0,
    "stall_after_s": 5.0,  # no completed window for this long -> state STALLED (status.json, MAVLink)
    "stall_restart_s": 30.0,  # ... and for this long -> restart the sensor run (0 = never)
    "restart_backoff_s": [1, 2, 5, 10, 30],
    "max_restarts": 0,  # 0 = unlimited
    "dashboard": {"enabled": False, "host": "127.0.0.1", "port": 8765},
    "mavlink": {"enabled": False, "host": "127.0.0.1", "port": 14550, "sysid": 1, "compid": 191, "rate_hz": 4.0},
}


class ConfigError(ValueError):
    pass


def load_config(path: Optional[str]) -> Dict[str, Any]:
    """Defaults <- JSON file. Unknown keys and wrong types are errors (a typo must not be silently ignored)."""
    cfg = json.loads(json.dumps(DEFAULTS))
    if path:
        try:
            user = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ConfigError(f"cannot read config {path}: {exc}") from None
        if not isinstance(user, dict):
            raise ConfigError("config must be a JSON object")
        for k, v in user.items():
            if k.startswith("_"):  # comments
                continue
            if k not in DEFAULTS:
                raise ConfigError(f"unknown config key: {k!r}")
            if isinstance(DEFAULTS[k], dict):
                if not isinstance(v, dict):
                    raise ConfigError(f"{k} must be an object")
                for kk, vv in v.items():
                    if kk not in DEFAULTS[k]:
                        raise ConfigError(f"unknown config key: {k}.{kk}")
                    cfg[k][kk] = vv
            else:
                cfg[k] = v
    _validate(cfg)
    return cfg


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _validate(cfg: Dict[str, Any]) -> None:
    import ipaddress

    def need(cond, msg):
        if not cond:
            raise ConfigError(msg)

    need(cfg["backend"] in ("tidl", "cpu", "auto"), "backend must be tidl, cpu or auto")
    need(cfg["model_dir"] is None or isinstance(cfg["model_dir"], str), "model_dir must be null or a path")
    need(isinstance(cfg["allow_cpu_fallback"], bool), "allow_cpu_fallback must be true/false")
    for key, lo in (("threads", 1), ("stride", 1), ("log_keep", 1), ("max_restarts", 0), ("spi_hz", 1)):
        need(_is_int(cfg[key]) and cfg[key] >= lo, f"{key} must be an integer >= {lo}")
    need(cfg["spi_hz"] <= 7_000_000, "spi_hz must be <= 7000000 (board DTS limit)")
    for key, lo in (("log_max_mb", 0.1), ("status_every_s", 0.2), ("probe_timeout_s", 1.0), ("stall_after_s", 0.5)):
        need(_is_num(cfg[key]) and cfg[key] >= lo, f"{key} must be a number >= {lo}")
    sr = cfg["stall_restart_s"]
    need(_is_num(sr) and (sr == 0 or sr >= cfg["stall_after_s"]),
         "stall_restart_s must be 0 (never) or a number >= stall_after_s")
    need(isinstance(cfg["device"], str) and cfg["device"], "device must be a path string")
    need(cfg["imu_read_mode"] in ("poll", "fifo"), "imu_read_mode must be poll or fifo")
    need(isinstance(cfg["log_dir"], str) and cfg["log_dir"], "log_dir must be a path string")
    bl = cfg["baseline"]
    need(bl is None or (isinstance(bl, str) and Path(bl).is_file()),
         "baseline must be null or an existing device_baseline.json (a typo would silently disable the layer)")
    bo = cfg["restart_backoff_s"]
    need(isinstance(bo, list) and bo and all(_is_num(x) and x > 0 for x in bo),
         "restart_backoff_s must be a non-empty list of seconds > 0")
    for sect in ("dashboard", "mavlink"):
        need(isinstance(cfg[sect]["enabled"], bool), f"{sect}.enabled must be true/false")
        need(_is_int(cfg[sect]["port"]) and 0 <= cfg[sect]["port"] <= 65535, f"{sect}.port must be 0..65535")
    need(cfg["dashboard"]["host"] in ("127.0.0.1", "localhost", "::1"),
         "dashboard.host must be a loopback address (use an SSH tunnel for remote viewing)")
    mv = cfg["mavlink"]
    try:
        ipaddress.ip_address(mv["host"])
    except (ValueError, TypeError):
        raise ConfigError("mavlink.host must be an IP address literal (no DNS lookups at run time)") from None
    for key in ("sysid", "compid"):
        need(_is_int(mv[key]) and 1 <= mv[key] <= 255, f"mavlink.{key} must be 1..255")
    need(_is_num(mv["rate_hz"]) and 0 < mv["rate_hz"] <= 50, "mavlink.rate_hz must be in (0, 50]")


class RotatingJsonlLogger(JsonlLogger):
    """JSONL logger that rotates ``name.jsonl`` -> ``name.jsonl.1`` ... ``.keep`` when it exceeds max_bytes.

    Rotation renames the file, so a tailer (the dashboard) sees an inode change and starts on the new file."""

    def __init__(self, path: Path, max_bytes: int, keep: int):
        self.path = Path(path)
        self.max_bytes = int(max_bytes)
        self.keep = int(keep)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rotations = 0
        self.dropped = 0  # records lost to I/O errors (full disk, read-only remount); monitoring continues
        self.last_error: Optional[str] = None
        super().__init__(open(self.path, "a", encoding="utf-8"))

    def write(self, kind: str, obj) -> None:
        """Never raises: logging problems must not stop monitoring (the supervisor would crash-loop)."""
        try:
            if self.stream is None:
                self.stream = open(self.path, "a", encoding="utf-8")
            super().write(kind, obj)
            if self.stream.tell() >= self.max_bytes:
                self.rotate()
        except (OSError, ValueError) as exc:
            self.dropped += 1
            self.last_error = f"{type(exc).__name__}: {exc}"
            try:
                if self.stream is not None:
                    self.stream.close()
            except (OSError, ValueError):
                pass
            self.stream = None  # reopen on the next write

    def rotate(self) -> None:
        if self.stream is not None:
            self.stream.close()
            self.stream = None
        for i in range(self.keep - 1, 0, -1):
            src = self.path.with_name(f"{self.path.name}.{i}")
            if src.exists():
                os.replace(src, self.path.with_name(f"{self.path.name}.{i + 1}"))
        if self.path.exists():
            os.replace(self.path, self.path.with_name(f"{self.path.name}.1"))
        oldest = self.path.with_name(f"{self.path.name}.{self.keep + 1}")
        if oldest.exists():
            oldest.unlink()
        self.stream = open(self.path, "a", encoding="utf-8")
        self.rotations += 1

    def close(self) -> None:
        if self.stream is not None:
            self.stream.close()
            self.stream = None


def write_status(path: Path, status: Dict[str, Any]) -> None:
    """Atomic JSON write (readers never see a half-written file)."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(status, ensure_ascii=False, indent=1, allow_nan=False, default=str) + "\n")
    os.replace(tmp, path)


@dataclass
class ServiceState:
    started_wall: float = field(default_factory=time.time)
    started_mono: float = field(default_factory=time.monotonic)
    runs: int = 0
    restarts: int = 0
    windows: int = 0
    last_error: Optional[str] = None
    last_error_wall: Optional[float] = None
    backend: Optional[str] = None
    model_version: Optional[str] = None
    source: Optional[str] = None
    state: str = "STARTING"
    health_index: Optional[float] = None
    p_anomaly: Optional[float] = None
    predicted: Optional[str] = None


class Service:
    """Supervises run_stream. ``open_source`` and ``open_model`` are injectable for tests."""

    def __init__(self, cfg: Dict[str, Any], open_model: Callable[[Dict[str, Any]], Any],
                 open_source: Callable[[Dict[str, Any]], Any], stop: Optional[threading.Event] = None,
                 sleep: Optional[Callable[[float], None]] = None, publisher=None, log=print):
        self.cfg = cfg
        self.open_model = open_model
        self.open_source = open_source
        self.stop_event = stop or threading.Event()
        self._sleep = sleep or (lambda s: self.stop_event.wait(s))
        self.publisher = publisher
        self.log = log
        self.st = ServiceState()
        log_dir = Path(cfg["log_dir"])
        self.logger = RotatingJsonlLogger(log_dir / "tiny-aero.jsonl", int(cfg["log_max_mb"] * 1e6), cfg["log_keep"])
        self.status_path = log_dir / "status.json"
        self._last_status = 0.0
        self._status_lock = threading.Lock()  # main loop and liveness thread both write status.json
        self._src = None
        self._last_src = None
        self._run_t0: Optional[float] = None  # monotonic start of the current streaming run (None: not streaming)
        self._last_window_mono: Optional[float] = None
        self._stalled = False
        self._stall_restart = False  # set by the liveness timer when it ended a stalled run

    # ------------------------------------------------------------------ helpers
    def _record(self, event: str, **kw) -> None:
        self.logger.write("service", {"t_wall": time.time(), "event": event, **kw})

    def _window_age(self, now: Optional[float] = None) -> Optional[float]:
        """Seconds since the last completed window of the current run (since run start if none yet)."""
        t0 = self._run_t0
        if t0 is None:
            return None
        last = self._last_window_mono
        ref = last if last is not None and last >= t0 else t0
        return max(0.0, (time.monotonic() if now is None else now) - ref)

    def status(self) -> Dict[str, Any]:
        s = self.st
        age = self._window_age()
        return {"service": "tiny-aero", "pid": os.getpid(), "started": s.started_wall,
                "uptime_s": round(time.monotonic() - s.started_mono, 1), "runs": s.runs, "restarts": s.restarts,
                "windows": s.windows, "state": s.state, "predicted": s.predicted,
                "p_anomaly": json_safe(s.p_anomaly), "health_index": json_safe(s.health_index),
                "backend": s.backend, "model_version": s.model_version, "source": s.source,
                "last_error": s.last_error, "last_error_wall": s.last_error_wall,
                "last_window_age_s": json_safe(None if age is None else round(age, 2)), "stalled": self._stalled,
                "sensor_stats": self._sensor_stats(),
                "log": str(self.logger.path), "log_rotations": self.logger.rotations,
                "log_dropped_records": self.logger.dropped, "log_last_error": self.logger.last_error,
                "mavlink": None if self.publisher is None else {
                    "sent": getattr(self.publisher, "sent", None), "errors": getattr(self.publisher, "errors", None),
                    "last_error": getattr(self.publisher, "last_error", None)},
                "updated": time.time()}

    def _sensor_stats(self):
        """Counters of the current (or last) sensor: read errors, late reads, dropped slots, queue overflow."""
        from .runtime import sensor_stats_of

        src = self._src if self._src is not None else self._last_src
        if src is None:
            return None
        try:
            return sensor_stats_of(src)
        except Exception:  # noqa: BLE001 - status must never fail
            return None

    def _identity(self, model=None, source=None) -> None:
        from .runtime import identity_record

        manifest = None
        if model is None:
            try:
                from .contracts import ModelManifest

                manifest = ModelManifest.load(Path(self.cfg["model_dir"]) / "manifest.json")
            except Exception:  # noqa: BLE001 - identity is informative only
                manifest = None
        try:
            self.logger.write("identity", identity_record(model, source=source, manifest=manifest))
        except Exception:  # noqa: BLE001
            pass

    def _maybe_status(self, force: bool = False) -> None:
        with self._status_lock:
            now = time.monotonic()
            if force or now - self._last_status >= self.cfg["status_every_s"]:
                self._last_status = now
                try:
                    write_status(self.status_path, self.status())
                except (OSError, ValueError):
                    pass

    def check_liveness(self, now: Optional[float] = None) -> None:
        """One liveness tick (called every status_every_s by the liveness thread; public for tests).

        Keeps status.json fresh when no window completes (gaps resetting the windower, a hung sensor thread),
        turns the state into STALLED after stall_after_s and, if configured, ends the stalled run after
        stall_restart_s so the normal restart/back-off path reopens the sensor."""
        age = self._window_age(now)
        if age is not None and self._src is not None:
            if age >= self.cfg["stall_after_s"]:
                detail = f"no window for {age:.1f}s"
                if not self._stalled:
                    self._stalled = True
                    self._record("stalled", run=self.st.runs, last_window_age_s=round(age, 2))
                    self.log(f"[tiny-aero] service: STALLED ({detail})", file=sys.stderr)
                self._svc_state("STALLED", detail)  # repeated: keeps MAVLink heartbeats going
                sr = self.cfg["stall_restart_s"]
                if sr and age >= sr and not self._stall_restart:
                    self._stall_restart = True
                    self._record("stall_restart", run=self.st.runs, last_window_age_s=round(age, 2))
                    _stop_source(self._src)
        self._maybe_status(force=True)

    def _liveness(self) -> None:
        every = self.cfg["status_every_s"]
        while not self.stop_event.wait(every):
            try:
                self.check_liveness()
            except Exception:  # noqa: BLE001 - the timer must never die
                pass

    def _on_window(self, monitor):
        def cb(r, fsm_state):
            st = getattr(fsm_state, "value", str(fsm_state))
            self._last_window_mono = time.monotonic()
            if self._stalled:
                self._stalled = False
                self._record("recovered", run=self.st.runs)
            self.st.windows += 1
            self.st.state = st
            self.st.predicted = r.predicted
            if r.predicted == "idle":
                # rule-based idle gate (machine at rest): the classifier is not asked, so its raw probabilities
                # must not leak out as an "anomaly probability" (LIMITATIONS: still board looks like vibration)
                r = dataclasses.replace(r, probs={**(r.probs or {}), "normal": 1.0})
            pn = (r.probs or {}).get("normal")
            self.st.p_anomaly = None if pn is None else 1.0 - pn
            snap = None
            if self.publisher is not None or self.st.windows % 12 == 0:
                snap = monitor.snapshot()
                self.st.health_index = snap.get("health_index")
            if self.publisher is not None:
                try:
                    self.publisher.on_window(r, st, snap)
                except Exception:  # telemetry must never stop monitoring
                    pass
            self._maybe_status()
            if self.stop_event.is_set():
                raise _Stop()
        return cb

    # ------------------------------------------------------------------ main loop
    def _svc_state(self, state: str, detail: str = "") -> None:
        self.st.state = state
        if self.publisher is not None:
            try:
                self.publisher.on_service_state(state, detail)
            except Exception:
                pass

    def _backoff_wait(self, delay: float) -> None:
        """Sleep in status_every_s slices so status.json and MAVLink heartbeats stay fresh during an outage."""
        end = time.monotonic() + delay
        while not self.stop_event.is_set():
            left = end - time.monotonic()
            if left <= 0:
                break
            self._sleep(min(left, self.cfg["status_every_s"]))
            self._svc_state("RESTARTING", self.st.last_error or "")
            self._maybe_status(force=True)

    def _watch_stop(self) -> None:
        """Stop the current source as soon as shutdown is requested, even if no window ever completes
        (stalled sensor thread, windower resetting on gaps): run_stream then ends promptly."""
        self.stop_event.wait()
        _stop_source(self._src)

    def _open_model(self, cfg):
        """Open the model with status written first (a cold TIDL probe can take minutes: the supervisor must
        see OPENING_MODEL, not a frozen last state). The liveness thread keeps status.json fresh meanwhile."""
        self._svc_state("OPENING_MODEL")
        self._record("model_open", run=self.st.runs)
        self._maybe_status(force=True)
        model = _ModelGuard(self.open_model(cfg))
        self._record("model_opened", backend=model.info.active, model_version=model.manifest.model_version)
        return model

    def run(self) -> int:
        from .monitor import Monitor
        from .runtime import run_stream

        cfg = self.cfg
        backoff = list(cfg["restart_backoff_s"])
        self._src = None
        # first record of the log: who/what is running (backend and source follow per run, see below)
        self._identity()
        threading.Thread(target=self._watch_stop, name="stop-watcher", daemon=True).start()
        threading.Thread(target=self._liveness, name="liveness", daemon=True).start()
        model = None  # opened once, kept across sensor restarts, reopened only after a model error
        stop_flag = _EventFlag(self.stop_event)
        self._record("start", config={**{k: v for k, v in cfg.items() if k != "mavlink"}, "mavlink": cfg["mavlink"]})
        consecutive = 0
        try:
            while not self.stop_event.is_set():
                self.st.runs += 1
                t_run = time.monotonic()
                src = None
                try:
                    if model is None:
                        model = self._open_model(cfg)
                    model.failed = False
                    self.st.backend = model.info.active
                    self.st.model_version = model.manifest.model_version
                    monitor = Monitor(model, stride=cfg["stride"], device_baseline=cfg["baseline"])
                    src = self.open_source(cfg)
                    self._src = src
                    if self.stop_event.is_set():  # shutdown raced with opening
                        break
                    self.st.source = getattr(getattr(src, "provider", src), "source_id", None)
                    self._last_src = src
                    self._identity(model, source=self.st.source)
                    self.st.state, self.st.predicted, self.st.p_anomaly, self.st.health_index = (
                        "INITIALIZING", None, None, None)
                    self._record("run_start", run=self.st.runs, backend=self.st.backend,
                                 model_version=self.st.model_version, source=self.st.source)
                    self._stalled = self._stall_restart = False
                    self._last_window_mono = None
                    self._run_t0 = time.monotonic()
                    self._maybe_status(force=True)
                    run_stream(src, model, self.logger, stride=cfg["stride"], monitor=monitor, stop=stop_flag,
                               on_result=self._on_window(monitor))
                    if self.stop_event.is_set():
                        break
                    if self._stall_restart:
                        raise RuntimeError(f"sensor stalled: no window for >= {cfg['stall_restart_s']}s")
                    raise RuntimeError("sensor stream ended")
                except _Stop:
                    break
                except Exception as exc:  # noqa: BLE001 - supervise everything, log precisely
                    if self.stop_event.is_set():  # errors caused by shutdown are not outages
                        break
                    msg = f"{type(exc).__name__}: {exc}"
                    self.st.last_error, self.st.last_error_wall = msg, time.time()
                    self.st.predicted = self.st.p_anomaly = self.st.health_index = None  # nothing current to report
                    healthy_for = time.monotonic() - t_run
                    consecutive = 0 if healthy_for > 60 else consecutive + 1  # long healthy run resets back-off
                    delay = backoff[min(max(consecutive, 1), len(backoff)) - 1]
                    self._run_t0 = None
                    self._stalled = False
                    model_failed = model is not None and model.failed
                    if model_failed:  # explicit release before reopening (TIDL shared memory, CQ-06)
                        model = None
                        gc.collect()
                    self._svc_state("RESTARTING", msg)
                    self._record("run_error", run=self.st.runs, error=msg, retry_in_s=delay,
                                 model_reopen=model is None)
                    self.log(f"[tiny-aero] service: {msg}; retry in {delay}s", file=sys.stderr)
                    self._maybe_status(force=True)
                    if cfg["max_restarts"] and self.st.restarts >= cfg["max_restarts"]:
                        self._record("give_up", restarts=self.st.restarts)
                        return 1
                    self.st.restarts += 1
                    self._backoff_wait(delay)
                finally:
                    self._run_t0 = None
                    self._src = None
                    if src is not None:
                        _stop_source(src, close=True)
            return 0
        finally:
            self._run_t0 = None
            model = None
            gc.collect()
            self._svc_state("STOPPED")
            self._record("stop", runs=self.st.runs, restarts=self.st.restarts, windows=self.st.windows)
            self._maybe_status(force=True)
            if self.publisher is not None:
                try:
                    self.publisher.close()
                except Exception:
                    pass
            self.logger.close()
            self.stop_event.set()  # releases the stop-watcher thread


def _stop_source(src, close: bool = False) -> None:
    """Stop (and optionally close) a source and the provider behind it. Never raises."""
    if src is None:
        return
    for obj in (src, getattr(src, "provider", None)):
        for name in (("stop", "close") if close else ("stop",)):
            fn = getattr(obj, name, None)
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass


class _ModelGuard:
    """Transparent wrapper that remembers whether a call into the model raised (``failed``).

    The service keeps one model across sensor restarts; only an error raised BY the model (inference,
    explanation) makes it release and reopen it."""

    def __init__(self, inner):
        self._inner = inner
        self.failed = False

    def __getattr__(self, name):
        v = getattr(self._inner, name)
        if callable(v) and not isinstance(v, type):
            def call(*a, **kw):
                try:
                    return v(*a, **kw)
                except Exception:
                    self.failed = True
                    raise
            return call
        return v


class _EventFlag:
    """run_stream checks ``if stop:`` per sample; adapt a threading.Event to that protocol."""

    def __init__(self, ev: threading.Event):
        self.ev = ev

    def __bool__(self) -> bool:
        return self.ev.is_set()


class _Stop(Exception):
    """Raised from the per-window callback to leave run_stream promptly on shutdown."""

    clean_stop = True  # run_stream: a requested shutdown, not an error
