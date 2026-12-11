"""Streaming runtime: SensorProvider -> windows -> validator -> model -> event state machine -> JSONL."""

from __future__ import annotations

import queue
import resource
import signal
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, Iterable, Optional

import numpy as np

from .contracts import VALID_ALL, SensorSample
from .events import EventConfig, JsonlLogger, WindowResult
from .inference import OnnxModel
from .preprocessing import StreamWindower, ValidatorConfig, validate_window


def peak_rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024.0 * 1024.0) if sys.platform == "darwin" else r / 1024.0


@dataclass
class RuntimeStats:
    samples: int = 0
    windows: int = 0
    invalid_windows: int = 0
    # bounded history so long live runs keep constant memory
    infer_ms: Deque[float] = field(default_factory=lambda: deque(maxlen=10000))
    e2e_ms: Deque[float] = field(default_factory=lambda: deque(maxlen=10000))  # newest sample -> decision
    started: float = field(default_factory=time.monotonic)

    def summary(self) -> Dict[str, float]:
        out = {"samples": float(self.samples), "windows": float(self.windows),
               "invalid_windows": float(self.invalid_windows), "peak_rss_mb": peak_rss_mb(),
               "elapsed_s": time.monotonic() - self.started}
        for name, arr in (("infer", self.infer_ms), ("e2e", self.e2e_ms)):
            if arr:
                a = np.asarray(arr)
                out[f"{name}_mean_ms"] = float(a.mean())
                out[f"{name}_p95_ms"] = float(np.percentile(a, 95))
                out[f"{name}_p99_ms"] = float(np.percentile(a, 99))
        return out


class StopFlag:
    """SIGINT/SIGTERM -> graceful stop."""

    def __init__(self):
        self.event = threading.Event()

    def install(self) -> "StopFlag":
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, lambda *_: self.event.set())
            except ValueError:  # not in main thread
                pass
        return self

    def __bool__(self) -> bool:
        return self.event.is_set()


class ThreadedSource:
    """Read a SensorProvider in a dedicated thread into a bounded queue.

    Keeps sampling on schedule while the main thread runs validation/inference/logging; if the
    consumer falls behind for longer than the queue covers, the oldest-pending samples are dropped
    and counted (overflow) instead of stalling the sensor loop.
    """

    _END = object()

    def __init__(self, provider, maxsize: int = 4096):
        self.provider = provider
        self.q: "queue.Queue[object]" = queue.Queue(maxsize=maxsize)
        self.overflow = 0
        self.error: Optional[BaseException] = None
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, name="sensor-reader", daemon=True)

    def _run(self) -> None:
        try:
            for s in self.provider:
                if self._stop.is_set():
                    break
                try:
                    self.q.put_nowait(s)
                except queue.Full:
                    self.overflow += 1
        except BaseException as exc:  # surfaced to the consumer
            self.error = exc
        finally:
            try:
                self.q.put(self._END, timeout=1.0)
            except queue.Full:
                pass

    def __iter__(self):
        self._t.start()
        try:
            while True:
                try:
                    item = self.q.get(timeout=0.5)
                except queue.Empty:
                    if not self._t.is_alive():
                        break
                    continue
                if item is self._END:
                    break
                yield item
        finally:
            self.stop()
        if self.error is not None:
            raise self.error

    def stop(self) -> None:
        self._stop.set()
        stop = getattr(self.provider, "stop", None)
        if callable(stop):
            stop()
        if self._t.is_alive() and threading.current_thread() is not self._t:
            self._t.join(timeout=2.0)


def run_stream(samples: Iterable[SensorSample], model: OnnxModel, logger: JsonlLogger,
               stride: int = 32, event_cfg: Optional[EventConfig] = None,
               stop: Optional[StopFlag] = None, on_result: Optional[Callable[[WindowResult, object], None]] = None,
               max_windows: Optional[int] = None, measure_e2e: bool = True,
               monitor=None, snapshot_every_s: float = 1.0, spectrum_every_s: float = 0.25,
               device_baseline=None) -> RuntimeStats:
    from .monitor import Monitor  # local import: monitor imports runtime helpers indirectly

    m = model.manifest
    nominal = 1.0 / m.sample_rate_hz
    win = StreamWindower(window=m.window, stride=stride, max_dt=5 * nominal)
    vcfg = ValidatorConfig(sample_rate_hz=m.sample_rate_hz)
    mon = monitor or Monitor(model, stride=stride, event_cfg=event_cfg, device_baseline=device_baseline)
    stats = RuntimeStats()
    t_snap = None
    t_spec = None
    from .spectrum import window_spectrum
    stim_state = None  # ADR-0013: log every stimulus on/off transition seen in the sample stream
    for s in samples:
        if stop is not None and stop:
            break
        stats.samples += 1
        mode = s.meta.get("stimulus_mode") if s.meta else None
        if mode is not None and mode != stim_state:  # log commands, not every square-wave toggle
            stim_state = mode
            kind = "inject" if "+inject" in s.source else "selftest"
            logger.write("stimulus", {"t_mono": s.t_mono, "mode": mode, "active": mode != "off", "stimulus_kind": kind,
                                      "source": s.source})
        out = win.push(s)
        if out is None:
            continue
        t, x = out
        rep = validate_window(t, x, vcfg)
        if win.last_valid_min == 0:  # driver flagged a sample as unusable (e.g. bus fault)
            rep.issues.append("sensor_flag_invalid")
            rep.ok = False
        elif win.last_valid_min < VALID_ALL:
            rep.issues.append("sensor_flag_partial")
        r, records = mon.process(float(t[-1]), x, rep, s.source)
        e2e_ms = (time.monotonic() - s.t_mono) * 1000.0
        stats.windows += 1
        stats.invalid_windows += 0 if rep.ok else 1
        stats.infer_ms.append(r.latency_ms)
        if measure_e2e:  # only meaningful when t_mono is the live monotonic clock
            stats.e2e_ms.append(e2e_ms)
        logger.write("window", r)
        for kind, payload in records:
            logger.write(kind, payload)
        if spectrum_every_s > 0 and (t_spec is None or r.t_mono - t_spec >= spectrum_every_s):
            t_spec = r.t_mono
            logger.write("spectrum", {"t_mono": r.t_mono, **window_spectrum(x, m.sample_rate_hz)})
        if t_snap is None or r.t_mono - t_snap >= snapshot_every_s:
            t_snap = r.t_mono
            logger.write("health", {"t_mono": r.t_mono, **mon.snapshot()})
        if on_result is not None:
            on_result(r, mon.fsm.state)
        if max_windows is not None and stats.windows >= max_windows:
            break
    overflow = getattr(samples, "overflow", 0)
    logger.write("summary", {**stats.summary(), "dropped_out_of_order": win.dropped, "queue_overflow": overflow,
                             "window_resets": win.resets, "backend": model.info.active,
                             "model_version": m.model_version, "explanations": mon.n_explanations,
                             **{k: v for k, v in mon.snapshot().items() if k in ("health_index", "sensor_health",
                                                                                   "novel_episodes")}})
    return stats
