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
from .events import EventConfig, EventStateMachine, JsonlLogger, WindowResult
from .inference import OnnxModel
from .preprocessing import StreamWindower, ValidatorConfig, is_idle, to_input_tensor, validate_window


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
               max_windows: Optional[int] = None, measure_e2e: bool = True) -> RuntimeStats:
    m = model.manifest
    nominal = 1.0 / m.sample_rate_hz
    win = StreamWindower(window=m.window, stride=stride, max_dt=5 * nominal)
    vcfg = ValidatorConfig(sample_rate_hz=m.sample_rate_hz)
    ecfg = event_cfg or EventConfig(latency_budget_ms=1000.0 * stride / m.sample_rate_hz, normal_class=m.normal_class)
    fsm = EventStateMachine(ecfg)
    stats = RuntimeStats()
    for s in samples:
        if stop is not None and stop:
            break
        stats.samples += 1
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
        xin = to_input_tensor(np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), model.mean, model.std,
                              m.accel_dc_removal)
        probs, dt_ns = model.predict_window(xin)
        k = int(np.argmax(probs))
        conf = float(probs[k])
        label = m.classes[k] if conf >= m.unknown_threshold else "unknown"
        if rep.ok and is_idle(x, m.idle_gate):  # rule-based gate, reported as such (never model accuracy)
            label = "idle"
        infer_ms = dt_ns / 1e6
        e2e_ms = (time.monotonic() - s.t_mono) * 1000.0
        r = WindowResult(t_mono=float(t[-1]), source=s.source, predicted=label, confidence=conf,
                         probs={c: round(float(p), 4) for c, p in zip(m.classes, probs)}, valid=rep.ok,
                         issues=rep.issues, latency_ms=infer_ms, backend=model.info.active,
                         model_version=m.model_version)
        stats.windows += 1
        stats.invalid_windows += 0 if rep.ok else 1
        stats.infer_ms.append(infer_ms)
        if measure_e2e:  # only meaningful when t_mono is the live monotonic clock
            stats.e2e_ms.append(e2e_ms)
        logger.write("window", r)
        ev = fsm.update(r)
        if ev is not None:
            logger.write("event", ev)
        if on_result is not None:
            on_result(r, fsm.state)
        if max_windows is not None and stats.windows >= max_windows:
            break
    overflow = getattr(samples, "overflow", 0)
    logger.write("summary", {**stats.summary(), "dropped_out_of_order": win.dropped, "queue_overflow": overflow, "window_resets": win.resets,
                             "backend": model.info.active, "model_version": m.model_version})
    return stats
