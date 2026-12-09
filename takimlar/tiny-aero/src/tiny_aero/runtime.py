"""Streaming runtime: SensorProvider -> windows -> validator -> model -> event state machine -> JSONL."""

from __future__ import annotations

import resource
import signal
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, Iterable, Optional

import numpy as np

from .contracts import SensorSample
from .events import EventConfig, EventStateMachine, JsonlLogger, WindowResult
from .inference import OnnxModel
from .preprocessing import StreamWindower, ValidatorConfig, to_input_tensor, validate_window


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
        xin = to_input_tensor(np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), model.mean, model.std,
                              m.accel_dc_removal)
        probs, dt_ns = model.predict_window(xin)
        k = int(np.argmax(probs))
        conf = float(probs[k])
        label = m.classes[k] if conf >= m.unknown_threshold else "unknown"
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
    logger.write("summary", {**stats.summary(), "dropped_out_of_order": win.dropped, "window_resets": win.resets,
                             "backend": model.info.active, "model_version": m.model_version})
    return stats
