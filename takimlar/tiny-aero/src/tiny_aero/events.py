"""Event state machine with hysteresis/debounce on top of per-window model outputs.

States: INITIALIZING, NORMAL, SUSPECTED_ANOMALY, ANOMALY, SENSOR_INVALID, UNKNOWN, DEGRADED.

* SENSOR_INVALID comes from the rule-based validator and overrides the model (the model output is
  not trusted on invalid data).
* A window whose max probability is below ``unknown_threshold`` yields UNKNOWN instead of a forced
  class.
* An anomaly must be seen in ``enter_count`` consecutive windows to move SUSPECTED -> ANOMALY, and
  ``exit_count`` consecutive normal windows are required to return to NORMAL (hysteresis), so one
  bad window cannot latch a permanent alarm and one good window cannot clear a real one.
* DEGRADED: inference is slower than the window update period (real-time budget exceeded) or
  samples are being dropped.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import IO, Dict, List, Optional


class State(str, Enum):
    INITIALIZING = "INITIALIZING"
    NORMAL = "NORMAL"
    SUSPECTED_ANOMALY = "SUSPECTED_ANOMALY"
    ANOMALY = "ANOMALY"
    SENSOR_INVALID = "SENSOR_INVALID"
    UNKNOWN = "UNKNOWN"
    DEGRADED = "DEGRADED"


@dataclass
class WindowResult:
    t_mono: float
    source: str
    predicted: str  # class name, or "unknown"
    confidence: float
    probs: Dict[str, float]
    valid: bool
    issues: List[str]
    latency_ms: float
    backend: str
    model_version: str


@dataclass
class Event:
    t_mono: float
    t_wall: float
    state: str
    previous: str
    label: Optional[str]
    confidence: float
    reason: str


@dataclass
class EventConfig:
    enter_count: int = 2
    exit_count: int = 3
    invalid_count: int = 2
    latency_budget_ms: float = 320.0  # = stride / sample_rate (32 / 100 Hz)
    normal_class: str = "normal"


@dataclass
class EventStateMachine:
    cfg: EventConfig = field(default_factory=EventConfig)
    state: State = State.INITIALIZING
    _anom_run: int = 0
    _norm_run: int = 0
    _invalid_run: int = 0
    _last_label: Optional[str] = None
    events: List[Event] = field(default_factory=list)

    def update(self, r: WindowResult) -> Optional[Event]:
        prev = self.state
        new, reason = self._next(r)
        if new != prev:
            ev = Event(r.t_mono, time.time(), new.value, prev.value,
                       self._last_label if new in (State.ANOMALY, State.SUSPECTED_ANOMALY) else None,
                       r.confidence, reason)
            self.state = new
            self.events.append(ev)
            return ev
        return None

    def _next(self, r: WindowResult):
        c = self.cfg
        if not r.valid:
            self._invalid_run += 1
            self._anom_run = self._norm_run = 0
            if self._invalid_run >= c.invalid_count:
                return State.SENSOR_INVALID, "validator:" + ",".join(r.issues)
            return self.state, ""
        self._invalid_run = 0
        if r.latency_ms > c.latency_budget_ms:
            return State.DEGRADED, f"latency {r.latency_ms:.1f} ms > budget {c.latency_budget_ms:.1f} ms"
        if r.predicted == "unknown":
            self._anom_run = self._norm_run = 0
            return State.UNKNOWN, f"low confidence {r.confidence:.2f}"
        if r.predicted == c.normal_class:
            self._norm_run += 1
            self._anom_run = 0
            if self.state in (State.ANOMALY,) and self._norm_run < c.exit_count:
                return self.state, ""
            return State.NORMAL, "normal windows"
        # anomaly class
        self._anom_run += 1
        self._norm_run = 0
        self._last_label = r.predicted
        if self._anom_run >= c.enter_count or self.state == State.ANOMALY:
            return State.ANOMALY, f"{r.predicted} x{self._anom_run}"
        return State.SUSPECTED_ANOMALY, f"{r.predicted} x{self._anom_run}"


class JsonlLogger:
    """Structured JSON-lines logger (one object per line, bounded flush)."""

    def __init__(self, stream: Optional[IO[str]]):
        self.stream = stream

    def write(self, kind: str, obj) -> None:
        if self.stream is None:
            return
        rec = {"kind": kind, **(asdict(obj) if hasattr(obj, "__dataclass_fields__") else dict(obj))}
        self.stream.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
        self.stream.flush()
