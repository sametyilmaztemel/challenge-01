"""Event state machine with hysteresis/debounce on top of per-window model outputs.

States: INITIALIZING, NORMAL, SUSPECTED_ANOMALY, ANOMALY, SENSOR_INVALID, UNKNOWN, DEGRADED.

* SENSOR_INVALID comes from the rule-based validator and overrides the model (the model output is
  not trusted on invalid data).
* A window whose max probability is below ``unknown_threshold`` yields UNKNOWN instead of a forced
  class.
* An anomaly must be seen in ``enter_count`` consecutive windows to move SUSPECTED -> ANOMALY, and
  ``exit_count`` consecutive normal windows are required to return to NORMAL (hysteresis), so one
  bad window cannot latch a permanent alarm and one good window cannot clear a real one.
* DEGRADED: inference is slower than the window update period (real-time budget exceeded). It is a
  flag on top of the class logic: it never masks or clears SUSPECTED_ANOMALY / ANOMALY.
* UNKNOWN windows while an anomaly is suspected or latched are a "hold": no state change and no
  counter reset, so low-confidence windows cannot clear an alarm.
"""

from __future__ import annotations

import json
import math
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import IO, Deque, Dict, List, Optional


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
    severity: Optional[Dict[str, object]] = None  # damage-severity estimate (only meaningful for abnormal_vibration)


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
    # ADR-0016: chosen on TRAIN+VAL flights only (pre-registered grid and rule): 6 consecutive anomaly windows
    # (~0.51 s at stride 32 / 375 Hz) to raise ANOMALY; it was 2 before (8 false alarm episodes in 117 s of
    # healthy test flight, ADR-0015). Exit after 3 normal windows.
    enter_count: int = 6
    exit_count: int = 3
    # ADR-0017: optional k-of-n voting instead of consecutive windows (vote_window = 0 -> consecutive rule).
    # Anomaly-class windows vote 1, normal/idle vote 0, "unknown" does not vote; ANOMALY when >= vote_k of the
    # last vote_window votes are 1. Exit is unchanged (exit_count consecutive normal windows).
    vote_window: int = 0
    vote_k: int = 0
    invalid_count: int = 2
    latency_budget_ms: float = 85.3  # = stride / sample_rate (32 / 375 Hz); runtime sets it explicitly
    normal_class: str = "normal"


@dataclass
class EventStateMachine:
    cfg: EventConfig = field(default_factory=EventConfig)
    state: State = State.INITIALIZING
    _anom_run: int = 0
    _norm_run: int = 0
    _invalid_run: int = 0
    _last_label: Optional[str] = None
    _votes: Optional[Deque[int]] = None
    events: Deque[Event] = field(default_factory=lambda: deque(maxlen=1000))  # bounded; full log is JSONL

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
            if self._votes is not None:
                self._votes.clear()
            if self._invalid_run >= c.invalid_count:
                return State.SENSOR_INVALID, "validator:" + ",".join(r.issues)
            return self.state, ""
        self._invalid_run = 0
        new, reason = self._class_logic(r)
        degraded = r.latency_ms > c.latency_budget_ms
        if degraded and new in (State.NORMAL, State.UNKNOWN, State.INITIALIZING, State.DEGRADED):
            return State.DEGRADED, f"latency {r.latency_ms:.1f} ms > budget {c.latency_budget_ms:.1f} ms"
        return new, reason

    def _class_logic(self, r: WindowResult):
        c = self.cfg
        alarm = self.state in (State.ANOMALY, State.SUSPECTED_ANOMALY)
        if r.predicted == "unknown":
            if alarm:  # hold: low confidence never clears an alarm
                return self.state, ""
            self._anom_run = self._norm_run = 0
            return State.UNKNOWN, f"low confidence {r.confidence:.2f}"
        voting = c.vote_window > 0
        if voting and (self._votes is None or self._votes.maxlen != c.vote_window):
            self._votes = deque(maxlen=c.vote_window)
        if r.predicted in (c.normal_class, "idle"):  # idle = machine at rest (rule-based gate)
            self._norm_run += 1
            self._anom_run = 0
            if voting:
                self._votes.append(0)
            if self.state == State.ANOMALY and self._norm_run < c.exit_count:
                return self.state, ""
            return State.NORMAL, "normal windows"
        # anomaly class
        self._anom_run += 1
        self._norm_run = 0
        self._last_label = r.predicted
        if voting:
            self._votes.append(1)
            if sum(self._votes) >= c.vote_k or self.state == State.ANOMALY:
                return State.ANOMALY, f"{r.predicted} {sum(self._votes)}/{len(self._votes)} of last {c.vote_window}"
            return State.SUSPECTED_ANOMALY, f"{r.predicted} {sum(self._votes)}/{len(self._votes)}"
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
        self.stream.write(json.dumps(_finite(rec), ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
        self.stream.flush()


def _finite(o):
    """Replace NaN/inf with None so every JSONL line is strict JSON."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    return o
