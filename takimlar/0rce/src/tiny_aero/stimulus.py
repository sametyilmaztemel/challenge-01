"""Controlled stimuli for a board nobody can touch (remote-access demo, ADR-0013).

Two kinds, always labelled differently in the log and on the dashboard:

* ``selftest`` - the ICM-20948's own self-test actuation (datasheet DS-000189 §4.13; enable bits in
  USER BANK 2 GYRO_CONFIG_2 0x02 bits 5:3 and ACCEL_CONFIG_2 0x15 bits 4:2). The sensor electronics
  deflect the real sensing element, so the signal travels the real sensor path (MEMS -> ADC -> DLPF -> SPI).
  It is NOT motion of the board and NOT a mechanical fault. The response magnitude is not given in the
  datasheet text (the tables are referenced but empty in rev 1.3), so it must be measured on the board
  (``python -m tiny_aero selftest``).
* ``inject`` - a synthetic signal ADDED in software to the real live samples after they were read.
  Purely a software fault-injection test of the pipeline; never presented as a physical event.

Both are switched with a small control file so the command is visible in the uncut video:
``scripts/stimulus.sh on|off|square <hz>|pulse <ms>``. Each change is logged as a ``stimulus`` record.
"""

from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from .contracts import SensorSample
from .sensors.base import SensorProvider

DEFAULT_CONTROL = "/tmp/tiny-aero-uyarim"
MAX_SQUARE_HZ = 20.0  # keep toggling well below the accel DLPF (23.9 Hz) and the SPI budget
MAX_ON_S = 120.0  # safety: a stimulus left on is switched off automatically

STIMULUS_KINDS = ("selftest", "selftest-accel", "selftest-gyro", "inject-vibration", "inject-impact")


@dataclass(frozen=True)
class StimulusSpec:
    mode: str = "off"  # off | on | square | pulse
    hz: float = 0.0  # square: toggle frequency
    ms: float = 0.0  # pulse: duration

    def label(self) -> str:
        if self.mode == "square":
            return f"square:{self.hz:g}Hz"
        if self.mode == "pulse":
            return f"pulse:{self.ms:g}ms"
        return self.mode


def parse_spec(text: str) -> StimulusSpec:
    """'off' | 'on' | 'square 8' | 'square:8' | 'pulse 50'. Invalid text -> ValueError.

    Anything after '#' is ignored: scripts/stimulus.sh appends '# <nonce>' so that repeating the same
    command (a second pulse, 'on' after the auto-off) is still seen as a new command."""
    parts = text.split("#", 1)[0].replace(":", " ").split()
    if not parts:
        return StimulusSpec()
    mode = parts[0].lower()
    if mode in ("off", "on") and len(parts) == 1:
        return StimulusSpec(mode)
    if mode == "square" and len(parts) == 2:
        hz = float(parts[1])
        if not 0.1 <= hz <= MAX_SQUARE_HZ:
            raise ValueError(f"square frequency must be in [0.1, {MAX_SQUARE_HZ}] Hz")
        return StimulusSpec("square", hz=hz)
    if mode == "pulse" and len(parts) == 2:
        ms = float(parts[1])
        if not 5.0 <= ms <= 2000.0:
            raise ValueError("pulse length must be in [5, 2000] ms")
        return StimulusSpec("pulse", ms=ms)
    raise ValueError(f"unknown stimulus command: {text!r}")


class StimulusControl:
    """Polls a control file and answers ``active(t)`` for the sampling loop.

    ``t`` is the provider's monotonic clock. Invalid file content is ignored (the previous command
    stays) and reported once in ``last_error``. Everything is O(1) per sample; the file is read at
    most every ``poll_s``.
    """

    def __init__(self, path: str = DEFAULT_CONTROL, poll_s: float = 0.1, max_on_s: float = MAX_ON_S,
                 reader: Optional[Callable[[str], Optional[str]]] = None) -> None:
        self.path = str(path)
        self.poll_s = float(poll_s)
        self.max_on_s = float(max_on_s)
        self._reader = reader or _read_text
        self.spec = StimulusSpec()
        self.since = 0.0
        self._last_poll: Optional[float] = None
        self._last_text: Optional[str] = None
        self.last_error: Optional[str] = None
        self.changes: List[Tuple[float, StimulusSpec]] = []

    def reset_file(self) -> None:
        """Start every run with the stimulus off (a stale 'on' from a previous run must not leak in).

        The file is recreated world-writable: the monitor runs as root (TIDL), the operator switches the
        stimulus from a second, possibly non-root terminal. Root may unlink in sticky /tmp, so a stale file
        owned by another user is removed first. Failure raises: a stale command must never survive."""
        p = Path(self.path)
        try:
            p.unlink()
        except FileNotFoundError:
            pass
        # O_EXCL never follows a planted symlink; the mode is set on the open descriptor (fchmod), not on the
        # path, so a symlink swapped in after creation cannot redirect the chmod to another file.
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o666)
        try:
            os.fchmod(fd, 0o666)  # umask-independent
            os.write(fd, b"off\n")
        finally:
            os.close(fd)
        self._last_text = None

    def _poll(self, t: float) -> None:
        if self._last_poll is not None and t - self._last_poll < self.poll_s:
            return
        self._last_poll = t
        text = self._reader(self.path)
        if text is None or text == self._last_text:
            return
        self._last_text = text
        try:
            spec = parse_spec(text)
        except ValueError as exc:
            self.last_error = str(exc)
            return
        self.last_error = None
        self.spec, self.since = spec, t
        self.changes.append((t, spec))

    def active(self, t: float) -> bool:
        self._poll(t)
        s = self.spec
        dt = t - self.since
        if s.mode == "off":
            return False
        if dt > self.max_on_s:
            self._revert_off(t)
            return False
        if s.mode == "on":
            return True
        if s.mode == "square":
            return math.floor(dt * 2.0 * s.hz) % 2 == 0  # starts ON, toggles every half period
        if s.mode == "pulse":
            if dt * 1000.0 < s.ms:
                return True
            self._revert_off(t)  # a finished pulse is OFF again (log/banner must not keep saying "on")
            return False
        return False

    def _revert_off(self, t: float) -> None:
        self.spec, self.since = StimulusSpec(), t
        self.changes.append((t, self.spec))


def _read_text(path: str) -> Optional[str]:
    try:
        with open(path) as f:
            return f.read(256).strip()
    except OSError:
        return None


# ---------------------------------------------------------------------------------------------- injection
class InjectingProvider(SensorProvider):
    """Wraps a live provider and ADDS a synthetic disturbance while the control says active.

    Source id becomes ``<inner>+inject`` and every sample carries ``meta['stimulus']`` (0/1) and
    ``meta['injected']=True`` while active, so nothing downstream can mistake it for a physical event.
    """

    def __init__(self, inner: SensorProvider, control: StimulusControl, kind: str = "inject-vibration",
                 vib_hz: float = 104.0, vib_amp: float = 3.0, gyro_amp: float = 0.15,
                 impact_amp: float = 40.0, impact_ms: float = 30.0, seed: int = 0) -> None:
        if kind not in ("inject-vibration", "inject-impact"):
            raise ValueError("kind must be inject-vibration or inject-impact")
        super().__init__(f"{inner.source_id}+inject", inner.nominal_rate_hz, is_live=inner.is_live,
                         clock=getattr(inner, "_clock", None))
        self.inner, self.control, self.kind = inner, control, kind
        self.vib_hz, self.vib_amp, self.gyro_amp = vib_hz, vib_amp, gyro_amp
        self.impact_amp, self.impact_ms = impact_amp, impact_ms
        self._rng = random.Random(seed)
        self._phase = self._rng.random() * 2 * math.pi
        self._was_active = False
        self._t_on = 0.0

    @property
    def sensor_stats(self):
        """The real sensor's counters (drops, read errors); ``stats`` counts wrapper output."""
        return self.inner.stats

    def _open(self) -> None:
        self.inner.open()

    def _close(self) -> None:
        self.inner.close()

    def stop(self) -> None:
        super().stop()
        self.inner.stop()

    def _next_sample(self) -> Optional[SensorSample]:
        s = self.inner.read()
        if s is None:
            return None
        on = self.control.active(s.t_mono)
        if on and not self._was_active:
            self._t_on = s.t_mono
        self._was_active = on
        meta = dict(s.meta or {})
        meta["stimulus"] = 1 if on else 0
        meta["stimulus_mode"] = self.control.spec.label()
        d = [0.0] * 6
        if on:
            meta["injected"] = True
            dt = s.t_mono - self._t_on
            if self.kind == "inject-vibration":
                w = 2 * math.pi * self.vib_hz * dt + self._phase
                d = [self.vib_amp * math.sin(w), self.vib_amp * math.cos(w), 0.3 * self.vib_amp * math.sin(2 * w),
                     self.gyro_amp * math.sin(w), self.gyro_amp * math.cos(w), 0.0]
            else:  # half-sine shock at the start of each activation
                T = self.impact_ms / 1000.0
                if dt < T:
                    a = self.impact_amp * math.sin(math.pi * dt / T)
                    d = [0.3 * a, 0.2 * a, a, 0.0, 0.0, 0.0]
        return replace(s, source=self.source_id, seq=self._take_seq(),
                       ax=s.ax + d[0], ay=s.ay + d[1], az=s.az + d[2],
                       gx=s.gx + d[3], gy=s.gy + d[4], gz=s.gz + d[5], meta=meta)


def control_file_writable(path: str) -> bool:
    d = os.path.dirname(os.path.abspath(path)) or "."
    return os.access(d, os.W_OK)
