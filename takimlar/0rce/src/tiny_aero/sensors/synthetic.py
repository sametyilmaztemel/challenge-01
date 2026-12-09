"""Deterministic SYNTHETIC 6-axis IMU stream for tests and demos.

Everything produced here is computer generated. It is not a measurement, it does not model
any real airframe, motor or fault, and it must never be reported as sensor or flight data.
``is_live`` is False, the source id is ``synthetic:<mode>`` and every sample carries
``meta["synthetic"] = True``.

The stream is a pure function of :class:`SyntheticConfig` (including ``seed``): noise
comes from ``random.Random(seed)`` of the standard library, so two providers with the same
config yield bit-identical samples.

Modes (``event_start_s`` / ``event_duration_s`` delimit the disturbed interval; a duration
of None means "until the end"):

rest        gravity on +z plus white noise
vibration   rest + sinusoid (``vib_freq_hz``, ``vib_amp`` m/s^2 on ``vib_axis``, plus
            ``vib_gyro_amp`` rad/s on the gyro axis of the same index)
impact      rest + one half-sine acceleration pulse (``impact_amp``, ``impact_duration_s``)
            at ``event_start_s``, repeated every ``impact_period_s`` if that is set
freeze      during the event all six channels repeat the last value exactly (stuck sensor)
saturation  during the event a large sinusoid drives ``vib_axis`` into the +-``accel_limit``
            rail; rail samples have VALID_ACCEL cleared
dropout     during the event no samples are emitted (counted in ``stats.dropped``); the
            timestamps of the following samples show the gap
bias        constant ``accel_bias`` / ``gyro_bias`` plus linear ``accel_drift_per_s`` /
            ``gyro_drift_per_s`` from ``event_start_s`` on

Accelerations are always clipped to +-``accel_limit`` and rates to +-``gyro_limit``.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

from ..contracts import DEG2RAD, G0, VALID_ACCEL, VALID_ALL, VALID_GYRO, SensorSample
from .base import Clock, SensorProvider, Sleeper

SYNTHETIC_MODES = ("rest", "vibration", "impact", "freeze", "saturation", "dropout", "bias")

Vec3 = Tuple[float, float, float]


@dataclass(frozen=True)
class SyntheticConfig:
    mode: str = "rest"
    rate_hz: float = 100.0  # CLI always passes the model rate explicitly
    seed: int = 0
    n_samples: Optional[int] = None  # sample slots to generate; None = endless
    t0: float = 0.0  # timestamp of slot 0 when not running in real time
    realtime: bool = False  # pace output at rate_hz and stamp on the monotonic clock
    accel_noise: float = 0.02  # m/s^2 RMS
    gyro_noise: float = 0.002  # rad/s RMS
    vib_freq_hz: float = 20.0
    vib_amp: float = 2.0  # m/s^2
    vib_gyro_amp: float = 0.05  # rad/s
    vib_axis: int = 2  # 0=x, 1=y, 2=z
    impact_amp: float = 40.0  # m/s^2
    impact_duration_s: float = 0.03
    impact_period_s: Optional[float] = None
    event_start_s: float = 0.5
    event_duration_s: Optional[float] = None
    accel_bias: Vec3 = (0.5, 0.0, 0.0)
    gyro_bias: Vec3 = (0.0, 0.02, 0.0)
    accel_drift_per_s: Vec3 = (0.1, 0.0, 0.0)
    gyro_drift_per_s: Vec3 = (0.0, 0.005, 0.0)
    accel_limit: float = 8.0 * G0  # +-8 g
    gyro_limit: float = 2000.0 * DEG2RAD  # +-2000 dps

    def __post_init__(self) -> None:
        if self.mode not in SYNTHETIC_MODES:
            raise ValueError(f"mode must be one of {SYNTHETIC_MODES}")
        if not self.rate_hz > 0:
            raise ValueError("rate_hz must be > 0")
        if self.n_samples is not None and self.n_samples < 0:
            raise ValueError("n_samples must be >= 0")
        if self.vib_axis not in (0, 1, 2):
            raise ValueError("vib_axis must be 0, 1 or 2")
        if self.accel_noise < 0 or self.gyro_noise < 0:
            raise ValueError("noise levels must be >= 0")
        if self.impact_duration_s <= 0 or self.accel_limit <= 0 or self.gyro_limit <= 0:
            raise ValueError("impact_duration_s and limits must be > 0")
        if self.event_duration_s is not None and self.event_duration_s < 0:
            raise ValueError("event_duration_s must be >= 0")


class SyntheticProvider(SensorProvider):
    """Seeded synthetic stream; see the module docstring. Not a live sensor."""

    def __init__(
        self,
        config: Optional[SyntheticConfig] = None,
        clock: Optional[Clock] = None,
        sleep: Optional[Sleeper] = None,
        **overrides: object,
    ) -> None:
        if config is None:
            config = SyntheticConfig(**overrides)  # type: ignore[arg-type]
        elif overrides:
            raise ValueError("pass either a config or keyword overrides, not both")
        self.config = config
        super().__init__(f"synthetic:{config.mode}", config.rate_hz, is_live=False, clock=clock, sleep=sleep)
        self._rng = random.Random(config.seed)
        self._n = 0
        self._t_base = config.t0
        self._frozen: Optional[List[float]] = None
        self._last: Optional[List[float]] = None

    def _open(self) -> None:
        self._rng = random.Random(self.config.seed)
        self._n = 0
        self._frozen = None
        self._last = None
        self._t_base = self._clock() if self.config.realtime else self.config.t0

    def _close(self) -> None:
        pass

    def _in_event(self, t: float) -> bool:
        c = self.config
        if t < c.event_start_s:
            return False
        return c.event_duration_s is None or t < c.event_start_s + c.event_duration_s

    def _clean(self, t: float) -> List[float]:
        """Rest signal with noise. Always draws exactly six random numbers per slot so the
        noise sequence does not depend on the mode."""
        c = self.config
        g = self._rng.gauss
        return [
            g(0.0, c.accel_noise),
            g(0.0, c.accel_noise),
            G0 + g(0.0, c.accel_noise),
            g(0.0, c.gyro_noise),
            g(0.0, c.gyro_noise),
            g(0.0, c.gyro_noise),
        ]

    def _next_sample(self) -> Optional[SensorSample]:
        c = self.config
        dt = 1.0 / c.rate_hz
        while c.n_samples is None or self._n < c.n_samples:
            if self.stop_event.is_set():
                return None
            n = self._n
            self._n += 1
            t = n * dt  # stream time, seconds since slot 0
            v = self._clean(t)
            in_event = self._in_event(t)
            mode = c.mode

            if mode == "dropout" and in_event:
                self.stats.dropped += 1
                continue

            if c.realtime:
                due = self._t_base + t
                now = self._clock()
                if now < due:
                    self._wait(due - now)
                    if self.stop_event.is_set():
                        return None
                elif now - due > dt:
                    self.stats.late += 1

            if mode == "vibration":
                s = math.sin(2.0 * math.pi * c.vib_freq_hz * t)
                v[c.vib_axis] += c.vib_amp * s
                v[3 + c.vib_axis] += c.vib_gyro_amp * s
            elif mode == "impact":
                te = t - c.event_start_s
                if te >= 0 and c.impact_period_s:
                    te = math.fmod(te, c.impact_period_s)
                if 0 <= te < c.impact_duration_s:
                    v[c.vib_axis] += c.impact_amp * math.sin(math.pi * te / c.impact_duration_s)
            elif mode == "saturation":
                if in_event:
                    v[c.vib_axis] += 3.0 * c.accel_limit * math.sin(2.0 * math.pi * c.vib_freq_hz * t)
            elif mode == "bias":
                td = max(0.0, t - c.event_start_s)
                for k in range(3):
                    v[k] += c.accel_bias[k] + c.accel_drift_per_s[k] * td
                    v[3 + k] += c.gyro_bias[k] + c.gyro_drift_per_s[k] * td

            valid = VALID_ALL
            for k in range(3):
                if abs(v[k]) >= c.accel_limit:
                    v[k] = math.copysign(c.accel_limit, v[k])
                    valid &= ~VALID_ACCEL
                if abs(v[3 + k]) >= c.gyro_limit:
                    v[3 + k] = math.copysign(c.gyro_limit, v[3 + k])
                    valid &= ~VALID_GYRO

            if mode == "freeze":
                if in_event:
                    if self._frozen is None:
                        self._frozen = list(self._last) if self._last is not None else list(v)
                    v = list(self._frozen)
                else:
                    self._frozen = None
            self._last = list(v)

            return SensorSample(
                t_mono=self._t_base + t,
                source=self.source_id,
                seq=self._take_seq(),
                ax=v[0],
                ay=v[1],
                az=v[2],
                gx=v[3],
                gy=v[4],
                gz=v[5],
                valid=valid,
                meta={"synthetic": True, "mode": mode, "event": in_event, "slot": n},
            )
        return None
