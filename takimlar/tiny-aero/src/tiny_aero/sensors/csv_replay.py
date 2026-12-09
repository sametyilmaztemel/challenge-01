"""Replay of a recorded IMU CSV (``tiny_aero.io_csv`` format: header t,ax,ay,az,gx,gy,gz).

This is NOT a live measurement: ``is_live`` is False and the source id is
``csv-replay:<filename>``.

Timing
------
``realtime=False`` (default): samples are returned as fast as the consumer pulls them.
``realtime=True``: samples are released on the recorded timeline divided by ``speed``
(``speed=2`` replays twice as fast), paced with absolute monotonic deadlines.

In both modes ``SensorSample.t_mono`` follows the *recorded* timeline
(``t_open + (t[i] - t[0])``), independent of ``speed``, so that the sample spacing seen by
resampling / windowing is the one that was recorded. Rows whose timestamp does not
strictly increase are skipped and counted in ``stats.dropped``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np

from ..contracts import SensorSample
from ..io_csv import read_imu_csv
from .base import Clock, SensorProvider, Sleeper


class CsvReplayProvider(SensorProvider):
    def __init__(
        self,
        path: Union[str, Path],
        realtime: bool = False,
        speed: float = 1.0,
        nominal_rate_hz: Optional[float] = None,
        clock: Optional[Clock] = None,
        sleep: Optional[Sleeper] = None,
    ) -> None:
        if not speed > 0:
            raise ValueError("speed must be > 0")
        self.path = Path(path)
        self.realtime = bool(realtime)
        self.speed = float(speed)
        # Parse eagerly: a malformed file fails at construction, not mid-stream.
        self._t, self._x = read_imu_csv(self.path)
        if nominal_rate_hz is None:
            dt = np.diff(self._t)
            dt = dt[dt > 0]
            nominal_rate_hz = float(1.0 / np.median(dt)) if dt.size else 1.0
        super().__init__(
            f"csv-replay:{self.path.name}", nominal_rate_hz, is_live=False, clock=clock, sleep=sleep
        )
        self._i = 0
        self._t_open = 0.0
        self._last_t: Optional[float] = None

    def __len__(self) -> int:
        return int(self._t.shape[0])

    def _open(self) -> None:
        self._i = 0
        self._last_t = None
        self._t_open = self._clock()

    def _close(self) -> None:
        pass

    def _next_sample(self) -> Optional[SensorSample]:
        n = self._t.shape[0]
        while self._i < n:
            i = self._i
            self._i += 1
            t_file = float(self._t[i])
            if self._last_t is not None and t_file <= self._last_t:
                self.stats.dropped += 1
                continue
            self._last_t = t_file
            rel = t_file - float(self._t[0])
            if self.realtime:
                due = self._t_open + rel / self.speed
                now = self._clock()
                if now < due:
                    self._wait(due - now)
                    if self.stop_event.is_set():
                        return None
                elif now - due > 1.0 / self.nominal_rate_hz:
                    self.stats.late += 1
            row = self._x[i]
            return SensorSample(
                t_mono=self._t_open + rel,
                source=self.source_id,
                seq=self._take_seq(),
                ax=float(row[0]),
                ay=float(row[1]),
                az=float(row[2]),
                gx=float(row[3]),
                gy=float(row[4]),
                gz=float(row[5]),
                meta={"replay": True, "row": i, "t_file": t_file},
            )
        return None
