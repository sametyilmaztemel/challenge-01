"""Abstract sensor provider.

A provider is opened, iterated (each item is a :class:`SensorSample`) and closed::

    with SomeProvider(...) as p:
        for sample in p:
            ...

Iteration ends when the stream is exhausted (replay / finite synthetic streams) or when
:meth:`SensorProvider.stop` is called from any thread. ``stop()`` sets a
``threading.Event``; every pacing sleep waits on that event, so a stop request interrupts
a sleeping provider immediately.

Only the Python standard library is used here.
"""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Callable, Dict, Iterator, Optional

from ..contracts import SensorSample

Clock = Callable[[], float]
Sleeper = Callable[[float], None]


class SensorError(RuntimeError):
    """Raised for unrecoverable sensor problems (wrong chip id, persistent bus errors...)."""


@dataclass
class SensorStats:
    """Counters kept by every provider.

    samples      samples handed to the consumer
    dropped      sample slots that were lost (missed deadlines, simulated dropouts,
                 rejected replay rows)
    read_errors  failed read attempts (bus / OS errors)
    late         reads that started later than one full period after their deadline
    duplicates   stale reads: the sample repeats the previous one (no new data since the last read,
                 e.g. chip oscillator and host clock drifting against each other); counted, still delivered
    fifo_resets  hardware-FIFO resets (overflow, lost frame alignment, read error); the samples lost with
                 them are counted in ``dropped``. Always 0 for providers without a hardware FIFO
    timestamp_reanchors  hardware-FIFO timeline corrections beyond the bounded slew (sample meta
                 ``timestamp_reanchor``). Always 0 for providers without a hardware FIFO
    """

    samples: int = 0
    dropped: int = 0
    read_errors: int = 0
    late: int = 0
    duplicates: int = 0
    fifo_resets: int = 0
    timestamp_reanchors: int = 0

    def as_dict(self) -> Dict[str, int]:
        return asdict(self)


class SensorProvider(ABC):
    """Base class of all sensor providers.

    Attributes
    ----------
    source_id : str        stable identifier, copied into ``SensorSample.source``
    nominal_rate_hz : float  nominal output data rate
    is_live : bool         True only for real hardware; replay/synthetic are False
    stats : SensorStats    running counters
    stop_event : threading.Event  set by :meth:`stop`
    """

    def __init__(
        self,
        source_id: str,
        nominal_rate_hz: float,
        is_live: bool,
        clock: Optional[Clock] = None,
        sleep: Optional[Sleeper] = None,
    ) -> None:
        if not nominal_rate_hz > 0:
            raise ValueError("nominal_rate_hz must be > 0")
        self.source_id = str(source_id)
        self.nominal_rate_hz = float(nominal_rate_hz)
        self.is_live = bool(is_live)
        self.stats = SensorStats()
        self.stop_event = threading.Event()
        self._clock: Clock = clock if clock is not None else time.monotonic
        self._sleep_fn = sleep
        self._opened = False
        self._seq = 0

    # ------------------------------------------------------------------ lifecycle
    @property
    def is_open(self) -> bool:
        return self._opened

    def open(self) -> "SensorProvider":
        """Acquire the underlying resource. Idempotent. Returns self."""
        if self._opened:
            return self
        self.stop_event.clear()
        self.stats = SensorStats()
        self._seq = 0
        self._open()
        self._opened = True
        return self

    def close(self) -> None:
        """Stop iteration and release the underlying resource. Idempotent, never raises
        for an already closed provider."""
        self.stop_event.set()
        if not self._opened:
            return
        self._opened = False
        self._close()

    def stop(self) -> None:
        """Ask a running iteration to end. Safe to call from another thread. Do not call it
        directly from a signal handler (Event.set may deadlock if the same event is being waited
        on); the CLI sets its own flag in the handler instead. The resource stays open until
        :meth:`close`."""
        self.stop_event.set()

    def __enter__(self) -> "SensorProvider":
        return self.open()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # ------------------------------------------------------------------ iteration
    def __iter__(self) -> Iterator[SensorSample]:
        return self

    def __next__(self) -> SensorSample:
        if not self._opened:
            raise RuntimeError(f"{type(self).__name__} is not open")
        if self.stop_event.is_set():
            raise StopIteration
        sample = self._next_sample()
        if sample is None:
            raise StopIteration
        self.stats.samples += 1
        return sample

    def read(self) -> Optional[SensorSample]:
        """Return the next sample, or None when the stream ended / stop was requested."""
        try:
            return next(self)
        except StopIteration:
            return None

    # ------------------------------------------------------------------ helpers
    def _take_seq(self) -> int:
        seq = self._seq
        self._seq += 1
        return seq

    def _wait(self, seconds: float) -> None:
        """Sleep, but wake up immediately when stop() is called."""
        if seconds <= 0:
            return
        if self._sleep_fn is not None:
            self._sleep_fn(seconds)
        else:
            self.stop_event.wait(seconds)

    # ------------------------------------------------------------------ to implement
    @abstractmethod
    def _open(self) -> None:
        ...

    @abstractmethod
    def _close(self) -> None:
        ...

    @abstractmethod
    def _next_sample(self) -> Optional[SensorSample]:
        """Return the next sample, or None at end of stream / on stop."""
