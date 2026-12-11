"""ICM-20948 SPI register simulator with a self-test response, for host-side checks of ADR-0013.

Used by tests, training/simulate_remote_demo.py and the CLI DRY-RUN mode (TINY_AERO_DRY_RUN=1), which exists only
to rehearse the board-session scripts end to end on a machine without the board. A dry-run source id always
starts with "dryrun-sim:", so it can never be shown as live sensor data.

Models: user banks + REG_BANK_SEL, soft reset, WHO_AM_I, the 14 data registers, an at-rest board
(gravity on +z, white noise shaped by the configured DLPF bandwidth) and the self-test enable bits of
GYRO_CONFIG_2 / ACCEL_CONFIG_2. The self-test RESPONSE MAGNITUDE IS AN ASSUMPTION (the datasheet text
gives none); callers sweep it. The response passes a first-order low-pass at the DLPF corner.
Not a model of real mechanical vibration.

Time base: by default every data read returns a fresh sample and INT_STATUS_1 always reports data ready (an
ideal chip in lock-step with the host). With ``odr_hz`` set, the chip has its own sample clock: the data
registers change only ``odr_hz`` times per second and RAW_DATA_0_RDY is set once per new sample and cleared
by reading INT_STATUS_1, so a host polling faster than the chip sees stale (duplicate) reads (CQ-05).

Hardware FIFO (read_mode="fifo" of the driver): FIFO_EN (USER_CTRL), FIFO_EN_2 accel/gyro enables, FIFO_MODE
(stream / snapshot), FIFO_RST, FIFO_COUNTH/L, FIFO_R_W (burst reads pop bytes, no address increment) and the
FIFO_OVERFLOW_INT bits of INT_STATUS_2 (read-to-clear). While enabled, the chip pushes one 12-byte accel+gyro
frame per tick of its own sample clock (``odr_hz``, or 1125 / (1 + GYRO_SMPLRT_DIV) when ``odr_hz`` is None)
into a 512-byte buffer. Fault hooks for tests: ``split_next_frame`` (the next frame is written in two halves
and the next FIFO_COUNT read lands between them), ``fifo_fail_reads`` (a FIFO data read pops half the bytes, then fails)
and direct access to ``fifo`` (a bytearray) for misalignment cases. A model of the documented register
behaviour, not of the real chip's timing; the FIFO path is NOT yet verified on the board.
"""

from __future__ import annotations

import math
import random
import struct
from typing import Callable, Dict, List, Optional

from . import icm20948_spi as icm
from .icm20948_spi import SpiTransport

G0 = 9.80665
ACCEL_LSB_PER_G = 4096.0  # +-8 g
GYRO_LSB_PER_DPS = 16.4  # +-2000 dps
# Noise densities from the ICM-20948 product brief / datasheet front page class (order of magnitude):
ACCEL_NOISE_UG_RTHZ = 230.0
GYRO_NOISE_DPS_RTHZ = 0.015
ACCEL_BW_HZ = 23.9  # DLPF 4
GYRO_BW_HZ = 51.2  # DLPF 3


class SimIcm20948(SpiTransport):
    def __init__(self, clock: Callable[[], float], st_accel_mg: float = 300.0, st_gyro_dps: float = 60.0,
                 seed: int = 0, odr_hz: Optional[float] = None, phase: float = 0.5) -> None:
        self.clock = clock
        if odr_hz is not None and not odr_hz > 0:
            raise ValueError("odr_hz must be > 0")
        self.odr_hz = odr_hz
        self.phase = float(phase)  # fraction of a chip period, so chip and host edges do not coincide
        self._n: Optional[int] = None  # index of the chip sample currently in the data registers
        self._block = b""
        self._ready = False
        self.st_accel_mg = float(st_accel_mg)
        self.st_gyro_dps = float(st_gyro_dps)
        self.rng = random.Random(seed)
        self.closed = False
        self._acc_sigma = ACCEL_NOISE_UG_RTHZ * 1e-6 * math.sqrt(ACCEL_BW_HZ * math.pi / 2)  # g RMS
        self._gyr_sigma = GYRO_NOISE_DPS_RTHZ * math.sqrt(GYRO_BW_HZ * math.pi / 2)  # dps RMS
        self._st_a = [0.0, 0.0, 0.0]  # filtered self-test contribution (g)
        self._st_g = [0.0, 0.0, 0.0]  # (dps)
        self._t_last: Optional[float] = None
        self.self_test_toggles = 0
        self.split_next_frame = False
        self.fifo_fail_reads = 0
        self.fifo_read_sizes: List[int] = []  # bytes requested per FIFO_R_W burst
        self.fifo_overflows = 0
        self._power_on()

    def _power_on(self) -> None:
        self.bank = 0
        self.regs: Dict[int, Dict[int, int]] = {b: {} for b in range(4)}
        self.regs[0][icm.REG_WHO_AM_I] = 0xEA
        self.regs[0][icm.REG_PWR_MGMT_1] = 0x41
        self.regs[2][icm.REG_B2_GYRO_CONFIG_1] = 0x01
        self.regs[2][icm.REG_B2_ACCEL_CONFIG] = 0x01
        self.fifo = bytearray()
        self._fifo_n: Optional[int] = None  # last chip sample index considered for the FIFO
        self._fifo_hold = b""
        self._hold_reads = 0
        self._fifo_overflow = False

    # ------------------------------------------------------------------ FIFO model
    def _chip_odr(self) -> float:
        if self.odr_hz is not None:
            return self.odr_hz
        return icm.BASE_ODR_HZ / (1 + self.regs[2].get(icm.REG_B2_GYRO_SMPLRT_DIV, 0))

    def _fifo_enabled(self) -> bool:
        en2 = self.regs[0].get(icm.REG_FIFO_EN_2, 0)
        return bool(self.regs[0].get(icm.REG_USER_CTRL, 0) & icm.USER_CTRL_FIFO_EN) and \
            (en2 & (icm.FIFO_EN_2_ACCEL | icm.FIFO_EN_2_GYRO_XYZ)) == (icm.FIFO_EN_2_ACCEL | icm.FIFO_EN_2_GYRO_XYZ)

    def _fifo_push(self, data: bytes) -> None:
        room = icm.FIFO_SIZE - len(self.fifo)
        if len(data) <= room:
            self.fifo += data
            return
        self._fifo_overflow = True
        self.fifo_overflows += 1
        if self.regs[0].get(icm.REG_FIFO_MODE, 0) & 0x01:  # snapshot: keep the oldest, stop writing when full
            self.fifo += data[:room]
        else:  # stream: overwrite the oldest bytes (frame alignment is lost)
            self.fifo += data
            del self.fifo[:len(self.fifo) - icm.FIFO_SIZE]

    def _fifo_advance(self) -> None:
        """Push one frame per chip sample-clock tick since the last call (only while the FIFO is enabled)."""
        if bool(self.regs[0][icm.REG_PWR_MGMT_1] & 0x40):
            return
        odr = self._chip_odr()
        k = math.floor(self.clock() * odr + self.phase)
        if self._fifo_n is None or not self._fifo_enabled():
            self._fifo_n = k
            return
        if k - self._fifo_n > 4 * icm.FIFO_MAX_FRAMES:  # long gap: only the last frames can matter
            self._fifo_push(bytes(icm.FIFO_SIZE))  # forces the overflow the real chip would report
            self._fifo_n = k - 2 * icm.FIFO_MAX_FRAMES
        while self._fifo_n < k:
            self._fifo_n += 1
            frame = self._sample(t=(self._fifo_n - self.phase) / odr)[:icm.FIFO_FRAME_LEN]
            if self._fifo_hold:  # a frame is still being written: later frames queue behind it
                self._fifo_hold += frame
                continue
            if self.split_next_frame:
                self.split_next_frame = False
                frame, self._fifo_hold = frame[:-6], frame[-6:]
                self._hold_reads = 1  # the next count read sees the half-written frame
            self._fifo_push(frame)

    def _fifo_pop(self, n: int) -> bytes:
        self.fifo_read_sizes.append(n)
        if self.fifo_fail_reads > 0:
            self.fifo_fail_reads -= 1
            del self.fifo[:n // 2]
            raise OSError(5, "simulated EIO during FIFO read")
        out = bytes(self.fifo[:n])
        del self.fifo[:n]
        return out + b"\xff" * (n - len(out))  # reading an empty FIFO returns filler

    def _st_bits(self):
        a = self.regs[2].get(icm.REG_B2_ACCEL_CONFIG_2, 0)
        g = self.regs[2].get(icm.REG_B2_GYRO_CONFIG_2, 0)
        return [(a >> 4) & 1, (a >> 3) & 1, (a >> 2) & 1], [(g >> 5) & 1, (g >> 4) & 1, (g >> 3) & 1]

    def _sample(self, t: Optional[float] = None) -> bytes:
        t = self.clock() if t is None else t
        dt = 0.0 if self._t_last is None else max(0.0, t - self._t_last)
        self._t_last = t
        ab, gb = self._st_bits()
        ka = 1.0 - math.exp(-2 * math.pi * ACCEL_BW_HZ * dt) if dt > 0 else 1.0
        kg = 1.0 - math.exp(-2 * math.pi * GYRO_BW_HZ * dt) if dt > 0 else 1.0
        for i in range(3):
            self._st_a[i] += ka * (ab[i] * self.st_accel_mg / 1000.0 - self._st_a[i])
            self._st_g[i] += kg * (gb[i] * self.st_gyro_dps - self._st_g[i])
        g = self.rng.gauss
        acc = [g(0, self._acc_sigma) + self._st_a[0], g(0, self._acc_sigma) + self._st_a[1],
               1.0 + g(0, self._acc_sigma) + self._st_a[2]]
        gyr = [g(0, self._gyr_sigma) + self._st_g[i] for i in range(3)]

        def q(v, scale):
            return max(-32768, min(32767, int(round(v * scale))))

        return struct.pack(">7h", *[q(v, ACCEL_LSB_PER_G) for v in acc], *[q(v, GYRO_LSB_PER_DPS) for v in gyr], 0)

    def _update(self) -> None:
        """Chip-clock mode: latch a new sample when the chip's sample clock has ticked."""
        assert self.odr_hz is not None
        k = math.floor(self.clock() * self.odr_hz + self.phase)
        if self._n is None or k != self._n:
            self._n = k
            self._block = self._sample()
            self._ready = True

    def _read_block(self, reg: int, n: int) -> bytes:
        asleep = bool(self.regs[0][icm.REG_PWR_MGMT_1] & 0x40)
        if self.bank == 0 and reg == icm.REG_ACCEL_XOUT_H:
            if asleep:
                return bytes(14)[:n]
            if self.odr_hz is None:
                return self._sample()[:n]
            self._update()
            return self._block[:n]
        if self.bank == 0 and reg == icm.REG_FIFO_COUNTH:
            self._fifo_advance()
            if self._fifo_hold:
                if self._hold_reads > 0:
                    self._hold_reads -= 1
                else:  # the write finished
                    hold, self._fifo_hold = self._fifo_hold, b""
                    self._fifo_push(hold)
            c = len(self.fifo)
            return bytes([(c >> 8) & 0x1F, c & 0xFF])[:n]
        if self.bank == 0 and reg == icm.REG_FIFO_R_W:
            self._fifo_advance()
            return self._fifo_pop(n)
        if self.bank == 0 and reg == icm.REG_INT_STATUS_2 and n == 1:
            self._fifo_advance()
            flag, self._fifo_overflow = self._fifo_overflow, False
            return bytes([0x01 if flag else 0])
        if self.bank == 0 and reg == icm.REG_INT_STATUS_1 and n == 1:
            if asleep:
                return bytes(1)
            if self.odr_hz is None:
                return bytes([icm.RAW_DATA_0_RDY])
            self._update()
            ready, self._ready = self._ready, False  # cleared by this read
            return bytes([icm.RAW_DATA_0_RDY if ready else 0])
        out = []
        for i in range(n):
            r = reg + i
            out.append(self.bank << 4 if r == icm.REG_BANK_SEL else self.regs[self.bank].get(r, 0))
        return bytes(out)

    def _write(self, reg: int, val: int) -> None:
        if reg == icm.REG_BANK_SEL:
            self.bank = (val >> 4) & 3
            return
        if self.bank == 0 and reg == icm.REG_PWR_MGMT_1 and val & 0x80:
            self._power_on()
            return
        if self.bank == 0 and reg == icm.REG_FIFO_RST:
            if val & 0x01:
                self.fifo.clear()
                self._fifo_hold = b""
                self._fifo_n = None  # restart from the current chip tick
            return
        if self.bank == 0 and reg in (icm.REG_USER_CTRL, icm.REG_FIFO_EN_2):
            self._fifo_advance()  # frames due before the change follow the old setting
            self.regs[0][reg] = val
            self._fifo_n = None if not self._fifo_enabled() else self._fifo_n
            return
        if self.bank == 2 and reg in (icm.REG_B2_GYRO_CONFIG_2, icm.REG_B2_ACCEL_CONFIG_2):
            if self.regs[2].get(reg, 0) != val:
                self.self_test_toggles += 1
        self.regs[self.bank][reg] = val

    def xfer(self, tx: bytes) -> bytes:
        assert not self.closed
        reg = tx[0] & 0x7F
        if tx[0] & 0x80:
            return bytes([0]) + self._read_block(reg, len(tx) - 1)
        for i, v in enumerate(tx[1:]):
            self._write(reg + i, v)
        return bytes(len(tx))

    def close(self) -> None:
        self.closed = True


class SimClock:
    """Clock that advances only when slept on (lets the provider pace itself instantly)."""

    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def sleep(self, dt: float) -> None:
        self.t += max(0.0, dt)
