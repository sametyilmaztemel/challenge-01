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
"""

from __future__ import annotations

import math
import random
import struct
from typing import Callable, Optional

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
        self._t_last = None
        self.self_test_toggles = 0
        self._power_on()

    def _power_on(self) -> None:
        self.bank = 0
        self.regs = {b: {} for b in range(4)}
        self.regs[0][icm.REG_WHO_AM_I] = 0xEA
        self.regs[0][icm.REG_PWR_MGMT_1] = 0x41
        self.regs[2][icm.REG_B2_GYRO_CONFIG_1] = 0x01
        self.regs[2][icm.REG_B2_ACCEL_CONFIG] = 0x01

    def _st_bits(self):
        a = self.regs[2].get(icm.REG_B2_ACCEL_CONFIG_2, 0)
        g = self.regs[2].get(icm.REG_B2_GYRO_CONFIG_2, 0)
        return [(a >> 4) & 1, (a >> 3) & 1, (a >> 2) & 1], [(g >> 5) & 1, (g >> 4) & 1, (g >> 3) & 1]

    def _sample(self) -> bytes:
        t = self.clock()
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
