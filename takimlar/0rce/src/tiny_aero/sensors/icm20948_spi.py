"""ICM-20948 6-axis provider over Linux userspace spidev, in pure Python.

STATUS: NOT YET TESTED ON REAL HARDWARE. Everything in this module has only been
exercised against the register-map simulator in ``tests/test_sensors.py``. Until it has
been run on the board, treat register timing, the DLPF choice and the SPI speed as
unverified.

Hardware context: on the T3 Gemstone O1 (TI AM67A / J722S) the ICM-20948 is exposed to
userspace as ``/dev/spidev0.3`` (compatible "invensense,icm20948-spidev" in the base
device tree, ``spi-max-frequency = 7000000``). There is no IIO driver, so the chip is
driven directly with ``SPI_IOC_MESSAGE`` ioctls. Only the accelerometer, gyroscope and
die temperature are used; the AK09916 magnetometer (behind the auxiliary I2C master) is
not touched.

The register init sequence follows the IMU example of the t3gemstone/examples repository
(Apache-2.0). The code below is an independent re-implementation, not a copy.

Dependencies: Python standard library only (``os``, ``fcntl``, ``ctypes``, ``struct``).
"""

from __future__ import annotations

import ctypes
import math
import os
import struct
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from ..contracts import DEG2RAD, G0, VALID_ACCEL, VALID_ALL, VALID_GYRO, SensorSample
from .base import Clock, SensorError, SensorProvider, Sleeper

# --------------------------------------------------------------------------- spidev ioctl
# Linux asm-generic ioctl encoding: dir(2) | size(14) | type(8) | nr(8)
_IOC_NRBITS = 8
_IOC_TYPEBITS = 8
_IOC_SIZEBITS = 14
_IOC_NRSHIFT = 0
_IOC_TYPESHIFT = _IOC_NRSHIFT + _IOC_NRBITS
_IOC_SIZESHIFT = _IOC_TYPESHIFT + _IOC_TYPEBITS
_IOC_DIRSHIFT = _IOC_SIZESHIFT + _IOC_SIZEBITS
_IOC_WRITE = 1
_IOC_READ = 2

SPI_IOC_MAGIC = ord("k")  # 0x6B


def _IOC(direction: int, type_: int, nr: int, size: int) -> int:
    return (direction << _IOC_DIRSHIFT) | (size << _IOC_SIZESHIFT) | (type_ << _IOC_TYPESHIFT) | (nr << _IOC_NRSHIFT)


def _IOW(type_: int, nr: int, size: int) -> int:
    return _IOC(_IOC_WRITE, type_, nr, size)


def _IOR(type_: int, nr: int, size: int) -> int:
    return _IOC(_IOC_READ, type_, nr, size)


class SpiIocTransfer(ctypes.Structure):
    """``struct spi_ioc_transfer`` from <linux/spi/spidev.h> (32 bytes)."""

    _fields_ = [
        ("tx_buf", ctypes.c_uint64),
        ("rx_buf", ctypes.c_uint64),
        ("len", ctypes.c_uint32),
        ("speed_hz", ctypes.c_uint32),
        ("delay_usecs", ctypes.c_uint16),
        ("bits_per_word", ctypes.c_uint8),
        ("cs_change", ctypes.c_uint8),
        ("tx_nbits", ctypes.c_uint8),
        ("rx_nbits", ctypes.c_uint8),
        ("word_delay_usecs", ctypes.c_uint8),
        ("pad", ctypes.c_uint8),
    ]


SPI_IOC_TRANSFER_SIZE = ctypes.sizeof(SpiIocTransfer)


def SPI_IOC_MESSAGE(n: int) -> int:
    """ioctl request for ``n`` chained transfers."""
    size = n * SPI_IOC_TRANSFER_SIZE
    if n < 1 or size >= (1 << _IOC_SIZEBITS):
        raise ValueError("invalid number of SPI transfers")
    return _IOW(SPI_IOC_MAGIC, 0, size)


SPI_IOC_WR_MODE = _IOW(SPI_IOC_MAGIC, 1, 1)
SPI_IOC_RD_MODE = _IOR(SPI_IOC_MAGIC, 1, 1)
SPI_IOC_WR_BITS_PER_WORD = _IOW(SPI_IOC_MAGIC, 3, 1)
SPI_IOC_RD_BITS_PER_WORD = _IOR(SPI_IOC_MAGIC, 3, 1)
SPI_IOC_WR_MAX_SPEED_HZ = _IOW(SPI_IOC_MAGIC, 4, 4)
SPI_IOC_RD_MAX_SPEED_HZ = _IOR(SPI_IOC_MAGIC, 4, 4)

SPI_MODE_3 = 0x03  # CPOL=1, CPHA=1
SPI_MAX_SPEED_HZ = 7_000_000  # device-tree spi-max-frequency and chip limit
DEFAULT_SPI_DEVICE = "/dev/spidev0.3"


class SpiTransport:
    """Minimal full-duplex SPI transport: one chip-select assertion per ``xfer`` call."""

    def xfer(self, tx: bytes) -> bytes:
        """Clock out ``tx`` and return the same number of bytes clocked in."""
        raise NotImplementedError

    def close(self) -> None:
        """Release the bus. Must be idempotent."""


class SpidevTransport(SpiTransport):
    """Real transport on a Linux ``/dev/spidevB.C`` character device."""

    def __init__(
        self,
        device: str = DEFAULT_SPI_DEVICE,
        speed_hz: int = 1_000_000,
        mode: int = SPI_MODE_3,
        bits_per_word: int = 8,
    ) -> None:
        if not 0 < speed_hz <= SPI_MAX_SPEED_HZ:
            raise ValueError(f"speed_hz must be in (0, {SPI_MAX_SPEED_HZ}]")
        if bits_per_word != 8:
            raise ValueError("only 8 bits per word is supported")
        import fcntl  # Linux/Unix only; imported lazily so the module imports anywhere

        self._ioctl = fcntl.ioctl
        self.device = device
        self.speed_hz = int(speed_hz)
        self.bits_per_word = bits_per_word
        self._fd: Optional[int] = os.open(device, os.O_RDWR)
        try:
            self._ioctl(self._fd, SPI_IOC_WR_MODE, struct.pack("=B", mode))
            self._ioctl(self._fd, SPI_IOC_WR_BITS_PER_WORD, struct.pack("=B", bits_per_word))
            self._ioctl(self._fd, SPI_IOC_WR_MAX_SPEED_HZ, struct.pack("=I", self.speed_hz))
        except Exception:
            self.close()
            raise

    def xfer(self, tx: bytes) -> bytes:
        if self._fd is None:
            raise OSError("SPI transport is closed")
        n = len(tx)
        if n == 0:
            return b""
        tx_buf = ctypes.create_string_buffer(bytes(tx), n)
        rx_buf = ctypes.create_string_buffer(n)
        tr = SpiIocTransfer(
            tx_buf=ctypes.addressof(tx_buf),
            rx_buf=ctypes.addressof(rx_buf),
            len=n,
            speed_hz=self.speed_hz,
            delay_usecs=0,
            bits_per_word=self.bits_per_word,
            cs_change=0,
        )
        self._ioctl(self._fd, SPI_IOC_MESSAGE(1), tr)
        return rx_buf.raw

    def close(self) -> None:
        fd, self._fd = self._fd, None
        if fd is not None:
            os.close(fd)


# --------------------------------------------------------------------------- registers
READ_FLAG = 0x80
REG_BANK_SEL = 0x7F  # same address in every bank

# user bank 0
REG_WHO_AM_I = 0x00
REG_USER_CTRL = 0x03
REG_PWR_MGMT_1 = 0x06
REG_PWR_MGMT_2 = 0x07
REG_INT_ENABLE_1 = 0x11  # bit 0 RAW_DATA_0_RDY_EN
REG_INT_STATUS_1 = 0x1A  # bit 0 RAW_DATA_0_RDY_INT: new sensor data since the last read of this register
REG_ACCEL_XOUT_H = 0x2D  # 0x2D..0x32 accel, 0x33..0x38 gyro, 0x39..0x3A temperature

# user bank 2
REG_B2_GYRO_SMPLRT_DIV = 0x00
REG_B2_GYRO_CONFIG_1 = 0x01
REG_B2_ODR_ALIGN_EN = 0x09
REG_B2_ACCEL_SMPLRT_DIV_1 = 0x10
REG_B2_ACCEL_SMPLRT_DIV_2 = 0x11
REG_B2_ACCEL_CONFIG = 0x14
# Self-test enable bits (DS-000189 rev 1.3, §10.3 GYRO_CONFIG_2 and §10.16 ACCEL_CONFIG_2, user bank 2)
REG_B2_GYRO_CONFIG_2 = 0x02  # bits 5:3 XGYRO_CTEN, YGYRO_CTEN, ZGYRO_CTEN; bits 2:0 GYRO_AVGCFG
REG_B2_ACCEL_CONFIG_2 = 0x15  # bits 4:2 AX/AY/AZ_ST_EN_REG; bits 1:0 DEC3_CFG
GYRO_ST_BITS = 0x38
ACCEL_ST_BITS = 0x1C
SELFTEST_AXES = {"both": (ACCEL_ST_BITS, GYRO_ST_BITS), "accel": (ACCEL_ST_BITS, 0), "gyro": (0, GYRO_ST_BITS)}

WHO_AM_I_VALUE = 0xEA
PWR_MGMT_1_DEVICE_RESET = 0x80
PWR_MGMT_1_SLEEP = 0x40
USER_CTRL_I2C_IF_DIS = 0x10
RAW_DATA_0_RDY = 0x01

RAW_BLOCK_LEN = 14
BASE_ODR_HZ = 1125.0  # ODR = 1125 / (1 + divider) when the DLPF is enabled

ACCEL_LSB_PER_G: Dict[int, float] = {2: 16384.0, 4: 8192.0, 8: 4096.0, 16: 2048.0}
GYRO_LSB_PER_DPS: Dict[int, float] = {250: 131.0, 500: 65.5, 1000: 32.8, 2000: 16.4}
_ACCEL_FS_SEL: Dict[int, int] = {2: 0, 4: 1, 8: 2, 16: 3}
_GYRO_FS_SEL: Dict[int, int] = {250: 0, 500: 1, 1000: 2, 2000: 3}

# Datasheet: TEMP_degC = (TEMP_OUT - RoomTemp_Offset) / Temp_Sensitivity + 21
TEMP_SENSITIVITY_LSB_PER_C = 333.87
TEMP_OFFSET_C = 21.0

_RAW_STRUCT = struct.Struct(">7h")


def odr_hz(divider: int) -> float:
    """Output data rate for a sample-rate divider (10 -> 102.27 Hz)."""
    if not 0 <= divider <= 255:
        raise ValueError("divider must be 0..255")
    return BASE_ODR_HZ / (1.0 + divider)


def divider_for_rate(rate_hz: float) -> int:
    """Divider whose ODR is closest to ``rate_hz`` (100 Hz -> 10, i.e. 102.27 Hz).

    The chip cannot produce exactly 100 Hz: the neighbours are 102.27 Hz (div 10) and
    93.75 Hz (div 11).
    """
    if not rate_hz > 0:
        raise ValueError("rate_hz must be > 0")
    ideal = BASE_ODR_HZ / rate_hz - 1.0
    candidates = {min(255, max(0, int(math.floor(ideal)))), min(255, max(0, int(math.ceil(ideal))))}
    return min(sorted(candidates), key=lambda d: abs(odr_hz(d) - rate_hz))


def parse_raw_block(block: bytes) -> Tuple[int, int, int, int, int, int, int]:
    """Decode 14 data bytes into signed (ax, ay, az, gx, gy, gz, temp), big-endian int16."""
    if len(block) != RAW_BLOCK_LEN:
        raise ValueError(f"raw block must be {RAW_BLOCK_LEN} bytes, got {len(block)}")
    return _RAW_STRUCT.unpack(bytes(block))  # type: ignore[return-value]


def raw_temp_to_celsius(raw: int) -> float:
    return raw / TEMP_SENSITIVITY_LSB_PER_C + TEMP_OFFSET_C


@dataclass(frozen=True)
class Icm20948Config:
    """Chip configuration. Defaults: accel +-8 g, gyro +-2000 dps, 375 Hz.

    Defaults match the training data domain (UAV-FD, ArduPilot INS_ACCEL_FILTER=20 Hz,
    INS_GYRO_FILTER=46 Hz, ~387 Hz logging resampled to 375 Hz): ACCEL_DLPFCFG=4 (23.9 Hz),
    GYRO_DLPFCFG=3 (51.2 Hz), divider 2 -> 1125/3 = 375 Hz. See docs/SENSOR_INTEGRATION.md.
    """

    accel_fs_g: int = 8
    gyro_fs_dps: int = 2000
    accel_dlpf: int = 4  # ACCEL_DLPFCFG 0..7 (4: 23.9 Hz 3 dB bandwidth)
    gyro_dlpf: int = 3  # GYRO_DLPFCFG 0..7 (3: 51.2 Hz 3 dB bandwidth)
    sample_rate_div: int = 2  # ODR = 1125 / (1 + div) = 375 Hz
    max_consecutive_errors: int = 10
    # Read INT_STATUS_1 before each data block: a read without RAW_DATA_0_RDY (or a block identical to the
    # previous one) is a stale/duplicate sample and is counted in stats.duplicates (CQ-05).
    data_ready_check: bool = True

    def __post_init__(self) -> None:
        if self.accel_fs_g not in ACCEL_LSB_PER_G:
            raise ValueError(f"accel_fs_g must be one of {sorted(ACCEL_LSB_PER_G)}")
        if self.gyro_fs_dps not in GYRO_LSB_PER_DPS:
            raise ValueError(f"gyro_fs_dps must be one of {sorted(GYRO_LSB_PER_DPS)}")
        if not 0 <= self.accel_dlpf <= 7 or not 0 <= self.gyro_dlpf <= 7:
            raise ValueError("DLPF settings must be 0..7")
        if not 0 <= self.sample_rate_div <= 255:
            raise ValueError("sample_rate_div must be 0..255")
        if self.max_consecutive_errors < 1:
            raise ValueError("max_consecutive_errors must be >= 1")

    @property
    def odr_hz(self) -> float:
        return odr_hz(self.sample_rate_div)

    @property
    def accel_scale(self) -> float:
        """m/s^2 per LSB."""
        return G0 / ACCEL_LSB_PER_G[self.accel_fs_g]

    @property
    def gyro_scale(self) -> float:
        """rad/s per LSB."""
        return DEG2RAD / GYRO_LSB_PER_DPS[self.gyro_fs_dps]


class Icm20948Provider(SensorProvider):
    """Live ICM-20948 provider (``is_live=True``). NOT yet tested on real hardware.

    Parameters
    ----------
    config : chip configuration
    transport : an already constructed :class:`SpiTransport` (tests inject a simulator).
        When None, ``transport_factory`` (default: ``SpidevTransport(device, speed_hz)``)
        is called in :meth:`open`.
    device, speed_hz : used only by the default transport factory
    clock, sleep : injectable for tests; defaults are ``time.monotonic`` and a stop-aware
        wait. ``settle_sleep`` is used for the fixed delays of the init sequence.
    """

    SOURCE_ID = "icm20948-spi"

    def __init__(
        self,
        config: Optional[Icm20948Config] = None,
        transport: Optional[SpiTransport] = None,
        device: str = DEFAULT_SPI_DEVICE,
        speed_hz: int = 1_000_000,
        transport_factory: Optional[Callable[[], SpiTransport]] = None,
        clock: Optional[Clock] = None,
        sleep: Optional[Sleeper] = None,
        settle_sleep: Optional[Sleeper] = None,
        stimulus=None,
        selftest_axes: str = "both",
    ) -> None:
        self.config = config if config is not None else Icm20948Config()
        if selftest_axes not in SELFTEST_AXES:
            raise ValueError(f"selftest_axes must be one of {sorted(SELFTEST_AXES)}")
        # A stimulus-capable run is labelled in the source id itself (ADR-0013), so a log or the dashboard
        # can never present self-test actuation as ordinary live motion.
        source = self.SOURCE_ID + ("+selftest" if stimulus is not None else "")
        super().__init__(source, self.config.odr_hz, is_live=True, clock=clock, sleep=sleep)
        self.stimulus = stimulus  # tiny_aero.stimulus.StimulusControl or None
        self._st_masks = SELFTEST_AXES[selftest_axes]
        self._st_applied = False  # True whenever self-test bits may be set (see set_self_test)
        if not 0 < speed_hz <= SPI_MAX_SPEED_HZ:
            raise ValueError(f"speed_hz must be in (0, {SPI_MAX_SPEED_HZ}]")
        self._transport = transport
        self._owns_transport = transport is None
        if transport_factory is None:
            def transport_factory() -> SpiTransport:
                return SpidevTransport(device, speed_hz)
        self._transport_factory = transport_factory
        self._settle = settle_sleep if settle_sleep is not None else time.sleep
        self._period = 1.0 / self.config.odr_hz
        self._deadline = 0.0
        self._bank: Optional[int] = None
        self._consecutive_errors = 0
        self._prev_block: Optional[bytes] = None

    # ------------------------------------------------------------------ register access
    def _bus(self) -> SpiTransport:
        if self._transport is None:
            raise SensorError("ICM-20948 transport is not open")
        return self._transport

    def read_registers(self, reg: int, count: int) -> bytes:
        """Burst-read ``count`` bytes starting at ``reg`` in the current bank."""
        rx = self._bus().xfer(bytes([(reg & 0x7F) | READ_FLAG]) + bytes(count))
        if len(rx) != count + 1:
            raise OSError(f"short SPI transfer: expected {count + 1} bytes, got {len(rx)}")
        return bytes(rx[1:])

    def read_register(self, reg: int) -> int:
        return self.read_registers(reg, 1)[0]

    def write_register(self, reg: int, value: int) -> None:
        self._bus().xfer(bytes([reg & 0x7F, value & 0xFF]))

    def select_bank(self, bank: int) -> None:
        if not 0 <= bank <= 3:
            raise ValueError("bank must be 0..3")
        self.write_register(REG_BANK_SEL, bank << 4)
        self._bank = bank

    def set_self_test(self, accel_mask: int, gyro_mask: int) -> None:
        """Write the self-test enable bits (read-modify-write, other bits kept) and return to bank 0.

        ``_st_applied`` is set BEFORE turning anything on and cleared only after a successful clear, so a
        partial write or an exception always leaves close() responsible for clearing the bits."""
        if accel_mask or gyro_mask:
            self._st_applied = True
        self.select_bank(2)
        v = self.read_register(REG_B2_GYRO_CONFIG_2)
        self.write_register(REG_B2_GYRO_CONFIG_2, (v & ~GYRO_ST_BITS & 0xFF) | (gyro_mask & GYRO_ST_BITS))
        v = self.read_register(REG_B2_ACCEL_CONFIG_2)
        self.write_register(REG_B2_ACCEL_CONFIG_2, (v & ~ACCEL_ST_BITS & 0xFF) | (accel_mask & ACCEL_ST_BITS))
        self.select_bank(0)
        if not (accel_mask or gyro_mask):
            self._st_applied = False

    def read_raw_block(self) -> bytes:
        """Burst-read the 14 data bytes (accel, gyro, temperature) from user bank 0."""
        if self._bank != 0:
            self.select_bank(0)
        return self.read_registers(REG_ACCEL_XOUT_H, RAW_BLOCK_LEN)

    def read_data_ready(self) -> bool:
        """RAW_DATA_0_RDY of INT_STATUS_1 (bank 0); reading the register clears the flag."""
        if self._bank != 0:
            self.select_bank(0)
        return bool(self.read_register(REG_INT_STATUS_1) & RAW_DATA_0_RDY)

    # ------------------------------------------------------------------ conversion
    def convert(self, raw: Tuple[int, int, int, int, int, int, int]) -> Tuple[List[float], float]:
        """Raw counts -> ([ax, ay, az] m/s^2 + [gx, gy, gz] rad/s, temperature in degC)."""
        a, g = self.config.accel_scale, self.config.gyro_scale
        si = [raw[0] * a, raw[1] * a, raw[2] * a, raw[3] * g, raw[4] * g, raw[5] * g]
        return si, raw_temp_to_celsius(raw[6])

    # ------------------------------------------------------------------ lifecycle
    def _open(self) -> None:
        if self._transport is None:
            self._transport = self._transport_factory()
            self._owns_transport = True
        try:
            self._init_chip()
        except Exception:
            self._release_transport()
            raise
        self._consecutive_errors = 0
        self._prev_block = None
        self._st_applied = False  # the soft reset in _init_chip clears the self-test bits
        self._deadline = self._clock() + self._period

    def _release_transport(self) -> None:
        tr = self._transport
        if tr is not None and self._owns_transport:
            self._transport = None
            tr.close()
        self._bank = None

    def _close(self) -> None:
        if self._st_applied and self._transport is not None:
            try:  # never leave the sensor in self-test mode
                self.set_self_test(0, 0)
            except OSError:
                pass
            self._st_applied = False
        self._release_transport()

    def _init_chip(self) -> None:
        cfg = self.config
        # Start from a known bank, then soft-reset the chip.
        self.select_bank(0)
        v = self.read_register(REG_PWR_MGMT_1)
        self.write_register(REG_PWR_MGMT_1, v | PWR_MGMT_1_DEVICE_RESET)
        self._settle(0.100)
        # Wake up (reset leaves the chip asleep).
        v = self.read_register(REG_PWR_MGMT_1)
        self.write_register(REG_PWR_MGMT_1, v & ~PWR_MGMT_1_SLEEP & 0xFF)
        self._settle(0.020)
        # SPI only: disable the I2C slave interface.
        self.select_bank(0)
        v = self.read_register(REG_USER_CTRL)
        self.write_register(REG_USER_CTRL, v | USER_CTRL_I2C_IF_DIS)
        who = self.read_register(REG_WHO_AM_I)
        if who != WHO_AM_I_VALUE:
            raise SensorError(f"ICM-20948 WHO_AM_I mismatch: expected 0x{WHO_AM_I_VALUE:02X}, got 0x{who:02X}")

        self.select_bank(2)
        # Gyro: DLPF config + FCHOICE (enable DLPF) first, then full-scale.
        v = self.read_register(REG_B2_GYRO_CONFIG_1)
        self.write_register(REG_B2_GYRO_CONFIG_1, (v & 0xC6) | (cfg.gyro_dlpf << 3) | 0x01)
        v = self.read_register(REG_B2_GYRO_CONFIG_1)
        self.write_register(REG_B2_GYRO_CONFIG_1, (v & ~0x06 & 0xFF) | (_GYRO_FS_SEL[cfg.gyro_fs_dps] << 1))
        # Accel: same bit layout.
        v = self.read_register(REG_B2_ACCEL_CONFIG)
        self.write_register(REG_B2_ACCEL_CONFIG, (v & 0xC6) | (cfg.accel_dlpf << 3) | 0x01)
        v = self.read_register(REG_B2_ACCEL_CONFIG)
        self.write_register(REG_B2_ACCEL_CONFIG, (v & ~0x06 & 0xFF) | (_ACCEL_FS_SEL[cfg.accel_fs_g] << 1))
        # Same divider for both sensors, with aligned output data rates.
        self.write_register(REG_B2_GYRO_SMPLRT_DIV, cfg.sample_rate_div)
        self.write_register(REG_B2_ACCEL_SMPLRT_DIV_1, 0x00)
        self.write_register(REG_B2_ACCEL_SMPLRT_DIV_2, cfg.sample_rate_div)
        self.write_register(REG_B2_ODR_ALIGN_EN, 0x01)
        self.select_bank(0)
        if cfg.data_ready_check:
            # route raw-data-ready into INT_STATUS_1 (the INT pin itself is not used by this driver)
            v = self.read_register(REG_INT_ENABLE_1)
            self.write_register(REG_INT_ENABLE_1, v | RAW_DATA_0_RDY)
            self.read_data_ready()  # clear a flag left over from the configuration phase

    # ------------------------------------------------------------------ sampling
    def _next_sample(self) -> Optional[SensorSample]:
        period = self._period
        while not self.stop_event.is_set():
            # Absolute-deadline pacing: deadlines advance by exactly one period, so
            # scheduling jitter never accumulates into drift.
            now = self._clock()
            if now < self._deadline:
                self._wait(self._deadline - now)
                if self.stop_event.is_set():
                    return None
            else:
                behind = now - self._deadline
                if behind >= period:
                    missed = int(behind / period)
                    self.stats.late += 1
                    self.stats.dropped += missed
                    self._deadline += missed * period
            self._deadline += period

            try:
                if self.stimulus is not None:
                    want = self.stimulus.active(self._clock())
                    if want != self._st_applied:
                        self.set_self_test(*(self._st_masks if want else (0, 0)))
                ready = self.read_data_ready() if self.config.data_ready_check else True
                block = self.read_raw_block()
                t = self._clock()
            except OSError as exc:
                self.stats.read_errors += 1
                self._consecutive_errors += 1
                self._bank = None  # force a bank re-select on the next attempt
                if self._consecutive_errors >= self.config.max_consecutive_errors:
                    raise SensorError(
                        f"ICM-20948: {self._consecutive_errors} consecutive SPI read errors: {exc}"
                    ) from exc
                continue
            self._consecutive_errors = 0

            raw = parse_raw_block(block)
            si, temp_c = self.convert(raw)
            valid = VALID_ALL
            meta: Dict[str, object] = {"temp_c": temp_c}
            # Stale read: the chip produced no new sample since the previous read (its oscillator runs
            # slightly slower than our poll clock) or the block repeats bit for bit (white noise makes that
            # practically impossible for two genuine samples). Delivered, but counted and marked. A dead-bus
            # frame (all 0x00/0xFF) is a bus fault, flagged below, not a duplicate.
            bus_suspect = block == b"\xff" * RAW_BLOCK_LEN or block == b"\x00" * RAW_BLOCK_LEN
            if not bus_suspect and (not ready or block == self._prev_block):
                self.stats.duplicates += 1
                meta["stale"] = True
            self._prev_block = block
            if self.stimulus is not None:
                meta["stimulus"] = 1 if self._st_applied else 0
                meta["stimulus_mode"] = self.stimulus.spec.label()
            # A floating or dead bus reads as all-ones / all-zeros: never plausible data.
            if bus_suspect:
                valid = 0
                meta["bus_suspect"] = True
            else:
                if any(v in (32767, -32768) for v in raw[0:3]):
                    valid &= ~VALID_ACCEL
                    meta["saturated"] = True
                if any(v in (32767, -32768) for v in raw[3:6]):
                    valid &= ~VALID_GYRO
                    meta["saturated"] = True
            return SensorSample(
                t_mono=t,
                source=self.source_id,
                seq=self._take_seq(),
                ax=si[0],
                ay=si[1],
                az=si[2],
                gx=si[3],
                gy=si[4],
                gz=si[5],
                valid=valid,
                meta=meta,
            )
        return None
