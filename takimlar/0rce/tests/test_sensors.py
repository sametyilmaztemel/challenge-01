"""Tests for tiny_aero.sensors. No hardware is touched: the ICM-20948 is replaced by a
register-map simulator (FakeIcm20948) behind the injectable SPI transport."""

from __future__ import annotations

import ctypes
import math
import struct
import threading

import numpy as np
import pytest

from tiny_aero.contracts import DEG2RAD, G0, VALID_ACCEL, VALID_ALL, VALID_GYRO, SensorSample
from tiny_aero.io_csv import CsvFormatError, write_imu_csv
from tiny_aero.sensors import (
    SYNTHETIC_MODES,
    CsvReplayProvider,
    Icm20948Config,
    Icm20948Provider,
    SensorError,
    SensorProvider,
    SpiTransport,
    SyntheticConfig,
    SyntheticProvider,
)
from tiny_aero.sensors import icm20948_spi as icm


# --------------------------------------------------------------------------- helpers
class FakeClock:
    """Monotonic clock that only advances when someone sleeps on it."""

    def __init__(self, t: float = 1000.0) -> None:
        self.t = t
        self.sleeps = []

    def __call__(self) -> float:
        return self.t

    def sleep(self, dt: float) -> None:
        assert dt >= 0
        self.sleeps.append(dt)
        self.t += dt


class FakeIcm20948(SpiTransport):
    """Register-map simulator of the ICM-20948 SPI interface.

    Implements: read/write framing with address auto-increment, REG_BANK_SEL shared by all
    banks, per-bank register storage, WHO_AM_I, soft reset (registers back to defaults,
    chip asleep, bank 0) and the 14 data registers, which read as zero while asleep.
    """

    def __init__(self, who_am_i: int = 0xEA) -> None:
        self.who_am_i = who_am_i
        self.writes = []  # (bank, reg, value)
        self.resets = 0
        self.closed = False
        self.fail_reads = 0  # number of upcoming data reads that raise OSError
        self.data = bytes(14)
        self._power_on()

    def _power_on(self) -> None:
        self.bank = 0
        self.regs = {b: {} for b in range(4)}
        self.regs[0][icm.REG_WHO_AM_I] = self.who_am_i
        self.regs[0][icm.REG_PWR_MGMT_1] = 0x41  # asleep, auto clock
        self.regs[2][icm.REG_B2_GYRO_CONFIG_1] = 0x01
        self.regs[2][icm.REG_B2_ACCEL_CONFIG] = 0x01

    def set_raw(self, ax, ay, az, gx, gy, gz, temp=0) -> None:
        self.data = struct.pack(">7h", ax, ay, az, gx, gy, gz, temp)

    @property
    def asleep(self) -> bool:
        return bool(self.regs[0][icm.REG_PWR_MGMT_1] & 0x40)

    def _read(self, reg: int) -> int:
        if reg == icm.REG_BANK_SEL:
            return self.bank << 4
        if self.bank == 0 and icm.REG_ACCEL_XOUT_H <= reg < icm.REG_ACCEL_XOUT_H + 14:
            return 0 if self.asleep else self.data[reg - icm.REG_ACCEL_XOUT_H]
        return self.regs[self.bank].get(reg, 0x00)

    def _write(self, reg: int, val: int) -> None:
        self.writes.append((self.bank, reg, val))
        if reg == icm.REG_BANK_SEL:
            self.bank = (val >> 4) & 0x03
            return
        if self.bank == 0 and reg == icm.REG_WHO_AM_I:
            return  # read-only
        if self.bank == 0 and reg == icm.REG_PWR_MGMT_1 and val & 0x80:
            self.resets += 1
            self._power_on()
            return
        self.regs[self.bank][reg] = val

    def xfer(self, tx: bytes) -> bytes:
        assert not self.closed, "transfer on a closed transport"
        assert len(tx) >= 2
        reg = tx[0] & 0x7F
        if tx[0] & 0x80:
            if self.bank == 0 and reg == icm.REG_ACCEL_XOUT_H and self.fail_reads > 0:
                self.fail_reads -= 1
                raise OSError(5, "simulated EIO")
            return bytes([0x00] + [self._read(reg + i) for i in range(len(tx) - 1)])
        for i, val in enumerate(tx[1:]):
            self._write(reg + i, val)
        return bytes(len(tx))

    def close(self) -> None:
        self.closed = True


def make_icm(fake=None, config=None, clock=None):
    fake = fake if fake is not None else FakeIcm20948()
    clock = clock if clock is not None else FakeClock()
    settles = []
    p = Icm20948Provider(
        config=config, transport=fake, clock=clock, sleep=clock.sleep, settle_sleep=settles.append
    )
    return p, fake, clock, settles


# --------------------------------------------------------------------------- spidev ABI
def test_ioctl_numbers_match_linux():
    # _IOW('k', nr, size) = (1 << 30) | (size << 16) | (0x6B << 8) | nr
    assert icm.SPI_IOC_MAGIC == 0x6B
    assert icm.SPI_IOC_MESSAGE(1) == 0x40206B00
    assert icm.SPI_IOC_MESSAGE(2) == 0x40406B00
    assert icm.SPI_IOC_WR_MODE == 0x40016B01
    assert icm.SPI_IOC_RD_MODE == 0x80016B01
    assert icm.SPI_IOC_WR_BITS_PER_WORD == 0x40016B03
    assert icm.SPI_IOC_WR_MAX_SPEED_HZ == 0x40046B04
    assert icm.SPI_IOC_RD_MAX_SPEED_HZ == 0x80046B04
    with pytest.raises(ValueError):
        icm.SPI_IOC_MESSAGE(0)


def test_spi_ioc_transfer_layout():
    t = icm.SpiIocTransfer
    assert ctypes.sizeof(t) == 32 == icm.SPI_IOC_TRANSFER_SIZE
    offsets = {name: getattr(t, name).offset for name, _ in t._fields_}
    assert offsets == {
        "tx_buf": 0, "rx_buf": 8, "len": 16, "speed_hz": 20, "delay_usecs": 24,
        "bits_per_word": 26, "cs_change": 27, "tx_nbits": 28, "rx_nbits": 29,
        "word_delay_usecs": 30, "pad": 31,
    }


def test_spidev_transport_rejects_bad_parameters():
    with pytest.raises(ValueError):
        icm.SpidevTransport("/nonexistent/spidev", speed_hz=8_000_000)
    with pytest.raises(ValueError):
        icm.SpidevTransport("/nonexistent/spidev", bits_per_word=16)
    with pytest.raises(OSError):
        icm.SpidevTransport("/nonexistent/spidev")
    with pytest.raises(ValueError):
        Icm20948Provider(speed_hz=7_000_001)


# --------------------------------------------------------------------------- init
def test_init_sequence_against_fake():
    p, fake, _, settles = make_icm()
    assert p.is_live is True
    assert p.source_id == "icm20948-spi"
    p.open()
    assert fake.resets == 1
    assert settles == [0.100, 0.020]
    assert not fake.asleep
    assert fake.regs[0][icm.REG_PWR_MGMT_1] == 0x01
    assert fake.regs[0][icm.REG_USER_CTRL] & 0x10
    # defaults: gyro +-2000 dps (FS_SEL 3, DLPF 3), accel +-8 g (FS_SEL 2, DLPF 4), FCHOICE 1, 375 Hz
    assert fake.regs[2][icm.REG_B2_GYRO_CONFIG_1] == (3 << 3) | (3 << 1) | 0x01
    assert fake.regs[2][icm.REG_B2_ACCEL_CONFIG] == (4 << 3) | (2 << 1) | 0x01
    assert fake.regs[2][icm.REG_B2_GYRO_SMPLRT_DIV] == 2
    assert fake.regs[2][icm.REG_B2_ACCEL_SMPLRT_DIV_1] == 0
    assert fake.regs[2][icm.REG_B2_ACCEL_SMPLRT_DIV_2] == 2
    assert fake.regs[2][icm.REG_B2_ODR_ALIGN_EN] == 1
    assert fake.bank == 0  # left in bank 0 for data reads
    # nothing was written to bank 2 addresses while bank 0 was selected and vice versa
    assert [w for w in fake.writes if w[0] == 0 and w[1] == icm.REG_B2_ACCEL_CONFIG] == []
    # order: reset write precedes wake-up write precedes any bank-2 write
    idx_reset = next(i for i, w in enumerate(fake.writes) if w[:2] == (0, icm.REG_PWR_MGMT_1) and w[2] & 0x80)
    idx_wake = next(i for i, w in enumerate(fake.writes) if w == (0, icm.REG_PWR_MGMT_1, 0x01))
    idx_b2 = next(i for i, w in enumerate(fake.writes) if w[0] == 2)
    assert idx_reset < idx_wake < idx_b2
    assert p.nominal_rate_hz == pytest.approx(375.0)
    p.close()
    assert fake.closed is False  # injected transport is owned by the caller


@pytest.mark.parametrize(
    "accel_fs,gyro_fs,a_sel,g_sel", [(2, 250, 0, 0), (4, 500, 1, 1), (8, 1000, 2, 2), (16, 2000, 3, 3)]
)
def test_init_full_scale_and_dlpf_bits(accel_fs, gyro_fs, a_sel, g_sel):
    cfg = Icm20948Config(accel_fs_g=accel_fs, gyro_fs_dps=gyro_fs, accel_dlpf=5, gyro_dlpf=1, sample_rate_div=4)
    p, fake, _, _ = make_icm(config=cfg)
    with p:
        assert fake.regs[2][icm.REG_B2_GYRO_CONFIG_1] == (1 << 3) | (g_sel << 1) | 1
        assert fake.regs[2][icm.REG_B2_ACCEL_CONFIG] == (5 << 3) | (a_sel << 1) | 1
        assert fake.regs[2][icm.REG_B2_GYRO_SMPLRT_DIV] == 4
        assert p.nominal_rate_hz == pytest.approx(225.0)


def test_init_recovers_from_stale_bank():
    fake = FakeIcm20948()
    fake.bank = 2  # e.g. a previous process died while bank 2 was selected
    p, fake, _, _ = make_icm(fake=fake)
    with p:
        assert fake.resets == 1
        assert fake.bank == 0


def test_who_am_i_failure_raises_and_releases():
    closed = []

    class Owned(FakeIcm20948):
        def close(self):
            closed.append(True)

    clock = FakeClock()
    p = Icm20948Provider(
        transport_factory=lambda: Owned(who_am_i=0x12), clock=clock, sleep=clock.sleep, settle_sleep=lambda s: None
    )
    with pytest.raises(SensorError, match="WHO_AM_I"):
        p.open()
    assert not p.is_open
    assert closed == [True]  # a transport created by the provider is closed on failure
    with pytest.raises(RuntimeError):
        next(p)


def test_config_validation_and_odr():
    assert icm.odr_hz(10) == pytest.approx(102.2727, abs=1e-4)
    assert icm.divider_for_rate(100.0) == 10
    assert icm.divider_for_rate(1125.0) == 0
    assert icm.divider_for_rate(225.0) == 4
    assert icm.divider_for_rate(1.0) == 255
    for bad in (dict(accel_fs_g=3), dict(gyro_fs_dps=300), dict(accel_dlpf=8), dict(sample_rate_div=256)):
        with pytest.raises(ValueError):
            Icm20948Config(**bad)


# --------------------------------------------------------------------------- data path
def test_big_endian_parsing_including_negative_values():
    block = bytes([0x12, 0x34, 0xFF, 0xFF, 0x80, 0x00, 0x7F, 0xFF, 0xFE, 0x0C, 0x00, 0x01, 0xF0, 0x60])
    assert icm.parse_raw_block(block) == (0x1234, -1, -32768, 32767, -500, 1, -4000)
    with pytest.raises(ValueError):
        icm.parse_raw_block(bytes(13))


def test_read_raw_block_and_unit_conversion():
    p, fake, _, _ = make_icm()  # +-8 g -> 4096 LSB/g, +-2000 dps -> 16.4 LSB/dps
    fake.set_raw(4096, -4096, 2048, 164, -1640, 0, 3339)
    with p:
        assert p.read_raw_block() == fake.data
        s = next(p)
    assert isinstance(s, SensorSample)
    assert s.source == "icm20948-spi" and s.seq == 0 and s.valid == VALID_ALL
    assert s.ax == pytest.approx(G0)
    assert s.ay == pytest.approx(-G0)
    assert s.az == pytest.approx(0.5 * G0)
    assert s.gx == pytest.approx(10.0 * DEG2RAD)
    assert s.gy == pytest.approx(-100.0 * DEG2RAD)
    assert s.gz == 0.0
    assert s.meta["temp_c"] == pytest.approx(21.0 + 3339 / 333.87)


@pytest.mark.parametrize("fs,lsb", [(2, 16384.0), (4, 8192.0), (8, 4096.0), (16, 2048.0)])
def test_accel_sensitivities(fs, lsb):
    cfg = Icm20948Config(accel_fs_g=fs)
    assert cfg.accel_scale == pytest.approx(9.80665 / lsb)
    p, fake, _, _ = make_icm(config=cfg)
    fake.set_raw(int(lsb), 0, -int(lsb), 0, 0, 0)
    with p:
        s = next(p)
    assert (s.ax, s.az) == pytest.approx((G0, -G0))


@pytest.mark.parametrize("fs,lsb", [(250, 131.0), (500, 65.5), (1000, 32.8), (2000, 16.4)])
def test_gyro_sensitivities(fs, lsb):
    cfg = Icm20948Config(gyro_fs_dps=fs)
    assert cfg.gyro_scale == pytest.approx(math.pi / 180.0 / lsb)
    p, fake, _, _ = make_icm(config=cfg)
    fake.set_raw(0, 0, 0, 1310, -655, 328)
    with p:
        s = next(p)
    assert s.gx == pytest.approx(1310 / lsb * DEG2RAD)
    assert s.gy == pytest.approx(-655 / lsb * DEG2RAD)


def test_saturated_and_dead_bus_frames_are_flagged():
    p, fake, _, _ = make_icm()
    with p:
        fake.set_raw(32767, 0, 0, 1, 1, 1)
        s = next(p)
        assert s.valid == VALID_GYRO and s.meta["saturated"] is True
        fake.set_raw(1, 1, 1, 0, -32768, 0)
        assert next(p).valid == VALID_ACCEL
        fake.data = b"\xff" * 14
        s = next(p)
        assert s.valid == 0 and s.meta["bus_suspect"] is True
        fake.data = bytes(14)
        assert next(p).valid == 0


def test_pacing_uses_absolute_deadlines_without_drift():
    p, fake, clock, _ = make_icm()
    fake.set_raw(1, 2, 3, 4, 5, 6)
    period = 1.0 / p.nominal_rate_hz
    with p:
        t_open = clock.t
        samples = [next(p) for _ in range(50)]
    ts = [s.t_mono for s in samples]
    assert [s.seq for s in samples] == list(range(50))
    for n, t in enumerate(ts):
        assert t == pytest.approx(t_open + (n + 1) * period, abs=1e-9)
    assert p.stats.samples == 50 and p.stats.dropped == 0 and p.stats.late == 0


def test_late_reads_are_counted_and_schedule_is_kept():
    p, fake, clock, _ = make_icm()
    fake.set_raw(1, 2, 3, 4, 5, 6)
    period = 1.0 / p.nominal_rate_hz
    with p:
        t_open = clock.t
        next(p)  # slot 1
        clock.t += 3.5 * period  # consumer stalls until t_open + 4.5 P
        s = next(p)  # slots 2 and 3 are lost; this read serves slot 4, half a period late
        assert p.stats.late == 1
        assert p.stats.dropped == 2
        assert s.t_mono == pytest.approx(t_open + 4.5 * period)
        s = next(p)  # back on the original grid (slot 5), no accumulated drift
        assert s.t_mono == pytest.approx(t_open + 5 * period)
        assert p.stats.dropped == 2 and p.stats.late == 1


def test_read_errors_are_counted_then_fatal():
    cfg = Icm20948Config(max_consecutive_errors=3)
    p, fake, _, _ = make_icm(config=cfg)
    fake.set_raw(1, 2, 3, 4, 5, 6)
    with p:
        fake.fail_reads = 2
        s = next(p)  # two failures, then success
        assert s.seq == 0
        assert p.stats.read_errors == 2
        fake.fail_reads = 3
        with pytest.raises(SensorError, match="consecutive"):
            next(p)
        assert p.stats.read_errors == 5


def test_icm_stop_and_close():
    p, fake, clock, _ = make_icm()
    fake.set_raw(1, 2, 3, 4, 5, 6)
    out = []
    with p:
        for s in p:
            out.append(s)
            if len(out) == 5:
                p.stop()
    assert len(out) == 5
    assert p.stop_event.is_set() and not p.is_open
    p.close()  # idempotent
    with pytest.raises(RuntimeError):
        next(p)


def test_provider_owned_transport_is_closed():
    fake = FakeIcm20948()
    clock = FakeClock()
    p = Icm20948Provider(transport_factory=lambda: fake, clock=clock, sleep=clock.sleep, settle_sleep=lambda s: None)
    p.open()
    assert not fake.closed
    p.close()
    assert fake.closed


# --------------------------------------------------------------------------- base
def test_base_is_abstract_and_stop_interrupts_wait():
    with pytest.raises(TypeError):
        SensorProvider("x", 100.0, False)  # type: ignore[abstract]

    # Real clock + real Event wait: a 100 s inter-sample gap must be interrupted by stop().
    p = SyntheticProvider(mode="rest", rate_hz=0.01, realtime=True)
    p.open()
    assert next(p).seq == 0  # slot 0 is due immediately
    got = []
    th = threading.Thread(target=lambda: got.append(p.read()), daemon=True)
    th.start()
    th.join(0.05)
    assert th.is_alive()  # blocked waiting for slot 1
    p.stop()
    th.join(5.0)
    assert not th.is_alive()
    assert got == [None]
    p.close()


def test_reopen_resets_state():
    p = SyntheticProvider(mode="rest", n_samples=4, seed=3)
    with p:
        first = list(p)
    assert p.stats.samples == 4
    with p:
        second = list(p)
    assert first == second
    assert [s.seq for s in second] == [0, 1, 2, 3]


# --------------------------------------------------------------------------- CSV replay
def _write_csv(tmp_path, n=20, rate=100.0, name="rec.csv"):
    t = np.arange(n, dtype=np.float64) / rate + 5.0
    x = np.arange(n * 6, dtype=np.float32).reshape(n, 6) * 0.25
    path = tmp_path / name
    write_imu_csv(path, t, x)
    return path, t, x


def test_csv_replay_order_and_values(tmp_path):
    path, t, x = _write_csv(tmp_path)
    clock = FakeClock(50.0)
    p = CsvReplayProvider(path, clock=clock, sleep=clock.sleep)
    assert p.is_live is False
    assert p.source_id == "csv-replay:rec.csv"
    assert p.nominal_rate_hz == pytest.approx(100.0)
    assert len(p) == 20
    with p:
        samples = list(p)
    assert [s.seq for s in samples] == list(range(20))
    assert [s.meta["row"] for s in samples] == list(range(20))
    np.testing.assert_allclose([s.vector() for s in samples], x, rtol=0, atol=1e-6)
    np.testing.assert_allclose([s.t_mono for s in samples], 50.0 + (t - t[0]), atol=1e-9)
    assert all(s.source == "csv-replay:rec.csv" and s.valid == VALID_ALL for s in samples)
    assert clock.sleeps == []  # as fast as possible
    assert p.stats.samples == 20 and p.stats.dropped == 0


def test_csv_replay_realtime_speed(tmp_path):
    path, t, _ = _write_csv(tmp_path, n=11)
    clock = FakeClock(0.0)
    p = CsvReplayProvider(path, realtime=True, speed=2.0, clock=clock, sleep=clock.sleep)
    with p:
        samples = list(p)
    assert clock.t == pytest.approx(0.1 / 2.0)  # 0.1 s of data replayed at 2x
    assert len(clock.sleeps) == 10
    # timestamps keep the recorded spacing regardless of speed
    np.testing.assert_allclose(np.diff([s.t_mono for s in samples]), 0.01, atol=1e-9)


def test_csv_replay_skips_non_increasing_timestamps(tmp_path):
    path = tmp_path / "bad_t.csv"
    path.write_text(
        "t,ax,ay,az,gx,gy,gz\n0.00,1,0,0,0,0,0\n0.01,2,0,0,0,0,0\n0.01,3,0,0,0,0,0\n"
        "0.005,4,0,0,0,0,0\n0.02,5,0,0,0,0,0\n",
        encoding="utf-8",
    )
    with CsvReplayProvider(path) as p:
        samples = list(p)
        assert [s.ax for s in samples] == [1.0, 2.0, 5.0]
        assert p.stats.dropped == 2
    ts = [s.t_mono for s in samples]
    assert ts == sorted(ts) and len(set(ts)) == 3


def test_csv_replay_rejects_malformed_file_and_stops(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("time,ax\n0,1\n", encoding="utf-8")
    with pytest.raises(CsvFormatError):
        CsvReplayProvider(bad)
    with pytest.raises(ValueError):
        CsvReplayProvider(_write_csv(tmp_path)[0], speed=0.0)
    path, _, _ = _write_csv(tmp_path)
    p = CsvReplayProvider(path)
    with pytest.raises(RuntimeError):
        next(p)  # not open
    p.open()
    assert next(p).seq == 0
    p.stop()
    assert p.read() is None
    assert list(p) == []
    p.close()


# --------------------------------------------------------------------------- synthetic
def _run(**kw):
    with SyntheticProvider(**kw) as p:
        samples = list(p)
        return samples, p.stats


@pytest.mark.parametrize("mode", SYNTHETIC_MODES)
def test_synthetic_is_deterministic(mode):
    a, _ = _run(mode=mode, n_samples=200, seed=7)
    b, _ = _run(mode=mode, n_samples=200, seed=7)
    c, _ = _run(mode=mode, n_samples=200, seed=8)
    assert a == b
    assert a != c
    assert all(s.source == f"synthetic:{mode}" and s.meta["synthetic"] is True for s in a)
    assert all(math.isfinite(v) for s in a for v in s.vector())
    ts = [s.t_mono for s in a]
    assert all(t1 > t0 for t0, t1 in zip(ts, ts[1:]))
    assert [s.seq for s in a] == list(range(len(a)))


def test_synthetic_not_live_and_validation():
    p = SyntheticProvider(SyntheticConfig(mode="rest"))
    assert p.is_live is False and p.nominal_rate_hz == 100.0
    with pytest.raises(ValueError):
        SyntheticConfig(mode="flight")
    with pytest.raises(ValueError):
        SyntheticProvider(SyntheticConfig(), mode="rest")


def test_synthetic_rest():
    s, _ = _run(mode="rest", n_samples=2000, seed=1)
    x = np.array([v.vector() for v in s])
    np.testing.assert_allclose(x.mean(axis=0), [0, 0, G0, 0, 0, 0], atol=0.005)
    assert x[:, 2].std() == pytest.approx(0.02, rel=0.15)
    np.testing.assert_allclose(np.diff([v.t_mono for v in s]), 0.01, atol=1e-9)


def test_synthetic_vibration_frequency():
    s, _ = _run(mode="vibration", n_samples=400, rate_hz=200.0, vib_freq_hz=25.0, vib_amp=3.0, accel_noise=0.0, gyro_noise=0.0)
    z = np.array([v.az for v in s]) - G0
    spec = np.abs(np.fft.rfft(z))
    assert np.fft.rfftfreq(400, 1 / 200.0)[spec.argmax()] == pytest.approx(25.0)
    assert np.abs(z).max() == pytest.approx(3.0, rel=1e-6)


def test_synthetic_impact():
    s, _ = _run(mode="impact", n_samples=200, event_start_s=1.0, impact_amp=40.0, impact_duration_s=0.03, accel_noise=0.0, gyro_noise=0.0)
    z = np.array([v.az for v in s]) - G0
    hit = np.nonzero(np.abs(z) > 1e-9)[0]
    assert hit.min() >= 100 and hit.max() <= 103 and hit.size >= 2
    assert 20.0 < z.max() <= 40.0


def test_synthetic_freeze():
    s, _ = _run(mode="freeze", n_samples=100, event_start_s=0.3, event_duration_s=0.4)
    v = [x.vector() for x in s]
    assert all(v[i] == v[29] for i in range(30, 70))  # stuck at the last good value
    assert v[70] != v[69] and v[28] != v[29]
    assert len({x.t_mono for x in s}) == 100  # time keeps running


def test_synthetic_saturation():
    limit = 8.0 * G0
    s, _ = _run(mode="saturation", n_samples=200, event_start_s=0.5)
    z = np.array([v.az for v in s])
    assert np.abs(z).max() == pytest.approx(limit)
    railed = [v for v in s if abs(v.az) == limit]
    assert len(railed) > 20
    assert all(not (v.valid & VALID_ACCEL) and (v.valid & VALID_GYRO) for v in railed)
    assert all(v.valid == VALID_ALL and abs(v.az) < 2 * G0 for v in s[:50])


def test_synthetic_dropout():
    s, stats = _run(mode="dropout", n_samples=100, event_start_s=0.2, event_duration_s=0.3)
    assert len(s) == 70 and stats.dropped == 30 and stats.samples == 70
    dts = np.diff([v.t_mono for v in s])
    assert dts.max() == pytest.approx(0.31) and np.sum(dts > 0.015) == 1
    assert [v.seq for v in s] == list(range(70))


def test_synthetic_bias_and_drift():
    kw = dict(n_samples=300, event_start_s=1.0, accel_noise=0.0, gyro_noise=0.0,
              accel_bias=(0.5, 0.0, 0.0), accel_drift_per_s=(0.1, 0.0, 0.0),
              gyro_bias=(0.0, 0.02, 0.0), gyro_drift_per_s=(0.0, 0.005, 0.0))
    s, _ = _run(mode="bias", **kw)
    assert s[0].ax == pytest.approx(0.5) and s[100].ax == pytest.approx(0.5)
    assert s[200].ax == pytest.approx(0.6) and s[200].gy == pytest.approx(0.025)
    assert s[200].az == pytest.approx(G0)


def test_synthetic_stop_from_endless_stream():
    out = []
    with SyntheticProvider(mode="vibration") as p:  # n_samples=None -> endless
        for s in p:
            out.append(s)
            if s.seq == 9:
                p.stop()
    assert len(out) == 10


def test_synthetic_realtime_pacing():
    clock = FakeClock(10.0)
    with SyntheticProvider(mode="rest", n_samples=5, realtime=True, clock=clock, sleep=clock.sleep) as p:
        ts = [s.t_mono for s in p]
    np.testing.assert_allclose(ts, 10.0 + np.arange(5) * 0.01, atol=1e-12)
    assert clock.t == pytest.approx(10.04)


# --------------------------------------------------------------------------- CLI record (fake bus)
def test_cli_record_with_fake_bus(tmp_path, monkeypatch):
    import json as _json

    from tiny_aero import cli
    from tiny_aero.io_csv import read_imu_csv

    real_init = icm.Icm20948Provider.__init__

    def fake_init(self, config=None, device=None, speed_hz=1_000_000, **kw):
        real_init(self, config=config, transport_factory=lambda: FakeIcm20948(), settle_sleep=lambda s: None)

    monkeypatch.setattr(icm.Icm20948Provider, "__init__", fake_init)
    out = tmp_path / "rec.csv"
    assert cli.main(["record", "--out", str(out), "--seconds", "0.2", "--label", "normal"]) == 0
    t, x = read_imu_csv(out)
    assert x.shape[1] == 6 and len(t) >= 10 and t[0] == 0.0
    meta = _json.loads(out.with_suffix(".json").read_text())
    assert meta["label"] == "normal" and meta["source"] == "icm20948-spi"


# --------------------------------------------------------------------------- CQ-05: data-ready / stale reads
def _drift_provider(chip_hz, poll_hz=375.0, check=True):
    from tiny_aero.sensors.icm20948_spi import Icm20948Config as _Cfg
    from tiny_aero.sensors.icm20948_spi import Icm20948Provider as _Prov
    from tiny_aero.sensors.sim_icm20948 import SimClock as _Clock
    from tiny_aero.sensors.sim_icm20948 import SimIcm20948 as _Sim

    clock = _Clock()
    sim = _Sim(clock, odr_hz=chip_hz, seed=1)
    prov = _Prov(_Cfg(data_ready_check=check), transport=sim, clock=clock, sleep=clock.sleep,
                 settle_sleep=clock.sleep)
    prov._period = 1.0 / poll_hz  # host poll clock (the chip ODR stays 375 Hz in the config)
    return prov, sim


def _read_n(prov, n):
    out = []
    with prov:
        for _ in range(n):
            out.append(prov.read())
    return out


def test_drift_374hz_chip_vs_375hz_poll_counts_duplicates():
    prov, _ = _drift_provider(374.0)
    samples = _read_n(prov, 375 * 4)  # 4 s: the host gains ~1 sample per second on the chip
    dup = prov.stats.duplicates
    assert 2 <= dup <= 6, dup
    assert sum(1 for s in samples if s.meta.get("stale")) == dup
    assert prov.stats.as_dict()["duplicates"] == dup


def test_locked_chip_and_poll_have_no_duplicates():
    prov, _ = _drift_provider(375.0)
    _read_n(prov, 375 * 4)
    assert prov.stats.duplicates == 0


def test_identical_block_counts_as_duplicate_without_data_ready():
    # data_ready_check off: the bit-identical block alone still reveals the stale read
    prov, _ = _drift_provider(374.0, check=False)
    _read_n(prov, 375 * 4)
    assert prov.stats.duplicates >= 2


def test_data_ready_enabled_at_init():
    from tiny_aero.sensors import icm20948_spi as icm

    prov, sim = _drift_provider(375.0)
    with prov:
        prov.read()
        assert sim.regs[0].get(icm.REG_INT_ENABLE_1, 0) & icm.RAW_DATA_0_RDY


def test_duplicates_reach_sensor_stats_of():
    from tiny_aero.runtime import ThreadedSource, sensor_stats_of

    prov, _ = _drift_provider(374.0)
    _read_n(prov, 375 * 2)
    st = sensor_stats_of(ThreadedSource(prov))
    assert st["duplicates"] == prov.stats.duplicates and "queue_overflow" in st
