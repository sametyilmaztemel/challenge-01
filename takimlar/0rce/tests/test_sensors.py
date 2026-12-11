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


# --------------------------------------------------------------------------- hardware FIFO read mode
from tiny_aero.preprocessing import validate_window  # noqa: E402
from tiny_aero.sensors.sim_icm20948 import SimClock, SimIcm20948  # noqa: E402

P375 = 1.0 / 375.0


def _fifo_provider(sim_odr=375.0, seed=1, sim_cls=SimIcm20948, **cfg):
    clock = SimClock()
    sim = sim_cls(clock, seed=seed, odr_hz=sim_odr)
    prov = Icm20948Provider(Icm20948Config(read_mode="fifo", **cfg), transport=sim, clock=clock,
                            sleep=clock.sleep, settle_sleep=clock.sleep)
    return prov, sim, clock


def _take(prov, n):
    return [prov.read() for _ in range(n)]


def _windows_issues(samples, window=512, stride=32):
    t = np.array([s.t_mono for s in samples])
    x = np.array([s.vector() for s in samples])
    out = []
    for i in range(0, len(t) - window + 1, stride):
        out.append(set(validate_window(t[i:i + window], x[i:i + window]).issues))
    return out


class FixedSim(SimIcm20948):
    """Simulator whose every sample is the same raw block (for exact scaling comparisons)."""

    raw = (4096, -4096, 2048, 164, -1640, 0, 0)

    def _sample(self, t=None):
        return struct.pack(">7h", *self.raw)


def test_fifo_frame_parsing_and_count():
    frame = bytes([0x12, 0x34, 0xFF, 0xFF, 0x80, 0x00, 0x7F, 0xFF, 0xFE, 0x0C, 0x00, 0x01])
    assert icm.parse_fifo_frame(frame) == (0x1234, -1, -32768, 32767, -500, 1)
    # a FIFO frame is the first 12 bytes of the data-register block: same order and signs
    block = frame + b"\x01\x02"
    assert icm.parse_fifo_frame(block[:12]) == icm.parse_raw_block(block)[:6]
    for bad in (bytes(11), bytes(14)):
        with pytest.raises(ValueError):
            icm.parse_fifo_frame(bad)
    assert icm.fifo_count_from_bytes(0x01, 0xF8) == 504
    assert icm.fifo_count_from_bytes(0xE2, 0x00) == 512  # only bits 4:0 of FIFO_COUNTH are the count
    assert icm.FIFO_MAX_FRAMES == 42 and icm.FIFO_FRAME_LEN == 12


def test_fifo_config_validation_and_default_is_poll():
    assert Icm20948Config().read_mode == "poll"
    for bad in (dict(read_mode="dma"), dict(fifo_drain_samples=0), dict(fifo_drain_samples=13),
                dict(fifo_max_burst_frames=0), dict(fifo_max_burst_frames=43)):
        with pytest.raises(ValueError):
            Icm20948Config(**bad)
    with pytest.raises(ValueError, match="poll"):
        Icm20948Provider(Icm20948Config(read_mode="fifo"), stimulus=object())


def test_fifo_init_sequence():
    prov, sim, _ = _fifo_provider()
    with prov:
        r0 = sim.regs[0]
        assert r0[icm.REG_USER_CTRL] & icm.USER_CTRL_FIFO_EN
        assert r0[icm.REG_USER_CTRL] & icm.USER_CTRL_I2C_IF_DIS
        assert r0[icm.REG_FIFO_EN_2] == icm.FIFO_EN_2_ACCEL | icm.FIFO_EN_2_GYRO_XYZ == 0x1E  # no temperature
        assert r0.get(icm.REG_FIFO_EN_1, 0) == 0
        assert r0[icm.REG_FIFO_MODE] & 0x01  # snapshot
        assert r0[icm.REG_INT_ENABLE_2] & 0x01
        assert sim.regs[2][icm.REG_B2_GYRO_SMPLRT_DIV] == 2  # sample rate divider unchanged
    # poll mode does not touch the FIFO
    p, fake, _, _ = make_icm()
    with p:
        assert not fake.regs[0].get(icm.REG_USER_CTRL, 0) & icm.USER_CTRL_FIFO_EN
        assert fake.regs[0].get(icm.REG_FIFO_EN_2, 0) == 0


def test_fifo_scaling_and_signs_match_poll_mode():
    p, fake, _, _ = make_icm()
    fake.set_raw(*FixedSim.raw)
    with p:
        ref = next(p)
    prov, _, _ = _fifo_provider(sim_cls=FixedSim)
    with prov:
        got = _take(prov, 20)
    for s in got:
        assert s.vector() == pytest.approx(ref.vector(), abs=0)
        assert s.valid == ref.valid == VALID_ALL and s.source == ref.source == "icm20948-spi"
        assert s.meta["temp_c"] == pytest.approx(21.0)  # TEMP_OUT read once per drain (0 in the simulator)
    assert [s.seq for s in got] == list(range(20))


def test_fifo_saturation_and_dead_frames_are_flagged_like_poll():
    class SatSim(FixedSim):
        raw = (32767, 0, 0, 1, 1, 1, 0)

    prov, _, _ = _fifo_provider(sim_cls=SatSim)
    with prov:
        s = prov.read()
    assert s.valid == VALID_GYRO and s.meta["saturated"] is True

    class DeadSim(FixedSim):
        raw = (-1, -1, -1, -1, -1, -1, 0)  # all 0xFF

    prov, _, _ = _fifo_provider(sim_cls=DeadSim)
    with prov:
        s = prov.read()
    assert s.valid == 0 and s.meta["bus_suspect"] is True


def test_fifo_timestamps_locked_chip_are_exact_nominal_spacing():
    prov, sim, _ = _fifo_provider(375.0)
    with prov:
        got = _take(prov, 375 * 5)
    t = np.array([s.t_mono for s in got])
    np.testing.assert_allclose(np.diff(t), P375, atol=1e-9)
    assert prov.stats.dropped == 0 and prov.stats.fifo_resets == 0 and prov.stats.read_errors == 0
    # timestamps sit at the chip's sample instants (phase 0.5 of a period in the simulator)
    true_t = (np.floor(t[0] * 375.0 + sim.phase) - sim.phase) / 375.0
    assert t[0] == pytest.approx(true_t, abs=0.5 * P375)
    assert all(not ({"timestamp_gap", "excessive_jitter", "out_of_order_or_duplicate"} & iss)
               for iss in _windows_issues(got))


@pytest.mark.parametrize("chip_hz", [371.0, 374.0, 376.0, 379.0])
def test_fifo_timestamps_track_an_off_nominal_chip_without_drift(chip_hz):
    prov, _, clock = _fifo_provider(chip_hz)
    with prov:
        got = _take(prov, 375 * 20)
        t_end = clock.t
    t = np.array([s.t_mono for s in got])
    dt = np.diff(t)
    assert (dt > 0).all()
    assert dt.max() < 1.5 * P375 and dt.min() > 0.5 * P375
    assert (len(t) - 1) / (t[-1] - t[0]) == pytest.approx(chip_hz, rel=1e-3)  # follows the chip, not 375
    assert abs(t_end - t[-1]) < 10 * P375  # still anchored to the host clock after 20 s
    assert prov.stats.dropped == 0 and prov.stats.fifo_resets == 0
    assert sum("timestamp_reanchor" in s.meta for s in got) == 0
    assert all(not ({"timestamp_gap", "excessive_jitter"} & iss) for iss in _windows_issues(got))


def test_fifo_overflow_resets_counts_drops_and_shows_the_gap():
    prov, sim, clock = _fifo_provider(375.0)
    stall = 0.40  # 150 samples: far more than the 42 frames the FIFO holds
    with prov:
        before = _take(prov, 600)
        clock.t += stall  # consumer (host) stalls
        after = _take(prov, 600)
    assert prov.stats.fifo_resets == 1 and sim.fifo_overflows >= 1
    first = after[next(i for i, s in enumerate(after) if "fifo_reset" in s.meta)]
    assert first.meta["fifo_reset"] == "overflow"
    gap = first.t_mono - before[-1].t_mono
    # the samples queued before the overflow are discarded too: everything between the two timestamps is lost
    assert prov.stats.dropped == first.meta["fifo_lost"] == round(gap / P375) - 1
    assert prov.stats.dropped >= int(stall * 375) - 2
    assert gap > 3 * P375  # honest gap: the validator flags it
    issues = _windows_issues(before + after)
    assert any("timestamp_gap" in iss for iss in issues)
    assert not any("timestamp_gap" in iss for iss in _windows_issues(after[after.index(first):]))
    seqs = [s.seq for s in before + after]
    assert seqs == list(range(len(seqs)))  # seq counts delivered samples; losses are in stats.dropped


def test_fifo_overflow_flag_alone_triggers_reset():
    prov, sim, _ = _fifo_provider(375.0)
    with prov:
        _take(prov, 100)
        sim._fifo_overflow = True  # e.g. stream-mode overwrite while the count is below 512
        got = _take(prov, 100)
    assert prov.stats.fifo_resets == 1
    assert any(s.meta.get("fifo_reset") == "overflow" for s in got)


def test_fifo_short_stall_below_depth_loses_nothing():
    prov, _, clock = _fifo_provider(375.0)
    with prov:
        a = _take(prov, 400)
        clock.t += 0.09  # 34 samples < 42 frames
        b = _take(prov, 400)
    assert prov.stats.dropped == 0 and prov.stats.fifo_resets == 0
    assert prov.stats.late == 1  # the drain itself was late, counted
    # spacing stays nominal up to the bounded anchor slew (the stall shifted the host/chip phase)
    np.testing.assert_allclose(np.diff([s.t_mono for s in a + b]), P375, atol=0.05 * P375)


def test_fifo_partial_frame_is_left_for_the_next_drain():
    prov, sim, _ = _fifo_provider(sim_cls=FixedSim)
    counts = []
    orig = sim._read_block

    def spy(reg, n):
        out = orig(reg, n)
        if reg == icm.REG_FIFO_COUNTH:
            counts.append(icm.fifo_count_from_bytes(*out))
        return out

    sim._read_block = spy
    with prov:
        _take(prov, 50)
        sim.split_next_frame = True
        got = _take(prov, 200)
    assert sum(1 for c in counts if c % 12) == 1  # exactly one drain saw the half-written frame
    assert prov.stats.fifo_resets == 0 and prov.stats.dropped == 0
    assert all(s.vector() == pytest.approx(got[0].vector(), abs=0) for s in got)  # no misaligned decode
    np.testing.assert_allclose(np.diff([s.t_mono for s in got]), P375, atol=1e-9)


def test_fifo_lost_alignment_is_reset_not_decoded():
    prov, sim, clock = _fifo_provider(sim_cls=FixedSim)
    with prov:
        _take(prov, 50)
        clock.t += 4 * P375
        sim._fifo_advance()
        assert len(sim.fifo) >= 36
        del sim.fifo[:5]  # frame boundary lost (e.g. an interrupted transfer)
        got = _take(prov, 200)
    assert prov.stats.fifo_resets == 1
    assert any(s.meta.get("fifo_reset") == "misaligned" for s in got)
    assert all(s.vector() == pytest.approx(got[0].vector(), abs=0) for s in got)  # never a shifted frame


def test_fifo_burst_size_is_bounded():
    prov, sim, clock = _fifo_provider(375.0, fifo_max_burst_frames=5)
    with prov:
        _take(prov, 100)
        clock.t += 0.1  # ~37 frames queued -> several bursts in one drain
        _take(prov, 200)
    assert sim.fifo_read_sizes and max(sim.fifo_read_sizes) <= 5 * 12
    assert all(n % 12 == 0 for n in sim.fifo_read_sizes)
    assert prov.stats.dropped == 0 and prov.stats.fifo_resets == 0
    prov, sim, clock = _fifo_provider(375.0)  # default: one transfer of at most 42 frames (505 bytes)
    with prov:
        _take(prov, 100)
        clock.t += 0.1
        _take(prov, 200)
    assert max(sim.fifo_read_sizes) <= icm.FIFO_MAX_FRAMES * 12 < 4096
    assert max(sim.fifo_read_sizes) > 12 * 8  # the backlog was read in one burst


def test_fifo_read_error_resets_and_recovers():
    prov, sim, _ = _fifo_provider(375.0)
    with prov:
        a = _take(prov, 100)
        sim.fifo_fail_reads = 1  # pops half a burst, then fails
        b = _take(prov, 200)
    assert prov.stats.read_errors == 1 and prov.stats.fifo_resets == 1
    first = next(s for s in b if "fifo_reset" in s.meta)
    assert first.meta["fifo_reset"] == "read_error" and first.meta["fifo_lost"] >= 1
    t = [s.t_mono for s in a + b]
    assert all(t1 > t0 for t0, t1 in zip(t, t[1:]))


def test_fifo_persistent_errors_are_fatal():
    prov, sim, _ = _fifo_provider(375.0, max_consecutive_errors=3)
    with prov:
        _take(prov, 10)
        sim.fifo_fail_reads = 100
        with pytest.raises(SensorError, match="consecutive FIFO"):
            _take(prov, 500)
    assert prov.stats.read_errors == 3


def test_fifo_implausible_count_and_stalled_fifo_are_errors():
    prov, sim, _ = _fifo_provider(375.0, max_consecutive_errors=2)
    with prov:
        _take(prov, 10)
        orig = sim._read_block

        def dead_high(reg, n):  # bus floating high: FIFO_COUNT reads 0x1FFF
            return b"\xff" * n if reg == icm.REG_FIFO_COUNTH else orig(reg, n)

        sim._read_block = dead_high
        with pytest.raises(SensorError):
            _take(prov, 100)
    prov, sim, _ = _fifo_provider(375.0, max_consecutive_errors=2)
    with prov:
        _take(prov, 10)
        sim.regs[0][icm.REG_FIFO_EN_2] = 0  # chip stops queueing (e.g. it reset itself)
        with pytest.raises(SensorError, match="not filling"):
            _take(prov, 100)
    assert prov.stats.read_errors == 2


def test_fifo_stats_reach_sensor_stats_of():
    from tiny_aero.runtime import ThreadedSource, sensor_stats_of

    prov, _, clock = _fifo_provider(375.0)
    with prov:
        _take(prov, 100)
        clock.t += 0.3
        _take(prov, 100)
    st = sensor_stats_of(ThreadedSource(prov))
    assert st["fifo_resets"] == 1 and st["dropped"] == prov.stats.dropped > 0


def test_fifo_default_simulator_rate_follows_divider():
    # without odr_hz the simulator's FIFO ticks at 1125 / (1 + GYRO_SMPLRT_DIV), as the CLI dry run uses it
    prov, _, _ = _fifo_provider(None, sample_rate_div=10)
    with prov:
        got = _take(prov, 300)
    np.testing.assert_allclose(np.diff([s.t_mono for s in got]), 1 / icm.odr_hz(10), rtol=1e-9)


# --------------------------------------------------------------------------- read-mode plumbing (CLI / service)
def test_cli_read_mode_resolution(monkeypatch, capsys):
    import types

    from tiny_aero import cli

    monkeypatch.delenv(cli.IMU_READ_MODE_ENV, raising=False)
    assert cli.imu_read_mode(types.SimpleNamespace()) == "poll"
    monkeypatch.setenv(cli.IMU_READ_MODE_ENV, "fifo")
    assert cli.imu_read_mode(types.SimpleNamespace(imu_read_mode=None)) == "fifo"
    assert cli.imu_read_mode(types.SimpleNamespace(imu_read_mode="poll")) == "poll"  # flag beats env
    monkeypatch.setenv(cli.IMU_READ_MODE_ENV, "dma")
    with pytest.raises(SystemExit):
        cli.imu_read_mode(types.SimpleNamespace())

    monkeypatch.setenv("TINY_AERO_DRY_RUN", "1")
    a = types.SimpleNamespace(device="/dev/null", spi_hz=1_000_000, imu_read_mode="fifo")
    prov = cli.make_live_source(375.0, a)
    assert prov.config.read_mode == "fifo" and prov.source_id.startswith(cli.DRY_RUN_PREFIX)
    with prov:  # the dry-run simulator serves the FIFO too
        assert prov.read() is not None
    assert "fifo" in capsys.readouterr().err
    # a self-test stimulus run falls back to poll, with a warning
    prov = cli.make_live_source(375.0, a, stimulus=types.SimpleNamespace())
    assert prov.config.read_mode == "poll"
    assert "needs the polled read mode" in capsys.readouterr().err


def test_cli_parsers_accept_read_mode():
    from tiny_aero import cli

    ap = cli.build_parser()
    for argv in (["live", "--imu-read-mode", "fifo"], ["record", "--out", "x.csv", "--imu-read-mode", "fifo"],
                 ["learn", "--imu-read-mode", "fifo"]):
        assert ap.parse_args(argv).imu_read_mode == "fifo"
    assert ap.parse_args(["live"]).imu_read_mode is None
    with pytest.raises(SystemExit):
        ap.parse_args(["live", "--imu-read-mode", "dma"])


def test_service_config_read_mode(tmp_path):
    import json as _json

    from tiny_aero.service import ConfigError, load_config

    assert load_config(None)["imu_read_mode"] == "poll"
    f = tmp_path / "c.json"
    f.write_text(_json.dumps({"imu_read_mode": "fifo"}))
    assert load_config(str(f))["imu_read_mode"] == "fifo"
    f.write_text(_json.dumps({"imu_read_mode": "dma"}))
    with pytest.raises(ConfigError, match="imu_read_mode"):
        load_config(str(f))


def test_fifo_survives_host_jitter_that_makes_poll_mode_lose_samples():
    """Simulated host scheduling: every wait overshoots (exponential, mean 2 ms) and 1 % of waits stall
    20-80 ms. A model of the O1 soak finding (benchmarks/o1_2026-12-11/README.md §9), not a board measurement."""
    import random

    def run(mode):
        rng = random.Random(0)
        clock = SimClock()

        def jittery_sleep(dt):
            extra = rng.expovariate(1 / 0.002) + (rng.uniform(0.02, 0.08) if rng.random() < 0.01 else 0.0)
            clock.sleep(dt + extra)

        sim = SimIcm20948(clock, seed=1, odr_hz=375.0)
        prov = Icm20948Provider(Icm20948Config(read_mode=mode), transport=sim, clock=clock, sleep=jittery_sleep,
                                settle_sleep=clock.sleep)
        with prov:
            got = _take(prov, 375 * 30)
        return prov.stats, _windows_issues(got)

    st_fifo, iss_fifo = run("fifo")
    assert st_fifo.dropped == 0 and st_fifo.fifo_resets == 0
    assert not any({"timestamp_gap", "excessive_jitter", "out_of_order_or_duplicate"} & i for i in iss_fifo)
    st_poll, iss_poll = run("poll")
    assert st_poll.dropped > 0 and any("timestamp_gap" in i for i in iss_poll)


class WideFrameSim(SimIcm20948):
    """Chip whose FIFO frame is 13 bytes instead of the assumed 12 (layout differs from the driver's assumption)."""

    def _fifo_push(self, data: bytes) -> None:
        if len(data) == icm.FIFO_FRAME_LEN:
            data = data + b"\x00"
        super()._fifo_push(data)


def test_fifo_persistently_wrong_frame_size_is_fatal_not_a_silent_hang():
    prov, _, clock = _fifo_provider(375.0, sim_cls=WideFrameSim, max_consecutive_errors=5)
    t0 = clock.t
    with prov:
        with pytest.raises(SensorError, match="without a sample"):
            _take(prov, 10)
    assert prov.stats.samples == 0 and prov.stats.fifo_resets == 5
    assert clock.t - t0 < 5.0  # fails within seconds, not after an unbounded loop


def test_fifo_occasional_overflow_does_not_accumulate_toward_the_error_limit():
    prov, _, clock = _fifo_provider(375.0, max_consecutive_errors=2)
    with prov:
        for _ in range(4):
            _take(prov, 200)
            clock.t += 0.40  # stall: overflow + reset, then samples again
        _take(prov, 200)
    assert prov.stats.fifo_resets == 4


def test_fifo_fast_chip_timeline_stays_bounded_to_the_clock():
    prov, _, clock = _fifo_provider(390.0)  # about 4 % fast: beyond FIFO_MAX_RATE_ERROR
    ahead = []
    got = []
    t0 = clock.t
    with prov:
        while clock.t - t0 < 60.0:
            s = prov.read()
            got.append(s)
            ahead.append(s.t_mono - clock.t)
    t = np.array([s.t_mono for s in got])
    dt = np.diff(t)
    assert (dt > 0).all() and dt.min() >= 0.5 * P375 - 1e-9
    assert max(ahead) < (icm.FIFO_REANCHOR_PERIODS + 2) * P375  # bounded, not growing for 60 s
    assert prov.stats.timestamp_reanchors > 0
    assert prov.stats.timestamp_reanchors == sum("timestamp_reanchor" in s.meta for s in got)
    assert prov.stats.fifo_resets == 0 and prov.stats.dropped == 0
