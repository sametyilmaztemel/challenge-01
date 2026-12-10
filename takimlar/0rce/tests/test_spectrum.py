import json
import time

import numpy as np

from tiny_aero.sensors.synthetic import SyntheticProvider
from tiny_aero.spectrum import window_spectrum

FS = 375.0


def _t(n=128):
    return np.arange(n) / FS


def test_sine_peaks_in_right_bin():
    x = np.zeros((128, 6))
    x[:, 2] = 9.81 + 3.0 * np.sin(2 * np.pi * 104.0 * _t())
    x[:, 4] = 0.2 * np.sin(2 * np.pi * 40.0 * _t())
    r = window_spectrum(x, FS)
    edges = r["freq_edges"]
    assert len(edges) == 49 and edges[0] == 0.0 and edges[-1] == 187.5
    assert len(r["accel"]) == len(r["gyro"]) == 48
    b = int(np.argmax(r["accel"]))
    assert edges[b] - 4 <= 104.0 <= edges[b + 1] + 4
    bg = int(np.argmax(r["gyro"]))
    assert edges[bg] - 4 <= 40.0 <= edges[bg + 1] + 4
    assert abs(r["dominant_hz_accel"] - 104.0) <= 3.0
    assert abs(r["dominant_hz_gyro"] - 40.0) <= 3.0


def test_json_safe_and_dc_removed():
    x = np.zeros((128, 6))
    x[:, 2] = 9.81  # pure gravity: no AC energy, no dominant garbage
    r = window_spectrum(x, FS)
    s = json.dumps(r, allow_nan=False)
    assert json.loads(s)["accel"] == r["accel"]
    assert max(r["accel"]) < -9
    r2 = window_spectrum(np.random.default_rng(0).normal(size=(128, 6)), FS, n_bins=24)
    assert len(r2["accel"]) == 24 and all(isinstance(v, float) for v in r2["gyro"])
    json.dumps(r2, allow_nan=False)


def test_cheap():
    x = np.random.default_rng(1).normal(size=(128, 6))
    window_spectrum(x, FS)
    t0 = time.perf_counter()
    for _ in range(200):
        window_spectrum(x, FS)
    assert (time.perf_counter() - t0) / 200 < 2e-3  # generous CI bound; ~0.1 ms on a dev Mac


def test_synthetic_vibration_dominant():
    p = SyntheticProvider(mode="vibration", rate_hz=FS, n_samples=128, event_start_s=0.0, vib_freq_hz=60.0)
    with p:
        rows = [[s.ax, s.ay, s.az, s.gx, s.gy, s.gz] for s in p]
    r = window_spectrum(np.array(rows), FS)
    assert abs(r["dominant_hz_accel"] - 60.0) <= 3.0
