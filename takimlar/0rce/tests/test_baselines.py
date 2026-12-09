import numpy as np
import pytest

from training.baselines import (CHANNELS, N_BANDS, N_STATS, STATS, apply_threshold_rule, band_edges_hz,
                                channel_features, extract_features, feature_columns, fit_threshold_rule)

FS = 375.0
W = 128


def col(name):
    return STATS.index(name)


def test_extract_features_shape_and_finite():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, W, 6)).astype(np.float32)
    x[0] = 0.0  # constant window must not produce NaN/inf
    F, names = extract_features(x, FS)
    assert F.shape == (5, len(CHANNELS) * N_STATS)
    assert len(names) == F.shape[1] == len(set(names))
    assert np.isfinite(F).all()
    assert len(feature_columns(names, ["ax", "ay", "az"])) == 3 * N_STATS


def test_extract_features_rejects_bad_shape():
    with pytest.raises(ValueError):
        extract_features(np.zeros((2, W, 3)), FS)


def test_sine_rms_ptp_crest():
    A = 2.5
    t = np.arange(W) / FS
    f0 = FS / W * 10  # integer number of cycles in the window
    s = A * np.sin(2 * np.pi * f0 * t)
    f = channel_features(s[None], FS)[0]
    assert f[col("rms")] == pytest.approx(A / np.sqrt(2), rel=1e-6)
    assert f[col("std")] == pytest.approx(A / np.sqrt(2), rel=1e-6)
    assert f[col("crest")] == pytest.approx(np.sqrt(2), rel=1e-2)
    assert f[col("ptp")] == pytest.approx(2 * A, rel=1e-2)
    assert f[col("kurt")] == pytest.approx(1.5, rel=1e-6)  # kurtosis of a sine
    # all power lands in one band and equals A^2/2 (Parseval)
    bands = np.exp(f[col("band0"):col("band0") + N_BANDS])
    assert bands.sum() == pytest.approx(A ** 2 / 2, rel=1e-6)
    assert f[col("centroid")] == pytest.approx(f0, rel=1e-6)


def test_gaussian_kurtosis_near_3():
    rng = np.random.default_rng(1)
    s = rng.normal(size=(200, W))
    k = channel_features(s, FS)[:, col("kurt")]
    assert k.mean() == pytest.approx(3.0, abs=0.15)


@pytest.mark.parametrize("band", range(N_BANDS))
def test_band_energy_peak_in_right_band(band):
    lo, hi = band_edges_hz(FS, W)[band]
    f0 = (lo + hi) / 2
    f0 = round(f0 / (FS / W)) * (FS / W)  # snap to an FFT bin inside the band
    t = np.arange(W) / FS
    s = 0.7 + np.sin(2 * np.pi * f0 * t)  # DC offset must not leak into band 0
    f = channel_features(s[None], FS)[0]
    bands = f[col("band0"):col("band0") + N_BANDS]
    assert int(np.argmax(bands)) == band


def test_magnitude_channels():
    x = np.zeros((1, W, 6))
    x[0, :, 2] = -9.81
    x[0, :, 3] = 3.0
    x[0, :, 4] = 4.0
    F, names = extract_features(x, FS)
    assert F[0, names.index("acc_mag_rms")] == pytest.approx(9.81)
    assert F[0, names.index("gyr_mag_rms")] == pytest.approx(5.0)


def test_threshold_rule_separates_three_levels():
    rng = np.random.default_rng(2)
    y = np.repeat([0, 1, 2], 100)
    f = np.concatenate([rng.normal(5, 0.1, 100), rng.normal(0, 0.1, 100), rng.normal(10, 0.1, 100)])
    rule = fit_threshold_rule(f, y, 3)
    assert rule["train_balanced_accuracy"] == pytest.approx(1.0)
    assert rule["interval_classes"] == [1, 0, 2]
    assert (apply_threshold_rule(f, rule) == y).all()
    rule2 = fit_threshold_rule(f[:200], y[:200], 2)
    assert rule2["interval_classes"] == [1, 0]
    assert (apply_threshold_rule(f[:200], rule2) == y[:200]).all()
