import numpy as np
import pytest

from training.fault_isolation import (
    FORBIDDEN_FLIGHTS,
    MOTORS,
    SPLITS_USED,
    ForbiddenFlightError,
    axial_diff_deg,
    axial_mean_deg,
    band_spectra,
    check_flights_allowed,
    classical_features,
    cross_feature_names,
    cross_features,
    inner_split,
    make_folds,
    motor_label,
    motor_labels,
    principal_angle,
    select_fault_windows,
)

USED = [f"FAULT_{m}_{s}" for m in MOTORS for s in (5, 10)]


def test_forbidden_flights_are_rejected():
    assert FORBIDDEN_FLIGHTS == {"NO_FAULT5", "NO_FAULT6", "FAULT_M4_5", "FAULT_M4_10"}
    assert "test" not in SPLITS_USED
    check_flights_allowed(USED + ["NO_FAULT1"])
    for f in FORBIDDEN_FLIGHTS:
        with pytest.raises(ForbiddenFlightError):
            check_flights_allowed(USED + [f])
        with pytest.raises(ForbiddenFlightError):
            motor_label(f)
        with pytest.raises(ForbiddenFlightError):
            make_folds(USED + [f])


def test_select_refuses_split_containing_test_flight():
    x = np.zeros((2, 128, 6), np.float32)
    meta = [{"flight": "FAULT_M1_5", "t0": 0.0, "imu": 0}, {"flight": "FAULT_M4_5", "t0": 0.0, "imu": 0}]
    with pytest.raises(ForbiddenFlightError):
        select_fault_windows(x, np.array([1, 1]), np.array(["FAULT_M1_5", "FAULT_M4_5"]), meta)


def test_label_mapping():
    assert MOTORS == ("M1", "M2", "M3", "M5", "M6")
    assert motor_label("FAULT_M1_5") == 0
    assert motor_label("FAULT_M2_10") == 1
    assert motor_label("FAULT_M3_5") == 2
    assert motor_label("FAULT_M5_10") == 3
    assert motor_label("FAULT_M6_5") == 4
    assert motor_labels(["FAULT_M6_10", "FAULT_M1_10"]).tolist() == [4, 0]
    for bad in ("NO_FAULT1", "FAULT_M1_7", "FAULT_M7_5", "foo", "FAULT_M1"):
        with pytest.raises(ValueError):
            motor_label(bad)


def test_select_keeps_only_real_vibration_windows_of_used_motors():
    g = np.array(["FAULT_M1_5", "FAULT_M1_5", "NO_FAULT1", "FAULT_M3_10", "FAULT_M3_10"])
    y = np.array([1, 2, 0, 1, 0])
    x = np.arange(len(g) * 128 * 6, dtype=np.float32).reshape(len(g), 128, 6)
    meta = [{"flight": f, "t0": float(i), "imu": i % 3} for i, f in enumerate(g)]
    d = select_fault_windows(x, y, g, meta)
    assert d["flight"].tolist() == ["FAULT_M1_5", "FAULT_M3_10"]
    assert d["label"].tolist() == [0, 2]
    assert d["t0"].tolist() == [0.0, 3.0]
    np.testing.assert_array_equal(d["x"][1], x[3])


def test_folds_are_cross_severity_and_disjoint():
    folds = make_folds(USED)
    assert set(folds) == {"A", "B"}
    assert all(f.endswith("_5") for f in folds["A"]["train"])
    assert all(f.endswith("_10") for f in folds["A"]["eval"])
    assert folds["B"]["train"] == folds["A"]["eval"]
    assert folds["B"]["eval"] == folds["A"]["train"]
    for f in folds.values():
        assert not set(f["train"]) & set(f["eval"])
        assert len(f["train"]) == len(f["eval"]) == 5
        assert sorted(motor_label(x) for x in f["train"]) == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError):
        make_folds(USED[:-1])  # a motor missing in one fold


def test_inner_split_is_time_ordered_disjoint_and_purged():
    window_s, step = 128 / 375.0, 64 / 375.0
    flights, t0 = [], []
    for f, n in (("FAULT_M1_5", 50), ("FAULT_M2_5", 31)):
        for imu in range(3):  # same t0 for every IMU
            flights += [f] * n
            t0 += list(10.0 + step * np.arange(n))
    flights, t0 = np.array(flights), np.array(t0)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(t0))  # order must not matter
    tr, va, cuts = inner_split(flights[perm], t0[perm], window_s)
    flights, t0 = flights[perm], t0[perm]
    assert not np.any(tr & va)
    for f in np.unique(flights):
        m = flights == f
        assert t0[m & tr].max() + window_s <= t0[m & va].min() + 1e-9  # no time overlap
        n_unique = len(np.unique(t0[m]))
        assert len(np.unique(t0[m & va])) == int(np.ceil(0.2 * n_unique))
        assert np.all(t0[m & va] >= cuts[f])
    assert (~tr & ~va).sum() == 2 * 3  # one purged overlapping window per flight and IMU


def test_principal_angle_recovers_vibration_direction():
    fs, n = 375.0, 128
    t = np.arange(n) / fs
    xs = []
    for deg in (0.0, 30.0, 90.0, -60.0):
        s = np.sin(2 * np.pi * 120.0 * t)
        w = np.zeros((n, 6))
        w[:, 0] = np.cos(np.radians(deg)) * s
        w[:, 1] = np.sin(np.radians(deg)) * s
        w[:, 2] = 9.81
        xs.append(w)
    ang, aniso = principal_angle(band_spectra(np.stack(xs), fs, (95.0, 140.0)), 0, 1)
    for got, want in zip(ang, (0.0, 30.0, 90.0, -60.0)):
        assert axial_diff_deg(got, want) < 1.0
    assert np.all(aniso > 0.99)


def test_axial_helpers():
    assert axial_diff_deg(90.0, -90.0) == 0.0
    assert axial_diff_deg(10.0, 170.0) == pytest.approx(20.0)
    m, r = axial_mean_deg(np.array([85.0, -85.0]))
    assert axial_diff_deg(m, 90.0) < 1e-6 and r > 0.98


def test_feature_shapes():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(4, 128, 6))
    assert cross_features(x).shape == (4, len(cross_feature_names()))
    assert classical_features(x).shape == (4, 32 + len(cross_feature_names()))
    assert np.all(np.isfinite(classical_features(x)))
