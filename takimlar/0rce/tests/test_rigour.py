"""ADR-0020 helpers: exact intervals, macro F1 semantics, block bootstrap, alarm detectors, stress generators."""

import numpy as np
import pytest

pytest.importorskip("scipy")

from tiny_aero.metrics import classification_report  # noqa: E402
from training.rigour_common import (FOLDS, TEST_FLIGHTS, assert_no_test, block_bootstrap, block_ids,  # noqa: E402
                                    clopper_pearson_ci, fold_heldout, macro_f1, poisson_exact_ci, real_f1_2class,
                                    wilson_ci)


def test_poisson_exact_matches_known_values():
    lo, hi = poisson_exact_ci(3)
    assert lo == pytest.approx(0.6187, abs=1e-3) and hi == pytest.approx(8.7673, abs=1e-3)
    assert poisson_exact_ci(0)[0] == 0.0 and poisson_exact_ci(0)[1] == pytest.approx(3.6889, abs=1e-3)


def test_wilson_and_clopper_pearson():
    lo, hi = wilson_ci(4, 4)
    assert lo == pytest.approx(0.5101, abs=1e-3) and hi == 1.0
    lo, hi = clopper_pearson_ci(4, 4)
    assert lo == pytest.approx(0.3976, abs=1e-3) and hi == 1.0
    lo, hi = wilson_ci(50, 100)
    assert lo < 0.5 < hi and hi - 0.5 == pytest.approx(0.5 - lo)


def test_macro_f1_matches_runtime_report():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    p = np.where(rng.random(300) < 0.8, y, rng.integers(0, 3, 300))
    rep = classification_report(y.tolist(), p.tolist(), ["a", "b", "c"])
    assert macro_f1(y, p) == pytest.approx(rep["macro_f1"])
    # one 'impact' prediction on real data: official definition averages an impact F1 of 0, the 2-class view not
    y2 = np.array([0, 0, 1, 1])
    p2 = np.array([0, 0, 1, 2])
    assert macro_f1(y2, p2) == pytest.approx((1.0 + 2 / 3 + 0.0) / 3)
    assert real_f1_2class(y2, p2) == pytest.approx((1.0 + 2 / 3) / 2)


def test_block_bootstrap_is_deterministic_and_brackets_point():
    rng = np.random.default_rng(1)
    n = 600
    g = np.repeat(np.array(["A", "B", "C"]), n // 3)
    t0 = np.tile(np.arange(n // 3) * 0.17, 3)
    y = np.where(g == "A", 0, 1)
    p = np.where(rng.random(n) < 0.85, y, 1 - y)
    blk = block_ids(g, t0)
    r1 = block_bootstrap(y, p, g, blk, n_boot=200)
    r2 = block_bootstrap(y, p, g, blk, n_boot=200)
    assert r1 == r2
    assert r1["ci95"][0] <= r1["point"] <= r1["ci95"][1]


def test_folds_never_include_test_flights():
    for f in FOLDS:
        assert_no_test(fold_heldout(f))
    with pytest.raises(RuntimeError):
        assert_no_test(["NO_FAULT1", TEST_FLIGHTS[0]])
    assert fold_heldout("M3") == ["NO_FAULT4", "FAULT_M3_5", "FAULT_M3_10"]


def test_cusum_and_ewma_flags():
    from training.alarm_oof import episodes, flags_cusum, flags_ewma

    z = np.array([-6.0] * 10 + [3.0] * 5 + [-6.0] * 10)
    f = flags_cusum(z, kappa=0.0, h=8.0)
    assert not f[:10].any() and f[12] and not f[-1]  # 3+3+3 >= 8 at the third positive window
    assert episodes(f) == 1
    e = flags_ewma(z, lam=0.5, c=0.0)
    assert not e[:10].any() and e[11] and not e[-1]
    assert episodes(np.array([True, False, True, True])) == 2


def test_baseline_debounce_and_cusum():
    from training.baseline_threshold import cusum, debounce

    eps, flags, first = debounce([False, True, True, None, True, True, False, False, False, False], k=4)
    assert eps == 1 and first == 5 and flags[-1] is False
    eps, _, first = cusum([0.0, 3.0, 3.0, None, -10.0], kappa=0.5, h=5.0)
    assert eps == 1 and first == 2


def test_stress_waveforms_are_out_of_family_and_bounded():
    from training.impact_stress import FAMILIES, inject_wave

    x = np.zeros((128, 6), np.float32)
    for name, fn in FAMILIES.items():
        y = inject_wave(x, np.random.default_rng(0), 375.0, fn)
        assert np.isfinite(y).all() and np.abs(y[:, :3]).max() > 0, name
    small = inject_wave(x, np.random.default_rng(0), 375.0, FAMILIES["triangle"], amp_g=0.2, scale_gyro=True)
    big = inject_wave(x, np.random.default_rng(0), 375.0, FAMILIES["triangle"], amp_g=2.0, scale_gyro=True)
    assert np.abs(big).max() == pytest.approx(10 * np.abs(small).max(), rel=1e-3)


def test_dlpf_chain_shapes_and_attenuation():
    from training.dlpf_sweep import chain

    t = np.arange(128) / 375.0
    x = np.zeros((2, 128, 6), np.float32)
    x[:, :, 0] = np.sin(2 * np.pi * 60 * t)  # 60 Hz tone, well above a 5.7 Hz DLPF
    wide = chain(x, 246.0, 196.6, np.random.default_rng(0))
    narrow = chain(x, 5.7, 5.7, np.random.default_rng(0))
    assert wide.shape == x.shape and narrow.shape == x.shape
    assert np.std(narrow[:, 32:, 0]) < 0.2 * np.std(wide[:, 32:, 0])
