import math

import numpy as np
import pytest

from tiny_aero.calibration import (
    apply_temperature, brier, calibration_summary, ece, fit_temperature, nll, nll_from_logits, reliability_bins,
)


def _sample_calibrated(n=200_000, c=3, seed=0, scale=2.0):
    """Labels drawn from the predicted distribution itself -> perfectly calibrated in expectation."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(0.0, scale, size=(n, c))
    p = apply_temperature(logits, 1.0)
    u = rng.random(n)
    y = (u[:, None] > np.cumsum(p, axis=1)).sum(axis=1)
    return logits, np.minimum(y, c - 1)


def test_apply_temperature_rows_sum_to_one_and_argmax_invariant():
    rng = np.random.default_rng(1)
    z = rng.normal(0, 5, size=(500, 4))
    for t in (0.05, 0.3, 1.0, 2.5, 20.0):
        p = apply_temperature(z, t)
        assert np.allclose(p.sum(1), 1.0)
        assert np.array_equal(p.argmax(1), z.argmax(1))
    # larger T -> flatter distribution
    assert apply_temperature(z, 3.0).max(1).mean() < apply_temperature(z, 1.0).max(1).mean()


def test_apply_temperature_rejects_bad_t_and_is_stable():
    with pytest.raises(ValueError):
        apply_temperature(np.zeros((1, 3)), 0.0)
    with pytest.raises(ValueError):
        apply_temperature(np.zeros((1, 3)), float("nan"))
    p = apply_temperature(np.array([[1000.0, 0.0, -1000.0]]), 0.05)
    assert np.all(np.isfinite(p)) and p[0, 0] == pytest.approx(1.0)


def test_ece_near_zero_for_calibrated_probs():
    z, y = _sample_calibrated()
    assert ece(apply_temperature(z, 1.0), y) < 0.01


def test_ece_positive_for_overconfident_and_fit_recovers_t_gt_1():
    z, y = _sample_calibrated(n=50_000, seed=2)
    z_over = z * 2.0  # overconfident logits; true T = 2
    p_over = apply_temperature(z_over, 1.0)
    assert ece(p_over, y) > 0.05
    t = fit_temperature(z_over, y)
    assert t > 1.0
    assert t == pytest.approx(2.0, rel=0.05)
    assert ece(apply_temperature(z_over, t), y) < ece(p_over, y)
    assert nll_from_logits(z_over, y, t) <= nll_from_logits(z_over, y, 1.0)


def test_fit_recovers_t_lt_1_for_underconfident():
    z, y = _sample_calibrated(n=50_000, seed=3)
    t = fit_temperature(z * 0.5, y)
    assert t == pytest.approx(0.5, rel=0.05)


def test_ece_known_value_single_bin():
    # all confidences 0.9 (one bin), accuracy 0.5 -> ECE = 0.4
    p = np.array([[0.9, 0.1]] * 4)
    y = np.array([0, 0, 1, 1])
    assert ece(p, y, n_bins=15) == pytest.approx(0.4)
    b = reliability_bins(p, y, n_bins=15)
    assert b["count"].sum() == 4 and b["count"][13] == 4  # 0.9 in (13/15, 14/15]
    assert len(b["edges"]) == 16


def test_brier_and_nll_known_values():
    p = np.array([[1.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.2, 0.3, 0.5]])
    y = np.array([0, 1, 2])
    # per-sample: 0 ; 0.25+0.25 = 0.5 ; 0.04+0.09+0.25 = 0.38
    assert brier(p, y) == pytest.approx((0.0 + 0.5 + 0.38) / 3)
    assert nll(p, y) == pytest.approx(-(math.log(1.0) + math.log(0.5) + math.log(0.5)) / 3)
    u = np.full((2, 3), 1 / 3)
    assert brier(u, np.array([0, 2])) == pytest.approx(2 / 3)
    assert nll(u, np.array([0, 2])) == pytest.approx(math.log(3))


def test_nll_from_logits_matches_nll():
    rng = np.random.default_rng(4)
    z = rng.normal(0, 3, size=(100, 3))
    y = rng.integers(0, 3, size=100)
    for t in (0.5, 1.0, 2.0):
        assert nll_from_logits(z, y, t) == pytest.approx(nll(apply_temperature(z, t), y), rel=1e-9)


def test_summary_and_input_checks():
    s = calibration_summary(np.array([[0.8, 0.2], [0.3, 0.7]]), np.array([0, 0]))
    assert s["n"] == 2 and s["accuracy"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        ece(np.array([[0.5, 0.5]]), np.array([2]))
    with pytest.raises(ValueError):
        brier(np.zeros((2, 2)), np.array([0]))
