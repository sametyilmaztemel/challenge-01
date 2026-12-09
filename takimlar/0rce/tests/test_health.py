"""Tests for the health index / early warning / gyro bias tracker (synthetic, deterministic)."""

import json
import math

import numpy as np

from tiny_aero.health import HealthConfig, HealthTracker

FS = 375.0
STRIDE_S = 32 / FS
CLASSES = ("normal", "abnormal_vibration", "impact_or_shock")


def _result(t, p_anom, valid=True, issues=None, predicted=None, split=0.8):
    p_anom = float(min(1.0, max(0.0, p_anom)))
    probs = {"normal": 1.0 - p_anom, "abnormal_vibration": split * p_anom,
             "impact_or_shock": (1.0 - split) * p_anom}
    if predicted is None:
        predicted = max(probs, key=probs.get)
    return {"t_mono": t, "predicted": predicted, "probs": probs, "valid": valid,
            "issues": list(issues or []), "latency_ms": 5.0}


def _idle_result(t):
    return {"t_mono": t, "predicted": "idle", "probs": {}, "valid": True, "issues": [], "latency_ms": 0.1}


def simulate_ramp(cfg=None, dt=STRIDE_S, warmup_s=60.0, ramp_s=180.0, p_end=0.6, noise=0.05, seed=0):
    """Normal for warmup_s, then the mean P(anomaly) ramps linearly 0 -> p_end over ramp_s.

    Returns dict with t_warn (first EARLY_WARNING), t_mean_05 (mean P(anomaly) crosses 0.5) and
    t_persist (first time >= persist_count consecutive windows are predicted anomalous, i.e. when
    the event FSM would latch ANOMALY)."""
    rng = np.random.default_rng(seed)
    tr = HealthTracker(cfg)
    t_warn = t_persist = None
    reason = ""
    n = int((warmup_s + ramp_s + 30.0) / dt)
    for i in range(n):
        t = i * dt
        mean_p = p_end * min(1.0, max(0.0, (t - warmup_s) / ramp_s))
        p = mean_p + noise * rng.standard_normal()
        tr.update(_result(t, p))
        if t_warn is None and tr.early_warning:
            t_warn, reason = t, tr.reason
        if t_persist is None and tr.anomaly_persistent:
            t_persist = t
    return {"t_warn": t_warn, "t_mean_05": warmup_s + ramp_s * 0.5 / p_end, "t_persist": t_persist,
            "reason": reason, "tracker": tr}


def test_steady_normal_high_health_no_warning():
    tr = HealthTracker()
    rng = np.random.default_rng(1)
    for i in range(int(300 / STRIDE_S)):
        tr.update(_result(i * STRIDE_S, abs(0.01 * rng.standard_normal())))
        assert not tr.early_warning
    s = tr.snapshot()
    assert s["health_index"] > 98.0
    assert s["sensor_health"] > 99.9
    assert abs(s["slope_per_min"]) < 1.0
    json.dumps(s, allow_nan=False)


def test_gradual_ramp_raises_early_warning_before_mean_crosses_half():
    r = simulate_ramp()
    assert r["t_warn"] is not None
    assert r["t_warn"] < r["t_mean_05"]
    # earlier than the point at which per-window predictions become persistently anomalous
    assert r["t_persist"] is None or r["t_warn"] < r["t_persist"]
    assert "contributor abnormal_vibration" in r["reason"]
    assert r["t_warn"] > 60.0  # not during the healthy warm-up


def test_level_rule_alone_also_warns_before_half():
    cfg = HealthConfig(slope_k=1e9)  # disable the trend rule
    r = simulate_ramp(cfg)
    assert r["t_warn"] is not None and r["t_warn"] < r["t_mean_05"]
    assert r["reason"].startswith("H ")


def test_single_anomaly_window_does_not_warn():
    for dt in (STRIDE_S, 1.0):  # also with a slow 1 Hz window rate (larger EWMA step)
        tr = HealthTracker()
        n = int(120 / dt)
        for i in range(n):
            p = 0.99 if i == n // 2 else 0.0
            pred = "impact_or_shock" if i == n // 2 else None
            tr.update(_result(i * dt, p, predicted=pred, split=0.0))
            assert not tr.early_warning, (dt, i, tr.snapshot())


def test_invalid_windows_lower_sensor_health_not_health_index():
    tr = HealthTracker()
    t = 0.0
    for _ in range(int(30 / STRIDE_S)):
        tr.update(_result(t, 0.0))
        t += STRIDE_S
    h0 = tr.health_index
    for _ in range(int(20 / STRIDE_S)):
        tr.update(_result(t, 0.9, valid=False, issues=["frozen_gyro"]))
        t += STRIDE_S
    s = tr.snapshot()
    assert s["health_index"] == h0
    assert s["sensor_health"] < 20.0  # 2 tau of invalid data -> ~13.5
    assert not s["early_warning"]
    # soft issues: valid window, S drops toward 70, H unaffected
    tr2 = HealthTracker()
    for i in range(int(120 / STRIDE_S)):
        tr2.update(_result(i * STRIDE_S, 0.0, issues=["saturation"]))
    assert abs(tr2.sensor_health - 70.0) < 0.5
    assert tr2.health_index > 99.9


def test_idle_windows_keep_health():
    tr = HealthTracker()
    for i in range(int(200 / STRIDE_S)):
        tr.update(_idle_result(i * STRIDE_S))
    s = tr.snapshot()
    assert s["health_index"] == 100.0 and not s["early_warning"] and s["n_idle"] == s["n_windows"]


def _idle_window(rng, bias_rad, n=128, sigma=0.005):
    x = np.zeros((n, 6))
    x[:, 2] = 9.80665
    x[:, :3] += 0.01 * rng.standard_normal((n, 3))
    x[:, 3:] = np.asarray(bias_rad) + sigma * rng.standard_normal((n, 3))
    return x


def test_gyro_no_bias_no_flag():
    rng = np.random.default_rng(2)
    tr = HealthTracker()
    for i in range(int(300 / STRIDE_S)):
        tr.update(_idle_result(i * STRIDE_S), x=_idle_window(rng, [0, 0, 0]), is_idle=True)
    s = tr.snapshot()
    assert s["sensor_flags"] == []
    assert s["gyro_bias_norm_dps"] < 0.05
    assert s["gyro_drift_valid"] and s["gyro_drift_dps_per_min"] < 0.05


def test_gyro_bias_step_detected_with_magnitude():
    rng = np.random.default_rng(3)
    tr = HealthTracker()
    step_dps = 2.0
    flagged_at = None
    for i in range(int(180 / STRIDE_S)):
        t = i * STRIDE_S
        b = [math.radians(step_dps) if t >= 60.0 else 0.0, 0.0, 0.0]
        ev = tr.update(_idle_result(t), x=_idle_window(rng, b), is_idle=True)
        if ev and flagged_at is None and t >= 60.0:
            flagged_at = t
    s = tr.snapshot()
    assert "gyro_bias_drift" in s["sensor_flags"]
    assert abs(s["gyro_bias_dps"][0] - step_dps) < 0.05 * step_dps
    assert abs(s["gyro_bias_dps"][1]) < 0.05 and abs(s["gyro_bias_dps"][2]) < 0.05
    assert abs(s["gyro_bias_norm_dps"] - step_dps) < 0.05 * step_dps
    assert flagged_at is not None and flagged_at - 60.0 < 10.0  # EWMA(5 s) crosses 1 deg/s at ~3.5 s


def test_gyro_linear_drift_detected_with_magnitude():
    rng = np.random.default_rng(4)
    tr = HealthTracker()
    rate_dpm = 0.8  # deg/s per minute on z: below the bias limit for the first 75 s
    first_flag = None
    for i in range(int(240 / STRIDE_S)):
        t = i * STRIDE_S
        b = [0.0, 0.0, math.radians(rate_dpm * t / 60.0)]
        tr.update(_idle_result(t), x=_idle_window(rng, b), is_idle=True)
        if first_flag is None and tr.gyro_flag:
            first_flag = (t, tr.gyro_reason)
    s = tr.snapshot()
    assert s["gyro_drift_valid"]
    assert abs(s["gyro_drift_dps_per_min"] - rate_dpm) < 0.05 * rate_dpm
    assert abs(s["gyro_drift_axis_dps_per_min"][2] - rate_dpm) < 0.05 * rate_dpm
    # flagged by the drift rule (at the earliest once 30 s of history exist), before |bias| > 1 deg/s
    assert first_flag is not None and first_flag[0] < 60.0 and "drift" in first_flag[1]
    # bias estimate tracks the ramp (EWMA lag = rate * tau = 0.8/60*5 deg/s)
    expected = rate_dpm * (240.0 - STRIDE_S) / 60.0 - rate_dpm / 60.0 * 5.0
    assert abs(s["gyro_bias_dps"][2] - expected) < 0.05


def test_memory_bounded_after_1e5_updates():
    rng = np.random.default_rng(5)
    tr = HealthTracker()
    x = _idle_window(rng, [0.001, 0, 0])
    for i in range(100_000):
        t = i * STRIDE_S
        if i % 10 == 0:
            tr.update(_idle_result(t), x=x, is_idle=True)
        else:
            tr.update(_result(t, 0.1 * (i % 7) / 7))
    c = tr.cfg
    assert len(tr._h_hist.buf) <= c.trend_points + 2
    assert len(tr._g_hist.buf) <= c.drift_points + 2
    assert len(tr._class_ewma) == len(CLASSES)
    assert tr.snapshot()["n_windows"] == 100_000


def test_time_based_ewma_independent_of_window_rate():
    def run(dt):
        tr = HealthTracker()
        out = {}
        for i in range(int(60 / dt) + 1):
            t = i * dt
            tr.update(_result(t, 0.5 if t >= 10.0 else 0.0))
            for probe in (15.0, 20.0, 40.0):
                if probe not in out and t >= probe - 1e-9:
                    out[probe] = tr.health_index
        return out

    a, b = run(STRIDE_S), run(2 * STRIDE_S)
    for probe in a:
        assert abs(a[probe] - b[probe]) < 0.5, (probe, a[probe], b[probe])
    # and both follow the continuous-time step response 100 - 50 (1 - exp(-(t - 10) / tau))
    assert abs(a[20.0] - (100 - 50 * (1 - math.exp(-1.0)))) < 0.5
    # the ramp early-warning time is also stride independent (within one coarse stride + noise)
    r1, r2 = simulate_ramp(dt=STRIDE_S), simulate_ramp(dt=4 * STRIDE_S)
    assert abs(r1["t_warn"] - r2["t_warn"]) < 3.0


def test_warning_clears_with_hysteresis():
    tr = HealthTracker()
    t = 0.0
    seq = [(60, 0.0), (60, 0.35), (120, 0.0)]
    raised = cleared = None
    for dur, p in seq:
        for _ in range(int(dur / STRIDE_S)):
            ev = tr.update(_result(t, p))
            if ev and ev["state"] == "EARLY_WARNING" and raised is None:
                raised = t
            if ev and ev["state"] == "OK":
                cleared = t
            t += STRIDE_S
    assert raised is not None and cleared is not None and cleared > raised
    assert not tr.early_warning
