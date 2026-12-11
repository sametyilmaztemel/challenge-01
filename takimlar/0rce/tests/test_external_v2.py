"""ADR-0019: matched sensor chain, episode/operating-point logic, bands_native features, input
re-standardisation, and a synthetic end-to-end smoke run of the external-validation script (no real data)."""

import json
import zlib

import numpy as np
import pytest

pytest.importorskip("scipy")

from tiny_aero.baseline import (  # noqa: E402
    DeviceBaseline,
    apply_input_standardisation,
    fit_input_standardisation,
    harmonic_ratios,
    make_feature_fn,
    native_bands_feature_fn,
)
from tiny_aero.ood import NoveltyMonitor  # noqa: E402
from training.external import eval_dronepropa_v2 as ev  # noqa: E402

FS = 1000.0


def _gain_db(fc, f, fs=FS, n=20000):
    t = np.arange(n) / fs
    x = np.sin(2 * np.pi * f * t)[:, None]
    y = ev.butter2_lowpass(x, fc, fs)[n // 2:, 0]  # steady state
    return 20 * np.log10(np.sqrt(2) * y.std())


def test_matched_chain_accel_attenuation_at_resample_nyquist():
    assert _gain_db(20.0, 187.5) <= -40.0
    assert abs(_gain_db(20.0, 2.0)) < 0.1  # passband
    assert _gain_db(46.0, 187.5) < -20.0
    assert abs(_gain_db(20.0, 20.0) + 3.0) < 0.2  # -3 dB at the cut-off (Butterworth)


def test_matched_chain_no_gravity_transient_and_channel_split():
    x = np.zeros((2000, 6))
    x[:, 2] = 9.81
    x[:, 3] = np.sin(2 * np.pi * 40 * np.arange(2000) / FS)  # gyro 40 Hz: passes 46 Hz, not 20 Hz
    y = ev.matched_chain(x, FS)
    np.testing.assert_allclose(y[:, 2], 9.81, atol=1e-9)
    assert y[1000:, 3].std() > 0.5 * x[1000:, 3].std()
    x2 = x.copy()
    x2[:, 0] = x[:, 3]
    assert ev.matched_chain(x2, FS)[1000:, 0].std() < 0.4 * x[1000:, 3].std()


def _ref_episodes(stream, tau, k=4):
    nm = NoveltyMonitor(k=k)
    alarm = used = 0
    for s in stream:
        if not np.isfinite(s):
            nm.update(None)
            continue
        nm.update(bool(s > tau))
        used += 1
        alarm += int(nm.active)
    return nm.episodes, alarm, used


@pytest.mark.parametrize("seed", range(8))
def test_episodes_match_novelty_monitor(seed):
    rng = np.random.default_rng(seed)
    s = rng.normal(size=400)
    s[rng.random(400) < 0.1] = np.nan
    s[100:130] += 3
    for tau in (0.0, 0.5, 1.0, 2.0):
        assert ev.episodes(s, tau) == _ref_episodes(s, tau)


def test_operating_point_respects_budget():
    rng = np.random.default_rng(0)
    healthy = [rng.normal(size=3000) for _ in range(3)]
    secs = 3 * 3000 * 32 / 375.0  # ~12.8 min -> 1 episode allowed
    tau, eps, allowed = ev.operating_point(healthy, secs)
    assert eps <= allowed and allowed == pytest.approx(secs / 600.0)
    assert sum(ev.episodes(h, tau)[0] for h in healthy) <= allowed
    # every larger candidate also respects it; the next smaller healthy score does not
    cand = np.unique(np.concatenate(healthy))
    smaller = cand[cand < tau]
    if len(smaller):
        assert sum(ev.episodes(h, smaller[-1])[0] for h in healthy) > allowed


def _rotor(n=341, f1=150.0, a=(1.0, 0.3, 0.1), seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / FS
    x = rng.normal(0, 0.01, (n, 6))
    x[:, 2] += 9.81
    for h, amp in enumerate(a, 1):
        x[:, 0] += amp * np.sin(2 * np.pi * h * f1 * t)
        x[:, 3] += 0.1 * amp * np.sin(2 * np.pi * h * f1 * t)
    return x


def test_bands_native_features_and_harmonics():
    fn = native_bands_feature_fn(FS)
    x = _rotor()
    f = fn(x)
    assert f.shape == (54,) and np.all(np.isfinite(f))
    hr, f1 = harmonic_ratios(x, FS)
    assert abs(f1 - 150.0) < 3.0
    assert hr[0] == pytest.approx(np.log(0.09), abs=0.25) and hr[1] == pytest.approx(np.log(0.01), abs=0.3)
    hr2, _ = harmonic_ratios(_rotor(a=(1.0, 0.6, 0.1)), FS)
    assert hr2[0] > hr[0] + 0.8
    np.testing.assert_allclose(make_feature_fn("bands_native", fs=FS)(x), f)
    with pytest.raises(ValueError):
        native_bands_feature_fn(375.0)  # bands exceed Nyquist


def test_bands_native_baseline_roundtrip(tmp_path):
    fn = native_bands_feature_fn(FS)
    feats = np.stack([fn(_rotor(seed=s)) for s in range(60)])
    bl = DeviceBaseline.fit(feats, kind="bands_native")
    assert bl.dim == 54 and len(bl.feature_names()) == 54
    p = tmp_path / "b.json"
    bl.save(p)
    bl2 = DeviceBaseline.load(p)
    assert bl2.kind == "bands_native"
    x = _rotor(seed=99)
    assert bl2.score(bl2.default_feature_fn()(x)) == pytest.approx(bl.score(fn(x)), rel=1e-6)
    assert json.loads(p.read_text())["feature_spec"]["sample_rate_hz"] == FS


class _FakeManifest:
    norm_mean = [0.0] * 6
    norm_std = [0.2] * 6


class _FakeModel:
    def __init__(self):
        self.manifest = _FakeManifest()
        self.mean = np.zeros(6, np.float32)
        self.std = np.full(6, 0.2, np.float32)


def test_input_restandardisation_fit_apply_restore():
    rng = np.random.default_rng(1)
    w = rng.normal(0, 1.5, (20, 128, 6))
    w[:, :, 2] += 9.81
    w[:, :, 3] += 0.3
    mean, std = fit_input_standardisation(w)
    assert abs(mean[2]) < 1e-9  # accel DC removed per window
    assert mean[3] == pytest.approx(0.3, abs=0.05) and std[0] == pytest.approx(1.5, rel=0.05)
    m = _FakeModel()
    prev = apply_input_standardisation(m, mean, std)
    np.testing.assert_allclose(m.std, std.astype(np.float32))
    np.testing.assert_allclose(prev[1], 0.2)
    apply_input_standardisation(m, None, None)
    np.testing.assert_allclose(m.std, 0.2)
    with pytest.raises(ValueError):
        apply_input_standardisation(m, mean, np.zeros(6))


def test_monitor_refuses_bands_native(tmp_path):
    from pathlib import Path

    from tiny_aero.inference import OnnxModel
    from tiny_aero.monitor import Monitor

    feats = np.stack([native_bands_feature_fn(FS)(_rotor(seed=s)) for s in range(40)])
    p = tmp_path / "b.json"
    DeviceBaseline.fit(feats, kind="bands_native").save(p)
    model = OnnxModel(Path(ev.ROOT) / "model", backend="cpu")
    with pytest.raises(ValueError, match="bands_native"):
        Monitor(model, device_baseline=p)


def _synthetic_loader(fault_gain):
    def loader(path, unit):
        m = ev.meta(path.name)
        seed = zlib.crc32(f"{path.name}:{unit}".encode())
        rng = np.random.default_rng(seed)
        n = 16000
        t = np.arange(n) / FS
        h = np.where((t > 2.0) & (t < 14.0), 0.8, 0.0)
        acc = rng.normal(0, 0.3, (n, 3))
        acc[:, 2] += 9.81
        amp = 1.0 + (fault_gain * m["fault"] if m["fault"] else 0.0)
        acc[:, 0] += amp * np.sin(2 * np.pi * 148 * t) + 0.2 * np.sin(2 * np.pi * 296 * t)
        gyr = rng.normal(0, 0.05, (n, 3)) + 0.02 * amp * np.sin(2 * np.pi * 148 * t)[:, None]
        return t, acc, gyr, h
    return loader


def test_end_to_end_smoke_synthetic(tmp_path):
    from tiny_aero.inference import OnnxModel

    names = [f"F0_SV0_SP2_t{t}_D1_R{r}.mat" for t in (1, 2) for r in (1, 2, 3)]
    names += [f"F{f}_SV{s}_SP2_t{t}.mat" for f in (1, 3) for s in (1, 2) for t in (1, 2)]
    paths = [tmp_path / n for n in names]
    model = OnnxModel(ev.ROOT / "model", backend="cpu")
    mean0 = model.mean.copy()
    u1 = ev.evaluate_speed(model, paths, 1, loader=_synthetic_loader(0.5))
    u2 = ev.evaluate_speed(model, paths, 2, loader=_synthetic_loader(0.5))
    np.testing.assert_array_equal(model.mean, mean0)  # AdaBN option restored
    assert set(u1["variants"]) == {"A1", "A2", "A3", "A4", "B1", "B2", "B3", "B4", "B5"}
    for v in u1["variants"].values():
        assert v["window_auroc"] is not None and "at_budget" in v
    assert u1["variants"]["B5"]["window_auroc"] > 0.9  # synthetic fault = louder 1x line
    assert u1["variants"]["B1"]["n_healthy_streams"] == 4 and u1["variants"]["B2"]["n_healthy_streams"] == 6
    d = u1["diagnostics"]
    assert d["acc_ac_rms_median"]["matched"]["healthy"] < 0.5 * d["acc_ac_rms_median"]["raw"]["healthy"]
    assert abs(d["harmonic_f1_hz_median"]["healthy"] - 148) < 3
    agr = ev.imu_agreement(u1, u2)
    assert set(agr) == set(u1["variants"])
    json.dumps({"u": ev.strip(u1), "a": agr})  # JSON-serialisable


def test_prepare_regularises_jittered_timestamps_and_flips_gravity():
    rng = np.random.default_rng(3)
    n = 12000
    t = np.arange(n) / FS + rng.uniform(-2e-4, 2e-4, n)
    t[0] = 0.0
    h = np.where((t > 2.0) & (t < 10.0), 0.8, 0.0)
    acc = rng.normal(0, 0.1, (n, 3))
    acc[:, 2] += 9.81
    gyr = rng.normal(0, 0.01, (n, 3))
    rec = ev.prepare(t, acc, gyr, h)
    assert rec["regularised"] and rec["flip"]
    assert rec["raw"][1][:, 2].mean() < -9.0 and rec["matched"][1][:, 2].mean() < -9.0
    assert 5.0 < rec["airborne_s"] < 7.0
