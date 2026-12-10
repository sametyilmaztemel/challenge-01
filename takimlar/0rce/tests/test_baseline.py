import json

import numpy as np
import pytest

from tiny_aero.baseline import (
    BASELINE_FORMAT,
    BaselineLearner,
    DeviceAnomalyMonitor,
    DeviceBaseline,
    bands_feature_fn,
    ledoit_wolf,
    make_feature_fn,
)
from tiny_aero.ood import features

FS = 375.0
IDLE_GATE = {"acc_ac_rms": 0.06, "gyro_ac_rms": 0.02}


def _window(rng, n=128, vib=0.3, freq=40.0):
    t = np.arange(n) / FS
    x = rng.normal(0, 0.02, (n, 6))
    x[:, 2] += 9.80665
    x[:, 0] += vib * np.sin(2 * np.pi * freq * t + rng.uniform(0, 6.28))
    x[:, 1] += vib * np.cos(2 * np.pi * freq * t + rng.uniform(0, 6.28))
    return x.astype(np.float32)


@pytest.mark.parametrize("n,d", [(50, 10), (300, 32), (40, 96)])
def test_ledoit_wolf_matches_sklearn(n, d):
    sk = pytest.importorskip("sklearn.covariance")
    rng = np.random.default_rng(n + d)
    a = rng.normal(size=(d, d))
    x = rng.normal(size=(n, d)) @ a + rng.normal(size=d) * 5
    mean, cov, shrink = ledoit_wolf(x)
    ref = sk.LedoitWolf().fit(x)
    np.testing.assert_allclose(mean, ref.location_, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(shrink, ref.shrinkage_, rtol=1e-8)
    np.testing.assert_allclose(cov, ref.covariance_, rtol=1e-8, atol=1e-10)


def test_fit_score_threshold_rule():
    rng = np.random.default_rng(0)
    f = rng.normal(size=(400, 8))
    b = DeviceBaseline.fit(f, kind="embedding", quantile=0.995, multiplier=1.5)
    scores = b.score_batch(f)
    assert b.threshold == pytest.approx(np.quantile(scores, 0.995) * 1.5, rel=1e-9)
    assert b.train_quantile_score == pytest.approx(np.quantile(scores, 0.995), rel=1e-9)
    assert b.score(f[0]) == pytest.approx(scores[0])
    assert not b.is_novel(b.mean)
    assert b.is_novel(b.mean + 50.0)
    assert b.score(np.full(8, np.nan)) == float("inf")
    with pytest.raises(ValueError):
        b.score(np.zeros(7))
    b2 = DeviceBaseline.fit(f, kind="embedding", quantile=0.9, multiplier=2.0)
    assert b2.threshold == pytest.approx(np.quantile(b2.score_batch(f), 0.9) * 2.0, rel=1e-9)


def test_degenerate_constant_features_do_not_crash():
    b = DeviceBaseline.fit(np.ones((20, 4)), kind="embedding")
    assert np.isfinite(b.precision).all() and b.threshold > 0


def test_json_round_trip(tmp_path):
    rng = np.random.default_rng(1)
    feats = np.stack([features(_window(rng)) for _ in range(100)])
    b = DeviceBaseline.fit(feats, kind="bands", learn_seconds=8.5, meta={"learned_on": "unit"})
    p = tmp_path / "device_baseline.json"
    b.save(p)
    data = json.loads(p.read_text())
    assert data["format"] == BASELINE_FORMAT and data["feature_kind"] == "bands" and data["feature_dim"] == 32
    assert data["n_windows"] == 100 and data["meta"]["learned_on"] == "unit"
    b2 = DeviceBaseline.load(p)
    probe = np.stack([features(_window(rng, vib=v)) for v in (0.3, 0.6, 1.2)])
    np.testing.assert_allclose(b2.score_batch(probe), b.score_batch(probe), rtol=1e-6)
    assert b2.threshold == pytest.approx(b.threshold, rel=1e-8)
    assert len(b2.feature_names()) == 32 and b2.feature_names()[0].startswith("ax_")
    data["format"] = "other"
    with pytest.raises(ValueError):
        DeviceBaseline.from_dict(data)


def test_bands_feature_fn_and_kind():
    rng = np.random.default_rng(2)
    x = _window(rng)
    np.testing.assert_allclose(bands_feature_fn(FS)(x), features(x))
    np.testing.assert_allclose(make_feature_fn("bands")(x), features(x))
    with pytest.raises(ValueError):
        make_feature_fn("embedding")
    with pytest.raises(ValueError):
        make_feature_fn("nope")


def test_debounce_episodes():
    b = DeviceBaseline.fit(np.random.default_rng(3).normal(size=(200, 3)), kind="embedding")
    mon = DeviceAnomalyMonitor(b, feature_fn=lambda f: f, k=4)
    hi, lo = b.mean + 100.0, b.mean
    changes = [mon.update_features(hi).change for _ in range(3)]
    assert changes == [None, None, None] and not mon.active
    mon.update_features(None)  # ignored window does not reset the run
    assert mon.update_features(hi).change == "start" and mon.active and mon.episodes == 1
    for _ in range(3):
        assert mon.update_features(lo).change is None
    r = mon.update_features(lo)
    assert r.change == "end" and not mon.active
    assert r.ratio is not None and r.ratio < 1
    # interrupted run never starts an episode
    for _ in range(3):
        mon.update_features(hi)
    mon.update_features(lo)
    for _ in range(3):
        mon.update_features(hi)
    assert mon.episodes == 1
    assert mon.event_record(1.0, r)["state"] == "DEVICE_ANOMALY_END"
    s = mon.snapshot()
    assert s["episodes"] == 1 and s["windows"] == 15


def test_monitor_raw_windows_bands():
    rng = np.random.default_rng(4)
    b = DeviceBaseline.fit(np.stack([features(_window(rng)) for _ in range(150)]), kind="bands")
    mon = DeviceAnomalyMonitor(b, k=2)  # default feature_fn from the baseline
    r = mon.update(_window(rng))
    assert r.score is not None and r.novel is False
    assert mon.update(_window(rng), idle=True).score is None
    assert mon.update(_window(rng), valid=False).score is None
    res = [mon.update(_window(rng, vib=1.5, freq=90.0)) for _ in range(2)]
    assert res[-1].change == "start"
    rec = mon.event_record(2.0, res[-1], x=_window(rng, vib=1.5, freq=90.0))
    assert rec["state"] == "DEVICE_ANOMALY" and len(rec["top_features"]) == 3


def test_embedding_baseline_needs_feature_fn():
    b = DeviceBaseline.fit(np.random.default_rng(5).normal(size=(50, 4)), kind="embedding")
    with pytest.raises(ValueError):
        DeviceAnomalyMonitor(b)


def test_learner_accumulates_time_and_skips_idle_invalid():
    rng = np.random.default_rng(6)
    lr = BaselineLearner(2.0, bands_feature_fn(FS), kind="bands", fs=FS, idle_gate=IDLE_GATE, min_windows=4)
    hop = 32 / FS
    t = 128 / FS
    assert lr.update(t, _window(rng)) is None
    assert lr.learned_s == pytest.approx(128 / FS)
    t += hop
    assert lr.update(t, _window(rng)) is None
    assert lr.learned_s == pytest.approx(128 / FS + hop)
    quiet = _window(rng, vib=0.0) * 0 + np.array([0, 0, 9.80665, 0, 0, 0], dtype=np.float32)
    t += hop
    assert lr.update(t, quiet) is None  # idle via gate
    t += hop
    assert lr.update(t, _window(rng), valid=False) is None
    bad = _window(rng)
    bad[3, 0] = np.nan
    t += hop
    assert lr.update(t, bad) is None
    assert lr.skipped_idle == 1 and lr.skipped_invalid == 2 and lr.n_windows == 2
    # after the break, the next window counts as a fresh run (its own length)
    t += hop
    lr.update(t, _window(rng))
    assert lr.learned_s == pytest.approx(2 * 128 / FS + hop)
    b = None
    n = 0
    while b is None:
        t += hop
        n += 1
        b = lr.update(t, _window(rng))
        assert n < 100
    assert lr.done and lr.progress == 1.0 and b.learn_seconds >= 2.0
    assert b.n_windows == 3 + n and b.meta["skipped_idle"] == 1
    assert lr.update(t + hop, _window(rng)) is None  # no-op once done
    assert lr.status()["learning"] is False


def test_learner_explicit_idle_flag_and_min_windows():
    rng = np.random.default_rng(7)
    lr = BaselineLearner(0.1, bands_feature_fn(FS), fs=FS, min_windows=5)
    t = 0.0
    for i in range(4):
        t += 32 / FS
        assert lr.update(t, _window(rng)) is None  # time already reached, waits for min_windows
    assert lr.update(t + 0.01, _window(rng), idle=True) is None
    t += 32 / FS
    assert lr.update(t, _window(rng)) is not None
