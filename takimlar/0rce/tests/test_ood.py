import json
from pathlib import Path

import numpy as np
import pytest

from tiny_aero.ood import (
    NoveltyDetector,
    OodBindingError,
    check_binding,
    feature_names,
    features,
    features_batch,
    sha256_file,
)
from training.fit_ood import auroc, ledoit_wolf

ROOT = Path(__file__).resolve().parents[1]
FS = 375.0


def _window(rng, n=128, vib=0.3):
    t = np.arange(n) / FS
    x = rng.normal(0, 0.05, (n, 6))
    x[:, 2] += 9.80665
    x[:, :3] += vib * np.sin(2 * np.pi * 40 * t)[:, None]
    return x.astype(np.float32)


def _toy_detector(seed=0):
    rng = np.random.default_rng(seed)
    f = features_batch(np.stack([_window(rng) for _ in range(300)]), FS)
    mu = f.mean(axis=0, keepdims=True)
    cov, _ = ledoit_wolf(f - mu)
    return NoveltyDetector(np.vstack([mu, mu + 0.5]), np.linalg.inv(cov), threshold=8.0, fs=FS,
                           class_names=["normal", "abnormal_vibration"], onnx_sha256="ab" * 32), rng


def test_feature_shape_and_finite():
    rng = np.random.default_rng(1)
    f = features(_window(rng), FS)
    assert f.shape == (32,) == (len(feature_names()),)
    assert np.all(np.isfinite(f))
    zero = features(np.zeros((128, 6), np.float32), FS)  # constant input must stay finite (eps)
    assert np.all(np.isfinite(zero))
    fb = features_batch(np.stack([_window(rng), _window(rng)]), FS)
    assert fb.shape == (2, 32)


def test_gravity_and_tilt_invariant_accel_bands():
    rng = np.random.default_rng(2)
    x = _window(rng)
    y = x.copy()
    y[:, :3] += np.array([1.0, -2.0, 0.5], np.float32)  # static tilt / gravity change
    np.testing.assert_allclose(features(x, FS), features(y, FS), rtol=1e-4, atol=1e-4)


def test_class_mean_scores_low_far_window_scores_high():
    det, rng = _toy_detector()
    assert det.score_features(det.means[0])[0] == pytest.approx(0.0, abs=1e-9)
    assert det.score_features(det.means[1])[0] == pytest.approx(0.0, abs=1e-9)
    typical = det.score(_window(rng))
    assert typical < det.threshold
    far = _window(rng)
    far[:, :3] += 5.0 * rng.normal(size=(128, 3))  # strong broadband noise never seen in fit
    assert det.score(far) > 5 * det.threshold
    assert det.is_novel(far) and not det.is_novel(_window(rng))
    ex = det.explain(far)
    assert ex["novel"] and len(ex["top_features"]) == 3


def test_json_round_trip(tmp_path):
    det, rng = _toy_detector()
    p = tmp_path / "ood.json"
    det.save(p)
    json.loads(p.read_text())  # plain JSON
    det2 = NoveltyDetector.load(p)
    x = _window(rng)
    assert det2.score(x) == pytest.approx(det.score(x), rel=1e-4)
    assert det2.threshold == det.threshold and det2.class_names == det.class_names


def test_sha_binding(tmp_path):
    det, _ = _toy_detector()
    p = tmp_path / "ood.json"
    det.save(p)
    assert check_binding("ab" * 32, "AB" * 32)
    assert not check_binding("", "ab" * 32)
    assert not check_binding("ab" * 32, "cd" * 32)
    NoveltyDetector.load(p, expected_onnx_sha256="ab" * 32)
    with pytest.raises(OodBindingError):
        NoveltyDetector.load(p, expected_onnx_sha256="cd" * 32)


def test_shipped_ood_json_bound_to_shipped_model():
    p = ROOT / "model" / "ood.json"
    if not p.is_file():
        pytest.skip("model/ood.json not generated")
    manifest = json.loads((ROOT / "model" / "manifest.json").read_text())
    det = NoveltyDetector.load(p, expected_onnx_sha256=manifest["onnx_sha256"])
    assert det.onnx_sha256 == sha256_file(ROOT / "model" / manifest["onnx_file"])
    assert det.fs == manifest["sample_rate_hz"] and det.window == manifest["window"]


def test_auroc_numpy():
    assert auroc(np.array([0.0, 1.0]), np.array([2.0, 3.0])) == 1.0
    assert auroc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 0.0
    assert auroc(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == 0.5
    assert auroc(np.array([0.0, 2.0]), np.array([1.0, np.inf])) == 0.75
