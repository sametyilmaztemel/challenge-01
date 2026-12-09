import json
from pathlib import Path

import numpy as np
import pytest

from tiny_aero.contracts import CHANNELS, ModelManifest
from tiny_aero.explain import DEFAULT_BANDS, MAX_INFERENCES, axis_spectrum, explain_window

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "model"
FS = 375.0


class FakeModel:
    """Logits driven by the energy of normalized ax (class 1) and gz (class 2); counts calls."""

    def __init__(self):
        self.manifest = ModelManifest.load(MODEL_DIR / "manifest.json")
        self.mean = np.asarray(self.manifest.norm_mean, dtype=np.float32)
        self.std = np.asarray(self.manifest.norm_std, dtype=np.float32)
        self.calls = 0

    def logits(self, t):
        self.calls += 1
        assert t.shape == (1, 6, 1, 128) and t.dtype == np.float32
        e = (t[0, :, 0, :] ** 2).mean(axis=1)
        return np.array([[1.0, 0.8 * e[0] + 0.1 * e[1], 0.3 * e[5]]], dtype=np.float32)


class CountingModel:
    """Wraps a real OnnxModel and counts inferences."""

    def __init__(self, m):
        self._m, self.manifest, self.mean, self.std, self.calls = m, m.manifest, m.mean, m.std, 0

    def logits(self, t):
        self.calls += 1
        return self._m.logits(t)


def sine_window(f=104.0, amp=2.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(128) / FS
    x = rng.normal(scale=0.02, size=(128, 6)).astype(np.float32)
    x[:, 2] += 9.80665
    x[:, 0] += amp * np.sin(2 * np.pi * f * t)
    return x


@pytest.fixture(scope="module")
def real_model():
    pytest.importorskip("onnxruntime")
    from tiny_aero.inference import OnnxModel

    return OnnxModel(MODEL_DIR, backend="cpu")


def test_keys_shapes_and_json_safe():
    m = FakeModel()
    e = explain_window(m, sine_window())
    for k in ("target", "target_class", "target_prob", "probs", "axis_attribution", "sensor_attribution",
              "spectrum", "time_focus", "signal_evidence", "summary_tr", "n_inferences", "axis_ranking"):
        assert k in e
    assert set(e["axis_attribution"]) == set(CHANNELS)
    assert set(e["sensor_attribution"]) == {"accel", "gyro"}
    assert len(e["spectrum"]) == 2
    assert len(e["spectrum"][0]["band_energy_share"]) == len(DEFAULT_BANDS)
    tf = e["time_focus"]
    assert 0 <= tf["start"] < tf["end"] <= 128 and tf["end"] - tf["start"] == 32
    assert tf["start_s"] == pytest.approx(tf["start"] / FS, abs=1e-4)
    json.dumps(e, ensure_ascii=False)  # JSON-safe


def test_shares_sum_to_one_and_target_default():
    m = FakeModel()
    e = explain_window(m, sine_window())
    assert e["target_class"] == "abnormal_vibration"  # argmax by default
    assert sum(v["share"] for v in e["axis_attribution"].values()) == pytest.approx(1.0, abs=1e-3)
    assert sum(v["share"] for v in e["sensor_attribution"].values()) == pytest.approx(1.0, abs=1e-3)
    assert all(v["share"] >= 0 for v in e["axis_attribution"].values())
    assert e["axis_ranking"][0] == "ax"
    assert e["sensor_attribution"]["accel"]["share"] > e["sensor_attribution"]["gyro"]["share"]
    for grp in ("accel_energy_share", "gyro_energy_share"):
        assert sum(e["signal_evidence"][grp].values()) == pytest.approx(1.0, abs=1e-3)


def test_explicit_target():
    e = explain_window(FakeModel(), sine_window(), target=2)
    assert e["target"] == 2 and e["target_class"] == "impact_or_shock"
    with pytest.raises(ValueError):
        explain_window(FakeModel(), sine_window(), target=7)


def test_deterministic_and_input_not_modified():
    x = sine_window()
    x0 = x.copy()
    e1 = explain_window(FakeModel(), x)
    e2 = explain_window(FakeModel(), x)
    assert json.dumps(e1, sort_keys=True) == json.dumps(e2, sort_keys=True)
    np.testing.assert_array_equal(x, x0)


def test_summary_turkish_string():
    e = explain_window(FakeModel(), sine_window())
    s = e["summary_tr"]
    assert isinstance(s, str) and s.startswith("Alarm kararı en çok ax eksenine duyarlı (ivme, %")
    assert "Hz bandına dayanıyor" in s or s.endswith(").")


def test_spectrum_finds_104hz_sine():
    sp = axis_spectrum(sine_window()[:, 0], FS)
    assert abs(sp["dominant_hz"] - 104.0) <= FS / 128  # within one FFT bin
    assert sp["dominant_band"] == [95.0, 140.0]
    shares = [b["share"] for b in sp["band_energy_share"]]
    assert sum(shares) == pytest.approx(1.0, abs=1e-3)
    assert int(np.argmax(shares)) == 3 and shares[3] > 0.9
    e = explain_window(FakeModel(), sine_window())
    assert e["spectrum"][0]["axis"] == "ax" and e["spectrum"][0]["dominant_band"] == [95.0, 140.0]


def test_low_frequency_band_and_edges():
    sp = axis_spectrum(sine_window(f=10.0)[:, 0], FS)
    assert sp["dominant_band"] == [0.0, 25.0]
    sp = axis_spectrum(np.zeros(128), FS)  # no energy: no crash
    assert all(b["share"] == 0.0 for b in sp["band_energy_share"])


def test_inference_budget_fake():
    m = FakeModel()
    e = explain_window(m, sine_window())
    assert m.calls == e["n_inferences"] <= MAX_INFERENCES
    assert m.calls == 1 + 6 + 2 + 5 + 13  # baseline, axes, sensors, frequency bands, time segments


def test_no_positive_drop_summary():
    class Flat(FakeModel):
        def logits(self, t):
            self.calls += 1
            return np.array([[2.0, 0.0, 0.0]], dtype=np.float32)

    e = explain_window(Flat(), sine_window())
    assert all(v["share"] == 0.0 for v in e["axis_attribution"].values())
    assert "bağlanamıyor" in e["summary_tr"]


def test_real_model_budget_and_determinism(real_model):
    cm = CountingModel(real_model)
    x = sine_window(amp=1.0)
    x0 = x.copy()
    e1 = explain_window(cm, x)
    assert cm.calls == e1["n_inferences"] <= MAX_INFERENCES
    e2 = explain_window(real_model, x)
    assert json.dumps(e1, sort_keys=True) == json.dumps(e2, sort_keys=True)
    np.testing.assert_array_equal(x, x0)
    assert sum(v["share"] for v in e1["axis_attribution"].values()) == pytest.approx(1.0, abs=1e-3) or \
        all(v["share"] == 0.0 for v in e1["axis_attribution"].values())
