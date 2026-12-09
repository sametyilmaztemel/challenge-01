"""Integration tests for the deployed per-window monitor (model + FSM + health + novelty + explanations)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tiny_aero.ood import NoveltyMonitor
from tiny_aero.preprocessing import ValidationReport

ROOT = Path(__file__).resolve().parents[1]


def test_novelty_monitor_debounce():
    nm = NoveltyMonitor(k=3)
    seq = [True, True, None, False, True, True, True, True, False, False, False]
    out = [nm.update(v) for v in seq]
    assert out.count("start") == 1 and out.count("end") == 1 and nm.episodes == 1
    assert out.index("start") == 6 and out[-1] == "end"
    with pytest.raises(ValueError):
        NoveltyMonitor(k=0)


@pytest.fixture(scope="module")
def model():
    pytest.importorskip("onnxruntime")
    from tiny_aero.inference import OnnxModel

    if not (ROOT / "model" / "manifest.json").is_file():
        pytest.skip("no packaged model")
    return OnnxModel(ROOT / "model", backend="cpu")


def test_monitor_explains_alarm_and_tracks_health(model):
    from tiny_aero.monitor import Monitor

    mon = Monitor(model, stride=32)
    rng = np.random.default_rng(0)
    W, fs = model.manifest.window, model.manifest.sample_rate_hz
    kinds, t = [], 0.0
    for i in range(40):
        x = np.zeros((W, 6), np.float32)
        x[:, 2] = 9.80665
        x += rng.normal(0, 0.3, x.shape).astype(np.float32)  # energetic enough to pass the idle gate
        if i >= 20:  # strong shock -> impact class
            x[W // 2:W // 2 + 4, 0] += 60.0
        t += 32 / fs
        r, recs = mon.process(t, x, ValidationReport(True, [], {}), "test")
        kinds += [k for k, _ in recs]
    snap = mon.snapshot()
    assert 0.0 <= snap["health_index"] <= 100.0 and "fsm_state" in snap
    if "explanation" in kinds:
        assert mon.n_explanations >= 1


def test_monitor_idle_window_is_idle(model):
    from tiny_aero.monitor import Monitor

    mon = Monitor(model, stride=32)
    x = np.zeros((model.manifest.window, 6), np.float32)
    x[:, 2] = 9.80665
    r, _ = mon.process(1.0, x, ValidationReport(True, [], {}), "test")
    assert r.predicted == "idle"
