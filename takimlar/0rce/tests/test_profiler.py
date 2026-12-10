import json
import math
from pathlib import Path

import pytest

from tiny_aero.inference import OnnxModel
from tiny_aero.profiler import STAGES, main, profile

MODEL_DIR = Path(__file__).resolve().parents[1] / "model"


@pytest.fixture(scope="module")
def model():
    return OnnxModel(MODEL_DIR, backend="cpu")


@pytest.fixture(scope="module")
def res(model):
    return profile(model, n_windows=70, stride=32, include_explain=True, warmup=20, n_explain=3)


def test_all_stages_finite_positive(res):
    assert set(res["stages"]) == set(STAGES)  # model dir ships ood.json
    for v in list(res["stages"].values()) + [res["total"], res["explain_window"]]:
        for k in ("mean_ms", "median_ms", "p95_ms", "p99_ms"):
            assert math.isfinite(v[k]) and v[k] > 0
        assert v["p99_ms"] >= v["median_ms"] * 0.5
    assert res["n_windows"] == 50 and res["backend"] == "cpu"


def test_budget_math(res):
    assert res["budget_ms"] == pytest.approx(1000.0 * 32 / 375.0)
    assert res["headroom_factor"] == pytest.approx(res["budget_ms"] / res["total"]["p99_ms"])
    assert res["max_window_rate_hz"] == pytest.approx(1000.0 / res["total"]["mean_ms"])
    assert res["total"]["mean_ms"] == pytest.approx(sum(v["mean_ms"] for v in res["stages"].values()))


def test_json_safe_and_note(res):
    back = json.loads(json.dumps(res, allow_nan=False))
    assert back["platform"]["onnxruntime"] and "TIDL" in back["note"]


def test_no_explain_and_bad_args(model):
    r = profile(model, n_windows=30, include_explain=False, warmup=5)
    assert "explain_window" not in r
    with pytest.raises(ValueError):
        profile(model, n_windows=10, warmup=50)


def test_cli(tmp_path):
    out = tmp_path / "p.json"
    assert main(["--model-dir", str(MODEL_DIR), "--windows", "80", "--no-explain", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["n_windows"] == 30
