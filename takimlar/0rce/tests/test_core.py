"""Unit + integration tests for contracts, CSV I/O, preprocessing, metrics, events and evaluation."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from tiny_aero.contracts import ModelManifest, SensorSample
from tiny_aero.events import EventConfig, EventStateMachine, State, WindowResult
from tiny_aero.io_csv import CsvFormatError, read_imu_csv, write_imu_csv
from tiny_aero.metrics import classification_report, confusion_matrix, latency_summary
from tiny_aero.preprocessing import (StreamWindower, ValidatorConfig, batch_to_input, fit_window,
                                     resample_uniform, sliding_windows, to_input_tensor, validate_window)

RNG = np.random.default_rng(0)


def rest_window(n=128, fs=100.0):
    t = np.arange(n) / fs
    x = np.zeros((n, 6), dtype=np.float32)
    x[:, 2] = 9.80665
    x += RNG.normal(0, 0.02, x.shape).astype(np.float32)
    return t, x


# --------------------------------------------------------------------------- CSV


def test_csv_roundtrip(tmp_path):
    t, x = rest_window()
    p = tmp_path / "w.csv"
    write_imu_csv(p, t, x)
    t2, x2 = read_imu_csv(p)
    assert np.allclose(t, t2, atol=1e-6) and np.allclose(x, x2, atol=1e-5)


@pytest.mark.parametrize("content,msg", [
    ("", "empty"),
    ("t,ax,ay,az,gx,gy\n0,1,2,3,4,5\n", "header"),
    ("t,ax,ay,az,gx,gy,gz\n0,1,2,3,4,5\n", "columns"),
    ("t,ax,ay,az,gx,gy,gz\n0,1,2,3,4,5,abc\n", "non-numeric"),
    ("t,ax,ay,az,gx,gy,gz\n", "no data"),
])
def test_csv_rejects_malformed(tmp_path, content, msg):
    p = tmp_path / "bad.csv"
    p.write_text(content, encoding="utf-8")
    with pytest.raises(CsvFormatError, match=msg):
        read_imu_csv(p)


def test_csv_nan_is_parsed_and_flagged(tmp_path):
    p = tmp_path / "nan.csv"
    p.write_text("t,ax,ay,az,gx,gy,gz\n0,nan,0,9.8,0,0,0\n0.01,0,0,9.8,0,0,inf\n", encoding="utf-8")
    t, x = read_imu_csv(p)
    rep = validate_window(t, x)
    assert "non_finite" in rep.issues


def test_write_refuses_nonfinite(tmp_path):
    t, x = rest_window(4)
    x[0, 0] = np.nan
    with pytest.raises(ValueError):
        write_imu_csv(tmp_path / "x.csv", t, x)


# --------------------------------------------------------------------------- validator


V100 = ValidatorConfig(sample_rate_hz=100.0)  # rest_window() is generated at 100 Hz


def test_validator_clean_window_ok():
    t, x = rest_window()
    assert validate_window(t, x, V100).ok


def test_validator_detects_issues():
    t, x = rest_window()
    xf = x.copy()
    xf[10:60, :3] = xf[10, :3]
    assert "frozen_accel" in validate_window(t, xf, V100).issues
    xs = x.copy()
    xs[5, 0] = 16 * 9.80665
    rep_s = validate_window(t, xs, V100)
    assert "saturation" in rep_s.issues and rep_s.ok  # soft finding: window stays valid
    tg = t.copy()
    tg[64:] += 0.5
    assert "timestamp_gap" in validate_window(tg, x, V100).issues
    td = t.copy()
    td[10] = td[9]
    assert "out_of_order_or_duplicate" in validate_window(td, x, V100).issues
    xi = x.copy()
    xi[3, 4] = 500.0
    assert "impossible_value" in validate_window(t, xi, V100).issues


def test_validator_jitter():
    t, x = rest_window()
    tj = t + RNG.uniform(-0.004, 0.004, len(t))
    tj.sort()
    rep = validate_window(tj, x, ValidatorConfig(sample_rate_hz=100.0, max_jitter_ratio=0.2))
    assert "excessive_jitter" in rep.issues and rep.ok


# --------------------------------------------------------------------------- preprocessing


def test_tensor_layout_and_fixed_normalization():
    t, x = rest_window()
    mean = np.zeros(6, np.float32)
    std = np.ones(6, np.float32) * 2
    z = to_input_tensor(x, mean, std)
    assert z.shape == (1, 6, 1, 128) and z.dtype == np.float32
    assert np.allclose(z[0, 2, 0, :], x[:, 2] / 2)
    # amplitude must be preserved (no per-window normalization)
    z2 = to_input_tensor(x * 3, mean, std)
    assert np.allclose(z2, z * 3, atol=1e-5)
    zb = batch_to_input(np.stack([x, x]), mean, std)
    assert zb.shape == (2, 6, 1, 128) and np.allclose(zb[0], z[0])


def test_fit_window_and_sliding():
    x = np.arange(100 * 6, dtype=np.float32).reshape(100, 6)
    assert fit_window(x, 128).shape == (128, 6)
    assert fit_window(np.zeros((200, 6)), 128).shape == (128, 6)
    starts = [s for s, _ in sliding_windows(np.zeros((256, 6)), 128, 32)]
    assert starts == [0, 32, 64, 96, 128]


def test_resample_downsample_antialias():
    fs = 400.0
    t = np.arange(0, 2, 1 / fs)
    # 150 Hz tone should be strongly attenuated when resampling to 100 Hz (Nyquist 50 Hz)
    x = np.zeros((len(t), 6))
    x[:, 0] = np.sin(2 * np.pi * 150 * t)
    x[:, 1] = np.sin(2 * np.pi * 5 * t)
    tg, xg = resample_uniform(t, x, 100.0)
    assert abs((tg[1] - tg[0]) - 0.01) < 1e-9
    assert np.std(xg[20:-20, 0]) < 0.1
    assert np.std(xg[20:-20, 1]) > 0.6


def test_resample_handles_unsorted_and_duplicates():
    t = np.array([0.0, 0.02, 0.01, 0.01, 0.03])
    x = np.arange(5 * 6, dtype=float).reshape(5, 6)
    tg, xg = resample_uniform(t, x, 100.0, anti_alias=False)
    assert len(tg) == 4 and np.all(np.diff(tg) > 0)


def test_stream_windower():
    w = StreamWindower(window=8, stride=4, max_dt=0.05)
    out = []
    for i in range(20):
        r = w.push(SensorSample(i * 0.01, "test", i, 0, 0, 9.8, 0, 0, 0))
        if r is not None:
            out.append(r)
    assert len(out) == 4 and out[0][1].shape == (8, 6)
    assert w.push(SensorSample(0.05, "test", 99, 0, 0, 0, 0, 0, 0)) is None and w.dropped == 1
    w.push(SensorSample(10.0, "test", 100, 0, 0, 0, 0, 0, 0))
    assert w.resets == 1


# --------------------------------------------------------------------------- metrics


def test_metrics_known_values():
    y = [0, 0, 1, 1, 2, 2]
    p = [0, 1, 1, 1, 2, 0]
    cm = confusion_matrix(y, p, 3)
    assert cm.tolist() == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    r = classification_report(y, p, ["normal", "a", "b"])
    f1 = [0.5, 0.8, 2 / 3]
    assert math.isclose(r["macro_f1"], sum(f1) / 3, rel_tol=1e-9)
    assert math.isclose(r["accuracy"], 4 / 6)
    assert math.isclose(r["balanced_accuracy"], (0.5 + 1 + 0.5) / 3)
    # binary anomaly view: anomalies = idx 2..5 ; predicted anomaly = 1,2,3,4
    assert math.isclose(r["anomaly_recall"], 3 / 4)
    assert math.isclose(r["false_positive_rate"], 1 / 2)


def test_metrics_against_sklearn():
    sk = pytest.importorskip("sklearn.metrics")
    y = RNG.integers(0, 4, 300)
    p = np.where(RNG.random(300) < 0.7, y, RNG.integers(0, 4, 300))
    r = classification_report(y, p, ["normal", "a", "b", "c"])
    assert math.isclose(r["macro_f1"], sk.f1_score(y, p, average="macro"), rel_tol=1e-9)
    assert math.isclose(r["balanced_accuracy"], sk.balanced_accuracy_score(y, p), rel_tol=1e-9)
    assert math.isclose(r["weighted_f1"], sk.f1_score(y, p, average="weighted"), rel_tol=1e-9)
    # a predicted class absent from y_true must count (sklearn label union)
    y2, p2 = [0, 0, 1, 1], [0, 2, 1, 1]
    r2 = classification_report(y2, p2, ["normal", "a", "b"])
    assert math.isclose(r2["macro_f1"], sk.f1_score(y2, p2, average="macro", zero_division=0), rel_tol=1e-9)
    assert math.isclose(r2["balanced_accuracy"], sk.balanced_accuracy_score(y2, p2), rel_tol=1e-9)


def test_latency_summary():
    s = latency_summary([1_000_000] * 99 + [10_000_000])
    assert math.isclose(s["median_ms"], 1.0) and s["max_ms"] == 10.0


# --------------------------------------------------------------------------- events


def wr(label, conf=0.9, valid=True, lat=1.0):
    return WindowResult(0.0, "test", label, conf, {}, valid, [] if valid else ["frozen_accel"], lat, "cpu", "v")


def test_event_hysteresis():
    fsm = EventStateMachine(EventConfig(enter_count=2, exit_count=3))
    fsm.update(wr("normal"))
    assert fsm.state == State.NORMAL
    fsm.update(wr("abnormal_vibration"))
    assert fsm.state == State.SUSPECTED_ANOMALY
    fsm.update(wr("normal"))
    assert fsm.state == State.NORMAL  # single bad window does not latch
    fsm.update(wr("abnormal_vibration"))
    fsm.update(wr("abnormal_vibration"))
    assert fsm.state == State.ANOMALY
    fsm.update(wr("normal"))
    fsm.update(wr("normal"))
    assert fsm.state == State.ANOMALY  # one/two good windows do not clear
    fsm.update(wr("normal"))
    assert fsm.state == State.NORMAL
    assert [e.state for e in fsm.events] == ["NORMAL", "SUSPECTED_ANOMALY", "NORMAL", "SUSPECTED_ANOMALY",
                                             "ANOMALY", "NORMAL"]


def test_unknown_and_degraded_do_not_clear_alarm():
    fsm = EventStateMachine(EventConfig(enter_count=2, exit_count=3, latency_budget_ms=10))
    for _ in range(3):
        fsm.update(wr("abnormal_vibration"))
    assert fsm.state == State.ANOMALY
    fsm.update(wr("unknown", conf=0.2))
    assert fsm.state == State.ANOMALY
    fsm.update(wr("abnormal_vibration", lat=50))
    assert fsm.state == State.ANOMALY  # slow inference is a flag, not an alarm reset
    fsm.update(wr("normal"))
    assert fsm.state == State.ANOMALY


def test_jsonl_logger_strict_json():
    import io

    from tiny_aero.events import JsonlLogger

    buf = io.StringIO()
    JsonlLogger(buf).write("window", wr("normal", conf=float("nan")))
    rec = json.loads(buf.getvalue())
    assert rec["confidence"] is None


def test_event_invalid_unknown_degraded():
    fsm = EventStateMachine(EventConfig(invalid_count=2, latency_budget_ms=10))
    fsm.update(wr("normal", valid=False))
    assert fsm.state == State.INITIALIZING
    fsm.update(wr("normal", valid=False))
    assert fsm.state == State.SENSOR_INVALID
    fsm.update(wr("unknown", conf=0.3))
    assert fsm.state == State.UNKNOWN
    fsm.update(wr("normal", lat=50))
    assert fsm.state == State.DEGRADED


# --------------------------------------------------------------------------- manifest / evaluation


def make_model_dir(tmp_path: Path, classes, onnx_src: Path) -> Path:
    md = tmp_path / "model"
    md.mkdir()
    shutil.copy(onnx_src, md / "m.onnx")
    ModelManifest(
        model_version="test", onnx_file="m.onnx",
        onnx_sha256=hashlib.sha256((md / "m.onnx").read_bytes()).hexdigest(), classes=classes,
        sample_rate_hz=100.0, window=128, channels=["ax", "ay", "az", "gx", "gy", "gz"],
        norm_mean=[0, 0, 9.8, 0, 0, 0], norm_std=[1, 1, 1, 1, 1, 1],
    ).save(md / "manifest.json")
    return md


@pytest.fixture(scope="session")
def placeholder_onnx(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    from training.export_onnx import export
    from training.tinymotionnet import TinyMotionNet

    import torch

    torch.manual_seed(0)
    out = tmp_path_factory.mktemp("onnx") / "p.onnx"
    export(TinyMotionNet(4, pool=False), out)
    return out


def test_manifest_validation(tmp_path):
    with pytest.raises(ValueError):
        ModelManifest("v", "m.onnx", "x", ["normal"], 100, 128, list("abcdef"), [0] * 6, [1] * 6).validate()
    with pytest.raises(ValueError):
        ModelManifest("v", "../m.onnx", "x", ["normal", "a"], 100, 128,
                      ["ax", "ay", "az", "gx", "gy", "gz"], [0] * 6, [1] * 6).validate()
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"model_version": "v", "bogus": 1}))
    with pytest.raises((ValueError, TypeError)):
        ModelManifest.load(p)


def test_backend_policy(tmp_path, placeholder_onnx):
    from tiny_aero.inference import BackendUnavailable, ModelIntegrityError, OnnxModel

    classes = ["normal", "abnormal_vibration", "impact_or_shock", "c3"]
    md = make_model_dir(tmp_path, classes, placeholder_onnx)
    assert OnnxModel(md, backend="cpu").info.active == "cpu"
    with pytest.raises(BackendUnavailable):
        OnnxModel(md, backend="tidl")
    with pytest.raises(BackendUnavailable):
        OnnxModel(md, backend="auto")  # no silent fallback without the explicit flag
    m = OnnxModel(md, backend="auto", allow_cpu_fallback=True)
    assert m.info.active == "cpu" and m.info.fallback_reason
    (md / "m.onnx").write_bytes((md / "m.onnx").read_bytes() + b"\0")
    with pytest.raises(ModelIntegrityError):
        OnnxModel(md, backend="cpu")


def test_evaluate_end_to_end(tmp_path, placeholder_onnx):
    from tiny_aero.evaluate import evaluate
    from tiny_aero.inference import OnnxModel

    classes = ["normal", "abnormal_vibration", "impact_or_shock", "c3"]
    md = make_model_dir(tmp_path, classes, placeholder_onnx)
    ts = tmp_path / "test-seti"
    (ts / "ornekler").mkdir(parents=True)
    (ts / "siniflar.txt").write_text("\n".join(classes) + "\n")
    rows = []
    for i in range(12):
        t, x = rest_window()
        name = f"ornek_{i:04d}.csv"
        write_imu_csv(ts / "ornekler" / name, t, x)
        rows.append([name, i % 4, classes[i % 4], f"g{i}", "test", 100,
                     hashlib.sha256((ts / "ornekler" / name).read_bytes()).hexdigest()])
    with open(ts / "etiketler.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dosya_adi", "sinif_no", "sinif", "grup", "kaynak", "ornekleme_hz", "sha256"])
        w.writerows(rows)
    out = tmp_path / "out"
    res = evaluate(OnnxModel(md, backend="cpu"), ts, out)
    s = json.loads((out / "sonuc.json").read_text())
    assert s["metrik_adi"] == "macro_f1" and isinstance(s["metrik_degeri"], float)
    assert s["ornek_sayisi"] == 12 and all(isinstance(v, float) for v in s["ek_metrikler"].values())
    assert s["ek_metrikler"]["tidl_aktif"] == 0.0
    assert (out / "tahminler.csv").is_file() and (out / "sonuc_meta.json").is_file()
    assert res["meta"]["backend"]["active"] == "cpu"
    # tampered sample must be rejected
    (ts / "ornekler" / "ornek_0000.csv").write_text("t,ax,ay,az,gx,gy,gz\n0,0,0,0,0,0,0\n")
    from tiny_aero.evaluate import TestSetError

    with pytest.raises(TestSetError, match="checksum"):
        evaluate(OnnxModel(md, backend="cpu"), ts, out)


def test_evaluate_rejects_path_traversal(tmp_path):
    from tiny_aero.evaluate import TestSetError, load_test_set

    ts = tmp_path / "ts"
    (ts / "ornekler").mkdir(parents=True)
    (ts / "siniflar.txt").write_text("normal\na\n")
    (ts / "etiketler.csv").write_text("dosya_adi,sinif_no\n../../etc/passwd,0\n")
    with pytest.raises(TestSetError):
        load_test_set(ts)


def test_idle_gate():
    from tiny_aero.preprocessing import ac_rms, is_idle

    t, x = rest_window(375, 375.0)
    x[:, 3:] = RNG.normal(0, 0.003, (len(x), 3))  # quiet gyro, like a board resting on a desk
    gate = {"acc_ac_rms": 0.06, "gyro_ac_rms": 0.02}
    assert ac_rms(x)[0] < 0.06 and is_idle(x, gate)
    xv = x.copy()
    xv[:, 0] += 2.0 * np.sin(2 * np.pi * 50 * t)
    assert not is_idle(xv, gate) and not is_idle(x, None)
