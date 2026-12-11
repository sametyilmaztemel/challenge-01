"""CLI demo/product paths on the simulated chip (TINY_AERO_DRY_RUN=1) and runtime robustness (WP-4).

Covers: live --stimulus selftest, serve --max-seconds, selftest verdict, identity record, sensor counters in
summary/health/status.json, summary-on-crash, shared window-validity rule (learn == monitor), --baseline typo,
argument validation, --probe-timeout pass-through, TIDL artifact check/probe with fakes, StopFlag signal handler.
No test here reads the official test set.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("onnxruntime")

from tiny_aero import cli  # noqa: E402
from tiny_aero.runtime import StopFlag, check_window, run_stream, sensor_stats_of  # noqa: E402

SENSOR_KEYS = {"read_errors", "late", "dropped", "samples", "duplicates"}
IDENTITY_KEYS = {"t_wall", "board_model", "host_id", "kernel", "edgeai_version", "onnxruntime_version", "providers",
                 "backend", "model_version", "onnx_sha256", "source"}


def _records(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@pytest.fixture
def dry(monkeypatch):
    monkeypatch.setenv("TINY_AERO_DRY_RUN", "1")
    monkeypatch.delenv("TINY_AERO_DRY_RUN_ST_MG", raising=False)
    old = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    yield
    for s, h in old.items():  # the CLI installs StopFlag handlers; do not leak them into other tests
        signal.signal(s, h)


@pytest.fixture
def restore_signals():
    old = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    yield
    for s, h in old.items():
        signal.signal(s, h)


# ------------------------------------------------------------------------------------------- live (dry run)
def test_live_selftest_stimulus_dry_run(dry, tmp_path):
    ctl, log = tmp_path / "ctl", tmp_path / "live.jsonl"

    def operator():  # the second terminal: scripts/stimulus.sh square 8
        time.sleep(0.8)
        ctl.write_text("square 8\n")

    th = threading.Thread(target=operator, daemon=True)
    th.start()
    rc = cli.main(["live", "--backend", "cpu", "--seconds", "2.5", "--quiet", "--stimulus", "selftest",
                   "--stimulus-control", str(ctl), "--log", str(log)])
    th.join()
    assert rc == 0
    recs = _records(log)
    assert recs[0]["kind"] == "identity" and IDENTITY_KEYS <= set(recs[0])
    assert recs[0]["backend"] == "cpu" and recs[0]["source"].startswith(cli.DRY_RUN_PREFIX)
    assert recs[0]["source"].endswith("+selftest")
    stim = [r for r in recs if r["kind"] == "stimulus"]
    assert [s["mode"] for s in stim][:2] == ["off", "square:8Hz"] and stim[1]["active"]
    wins = [r for r in recs if r["kind"] == "window"]
    assert wins and all(w["source"].endswith("+selftest") for w in wins)
    summ = [r for r in recs if r["kind"] == "summary"]
    assert len(summ) == 1 and summ[0]["error"] is None
    assert SENSOR_KEYS <= set(summ[0]["sensor_stats"]) and summ[0]["sensor_stats"]["read_errors"] == 0
    health = [r for r in recs if r["kind"] == "health"]
    assert health and all(SENSOR_KEYS <= set(h["sensor_stats"]) for h in health)


def test_live_injection_dry_run_counts_real_sensor(dry, tmp_path):
    """With software injection the counters must describe the chip (InjectingProvider.sensor_stats)."""
    log = tmp_path / "live.jsonl"
    rc = cli.main(["live", "--backend", "cpu", "--seconds", "0.8", "--quiet", "--stimulus", "inject-vibration",
                   "--stimulus-control", str(tmp_path / "ctl"), "--log", str(log)])
    assert rc == 0
    recs = _records(log)
    assert recs[0]["kind"] == "identity" and recs[0]["source"].endswith("+inject")
    st = recs[-1]["sensor_stats"]
    assert recs[-1]["kind"] == "summary" and SENSOR_KEYS <= set(st) and st["samples"] > 0


# ------------------------------------------------------------------------------------------- serve (dry run)
def test_serve_dry_run_writes_identity_and_status(dry, tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"backend": "cpu", "status_every_s": 0.5}))
    rc = cli.main(["serve", "--config", str(cfg), "--log-dir", str(tmp_path / "logs"), "--max-seconds", "2.5",
                   "--probe-timeout", "7"])
    assert rc == 0
    st = json.loads((tmp_path / "logs" / "status.json").read_text())
    assert st["state"] == "STOPPED" and st["windows"] > 0 and st["backend"] == "cpu"
    assert SENSOR_KEYS <= set(st["sensor_stats"])
    recs = _records(tmp_path / "logs" / "tiny-aero.jsonl")
    assert recs[0]["kind"] == "identity" and IDENTITY_KEYS <= set(recs[0])
    assert recs[0]["model_version"] and recs[0]["backend"] is None  # before the model is opened
    run_ids = [r for r in recs if r["kind"] == "identity" and r["backend"] == "cpu"]
    assert run_ids and run_ids[0]["source"].startswith(cli.DRY_RUN_PREFIX)
    start = next(r for r in recs if r.get("event") == "start")
    assert start["config"]["probe_timeout_s"] == 7.0
    assert any(r["kind"] == "summary" and SENSOR_KEYS <= set(r["sensor_stats"]) for r in recs)


def test_serve_bad_config_is_rejected(tmp_path, restore_signals):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"probe_timeout_s": 0}))
    assert cli.main(["serve", "--config", str(cfg), "--log-dir", str(tmp_path)]) == 2


# ------------------------------------------------------------------------------------------- selftest
def test_selftest_dry_run_verdict_selftest(dry, tmp_path, capsys):
    out = tmp_path / "st.json"
    assert cli.main(["selftest", "--seconds", "0.3", "--out", str(out)]) == 0
    d = json.loads(out.read_text())
    assert d["verdict"] == "selftest" and "noise_std" in d["verdict_rule"]
    assert d["source"].startswith(cli.DRY_RUN_PREFIX)
    # simulated response: 100 mg on each accel axis, 20 dps on each gyro axis (first-order DLPF, settled)
    assert d["accel"]["response_xyz"] == pytest.approx([100, 100, 100], abs=15)
    assert d["gyro"]["response_xyz"] == pytest.approx([20, 20, 20], abs=3)
    assert d["snr_max"]["accel"] >= 5 and d["snr_max"]["gyro"] >= 5


def test_selftest_dry_run_verdict_inject_when_response_is_absent(dry, tmp_path, monkeypatch):
    monkeypatch.setenv("TINY_AERO_DRY_RUN_ST_MG", "0")
    out = tmp_path / "st.json"
    assert cli.main(["selftest", "--seconds", "0.3", "--out", str(out)]) == 0
    d = json.loads(out.read_text())
    assert d["verdict"] == "inject" and d["snr_max"]["accel"] < 5 and d["snr_max"]["gyro"] < 5


def test_selftest_verdict_rule():
    v = cli.selftest_verdict
    assert v({"accel": ([5.0, 0, 0], [1.0, 1, 1]), "gyro": ([0, 0, 0], [1, 1, 1])})[0] == "selftest"
    assert v({"accel": ([4.9, -4.9, 0], [1.0, 1, 1]), "gyro": ([0, 0, -4.99], [1, 1, 1])})[0] == "inject"
    assert v({"accel": ([0, 0, 0], [1, 1, 1]), "gyro": ([-6.0, 0, 0], [1, 1, 1])})[0] == "selftest"
    # zero noise: any response counts, no response does not; non-finite values are ignored
    assert v({"accel": ([1e-3, 0, 0], [0, 0, 0])})[0] == "selftest"
    assert v({"accel": ([0, 0, 0], [0, 0, 0])})[0] == "inject"
    assert v({"accel": ([float("nan"), 0, 0], [1, 1, 1])})[0] == "inject"


# ------------------------------------------------------------------------------------------- learn / record
def test_learn_dry_run_live_and_synth(dry, tmp_path):
    out = tmp_path / "bl.json"
    assert cli.main(["learn", "--source", "synth", "--backend", "cpu", "--seconds", "3", "--out", str(out),
                     "--ignore-idle-gate"]) == 0
    assert json.loads(out.read_text())["feature_kind"] == "bands"
    out2 = tmp_path / "bl2.json"
    assert cli.main(["learn", "--source", "live", "--backend", "cpu", "--seconds", "1.5", "--ignore-idle-gate",
                     "--out", str(out2), "--timeout", "10"]) == 0
    assert out2.is_file()


class _FlaggingProvider:
    """Synthetic stream in which ONE sample is flagged unusable by the 'driver' (valid=0, e.g. an all-zero SPI
    frame) while its values still look plausible enough to pass the rule-based validator."""

    def __init__(self, inner, bad_seq):
        self.inner, self.bad_seq = inner, bad_seq
        self.source_id, self.nominal_rate_hz, self.stats = inner.source_id, inner.nominal_rate_hz, inner.stats

    def __enter__(self):
        self.inner.open()
        return self

    def __exit__(self, *exc):
        self.inner.close()

    def stop(self):
        self.inner.stop()

    def __iter__(self):
        for s in self.inner:
            yield replace(s, valid=0, ax=0.0, ay=0.0, az=0.0) if s.seq == self.bad_seq else s


def test_learn_excludes_driver_flagged_windows_like_monitoring(tmp_path, monkeypatch, restore_signals):
    from tiny_aero import baseline as bl_mod
    from tiny_aero.sensors.synthetic import SyntheticProvider

    seen = []
    real_update = bl_mod.BaselineLearner.update

    def spy(self, t_end, x, valid=True, idle=False):
        seen.append(bool(valid))
        return real_update(self, t_end, x, valid=valid, idle=idle)

    monkeypatch.setattr(bl_mod.BaselineLearner, "update", spy)
    bad = 600

    def fake_source(rate_hz, a, **kw):
        return _FlaggingProvider(SyntheticProvider(mode="vibration", n_samples=375 * 12, rate_hz=rate_hz, seed=1),
                                 bad)

    monkeypatch.setattr(cli, "make_live_source", fake_source)
    out = tmp_path / "bl.json"
    rc = cli.main(["learn", "--source", "live", "--backend", "cpu", "--seconds", "2", "--ignore-idle-gate",
                   "--out", str(out), "--timeout", "20"])
    assert rc == 0
    # window k covers samples [32k, 32k+127]: sample 600 lies in windows 15..18 -> exactly those 4 are invalid
    assert seen[:25].count(False) == 4 and seen[15:19] == [False] * 4


def test_check_window_is_the_rule_used_by_run_stream():
    from tiny_aero.contracts import SensorSample
    from tiny_aero.preprocessing import StreamWindower, ValidatorConfig

    win = StreamWindower(window=128, stride=32, max_dt=5 / 375)
    out = None
    for i in range(128):
        s = SensorSample(i / 375, "x", i, 0.1, 0.0, 9.8, 0.0, 0.0, 0.0, valid=0 if i == 50 else 3)
        out = win.push(s) or out
    t, x = out
    rep = check_window(win, t, x, ValidatorConfig(sample_rate_hz=375.0))
    assert not rep.ok and "sensor_flag_invalid" in rep.issues


def test_record_dry_run(dry, tmp_path):
    out = tmp_path / "rec.csv"
    assert cli.main(["record", "--out", str(out), "--seconds", "0.3", "--label", "normal"]) == 0
    meta = json.loads(out.with_suffix(".json").read_text())
    assert meta["source"].startswith(cli.DRY_RUN_PREFIX) and meta["samples"] > 50


# ------------------------------------------------------------------------------------------- replay / synth
def _write_csv(path: Path, seconds: float = 3.0):
    from tiny_aero.io_csv import write_imu_csv
    from tiny_aero.sensors.synthetic import SyntheticProvider

    with SyntheticProvider(mode="vibration", n_samples=int(seconds * 375), rate_hz=375.0, seed=2) as p:
        rows = [s for s in p]
    write_imu_csv(path, np.array([s.t_mono for s in rows]), np.array([s.vector() for s in rows]))


def test_replay_and_synth_paths(tmp_path, restore_signals):
    csv = tmp_path / "r.csv"
    _write_csv(csv)
    log = tmp_path / "replay.jsonl"
    assert cli.main(["replay", "--backend", "cpu", "--input", str(csv), "--quiet", "--log", str(log)]) == 0
    recs = _records(log)
    assert recs[-1]["kind"] == "summary" and recs[-1]["error"] is None and recs[-1]["windows"] > 0
    blp = tmp_path / "bl.json"
    assert cli.main(["learn", "--source", "replay", "--input", str(csv), "--backend", "cpu", "--seconds", "1",
                     "--ignore-idle-gate", "--out", str(blp)]) == 0
    log2 = tmp_path / "synth.jsonl"
    assert cli.main(["synth", "--backend", "cpu", "--seconds", "2", "--mode", "vibration", "--baseline", str(blp),
                     "--log", str(log2)]) == 0
    assert any(r["kind"] == "health" and "device_baseline" in r for r in _records(log2))


def test_benchmark_info_profile(tmp_path, capsys, restore_signals):
    assert cli.main(["benchmark", "--backend", "cpu", "--iterations", "5", "--warmup", "0"]) == 0
    assert json.loads(capsys.readouterr().out)["iterations"] == 5
    assert cli.main(["info"]) == 0
    assert "onnxruntime" in json.loads(capsys.readouterr().out)
    out = tmp_path / "prof.json"
    assert cli.main(["profile", "--backend", "cpu", "--windows", "55", "--no-explain", "--out", str(out)]) == 0
    assert out.is_file()


# ------------------------------------------------------------------------------------------- validation / typos
def test_missing_baseline_is_an_error_not_a_silent_skip(tmp_path, capsys):
    for cmd in (["synth", "--backend", "cpu", "--seconds", "1"], ["live", "--backend", "cpu"],
                ["replay", "--backend", "cpu", "--input", "x.csv"]):
        with pytest.raises(SystemExit) as e:
            cli.main(cmd + ["--baseline", str(tmp_path / "typo.json")])
        assert e.value.code == 2
    assert "file not found" in capsys.readouterr().err
    # the library layer refuses too (training scripts, service)
    from tiny_aero.inference import OnnxModel, default_model_dir
    from tiny_aero.monitor import Monitor

    with pytest.raises(FileNotFoundError):
        Monitor(OnnxModel(default_model_dir(), backend="cpu"), device_baseline=tmp_path / "typo.json")


def test_synth_missing_baseline_exits_nonzero_in_a_subprocess(tmp_path):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    r = subprocess.run([sys.executable, "-m", "tiny_aero", "synth", "--backend", "cpu", "--seconds", "3",
                        "--baseline", "/nonexistent/typo.json"], capture_output=True, text=True, env=env)
    assert r.returncode != 0 and "Traceback" not in r.stderr


@pytest.mark.parametrize("argv", [
    ["synth", "--stride", "0"], ["live", "--stride", "-1"], ["synth", "--seconds", "0"],
    ["replay", "--input", "x.csv", "--speed", "0"], ["benchmark", "--iterations", "0"],
    ["benchmark", "--threads", "0"], ["synth", "--threads", "x"], ["live", "--seconds", "-1"],
    ["selftest", "--seconds", "0"], ["record", "--out", "x.csv", "--seconds", "nan"],
    ["learn", "--source", "replay"], ["synth", "--probe-timeout", "0"], ["serve", "--max-seconds", "-2"],
])
def test_bad_arguments_give_usage_errors_not_tracebacks(argv, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    assert e.value.code == 2
    assert "error:" in capsys.readouterr().err


def test_probe_timeout_is_passed_to_the_model(monkeypatch):
    seen = {}

    class FakeModel:
        def __init__(self, model_dir, **kw):
            seen.update(kw)
            raise RuntimeError("stop here")

    monkeypatch.setattr(cli, "OnnxModel", FakeModel)
    for argv, want in ((["benchmark"], 20.0), (["benchmark", "--probe-timeout", "7.5"], 7.5)):
        with pytest.raises(RuntimeError):
            cli.main(argv)
        assert seen["probe_timeout_s"] == want
    p = cli.build_parser()
    assert p.parse_args(["evaluate"]).probe_timeout == 180.0  # jury path unchanged
    assert p.parse_args(["live"]).probe_timeout == 20.0


# ------------------------------------------------------------------------------------------- runtime robustness
def test_run_stream_writes_summary_with_error_on_crash():
    from tiny_aero.events import JsonlLogger
    from tiny_aero.inference import OnnxModel, default_model_dir
    from tiny_aero.sensors.base import SensorError
    from tiny_aero.sensors.synthetic import SyntheticProvider

    import io

    model = OnnxModel(default_model_dir(), backend="cpu")

    class Dying:
        def __init__(self):
            self.provider = SyntheticProvider(mode="rest", n_samples=10_000, rate_hz=375.0)

        def __iter__(self):
            with self.provider as p:
                for i, s in enumerate(p):
                    if i == 400:
                        raise SensorError("10 consecutive SPI read errors")
                    yield s

    buf = io.StringIO()
    with pytest.raises(SensorError):
        run_stream(Dying(), model, JsonlLogger(buf), spectrum_every_s=0, measure_e2e=False)
    recs = [json.loads(line) for line in buf.getvalue().splitlines()]
    summ = recs[-1]
    assert summ["kind"] == "summary" and "SensorError" in summ["error"] and summ["samples"] == 400
    assert SENSOR_KEYS <= set(summ["sensor_stats"])


def test_sensor_stats_of_looks_through_wrappers():
    from tiny_aero.runtime import ThreadedSource
    from tiny_aero.sensors.synthetic import SyntheticProvider
    from tiny_aero.stimulus import InjectingProvider, StimulusControl

    inner = SyntheticProvider(mode="rest", n_samples=10, rate_hz=375.0)
    inner.stats.read_errors = 3
    wrapped = InjectingProvider(inner, StimulusControl("/x", reader=lambda p: "off"))
    src = ThreadedSource(wrapped)
    d = sensor_stats_of(src)
    assert d["read_errors"] == 3 and d["queue_overflow"] == 0
    assert sensor_stats_of(object()) is None and sensor_stats_of([1, 2]) is None


def test_stopflag_handler_does_not_set_the_event_inline(restore_signals, monkeypatch):
    stop = StopFlag().install()
    assert signal.getsignal(signal.SIGTERM) == stop._on_signal
    calls = []
    real_set = stop.event.set
    main = threading.current_thread()

    def spy():
        calls.append(threading.current_thread() is main)
        real_set()

    monkeypatch.setattr(stop.event, "set", spy)
    stop._on_signal(signal.SIGTERM, None)
    assert bool(stop) and stop.requested  # visible at once to `if stop:` checks
    assert stop.event.wait(2.0) and calls == [False]  # set from a helper thread, not in the handler
    os.kill(os.getpid(), signal.SIGTERM)  # the real signal path
    assert stop.event.wait(2.0)


def test_identity_record_fields():
    from tiny_aero.inference import OnnxModel, default_model_dir
    from tiny_aero.runtime import identity_record

    rec = identity_record(OnnxModel(default_model_dir(), backend="cpu"), source="synthetic")
    assert IDENTITY_KEYS <= set(rec) and rec["backend"] == "cpu" and "CPUExecutionProvider" in rec["providers"]
    assert len(rec["onnx_sha256"]) == 64 and rec["source"] == "synthetic"
    empty = identity_record()
    assert empty["backend"] is None and empty["model_version"] is None


def test_json_safe_and_finite_float():
    from tiny_aero.contracts import finite_float, json_safe

    d = json_safe({"a": float("nan"), "b": [1.0, float("inf"), (np.float32(2.5), np.int64(3))], "c": "x",
                   "d": None, "e": True})
    assert d == {"a": None, "b": [1.0, None, [2.5, 3]], "c": "x", "d": None, "e": True}
    json.dumps(d, allow_nan=False)
    assert json_safe(np.float32("nan")) is None
    assert finite_float("1.5") == 1.5 and finite_float(None) is None and finite_float(float("-inf")) is None
    assert finite_float(True) == 1.0 and finite_float("x") is None


# ------------------------------------------------------------------------------------------- summaries
def _summary_log(path: Path, sensor_stats, error=None, truncated=False, source="icm20948-spi"):
    with open(path, "w") as f:
        f.write(json.dumps({"kind": "identity", "board_model": "b", "host_id": "h", "backend": "tidl",
                            "source": source}) + "\n")
        for i in range(30):
            f.write(json.dumps({"kind": "window", "source": source, "predicted": "idle", "t_mono": i}) + "\n")
        f.write(json.dumps({"kind": "summary", "samples": 7500, "elapsed_s": 20.0, "sensor_stats": sensor_stats,
                            "error": error, "backend": "tidl"}) + "\n")
        if truncated:
            f.write('{"kind":"window","source":"icm')


@pytest.mark.parametrize("stats,error,truncated,code", [
    ({"samples": 7500, "dropped": 3, "read_errors": 0, "late": 1}, None, False, 0),
    ({"samples": 7500, "dropped": 3, "read_errors": 0, "late": 1}, None, True, 0),
    ({"samples": 7500, "dropped": 0, "read_errors": 2, "late": 0}, None, False, 3),
    ({"samples": 7500, "dropped": 100, "read_errors": 0, "late": 9}, None, False, 3),
    ({"samples": 7500, "dropped": 0, "read_errors": 0, "late": 0}, "SensorError: dead bus", False, 3),
])
def test_live_summary_sensor_counters_and_truncated_line(tmp_path, stats, error, truncated, code):
    log, out = tmp_path / "l.jsonl", tmp_path / "o.json"
    _summary_log(log, stats, error, truncated)
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "live_summary.py"), str(log), str(out)],
                       capture_output=True, text=True)
    assert r.returncode == code, r.stdout + r.stderr
    d = json.loads(out.read_text())
    assert d["bozuk_satir"] == (1 if truncated else 0) and d["sensor_stats"] == stats and d["pencere"] == 30
    assert d["kimlik"]["board_model"] == "b" and d["hata"] == error


def test_rehearsal_summary_reports_sensor_counters(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import rehearsal_summary as rs

    log = tmp_path / "l.jsonl"
    _summary_log(log, {"samples": 7500, "dropped": 0, "read_errors": 4, "late": 0}, truncated=True)
    out = rs.summarize(rs.load(log))
    assert out["sensor_problems"] == ["read_errors=4"] and out["bad_lines"] == 1 and out["error"] is None


# ------------------------------------------------------------------------------------------- TIDL checks (fakes)
@pytest.fixture
def cpu_model():
    from tiny_aero.inference import OnnxModel, default_model_dir

    return OnnxModel(default_model_dir(), backend="cpu")


def _fake_artifacts(tmp_path, model, files=None, onnx_sha=None):
    from tiny_aero.inference import sha256_file

    art = tmp_path / "tidl"
    art.mkdir()
    (art / "net.bin").write_bytes(b"\x01" * 64)
    (art / "allowedNode.txt").write_text("1\nconv\n")
    files = files if files is not None else {"net.bin": sha256_file(art / "net.bin")}
    model.manifest = replace(model.manifest, extra={**model.manifest.extra, "tidl": {
        "onnx_sha256": onnx_sha or model.manifest.onnx_sha256, "files": files}})
    return art.resolve()


def test_tidl_artifact_check_accepts_matching_and_rejects_tampering(tmp_path, cpu_model):
    from tiny_aero.inference import BackendUnavailable

    art = _fake_artifacts(tmp_path, cpu_model)
    cpu_model._check_tidl_artifacts(art)  # matching hashes: ok
    (art / "net.bin").write_bytes(b"\x02" * 64)
    with pytest.raises(BackendUnavailable, match="modified"):
        cpu_model._check_tidl_artifacts(art)
    (art / "allowedNode.txt").write_text("")
    with pytest.raises(BackendUnavailable, match="allowedNode"):
        cpu_model._check_tidl_artifacts(art)
    with pytest.raises(BackendUnavailable, match="not found"):
        cpu_model._check_tidl_artifacts(tmp_path / "missing")


def test_tidl_artifact_check_rejects_other_onnx_and_missing_hashes(tmp_path, cpu_model):
    from tiny_aero.inference import BackendUnavailable

    art = _fake_artifacts(tmp_path, cpu_model, onnx_sha="0" * 64)
    with pytest.raises(BackendUnavailable, match="different ONNX"):
        cpu_model._check_tidl_artifacts(art)
    cpu_model.manifest = replace(cpu_model.manifest, extra={})
    with pytest.raises(BackendUnavailable, match="artifact hashes"):
        cpu_model._check_tidl_artifacts(art)


def test_tidl_probe_with_fake_child(tmp_path, cpu_model, monkeypatch):
    from tiny_aero import inference
    from tiny_aero.inference import BackendUnavailable

    monkeypatch.delenv("TINY_AERO_SKIP_TIDL_PROBE", raising=False)
    calls = []

    def run(cmd, timeout, **kw):
        calls.append(timeout)
        mode = run.mode
        if mode == "timeout":
            raise subprocess.TimeoutExpired(cmd, timeout)
        if mode == "crash":
            return subprocess.CompletedProcess(cmd, -11, "", "a\nb\nSegmentation fault")
        return subprocess.CompletedProcess(cmd, 0, "TIDL_PROBE_OK ['TIDLExecutionProvider']\n", "")

    monkeypatch.setattr(inference.subprocess, "run", run)
    run.mode = "ok"
    cpu_model._probe_tidl(Path("m.onnx"), tmp_path, 12.0)
    run.mode = "timeout"
    with pytest.raises(BackendUnavailable, match="timed out after 3 s"):
        cpu_model._probe_tidl(Path("m.onnx"), tmp_path, 3.0)
    run.mode = "crash"
    with pytest.raises(BackendUnavailable, match="exit -11.*Segmentation"):
        cpu_model._probe_tidl(Path("m.onnx"), tmp_path, 3.0)
    assert calls == [12.0, 3.0, 3.0]
    monkeypatch.setenv("TINY_AERO_SKIP_TIDL_PROBE", "1")
    cpu_model._probe_tidl(Path("m.onnx"), tmp_path, 3.0)
    assert len(calls) == 3


def test_auto_backend_falls_back_with_reason_and_tidl_fails_loudly():
    from tiny_aero.inference import BackendUnavailable, OnnxModel, default_model_dir

    import onnxruntime as ort

    if "TIDLExecutionProvider" in ort.get_available_providers():
        pytest.skip("on the board")
    m = OnnxModel(default_model_dir(), backend="auto", allow_cpu_fallback=True, probe_timeout_s=5)
    assert m.info.active == "cpu" and "TIDLExecutionProvider not available" in m.info.fallback_reason
    with pytest.raises(BackendUnavailable):
        OnnxModel(default_model_dir(), backend="tidl")
    rc = cli.main(["benchmark", "--backend", "tidl", "--iterations", "1"])
    assert rc == 2


def test_identity_record_never_contains_the_hostname():
    import socket

    from tiny_aero.runtime import identity_record

    rec = identity_record()
    assert "hostname" not in rec and len(rec["host_id"]) == 12
    int(rec["host_id"], 16)
    assert socket.gethostname() not in json.dumps(rec)


def test_selftest_rule_points_to_the_pre_registered_amendment():
    from tiny_aero import cli

    assert "PROVISIONAL" not in cli.SELFTEST_VERDICT_RULE
    assert "ADR-0013 amendment 2026-12-12" in cli.SELFTEST_VERDICT_RULE
    assert cli.SELFTEST_SNR_MIN == 5.0
