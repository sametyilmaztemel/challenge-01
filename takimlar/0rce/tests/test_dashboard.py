import http.client
import json
import threading
import time

import pytest

from tiny_aero.dashboard.server import make_server
from tiny_aero.events import Event, JsonlLogger, WindowResult


def _win(t, pred="normal", src="synthetic:rest", severity=None):
    p = 0.9
    return WindowResult(t, src, pred, p, {"normal": p, "abnormal_vibration": 0.05, "impact_or_shock": 0.05},
                        True, [], 0.2, "cpu", "test", severity)


def _write(path, n=3, mode="w"):
    with open(path, mode) as fh:
        lg = JsonlLogger(fh)
        for i in range(n):
            lg.write("window", _win(i * 0.1))
        lg.write("event", Event(0.2, 1.0, "NORMAL", "INITIALIZING", None, 0.9, "normal windows"))
        lg.write("summary", {"windows": float(n), "invalid_windows": 0.0, "infer_mean_ms": 0.2,
                             "infer_p95_ms": 0.3, "peak_rss_mb": 50.0})


def _get(port, path):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request("GET", path)
    r = c.getresponse()
    body = r.read()
    c.close()
    return r.status, body


def _wait(port, pred, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        s = json.loads(_get(port, "/api/state")[1])
        if pred(s):
            return s
        time.sleep(0.05)
    raise AssertionError("condition not reached")


@pytest.fixture
def srv(tmp_path):
    log = tmp_path / "rt.jsonl"
    _write(log)
    httpd, tailer, _ = make_server(str(log), "127.0.0.1", 0, max_windows=5, poll_interval=0.05)
    tailer.start()
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield httpd.server_address[1], log
    httpd.stopping.set()
    httpd.shutdown()
    tailer.stop()
    httpd.server_close()


def test_state_and_index(srv):
    port, _ = srv
    s = _wait(port, lambda s: s["summary"] is not None)
    assert s["total_windows"] == 3 and s["state"] == "NORMAL"
    assert s["is_live"] is False and s["source"] == "synthetic:rest"
    assert s["last_window"]["backend"] == "cpu"
    code, body = _get(port, "/")
    assert code == 200 and b"Tiny-Aero" in body
    assert b"http://" not in body and b"https://" not in body  # no remote resources


def test_bounded_windows(srv):
    port, log = srv
    _wait(port, lambda s: s["total_windows"] == 3)
    _write(log, n=20, mode="a")
    s = _wait(port, lambda s: s["total_windows"] == 23)
    assert len(s["windows"]) == 5


def test_traversal_and_methods(srv):
    port, _ = srv
    for p in ("/../etc/passwd", "/static/../../etc/passwd", "/%2e%2e/etc/passwd", "/server.py", "/static/index.html"):
        assert _get(port, p)[0] == 404
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request("POST", "/api/state")
    assert c.getresponse().status == 405


def test_truncation(srv):
    port, log = srv
    _wait(port, lambda s: s["total_windows"] == 3)
    _write(log, n=1, mode="w")  # truncate + rewrite smaller
    s = _wait(port, lambda s: s["log_resets"] >= 1 and s["total_windows"] == 1)
    assert s["summary"] is not None


def test_missing_file_and_bad_lines(tmp_path):
    log = tmp_path / "later.jsonl"
    httpd, tailer, _ = make_server(str(log), "127.0.0.1", 0, poll_interval=0.05)
    tailer.start()
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    port = httpd.server_address[1]
    try:
        assert json.loads(_get(port, "/api/state")[1])["state"] == "INITIALIZING"
        with open(log, "w") as fh:
            fh.write("not json\n{\"x\":1}\n")
        _write(log, n=2, mode="a")
        s = _wait(port, lambda s: s["total_windows"] == 2)
        assert s["bad_lines"] == 2
    finally:
        httpd.stopping.set()
        httpd.shutdown()
        tailer.stop()
        httpd.server_close()


def _health_rec(t, hi):
    return {"t_mono": t, "fsm_state": "NORMAL", "health_index": hi, "sensor_health": 97.0, "slope_per_min": -3.2,
            "early_warning": hi < 60, "reason": "trend", "top_contributor": "impact_or_shock",
            "gyro_bias_dps": [0.1, -0.2, 0.3], "gyro_drift_dps_per_min": 0.05,
            "novel_pattern_active": True, "novel_episodes": 1}


def test_health_records(srv):
    port, log = srv
    _wait(port, lambda s: s["total_windows"] == 3)
    s0 = json.loads(_get(port, "/api/state")[1])
    assert s0["health"] is None and s0["explanations"] == [] and s0["novelty"] == []
    with open(log, "a") as fh:
        lg = JsonlLogger(fh)
        for i in range(700):  # more than the 600 history cap
            lg.write("health", _health_rec(float(i), 100.0 - i * 0.1))
        lg.write("health_event", {"t_mono": 5.0, "state": "EARLY_WARNING", "reason": "trend",
                                  "health_index": 55.0, "slope_per_min": -3.2})
        lg.write("health_event", {"t_mono": 6.0, "kind": "sensor", "flag": "gyro_bias_drift", "active": True,
                                  "reason": "drift"})
        for i in range(25):
            lg.write("explanation", {"t_mono": float(i), "state": "ANOMALY", "target_class": "impact_or_shock",
                                     "summary_tr": f"ozet {i}",
                                     "axis_attribution": {"ax": {"share": 0.5, "drop": 0.2}},
                                     "sensor_attribution": {"accel": {"share": 0.8, "drop": 0.3},
                                                            "gyro": {"share": 0.2, "drop": 0.1}},
                                     "frequency_attribution": {"axis": "ax", "bands": [{"band_hz": [0, 25], "drop": 0.1}],
                                                               "model_band_hz": [0, 25]}})
        lg.write("novelty", {"t_mono": 7.0, "state": "NOVEL_PATTERN", "score": 9.0, "threshold": 5.0,
                             "nearest_class": "normal", "top_features": [{"feature": "ax_rms", "z": 4.0}],
                             "cnn_prediction": "normal"})
        lg.write("novelty", {"t_mono": 8.0, "state": "NOVEL_PATTERN_END"})
    s = _wait(port, lambda s: len(s["novelty"]) == 2 and s["health"] is not None
              and s["health"]["t_mono"] == 699.0 and len(s["explanations"]) == 20)
    assert len(s["health_history"]) == 600 and s["health_history"][-1]["t_mono"] == 699.0
    assert s["health"]["gyro_bias_dps"] == [0.1, -0.2, 0.3] and s["health"]["early_warning"] is True
    assert s["explanations"][-1]["summary_tr"] == "ozet 24" and s["explanations"][0]["summary_tr"] == "ozet 5"
    assert [e["state"] for e in s["novelty"]] == ["NOVEL_PATTERN", "NOVEL_PATTERN_END"]
    assert s["novelty"][0]["top_features"][0]["feature"] == "ax_rms"
    assert s["health_events"][0]["state"] == "EARLY_WARNING" and s["health_events"][1]["flag"] == "gyro_bias_drift"
    assert s["total_windows"] == 3  # existing panels unaffected
    code, body = _get(port, "/")
    assert code == 200 and "Sistem sağlığı".encode() in body


def test_spectrogram_records(srv):
    import numpy as np

    from tiny_aero.spectrum import window_spectrum
    port, log = srv
    _wait(port, lambda s: s["total_windows"] == 3)
    assert json.loads(_get(port, "/api/state")[1])["spectrogram"]["frames"] == []
    t = np.arange(128) / 375.0
    with open(log, "a") as fh:
        lg = JsonlLogger(fh)
        for i in range(300):  # more than the 240 store cap
            x = np.zeros((128, 6))
            x[:, 2] = 9.81 + np.sin(2 * np.pi * (20 + i % 100) * t)
            lg.write("spectrum", {"t_mono": float(i) * 0.25, **window_spectrum(x, 375.0)})
    s = _wait(port, lambda s: len(s["spectrogram"]["frames"]) > 0
              and s["spectrogram"]["frames"][-1]["t"] == 299 * 0.25)
    sg = s["spectrogram"]
    assert len(sg["freq_edges"]) == 49 and 0 < len(sg["frames"]) <= 120
    fr = sg["frames"][-1]
    assert len(fr["accel"]) == 48 and len(fr["gyro"]) == 48 and fr["dom_accel"] is not None
    ts = [q["t"] for q in sg["frames"]]
    assert ts == sorted(ts) and ts[0] >= (299 - 239) * 0.25  # only the last 240 are retained
    assert s["total_windows"] == 3 and len(s["windows"]) == 3  # other panels unaffected
    code, body = _get(port, "/")
    assert code == 200 and "Titreşim spektrumu — ivme".encode() in body and "jiroskop".encode() in body


def test_severity_and_device_records(tmp_path):
    log = tmp_path / "rt.jsonl"
    sev = {"class": "agir", "p_window": {"yok": 0.1, "hafif": 0.2, "agir": 0.7},
           "p_smoothed": {"yok": 0.1, "hafif": 0.25, "agir": 0.65}}
    with open(log, "w") as fh:
        lg = JsonlLogger(fh)
        lg.write("window", _win(0.0))
        lg.write("window", _win(0.1, "abnormal_vibration", severity=sev))
        lg.write("health", {"t_mono": 0.2, "health_index": 90.0, "sensor_health": 100.0, "severity": sev,
                            "device_baseline": {"feature_kind": "bands", "threshold": 3.0, "last_score": 4.5,
                                                "active": True, "episodes": 1, "windows": 10,
                                                "novel_windows": 2}})
        lg.write("device", {"t_mono": 0.2, "state": "DEVICE_ANOMALY", "feature_kind": "bands", "score": 4.5,
                            "threshold": 3.0, "top_features": [{"feature": "ax_band_3", "z": 5.1}]})
        lg.write("device", {"t_mono": 0.9, "state": "DEVICE_ANOMALY_END"})
    httpd, tailer, _ = make_server(str(log), "127.0.0.1", 0, poll_interval=0.05)
    tailer.start()
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        port = httpd.server_address[1]
        s = _wait(port, lambda s: len(s["device_events"]) == 2)
        assert s["device_events"][0]["top_features"][0]["feature"] == "ax_band_3"
        assert s["device_baseline"]["active"] is True and s["device_baseline"]["episodes"] == 1
        assert s["health"]["severity"]["class"] == "agir"
        assert s["severity"]["class"] == "agir"
    finally:
        httpd.stopping.set()
        httpd.shutdown()
        tailer.stop()
        httpd.server_close()


def test_severity_latest_window_and_clear(tmp_path):
    log = tmp_path / "rt.jsonl"
    sev = {"class": "hafif", "p_window": {"yok": 0.1, "hafif": 0.8, "agir": 0.1},
           "p_smoothed": {"yok": 0.1, "hafif": 0.8, "agir": 0.1}}
    with open(log, "w") as fh:
        lg = JsonlLogger(fh)
        for i, sv in enumerate([sev, None]):
            lg.write("window", _win(i * 0.1, severity=sv))
    httpd, tailer, _ = make_server(str(log), "127.0.0.1", 0, poll_interval=0.05)
    tailer.start()
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        port = httpd.server_address[1]
        s = _wait(port, lambda s: s["total_windows"] == 2)
        assert s["severity"] is None and s["device_events"] == [] and s["device_baseline"] is None
    finally:
        httpd.stopping.set()
        httpd.shutdown()
        tailer.stop()
        httpd.server_close()


def test_demo_view_served_and_offline(srv):
    """?view=demo (single-screen video layout, ADR-0013) is the same offline page with a demo class."""
    port, _ = srv
    code, body = _get(port, "/?view=demo")
    assert code == 200 and b'id="proof"' in body and b"body.demo" in body
    assert b"http://" not in body and b"https://" not in body
    s = _wait(port, lambda s: s["summary"] is not None)
    assert "server_time" in s and "last_update" in s  # freshness indicator inputs


def test_stimulus_record_and_reset(srv):
    port, log = srv
    with open(log, "a") as f:
        f.write(json.dumps({"kind": "stimulus", "t_mono": 9.0, "mode": "pulse:50ms", "active": True,
                            "stimulus_kind": "selftest", "source": "icm20948-spi+selftest"}) + "\n")
    s = _wait(port, lambda s: s.get("stimulus") is not None)
    assert s["stimulus"]["active"] is True and s["stimulus"]["stimulus_kind"] == "selftest"
    with open(log, "a") as f:
        f.write(json.dumps({"kind": "stimulus", "t_mono": 9.06, "mode": "off", "active": False,
                            "stimulus_kind": "selftest", "source": "icm20948-spi+selftest"}) + "\n")
    s = _wait(port, lambda s: s["stimulus"]["active"] is False)


def test_rotation_keeps_history_and_drains_old_file(tmp_path):
    """Service log rotation (rename + new file) must neither lose the last records nor wipe the view."""
    import os

    from tiny_aero.dashboard.server import DashboardState, LogTailer

    log = tmp_path / "r.jsonl"
    st = DashboardState()
    tl = LogTailer(str(log), st, 0.01)
    def w(f, i):
        f.write(json.dumps({"kind": "window", "t_mono": i, "source": "x", "predicted": "normal", "probs": {}}) + "\n")
    with open(log, "w") as f:
        for i in range(3):
            w(f, i)
    tl.poll_once()
    assert st.total_windows == 3
    with open(log, "a") as f:  # written after the last poll, just before rotation
        w(f, 3)
    os.replace(log, tmp_path / "r.jsonl.1")
    with open(log, "w") as f:
        w(f, 4)
    tl.poll_once()
    tl.poll_once()
    assert st.total_windows == 5 and st.resets == 0
