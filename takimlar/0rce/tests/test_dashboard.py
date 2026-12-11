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
              and s["health"]["t_mono"] == 699.0 and s["explanations"][-1]["summary_tr"] == "ozet 24")
    # the store keeps 600 points; the API thins them evenly to 150 and always includes the newest one
    hh = s["health_history"]
    assert len(hh) == 150 and hh[-1]["t_mono"] == 699.0 and hh[0]["t_mono"] >= 100.0
    assert [p["t_mono"] for p in hh] == sorted(p["t_mono"] for p in hh)
    assert s["health"]["gyro_bias_dps"] == [0.1, -0.2, 0.3] and s["health"]["early_warning"] is True
    assert [e["summary_tr"] for e in s["explanations"]] == ["ozet 24"]  # only the newest (the page shows one)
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
    assert len(sg["freq_edges"]) == 49 and 0 < len(sg["frames"]) <= 60 and sg["encoding"] == "hex8"
    fr = sg["frames"][-1]
    # 48 bins, 2 hex digits each, on one 0..255 scale shared by all returned frames
    assert len(fr["accel"]) == 96 and len(fr["gyro"]) == 96 and fr["dom_accel"] is not None
    vals = [int(q["accel"][i:i + 2], 16) for q in sg["frames"] for i in range(0, 96, 2)]
    assert min(vals) == 0 and max(vals) == 255
    lo, hi = sg["scale"]["accel"]
    assert lo < hi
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
    assert b"@import" not in body and b"url(" not in body and b"<link" not in body  # no fonts/CDN/stylesheets
    s = _wait(port, lambda s: s["summary"] is not None)
    assert "server_time" in s and "last_update" in s  # freshness indicator inputs


def test_demo_view_headline_is_device_baseline():
    """The demo headline is learn-and-monitor; the UAV classifier is relabelled as out of domain (ADR-0018)."""
    from tiny_aero.dashboard.server import STATIC_INDEX
    html = STATIC_INDEX.read_text(encoding="utf-8")
    assert 'grid-template-areas:"dev spec" "dev uav"' in html  # device card spans the whole left column
    assert "Öğren ve izle" in html and 'id="cdev"' in html
    assert "eğitim alanı dışında (ADR-0018)" in html and "İHA sınıflandırıcısı" in html
    for k in ("Sağlayıcı", "Çıkarım (son pencere)", "İşlenen pencere", "Kart", "Edge AI", "veri tazeliği"):
        assert k in html  # proof strip
    # chained polling only: never two requests in flight
    assert "setTimeout(poll" in html and "setInterval(poll" not in html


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


# ------------------------------------------------------------------------------- payload, liveness, limits
def _synthetic_log_120s(tmp_path):
    """A 120 s synthetic run through the real runtime (CLI learn + synth) with an identity record first."""
    import signal

    from tiny_aero import cli
    from tiny_aero.inference import OnnxModel, default_model_dir
    from tiny_aero.runtime import identity_record

    old = {sg: signal.getsignal(sg) for sg in (signal.SIGINT, signal.SIGTERM)}
    try:
        bl, raw = tmp_path / "bl.json", tmp_path / "raw.jsonl"
        assert cli.main(["learn", "--source", "synth", "--backend", "cpu", "--seconds", "20", "--out", str(bl),
                         "--ignore-idle-gate"]) == 0
        assert cli.main(["synth", "--backend", "cpu", "--seconds", "120", "--mode", "vibration", "--quiet",
                         "--baseline", str(bl), "--log", str(raw)]) == 0
    finally:
        for sg, h in old.items():
            signal.signal(sg, h)
    log = tmp_path / "s120.jsonl"
    ident = identity_record(OnnxModel(default_model_dir(), backend="cpu"), source="synthetic:vibration")
    log.write_text(json.dumps({"kind": "identity", **ident}) + "\n" + raw.read_text())
    return log


def test_payload_small_for_120s_synthetic_log(tmp_path):
    import gzip

    log = _synthetic_log_120s(tmp_path)
    httpd, tailer, state = make_server(str(log), "127.0.0.1", 0, poll_interval=0.05)
    tailer.start()
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        port = httpd.server_address[1]
        s = _wait(port, lambda s: s["summary"] is not None, timeout=15)
        assert state.total_windows > 1000 and len(state.windows) == 600 and len(state.spectra) == 240
        assert s["identity"] is not None and s["identity"]["host_id"] and s["device_baseline"] is not None
        assert len(s["windows"]) <= 150 and len(s["spectrogram"]["frames"]) <= 60
        assert len(s["health_history"]) <= 150 and all("dev_ratio" in p for p in s["health_history"])
        code, raw = _get(port, "/api/state")
        assert code == 200 and len(raw) < 60_000, len(raw)  # one update, uncompressed
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        c.request("GET", "/api/state", headers={"Accept-Encoding": "gzip, deflate"})
        r = c.getresponse()
        body = r.read()
        c.close()
        assert r.getheader("Content-Encoding") == "gzip" and len(body) < len(raw) / 2
        assert json.loads(gzip.decompress(body))["total_windows"] == s["total_windows"]
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        c.request("GET", "/api/state", headers={"Accept-Encoding": "gzip;q=0, identity"})
        r = c.getresponse()
        assert r.getheader("Content-Encoding") is None and json.loads(r.read())["total_windows"]
        c.close()
    finally:
        httpd.stopping.set()
        httpd.shutdown()
        tailer.stop()
        httpd.server_close()


@pytest.mark.parametrize("source,live", [
    ("synthetic:rest", False), ("replay:flight.csv", False), ("dryrun-sim:icm20948-spi", False),
    ("dryrun-sim:icm20948-spi+selftest", False), ("icm20948-spi", True), ("icm20948-spi+selftest", True)])
def test_only_onboard_sensor_is_live(source, live):
    """Replay, synthetic and dry-run never show as LIVE, even when an identity record claims a live source."""
    from tiny_aero.dashboard.server import DashboardState
    st = DashboardState()
    st.add_line(json.dumps({"kind": "identity", "source": "icm20948-spi", "board_model": None}))
    st.add_line(json.dumps({"kind": "window", "t_mono": 1.0, "source": source, "predicted": "normal",
                            "probs": {"normal": 1.0}, "valid": True}))
    assert st.snapshot()["is_live"] is live


def _board_win(t):
    return json.dumps({"kind": "window", "t_mono": t, "source": "icm20948-spi+selftest", "predicted": "idle",
                       "confidence": 0.99, "probs": {"normal": 0.01, "abnormal_vibration": 0.99}, "valid": True})


def test_finished_or_stale_board_log_is_not_live(monkeypatch):
    """An archived board recording is not a live run: once the run ended (summary after the newest window)
    or no new window arrived for LIVE_MAX_AGE_S, is_live is False even though the source is the sensor."""
    from tiny_aero.dashboard import server as srvmod
    st = srvmod.DashboardState()
    st.add_line(_board_win(1.0))
    s = st.snapshot()
    assert s["is_live"] is True and s["not_live_reason"] is None
    st.add_line(json.dumps({"kind": "summary", "windows": 1.0}))
    s = st.snapshot()
    assert s["is_live"] is False and s["not_live_reason"] == "ended"
    st.add_line(_board_win(2.0))  # a new run appended to the same file is live again
    assert st.snapshot()["is_live"] is True
    now = time.time()
    monkeypatch.setattr(srvmod.time, "time", lambda: now + srvmod.LIVE_MAX_AGE_S + 1.0)
    s = st.snapshot()
    assert s["is_live"] is False and s["not_live_reason"] == "stale"
    st2 = srvmod.DashboardState()
    st2.add_line(json.dumps({"kind": "window", "t_mono": 1.0, "source": "synthetic:rest", "probs": {}}))
    assert st2.snapshot()["not_live_reason"] == "replay"


def test_real_board_log_replay_not_live():
    """The archived O1 board rehearsal log (ends with a summary) must never show as LIVE."""
    from pathlib import Path

    from tiny_aero.dashboard.server import DashboardState
    log = Path(__file__).resolve().parents[1] / "benchmarks/o1_2026-12-11/oturum_olcumleri_r2/rehearsal.jsonl"
    if not log.exists():
        pytest.skip("board rehearsal log not present")
    st = DashboardState()
    for ln in log.read_text().splitlines():
        st.add_line(ln)
    s = st.snapshot()
    assert s["source"].startswith("icm20948") and s["is_live"] is False and s["not_live_reason"] == "ended"


def _heavy_log_lines():
    """Every stored list at its cap, with large records (long reasons, many top features, full spectra)."""
    import random
    rnd = random.Random(0)
    tf = [{"feature": "g%s_band%d-%dHz" % ("xyz"[i % 3], i * 25, i * 25 + 25), "z": rnd.uniform(1, 60)}
          for i in range(8)]
    edges = [round(i * 3.90625, 2) for i in range(49)]  # 48 bins: the runtime default (spectrum.py)
    yield json.dumps({"kind": "identity", "board_model": "board", "host_id": "h" * 16, "source": "icm20948-spi",
                      "session_providers": ["TIDLExecutionProvider", "CPUExecutionProvider"]})
    reason = "H 23.3 < 73 for 12.3 s; main contributor impact_or_shock (ewma p=0.74) " * 4  # clipped to 120
    for i in range(700):
        t = 1000.0 + i * 0.1171875
        yield json.dumps({"kind": "window", "t_mono": t, "source": "icm20948-spi+selftest", "predicted": "idle",
                          "confidence": rnd.random(), "probs": {"normal": rnd.random(),
                                                                "abnormal_vibration": rnd.random(),
                                                                "impact_or_shock": rnd.random()},
                          "valid": True, "issues": [], "latency_ms": 1.8, "backend": "tidl",
                          "model_version": "tmn-w-375hz-dcyf-sev-v2", "severity": None})
        yield json.dumps({"kind": "spectrum", "t_mono": t, "freq_edges": edges,
                          "accel": [rnd.uniform(-6, 2) for _ in range(48)],
                          "gyro": [rnd.uniform(-6, 2) for _ in range(48)],
                          "dominant_hz_accel": rnd.uniform(0, 180), "dominant_hz_gyro": rnd.uniform(0, 180)})
        yield json.dumps({"kind": "event", "t_mono": t, "t_wall": 1.8e9 + t, "state": "SUSPECTED_ANOMALY",
                          "previous": "NORMAL", "label": "impact_or_shock", "confidence": rnd.random(),
                          "reason": reason})
        yield json.dumps({"kind": "health_event", "t_mono": t, "category": "health", "state": "EARLY_WARNING",
                          "previous": "OK", "reason": reason, "health_index": 23.25, "slope_per_min": 0.0})
        yield json.dumps({"kind": "novelty", "t_mono": t, "state": "NOVEL_PATTERN", "score": 12.5,
                          "threshold": 3.2, "nearest_class": "abnormal_vibration",
                          "cnn_prediction": "impact_or_shock", "top_features": tf})
        yield json.dumps({"kind": "device", "t_mono": t, "state": "DEVICE_ANOMALY", "feature_kind": "bands",
                          "score": 156.7, "threshold": 10.39, "top_features": tf})
        yield json.dumps({"kind": "health", "t_mono": t, "fsm_state": "NORMAL", "health_index": 50.0,
                          "sensor_health": 100.0, "reason": reason, "class_ewma": {"normal": 0.5},
                          "device_baseline": {"feature_kind": "bands", "threshold": 10.39, "last_score": 30.0,
                                              "active": True, "episodes": 3, "windows": 700,
                                              "novel_windows": 90}})
        if i % 10 == 0:
            yield json.dumps({"kind": "explanation", "t_mono": t, "state": "SUSPECTED_ANOMALY", "target": 2,
                              "target_class": "impact_or_shock", "target_prob": 0.99, "summary_tr": reason,
                              "axis_attribution": {a: {"share": 0.1, "drop": 0.2}
                                                   for a in ("ax", "ay", "az", "gx", "gy", "gz")},
                              "sensor_attribution": {"accel": {"share": 0.5}, "gyro": {"share": 0.5}},
                              "frequency_attribution": {"axis": "gz", "model_band_hz": [0, 25],
                                                        "bands": [{"band_hz": [k * 25, k * 25 + 25], "drop": 0.1}
                                                                  for k in range(8)]}})


def test_payload_small_with_every_list_at_cap():
    """Worst case: every list full, long records. One /api/state update stays under 60 KB uncompressed;
    the health/novelty/device rows are capped TOGETHER (the page's table shows the newest 40 of them)."""
    from tiny_aero.dashboard.server import API_EVENT_ROWS, DashboardState
    st = DashboardState()
    for ln in _heavy_log_lines():
        st.add_line(ln)
    assert len(st.device_events) == 50 and len(st.novelty) == 50 and len(st.health_events) == 50
    s = st.snapshot()
    rows = len(s["health_events"]) + len(s["novelty"]) + len(s["device_events"])
    assert rows <= API_EVENT_ROWS + 3  # + the pinned newest/anomaly records the cards read
    dev = [e for e in s["device_events"] if e["state"] == "DEVICE_ANOMALY"]
    assert len(dev[-1]["top_features"]) == 5 and all(len(e["top_features"]) == 1 for e in dev[:-1])
    assert "t_wall" not in s["events"][-1] and s["events"][-1]["state"] == "SUSPECTED_ANOMALY"
    assert len(s["events"][-1]["reason"]) <= 120 and len(s["health_events"][-1]["reason"]) <= 120
    raw = json.dumps(s, separators=(",", ":")).encode()  # as the server encodes it
    assert len(raw) < 60_000, len(raw)


def test_payload_small_for_real_board_log():
    from pathlib import Path

    from tiny_aero.dashboard.server import DashboardState
    log = Path(__file__).resolve().parents[1] / "benchmarks/o1_2026-12-11/oturum_olcumleri_r2/rehearsal.jsonl"
    if not log.exists():
        pytest.skip("board rehearsal log not present")
    st = DashboardState()
    lines = log.read_text().splitlines()
    for ln in lines:
        st.add_line(ln)
    dev = [ln for ln in lines if '"kind": "device"' in ln]
    for _ in range(10):  # replay its device events until that list is full (as in a longer demo)
        for ln in dev:
            st.add_line(ln)
    assert len(json.dumps(st.snapshot(), separators=(",", ":")).encode()) < 60_000


def test_identity_cleared_on_truncation():
    from tiny_aero.dashboard.server import DashboardState
    st = DashboardState()
    st.add_line(json.dumps({"kind": "identity", "board_model": "x", "session_providers": ["CPUExecutionProvider"]}))
    assert st.snapshot()["identity"]["board_model"] == "x"
    st.reset()
    assert st.snapshot()["identity"] is None


def test_timeouts_and_stream_caps(srv):
    from tiny_aero.dashboard.server import MAX_STREAMS, Handler
    assert Handler.timeout == 10.0
    port, _ = srv
    # loopback by default
    import inspect

    from tiny_aero.dashboard import server as srvmod
    assert inspect.signature(srvmod.make_server).parameters["host"].default == "127.0.0.1"
    conns = []
    try:
        for _ in range(MAX_STREAMS):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            c.request("GET", "/api/stream")
            r = c.getresponse()
            assert r.status == 200 and r.fp.readline().startswith(b"data: ")
            conns.append((c, r))
        assert _get(port, "/api/stream")[0] == 503  # over the cap
    finally:
        for c, _ in conns:
            c.close()


def test_stream_ends_after_max_duration(tmp_path):
    log = tmp_path / "rt.jsonl"
    _write(log)
    httpd, tailer, _ = make_server(str(log), "127.0.0.1", 0, poll_interval=0.05)
    httpd.stream_max_s = 0.5
    tailer.start()
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        port = httpd.server_address[1]
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        t0 = time.time()
        c.request("GET", "/api/stream")
        r = c.getresponse()
        r.read()  # returns only when the server closes the stream
        assert time.time() - t0 < 4.0
        c.close()
        code, _ = _get(port, "/api/stream")  # the slot was released
        assert code == 200
    finally:
        httpd.stopping.set()
        httpd.shutdown()
        tailer.stop()
        httpd.server_close()
