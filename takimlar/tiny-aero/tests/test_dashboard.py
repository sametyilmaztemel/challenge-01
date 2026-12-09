import http.client
import json
import threading
import time

import pytest

from tiny_aero.dashboard.server import make_server
from tiny_aero.events import Event, JsonlLogger, WindowResult


def _win(t, pred="normal", src="synthetic:rest"):
    p = 0.9
    return WindowResult(t, src, pred, p, {"normal": p, "abnormal_vibration": 0.05, "impact_or_shock": 0.05},
                        True, [], 0.2, "cpu", "test")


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
