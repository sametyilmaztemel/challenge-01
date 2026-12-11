"""Service mode (ADR-0014): config validation, log rotation, auto-recovery after sensor failure, clean stop."""

import json
import threading

import pytest

from tiny_aero.service import ConfigError, RotatingJsonlLogger, Service, load_config


def test_config_defaults_and_validation(tmp_path):
    c = load_config(None)
    assert c["backend"] == "tidl" and c["dashboard"]["host"] == "127.0.0.1" and not c["mavlink"]["enabled"]
    good = tmp_path / "c.json"
    good.write_text(json.dumps({"_comment": "x", "backend": "cpu", "mavlink": {"enabled": True, "port": 14551}}))
    c = load_config(str(good))
    assert c["backend"] == "cpu" and c["mavlink"]["port"] == 14551 and c["mavlink"]["sysid"] == 1
    for bad in ({"bakend": "cpu"}, {"backend": "gpu"}, {"mavlink": {"prot": 1}}, {"log_keep": 0},
                {"dashboard": {"host": "0.0.0.0"}}, {"restart_backoff_s": []}, {"mavlink": {"port": 70000}}, [1]):
        p = tmp_path / "b.json"
        p.write_text(json.dumps(bad))
        with pytest.raises(ConfigError):
            load_config(str(p))
    p = tmp_path / "broken.json"
    p.write_text("{not json")
    with pytest.raises(ConfigError):
        load_config(str(p))


def test_example_config_is_valid():
    from pathlib import Path

    load_config(str(Path(__file__).resolve().parents[1] / "deploy" / "config.example.json"))


def test_rotating_logger(tmp_path):
    lg = RotatingJsonlLogger(tmp_path / "t.jsonl", max_bytes=300, keep=2)
    for i in range(60):
        lg.write("x", {"i": i, "pad": "y" * 20})
    lg.close()
    files = sorted(p.name for p in tmp_path.iterdir())
    assert files == ["t.jsonl", "t.jsonl.1", "t.jsonl.2"] and lg.rotations >= 3
    for f in tmp_path.iterdir():
        assert f.stat().st_size < 400
        for line in f.read_text().splitlines():
            json.loads(line)  # every line intact across rotations


def _model():
    pytest.importorskip("onnxruntime")
    from tiny_aero.inference import OnnxModel, default_model_dir

    return OnnxModel(default_model_dir(), backend="cpu")


def _source_factory(fail_after=None):
    """Driver on the simulated chip; optionally the bus dies after `fail_after` data reads (per run)."""
    from tiny_aero.runtime import ThreadedSource
    from tiny_aero.sensors.icm20948_spi import Icm20948Config, Icm20948Provider
    from tiny_aero.sensors.sim_icm20948 import SimClock, SimIcm20948

    runs = {"n": 0}

    def open_source(cfg):
        runs["n"] += 1
        clock = SimClock()
        sim = SimIcm20948(clock)
        if fail_after is not None and runs["n"] == 1:
            orig = sim.xfer
            count = {"n": 0}

            def flaky(tx):
                if tx[0] & 0x80 and (tx[0] & 0x7F) == 0x2D:
                    count["n"] += 1
                    if count["n"] > fail_after:
                        raise OSError(5, "simulated bus failure")
                return orig(tx)
            sim.xfer = flaky
        prov = Icm20948Provider(Icm20948Config(), transport=sim, clock=clock, sleep=clock.sleep,
                                settle_sleep=clock.sleep)
        prov.open()
        return ThreadedSource(prov, maxsize=100000)
    return open_source, runs


def _cfg(tmp_path):
    c = load_config(None)
    c.update(log_dir=str(tmp_path / "logs"), backend="cpu", status_every_s=0.2, restart_backoff_s=[0, 0])
    return c


def test_service_recovers_from_sensor_failure_and_stops_cleanly(tmp_path):
    model = _model()
    stop = threading.Event()
    open_source, runs = _source_factory(fail_after=2000)
    seen = {"n": 0}

    class Pub:  # telemetry hook gets every window; it also ends the test after enough windows
        def on_window(self, r, state, snap):
            seen["n"] += 1
            if runs["n"] >= 2 and seen["n"] > 120:
                stop.set()

        def close(self):
            seen["closed"] = True

    svc = Service(_cfg(tmp_path), lambda c: model, open_source, stop=stop, sleep=lambda s: None,
                  publisher=Pub(), log=lambda *a, **k: None)
    assert svc.run() == 0
    recs = [json.loads(line) for line in open(tmp_path / "logs" / "tiny-aero.jsonl")]
    events = [r["event"] for r in recs if r["kind"] == "service"]
    assert events[0] == "start" and events[-1] == "stop"
    assert "run_error" in events and events.count("run_start") >= 2  # failed once, came back
    err = next(r for r in recs if r.get("event") == "run_error")
    assert "SensorError" in err["error"] or "OSError" in err["error"]
    status = json.loads((tmp_path / "logs" / "status.json").read_text())
    assert status["state"] == "STOPPED" and status["restarts"] == 1 and status["windows"] > 100
    assert status["backend"] == "cpu" and seen.get("closed") is True
    assert any(r["kind"] == "window" for r in recs)


def test_service_gives_up_after_max_restarts(tmp_path):
    model = _model()
    cfg = _cfg(tmp_path)
    cfg["max_restarts"] = 2

    def broken_source(c):
        raise OSError(19, "no such device")

    svc = Service(cfg, lambda c: model, broken_source, sleep=lambda s: None, log=lambda *a, **k: None)
    assert svc.run() == 1
    st = json.loads((tmp_path / "logs" / "status.json").read_text())
    assert st["restarts"] == 2 and "no such device" in st["last_error"]


def test_idle_windows_report_zero_anomaly_probability(tmp_path):
    model = _model()
    stop = threading.Event()
    open_source, _ = _source_factory()
    got = []

    class Pub:
        def on_window(self, r, state, snap):
            got.append((r.predicted, r.probs.get("normal")))
            if len(got) > 30:
                stop.set()

        def close(self):
            pass

    svc = Service(_cfg(tmp_path), lambda c: model, open_source, stop=stop, sleep=lambda s: None,
                  publisher=Pub(), log=lambda *a, **k: None)
    svc.run()
    idle = [p for lab, p in got if lab == "idle"]
    assert idle and all(p == 1.0 for p in idle)
    assert json.loads((tmp_path / "logs" / "status.json").read_text())["p_anomaly"] in (0.0, None)


def test_service_mavlink_end_to_end(tmp_path):
    """Service -> MavlinkPublisher -> UDP loopback -> pymavlink decode (heartbeat, named values, statustext)."""
    import socket

    mavutil = pytest.importorskip("pymavlink.mavutil")
    from tiny_aero.mavlink_out import MavlinkPublisher

    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(0.2)
    model = _model()
    stop = threading.Event()
    open_source, _ = _source_factory()
    pub = MavlinkPublisher(host="127.0.0.1", port=rx.getsockname()[1])
    n = {"w": 0}
    orig = pub.on_window

    def counting(r, state, snap):
        orig(r, state, snap)
        n["w"] += 1
        if n["w"] > 60:
            stop.set()
    pub.on_window = counting
    svc = Service(_cfg(tmp_path), lambda c: model, open_source, stop=stop, sleep=lambda s: None,
                  publisher=pub, log=lambda *a, **k: None)
    svc.run()
    mav = mavutil.mavlink.MAVLink(None)
    mav.robust_parsing = True
    msgs = []
    while True:
        try:
            data = rx.recv(4096)
        except OSError:
            break
        msgs += mav.parse_buffer(data) or []
    rx.close()
    types = {m.get_type() for m in msgs}
    assert {"HEARTBEAT", "NAMED_VALUE_FLOAT", "STATUSTEXT"} <= types
    names = {m.name for m in msgs if m.get_type() == "NAMED_VALUE_FLOAT"}
    assert {"TA_HLTH", "TA_PANOM", "TA_STATE"} <= names
    panom = [m.value for m in msgs if m.get_type() == "NAMED_VALUE_FLOAT" and m.name == "TA_PANOM"]
    assert max(panom) == 0.0  # board at rest -> idle gate -> no leaked anomaly probability
    hb = [m for m in msgs if m.get_type() == "HEARTBEAT"][0]
    assert hb.type == 18 and hb.get_srcComponent() == 191


def test_stop_works_even_when_no_window_ever_completes(tmp_path):
    """SIGTERM must be honoured if the source never yields (stalled bus) - review finding."""
    import time as _t

    model = _model()
    stop = threading.Event()

    class Stalled:
        def __init__(self):
            self.ev = threading.Event()
            self.provider = self
            self.source_id = "stalled"

        def __iter__(self):
            while not self.ev.wait(0.05):
                pass
            return iter(())

        def stop(self):
            self.ev.set()

        def close(self):
            pass

    svc = Service(_cfg(tmp_path), lambda c: model, lambda c: Stalled(), stop=stop, sleep=lambda s: None,
                  log=lambda *a, **k: None)
    t = threading.Thread(target=svc.run)
    t.start()
    _t.sleep(0.5)
    stop.set()
    t.join(3.0)
    assert not t.is_alive()
    assert json.loads((tmp_path / "logs" / "status.json").read_text())["state"] == "STOPPED"


def test_log_write_failure_does_not_crash_service(tmp_path):
    lg = RotatingJsonlLogger(tmp_path / "x.jsonl", 10_000, 2)

    class Full:
        def write(self, *_):
            raise OSError(28, "No space left on device")

        def flush(self):
            pass

        def tell(self):
            return 0

        def close(self):
            pass

    lg.stream = Full()
    lg.write("w", {"a": 1})  # must not raise
    assert lg.dropped == 1 and "No space" in lg.last_error and lg.stream is None
    lg.write("w", {"a": 2})  # reopens and writes again
    lg.close()
    assert json.loads((tmp_path / "x.jsonl").read_text().splitlines()[-1])["a"] == 2


@pytest.mark.parametrize("bad", [
    {"threads": 1.5}, {"stride": True}, {"max_restarts": "3"}, {"allow_cpu_fallback": "false"},
    {"dashboard": {"enabled": "false"}}, {"mavlink": {"rate_hz": "4"}}, {"mavlink": {"host": "gcs.local"}},
    {"mavlink": {"sysid": 0}}, {"restart_backoff_s": [0]}, {"baseline": "/nonexistent/baseline.json"},
    {"spi_hz": 50_000_000}, {"log_dir": ""},
])
def test_config_rejects_wrong_types(tmp_path, bad):
    p = tmp_path / "c.json"
    p.write_text(json.dumps(bad))
    with pytest.raises(ConfigError):
        load_config(str(p))


def test_status_shows_restarting_during_backoff(tmp_path):
    model = _model()
    cfg = _cfg(tmp_path)
    cfg.update(restart_backoff_s=[0.6], max_restarts=1)
    seen = []

    def broken(c):
        raise OSError(19, "no such device")

    def sleep(s):
        seen.append(json.loads((tmp_path / "logs" / "status.json").read_text()) if (tmp_path / "logs" / "status.json").exists() else None)
        threading.Event().wait(min(s, 0.05))

    svc = Service(cfg, lambda c: model, broken, sleep=sleep, log=lambda *a, **k: None)
    assert svc.run() == 1
    states = [s["state"] for s in seen if s]
    assert "RESTARTING" in states and all(s.get("health_index") is None for s in seen if s)
