"""Remote-session tooling: rehearsal summary on a simulated board run, result packaging/unpacking safety."""

import base64
import hashlib
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import rehearsal_summary as rs  # noqa: E402


def _simulated_rehearsal_log(tmp_path, mg=100.0):
    pytest.importorskip("onnxruntime")
    from tiny_aero.events import JsonlLogger
    from tiny_aero.inference import OnnxModel, default_model_dir
    from tiny_aero.runtime import run_stream
    from tiny_aero.sensors.icm20948_spi import Icm20948Config, Icm20948Provider
    from tiny_aero.stimulus import StimulusControl
    from training.sim_icm import SimClock, SimIcm20948
    from training.simulate_remote_demo import learn

    model = OnnxModel(default_model_dir(), backend="cpu")
    bl = learn(model, mg, mg / 5, 10.0, seed=0)
    bp = tmp_path / "bl.json"
    bl.save(bp)
    clock = SimClock()
    sim = SimIcm20948(clock, mg, mg / 5, seed=3)
    t0 = {"t": None}
    sched = [(0, "off"), (5, "square 8"), (12, "off"), (20, "pulse 50 # 1")]

    def reader(_p):
        t = clock() - t0["t"]
        return [c for s, c in sched if t >= s][-1]

    ctl = StimulusControl("/x", reader=reader)
    prov = Icm20948Provider(Icm20948Config(), transport=sim, clock=clock, sleep=clock.sleep,
                            settle_sleep=clock.sleep, stimulus=ctl)
    log = tmp_path / "rehearsal.jsonl"
    with open(log, "w") as fh, prov:
        t0["t"] = clock()
        run_stream(prov, model, JsonlLogger(fh), max_windows=int(28 * 375 / 32), measure_e2e=False,
                   device_baseline=str(bp), spectrum_every_s=0)
    return log


def test_rehearsal_summary_on_simulated_run(tmp_path):
    log = _simulated_rehearsal_log(tmp_path)
    out = rs.summarize(rs.load(log))
    modes = [s["mode"] for s in out["segments"]]
    assert modes == ["square:8Hz", "pulse:50ms"]
    sq = out["segments"][0]
    assert sq["device_anomaly_latency_s"] is not None and sq["device_anomaly_latency_s"] < 1.0
    assert sq["episode_end_after_off_s"] is not None
    assert out["device_false_episodes_at_rest"] == 0
    assert out["source"] == "icm20948-spi+selftest" and out["stimulus_kinds"] == ["selftest"]
    assert out["segments"][1]["duration_s"] < 0.2  # pulse reverted to off by itself
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "rehearsal_summary.py"), str(log),
                        str(tmp_path / "o.json")], capture_output=True, text=True)
    assert r.returncode in (0, 3) and json.loads((tmp_path / "o.json").read_text())["windows"] > 0


def test_rehearsal_summary_flags_false_episode(tmp_path):
    recs = [{"kind": "stimulus", "t_mono": 10.0, "mode": "square:8Hz", "active": True, "stimulus_kind": "selftest"},
            {"kind": "device", "t_mono": 10.4, "state": "DEVICE_ANOMALY"},
            {"kind": "stimulus", "t_mono": 20.0, "mode": "off", "active": False, "stimulus_kind": "selftest"},
            {"kind": "device", "t_mono": 20.5, "state": "DEVICE_ANOMALY_END"},
            {"kind": "device", "t_mono": 40.0, "state": "DEVICE_ANOMALY"},
            {"kind": "window", "t_mono": 45.0, "predicted": "idle", "source": "icm20948-spi+selftest"}]
    p = tmp_path / "l.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in recs) + "\nnot json\n")
    out = rs.summarize(rs.load(p))
    assert out["segments"][0]["device_anomaly_latency_s"] == pytest.approx(0.4)
    assert out["segments"][0]["episode_end_after_off_s"] == pytest.approx(0.5)
    assert out["device_false_episodes_at_rest"] == 1
    assert rs.main([str(p), str(tmp_path / "o.json")]) == 3


def _paste(tmp_path, members, name="tiny-aero-o1-2026-12-12-101010.tar.gz", corrupt=False):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for path, data in members:
            ti = tarfile.TarInfo(path)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    raw = buf.getvalue()
    sha = hashlib.sha256(raw).hexdigest()
    b64 = base64.encodebytes(raw).decode()
    if corrupt:
        b64 = b64.replace(b64[10], "A" if b64[10] != "A" else "B", 1)
    p = tmp_path / "paste.txt"
    p.write_text(f"noise\n---- TINY-AERO-BASE64-BEGIN {name} sha256={sha}\n{b64}---- TINY-AERO-BASE64-END\nmore\n")
    return p


@pytest.fixture()
def team_copy(tmp_path):
    """Copy of the unpack script inside a fake team folder (it extracts relative to its own location)."""
    team = tmp_path / "team"
    (team / "scripts").mkdir(parents=True)
    (team / "benchmarks").mkdir()
    src = (ROOT / "scripts" / "unpack_results.sh").read_text()
    (team / "scripts" / "unpack_results.sh").write_text(src)
    return team


def test_unpack_valid(tmp_path, team_copy):
    p = _paste(tmp_path, [("o1_2026-12-12/OZET.md", b"# ok\n"), ("o1_2026-12-12/x.json", b"{}")])
    r = subprocess.run(["bash", str(team_copy / "scripts" / "unpack_results.sh"), str(p)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (team_copy / "benchmarks" / "o1_2026-12-12" / "OZET.md").read_text() == "# ok\n"


@pytest.mark.parametrize("members,corrupt", [
    ([("o1_2026-12-12/../../evil.txt", b"x")], False),
    ([("/etc/evil", b"x")], False),
    ([("other/file", b"x")], False),
    ([("o1_2026-12-12/OZET.md", b"x" * 500)], True),
])
def test_unpack_rejects(tmp_path, team_copy, members, corrupt):
    p = _paste(tmp_path, members, corrupt=corrupt)
    r = subprocess.run(["bash", str(team_copy / "scripts" / "unpack_results.sh"), str(p)], capture_output=True, text=True)
    assert r.returncode != 0
    assert not any((team_copy / "benchmarks").iterdir())
    assert not (tmp_path / "evil.txt").exists()


def test_session_scripts_parse():
    for s in ("remote_session.sh", "unpack_results.sh"):
        assert subprocess.run(["bash", "-n", str(ROOT / "scripts" / s)]).returncode == 0


def _rec(kind, t, **kw):
    return {"kind": kind, "t_mono": t, **kw}


def test_rehearsal_verdict_rules(tmp_path):
    base = [_rec("window", 1.0, predicted="idle", source="icm20948-spi+selftest"),
            _rec("stimulus", 10.0, mode="square:8Hz", active=True, stimulus_kind="selftest"),
            _rec("device", 10.4, state="DEVICE_ANOMALY"),
            _rec("stimulus", 20.0, mode="off", active=False, stimulus_kind="selftest"),
            _rec("device", 20.5, state="DEVICE_ANOMALY_END"),
            _rec("stimulus", 30.0, mode="pulse:50ms", active=True, stimulus_kind="selftest"),
            _rec("stimulus", 30.05, mode="off", active=False, stimulus_kind="selftest"),
            _rec("summary", 40.0, backend="tidl")]

    def run(recs):
        p = tmp_path / "l.jsonl"
        p.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
        return rs.main([str(p), str(tmp_path / "o.json")]), json.loads((tmp_path / "o.json").read_text())

    code, out = run(base)  # pulse undetected: informational only
    assert code == 0 and out["segments"][1]["required"] is False
    # an episode that ended BEFORE the stimulus went off and restarted (stuck) must fail
    stuck = base[:3] + [_rec("device", 12.0, state="DEVICE_ANOMALY_END"), _rec("device", 15.0, state="DEVICE_ANOMALY"),
                        base[3]] + base[5:]
    code, out = run(stuck)
    assert code == 3 and out["segments"][0]["episode_end_after_off_s"] is None
    # no summary record (live crashed) -> fail
    code, _ = run(base[:-1])
    assert code == 3


def test_dry_run_provider_is_labelled_and_never_live(monkeypatch, tmp_path):
    """TINY_AERO_DRY_RUN=1 swaps in the simulated chip; the source id must make it impossible to pass as live."""
    import argparse

    from tiny_aero.cli import DRY_RUN_PREFIX, _icm_provider
    from tiny_aero.dashboard.server import LIVE_PREFIXES
    from tiny_aero.sensors.icm20948_spi import Icm20948Config

    monkeypatch.setenv("TINY_AERO_DRY_RUN", "1")
    a = argparse.Namespace(device="/dev/spidev0.3", spi_hz=1_000_000)
    prov = _icm_provider(Icm20948Config(), a)
    assert prov.source_id.startswith(DRY_RUN_PREFIX) and not prov.source_id.startswith(LIVE_PREFIXES)
    with prov:
        s = prov.read()
    assert s.source.startswith(DRY_RUN_PREFIX) and abs(s.az - 9.80665) < 0.5
    # dry-run recordings are refused by the fine-tune loader
    from training.finetune_device import load_recordings

    t = np.arange(400) / 375.0
    x = np.zeros((400, 6))
    x[:, 2] = 9.80665
    from tiny_aero.io_csv import write_imu_csv

    write_imu_csv(tmp_path / "a.csv", t, x)
    (tmp_path / "a.json").write_text(json.dumps({"label": "normal", "source": prov.source_id}))
    with pytest.raises(SystemExit):
        load_recordings(tmp_path, ["normal", "abnormal_vibration", "impact_or_shock"], 375.0, 128, 64)
