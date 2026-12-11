"""Remote-board stimuli (ADR-0013): control file, self-test register writes, software injection, logging."""

import json

import pytest

from tiny_aero.sensors import icm20948_spi as icm
from tiny_aero.sensors.icm20948_spi import Icm20948Config, Icm20948Provider
from tiny_aero.sensors.synthetic import SyntheticProvider
from tiny_aero.stimulus import InjectingProvider, StimulusControl, StimulusSpec, parse_spec
from training.sim_icm import SimClock, SimIcm20948


def test_parse_spec():
    assert parse_spec("off") == StimulusSpec("off")
    assert parse_spec("on") == StimulusSpec("on")
    assert parse_spec("square 8") == StimulusSpec("square", hz=8.0)
    assert parse_spec("square:2.5").hz == 2.5
    assert parse_spec("pulse 50") == StimulusSpec("pulse", ms=50.0)
    assert parse_spec("") == StimulusSpec("off")
    for bad in ("square", "square 0", "square 50", "pulse 1", "pulse 9999", "shake", "on 3"):
        with pytest.raises(ValueError):
            parse_spec(bad)


def _control(cmds):
    box = {"text": "off"}
    c = StimulusControl("/x", poll_s=0.0, reader=lambda _p: box["text"])
    return c, box


def test_control_square_pulse_and_safety_timeout():
    c, box = _control(None)
    assert c.active(0.0) is False
    box["text"] = "square 5"  # 0.1 s on, 0.1 s off
    assert c.active(1.0) is True and c.active(1.05) is True
    assert c.active(1.15) is False and c.active(1.25) is True
    box["text"] = "pulse 50"
    assert c.active(2.0) is True and c.active(2.04) is True and c.active(2.06) is False
    box["text"] = "on"
    assert c.active(3.0) is True
    assert c.active(3.0 + c.max_on_s + 1) is False  # auto-off
    assert c.spec.mode == "off"


def test_control_ignores_invalid_text_and_keeps_previous():
    c, box = _control(None)
    box["text"] = "on"
    assert c.active(0.0)
    box["text"] = "garbage"
    assert c.active(0.5) and c.last_error


def test_control_reset_file(tmp_path):
    p = tmp_path / "ctl"
    p.write_text("on\n")
    c = StimulusControl(str(p), poll_s=0.0)
    c.reset_file()
    assert p.read_text().strip() == "off" and c.active(0.0) is False
    p.write_text("square 4\n")
    assert c.active(1.0) is True


def _sim_provider(mg=200.0, axes="both", cmd="off"):
    clock = SimClock()
    sim = SimIcm20948(clock, st_accel_mg=mg, st_gyro_dps=40.0)
    box = {"text": cmd}
    ctl = StimulusControl("/x", poll_s=0.0, reader=lambda _p: box["text"])
    prov = Icm20948Provider(Icm20948Config(), transport=sim, clock=clock, sleep=clock.sleep,
                            settle_sleep=clock.sleep, stimulus=ctl, selftest_axes=axes)
    return prov, sim, box


def test_selftest_bits_written_and_cleared():
    prov, sim, box = _sim_provider(axes="accel")
    assert prov.source_id == "icm20948-spi+selftest"
    with prov:
        s = prov.read()
        assert s.meta["stimulus"] == 0 and s.meta["stimulus_mode"] == "off"
        box["text"] = "on"
        s = prov.read()
        assert s.meta["stimulus"] == 1 and s.meta["stimulus_mode"] == "on"
        assert sim.regs[2][icm.REG_B2_ACCEL_CONFIG_2] & icm.ACCEL_ST_BITS == icm.ACCEL_ST_BITS
        assert sim.regs[2].get(icm.REG_B2_GYRO_CONFIG_2, 0) & icm.GYRO_ST_BITS == 0  # accel only
        assert sim.bank == 0  # data reads stay in bank 0
        for _ in range(40):  # DLPF settles
            s = prov.read()
        assert s.az > 9.80665 + 1.5  # 200 mg response on z
    # closing with self-test on must clear the bits
    assert sim.regs[2][icm.REG_B2_ACCEL_CONFIG_2] & icm.ACCEL_ST_BITS == 0


def test_selftest_keeps_other_bits():
    prov, sim, box = _sim_provider()
    with prov:
        prov.select_bank(2)
        prov.write_register(icm.REG_B2_ACCEL_CONFIG_2, 0x02)  # DEC3_CFG
        prov.write_register(icm.REG_B2_GYRO_CONFIG_2, 0x05)  # GYRO_AVGCFG
        prov.select_bank(0)
        prov.set_self_test(icm.ACCEL_ST_BITS, icm.GYRO_ST_BITS)
        assert sim.regs[2][icm.REG_B2_ACCEL_CONFIG_2] == 0x1E
        assert sim.regs[2][icm.REG_B2_GYRO_CONFIG_2] == 0x3D
        prov.set_self_test(0, 0)
        assert sim.regs[2][icm.REG_B2_ACCEL_CONFIG_2] == 0x02 and sim.regs[2][icm.REG_B2_GYRO_CONFIG_2] == 0x05


def test_plain_provider_has_no_stimulus_meta():
    clock = SimClock()
    prov = Icm20948Provider(Icm20948Config(), transport=SimIcm20948(clock), clock=clock, sleep=clock.sleep,
                            settle_sleep=clock.sleep)
    assert prov.source_id == "icm20948-spi"
    with prov:
        s = prov.read()
    assert "stimulus" not in s.meta
    with pytest.raises(ValueError):
        Icm20948Provider(selftest_axes="z")


def test_injecting_provider_adds_signal_and_labels():
    box = {"text": "off"}
    ctl = StimulusControl("/x", poll_s=0.0, reader=lambda _p: box["text"])
    inner = SyntheticProvider(mode="rest", rate_hz=375.0, n_samples=2000, seed=1, accel_noise=0.0, gyro_noise=0.0)
    inj = InjectingProvider(inner, ctl, kind="inject-vibration")
    assert inj.source_id == "synthetic:rest+inject"
    with inj:
        s0 = inj.read()
        assert s0.meta["stimulus"] == 0 and "injected" not in s0.meta and s0.ax == 0.0
        box["text"] = "on"
        xs = [inj.read() for _ in range(100)]
    assert all(s.meta["injected"] and s.meta["stimulus"] == 1 for s in xs)
    assert max(abs(s.ax) for s in xs) > 2.0
    with pytest.raises(ValueError):
        InjectingProvider(inner, ctl, kind="selftest")


def test_run_stream_logs_stimulus_commands_not_toggles(tmp_path):
    from tiny_aero.events import JsonlLogger
    from tiny_aero.inference import OnnxModel, default_model_dir
    from tiny_aero.runtime import run_stream

    pytest.importorskip("onnxruntime")
    model = OnnxModel(default_model_dir(), backend="cpu")
    prov, sim, box = _sim_provider(mg=100.0)
    t = {"n": 0}
    sched = [(0, "off"), (400, "square 8"), (1600, "off")]

    def reader(_p):
        t["n"] += 1
        return [c for k, c in sched if t["n"] >= k][-1]

    prov.stimulus._reader = reader
    p = tmp_path / "log.jsonl"
    with open(p, "w") as fh, prov:
        run_stream(prov, model, JsonlLogger(fh), max_windows=70, measure_e2e=False, spectrum_every_s=0)
    recs = [json.loads(line) for line in open(p)]
    st = [r for r in recs if r["kind"] == "stimulus"]
    assert [r["mode"] for r in st] == ["off", "square:8Hz", "off"]
    assert st[1]["active"] is True and st[1]["stimulus_kind"] == "selftest"
    assert sim.self_test_toggles > 4  # the square wave really toggled the registers


def test_dashboard_reports_stimulus():
    from tiny_aero.dashboard.server import DashboardState

    s = DashboardState()
    s.add_line(json.dumps({"kind": "window", "source": "icm20948-spi+selftest", "predicted": "idle",
                           "t_mono": 1.0, "probs": {}}))
    s.add_line(json.dumps({"kind": "stimulus", "t_mono": 1.1, "mode": "square:8Hz", "active": True,
                           "source": "icm20948-spi+selftest"}))
    snap = s.snapshot()
    assert snap["is_live"] is True and snap["stimulus"]["mode"] == "square:8Hz"


def test_remote_demo_simulation_detects_and_recovers(tmp_path):
    """Driver + simulated chip + deployed model: self-test square wave -> device anomaly, rest -> quiet."""
    pytest.importorskip("onnxruntime")
    from tiny_aero.inference import OnnxModel, default_model_dir
    from training.simulate_remote_demo import learn, run

    model = OnnxModel(default_model_dir(), backend="cpu")
    bl = learn(model, 100.0, 20.0, 10.0, seed=0)
    assert bl.meta.get("learned_with_idle") is True
    bp = tmp_path / "bl.json"
    bl.save(bp)
    res = run(model, 100.0, 20.0, "both", bp, seed=0)
    lat = [s["device_anomaly_latency_s"] for s in res["segments"]]
    assert lat[0] is not None and lat[0] < 1.0 and lat[1] is not None
    assert res["device_false_episodes_at_rest"] == 0
    assert res["device_episode_unfinished_at_end"] is False
    assert set(res["rest_label_counts"]) == {"idle"}


def test_repeated_command_with_nonce_is_new_and_pulse_reverts_off():
    c, box = _control(None)
    box["text"] = "pulse 50 # 1"
    assert c.active(1.0) is True and c.active(1.06) is False
    assert c.spec.mode == "off"  # finished pulse is OFF (banner/log must not keep saying on)
    box["text"] = "pulse 50 # 2"  # same command again -> fires again
    assert c.active(2.0) is True
    box["text"] = "on # 3"
    assert c.active(3.0) and not c.active(3.0 + c.max_on_s + 1)
    box["text"] = "on # 4"  # 'on' after the auto-off works
    assert c.active(200.0) is True


def test_reset_file_is_world_writable_and_replaces_stale(tmp_path):
    import os
    import stat

    p = tmp_path / "ctl"
    p.write_text("on # stale\n")
    os.chmod(p, 0o600)
    c = StimulusControl(str(p), poll_s=0.0)
    c.reset_file()
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o666
    assert parse_spec(p.read_text()).mode == "off"


def test_partial_self_test_write_is_still_cleared_on_close():
    prov, sim, box = _sim_provider()
    with prov:
        real = sim._write
        calls = {"n": 0}

        def flaky(reg, val):  # fail the ACCEL_CONFIG_2 write after GYRO_CONFIG_2 succeeded
            if sim.bank == 2 and reg == icm.REG_B2_ACCEL_CONFIG_2 and val & icm.ACCEL_ST_BITS and calls["n"] == 0:
                calls["n"] += 1
                raise OSError(5, "simulated EIO")
            real(reg, val)

        sim._write = flaky
        with pytest.raises(OSError):
            prov.set_self_test(icm.ACCEL_ST_BITS, icm.GYRO_ST_BITS)
        assert sim.regs[2][icm.REG_B2_GYRO_CONFIG_2] & icm.GYRO_ST_BITS  # gyro bits were left on
        sim._write = real
    assert sim.regs[2][icm.REG_B2_GYRO_CONFIG_2] & icm.GYRO_ST_BITS == 0  # ...and close() cleared them


def test_stimulus_script_validates_and_writes_nonce(tmp_path):
    import subprocess
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "stimulus.sh"
    ctl = tmp_path / "ctl"
    env = {"TINY_AERO_STIMULUS_CONTROL": str(ctl), "PATH": "/usr/bin:/bin"}
    assert subprocess.run(["bash", str(script), "on"], env=env, capture_output=True).returncode == 1  # no file
    ctl.write_text("off\n")
    for bad in (["square", "50"], ["square", "x"], ["pulse", "1"], ["shake"]):
        assert subprocess.run(["bash", str(script), *bad], env=env, capture_output=True).returncode == 2
    assert subprocess.run(["bash", str(script), "square", "8"], env=env, capture_output=True).returncode == 0
    text = ctl.read_text()
    assert "#" in text and parse_spec(text) == StimulusSpec("square", hz=8.0)


def test_reset_file_mode_set_on_descriptor_and_never_follows_symlink(tmp_path):
    import os
    import stat

    target = tmp_path / "victim"
    target.write_text("keep\n")
    os.chmod(target, 0o600)
    ctl_path = tmp_path / "ctl"
    ctl = StimulusControl(str(ctl_path))
    ctl.reset_file()
    assert ctl_path.read_text() == "off\n" and stat.S_IMODE(ctl_path.stat().st_mode) == 0o666
    ctl_path.unlink()
    os.symlink(target, ctl_path)  # a planted symlink is removed and replaced, never written through
    ctl.reset_file()
    assert not ctl_path.is_symlink() and ctl_path.read_text() == "off\n"
    assert target.read_text() == "keep\n" and stat.S_IMODE(target.stat().st_mode) == 0o600
