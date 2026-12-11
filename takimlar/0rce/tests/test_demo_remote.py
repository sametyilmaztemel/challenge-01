"""scripts/demo_remote.sh (--prepare/--show/--cpu/--auto-stimulus/--stop), the self-test go/no-go rule
(scripts/selftest_gate.py, ADR-0013 amendment 2026-12-12) and the compact live view (scripts/live_ticker.py).

Everything runs without root and without a board: either a dry run (TINY_AERO_DRY_RUN=1: simulated IMU, CPU)
or fake system tools on PATH. Nothing is written into the repository (TINY_AERO_BOARD_OUT, baseline and
state live in a temporary copy of the team folder)."""

import gzip
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import live_ticker as lt  # noqa: E402
import selftest_gate as sg  # noqa: E402

O1_SELFTEST = ROOT / "benchmarks" / "o1_2026-12-11" / "oturum_olcumleri" / "selftest.json"
O1_REHEARSAL = ROOT / "benchmarks" / "o1_2026-12-11" / "oturum_olcumleri_r2" / "rehearsal.jsonl"


# ------------------------------------------------------------------------------------------ selftest_gate
def _st(acc_r, acc_n, gy_r, gy_n, source="icm20948-spi"):
    return {"source": source, "accel": {"response_xyz": acc_r, "noise_std_xyz": acc_n},
            "gyro": {"response_xyz": gy_r, "noise_std_xyz": gy_n}}


def test_gate_on_the_real_o1_measurement_says_selftest():
    data = json.loads(O1_SELFTEST.read_text())
    kind, why = sg.decide(data, "selftest")
    assert kind == "selftest" and ">= 5" in why
    assert sg.group_ratio(data["accel"]) > 5 and sg.group_ratio(data["gyro"]) > 5


@pytest.mark.parametrize("data,req,want", [
    (_st([4.0, 1, 1], [1, 1, 1], [0.1, 0, 0], [1, 1, 1]), "selftest", "inject-vibration"),   # 4 < 5
    (_st([5.0, 1, 1], [1, 1, 1], [0.1, 0, 0], [1, 1, 1]), "selftest", "selftest"),           # boundary
    (_st([-6.0, 1, 1], [1, 1, 1], [0, 0, 0], [1, 1, 1]), "selftest", "selftest"),            # |response|
    (_st([1, 1, 1], [1, 1, 1], [50, 0, 0], [1, 1, 1]), "selftest", "selftest"),              # gyro alone
    (_st([1, 1, 1], [1, 1, 1], [50, 0, 0], [1, 1, 1]), "selftest-accel", "inject-vibration"),
    (_st([1, 1, 1], [1, 1, 1], [50, 0, 0], [1, 1, 1]), "selftest-gyro", "selftest-gyro"),
    (_st([1, 1, 1], [1, 1, 1], [1, 0, 0], [1, 1, 1]), "inject-impact", "inject-impact"),     # injection kept
    (_st([1, 0, 0], [0, 0, 0], [0, 0, 0], [1, 1, 1]), "selftest", "selftest"),               # zero noise
    ({"accel": {}, "gyro": None}, "selftest", "inject-vibration"),                            # no numbers
    (None, "selftest", "inject-vibration"),                                                    # no file
])
def test_gate_rule(data, req, want):
    assert sg.decide(data, req)[0] == want


def test_gate_cli_missing_file_falls_back_and_marks_simulated(tmp_path, capsys):
    assert sg.main([str(tmp_path / "nope.json")]) == 2
    assert capsys.readouterr().out.strip() == "inject-vibration"
    p = tmp_path / "s.json"
    p.write_text(json.dumps(_st([100, 0, 0], [1, 1, 1], [0, 0, 0], [1, 1, 1], source="dryrun-sim:icm20948-spi")))
    assert sg.main([str(p)]) == 0
    out = capsys.readouterr()
    assert out.out.strip() == "selftest" and "SİMÜLE" in out.err


# ------------------------------------------------------------------------------------------ live_ticker
def test_ticker_prints_changes_and_one_status_line_per_period():
    lines, clock = [], {"t": 0.0}
    t = lt.Ticker(every_s=1.0, out=lines.append, clock=lambda: clock["t"], stamp=lambda: "T")
    t.feed({"kind": "health", "device_baseline": {"last_score": 3.0, "threshold": 10.0}})
    for i in range(5):  # 5 windows in 0.4 s -> one status line
        clock["t"] = i * 0.1
        t.feed({"kind": "window", "predicted": "idle", "backend": "cpu", "latency_ms": 1.0})
    assert len(lines) == 1 and "CPU" in lines[0] and "skor   3.0/10.0" in lines[0]
    t.feed({"kind": "stimulus", "mode": "square:8Hz", "active": True, "stimulus_kind": "selftest"})
    t.feed({"kind": "device", "state": "DEVICE_ANOMALY", "score": 90.0, "threshold": 10.0,
            "top_features": [{"feature": "gx_band0-25Hz", "z": 9}]})
    t.feed({"kind": "event", "state": "ANOMALY", "previous": "SUSPECTED_ANOMALY"})  # status only, no line
    t.feed({"kind": "device", "state": "DEVICE_ANOMALY_END"})
    text = "\n".join(lines)
    assert "uyarım AÇIK square:8Hz" in text and "öz-test, simüle" in text
    assert "CİHAZ ANOMALİSİ" in text and "normale döndü" in text and "sınıflandırıcı" not in text
    assert len(lines) == 4
    t.feed({"kind": "summary", "windows": 7, "invalid_windows": 0, "backend": "cpu", "infer_mean_ms": 0.5})
    assert "arka uç CPU" in t.final() and "cihaz anomalisi bölümü 1" in t.final()


def test_ticker_never_shows_the_stale_episode_score_after_the_anomaly_ends():
    lines, clock = [], {"t": 0.0}
    t = lt.Ticker(every_s=1.0, out=lines.append, clock=lambda: clock["t"], stamp=lambda: "T")
    t.feed({"kind": "health", "device_baseline": {"last_score": 3.0, "threshold": 9.0}})
    t.feed({"kind": "device", "state": "DEVICE_ANOMALY", "score": 99.3, "threshold": 9.0})
    t.feed({"kind": "window", "predicted": "idle", "backend": "cpu", "latency_ms": 1.0})
    assert "cihaz ANOMALİ" in lines[-1] and "99.3/9.0" in lines[-1]
    t.feed({"kind": "device", "state": "DEVICE_ANOMALY_END"})  # what baseline.py writes: no score
    clock["t"] = 1.0
    t.feed({"kind": "window", "predicted": "idle", "backend": "cpu", "latency_ms": 1.0})
    assert "cihaz normal" in lines[-1] and "skor -" in lines[-1] and "99.3" not in lines[-1]
    t.feed({"kind": "health", "device_baseline": {"last_score": 4.0, "threshold": 9.0}})
    clock["t"] = 2.0
    t.feed({"kind": "window", "predicted": "idle", "backend": "cpu", "latency_ms": 1.0})
    assert "skor   4.0/9.0" in lines[-1]
    # an end record that carries its own score is used directly
    t.feed({"kind": "device", "state": "DEVICE_ANOMALY", "score": 50.0, "threshold": 9.0})
    t.feed({"kind": "device", "state": "DEVICE_ANOMALY_END", "score": 2.5, "threshold": 9.0})
    clock["t"] = 3.0
    t.feed({"kind": "window", "predicted": "idle", "backend": "cpu", "latency_ms": 1.0})
    assert "cihaz normal" in lines[-1] and "skor   2.5/9.0" in lines[-1]


def test_ticker_follows_the_real_o1_rehearsal_log():
    lines = []
    t = lt.Ticker(every_s=0, out=lines.append)
    assert lt.follow(O1_REHEARSAL, t, poll_s=0.0) is True
    assert sum("CİHAZ ANOMALİSİ" in ln for ln in lines) == t.device_episodes >= 2
    assert t.summary and "TIDL" in t.final()


def test_ticker_stops_when_the_live_process_is_gone(tmp_path):
    p = tmp_path / "l.jsonl"
    p.write_text('{"kind":"window","predicted":"idle","backend":"tidl"}\n{"kind":"wind')  # cut mid-line
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "live_ticker.py"), str(p), "--pid", str(dead.pid)],
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 3 and "özet yok" in r.stdout


# ------------------------------------------------------------------------------------------ demo_remote.sh
def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture()
def demo(tmp_path):
    """Copy of the team scripts in a temp team folder + PATH shims; returns a runner."""
    team = tmp_path / "team"
    (team / "scripts").mkdir(parents=True)
    for f in ("demo_remote.sh", "stimulus.sh", "live_ticker.py", "selftest_gate.py"):
        (team / "scripts" / f).write_text((ROOT / "scripts" / f).read_text())
    (team / "src").symlink_to(ROOT / "src")
    (team / "model").symlink_to(ROOT / "model")
    fake = tmp_path / "bin"
    fake.mkdir()
    state = tmp_path / "state"
    state.mkdir()
    # python3 -> the test interpreter (keeps the venv); the TIDL probe can be forced to succeed
    (fake / "python3").write_text(
        "#!/bin/bash\n"
        'if [ "${1:-}" = -c ] && [ -f "$FAKE_STATE/tidl_ok" ] && [[ "${2:-}" == *TIDL_PROBE_OK* ]]; then\n'
        "  echo \"TIDL_PROBE_OK tidl ['TIDLExecutionProvider']\"; exit 0; fi\n"
        f'exec "{sys.executable}" "$@"\n')
    (fake / "id").write_text('#!/bin/bash\n[ "${1:-}" = -u ] && { echo "${FAKE_UID:-1000}"; exit 0; }\n'
                             'exec /usr/bin/id "$@"\n')
    for f in fake.iterdir():
        f.chmod(0o755)
    imu = tmp_path / "spidev0.3"
    imu.write_text("")
    port = _free_port()

    def env(dry=True, uid=1000, **extra):
        e = {"PATH": f"{fake}:/usr/bin:/bin:/usr/sbin:/sbin", "HOME": str(tmp_path), "TMPDIR": str(tmp_path),
             "FAKE_STATE": str(state), "FAKE_UID": str(uid), "TINY_AERO_BOARD_OUT": str(tmp_path / "out"),
             "TINY_AERO_STIMULUS_CONTROL": str(tmp_path / "ctl"), "TINY_AERO_DASH_PORT": str(port),
             "TINY_AERO_BOOT_ID_FILE": str(state / "boot_id"), "TINY_AERO_THERMAL_DIR": str(tmp_path / "thermal"),
             "TINY_AERO_LEARN_S": "2", "TINY_AERO_SELFTEST_S": "0.2", "TINY_AERO_PROBE_S": "5",
             "TINY_AERO_IMU_DEV": str(imu), "TERM": "dumb"}
        if dry:
            e["TINY_AERO_DRY_RUN"] = "1"
        e.update(extra)
        return e

    def run(*args, timeout=180, **kw):
        if not (state / "boot_id").exists():
            (state / "boot_id").write_text("boot-a\n")
        return subprocess.run(["bash", str(team / "scripts" / "demo_remote.sh"), *args], capture_output=True,
                              text=True, env=env(**kw), timeout=timeout)

    run.team, run.tmp, run.state, run.env, run.port = team, tmp_path, state, env, port
    yield run
    subprocess.run(["bash", str(team / "scripts" / "demo_remote.sh"), "--stop"], env=env(), capture_output=True,
                   timeout=30)


def test_demo_script_parses_and_help_lists_new_flags(demo):
    assert subprocess.run(["bash", "-n", str(ROOT / "scripts" / "demo_remote.sh")]).returncode == 0
    r = demo("--help")
    assert r.returncode == 0
    for flag in ("--prepare", "--show", "--cpu", "--auto-stimulus", "--stop", "inject-vibration"):
        assert flag in r.stdout
    assert not r.stdout.splitlines()[0].startswith("#")


@pytest.mark.parametrize("args,extra", [
    (("shake",), {}),                                   # old positional form still validated
    (("--stimulus", "shake"), {}),
    (("--bogus",), {}),
    (("--show", "--seconds", "x"), {}),
    (("--show", "--auto-stimulus"), {"TINY_AERO_AUTO_TIMELINE": "10 wobble 3"}),
])
def test_demo_rejects_bad_arguments(demo, args, extra):
    r = demo(*args, **extra)
    assert r.returncode == 2, r.stdout + r.stderr
    assert not (demo.tmp / "out").exists()


def test_show_without_prepare_says_what_to_do(demo):
    r = demo("--show")
    assert r.returncode == 1 and "--prepare" in r.stdout


def test_prepare_on_board_needs_root(demo):
    r = demo("--prepare", dry=False, uid=1000)
    assert r.returncode == 1 and "root" in r.stdout


def test_prepare_fails_fast_with_clear_message_when_tidl_is_missing(demo):
    """Real interpreter, no TIDL on this machine: the probe must fail quickly and point at --setup / --cpu."""
    pytest.importorskip("onnxruntime")
    t0 = time.monotonic()
    r = demo("--prepare", dry=False, uid=0, timeout=120)
    assert r.returncode == 2, r.stdout + r.stderr
    assert "TIDL açılmadı" in r.stdout and "--setup" in r.stdout and "--prepare --cpu" in r.stdout
    assert time.monotonic() - t0 < 60
    assert not (demo.team / ".demo_remote_state").exists()


def test_cpu_fallback_is_refused_while_tidl_works(demo):
    (demo.state / "tidl_ok").touch()
    r = demo("--prepare", "--cpu", dry=False, uid=0)
    assert r.returncode == 2 and "yalnızca TIDL açılmadığında" in r.stdout, r.stdout + r.stderr
    assert "CPU ARKA UCU" not in r.stdout


def _board_state(demo, be="tidl", dash=""):
    bl = demo.tmp / "bl.json"
    bl.write_text("{}")
    (demo.state / "boot_id").write_text("boot-a\n")
    (demo.team / ".demo_remote_state").write_text(
        f"BE={be}\nKIND=selftest\nBASELINE={bl}\nLOG={demo.tmp}/l.jsonl\nDIR={demo.tmp}\nPORT=1\n"
        f"DASH_PID={dash}\nBOOT=boot-a\nDRY=0\nCPU={1 if be == 'cpu' else 0}\n")


def test_show_cpu_is_refused_after_a_tidl_prepare(demo):
    _board_state(demo, be="tidl")
    r = demo("--show", "--cpu", dry=False, uid=0)
    assert r.returncode == 2 and "yalnızca TIDL açılmadığında" in r.stdout, r.stdout + r.stderr
    assert "CPU ARKA UCU" not in r.stdout and "== kimlik" not in r.stdout
    assert not (demo.tmp / "out").exists()


def test_legacy_cpu_is_refused_while_tidl_works(demo):
    (demo.state / "tidl_ok").touch()
    r = demo("--cpu", dry=False, uid=0)
    assert r.returncode == 2 and "yalnızca TIDL açılmadığında" in r.stdout, r.stdout + r.stderr
    assert "TIDL denemesi" in r.stdout or "tidl        : açıldı" in r.stdout
    assert "CPU ARKA UCU" not in r.stdout


@pytest.mark.skipif(os.geteuid() == 0, reason="needs a pid this user cannot signal")
def test_stop_keeps_the_state_when_the_dashboard_cannot_be_killed(demo):
    # pid 1 stands in for a dashboard owned by another user (root): kill fails with EPERM
    ps = demo.tmp / "bin" / "ps"
    ps.write_text('#!/bin/bash\necho "python3 -m tiny_aero.dashboard --log x --port 1"\n')
    ps.chmod(0o755)
    _board_state(demo, be="tidl", dash="1")
    r = demo("--stop", dry=False, uid=1000)
    assert r.returncode == 1 and "kapatılamadı" in r.stdout and "sudo" in r.stdout, r.stdout + r.stderr
    assert "durduruldu" not in r.stdout
    assert (demo.team / ".demo_remote_state").exists()
    ps.unlink()
    (demo.team / ".demo_remote_state").unlink()


def test_take_files_are_handed_to_the_sudo_user(demo):
    """Under sudo the take folder is chowned to SUDO_USER after --prepare (chown is a logging shim here)."""
    pytest.importorskip("onnxruntime")
    log = demo.state / "chown.log"
    for name, body in (("chown", f'echo "$@" >> "{log}"\n'),
                       ("runuser", 'shift 3; exec "$@"\n')):  # runuser -u <user> -- cmd...
        f = demo.tmp / "bin" / name
        f.write_text("#!/bin/bash\n" + body)
        f.chmod(0o755)
    r = demo("--prepare", uid=0, SUDO_USER="operator")
    assert r.returncode == 0, r.stdout + r.stderr
    takes = demo.tmp / "out" / "demo_cekim"
    assert f"-R operator {takes}" in log.read_text()


def test_show_refuses_a_prepare_from_another_boot(demo):
    bl = demo.tmp / "bl.json"
    bl.write_text("{}")
    (demo.team / ".demo_remote_state").write_text(
        f"BE=cpu\nKIND=selftest\nBASELINE={bl}\nLOG={demo.tmp}/l.jsonl\nDIR={demo.tmp}\nPORT=1\nDASH_PID=\n"
        "BOOT=boot-old\nDRY=1\n")
    r = demo("--show")
    assert r.returncode == 1 and "yeniden başladı" in r.stdout


def test_prepare_show_stop_dry_run_end_to_end(demo):
    """--prepare (self-test rule, baseline, dashboard, READY) -> --show --auto-stimulus --cpu banner -> --stop."""
    pytest.importorskip("onnxruntime")
    r = demo("--prepare", "--cpu")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "KURU ÇALIŞTIRMA" in r.stdout and "TIDL BU OTURUMDA YOK - CPU ARKA UCU" in r.stdout
    ready = [ln for ln in r.stdout.splitlines() if ln.startswith("READY ")]
    assert ready and "backend=cpu" in ready[0] and "stimulus=selftest" in ready[0]
    assert f"dashboard=127.0.0.1:{demo.port}" in ready[0]
    takes = demo.tmp / "out" / "demo_cekim"
    st = list(takes.glob("selftest_*.json"))
    assert st and json.loads(st[0].read_text())["source"].startswith("dryrun-sim")
    assert list(takes.glob("baseline_*.json"))
    state = (demo.team / ".demo_remote_state").read_text()
    assert "BE=cpu" in state and "CPU=1" in state

    r = demo("--show", "--auto-stimulus", TINY_AERO_AUTO_TIMELINE="1 off,3 square 8,3 off")
    assert r.returncode == 0, r.stdout + r.stderr
    out = r.stdout
    assert out.count("== kimlik") == 1 and "kernel      :" in out and "edgeai      :" in out
    assert "onnxruntime :" in out and "açık kalma  :" in out and "SoC sıcaklık:" in out
    assert "TIDL BU OTURUMDA YOK - CPU ARKA UCU" in out and "öz-test" in out
    assert "UYARIM KOMUTU: square 8" in out and "CİHAZ ANOMALİSİ" in out and "özet:" in out
    assert len([ln for ln in out.splitlines() if "| CPU " in ln]) >= 3  # compact status lines, CPU label
    txt = next(takes.glob("take_*.txt")).read_text()
    assert "UYARIM KOMUTU: square 8" in txt and "== kimlik" not in txt
    assert socket.gethostname().split(".")[0] not in txt
    recs = [json.loads(x) for x in gzip.open(next(takes.glob("take_*.jsonl.gz")), "rt") if x.strip()]
    wins = [x for x in recs if x["kind"] == "window"]
    assert wins and {w["backend"] for w in wins} == {"cpu"}  # what the dashboard shows as "CPU"
    assert any(x["kind"] == "stimulus" and x.get("active") for x in recs)
    assert (demo.tmp / "ctl").read_text().split()[0] == "off"

    pid = [ln.split("=", 1)[1] for ln in state.splitlines() if ln.startswith("DASH_PID=")][0]
    r = demo("--stop")
    assert r.returncode == 0 and "pano kapatıldı" in r.stdout
    assert not (demo.team / ".demo_remote_state").exists()
    time.sleep(0.5)
    assert subprocess.run(["kill", "-0", pid], capture_output=True).returncode != 0


def test_show_ctrl_c_stops_cleanly(demo):
    """Manual (two-terminal) flow: --show runs until Ctrl+C; SIGINT to the whole group ends with a summary."""
    pytest.importorskip("onnxruntime")
    assert demo("--prepare", "--stimulus", "inject-vibration").returncode == 0
    p = subprocess.Popen(["bash", str(demo.team / "scripts" / "demo_remote.sh"), "--show"], env=demo.env(),
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    try:
        lines, t0 = [], time.monotonic()
        while time.monotonic() - t0 < 60:
            ln = p.stdout.readline()
            lines.append(ln)
            if "cihaz normal" in ln:
                break
        # manual stimulus from a "second terminal" while the take runs
        s = subprocess.run(["bash", str(demo.team / "scripts" / "stimulus.sh"), "on"], env=demo.env(),
                           capture_output=True, text=True)
        assert s.returncode == 0, s.stderr
        time.sleep(1.5)
        os.killpg(p.pid, signal.SIGINT)
        rest, _ = p.communicate(timeout=60)
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)
    out = "".join(lines) + rest
    assert p.returncode == 0, out
    assert "yazılım enjeksiyonu" in out and "özet:" in out and "uyarım AÇIK" in out
    assert (demo.tmp / "ctl").read_text().split()[0] == "off"


# ------------------------------------------------------------------------------------------ remote_session rule
def test_remote_session_applies_the_rule_from_todays_selftest_json(tmp_path):
    team = tmp_path / "team"
    (team / "scripts").mkdir(parents=True)
    for f in ("remote_session.sh", "selftest_gate.py"):
        (team / "scripts" / f).write_text((ROOT / "scripts" / f).read_text())
    out = tmp_path / "out"
    env = {"PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin", "HOME": str(tmp_path), "TMPDIR": str(tmp_path),
           "TINY_AERO_BOARD_OUT": str(out), "TINY_AERO_PROC_STAT": str(tmp_path / "stat")}
    if not (Path(sys.executable).parent / "python3").exists():
        pytest.skip("python3 not next to the test interpreter")
    boot = int(time.time()) - 3600
    (tmp_path / "stat").write_text(f"cpu 1 2 3\nbtime {boot}\n")

    def rule(*args):
        r = subprocess.run(["bash", str(team / "scripts" / "remote_session.sh"), "--stimulus-rule", *args],
                           capture_output=True, text=True, env=env, timeout=60)
        assert r.returncode == 0, r.stdout + r.stderr
        return r.stdout.strip().splitlines()[-1]

    # no measurement: the least-claiming label (ADR-0013 amendment), a requested injection is kept
    assert rule() == "uyarım: inject-vibration" and not out.exists()
    assert rule("--stimulus", "selftest-gyro") == "uyarım: inject-vibration"
    assert rule("--stimulus", "inject-impact") == "uyarım: inject-impact"
    out.mkdir()
    (out / "selftest.json").write_text(O1_SELFTEST.read_text())
    assert rule() == "uyarım: selftest"
    os.utime(out / "selftest.json", (boot - 60, boot - 60))  # written before this boot: maybe another board
    assert rule() == "uyarım: inject-vibration"
    (tmp_path / "stat").unlink()  # boot time unknown on a real run: freshness unproven, not used
    assert rule() == "uyarım: inject-vibration"
    (tmp_path / "stat").write_text(f"btime {boot}\n")
    (out / "selftest.json").write_text(O1_SELFTEST.read_text())
    (out / "selftest.json").write_text(json.dumps(_st([2, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 1])))
    assert rule() == "uyarım: inject-vibration"
    assert rule("--stimulus", "inject-impact") == "uyarım: inject-impact"
    (out / "selftest.json").write_text("{broken")
    assert rule() == "uyarım: inject-vibration"
    assert not (out / "OZET.md").exists()  # the check-only mode records nothing
