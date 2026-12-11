"""Command line interface.

    python -m tiny_aero evaluate  --test-dir test-seti --backend auto --allow-cpu-fallback
    python -m tiny_aero replay    --input test-seti/ornekler/ornek_0001.csv --backend cpu [--realtime]
    python -m tiny_aero live      --backend tidl [--seconds 60]           # ICM-20948 on /dev/spidev0.3
    python -m tiny_aero synth     --mode vibration --seconds 10 --backend cpu   # sinusoid proxy: the UAV-trained
                                  # classifier labels it impact_or_shock (docs/LIMITATIONS.md); demo/test only
    python -m tiny_aero benchmark --backend cpu --iterations 2000
    python -m tiny_aero info

Live sensor input and replayed/synthetic input are always labelled with their source in the logs.
The default backend is "auto" = TIDL only; off the board use --backend cpu (or --allow-cpu-fallback).
"""

from __future__ import annotations

import argparse
import threading
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np

from . import __version__
from .inference import OnnxModel, default_model_dir


def _positive_int(v: str) -> int:
    try:
        n = int(v)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an integer: {v!r}") from None
    if n <= 0:
        raise argparse.ArgumentTypeError(f"must be > 0, got {n}")
    return n


def _nonneg_int(v: str) -> int:
    try:
        n = int(v)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an integer: {v!r}") from None
    if n < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {n}")
    return n


def _positive_float(v: str) -> float:
    try:
        f = float(v)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {v!r}") from None
    if not (f > 0 and f != float("inf")):
        raise argparse.ArgumentTypeError(f"must be a finite number > 0, got {v}")
    return f


def _nonneg_float(v: str) -> float:
    try:
        f = float(v)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {v!r}") from None
    if not (f >= 0 and f != float("inf")):
        raise argparse.ArgumentTypeError(f"must be a finite number >= 0, got {v}")
    return f


def _existing_file(v: str) -> str:
    if not Path(v).is_file():
        raise argparse.ArgumentTypeError(f"file not found: {v} (a typo would silently disable the layer)")
    return v


PROBE_TIMEOUT_S = 20.0  # TIDL availability probe for the runtime commands (DEMO-7: keep a failed probe short)


def _add_model_args(p: argparse.ArgumentParser, probe_default: float = PROBE_TIMEOUT_S) -> None:
    p.add_argument("--model-dir", default=str(default_model_dir()), help="folder with manifest.json")
    p.add_argument("--backend", choices=("tidl", "cpu", "auto"), default="auto")
    p.add_argument("--allow-cpu-fallback", action="store_true",
                   help="with --backend auto: run on CPU if TIDL is unavailable (reported, never silent)")
    p.add_argument("--threads", type=_positive_int, default=1)
    p.add_argument("--probe-timeout", type=_positive_float, default=probe_default, metavar="SECONDS",
                   help=f"TIDL availability probe timeout (child process), default {probe_default:g} s")


def _open_model(a) -> OnnxModel:
    m = OnnxModel(Path(a.model_dir), backend=a.backend, allow_cpu_fallback=a.allow_cpu_fallback, threads=a.threads,
                  probe_timeout_s=float(getattr(a, "probe_timeout", PROBE_TIMEOUT_S)))
    print(f"[tiny-aero] model={m.manifest.model_version} backend={m.info.active} "
          f"providers={m.info.session_providers}", file=sys.stderr)
    if m.info.fallback_reason:
        print(f"[tiny-aero] WARNING: running on CPU because: {m.info.fallback_reason}", file=sys.stderr)
    return m


def _log_stream(path: Optional[str]):
    from .events import JsonlLogger

    if path in (None, "-"):
        return JsonlLogger(sys.stdout), None
    f = open(path, "w", encoding="utf-8")
    return JsonlLogger(f), f


def _print_state(r, state) -> None:
    print(f"[{state.value:<17}] {r.source:<22} {r.predicted:<20} conf={r.confidence:.2f} "
          f"valid={int(r.valid)} infer={r.latency_ms:.2f}ms backend={r.backend}", file=sys.stderr)


def cmd_evaluate(a) -> int:
    from .evaluate import main_evaluate

    return main_evaluate(a)


def cmd_replay(a) -> int:
    from .runtime import StopFlag, run_stream
    from .sensors.csv_replay import CsvReplayProvider

    model = _open_model(a)
    logger, fh = _log_stream(a.log)
    stop = StopFlag().install()
    with CsvReplayProvider(Path(a.input), realtime=a.realtime, speed=a.speed) as prov:
        stats = run_stream(prov, model, logger, stride=a.stride, stop=stop, on_result=None if a.quiet else _print_state,
                           measure_e2e=a.realtime and a.speed == 1.0, device_baseline=a.baseline)
    if fh:
        fh.close()
    print(json.dumps(stats.summary()), file=sys.stderr)
    return 0


def cmd_live(a) -> int:
    from .runtime import StopFlag, ThreadedSource, identity_record, run_stream

    model = _open_model(a)
    logger, fh = _log_stream(a.log)
    stop = StopFlag().install()
    max_windows = None
    if a.seconds:
        max_windows = max(1, int(a.seconds * model.manifest.sample_rate_hz / a.stride))
    control = None
    if a.stimulus:
        from .stimulus import StimulusControl, control_file_writable

        if not control_file_writable(a.stimulus_control):
            raise SystemExit(f"stimulus control file not writable: {a.stimulus_control}")
        control = StimulusControl(a.stimulus_control)
        control.reset_file()  # every run starts with the stimulus OFF
    selftest = a.stimulus.startswith("selftest") if a.stimulus else False
    axes = {"selftest": "both", "selftest-accel": "accel", "selftest-gyro": "gyro"}.get(a.stimulus or "", "both")
    inner = make_live_source(model.manifest.sample_rate_hz, a, stimulus=control if selftest else None,
                             selftest_axes=axes)
    if control is not None and not selftest:
        from .stimulus import InjectingProvider

        inner = InjectingProvider(inner, control, kind=a.stimulus)
    if control is not None:
        what = ("SENSOR SELF-TEST actuation (real sensing element, board does not move)" if selftest
                else "SOFTWARE INJECTION added to real samples (not a physical event)")
        print(f"[tiny-aero] STIMULUS available: {a.stimulus} = {what}; control file {a.stimulus_control} "
              f"(scripts/stimulus.sh on|off|square <hz>|pulse <ms>)", file=sys.stderr)
    try:
        with inner as prov:
            print(f"[tiny-aero] LIVE sensor: {prov.source_id} @ {prov.nominal_rate_hz:.1f} Hz", file=sys.stderr)
            logger.write("identity", identity_record(model, source=prov.source_id))  # first record of the log
            src = ThreadedSource(prov, maxsize=int(10 * prov.nominal_rate_hz))  # 10 s of buffering
            stats = run_stream(src, model, logger, stride=a.stride, stop=stop, max_windows=max_windows,
                               device_baseline=a.baseline,
                               on_result=None if a.quiet else _print_state)
    finally:
        if fh:
            fh.close()
    print(json.dumps(stats.summary()), file=sys.stderr)
    return 0


def _windows_arg(v: str) -> int:
    n = int(v)
    if n <= 50:
        raise argparse.ArgumentTypeError("--windows must be > 50 (the first 50 windows are warm-up)")
    return n


DRY_RUN_PREFIX = "dryrun-sim:"


def make_live_source(rate_hz: float, a, **kw):
    """The ONE place that builds the streaming ICM-20948 provider (live, serve, learn, record).

    ``selftest`` uses :func:`_icm_provider` directly: it needs the chip's default configuration, not a
    divider derived from the model's rate.

    Chooses the sample-rate divider for ``rate_hz`` (warns if the chip cannot hit it within 1 %), applies
    ``--device``/``--spi-hz`` from ``a`` and honours the dry-run switch (:func:`_icm_provider`). Not opened.

    IMU read mode (:func:`imu_read_mode`): "poll" (default) or "fifo" (hardware FIFO, not yet verified on the
    O1). A self-test stimulus run always uses "poll": the stimulus is switched and labelled per read."""
    from .sensors.icm20948_spi import Icm20948Config, divider_for_rate, odr_hz

    div = divider_for_rate(rate_hz)
    if abs(odr_hz(div) - rate_hz) > 0.01 * rate_hz:
        print(f"[tiny-aero] WARNING: sensor ODR {odr_hz(div):.2f} Hz != requested rate {rate_hz} Hz",
              file=sys.stderr)
    mode = imu_read_mode(a)
    if mode == "fifo" and kw.get("stimulus") is not None:
        print("[tiny-aero] WARNING: self-test stimulus needs the polled read mode; using --imu-read-mode poll",
              file=sys.stderr)
        mode = "poll"
    if mode == "fifo":
        print("[tiny-aero] IMU read mode: fifo (hardware FIFO; NOT yet verified on the O1 board)", file=sys.stderr)
    return _icm_provider(Icm20948Config(sample_rate_div=div, read_mode=mode), a, **kw)


IMU_READ_MODE_ENV = "TINY_AERO_IMU_READ_MODE"


def imu_read_mode(a) -> str:
    """``--imu-read-mode`` if given, else $TINY_AERO_IMU_READ_MODE, else "poll" (the mode run on the O1).

    The environment variable lets an unchanged board-session script try the FIFO mode."""
    import os

    from .sensors.icm20948_spi import READ_MODES

    mode = getattr(a, "imu_read_mode", None) or os.environ.get(IMU_READ_MODE_ENV) or "poll"
    if mode not in READ_MODES:
        raise SystemExit(f"[tiny-aero] invalid IMU read mode {mode!r} (expected one of {', '.join(READ_MODES)})")
    return mode


def _icm_provider(cfg, a, **kw):
    """The live ICM-20948 provider, or - only with TINY_AERO_DRY_RUN=1 - the same driver on a simulated chip.

    Dry run exists to rehearse the board-session scripts without a board; its source id is prefixed with
    "dryrun-sim:" so logs, live_summary and the dashboard (allow-list) never treat it as live data."""
    import os

    from .sensors.icm20948_spi import Icm20948Provider

    if os.environ.get("TINY_AERO_DRY_RUN") != "1":
        return Icm20948Provider(config=cfg, device=a.device, speed_hz=getattr(a, "spi_hz", 1_000_000), **kw)
    import time as _t

    from .sensors.sim_icm20948 import SimIcm20948

    mg = float(os.environ.get("TINY_AERO_DRY_RUN_ST_MG", "100"))
    sim = SimIcm20948(_t.monotonic, st_accel_mg=mg, st_gyro_dps=mg / 5.0)
    prov = Icm20948Provider(config=cfg, transport=sim, **kw)
    prov.source_id = DRY_RUN_PREFIX + prov.source_id
    print(f"[tiny-aero] DRY RUN: simulated ICM-20948 (assumed self-test {mg:g} mg), NOT a real sensor",
          file=sys.stderr)
    return prov


def cmd_serve(a) -> int:
    """Unattended monitoring service (ADR-0014): config file, log rotation, auto-recovery, status.json."""
    import types

    from .runtime import StopFlag, ThreadedSource
    from .service import ConfigError, Service, load_config

    try:
        cfg = load_config(a.config)
    except ConfigError as exc:
        print(f"[tiny-aero] config error: {exc}", file=sys.stderr)
        return 2
    if a.log_dir:
        cfg["log_dir"] = a.log_dir
    if a.probe_timeout is not None:
        cfg["probe_timeout_s"] = a.probe_timeout
    if cfg["model_dir"] is None:
        cfg["model_dir"] = str(default_model_dir())

    def open_model(c):
        ns = types.SimpleNamespace(model_dir=c["model_dir"], backend=c["backend"],
                                   allow_cpu_fallback=c["allow_cpu_fallback"], threads=c["threads"],
                                   probe_timeout=c["probe_timeout_s"])
        return _open_model(ns)

    def open_source(c):
        from .contracts import ModelManifest

        m_rate = ModelManifest.load(Path(c["model_dir"]) / "manifest.json").sample_rate_hz
        prov = make_live_source(m_rate, types.SimpleNamespace(device=c["device"], spi_hz=c["spi_hz"],
                                                              imu_read_mode=c["imu_read_mode"]))
        prov.open()
        src = ThreadedSource(prov, maxsize=int(10 * prov.nominal_rate_hz))
        return src

    publisher = None
    try:
        if cfg["mavlink"]["enabled"]:
            from .mavlink_out import MavlinkPublisher

            mv = cfg["mavlink"]
            publisher = MavlinkPublisher(host=mv["host"], port=mv["port"], sysid=mv["sysid"], compid=mv["compid"],
                                         value_rate_hz=mv["rate_hz"])
        stop = StopFlag().install()
        svc = Service(cfg, open_model, open_source, stop=stop.event, publisher=publisher)
    except OSError as exc:  # unwritable log_dir, socket problems: one clear line, no traceback
        print(f"[tiny-aero] service start failed: {exc}", file=sys.stderr)
        return 2
    dash = None
    if cfg["dashboard"]["enabled"]:
        from .dashboard.server import make_server

        try:
            httpd, tailer, _ = make_server(str(svc.logger.path), cfg["dashboard"]["host"], cfg["dashboard"]["port"])
        except OSError as exc:
            print(f"[tiny-aero] dashboard port {cfg['dashboard']['port']} unavailable: {exc}", file=sys.stderr)
            svc.logger.close()
            return 2
        tailer.start()
        threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.25}, daemon=True).start()
        dash = (httpd, tailer)
        print(f"[tiny-aero] dashboard http://{cfg['dashboard']['host']}:{httpd.server_address[1]}/?view=demo",
              file=sys.stderr)
    timer = None
    if a.max_seconds:
        timer = threading.Timer(a.max_seconds, stop.event.set)
        timer.daemon = True  # must never keep the process alive after the service returned
        timer.start()
    print(f"[tiny-aero] service: log {svc.logger.path}, status {svc.status_path}", file=sys.stderr)
    try:
        return svc.run()
    finally:
        if timer is not None:
            timer.cancel()
        if dash:
            dash[0].stopping.set()
            dash[0].shutdown()
            dash[1].stop()
            dash[0].server_close()


SELFTEST_SNR_MIN = 5.0
# Pre-registered in ADR-0013 (amendment 2026-12-12); scripts/selftest_gate.py is the binding implementation
# that picks the take's stimulus kind (missing/failed/unreadable measurement -> labelled inject-vibration).
SELFTEST_VERDICT_RULE = ("pre-registered in ADR-0013 amendment 2026-12-12 (binding implementation: "
                         "scripts/selftest_gate.py): selftest if max over the accel axes of "
                         "|response|/noise_std >= 5 OR max over the gyro axes of |response|/noise_std >= 5, "
                         "else inject (labelled inject-vibration)")


def selftest_verdict(resp: dict) -> tuple:
    """Go/no-go rule for the self-test stimulus (ADR-0013 amendment 2026-12-12). ``resp[group] = (response_xyz, noise_std_xyz)``
    in the same unit, unrounded. Returns (verdict, {group: max |response|/noise_std})."""
    snr = {}
    for group, (r, n) in resp.items():
        best = 0.0
        for ri, ni in zip(r, n):
            ri, ni = abs(float(ri)), float(ni)
            if not np.isfinite(ri) or not np.isfinite(ni):
                continue
            ratio = ri / ni if ni > 0 else (float("inf") if ri > 0 else 0.0)
            best = max(best, ratio)
        snr[group] = best
    ok = any(v >= SELFTEST_SNR_MIN for v in snr.values())
    return ("selftest" if ok else "inject"), snr


def cmd_selftest(a) -> int:
    """Mean sensor output with self-test off/on per sensor group (DS-000189 §4.13 definition)."""
    import time as _time

    from .sensors.icm20948_spi import ACCEL_ST_BITS, GYRO_ST_BITS, Icm20948Config

    # Always the polled read mode: the response is averaged right after each set_self_test() call, and the
    # FIFO mode would first hand out frames queued before the switch (ADR-0013 measurement stays as run on the O1).
    cfg = Icm20948Config(read_mode="poll")
    n = max(10, int(a.seconds * cfg.odr_hz))

    def mean_std(prov):
        xs = []
        while len(xs) < n:
            s = prov.read()
            if s is None:
                raise SystemExit("sensor stream ended")
            xs.append(s.vector())
        x = np.asarray(xs)
        return x.mean(0), x.std(0)

    out = {"source": None, "odr_hz": cfg.odr_hz, "samples_per_state": n, "accel_fs_g": cfg.accel_fs_g,
           "gyro_fs_dps": cfg.gyro_fs_dps, "definition": "response = output(ST on) - output(ST off), DS-000189 4.13"}
    resp = {}
    with _icm_provider(cfg, a) as prov:
        out["source"] = prov.source_id
        for _ in range(int(0.3 * cfg.odr_hz)):  # settle after reset
            prov.read()
        off, noise = mean_std(prov)
        for name, masks, sl, unit, scale in (("accel", (ACCEL_ST_BITS, 0), slice(0, 3), "mg", 1000 / 9.80665),
                                             ("gyro", (0, GYRO_ST_BITS), slice(3, 6), "dps", 57.29577951308232)):
            try:
                prov.set_self_test(*masks)
                _time.sleep(0.2)
                for _ in range(int(0.2 * cfg.odr_hz)):
                    prov.read()
                on, _ = mean_std(prov)
            finally:
                prov.set_self_test(0, 0)  # never leave the sensor in self-test mode
            _time.sleep(0.2)
            for _ in range(int(0.2 * cfg.odr_hz)):
                prov.read()
            back, _ = mean_std(prov)
            resp[name] = ((on - off)[sl] * scale, noise[sl] * scale)
            out[name] = {"unit": unit, "response_xyz": [round(float(v), 3) for v in (on - off)[sl] * scale],
                         "return_error_xyz": [round(float(v), 3) for v in (back - off)[sl] * scale],
                         "noise_std_xyz": [round(float(v), 4) for v in noise[sl] * scale]}
    verdict, snr = selftest_verdict(resp)
    out["snr_max"] = {k: (round(v, 2) if np.isfinite(v) else None) for k, v in snr.items()}
    out["verdict"] = verdict
    out["verdict_rule"] = SELFTEST_VERDICT_RULE
    print(json.dumps(out, indent=2))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    return 0


def cmd_synth(a) -> int:
    from .runtime import StopFlag, run_stream
    from .sensors.synthetic import SyntheticProvider

    model = _open_model(a)
    logger, fh = _log_stream(a.log)
    rate = model.manifest.sample_rate_hz
    prov = SyntheticProvider(mode=a.mode, n_samples=int(a.seconds * rate), rate_hz=rate, seed=a.seed)
    with prov:
        stats = run_stream(prov, model, logger, stride=a.stride, stop=StopFlag().install(),
                           on_result=None if a.quiet else _print_state, measure_e2e=False,
                           device_baseline=a.baseline)
    if fh:
        fh.close()
    print(json.dumps(stats.summary()), file=sys.stderr)
    return 0


def cmd_record(a) -> int:
    """Record raw ICM-20948 data to CSV (SI units) for later labelling / fine-tuning. No inference."""
    import time

    from .runtime import StopFlag

    import csv as _csv

    from .io_csv import HEADER

    stop = StopFlag().install()
    n, t0 = 0, None
    out = Path(a.out)
    with open(out, "w", encoding="utf-8", newline="") as fh, \
            make_live_source(a.rate, a) as prov:
        w = _csv.writer(fh, lineterminator="\n")
        w.writerow(HEADER)
        print(f"[tiny-aero] RECORDING live {prov.source_id} @ {prov.nominal_rate_hz:.2f} Hz for {a.seconds} s "
              f"(label: {a.label})", file=sys.stderr)
        t_end = time.monotonic() + a.seconds
        for s in prov:  # rows are streamed to disk: constant memory for long recordings
            if stop or s.t_mono >= t_end:
                break
            if t0 is None:
                t0 = s.t_mono
            w.writerow([f"{s.t_mono - t0:.6f}"] + [f"{v:.6f}" for v in s.vector()])
            n += 1
        stats = dict(prov.stats.__dict__) if hasattr(prov.stats, "__dict__") else {}
    if n == 0:
        out.unlink(missing_ok=True)
        print("[tiny-aero] ERROR: no samples recorded", file=sys.stderr)
        return 1
    meta = {"label": a.label, "rate_hz": prov.nominal_rate_hz, "samples": n, "source": prov.source_id,
            "note": a.note, "stats": stats}
    Path(a.out).with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(meta), file=sys.stderr)
    return 0


def cmd_learn(a) -> int:
    """Learn this machine's own normal (no labels) and save device_baseline.json (ADR-0009)."""
    import time

    from .baseline import BaselineLearner, bands_feature_fn
    from .preprocessing import StreamWindower, ValidatorConfig, is_idle, to_input_tensor
    from .runtime import StopFlag, check_window

    model = _open_model(a)
    m = model.manifest
    if a.features == "embedding":
        if "embedding" not in model.output_names:
            print("[tiny-aero] ERROR: model has no 'embedding' output", file=sys.stderr)
            return 2

        def feat(x):
            return model.outputs(to_input_tensor(x, model.mean, model.std, m.accel_dc_removal))["embedding"][0]
    else:
        feat = bands_feature_fn(m.sample_rate_hz)
    gate = None if a.ignore_idle_gate else m.idle_gate
    learner = BaselineLearner(a.seconds, feat, kind=a.features, fs=m.sample_rate_hz, idle_gate=gate,
                              meta={"onnx_sha256": m.onnx_sha256, "model_version": m.model_version,
                                    "source": a.source, "note": a.note,
                                    # learned from at-rest windows too -> the monitor must score them as well,
                                    # otherwise an episode could never end when the machine returns to rest
                                    "learned_with_idle": bool(a.ignore_idle_gate)})
    if a.source == "live":
        from .runtime import ThreadedSource

        prov = make_live_source(m.sample_rate_hz, a)
    elif a.source == "replay":
        from .sensors.csv_replay import CsvReplayProvider

        prov = CsvReplayProvider(Path(a.input), realtime=False)
    else:
        from .sensors.synthetic import SyntheticProvider

        prov = SyntheticProvider(mode=a.mode, n_samples=int((a.seconds * 3 + 30) * m.sample_rate_hz),
                                 rate_hz=m.sample_rate_hz, seed=a.seed)
    win = StreamWindower(window=m.window, stride=a.stride, max_dt=5.0 / m.sample_rate_hz)
    vcfg = ValidatorConfig(sample_rate_hz=m.sample_rate_hz)
    stop = StopFlag().install()
    t_wall_end = time.monotonic() + (a.timeout if a.timeout > 0 else 3 * a.seconds + 30)
    baseline, last_print = None, -1
    with prov:
        source = ThreadedSource(prov) if a.source == "live" else prov
        for s in source:
            if stop or (a.source == "live" and time.monotonic() > t_wall_end):
                break
            out = win.push(s)
            if out is None:
                continue
            t, x = out
            rep = check_window(win, t, x, vcfg)  # same validity rule as monitoring (driver flags included)
            idle = bool(gate) and is_idle(x, gate)
            baseline = learner.update(float(t[-1]), x, valid=rep.ok, idle=idle)
            pct = int(100 * learner.progress)
            if pct // 10 != last_print // 10:
                last_print = pct
                print(f"[tiny-aero] learning {pct:3d}%  windows={learner.n_windows} "
                      f"skipped_idle={learner.skipped_idle} skipped_invalid={learner.skipped_invalid}", file=sys.stderr)
            if baseline is not None:
                break
    if baseline is None:
        st = learner.status()
        reason = ("signal below the idle gate (machine not running? use --ignore-idle-gate for very quiet machines)"
                  if st.get("skipped_idle", 0) > st.get("n_windows", 0) else "not enough valid operating time")
        print(f"[tiny-aero] ERROR: learning did not finish: {reason}; status={st}", file=sys.stderr)
        return 1
    baseline.save(Path(a.out))
    print(json.dumps({"saved": a.out, "feature_kind": baseline.kind, "windows": baseline.n_windows,
                      "learn_seconds": round(baseline.learn_seconds, 1), "threshold": round(baseline.threshold, 3)}))
    return 0


def cmd_benchmark(a) -> int:
    from .metrics import latency_summary
    from .runtime import peak_rss_mb

    model = _open_model(a)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1, 6, 1, model.manifest.window)).astype(np.float32)
    for _ in range(a.warmup):
        model.predict_window(x)
    lat = [model.predict_window(x)[1] for _ in range(a.iterations)]
    out = {"backend": model.info.active, "providers": model.info.session_providers,
           "iterations": a.iterations, "warmup": a.warmup, "threads": a.threads,
           **latency_summary(lat), "peak_rss_mb": peak_rss_mb(), "model_version": model.manifest.model_version}
    print(json.dumps(out, indent=2))
    return 0


def cmd_profile(a) -> int:
    from .profiler import main as profiler_main

    argv = ["--model-dir", a.model_dir, "--backend", a.backend, "--threads", str(a.threads),
            "--windows", str(a.windows), "--probe-timeout", str(a.probe_timeout)]
    if a.allow_cpu_fallback:
        argv.append("--allow-cpu-fallback")
    if a.out:
        argv += ["--out", a.out]
    if a.no_explain:
        argv.append("--no-explain")
    return int(profiler_main(argv) or 0)


def cmd_info(a) -> int:
    import platform

    info = {"tiny_aero": __version__, "python": platform.python_version(), "machine": platform.machine(),
            "numpy": np.__version__}
    try:
        import onnxruntime as ort

        info["onnxruntime"] = ort.__version__
        info["available_providers"] = ort.get_available_providers()
    except Exception as exc:  # pragma: no cover - environment dependent
        info["onnxruntime_error"] = str(exc)
    print(json.dumps(info, indent=2))
    return 0


def _add_read_mode_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--imu-read-mode", choices=("poll", "fifo"), default=None,
                   help="ICM-20948 read mode: poll (default, run on the O1) or fifo (hardware FIFO, not yet "
                        "verified on the board); default from $TINY_AERO_IMU_READ_MODE, else poll")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="tiny_aero", description="Tiny-Aero Edge AI IMU anomaly monitor")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("evaluate", help="evaluate on test-seti/ and write sonuc.json")
    _add_model_args(p, probe_default=180.0)  # the jury path keeps its long, unchanged probe timeout
    p.add_argument("--test-dir", help="default: $TEST_SETI")
    p.add_argument("--out-dir", help="default: $CIKTI_DIZINI")
    p.add_argument("--no-checksum", action="store_true")
    p.set_defaults(func=cmd_evaluate)

    for name, func, helptext in (("replay", cmd_replay, "replay a recorded CSV"),
                                 ("live", cmd_live, "live ICM-20948 IMU on the board"),
                                 ("synth", cmd_synth, "synthetic stream (demo/test only)")):
        p = sub.add_parser(name, help=helptext)
        _add_model_args(p)
        p.add_argument("--stride", type=_positive_int, default=32)
        p.add_argument("--log", default=None, help="JSONL output file ('-' = stdout)")
        p.add_argument("--quiet", action="store_true")
        p.add_argument("--baseline", default=None, type=_existing_file,
                       help="device_baseline.json from 'learn' (learn-and-monitor layer, ADR-0009)")
        if name == "replay":
            p.add_argument("--input", required=True)
            p.add_argument("--realtime", action="store_true")
            p.add_argument("--speed", type=_positive_float, default=1.0)
        if name == "live":
            p.add_argument("--device", default="/dev/spidev0.3")
            p.add_argument("--spi-hz", type=_positive_int, default=1_000_000,
                           help="SPI clock (<= 7 MHz per board DTS)")
            p.add_argument("--seconds", type=_nonneg_float, default=0.0, help="0 = until Ctrl+C")
            _add_read_mode_arg(p)
            p.add_argument("--stimulus", default=None,
                           choices=("selftest", "selftest-accel", "selftest-gyro", "inject-vibration", "inject-impact"),
                           help="remote-board stimulus (ADR-0013), switched with scripts/stimulus.sh; labelled in "
                                "the source id and log")
            p.add_argument("--stimulus-control", default="/tmp/tiny-aero-uyarim")
        if name == "synth":
            p.add_argument("--mode", default="rest",
                           choices=("rest", "vibration", "impact", "freeze", "saturation", "dropout", "bias"))
            p.add_argument("--seconds", type=_positive_float, default=10.0)
            p.add_argument("--seed", type=int, default=0)
        p.set_defaults(func=func)

    p = sub.add_parser("record", help="record raw live IMU data to CSV (no inference)")
    p.add_argument("--out", required=True)
    p.add_argument("--seconds", type=_positive_float, default=30.0)
    p.add_argument("--rate", type=_positive_float, default=375.0)
    p.add_argument("--label", default="unlabelled")
    p.add_argument("--note", default="")
    p.add_argument("--device", default="/dev/spidev0.3")
    p.add_argument("--spi-hz", type=_positive_int, default=1_000_000)
    _add_read_mode_arg(p)
    p.set_defaults(func=cmd_record)

    p = sub.add_parser("serve", help="unattended monitoring service: config file, log rotation, auto-recovery")
    p.add_argument("--config", default=None, help="JSON config (deploy/config.example.json); defaults otherwise")
    p.add_argument("--log-dir", default=None, help="override log_dir from the config")
    p.add_argument("--max-seconds", type=_nonneg_float, default=0.0, help="stop after this many seconds (testing)")
    p.add_argument("--probe-timeout", type=_positive_float, default=None, metavar="SECONDS",
                   help="override the config's probe_timeout_s (TIDL availability probe)")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("selftest", help="measure the ICM-20948 self-test response on the live sensor (ADR-0013)")
    p.add_argument("--seconds", type=_positive_float, default=1.0, help="averaging time per state")
    p.add_argument("--device", default="/dev/spidev0.3")
    p.add_argument("--spi-hz", type=_positive_int, default=1_000_000)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_selftest)

    p = sub.add_parser("learn", help="learn this machine's normal behaviour (no labels) -> device_baseline.json")
    _add_model_args(p)
    p.add_argument("--out", default="device_baseline.json")
    p.add_argument("--seconds", type=_positive_float, default=60.0, help="operating time to learn")
    p.add_argument("--source", choices=("live", "replay", "synth"), default="live")
    p.add_argument("--input", help="CSV for --source replay")
    p.add_argument("--mode", default="vibration", help="synthetic mode for --source synth (testing only)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--features", choices=("bands", "embedding"), default="bands")
    p.add_argument("--ignore-idle-gate", action="store_true", help="also learn from very quiet windows")
    p.add_argument("--timeout", type=_nonneg_float, default=0.0,
                   help="live: give up after this many seconds (0 = 3x+30)")
    p.add_argument("--stride", type=_positive_int, default=32)
    p.add_argument("--device", default="/dev/spidev0.3")
    p.add_argument("--spi-hz", type=_positive_int, default=1_000_000)
    p.add_argument("--note", default="")
    _add_read_mode_arg(p)
    p.set_defaults(func=cmd_learn)

    p = sub.add_parser("benchmark", help="inference latency benchmark")
    _add_model_args(p)
    p.add_argument("--iterations", type=_positive_int, default=2000)
    p.add_argument("--warmup", type=_nonneg_int, default=50)
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser("profile", help="per-stage latency profile (preprocessing, inference, health, novelty, ...)")
    _add_model_args(p)
    p.add_argument("--out", default=None)
    p.add_argument("--windows", type=_windows_arg, default=2000, help="measured windows + 50 warm-up (> 50)")
    p.add_argument("--no-explain", action="store_true")
    p.set_defaults(func=cmd_profile)

    p = sub.add_parser("info", help="environment info")
    p.set_defaults(func=cmd_info)
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.cmd == "learn" and a.source == "replay" and not a.input:
        ap.error("learn --source replay requires --input <file.csv>")
    from .inference import BackendUnavailable

    try:
        return int(a.func(a) or 0)
    except BackendUnavailable as exc:  # off the board: say what to do instead of a raw traceback
        print(f"[tiny-aero] ERROR: {exc}\n[tiny-aero] TIDL yalnızca O1 kartında (root, Edge AI ortamı) vardır. "
              "Kart dışında --backend cpu kullanın; değerlendirmede --allow-cpu-fallback geçiş yapar ve bunu "
              "raporlar (ADR-0005).", file=sys.stderr)
        return 2
