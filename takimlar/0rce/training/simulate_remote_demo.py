"""Host simulation of the remote-board demo (ADR-0013) over a sweep of ASSUMED self-test magnitudes.

The real self-test response of the board's ICM-20948 is unknown until measured
(``python -m tiny_aero selftest`` on the board). This script answers: for which response size does the
pipeline (idle gate, CNN, learn-and-monitor) react to a self-test square wave, end the episode when it is
switched off, and stay quiet at rest? It runs the REAL driver code against ``training.sim_icm`` and the
deployed ONNX on CPU. Results are a simulation, never a board measurement.

python -m training.simulate_remote_demo --out benchmarks/dogrulama_2026-12-09/uzaktan_demo_simulasyon.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tiny_aero.baseline import BaselineLearner, bands_feature_fn  # noqa: E402
from tiny_aero.events import JsonlLogger  # noqa: E402
from tiny_aero.inference import OnnxModel  # noqa: E402
from tiny_aero.preprocessing import StreamWindower  # noqa: E402
from tiny_aero.runtime import run_stream  # noqa: E402
from tiny_aero.sensors.icm20948_spi import Icm20948Config, Icm20948Provider  # noqa: E402
from tiny_aero.stimulus import StimulusControl  # noqa: E402
from training.sim_icm import SimClock, SimIcm20948  # noqa: E402

# (start_s, command) relative to the start of monitoring; ends at TOTAL_S
SCHEDULE = [(0.0, "off"), (10.0, "square 8"), (20.0, "off"), (30.0, "square 3"), (40.0, "off"),
            (50.0, "pulse 50"), (55.0, "off")]
TOTAL_S = 62.0
ON_WINDOWS = [(10.0, 20.0, "square 8"), (30.0, 40.0, "square 3"), (50.0, 50.05, "pulse 50")]


class ListLogger(JsonlLogger):
    def __init__(self):
        self.records = []

    def write(self, kind, payload):
        d = payload if isinstance(payload, dict) else dict(payload.__dict__)
        self.records.append({"kind": kind, **d})

    def close(self):
        pass


def scheduled_reader(clock, t0):
    def read(_path):
        t = clock() - t0
        cmd = "off"
        for s, c in SCHEDULE:
            if t >= s:
                cmd = c
        return cmd
    return read


def learn(model, accel_mg, gyro_dps, seconds, seed):
    clock = SimClock()
    sim = SimIcm20948(clock, accel_mg, gyro_dps, seed=seed)
    m = model.manifest
    prov = Icm20948Provider(Icm20948Config(), transport=sim, clock=clock, sleep=clock.sleep,
                            settle_sleep=clock.sleep)
    learner = BaselineLearner(seconds, bands_feature_fn(m.sample_rate_hz), kind="bands", fs=m.sample_rate_hz,
                              idle_gate=None, meta={"learned_with_idle": True, "note": "simulated rest"})
    win = StreamWindower(window=m.window, stride=32, max_dt=5.0 / m.sample_rate_hz)
    with prov:
        for s in prov:
            out = win.push(s)
            if out is None:
                continue
            t, x = out
            bl = learner.update(float(t[-1]), x, valid=True, idle=False)
            if bl is not None:
                return bl
    raise RuntimeError("learning did not finish")


def run(model, accel_mg, gyro_dps, axes, baseline_path, seed):
    clock = SimClock()
    sim = SimIcm20948(clock, accel_mg, gyro_dps, seed=seed + 100)
    ctl = StimulusControl("/nonexistent", reader=scheduled_reader(clock, clock() + 0.0))
    prov = Icm20948Provider(Icm20948Config(), transport=sim, clock=clock, sleep=clock.sleep,
                            settle_sleep=clock.sleep, stimulus=ctl, selftest_axes=axes)
    log = ListLogger()
    n_win = int(TOTAL_S * model.manifest.sample_rate_hz / 32)
    with prov:
        t_start = clock()
        ctl._reader = scheduled_reader(clock, t_start)
        run_stream(prov, model, log, stride=32, max_windows=n_win, measure_e2e=False,
                   device_baseline=str(baseline_path), spectrum_every_s=0)
    return summarize(log.records, t_start, sim)


def summarize(records, t0, sim):
    wins = [r for r in records if r["kind"] == "window"]
    dev = [r for r in records if r["kind"] == "device"]
    ev = [r for r in records if r["kind"] == "event"]

    def in_on(t):
        return any(a <= t - t0 < b + 1.0 for a, b, _ in ON_WINDOWS)  # +1 s: window length/debounce tail

    rest = [w for w in wins if not in_on(w["t_mono"])]
    out = {"windows": len(wins), "self_test_register_writes": sim.self_test_toggles,
           "rest_label_counts": _counts(w["predicted"] for w in rest),
           "device_episodes": [], "fsm_alarm_episodes_at_rest": 0, "segments": []}
    starts = [(r["t_mono"] - t0, r) for r in dev if r["state"] == "DEVICE_ANOMALY"]
    ends = [r["t_mono"] - t0 for r in dev if r["state"] == "DEVICE_ANOMALY_END"]
    for s, r in starts:
        e = next((x for x in ends if x > s), None)
        out["device_episodes"].append({"start_s": round(s, 2), "end_s": None if e is None else round(e, 2),
                                       "score_over_threshold": round(r["score"] / r["threshold"], 2)})
    for a, b, name in ON_WINDOWS:
        seg = [w for w in wins if a <= w["t_mono"] - t0 < b + 1.0]
        det = [s for s, _ in starts if a <= s < b + 2.0]
        out["segments"].append({"stimulus": name, "label_counts": _counts(w["predicted"] for w in seg),
                                "device_anomaly_latency_s": round(det[0] - a, 2) if det else None})
    out["device_false_episodes_at_rest"] = sum(1 for s, _ in starts if not any(a <= s < b + 2.0 for a, b, _ in ON_WINDOWS))
    out["device_episode_unfinished_at_end"] = any(e["end_s"] is None for e in out["device_episodes"])
    alarm_states = ("ANOMALY", "SUSPECTED_ANOMALY")
    out["fsm_alarm_episodes_at_rest"] = sum(1 for r in ev if r["state"] in alarm_states and not in_on(r["t_mono"]))
    out["fsm_alarm_episodes_total"] = sum(1 for r in ev if r["state"] in alarm_states)
    return out


def _counts(it):
    d = {}
    for k in it:
        d[k] = d.get(k, 0) + 1
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=ROOT / "model")
    ap.add_argument("--accel-mg", type=float, nargs="+", default=[2, 5, 10, 25, 50, 100, 200, 400])
    ap.add_argument("--gyro-dps-per-100mg", type=float, default=20.0,
                    help="gyro response assumed proportional: dps per 100 mg of accel response")
    ap.add_argument("--axes", default="both", choices=("both", "accel", "gyro"))
    ap.add_argument("--learn-s", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--tmp", type=Path, default=Path("/tmp"))
    a = ap.parse_args()
    model = OnnxModel(a.model_dir, backend="cpu")
    rows = []
    for mg in a.accel_mg:
        dps = mg / 100.0 * a.gyro_dps_per_100mg
        bl = learn(model, mg, dps, a.learn_s, a.seed)
        bp = a.tmp / f"sim_baseline_{int(mg)}.json"
        bl.save(bp)
        res = run(model, mg, dps, a.axes, bp, a.seed)
        rows.append({"assumed_st_accel_mg": mg, "assumed_st_gyro_dps": dps, **res})
        seg = res["segments"]
        print(f"{mg:6.0f} mg / {dps:5.1f} dps: device latency "
              f"{[s['device_anomaly_latency_s'] for s in seg]} false@rest {res['device_false_episodes_at_rest']} "
              f"unfinished {res['device_episode_unfinished_at_end']} rest {res['rest_label_counts']}", flush=True)
    out = {"experiment": "remote demo simulation (ADR-0013)", "model_version": model.manifest.model_version,
           "backend": "cpu", "schedule": SCHEDULE, "axes": a.axes, "learn_s": a.learn_s,
           "note": "SIMULATION: driver code + simulated ICM-20948; self-test magnitudes are ASSUMED, not measured",
           "rows": rows}
    if a.out:
        a.out.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
