"""End-to-end validation of the deployed monitor on continuous real flight streams (never the test split).

1. Calibrate HealthTracker thresholds on TRAIN flights (healthy ones for false alarms) and write
   model/health_calibration.json.
2. Replay TRAIN and VAL flights (IMU 0, airborne segment, 375 Hz, stride 32) through the exact runtime
   logic (StreamWindower + validator + Monitor) and report per flight: time in each FSM state, alarm
   episodes, time to first ANOMALY, EARLY_WARNING raises, novelty episodes (per minute).
3. Synthetic gradual-degradation proxy (clearly labelled): a val healthy stream whose vibration
   component is cross-faded into a val faulty stream over 120 s; reports when EARLY_WARNING and
   ANOMALY fire. Real gradual-degradation flights do not exist in the dataset.

python -m training.validate_monitor [--no-calibrate]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tiny_aero.contracts import SensorSample  # noqa: E402
from tiny_aero.health import HealthConfig  # noqa: E402
from tiny_aero.inference import OnnxModel  # noqa: E402
from tiny_aero.monitor import Monitor  # noqa: E402
from tiny_aero.preprocessing import StreamWindower, ValidatorConfig, resample_uniform, validate_window  # noqa: E402
from training.prepare_data import contiguous_segments, load_flight  # noqa: E402

FS = 375.0
STRIDE = 32


def flight_stream(raw_dir: Path, flight: str, cfg):
    data = load_flight(raw_dir / f"{flight}.mat", imu_ids=(0,), rpm_threshold=cfg["rpm_threshold"],
                       margin_s=cfg["airborne_margin_s"])
    t, x = data[0]
    seg = max(contiguous_segments(t, 0.05), key=lambda s: s.stop - s.start)  # longest contiguous part
    tg, xg = resample_uniform(t[seg], x[seg], FS)
    return tg - tg[0], xg


def run(model, t, x, source, health_cfg=None, novelty_k=4, event_cfg=None, explain=True):
    mon = Monitor(model, stride=STRIDE, health_cfg=health_cfg, novelty_k=novelty_k, explain_alarms=explain,
                  event_cfg=event_cfg)
    win = StreamWindower(window=model.manifest.window, stride=STRIDE, max_dt=5 / FS)
    vcfg = ValidatorConfig(sample_rate_hz=FS)
    states, hist, recs = [], [], []
    for i in range(len(t)):
        out = win.push(SensorSample(float(t[i]), source, i, *map(float, x[i])))
        if out is None:
            continue
        tw, xw = out
        rep = validate_window(tw, xw, vcfg)
        r, records = mon.process(float(tw[-1]), xw, rep, source)
        states.append(mon.fsm.state.value)
        hist.append((r.t_mono, mon.health.health_index, mon.health.slope_per_min, r.probs.get("normal", 0.0)))
        recs += [(k, p) for k, p in records]
    return mon, states, np.array(hist), recs


def summarize(name, kind, mon, states, hist, recs, dur):
    n = len(states)
    frac = {s: round(states.count(s) / n, 4) for s in sorted(set(states))}
    alarm_eps = sum(1 for k, p in recs if k == "event" and p["state"] == "ANOMALY")
    t_anom = next((p["t_mono"] for k, p in recs if k == "event" and p["state"] == "ANOMALY"), None)
    ew = [p for k, p in recs if k == "health_event" and p.get("state") == "EARLY_WARNING"]
    nov = sum(1 for k, p in recs if k == "novelty" and p["state"] == "NOVEL_PATTERN")
    mins = dur / 60.0
    return {"flight": name, "kind": kind, "duration_s": round(dur, 1), "windows": n, "state_fraction": frac,
            "anomaly_episodes": alarm_eps, "anomaly_episodes_per_min": round(alarm_eps / mins, 3),
            "t_first_anomaly_s": None if t_anom is None else round(t_anom, 2),
            "early_warnings": len(ew), "early_warnings_per_min": round(len(ew) / mins, 3),
            "t_first_early_warning_s": round(ew[0]["t_mono"], 2) if ew else None,
            "novelty_episodes": nov, "novelty_episodes_per_min": round(nov / mins, 3),
            "mean_p_normal": round(float(hist[:, 3].mean()), 4),
            "health_index_after_warmup": {"min": round(float(hist[hist[:, 0] > 30, 1].min()), 2) if (hist[:, 0] > 30).any() else None,
                                          "median": round(float(np.median(hist[hist[:, 0] > 30, 1])), 2) if (hist[:, 0] > 30).any() else None},
            "explanations": mon.n_explanations}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-calibrate", action="store_true")
    a = ap.parse_args()
    cfg = json.loads((ROOT / "training/configs/dataset_375hz.json").read_text())
    raw = Path(cfg["raw_dir"]).expanduser()
    model = OnnxModel(ROOT / "model", backend="cpu")
    t0 = time.time()
    streams = {f: flight_stream(raw, f, cfg) for s in ("train", "val") for f in cfg["split"][s]}

    # ---- 1. calibration on TRAIN healthy flights (no val/test involvement)
    calib_path = ROOT / "model" / "health_calibration.json"
    if not a.no_calibrate:
        base = HealthConfig(warn_level=-1.0, slope_k=1e9)  # disable warnings to observe the healthy range
        hmins, slopes = [], []
        for f in cfg["split"]["train"]:
            if not f.startswith("NO_FAULT"):
                continue
            t, x = streams[f]
            _, _, hist, _ = run(model, t, x, f"replay:{f}", health_cfg=base)
            warm = hist[hist[:, 0] > base.warmup_s]
            hmins.append(float(warm[:, 1].min()))
            slopes.append(float(warm[:, 2].min()))
        warn_level = max(10.0, min(hmins) - 10.0)
        slope_k = max(10.0, 1.5 * abs(min(slopes)))
        calib = {"config": {"warn_level": round(warn_level, 2), "slope_k": round(slope_k, 2),
                            "slope_h_max": round(min(95.0, min(hmins)), 2)},
                 "fitted_on": "TRAIN healthy flights only: " + ", ".join(f for f in cfg["split"]["train"] if f.startswith("NO_FAULT")),
                 "rule": "warn_level = max(10, min(H after warm-up) - 10); slope_k = max(10, 1.5 x |most negative slope|); "
                         "slope_h_max = min(95, min(H))",
                 "onnx_sha256": model.manifest.onnx_sha256,
                 "observed": {"min_health_index": [round(v, 2) for v in hmins], "min_slope_per_min": [round(v, 2) for v in slopes]},
                 "model_version": model.manifest.model_version}
        calib_path.write_text(json.dumps(calib, indent=2) + "\n")
        print("calibration:", json.dumps(calib["config"]), calib["observed"])

    from tiny_aero.monitor import load_health_config

    hcfg = load_health_config(ROOT / "model")
    # ---- 2. replay all train/val flights with the deployed configuration
    results = []
    for split in ("train", "val"):
        for f in cfg["split"][split]:
            t, x = streams[f]
            mon, states, hist, recs = run(model, t, x, f"replay:{f}", health_cfg=HealthConfig(**asdict(hcfg)))
            res = summarize(f, split, mon, states, hist, recs, float(t[-1] - t[0]))
            results.append(res)
            print(f"{split:5s} {f:12s} dur {res['duration_s']:5.1f}s pN {res['mean_p_normal']:.2f} "
                  f"ANOM {res['state_fraction'].get('ANOMALY', 0):.2f} eps/min {res['anomaly_episodes_per_min']:.2f} "
                  f"t1 {res['t_first_anomaly_s']} EW {res['early_warnings']} NOV/min {res['novelty_episodes_per_min']:.2f} "
                  f"Hmin {res['health_index_after_warmup']['min']}")

    # ---- 3. synthetic gradual degradation proxy (val flights only; clearly synthetic)
    tn, xn = streams[cfg["split"]["val"][0]]          # healthy val flight
    tf, xf = streams[cfg["split"]["val"][-1]]         # faulty val flight (10% chip)
    total_s, ramp_start, ramp_len = 220.0, 60.0, 120.0
    n = int(total_s * FS)
    xn = np.concatenate([xn] * int(np.ceil(n / len(xn))))[:n]   # flights are short (~40-60 s airborne):
    xf = np.concatenate([xf] * int(np.ceil(n / len(xf))))[:n]   # loop them to get a long stream
    tt = np.arange(n) / FS
    alpha = np.clip((tt - ramp_start) / ramp_len, 0.0, 1.0)[:, None]
    # keep the healthy flight's slow dynamics (< ~5 Hz) and cross-fade only the vibration component
    from training.prepare_data import biquad_lowpass, lfilter

    b, aa = biquad_lowpass(5.0, FS)
    lo_n = np.stack([lfilter(b, aa, xn[:n, c]) for c in range(6)], 1)
    lo_f = np.stack([lfilter(b, aa, xf[:n, c]) for c in range(6)], 1)
    xm = lo_n + (1 - alpha) * (xn[:n] - lo_n) + alpha * (xf[:n] - lo_f)
    mon, states, hist, recs = run(model, tt, xm.astype(np.float32), "synthetic:crossfade", health_cfg=HealthConfig(**asdict(hcfg)))
    ew = [p["t_mono"] for k, p in recs if k == "health_event" and p.get("state") == "EARLY_WARNING"]
    an = [p["t_mono"] for k, p in recs if k == "event" and p["state"] == "ANOMALY"]
    pn = hist[:, 3]
    t_half = next((float(hist[i, 0]) for i in range(len(hist)) if i >= 16 and pn[i - 16:i].mean() < 0.5), None)
    proxy = {"description": "SYNTHETIC: vibration component of a healthy val flight cross-faded into a faulty val flight "
                            f"(10% chip) from t={ramp_start}s over {ramp_len}s; slow dynamics (<5 Hz) kept from the healthy flight; "
                            "both flights looped to 220 s",
             "t_first_early_warning_s": round(ew[0], 2) if ew else None,
             "t_first_anomaly_s": round(an[0], 2) if an else None,
             "t_mean_p_normal_below_0_5_s": None if t_half is None else round(t_half, 2),
             "early_warnings": len(ew), "anomaly_episodes": len(an),
             "t_first_anomaly_after_ramp_start_s": next((round(v, 2) for v in an if v >= ramp_start), None),
             "anomaly_times_s": [round(v, 2) for v in an],
             "early_warning_times_s": [round(v, 2) for v in ew],
             "fault_mix_at_first_anomaly_after_ramp": next((round(min(1.0, max(0.0, (v - ramp_start) / ramp_len)), 3)
                                                           for v in an if v >= ramp_start), None)}
    print("gradual proxy:", json.dumps(proxy))
    out = {"model_version": model.manifest.model_version, "stride": STRIDE, "health_config": asdict(hcfg),
           "novelty_k": 4, "flights": results, "gradual_degradation_proxy": proxy,
           "wall_s": round(time.time() - t0, 1)}
    (ROOT / "runs" / "monitor_validation.json").write_text(json.dumps(out, indent=2))
    print("written runs/monitor_validation.json")


if __name__ == "__main__":
    main()
