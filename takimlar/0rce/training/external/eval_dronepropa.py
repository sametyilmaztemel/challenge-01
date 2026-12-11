"""Zero-shot external validation on DronePropA (pre-registered: docs/adr/0018-external-validation-dronepropa.md).

python -m training.external.eval_dronepropa --check       # raw-signal sanity only (dt, gravity axis, airborne time)
python -m training.external.eval_dronepropa               # ONE run; refuses to overwrite an existing result

A: frozen classifier (no training on DronePropA): window/file AUROC healthy vs fault, per fault type/severity,
   argmax recall / false-alarm rate, event level with the default EventConfig.
B: learn-and-monitor: per trajectory, device baseline learned on healthy repetition R1 (valid, non-idle windows),
   scored on R2-R3 and faults; per-trajectory AUROC and a pooled AUROC on score/threshold.
Both repeated with IMU unit 2. Drone 1, speed SP1 only (faults exist only on drone 1).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tiny_aero.baseline import DeviceAnomalyMonitor, bands_feature_fn  # noqa: E402
from tiny_aero.contracts import SensorSample  # noqa: E402
from tiny_aero.inference import OnnxModel  # noqa: E402
from tiny_aero.monitor import Monitor  # noqa: E402
from tiny_aero.preprocessing import StreamWindower, ValidatorConfig, resample_uniform, validate_window  # noqa: E402

DATA = Path("~/code/tiny-aero-data/external/dronepropa").expanduser()
OUT = ROOT / "benchmarks" / "dis_dogrulama_dronepropa.json"
FS, STRIDE = 375.0, 32
UNIT_ROWS = {1: {"gyro": (27, 30), "acc": (30, 33)}, 2: {"gyro": (33, 36), "acc": (36, 39)}}  # 1-based rows, end excl.
HEIGHT_ROW = 46
AIRBORNE_M = 0.2   # enter airborne above ground + 0.2 m ...
AIRBORNE_EXIT_M = 0.1  # ... and stay airborne until below ground + 0.1 m (ADR-0018 amendment, raw height only)
TRIM_S = 1.0
EXPECTED = ({f"F0_SV0_SP1_t{t}_D1_R{r}.mat" for t in range(1, 6) for r in (1, 2, 3)}
            | {f"F{f}_SV{s}_SP1_t{t}.mat" for f in (1, 2, 3) for s in (1, 2, 3) for t in range(1, 6)})
NAME = re.compile(r"F(?P<f>\d)_SV(?P<sv>\d)_SP1_t(?P<t>\d)(?:_D1_R(?P<r>\d))?\.mat$")


def meta(name):
    m = NAME.search(name)
    return {"fault": int(m["f"]), "severity": int(m["sv"]), "traj": int(m["t"]), "rep": int(m["r"]) if m["r"] else None}


def load(path: Path, unit: int):
    from scipy.io import loadmat

    q = loadmat(path, variable_names=["QDrone_data"])["QDrone_data"]
    t = q[0].astype(np.float64)
    g0, g1 = UNIT_ROWS[unit]["gyro"]
    a0, a1 = UNIT_ROWS[unit]["acc"]
    acc = q[a0 - 1:a1 - 1].T.astype(np.float64)
    gyr = q[g0 - 1:g1 - 1].T.astype(np.float64)
    h = q[HEIGHT_ROW - 1].astype(np.float64)
    return t, acc, gyr, h


def airborne(t, h):
    """Longest contiguous run with height above the ground level + 0.2 m, trimmed by 1 s on both ends."""
    ground = np.median(h[: max(10, int(0.5 / max(np.median(np.diff(t)), 1e-4)))])
    rel = h - ground
    up = np.zeros(len(h), bool)
    state = False
    for i, v in enumerate(rel):  # hysteresis: level legs near 0.2 m must not chop the flight
        state = v > AIRBORNE_M if not state else v > AIRBORNE_EXIT_M
        up[i] = state
    best, cur = (0, 0), None
    for i, u in enumerate(np.append(up, False)):
        if u and cur is None:
            cur = i
        elif not u and cur is not None:
            if i - cur > best[1] - best[0]:
                best = (cur, i)
            cur = None
    s, e = best
    sel = (t >= t[s] + TRIM_S) & (t <= t[max(e - 1, s)] - TRIM_S) if e > s else np.zeros_like(t, bool)
    return sel


def prepare(path: Path, unit: int):
    t, acc, gyr, h = load(path, unit)
    sel = airborne(t, h)
    t, acc, gyr = t[sel], acc[sel], gyr[sel]
    # gravity alignment (pre-registered): UAV-FD (ArduPilot FRD) reads az ~ -g at rest (train mean -9.78 m/s^2);
    # DronePropA reads ~ +g, so rotate 180 deg about x: (x, -y, -z) for accel and gyro (docs/SENSOR_INTEGRATION.md)
    if np.mean(acc[:, 2]) > 0:
        acc = acc * np.array([1.0, -1.0, -1.0])
        gyr = gyr * np.array([1.0, -1.0, -1.0])
    x = np.concatenate([acc, gyr], axis=1)
    tg, xg = resample_uniform(t - t[0], x, FS)
    return tg, xg


def classify_stream(model, tg, xg, source):
    """Score = 1 - P(normal) from the UNROUNDED model output (Monitor rounds probs to 4 decimals for logging)."""
    from tiny_aero.inference import softmax

    mon = Monitor(model, stride=STRIDE, explain_alarms=False)
    win = StreamWindower(window=model.manifest.window, stride=STRIDE, max_dt=5 / FS)
    vcfg = ValidatorConfig(sample_rate_hz=FS)
    ni = model.manifest.classes.index(model.manifest.normal_class)
    last = {}
    orig = model.outputs

    def capture(x):
        o = orig(x)
        last["o"] = o
        return o

    model.outputs = capture
    scores, preds, states, xs, oks, idles = [], [], [], [], [], []
    try:
        for i in range(len(tg)):
            out = win.push(SensorSample(float(tg[i]), source, i, *map(float, xg[i])))
            if out is None:
                continue
            tw, xw = out
            rep = validate_window(tw, xw, vcfg)
            r, _ = mon.process(float(tw[-1]), xw, rep, source)
            scores.append(1.0 - float(softmax(last["o"][model.output_names[0]])[0][ni]))
            preds.append(r.predicted)
            states.append(mon.fsm.state.value)
            xs.append(xw)
            oks.append(bool(rep.ok))
            idles.append(r.predicted == "idle")
    finally:
        model.outputs = orig
    return np.array(scores), preds, states, xs, oks, idles


def auroc(neg, pos):
    neg, pos = np.asarray(neg, float), np.asarray(pos, float)
    if len(neg) == 0 or len(pos) == 0:
        return None
    allv = np.concatenate([neg, pos])
    ranks = np.argsort(np.argsort(allv, kind="mergesort"), kind="mergesort") + 1.0
    # average ranks for ties
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / cnt)[inv]
    r_pos = ranks[len(neg):].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos)))


def check() -> int:
    files = sorted(DATA.glob("*.mat"))
    print(f"{len(files)} files in {DATA}")
    for f in files[:3] + files[-3:]:
        t, acc, gyr, h = load(f, 1)
        dt = np.diff(t)
        sel = airborne(t, h)
        print(f"{f.name}: n={len(t)} dt med {np.median(dt) * 1e3:.3f} ms (min {dt.min() * 1e3:.3f}, max {dt.max() * 1e3:.3f}); "
              f"acc mean {np.round(acc.mean(0), 2)} |a| {np.mean(np.linalg.norm(acc, axis=1)):.2f}; "
              f"gyro std {np.round(gyr.std(0), 3)}; height {h.min():.2f}..{h.max():.2f} m; airborne {sel.sum() / 1000:.1f} s")
    return 0


def run(after_crash: bool = False) -> int:
    if OUT.exists():
        print(f"refusing: {OUT.name} exists (single-run rule, ADR-0018)", file=sys.stderr)
        return 2
    marker = OUT.with_suffix(".started")
    if marker.exists() and not after_crash:
        print(f"refusing: a previous run started ({marker.name}) but did not finish; re-run only with "
              "--after-crash (recorded in the result)", file=sys.stderr)
        return 2
    import zlib

    files = sorted(DATA.glob("*.mat"))
    man_path = DATA / "manifest.json"
    if {f.name for f in files} != EXPECTED or not man_path.is_file():
        print(f"refusing: DronePropA subset incomplete ({len(files)}/{len(EXPECTED)} files, manifest "
              f"{'present' if man_path.is_file() else 'missing'})", file=sys.stderr)
        return 2
    man = {m["file"]: m for m in json.loads(man_path.read_text())["files"]}
    for f in files:
        crc = f"{zlib.crc32(f.read_bytes()) & 0xFFFFFFFF:08x}"
        if man.get(f.name, {}).get("crc32") != crc:
            print(f"refusing: CRC32 mismatch for {f.name}", file=sys.stderr)
            return 2
    marker.write_text(json.dumps({"started": time.time(), "after_crash": after_crash}) + "\n")
    t0 = time.time()
    model = OnnxModel(ROOT / "model", backend="cpu")
    res = {"after_crash_rerun": after_crash, "protocol": "docs/adr/0018-external-validation-dronepropa.md", "data": "DronePropA doi:10.17632/ftdyxrr3c5.1 (CC BY 4.0)",
           "subset": "drone 1, speed SP1, trajectories t1-t5", "model_version": model.manifest.model_version,
           "backend": "cpu", "n_files": len(files), "units": {}}
    for unit in (1, 2):
        per_file = []
        streams = {}
        for f in files:
            m = meta(f.name)
            tg, xg = prepare(f, unit)
            if len(tg) < model.manifest.window + 2:
                per_file.append({"file": f.name, **m, "airborne_s": round(len(tg) / FS, 1), "windows": 0,
                                 "skipped": "airborne segment shorter than one window"})
                continue
            sc, preds, states, xs, oks, idles = classify_stream(model, tg, xg, f"dronepropa:{f.stem}:u{unit}")
            streams[f.name] = (m, sc, xs, oks, idles)
            n = len(sc)
            anom = [p for p in preds if p not in ("normal", "idle", "unknown")]
            eps = sum(1 for a, b in zip(["INIT"] + states[:-1], states) if b == "ANOMALY" and a != "ANOMALY")
            per_file.append({"file": f.name, **m, "airborne_s": round(len(tg) / FS, 1), "windows": n,
                             "score_median": round(float(np.median(sc)), 4) if n else None,
                             "_median_raw": float(np.median(sc)) if n else None,
                             "argmax_anomaly_fraction": round(len(anom) / n, 4) if n else None,
                             "unknown_fraction": round(preds.count("unknown") / n, 4) if n else None,
                             "anomaly_episodes": eps, "time_in_anomaly": round(states.count("ANOMALY") / n, 4) if n else None})
        healthy = [p for p in per_file if p["fault"] == 0 and p["windows"] > 0]
        faulty = [p for p in per_file if p["fault"] > 0 and p["windows"] > 0]
        win_h = np.concatenate([streams[p["file"]][1] for p in healthy])
        win_f = np.concatenate([streams[p["file"]][1] for p in faulty])
        A = {"window_auroc": auroc(win_h, win_f),
             "file_auroc": auroc([p["_median_raw"] for p in healthy], [p["_median_raw"] for p in faulty]),
             "per_fault_type_window_auroc": {f"F{k}": auroc(win_h, np.concatenate(
                 [streams[p["file"]][1] for p in faulty if p["fault"] == k])) for k in (1, 2, 3)},
             "per_severity_window_auroc": {f"SV{k}": auroc(win_h, np.concatenate(
                 [streams[p["file"]][1] for p in faulty if p["severity"] == k])) for k in (1, 2, 3)},
             "argmax_recall_file_weighted": round(float(np.mean([p["argmax_anomaly_fraction"] for p in faulty])), 4),
             "argmax_false_alarm_rate_file_weighted": round(float(np.mean([p["argmax_anomaly_fraction"] for p in healthy])), 4),
             "argmax_recall_window_pooled": round(sum(p["argmax_anomaly_fraction"] * p["windows"] for p in faulty)
                                                  / sum(p["windows"] for p in faulty), 4),
             "argmax_false_alarm_rate_window_pooled": round(sum(p["argmax_anomaly_fraction"] * p["windows"] for p in healthy)
                                                            / sum(p["windows"] for p in healthy), 4),
             "event_healthy_anomaly_episodes": sum(p["anomaly_episodes"] for p in healthy),
             "event_healthy_seconds": round(sum(p["airborne_s"] for p in healthy), 1),
             "event_faulty_time_in_anomaly_mean": round(float(np.mean([p["time_in_anomaly"] for p in faulty])), 4)}
        # B: learn-and-monitor per trajectory, learned on healthy R1
        B = {"per_trajectory": []}
        feat = bands_feature_fn(FS)
        all_h, all_f = [], []
        for tr in range(1, 6):
            ref = next((p for p in healthy if p["traj"] == tr and p["rep"] == 1), None)
            if ref is None:
                continue
            from tiny_aero.baseline import DeviceBaseline

            # same estimator as `tiny_aero learn` (Ledoit-Wolf, q99.5 x 1.5 threshold), healthy R1 airborne windows
            _, _, rx, rok, ridl = streams[ref["file"]]
            bl = DeviceBaseline.fit(np.array([feat(x) for x, ok, idl in zip(rx, rok, ridl) if ok and not idl]),
                                    kind="bands", meta={"learned_on": ref["file"]})
            row = {"trajectory": tr, "learned_on": ref["file"], "threshold": round(bl.threshold, 3)}
            per_grp = {}
            for grp, items in (("healthy_other_reps", [p for p in healthy if p["traj"] == tr and p["rep"] != 1]),
                               ("faulty", [p for p in faulty if p["traj"] == tr])):
                s_all, alarm_frac = [], []
                for p in items:
                    mon = DeviceAnomalyMonitor(bl)
                    _, _, px, pok, pidl = streams[p["file"]]
                    al = 0
                    for xw, ok, idl in zip(px, pok, pidl):
                        r = mon.update(xw, valid=ok, idle=idl)
                        if r.score is not None:
                            s_all.append(r.score / bl.threshold)  # ratio: comparable across baselines
                        al += int(mon.active)
                    alarm_frac.append(al / max(1, len(px)))
                row[grp] = {"files": len(items),
                            "time_in_device_anomaly_mean": round(float(np.mean(alarm_frac)), 4) if alarm_frac else None}
                (all_h if grp.startswith("healthy") else all_f).extend(s_all)
                per_grp[grp] = s_all
            row["window_auroc"] = auroc(per_grp.get("healthy_other_reps", []), per_grp.get("faulty", []))
            B["per_trajectory"].append(row)
        B["window_auroc_pooled_ratio"] = auroc(all_h, all_f)  # pooled on score/threshold (per-trajectory baselines)
        for p in per_file:
            p.pop("_median_raw", None)
        res["units"][f"imu{unit}"] = {"A_classifier": A, "B_learn_and_monitor": B, "per_file": per_file}
        print(f"IMU{unit}: A window AUROC {A['window_auroc']}, file AUROC {A['file_auroc']}, argmax recall "
              f"{A['argmax_recall_faulty_windows']} FA {A['argmax_false_alarm_rate_healthy_windows']}; "
              f"B pooled AUROC {B['window_auroc_pooled_ratio']}", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    res["note"] = "zero-shot: nothing was trained or tuned on DronePropA; not an O1 measurement"
    OUT.write_text(json.dumps(res, indent=2) + "\n")
    marker.unlink(missing_ok=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--after-crash", action="store_true", help="re-run after a crashed run (recorded in the result)")
    a = ap.parse_args(argv)
    return check() if a.check else run(a.after_crash)


if __name__ == "__main__":
    sys.exit(main())
