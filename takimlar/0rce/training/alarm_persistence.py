"""Alarm persistence selection (pre-registered: docs/adr/0016-alarm-persistence.md).

python -m training.alarm_persistence select   # TRAIN + VAL flights only -> chooses (enter_count, exit_count)
python -m training.alarm_persistence test     # ONCE, chosen candidate on the test flights (ADR-0015 protocol)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tiny_aero.events import EventConfig  # noqa: E402
from tiny_aero.inference import OnnxModel  # noqa: E402
from tiny_aero.monitor import load_health_config  # noqa: E402
from training.event_eval import FS, STRIDE, m1_healthy, m2_faulty, m3_onset  # noqa: E402
from training.validate_monitor import flight_stream  # noqa: E402

ENTER = (2, 3, 4, 6, 8, 12)
EXIT = (3, 6)
MAX_MEDIAN_DELAY_S = 1.5
MIN_FAULTY_FRACTION = 0.85
OUT = ROOT / "benchmarks" / "dogrulama_2026-12-09"


def ecfg(enter, exit_):
    return EventConfig(enter_count=enter, exit_count=exit_, latency_budget_ms=1000.0 * STRIDE / FS,
                       normal_class="normal")


def evaluate(model, hcfg, streams, healthy, faulty, pairs, ec):
    m1 = [m1_healthy(model, hcfg, f, *streams[f], event_cfg=ec) for f in healthy]
    m2 = [m2_faulty(model, hcfg, f, *streams[f], event_cfg=ec) for f in faulty]
    m3 = [m3_onset(model, hcfg, h, f, streams[h], streams[f], event_cfg=ec) for h, f in pairs]
    hours = sum(r["duration_s"] for r in m1) / 3600.0
    fa = sum(r["anomaly_episodes"] for r in m1)
    delays = [r["detection_delay_s"] for r in m3 if not r["missed"]]
    return {"healthy_hours": round(hours, 4), "false_alarms": fa, "false_alarms_per_hour": round(fa / hours, 1),
            "healthy_time_in_anomaly": round(float(np.mean([r["time_in_anomaly_fraction"] for r in m1])), 4),
            "faulty_anomaly_fraction_mean": round(float(np.mean([r["anomaly_fraction_after_2s"] for r in m2])), 4),
            "onset_detected": len(delays), "onset_total": len(m3),
            "onset_delay_median_s": round(float(np.median(delays)), 3) if delays else None,
            "onset_delay_max_s": round(float(np.max(delays)), 3) if delays else None,
            "per_flight": {"M1": m1, "M2": m2, "M3": m3}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("select", "test"))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    cfg = json.loads((ROOT / "training/configs/dataset_375hz.json").read_text())
    raw = Path(cfg["raw_dir"]).expanduser()
    model = OnnxModel(ROOT / "model", backend="cpu")
    hcfg = load_health_config(ROOT / "model")
    t0 = time.time()
    sel_path = OUT / "alarm_kaliciligi_secim.json"
    if a.command == "select":
        splits = ("train", "val")
        streams = {f: flight_stream(raw, f, cfg) for s in splits for f in cfg["split"][s]}
        healthy = [f for s in splits for f in cfg["split"][s] if f.startswith("NO_FAULT")]
        faulty = [f for s in splits for f in cfg["split"][s] if f.startswith("FAULT")]
        pairs = [(h, f) for s in splits for h in cfg["split"][s] if h.startswith("NO_FAULT")
                 for f in cfg["split"][s] if f.startswith("FAULT")]
        rows = []
        for e in ENTER:
            for x in EXIT:
                r = evaluate(model, hcfg, streams, healthy, faulty, pairs, ecfg(e, x))
                val_h = [m for m in r["per_flight"]["M1"] if m["flight"] in cfg["split"]["val"]]
                ok = (r["onset_detected"] == r["onset_total"] and r["onset_delay_median_s"] is not None
                      and r["onset_delay_median_s"] <= MAX_MEDIAN_DELAY_S
                      and r["faulty_anomaly_fraction_mean"] >= MIN_FAULTY_FRACTION)
                rows.append({"enter_count": e, "exit_count": x, "feasible": ok,
                             **{k: v for k, v in r.items() if k != "per_flight"},
                             "val_healthy_false_alarms": sum(m["anomaly_episodes"] for m in val_h)})
                print(f"enter {e:2d} exit {x}: FA {r['false_alarms']:2d} ({r['false_alarms_per_hour']:6.1f}/h) "
                      f"faultyFrac {r['faulty_anomaly_fraction_mean']:.3f} onset {r['onset_detected']}/{r['onset_total']} "
                      f"med {r['onset_delay_median_s']} max {r['onset_delay_max_s']} -> {'OK' if ok else '--'}", flush=True)
        feas = [r for r in rows if r["feasible"]]
        chosen = min(feas, key=lambda r: (r["false_alarms_per_hour"], r["enter_count"], r["exit_count"])) if feas \
            else next(r for r in rows if r["enter_count"] == 2 and r["exit_count"] == 3)
        res = {"protocol": "docs/adr/0016-alarm-persistence.md", "data": "TRAIN + VAL flights only",
               "model_version": model.manifest.model_version, "grid": rows,
               "chosen": {"enter_count": chosen["enter_count"], "exit_count": chosen["exit_count"],
                          "fallback_to_default": not feas},
               "seconds": round(time.time() - t0, 1)}
        sel_path.write_text(json.dumps(res, indent=2) + "\n")
        print("chosen:", res["chosen"])
        return 0
    out = OUT / "alarm_kaliciligi_test.json"
    if out.exists() and not a.force:
        print(f"refusing: {out.name} exists (test-once rule, ADR-0016)", file=sys.stderr)
        return 2
    ch = json.loads(sel_path.read_text())["chosen"]
    flights = cfg["split"]["test"]
    streams = {f: flight_stream(raw, f, cfg) for f in flights}
    healthy = [f for f in flights if f.startswith("NO_FAULT")]
    faulty = [f for f in flights if f.startswith("FAULT")]
    r = evaluate(model, hcfg, streams, healthy, faulty, [(h, f) for h in healthy for f in faulty],
                 ecfg(ch["enter_count"], ch["exit_count"]))
    res = {"protocol": "docs/adr/0016-alarm-persistence.md", "split": "test", "chosen": ch,
           "model_version": model.manifest.model_version, **r,
           "note": "replays of real UAV-FD test flights; M3 splices synthetic; not an O1 measurement"}
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "per_flight"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
