"""k-of-n alarm voting study (pre-registered: docs/adr/0017-alarm-voting.md).

python -m training.alarm_voting select   # TRAIN + VAL flights only
python -m training.alarm_voting test     # ONCE, chosen candidate on the test flights (skipped if (6,3) consecutive wins)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tiny_aero.events import EventConfig  # noqa: E402
from tiny_aero.inference import OnnxModel  # noqa: E402
from tiny_aero.monitor import load_health_config  # noqa: E402
from training.alarm_persistence import evaluate  # noqa: E402
from training.event_eval import FS, STRIDE  # noqa: E402
from training.validate_monitor import flight_stream  # noqa: E402

GRID = [(4, 6), (4, 8), (5, 8), (6, 8), (6, 10), (8, 12), (6, 12), (9, 12)]
MIN_FAULTY_FRACTION = 0.85
OUT = ROOT / "benchmarks" / "dogrulama_2026-12-09"


def cfg_for(kind, k=None, n=None):
    base = dict(exit_count=3, latency_budget_ms=1000.0 * STRIDE / FS, normal_class="normal")
    if kind == "consecutive":
        return EventConfig(enter_count=6, **base)
    return EventConfig(enter_count=6, vote_window=n, vote_k=k, **base)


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
    sel_path = OUT / "alarm_oylama_secim.json"
    if a.command == "select":
        splits = ("train", "val")
        streams = {f: flight_stream(raw, f, cfg) for s in splits for f in cfg["split"][s]}
        healthy = [f for s in splits for f in cfg["split"][s] if f.startswith("NO_FAULT")]
        faulty = [f for s in splits for f in cfg["split"][s] if f.startswith("FAULT")]
        pairs = [(h, f) for s in splits for h in cfg["split"][s] if h.startswith("NO_FAULT")
                 for f in cfg["split"][s] if f.startswith("FAULT")]
        cands = [("consecutive", 6, None)] + [("vote", k, n) for k, n in GRID]
        rows = []
        for kind, k, n in cands:
            r = evaluate(model, hcfg, streams, healthy, faulty, pairs, cfg_for(kind, k, n))
            rows.append({"rule": kind, "k": k, "n": n, **{x: v for x, v in r.items() if x != "per_flight"}})
        base_fa = rows[0]["false_alarms"]
        for r in rows:
            r["feasible"] = (r["onset_detected"] == r["onset_total"] and r["false_alarms"] <= base_fa
                             and r["faulty_anomaly_fraction_mean"] >= MIN_FAULTY_FRACTION)
            print(f"{r['rule']:11s} k={r['k']} n={r['n']}: FA {r['false_alarms']} faultyFrac "
                  f"{r['faulty_anomaly_fraction_mean']:.3f} onset {r['onset_detected']}/{r['onset_total']} "
                  f"med {r['onset_delay_median_s']} max {r['onset_delay_max_s']} -> {'OK' if r['feasible'] else '--'}")
        feas = [r for r in rows if r["feasible"]]
        best = min(feas, key=lambda r: (r["onset_delay_max_s"], r["onset_delay_median_s"], r["n"] or 0))
        res = {"protocol": "docs/adr/0017-alarm-voting.md", "data": "TRAIN + VAL flights only",
               "model_version": model.manifest.model_version, "candidates": rows,
               "chosen": {"rule": best["rule"], "k": best["k"], "n": best["n"]}, "seconds": round(time.time() - t0, 1)}
        sel_path.write_text(json.dumps(res, indent=2) + "\n")
        print("chosen:", res["chosen"])
        return 0
    out = OUT / "alarm_oylama_test.json"
    if out.exists() and not a.force:
        print(f"refusing: {out.name} exists (test-once rule, ADR-0017)", file=sys.stderr)
        return 2
    ch = json.loads(sel_path.read_text())["chosen"]
    if ch["rule"] == "consecutive":
        print("chosen rule is the existing (6, 3): no test run needed (result in ADR-0016)")
        return 0
    flights = cfg["split"]["test"]
    streams = {f: flight_stream(raw, f, cfg) for f in flights}
    healthy = [f for f in flights if f.startswith("NO_FAULT")]
    faulty = [f for f in flights if f.startswith("FAULT")]
    r = evaluate(model, hcfg, streams, healthy, faulty, [(h, f) for h in healthy for f in faulty],
                 cfg_for("vote", ch["k"], ch["n"]))
    res = {"protocol": "docs/adr/0017-alarm-voting.md", "split": "test", "chosen": ch,
           "model_version": model.manifest.model_version, **r,
           "note": "replays of real UAV-FD test flights; M3 splices synthetic; not an O1 measurement"}
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({x: v for x, v in res.items() if x != "per_flight"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
