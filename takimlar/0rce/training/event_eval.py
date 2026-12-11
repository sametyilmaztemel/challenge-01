"""Event-level evaluation of the frozen monitor (pre-registered protocol: docs/adr/0015-event-level-evaluation.md).

python -m training.event_eval --split val      # protocol check (any number of runs)
python -m training.event_eval --split test     # ONCE; refuses to overwrite an existing test result

M1 healthy flights: ANOMALY episodes (false alarms) per flight / per hour, time fraction in ANOMALY.
M2 faulty flights: fraction of windows in ANOMALY after the first 2 s, episode count, longest non-ANOMALY gap.
M3 spliced onset: first 60 % of a healthy flight + the faulty flight from its 20 % point, 0.2 s linear cross-fade
   (real signals, synthetic transition); detection delay = first ANOMALY entry after the splice, missed if > 10 s.
Parameters are fixed by the ADR and are NOT tuned on these results.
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

from tiny_aero.health import HealthConfig  # noqa: E402
from tiny_aero.inference import OnnxModel  # noqa: E402
from tiny_aero.monitor import load_health_config  # noqa: E402
from training.validate_monitor import FS, STRIDE, flight_stream, run  # noqa: E402

# ---- protocol constants (ADR-0015; do not change after results)
HEALTHY_PART = 0.60
FAULT_START = 0.20
XFADE_S = 0.2
MISS_AFTER_S = 10.0
SKIP_START_S = 2.0
OUT_DIR = ROOT / "benchmarks" / "dogrulama_2026-12-09"


def _episodes(t, states):
    """[(start, end)] of contiguous ANOMALY runs (end = last window time of the run)."""
    eps, start, prev = [], None, None
    for ti, s in zip(t, states):
        if s == "ANOMALY" and start is None:
            start = ti
        elif s != "ANOMALY" and start is not None:
            eps.append((start, prev))
            start = None
        prev = ti
    if start is not None:
        eps.append((start, prev))
    return eps


def _longest_gap(t, states, t_from):
    """Longest time outside ANOMALY after t_from: from the first non-ANOMALY window to the next ANOMALY window
    (a gap still open at the stream end runs to the last window and is flagged as censored)."""
    best, censored, cur_start = 0.0, False, None
    sel = [(ti, s) for ti, s in zip(t, states) if ti >= t_from]
    for ti, s in sel:
        if s != "ANOMALY":
            if cur_start is None:
                cur_start = ti
        elif cur_start is not None:
            if ti - cur_start > best:
                best, censored = ti - cur_start, False
            cur_start = None
    if cur_start is not None and sel:
        end = sel[-1][0] + STRIDE / FS  # window spacing: the open gap lasts at least until the next update
        if end - cur_start > best:
            best, censored = end - cur_start, True
    return best, censored


# ADR-0015 was run with the runtime default of that time (enter 2 / exit 3). The default changed in ADR-0016, so
# the protocol configuration is pinned here to keep the committed ADR-0015 results reproducible.
ADR15_EVENT_CFG = dict(enter_count=2, exit_count=3, latency_budget_ms=1000.0 * STRIDE / FS, normal_class="normal")


def evaluate_stream(model, hcfg, t, x, source, event_cfg=None):
    from tiny_aero.events import EventConfig

    pinned = event_cfg is None
    ec = EventConfig(**ADR15_EVENT_CFG) if pinned else event_cfg
    mon, states, hist, recs = run(model, t, x, source, health_cfg=HealthConfig(**asdict(hcfg)), event_cfg=ec,
                                  explain=pinned)
    tw = hist[:, 0]
    return tw, states, recs


def m1_healthy(model, hcfg, name, t, x, event_cfg=None):
    tw, st, recs = evaluate_stream(model, hcfg, t, x, f"replay:{name}", event_cfg)
    dur = float(t[-1] - t[0])
    eps = _episodes(tw, st)
    sus = sum(1 for k, p in recs if k == "event" and p["state"] == "SUSPECTED_ANOMALY")
    escalated = sum(1 for (k, p), (k2, p2) in zip(
        [r for r in recs if r[0] == "event"], [r for r in recs if r[0] == "event"][1:])
        if p["state"] == "SUSPECTED_ANOMALY" and p2["state"] == "ANOMALY")
    return {"flight": name, "duration_s": round(dur, 1), "windows": len(st), "anomaly_episodes": len(eps),
            "suspected_not_escalated": sus - escalated,
            "false_alarms_per_hour": round(len(eps) / (dur / 3600.0), 1),
            "time_in_anomaly_fraction": round(st.count("ANOMALY") / len(st), 4),
            "suspected_episodes": sus}


def m2_faulty(model, hcfg, name, t, x, event_cfg=None):
    tw, st, recs = evaluate_stream(model, hcfg, t, x, f"replay:{name}", event_cfg)
    t0 = float(t[0])  # stream start (not the first window end)
    sel = [s for ti, s in zip(tw, st) if ti - t0 >= SKIP_START_S]
    eps = _episodes(tw, st)
    eps_after = [e for e in eps if e[0] - t0 >= SKIP_START_S]
    gap, censored = _longest_gap(tw, st, t0 + SKIP_START_S)
    return {"flight": name, "duration_s": round(float(t[-1] - t[0]), 1), "windows": len(st),
            "anomaly_fraction_after_2s": round(sel.count("ANOMALY") / len(sel), 4) if sel else None,
            "anomaly_episodes": len(eps), "anomaly_episodes_starting_after_2s": len(eps_after),
            "longest_non_anomaly_gap_s": round(gap, 2), "longest_gap_censored_at_end": censored}


def splice(th, xh, tf, xf):
    """Healthy[:60 %] + faulty[20 %:], 0.2 s linear cross-fade, continuous time axis."""
    nh = int(len(th) * HEALTHY_PART)
    f0 = int(len(tf) * FAULT_START)
    nx = int(round(XFADE_S * FS))
    a, b = xh[:nh].copy(), xf[f0:].copy()
    w = np.linspace(0.0, 1.0, nx)[:, None]
    mix = a[-nx:] * (1 - w) + b[:nx] * w
    x = np.concatenate([a[:-nx], mix, b[nx:]])
    t = np.arange(len(x)) / FS
    t_splice = (nh - nx) / FS  # start of the cross-fade
    return t, x, t_splice


def m3_onset(model, hcfg, hname, fname, sh, sf, event_cfg=None):
    t, x, ts = splice(*sh, *sf)
    tw, st, recs = evaluate_stream(model, hcfg, t, x, f"replay:splice:{hname}->{fname}", event_cfg)
    entries = [p["t_mono"] for k, p in recs if k == "event" and p["state"] == "ANOMALY"]
    before = [e for e in entries if e < ts]
    after = [e for e in entries if e >= ts]
    pre = [s for ti, s in zip(tw, st) if ti < ts]
    active = bool(pre) and pre[-1] == "ANOMALY"  # a (false) alarm already latched when the fault begins
    if active:
        delay = 0.0
    else:
        delay = (after[0] - ts) if after else None
    missed = delay is None or delay > MISS_AFTER_S
    return {"healthy": hname, "faulty": fname, "splice_s": round(ts, 2), "duration_s": round(float(t[-1]), 1),
            "detection_delay_s": None if missed else round(delay, 3), "missed": missed,
            "alarm_active_at_splice": active, "false_alarms_before_splice": len(before)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("val", "test"), required=True)
    ap.add_argument("--force", action="store_true", help="overwrite an existing TEST result (breaks test-once)")
    a = ap.parse_args(argv)
    out = OUT_DIR / f"olay_duzeyi_{a.split}.json"
    if a.split == "test" and out.exists() and not a.force:
        print(f"refusing: {out.name} exists (test-once rule, ADR-0015)", file=sys.stderr)
        return 2
    cfg = json.loads((ROOT / "training/configs/dataset_375hz.json").read_text())
    raw = Path(cfg["raw_dir"]).expanduser()
    model = OnnxModel(ROOT / "model", backend="cpu")
    hcfg = load_health_config(ROOT / "model")
    flights = cfg["split"][a.split]
    healthy = [f for f in flights if f.startswith("NO_FAULT")]
    faulty = [f for f in flights if f.startswith("FAULT")]
    t0 = time.time()
    streams = {f: flight_stream(raw, f, cfg) for f in flights}
    res = {"protocol": "docs/adr/0015-event-level-evaluation.md", "split": a.split,
           "model_version": model.manifest.model_version, "onnx_sha256": model.manifest.onnx_sha256,
           "backend": "cpu", "stride": STRIDE, "sample_rate_hz": FS,
           "event_config": {"enter_count": 2, "exit_count": 3, "note": "ADR-0015 configuration (pinned)"},
           "constants": {"healthy_part": HEALTHY_PART, "fault_start": FAULT_START, "xfade_s": XFADE_S,
                         "miss_after_s": MISS_AFTER_S, "skip_start_s": SKIP_START_S},
           "definitions": {
               "splice_s": "start of the 0.2 s cross-fade",
               "detection_delay_s": "end time of the first window whose state entered ANOMALY minus splice_s "
                                    "(includes window fill and the fade); 0 if ANOMALY was already active at the splice",
               "suspected_episodes": "all entries into SUSPECTED_ANOMALY (incl. those that escalated)",
               "longest_non_anomaly_gap_s": "first non-ANOMALY window to next ANOMALY window, after 2 s"},
           "M1_healthy": [m1_healthy(model, hcfg, f, *streams[f]) for f in healthy],
           "M2_faulty": [m2_faulty(model, hcfg, f, *streams[f]) for f in faulty],
           "M3_spliced_onset": [m3_onset(model, hcfg, h, f, streams[h], streams[f]) for h in healthy for f in faulty],
           "note": "replays of real UAV-FD flights (IMU 0); M3 transitions are synthetic splices of real signals; "
                   "not an O1 measurement"}
    hh = sum(r["duration_s"] for r in res["M1_healthy"]) / 3600.0
    res["summary"] = {
        "healthy_hours": round(hh, 4),
        "false_alarms_total": sum(r["anomaly_episodes"] for r in res["M1_healthy"]),
        "false_alarms_per_hour": round(sum(r["anomaly_episodes"] for r in res["M1_healthy"]) / hh, 1) if hh else None,
        "faulty_anomaly_fraction_mean": round(float(np.mean([r["anomaly_fraction_after_2s"] for r in res["M2_faulty"]])), 4),
        "onset_detected": sum(1 for r in res["M3_spliced_onset"] if not r["missed"]),
        "onset_total": len(res["M3_spliced_onset"]),
        "onset_delay_s": [r["detection_delay_s"] for r in res["M3_spliced_onset"]],
        "seconds": round(time.time() - t0, 1)}
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res["summary"], indent=2))
    for r in res["M1_healthy"] + res["M2_faulty"] + res["M3_spliced_onset"]:
        print(r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
