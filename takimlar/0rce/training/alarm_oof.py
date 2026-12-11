"""Out-of-fold alarm-rule selection (pre-registered: docs/adr/0020-in-domain-statistical-rigour.md (c); SCI-04).

python -m training.alarm_oof [--seeds 1]   # -> benchmarks/dogrulama_2026-12-12/alarm_oof_secim.json

Window probabilities come from the LOMO models (training.cv_lomo, last epoch) on flights that model never saw:
per fold the held-out healthy flight, the held-out motor's 5 % / 10 % flights and the ADR-0015 splices
healthy(k) -> M(k)_5 / M(k)_10. Rules: ADR-0016 consecutive grid, ADR-0017 voting grid (runtime EventStateMachine),
CUSUM and EWMA on z = logit(1 - P(normal)). Never runs on the test flights; the runtime default is not changed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tiny_aero.events import EventConfig, EventStateMachine, WindowResult  # noqa: E402
from training.rigour_common import (FOLDS, LOMO_RUNS, assert_no_test, fold_heldout, git_commit,  # noqa: E402
                                    poisson_exact_ci, write_json)

FS, STRIDE, WIN = 375.0, 32, 128
MISS_AFTER_S, SKIP_START_S = 10.0, 2.0
MIN_FAULTY_FRACTION = 0.85
Z_CLIP = 6.0
CONSEC = [(e, x) for e in (2, 3, 4, 6, 8, 12) for x in (3, 6)]
VOTES = [(4, 6), (4, 8), (5, 8), (6, 8), (6, 10), (8, 12), (6, 12), (9, 12)]
CUSUM = [(k, h) for k in (0.0, 1.0, 2.0) for h in (2, 4, 8, 12, 16, 24)]
EWMA = [(lam, c) for lam in (0.05, 0.1, 0.2, 0.3, 0.5) for c in (-1.0, 0.0, 1.0, 2.0)]
FAMILY_ORDER = {"consecutive": 0, "vote": 1, "ewma": 2, "cusum": 3}
CLASSES = ["normal", "abnormal_vibration", "impact_or_shock"]


# --------------------------------------------------------------------------- streams


def stream_windows(t: np.ndarray, x: np.ndarray):
    starts = np.arange(0, len(x) - WIN + 1, STRIDE)
    return t[starts + WIN - 1], np.stack([x[s:s + WIN] for s in starts]).astype(np.float32)


def build_streams(cfg, seeds) -> Dict:
    from training.cv_lomo import load_model, predict_proba
    from training.event_eval import splice
    from training.validate_monitor import flight_stream

    raw = Path(cfg["raw_dir"]).expanduser()
    out = {}
    for fold in FOLDS:
        held = fold_heldout(fold)
        assert_no_test(held)
        fl = {f: flight_stream(raw, f, cfg) for f in held}
        h, f5, f10 = held
        specs = {"healthy": (h, *fl[h], None), f"faulty:{f5}": (f5, *fl[f5], None),
                 f"faulty:{f10}": (f10, *fl[f10], None)}
        for f in (f5, f10):
            t, x, ts = splice(*fl[h], *fl[f])
            specs[f"splice:{h}->{f}"] = (f"{h}->{f}", t, x, ts)
        for seed in seeds:
            model, ck = load_model(LOMO_RUNS / f"{fold}_s{seed}" / "last.pt")
            for key, (name, t, x, ts) in specs.items():
                tw, xw = stream_windows(t, x)
                p = predict_proba(model, ck, xw)
                out[(fold, seed, key)] = {"name": name, "t": tw, "p": p, "t0": float(t[0]), "t_end": float(t[-1]),
                                          "splice_s": ts}
        print(f"fold {fold}: streams ready", flush=True)
    return out


# --------------------------------------------------------------------------- rules -> ANOMALY flags


def flags_fsm(p: np.ndarray, t: np.ndarray, ec: EventConfig) -> np.ndarray:
    sm = EventStateMachine(cfg=ec)
    pred = p.argmax(1)
    out = np.zeros(len(p), bool)
    for i in range(len(p)):
        sm.update(WindowResult(float(t[i]), "oof", CLASSES[pred[i]], float(p[i].max()),
                               {c: float(v) for c, v in zip(CLASSES, p[i])}, True, [], 0.0, "torch-cpu", "lomo"))
        out[i] = sm.state.value == "ANOMALY"
    return out


def zscore(p: np.ndarray) -> np.ndarray:
    pn = np.clip(p[:, 0], 1e-9, 1 - 1e-9)
    return np.clip(np.log((1 - pn) / pn), -Z_CLIP, Z_CLIP)


def flags_cusum(z: np.ndarray, kappa: float, h: float) -> np.ndarray:
    s, active, out = 0.0, False, np.zeros(len(z), bool)
    for i, zi in enumerate(z):
        s = min(2 * h, max(0.0, s + zi - kappa))
        if not active and s >= h:
            active = True
        elif active and s <= 0.0:
            active = False
        out[i] = active
    return out


def flags_ewma(z: np.ndarray, lam: float, c: float) -> np.ndarray:
    e, active, out = float(z[0]), False, np.zeros(len(z), bool)
    for i, zi in enumerate(z):
        e = lam * zi + (1 - lam) * e if i else e
        if not active and e >= c:
            active = True
        elif active and e < c - 2.0:
            active = False
        out[i] = active
    return out


def rule_flags(rule, p, t):
    fam, a, b = rule
    if fam == "consecutive":
        return flags_fsm(p, t, EventConfig(enter_count=a, exit_count=b, latency_budget_ms=1e9))
    if fam == "vote":
        return flags_fsm(p, t, EventConfig(enter_count=6, exit_count=3, vote_k=a, vote_window=b, latency_budget_ms=1e9))
    z = zscore(p)
    return flags_cusum(z, a, b) if fam == "cusum" else flags_ewma(z, a, b)


# --------------------------------------------------------------------------- ADR-0015 measures on flags


def episodes(flags: np.ndarray) -> int:
    return int(np.sum(flags[1:] & ~flags[:-1]) + (1 if len(flags) and flags[0] else 0))


def evaluate(rule, streams: Dict, seeds) -> Dict:
    hours, fa, fracs, delays, missed, n_on = 0.0, 0, [], [], 0, 0
    for (fold, seed, key), s in streams.items():
        if seed not in seeds:
            continue
        fl = rule_flags(rule, s["p"], s["t"])
        if key == "healthy":
            hours += (s["t_end"] - s["t0"]) / 3600.0
            fa += episodes(fl)
        elif key.startswith("faulty:"):
            sel = (s["t"] - s["t0"]) >= SKIP_START_S
            fracs.append(float(fl[sel].mean()))
        else:
            n_on += 1
            ts = s["splice_s"]
            pre = s["t"] < ts
            if pre.any() and fl[pre][-1]:
                delays.append(0.0)
                continue
            ent = np.where(fl & ~np.concatenate([[False], fl[:-1]]) & (s["t"] >= ts))[0]
            d = float(s["t"][ent[0]] - ts) if len(ent) else None
            if d is None or d > MISS_AFTER_S:
                missed += 1
            else:
                delays.append(d)
    return {"healthy_minutes": round(hours * 60, 2), "false_alarms": fa,
            "false_alarms_per_hour": round(fa / hours, 1) if hours else None,
            "faulty_anomaly_fraction_mean": round(float(np.mean(fracs)), 4),
            "faulty_anomaly_fraction_min": round(float(np.min(fracs)), 4),
            "onset_detected": n_on - missed, "onset_total": n_on,
            "onset_delay_median_s": round(float(np.median(delays)), 3) if delays else None,
            "onset_delay_max_s": round(float(np.max(delays)), 3) if delays else None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=lambda s: [int(v) for v in s.split(",")], default=[1, 2, 3])
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args(argv)
    import torch

    torch.set_num_threads(a.threads)
    t0 = time.time()
    cfg = json.loads((ROOT / "training/configs/dataset_375hz.json").read_text())
    streams = build_streams(cfg, a.seeds)
    rules: List = ([("consecutive", e, x) for e, x in CONSEC] + [("vote", k, n) for k, n in VOTES]
                   + [("ewma", lam, c) for lam, c in EWMA] + [("cusum", k, h) for k, h in CUSUM])
    rows = []
    for r in rules:
        m = evaluate(r, streams, a.seeds)
        rows.append({"family": r[0], "p1": r[1], "p2": r[2], **m})
    minutes = rows[0]["healthy_minutes"]
    budget = int(np.floor(minutes / 10.0))
    for r in rows:
        r["feasible"] = (r["false_alarms"] <= budget and r["onset_detected"] == r["onset_total"]
                         and r["faulty_anomaly_fraction_mean"] >= MIN_FAULTY_FRACTION)
        print(f"{r['family']:11s} {r['p1']:>5} {r['p2']:>5}: FA {r['false_alarms']:3d} frac "
              f"{r['faulty_anomaly_fraction_mean']:.3f} onset {r['onset_detected']}/{r['onset_total']} "
              f"med {r['onset_delay_median_s']} max {r['onset_delay_max_s']} {'OK' if r['feasible'] else '--'}")
    feas = [r for r in rows if r["feasible"]]
    chosen = min(feas, key=lambda r: (r["onset_delay_median_s"], r["onset_delay_max_s"], FAMILY_ORDER[r["family"]],
                                      rows.index(r))) if feas else None
    # Pareto front (FA vs median delay) for the no-feasible case and for context
    pts = [r for r in rows if r["onset_delay_median_s"] is not None]
    pareto = [r for r in pts if not any(o["false_alarms"] <= r["false_alarms"] and o["onset_delay_median_s"]
                                        <= r["onset_delay_median_s"] and (o["false_alarms"], o["onset_delay_median_s"])
                                        != (r["false_alarms"], r["onset_delay_median_s"]) for o in pts)]
    cur = next(r for r in rows if r["family"] == "consecutive" and r["p1"] == 6 and r["p2"] == 3)
    lo, hi = poisson_exact_ci(cur["false_alarms"])
    sel_path = ROOT / "benchmarks/dogrulama_2026-12-09/alarm_kaliciligi_secim.json"
    g16 = next(r for r in json.loads(sel_path.read_text())["grid"] if r["enter_count"] == 6 and r["exit_count"] == 3)
    insample = {k: g16[k] for k in ("false_alarms", "onset_delay_median_s", "onset_delay_max_s",
                                    "faulty_anomaly_fraction_mean")}
    insample["source"] = str(sel_path.relative_to(ROOT))
    res = {"protocol": "docs/adr/0020-in-domain-statistical-rigour.md (c)", "git_commit": git_commit(),
           "seeds": a.seeds, "test_flights_used": False, "runtime_default_changed": False,
           "probabilities": "LOMO last-epoch models (training.cv_lomo), held-out flights only",
           "simplification": "per-window decision = argmax; no UNKNOWN threshold, no idle gate",
           "streams": sorted({f"{k[0]}:{k[2]}" for k in streams}),
           "budget": {"healthy_minutes": minutes, "allowed_false_alarms": budget, "rule": "<= 1 per 10 min"},
           "grid": rows, "chosen": chosen, "pareto_fa_vs_median_delay": pareto,
           "current_default_6_3": {**cur, "false_alarms_count_ci95": [round(lo, 2), round(hi, 2)],
                                   "in_sample_adr16_train_val": insample},
           "seconds": round(time.time() - t0, 1)}
    print("chosen:", chosen)
    print("wrote", write_json("alarm_oof_secim.json", res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
