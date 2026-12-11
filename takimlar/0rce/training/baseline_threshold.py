"""Learn-and-monitor threshold rule, in-domain and cross-session (ADR-0020 (c2); in-domain part of SCI-08).

python -m training.baseline_threshold   # -> benchmarks/dogrulama_2026-12-12/ogren_izle_esik.json

Non-test flights only. `bands` features, the runtime BaselineLearner (20 s, quantile 0.995) and the runtime
debounce (k = 4). src/tiny_aero/baseline.py is not modified: alternative multipliers are applied to the learned
q99.5 score here, and the CUSUM rule lives in this module.
"""

from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tiny_aero.baseline import DeviceBaseline  # noqa: E402
from tiny_aero.contracts import ModelManifest  # noqa: E402
from training.rigour_common import assert_no_test, git_commit, write_json  # noqa: E402

HEALTHY = ("NO_FAULT1", "NO_FAULT2", "NO_FAULT3", "NO_FAULT4")
FAULTY = tuple(f"FAULT_M{m}_{s}" for m in (1, 2, 3, 5, 6) for s in (5, 10))
MULTS = (1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)
KAPPAS = (0.5, 1.0, 1.5)
HS = (2.0, 5.0, 10.0, 20.0)
K = 4
LEARN_S = 20.0


def debounce(novel: List, k: int = K):
    """Runtime NoveltyMonitor semantics; None = ignored window. Returns (episodes, active flags of scored windows,
    index of first start)."""
    active, on, off, eps, first, flags = False, 0, 0, 0, None, []
    for i, nv in enumerate(novel):
        if nv is None:
            continue
        if nv:
            on, off = on + 1, 0
            if not active and on >= k:
                active, eps = True, eps + 1
                first = i if first is None else first
        else:
            off, on = off + 1, 0
            if active and off >= k:
                active = False
        flags.append(active)
    return eps, flags, first


def cusum(z: List, kappa: float, h: float):
    s, active, eps, first, flags = 0.0, False, 0, None, []
    for i, zi in enumerate(z):
        if zi is None:
            continue
        s = max(0.0, s + zi - kappa)
        if not active and s >= h:
            active, eps = True, eps + 1
            first = i if first is None else first
        elif active and s == 0.0:
            active = False
        flags.append(active)
    return eps, flags, first


class Stream:
    def __init__(self, name, w, feats):
        self.name, self.w, self.feats = name, w, feats

    def scores(self, b: DeviceBaseline) -> List:
        s = b.score_batch(self.feats)
        return [float(v) if (g and np.isfinite(v)) else None for v, g in zip(s, self.w.gated)]

    @property
    def minutes(self) -> float:
        return float(self.w.t_end[-1] - self.w.t_start[0]) / 60.0


def episodes_ratio(sc: List, q: float, m: float):
    return debounce([None if v is None else v > q * m for v in sc])


def main() -> int:
    from training.validate_baseline import FS, Windows, auroc, compute_features, flight_stream, learn

    t0 = time.time()
    import json

    cfg = json.loads((ROOT / "training/configs/dataset_375hz.json").read_text())
    raw = Path(cfg["raw_dir"]).expanduser()
    gate = ModelManifest.load(ROOT / "model" / "manifest.json").idle_gate
    assert_no_test(HEALTHY + FAULTY)
    S: Dict[str, Stream] = {}
    for f in HEALTHY + FAULTY:
        t, x = flight_stream(raw, f, cfg)
        w = Windows(t, x, gate)
        S[f] = Stream(f, w, compute_features(w, "bands", None))
    learned = {}
    for a in HEALTHY:
        b, last = learn(S[a].w, "bands", None, LEARN_S, gate)
        learned[a] = (b, last)

    # ---- 1. leave-one-healthy-flight-out multiplier selection
    pairs = [(a, b) for a in HEALTHY for b in HEALTHY if a != b]
    pair_scores = {(a, b): S[b].scores(learned[a][0]) for a, b in pairs}
    minutes = sum(S[b].minutes for _, b in pairs)
    budget = int(np.floor(minutes / 10.0))
    grid = []
    for m in MULTS:
        eps = sum(episodes_ratio(pair_scores[p], learned[p[0]][0].train_quantile_score, m)[0] for p in pairs)
        grid.append({"multiplier": m, "false_alarm_episodes": eps, "feasible": eps <= budget})
    feas = [g for g in grid if g["feasible"]]
    m_star = feas[0]["multiplier"] if feas else None

    def detection(a, m, rule="mult", kappa=None, h=None):
        b = learned[a][0]
        q = b.train_quantile_score
        out = {}
        for f in FAULTY:
            sc = S[f].scores(b)
            if rule == "mult":
                eps, flags, first = episodes_ratio(sc, q, m)
            else:
                eps, flags, first = cusum([None if v is None else float(np.log(max(v, 1e-12) / q)) for v in sc],
                                          kappa, h)
            out[f] = {"episodes": eps, "frac_time_in_alarm": round(float(np.mean(flags)), 4) if flags else None,
                      "t_first_episode_s": None if first is None else round(float(S[f].w.t_end[first]
                                                                                   - S[f].w.t_start[0]), 2)}
        return out

    det = {}
    for a in HEALTHY:
        b = learned[a][0]
        hs = np.concatenate([[v for v in S[h].scores(b) if v is not None] for h in HEALTHY if h != a])
        fs_ = np.concatenate([[v for v in S[f].scores(b) if v is not None] for f in FAULTY])
        det[a] = {"auroc_other_healthy_vs_faulty": round(auroc(hs, fs_), 4),
                  "current_m1.5": detection(a, 1.5),
                  "selected": detection(a, m_star) if m_star else None}

    def mean_frac(dd):
        v = [r["frac_time_in_alarm"] for x in dd.values() for r in x.values() if r["frac_time_in_alarm"] is not None]
        return round(float(np.mean(v)), 4) if v else None

    # ---- 2. multi-session learning (two healthy flights, 20 s each)
    multi = []
    for a, b2 in itertools.combinations(HEALTHY, 2):
        fa = S[a].feats[: learned[a][1] + 1][S[a].w.gated[: learned[a][1] + 1]]
        fb = S[b2].feats[: learned[b2][1] + 1][S[b2].w.gated[: learned[b2][1] + 1]]
        bl = DeviceBaseline.fit(np.concatenate([fa, fb]), kind="bands", quantile=0.995, multiplier=1.5)
        rest = [h for h in HEALTHY if h not in (a, b2)]
        sc_h = {h: S[h].scores(bl) for h in rest}
        sc_f = {f: S[f].scores(bl) for f in FAULTY}
        row = {"learned_on": [a, b2], "evaluated_healthy": rest,
               "healthy_minutes": round(sum(S[h].minutes for h in rest), 2), "by_multiplier": {}}
        for m in MULTS:
            fa_eps = sum(episodes_ratio(sc_h[h], bl.train_quantile_score, m)[0] for h in rest)
            fr = [np.mean(episodes_ratio(sc_f[f], bl.train_quantile_score, m)[1]) for f in FAULTY]
            row["by_multiplier"][str(m)] = {"false_alarm_episodes": fa_eps, "faulty_frac_time_in_alarm_mean":
                                            round(float(np.mean(fr)), 4)}
        multi.append(row)
    m_minutes = sum(r["healthy_minutes"] for r in multi)
    m_budget = int(np.floor(m_minutes / 10.0))
    m_grid = []
    for m in MULTS:
        eps = sum(r["by_multiplier"][str(m)]["false_alarm_episodes"] for r in multi)
        fr = float(np.mean([r["by_multiplier"][str(m)]["faulty_frac_time_in_alarm_mean"] for r in multi]))
        m_grid.append({"multiplier": m, "false_alarm_episodes": eps, "faulty_frac_time_in_alarm_mean": round(fr, 4),
                       "feasible": eps <= m_budget})
    m_feas = [g for g in m_grid if g["feasible"]]

    # ---- 3. CUSUM on ln(score / q99.5), selected with the leave-one-out FA budget
    c_grid = []
    for kappa in KAPPAS:
        for h in HS:
            eps = 0
            for a, b2 in pairs:
                q = learned[a][0].train_quantile_score
                eps += cusum([None if v is None else float(np.log(max(v, 1e-12) / q)) for v in pair_scores[(a, b2)]],
                             kappa, h)[0]
            dd = {a: detection(a, None, "cusum", kappa, h) for a in HEALTHY}
            c_grid.append({"kappa": kappa, "h": h, "false_alarm_episodes": eps, "feasible": eps <= budget,
                           "faulty_frac_time_in_alarm_mean": mean_frac(dd)})
    c_feas = [g for g in c_grid if g["feasible"]]
    c_best = max(c_feas, key=lambda g: (g["faulty_frac_time_in_alarm_mean"], -g["h"], -g["kappa"])) if c_feas else None
    c_det = {a: detection(a, None, "cusum", c_best["kappa"], c_best["h"]) for a in HEALTHY} if c_best else None

    res = {"protocol": "docs/adr/0020-in-domain-statistical-rigour.md (c2)", "git_commit": git_commit(),
           "test_flights_used": False, "feature_kind": "bands", "learn_s": LEARN_S, "quantile": 0.995, "k": K,
           "fs_hz": FS, "healthy": list(HEALTHY), "faulty": list(FAULTY),
           "budget_rule": "<= 1 episode per 10 min of pooled healthy stream (ADR-0020)",
           "loho": {"pairs": len(pairs), "healthy_minutes": round(minutes, 2), "allowed_episodes": budget,
                    "grid": grid, "selected_multiplier": m_star,
                    "selected_note": "smallest multiplier within budget" if m_star else "no multiplier within budget"},
           "detection_per_learned_flight": det,
           "faulty_frac_time_in_alarm_mean": {"current_m1.5": mean_frac({a: det[a]["current_m1.5"] for a in HEALTHY}),
                                              "selected": mean_frac({a: det[a]["selected"] for a in HEALTHY})
                                              if m_star else None},
           "multi_session": {"healthy_minutes": round(m_minutes, 2), "allowed_episodes": m_budget, "grid": m_grid,
                             "selected_multiplier": m_feas[0]["multiplier"] if m_feas else None, "rows": multi},
           "cusum": {"grid": c_grid, "selected": c_best, "detection_per_learned_flight": c_det},
           "runtime_default_changed": False, "seconds": round(time.time() - t0, 1)}
    print(json.dumps({k: res[k] for k in ("loho", "faulty_frac_time_in_alarm_mean")}, indent=1)[:3000])
    print("multi:", res["multi_session"]["selected_multiplier"], "cusum:", c_best)
    print("wrote", write_json("ogren_izle_esik.json", res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
