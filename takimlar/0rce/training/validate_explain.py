"""Quantitative faithfulness checks for tiny_aero.explain (dev only, VALIDATION split only).

(a) impact direction: inject a shock with a KNOWN direction d into real val windows (same physics as
    training.prepare_data.inject_impact, re-implemented here so d is returned), explain with
    target=impact class, and compare argmax|d_i| (chance 1/3) with
      * the top occlusion-attributed accel axis (+ Spearman of the accel shares vs |d|),
      * the top accel axis of signal_evidence (energy inside the model-chosen time segment);
    also: does the model-chosen time_focus segment contain the shock onset?
(b) deletion: on abnormal_vibration val windows, perturbing the top-1 attributed axis must lower the
    predicted-class probability more than perturbing a random axis. Zero-occlusion is the explainer's
    own operator (consistency only: top-1 wins by construction). Non-circular operators: attenuation
    x0.5, 4-tap moving-average low-pass (zeros at 93.75 / 187.5 Hz; removes the rotor 1x band), time
    permutation and N(0,1) noise replacement (the last two ADD broadband energy, reported as-is).
(c) frequency sanity: 95-140 Hz energy share of the top attributed axis, vibration vs normal windows.

Never loads test.npz or test-seti/.

python -m training.validate_explain [--data DIR] [--n-impact 600] [--seed 0]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from tiny_aero.contracts import CHANNELS  # noqa: E402
from tiny_aero.explain import axis_spectrum, explain_window, top_axis  # noqa: E402
from tiny_aero.inference import OnnxModel, softmax  # noqa: E402
from tiny_aero.preprocessing import to_input_tensor  # noqa: E402
from training.prepare_data import G0, biquad_lowpass, lfilter  # noqa: E402

ACC = ("ax", "ay", "az")
VIB_BAND = 3  # index of (95, 140) in DEFAULT_BANDS
OPERATORS = ("zero", "half", "lowpass_ma4", "time_permute", "noise_replace")


def inject_impact_dir(x: np.ndarray, rng: np.random.Generator, fs: float, sim_fs: float = 1000.0):
    """Same physics and same RNG draw order as prepare_data.inject_impact, but also returns d."""
    n = len(x)
    dur = rng.uniform(0.003, 0.025)
    amp = rng.uniform(1.5, 8.0) * G0
    onset = rng.uniform(0.15, 0.85) * n / fs
    d = rng.normal(size=3)
    d /= np.linalg.norm(d)
    w_axis = rng.normal(size=3)
    w_axis /= np.linalg.norm(w_axis)
    gyro_amp = rng.uniform(0.3, 3.0)
    ring_f = rng.uniform(15, 40)
    ring_tau = rng.uniform(0.02, 0.12)
    ring_amp = rng.uniform(0.0, 0.4)
    T = n / fs
    ts = np.arange(0, T, 1 / sim_fs)
    tau = ts - onset
    pulse = np.where((tau >= 0) & (tau < dur), np.sin(np.pi * np.clip(tau, 0, dur) / dur), 0.0)
    ring = np.where(tau >= dur, np.exp(-(tau - dur) / ring_tau) * np.sin(2 * np.pi * ring_f * (tau - dur)), 0.0)
    acc_f = lfilter(*biquad_lowpass(20.0, sim_fs), amp * (pulse + ring_amp * ring))
    gyr_f = lfilter(*biquad_lowpass(46.0, sim_fs), gyro_amp * (pulse + ring_amp * ring))
    idx = np.clip(np.round(np.arange(n) / fs * sim_fs).astype(int), 0, len(ts) - 1)
    y = x.astype(np.float64).copy()
    y[:, :3] += np.outer(acc_f[idx], d)
    y[:, 3:] += np.outer(gyr_f[idx], w_axis)
    return y.astype(np.float32), d, {"amp_g": amp / G0, "dur_ms": dur * 1e3, "onset_s": onset}


def perturb(t: np.ndarray, c: int, op: str, rng: np.random.Generator) -> np.ndarray:
    t = t.copy()
    s = t[0, c, 0, :]
    if op == "zero":
        t[0, c, 0, :] = 0.0
    elif op == "half":
        t[0, c, 0, :] = 0.5 * s
    elif op == "lowpass_ma4":
        t[0, c, 0, :] = np.convolve(np.pad(s, (2, 1), mode="edge"), np.ones(4) / 4, mode="valid")
    elif op == "time_permute":
        t[0, c, 0, :] = s[rng.permutation(len(s))]
    elif op == "noise_replace":
        t[0, c, 0, :] = rng.normal(size=len(s))
    else:
        raise ValueError(op)
    return t


def stats(v) -> dict:
    v = np.asarray(v, dtype=np.float64)
    if len(v) == 0:
        return {"n": 0}
    return {"n": int(len(v)), "mean": float(v.mean()), "median": float(np.median(v)),
            "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("~/code/tiny-aero-data/processed/uavfd_375hz_w128").expanduser())
    ap.add_argument("--model", type=Path, default=ROOT / "model")
    ap.add_argument("--n-impact", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "runs/explain_validation.json")
    a = ap.parse_args()

    model = OnnxModel(a.model, backend="cpu")
    man = model.manifest
    fs = float(man.sample_rate_hz)
    imp = man.classes.index("impact_or_shock")
    vib = man.classes.index("abnormal_vibration")
    nor = man.classes.index(man.normal_class)
    d = np.load(a.data / "val.npz")  # validation split only
    X, Y, G = d["x"], d["y"], d["g"]
    rng = np.random.default_rng(a.seed)
    times = []

    def explain(x, target=None):
        t0 = time.perf_counter()
        e = explain_window(model, x, target=target)
        times.append(time.perf_counter() - t0)
        return e

    # ------------------------------------------------------------------ (a) impact direction
    base_idx = np.where(Y != imp)[0]  # real windows (normal + vibration); stored impacts have unknown d
    pick = rng.choice(base_idx, size=a.n_impact, replace=False)
    hits, ev_hits, rhos, pooled_s, pooled_d, pred_imp, top_any_acc, onset_in, amps = [], [], [], [], [], [], [], [], []
    for i in pick:
        xi, dvec, prm = inject_impact_dir(X[i], rng, fs)
        e = explain(xi, target=imp)
        pred_imp.append(int(e["target_class"] == man.classes[int(np.argmax(list(e["probs"].values())))]))
        sh = np.array([e["axis_attribution"][c]["share"] for c in ACC])
        ad = np.abs(dvec)
        true_ax = int(np.argmax(ad))
        hits.append(int(ACC.index(top_axis(e, ACC)) == true_ax))
        ev = e["signal_evidence"]["accel_energy_share"]
        ev_hits.append(int(int(np.argmax([ev[c] for c in ACC])) == true_ax))
        top_any_acc.append(int(e["axis_ranking"][0] in ACC))
        tf = e["time_focus"]
        onset_in.append(int(tf["start_s"] <= prm["onset_s"] < tf["end_s"]))
        amps.append(prm["amp_g"])
        if np.ptp(sh) > 0:
            rhos.append(float(spearmanr(sh, ad)[0]))
        ssum = sh.sum()
        pooled_s.extend((sh / ssum) if ssum > 0 else sh)
        pooled_d.extend(ad)
    hits, amps = np.asarray(hits), np.asarray(amps)
    n = len(hits)

    def acc_block(h):
        p = float(np.mean(h))
        return {"acc": p, "se": float(np.sqrt(p * (1 - p) / len(h))),
                "z_vs_chance": float((p - 1 / 3) / np.sqrt((1 / 3) * (2 / 3) / len(h)))}

    by_amp = {}
    for lo, hi in ((1.5, 3.0), (3.0, 5.0), (5.0, 8.0)):
        m = (amps >= lo) & (amps < hi)
        by_amp[f"{lo:g}-{hi:g} g"] = {"n": int(m.sum()), "acc": float(hits[m].mean()) if m.any() else None}
    seg_len = int(round(man.window * 0.25))
    res_a = {
        "n": n, "seed": a.seed, "base_windows": "val y in {normal, abnormal_vibration}",
        "n_flights": int(len(np.unique(G[pick]))), "chance": 1 / 3,
        "model_predicts_impact_rate": float(np.mean(pred_imp)),
        "occlusion_top_accel_axis": acc_block(hits),
        "occlusion_top_accel_axis_by_amplitude": by_amp,
        "spearman_per_window_accel_shares_vs_abs_d": {**stats(rhos), "n_undefined_constant_shares": n - len(rhos)},
        "spearman_pooled_accel_shares_vs_abs_d": float(spearmanr(pooled_s, pooled_d)[0]),
        "top_overall_axis_is_accel_rate": float(np.mean(top_any_acc)),
        "signal_evidence_top_accel_axis": acc_block(ev_hits),
        "time_focus_contains_onset_rate": float(np.mean(onset_in)),
        "time_focus_chance_contains_onset": seg_len / man.window,
    }

    # ------------------------------------------------------------------ (b)+(c) real val windows
    vib_idx = np.where(Y == vib)[0]
    nor_idx = np.where(Y == nor)[0]
    prng = np.random.default_rng(a.seed + 1)
    drop_top = {op: [] for op in OPERATORS}
    drop_rnd = {op: [] for op in OPERATORS}
    drop_rnd_other_zero = []
    pred_vib = []
    band_share = {"abnormal_vibration": [], "normal": []}
    band_share_ax = {"abnormal_vibration": [], "normal": []}
    for cls_name, idxs in (("abnormal_vibration", vib_idx), ("normal", nor_idx)):
        for i in idxs:
            e = explain(X[i])
            band_share[cls_name].append(e["spectrum"][0]["band_energy_share"][VIB_BAND]["share"])
            band_share_ax[cls_name].append(axis_spectrum(X[i][:, 0], fs)["band_energy_share"][VIB_BAND]["share"])
            if cls_name != "abnormal_vibration":
                continue
            pred_vib.append(int(e["target"] == vib))
            t1 = CHANNELS.index(e["axis_ranking"][0])
            r = int(prng.integers(6))
            ro = [c for c in range(6) if c != t1][int(prng.integers(5))]
            drop_rnd_other_zero.append(e["axis_attribution"][CHANNELS[ro]]["drop"])
            base_t = to_input_tensor(X[i], model.mean, model.std, man.accel_dc_removal)
            p0, tg = e["target_prob"], e["target"]
            for op in OPERATORS:
                for c, out in ((t1, drop_top[op]), (r, drop_rnd[op])):
                    if op == "zero":
                        out.append(e["axis_attribution"][CHANNELS[c]]["drop"])
                        continue
                    z = model.logits(perturb(base_t, c, op, prng)).astype(np.float64)
                    out.append(p0 - float(softmax(z)[0][tg]))
    res_b = {"n": len(pred_vib), "windows": "all val abnormal_vibration windows", "target": "predicted class",
             "predicted_is_vibration_rate": float(np.mean(pred_vib)), "operators": {}}
    for op in OPERATORS:
        tp, rp = np.asarray(drop_top[op]), np.asarray(drop_rnd[op])
        res_b["operators"][op] = {
            "top1_drop_mean": float(tp.mean()), "random_axis_drop_mean": float(rp.mean()),
            "top1_gt_random_rate": float(np.mean(tp > rp)),
            "mean_diff": float(np.mean(tp - rp)),
            "paired_diff_se": float(np.std(tp - rp, ddof=1) / np.sqrt(len(tp))),
            "circular": op == "zero",
        }
    res_b["operators"]["zero"]["random_other_axis_drop_mean"] = float(np.mean(drop_rnd_other_zero))
    res_c = {
        "band_hz": [95.0, 140.0],
        "top_attributed_axis": {k: stats(v) for k, v in band_share.items()},
        "fixed_axis_ax_reference": {k: stats(v) for k, v in band_share_ax.items()},
    }
    # (d) frequency attribution (band-stop occlusion) for BOTH classes: which band does the model rely on?
    import collections

    band_counts = {"abnormal_vibration": collections.Counter(), "normal": collections.Counter()}
    n_inf = set()
    for k_cls, cname in ((1, "abnormal_vibration"), (0, "normal")):
        for i in np.where(Y == k_cls)[0]:
            e = explain_window(model, X[i])
            n_inf.add(int(e["n_inferences"]))
            if e["target_class"] != cname:
                continue
            band_counts[cname][tuple(e["frequency_attribution"]["model_band_hz"])] += 1
    res_d = {cls: {"n": int(sum(c.values())),
                   "model_band_share": {f"{lo:g}-{hi:g}": round(v / max(1, sum(c.values())), 4)
                                        for (lo, hi), v in sorted(c.items())},
                   "model_band_counts": {f"{lo:g}-{hi:g}": int(v) for (lo, hi), v in sorted(c.items())}}
             for cls, c in band_counts.items()}
    res_d["note"] = ("windows whose predicted class equals the true class; the 95-140 Hz rotor band dominates for both "
                     "classes, so it is not a fault-specific signature")
    tt = np.asarray(times) * 1e3
    res_t = {"calls": int(len(tt)), "mean_ms": float(tt.mean()), "median_ms": float(np.median(tt)),
             "p95_ms": float(np.percentile(tt, 95)), "max_ms": float(tt.max()),
             "backend": model.info.active, "threads": 1, "inferences_per_call": sorted(n_inf),
             "machine": "dev host (not the board)"}
    out = {"model_version": man.model_version, "split": "val", "impact_direction": res_a,
           "deletion": res_b, "frequency": res_c, "frequency_attribution_band_stop": res_d, "timing": res_t}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    oa, ea = res_a["occlusion_top_accel_axis"], res_a["signal_evidence_top_accel_axis"]
    sp = res_a["spearman_per_window_accel_shares_vs_abs_d"]
    print(f"model {man.model_version}  split=val")
    print(f"(a) impact direction  n={n} flights={res_a['n_flights']} "
          f"predicted impact={res_a['model_predicts_impact_rate']:.3f}  chance=0.333")
    print(f"  occlusion top accel axis == argmax|d|   {oa['acc']:.3f} +-{oa['se']:.3f}  z={oa['z_vs_chance']:.1f}")
    for k, v in by_amp.items():
        print(f"      amp {k:9s} n={v['n']:3d} acc={v['acc']:.3f}")
    print(f"  Spearman accel shares vs |d|: per-window mean={sp['mean']:.3f} median={sp['median']:.3f} "
          f"(n={sp['n']}, {sp['n_undefined_constant_shares']} undefined); pooled="
          f"{res_a['spearman_pooled_accel_shares_vs_abs_d']:.3f}")
    print(f"  signal_evidence top accel axis          {ea['acc']:.3f} +-{ea['se']:.3f}")
    print(f"  time_focus contains onset               {res_a['time_focus_contains_onset_rate']:.3f} "
          f"(chance {res_a['time_focus_chance_contains_onset']:.3f})")
    print(f"(b) deletion  n={res_b['n']} vibration windows (predicted vibration {res_b['predicted_is_vibration_rate']:.3f})")
    print(f"  {'operator':14s} {'top1':>8s} {'random':>8s} {'top1>rnd':>9s} {'diff+-se':>18s}")
    for op, v in res_b["operators"].items():
        print(f"  {op:14s} {v['top1_drop_mean']:8.4f} {v['random_axis_drop_mean']:8.4f} "
              f"{v['top1_gt_random_rate']:9.3f} {v['mean_diff']:9.4f}+-{v['paired_diff_se']:.4f}"
              + ("  (circular)" if v["circular"] else ""))
    print("(c) 95-140 Hz energy share")
    for k in ("abnormal_vibration", "normal"):
        s1, s2 = res_c["top_attributed_axis"][k], res_c["fixed_axis_ax_reference"][k]
        print(f"  {k:18s} top-axis mean={s1['mean']:.3f} median={s1['median']:.3f} n={s1['n']} | "
              f"ax mean={s2['mean']:.3f} median={s2['median']:.3f}")
    print(f"timing: {res_t['calls']} calls mean {res_t['mean_ms']:.2f} ms median {res_t['median_ms']:.2f} "
          f"p95 {res_t['p95_ms']:.2f} ms ({res_t['backend']}, 1 thread)")
    print(f"wrote {a.out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
