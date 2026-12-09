"""E01: classical baselines on hand-crafted IMU window features (UAV-FD, flight-level split).

python -m training.baselines [--rates 375 100] [--out runs/baselines]

Feature extractor is pure numpy (portable to the board). Models are fitted on TRAIN only and evaluated on
VALIDATION only; the test split is never loaded. Metrics come from tiny_aero.metrics.classification_report
so numbers are comparable with the CNN runs (training/train.py).

Train impacts: the stored train split has no impact windows. They are built exactly as training/train.py
does (seed 1 -> pool_rng = default_rng(seed + 1000), impact_fraction 0.3333 from tinymotionnet.json),
so the classical models see the same semi-synthetic train impacts as the CNN run with seed 1.

Views:
  3class  : normal / abnormal_vibration / impact_or_shock (val has stored impacts).
  binary  : normal vs abnormal_vibration only (impact windows dropped from train and val); models are
            refitted on that 2-class train set.
  iforest : IsolationForest fitted on TRAIN NORMAL windows only; anomaly = not normal. Reported on the
            3-class val set mapped to normal/anomaly, and on the normal-vs-vibration subset.

Threshold rules: one scalar feature, thresholds chosen on TRAIN by exhaustive search over a quantile grid
maximising train balanced accuracy. For k classes the feature axis is cut into k intervals by k-1
thresholds (t1 < t2 for 3 classes) and every assignment (permutation) of classes to intervals is tried,
so the rule direction is learned, not assumed.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from tiny_aero.metrics import classification_report  # noqa: E402

CHANNELS = ["ax", "ay", "az", "gx", "gy", "gz", "acc_mag", "gyr_mag"]
N_BANDS = 8
STATS = ["rms", "std", "ptp", "kurt", "crest"] + [f"band{b}" for b in range(N_BANDS)] + ["centroid"]
N_STATS = len(STATS)
EPS = 1e-12
N_JOBS = 2
IMPACT_SEED = 1  # same seed as the CNN reference run (tinymotionnet.json "seed": 1)
IMPACT_FRACTION = 0.3333


# --------------------------------------------------------------------------- features


def channel_features(s: np.ndarray, fs: float) -> np.ndarray:
    """s: [N, W] one channel per window -> [N, N_STATS].

    rms   sqrt(mean(s^2)) (includes DC, e.g. gravity on az)
    std   standard deviation
    ptp   max - min
    kurt  Pearson kurtosis E[(s-mu)^4]/sigma^4 (gaussian = 3); 0 for a constant window
    crest max|s| / rms
    band  log(power + eps) in 8 equal-width bands over FFT bins 1..W/2 (DC removed); power is the
          one-sided periodogram |X_k|^2 / W^2 (x2 for non-DC/non-Nyquist bins) so a sine of amplitude A
          puts ~A^2/2 into its band
    centroid sum(f * P) / sum(P) over bins 1..W/2, in Hz
    """
    s = np.asarray(s, dtype=np.float64)
    n, w = s.shape
    mu = s.mean(axis=1, keepdims=True)
    d = s - mu
    var = (d ** 2).mean(axis=1)
    std = np.sqrt(var)
    rms = np.sqrt((s ** 2).mean(axis=1))
    ptp = s.max(axis=1) - s.min(axis=1)
    m4 = (d ** 4).mean(axis=1)
    kurt = np.where(var > EPS, m4 / np.maximum(var, EPS) ** 2, 0.0)
    crest = np.where(rms > EPS, np.abs(s).max(axis=1) / np.maximum(rms, EPS), 0.0)
    spec = np.fft.rfft(d, axis=1)
    p = (np.abs(spec) ** 2) / (w ** 2)
    p[:, 1:] *= 2.0
    if w % 2 == 0:
        p[:, -1] /= 2.0
    freqs = np.fft.rfftfreq(w, d=1.0 / fs)
    p1, f1 = p[:, 1:], freqs[1:]
    edges = np.linspace(0, p1.shape[1], N_BANDS + 1).round().astype(int)
    bands = np.stack([np.log(p1[:, edges[b]:edges[b + 1]].sum(axis=1) + EPS) for b in range(N_BANDS)], axis=1)
    tot = p1.sum(axis=1)
    centroid = np.where(tot > EPS, (p1 * f1).sum(axis=1) / np.maximum(tot, EPS), 0.0)
    return np.column_stack([rms, std, ptp, kurt, crest, bands, centroid])


def band_edges_hz(fs: float, w: int = 128) -> List[Tuple[float, float]]:
    f1 = np.fft.rfftfreq(w, d=1.0 / fs)[1:]
    edges = np.linspace(0, len(f1), N_BANDS + 1).round().astype(int)
    return [(float(f1[edges[b]]), float(f1[edges[b + 1] - 1])) for b in range(N_BANDS)]


def extract_features(x: np.ndarray, fs: float) -> Tuple[np.ndarray, List[str]]:
    """x: [N, W, 6] SI units (ax, ay, az m/s^2; gx, gy, gz rad/s) -> ([N, 8*N_STATS], names)."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3 or x.shape[2] != 6:
        raise ValueError(f"expected [N, W, 6], got {x.shape}")
    chans = [x[:, :, i] for i in range(6)]
    chans.append(np.linalg.norm(x[:, :, :3], axis=2))
    chans.append(np.linalg.norm(x[:, :, 3:], axis=2))
    feats = np.concatenate([channel_features(c, fs) for c in chans], axis=1)
    names = [f"{c}_{s}" for c in CHANNELS for s in STATS]
    return feats, names


def feature_columns(names: Sequence[str], channels: Sequence[str]) -> np.ndarray:
    return np.array([i for i, n in enumerate(names) if n.rsplit("_", 1)[0] in channels])


def rule_features(F: np.ndarray, names: Sequence[str]) -> Dict[str, np.ndarray]:
    """Scalar features used by the threshold rules (definitions documented in the json)."""
    col = {n: i for i, n in enumerate(names)}
    axes = CHANNELS[:6]
    hi = [f"band{b}" for b in range(N_BANDS // 2, N_BANDS)]
    hi_power = np.sum([np.exp(F[:, col[f"{a}_{b}"]]) for a in axes for b in hi], axis=0)
    return {
        "gyr_mag_rms": F[:, col["gyr_mag_rms"]],
        "total_ac_energy": np.sum([F[:, col[f"{a}_std"]] ** 2 for a in axes], axis=0),
        "acc_mag_ptp": F[:, col["acc_mag_ptp"]],
        "acc_mag_kurtosis": F[:, col["acc_mag_kurt"]],
        "high_band_log_energy": np.log(hi_power + EPS),
    }


RULE_DEFS = {
    "gyr_mag_rms": "RMS of |gyro| (rad/s)",
    "total_ac_energy": "sum over the 6 axes of the window variance (mean removed)",
    "acc_mag_ptp": "peak-to-peak of |accel| (m/s^2)",
    "acc_mag_kurtosis": "Pearson kurtosis of |accel|",
    "high_band_log_energy": "log of summed periodogram power in the upper half of the spectrum (bands 4-7), all 6 axes",
}


# --------------------------------------------------------------------------- threshold rules


def fit_threshold_rule(f: np.ndarray, y: np.ndarray, n_classes: int, grid: int = 512) -> Dict[str, object]:
    """Exhaustive search of k-1 thresholds on a quantile grid (or all midpoints if few values) + class-to-interval permutation.

    Maximises balanced accuracy on (f, y). Supports n_classes in {2, 3}.
    """
    f = np.asarray(f, dtype=np.float64)
    y = np.asarray(y)
    u = np.unique(f)
    if len(u) <= grid + 1:  # few distinct values: every midpoint is a candidate (exact search)
        cand = (u[:-1] + u[1:]) / 2 if len(u) > 1 else u
    else:
        cand = np.unique(np.quantile(f, np.linspace(0, 1, grid + 1)[1:-1]))
    # F[c, j] = P(f <= cand[j] | class c)
    F = np.stack([(f[y == c][:, None] <= cand[None, :]).mean(axis=0) for c in range(n_classes)])
    best = (-1.0, None, None)
    for perm in itertools.permutations(range(n_classes)):
        if n_classes == 2:
            ba = 0.5 * (F[perm[0]] + 1 - F[perm[1]])
            j = int(np.argmax(ba))
            if ba[j] > best[0]:
                best = (float(ba[j]), [float(cand[j])], list(perm))
        elif n_classes == 3:
            lo = F[perm[0]][:, None]
            mid = F[perm[1]][None, :] - F[perm[1]][:, None]
            hi = 1 - F[perm[2]][None, :]
            ba = (lo + mid + hi) / 3.0
            ba = np.where(np.triu(np.ones_like(ba, dtype=bool), k=1), ba, -1.0)
            j1, j2 = np.unravel_index(int(np.argmax(ba)), ba.shape)
            if ba[j1, j2] > best[0]:
                best = (float(ba[j1, j2]), [float(cand[j1]), float(cand[j2])], list(perm))
        else:
            raise ValueError("n_classes must be 2 or 3")
    return {"train_balanced_accuracy": best[0], "thresholds": best[1], "interval_classes": best[2]}


def apply_threshold_rule(f: np.ndarray, rule: Dict[str, object]) -> np.ndarray:
    idx = np.searchsorted(np.asarray(rule["thresholds"]), np.asarray(f, dtype=np.float64), side="left")
    return np.asarray(rule["interval_classes"])[idx]


# --------------------------------------------------------------------------- data


def load_split(proc: Path, name: str):
    d = np.load(proc / f"{name}.npz", allow_pickle=False)
    return d["x"].astype(np.float32), d["y"].astype(np.int64), d["g"]


def build_train_with_impacts(xtr, ytr, gtr, fs: float, imp: int, seed: int = IMPACT_SEED,
                             fraction: float = IMPACT_FRACTION):
    """Same construction as training/train.py (fixed pool of train impacts from train windows)."""
    from training.prepare_data import inject_impact

    n_imp = int(len(xtr) * fraction / (1 - fraction))
    pool_rng = np.random.default_rng(seed + 1000)
    src = pool_rng.choice(len(xtr), size=n_imp, replace=False)
    ximp = np.stack([inject_impact(xtr[j], pool_rng, fs)[0] for j in src])
    return (np.concatenate([xtr, ximp]), np.concatenate([ytr, np.full(n_imp, imp)]),
            np.concatenate([gtr, gtr[src]]))


def load_dataset(rate: int):
    proc = Path(f"~/code/tiny-aero-data/processed/uavfd_{rate}hz_w128").expanduser()
    dman = json.loads((proc / "dataset_manifest.json").read_text())
    classes = dman["classes"]
    fs = float(dman["config"]["sample_rate_hz"])
    xtr, ytr, gtr = load_split(proc, "train")
    xva, yva, gva = load_split(proc, "val")
    assert not set(gtr.tolist()) & set(gva.tolist()), "train/val flight leakage"
    imp = classes.index("impact_or_shock")
    xtr, ytr, gtr = build_train_with_impacts(xtr, ytr, gtr, fs, imp)
    return {"classes": classes, "fs": fs, "xtr": xtr, "ytr": ytr, "gtr": gtr, "xva": xva, "yva": yva,
            "gva": gva, "imp": imp, "proc": str(proc),
            "sha256": {s: dman["splits"][s]["sha256"] for s in ("train", "val")}}


# --------------------------------------------------------------------------- models


def make_logreg():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced", C=1.0))


def make_rf(seed: int = 0):
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                  n_jobs=N_JOBS, random_state=seed)


def short(rep: Dict[str, object]) -> Dict[str, object]:
    keys = ["macro_f1", "balanced_accuracy", "accuracy", "anomaly_precision", "anomaly_recall",
            "false_positive_rate", "false_negative_rate"]
    out = {k: rep[k] for k in keys}
    out["per_class_f1"] = {k: v["f1"] for k, v in rep["per_class"].items()}
    out["confusion_matrix"] = rep["confusion_matrix"]
    return out


def run_rate(rate: int) -> Dict[str, object]:
    from sklearn.ensemble import IsolationForest

    t0 = time.time()
    D = load_dataset(rate)
    classes, fs, imp = D["classes"], D["fs"], D["imp"]
    Ftr, names = extract_features(D["xtr"], fs)
    Fva, _ = extract_features(D["xva"], fs)
    ytr, yva = D["ytr"], D["yva"]
    t_feat = time.time() - t0
    bmask_tr, bmask_va = ytr != imp, yva != imp
    bin_classes = classes[:2]
    res: Dict[str, object] = {"rate_hz": rate, "fs": fs, "n_features": len(names), "feature_names": names,
                              "band_edges_hz": band_edges_hz(fs), "dataset": D["proc"], "dataset_sha256": D["sha256"],
                              "n_train": int(len(ytr)), "train_class_counts": np.bincount(ytr, minlength=3).tolist(),
                              "n_val": int(len(yva)), "val_class_counts": np.bincount(yva, minlength=3).tolist(),
                              "feature_seconds": t_feat, "models": {}}
    M = res["models"]

    # (a) threshold rules
    rtr, rva = rule_features(Ftr, names), rule_features(Fva, names)
    for fname in rtr:
        r3 = fit_threshold_rule(rtr[fname], ytr, 3)
        r2 = fit_threshold_rule(rtr[fname][bmask_tr], ytr[bmask_tr], 2)
        M[f"thr_{fname}"] = {
            "definition": RULE_DEFS[fname],
            "3class": {"rule": r3, **short(classification_report(yva, apply_threshold_rule(rva[fname], r3), classes))},
            "binary": {"rule": r2, **short(classification_report(yva[bmask_va], apply_threshold_rule(rva[fname][bmask_va], r2), bin_classes))},
        }
    # best single feature among all extracted features, selected on TRAIN balanced accuracy
    best3 = max(range(len(names)), key=lambda i: fit_threshold_rule(Ftr[:, i], ytr, 3, grid=64)["train_balanced_accuracy"])
    best2 = max(range(len(names)), key=lambda i: fit_threshold_rule(Ftr[bmask_tr, i], ytr[bmask_tr], 2, grid=64)["train_balanced_accuracy"])
    r3 = fit_threshold_rule(Ftr[:, best3], ytr, 3)
    r2 = fit_threshold_rule(Ftr[bmask_tr, best2], ytr[bmask_tr], 2)
    M["thr_best_single_feature"] = {
        "definition": "single feature with highest TRAIN balanced accuracy among all extracted features",
        "3class": {"feature": names[best3], "rule": r3,
                   **short(classification_report(yva, apply_threshold_rule(Fva[:, best3], r3), classes))},
        "binary": {"feature": names[best2], "rule": r2,
                   **short(classification_report(yva[bmask_va], apply_threshold_rule(Fva[bmask_va, best2], r2), bin_classes))},
    }

    # (b) logistic regression, (c) random forest
    for mname, factory in (("logreg", make_logreg), ("random_forest", make_rf)):
        t1 = time.time()
        m3 = factory().fit(Ftr, ytr)
        p3 = m3.predict(Fva)
        m2 = factory().fit(Ftr[bmask_tr], ytr[bmask_tr])
        p2 = m2.predict(Fva[bmask_va])
        M[mname] = {"3class": short(classification_report(yva, p3, classes)),
                    "binary": short(classification_report(yva[bmask_va], p2, bin_classes)),
                    "fit_predict_seconds": time.time() - t1}
        if mname == "random_forest":
            imp_ = m3.feature_importances_
            M[mname]["top_features_3class"] = [[names[i], float(imp_[i])] for i in np.argsort(imp_)[::-1][:10]]
            imp_ = m2.feature_importances_
            M[mname]["top_features_binary"] = [[names[i], float(imp_[i])] for i in np.argsort(imp_)[::-1][:10]]

    # (d) isolation forest on train normals only
    t1 = time.time()
    iso = IsolationForest(n_estimators=300, contamination="auto", random_state=0, n_jobs=N_JOBS)
    iso.fit(Ftr[ytr == 0])
    pa = (iso.predict(Fva) == -1).astype(int)  # 1 = anomaly
    M["isolation_forest"] = {
        "note": "fitted on TRAIN normal windows only; anomaly = not normal; sklearn default offset (contamination='auto')",
        "normal_vs_anomaly_all_val": short(classification_report((yva != 0).astype(int), pa, ["normal", "anomaly"])),
        "binary": short(classification_report((yva[bmask_va] != 0).astype(int), pa[bmask_va], ["normal", "anomaly"])),
        "fit_predict_seconds": time.time() - t1,
    }
    res["seconds"] = time.time() - t0
    return res


def table_rows(results: Dict[str, Dict[str, object]]) -> List[List[str]]:
    rows = []
    for rate, r in results.items():
        for m, v in r["models"].items():
            if m == "isolation_forest":
                rows.append([rate, m, "-", "-", f"{v['binary']['macro_f1']:.3f}", f"{v['binary']['balanced_accuracy']:.3f}",
                             f"{v['normal_vs_anomaly_all_val']['macro_f1']:.3f}"])
            else:
                rows.append([rate, m, f"{v['3class']['macro_f1']:.3f}", f"{v['3class']['balanced_accuracy']:.3f}",
                             f"{v['binary']['macro_f1']:.3f}", f"{v['binary']['balanced_accuracy']:.3f}", "-"])
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rates", type=int, nargs="+", default=[375, 100])
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "baselines")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    results = {}
    for rate in a.rates:
        print(f"[{rate} Hz] running ...", flush=True)
        results[f"{rate}hz"] = run_rate(rate)
        print(f"[{rate} Hz] done in {results[f'{rate}hz']['seconds']:.1f}s", flush=True)
    import sklearn

    out = {"experiment_id": "E01_classical_baselines", "split": "validation", "impact_seed": IMPACT_SEED,
           "env": {"python": sys.version.split()[0], "numpy": np.__version__, "sklearn": sklearn.__version__},
           "total_seconds": time.time() - t0, "results": results}
    (a.out / "baselines.json").write_text(json.dumps(out, indent=2))
    header = ["rate", "model", "3c_macroF1", "3c_balAcc", "bin_macroF1", "bin_balAcc", "nrm_vs_anom_F1"]
    rows = table_rows(results)
    with open(a.out / "baselines.csv", "w") as fh:
        fh.write(",".join(header) + "\n")
        for r in rows:
            fh.write(",".join(r) + "\n")
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(header)]
    print("  ".join(h.ljust(w) for h, w in zip(header, widths)))
    for r in rows:
        print("  ".join(c.ljust(w) for c, w in zip(r, widths)))
    print(f"wrote {a.out / 'baselines.json'} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
