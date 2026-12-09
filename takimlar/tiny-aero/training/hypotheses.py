"""Hypothesis experiments H2 and H5 on the 375 Hz UAV-FD windows (test split never loaded).

python -m training.hypotheses [--only H2 H5] [--no-cnn] [--out runs/baselines]

H2  multi-axis vs single-axis/subset features (RandomForest, fitted on TRAIN incl. the same
    semi-synthetic train impacts as training/train.py seed 1, evaluated on VALIDATION).
    Subsets: all 6 axes (per-axis features), all 6 axes + magnitudes, accel only, gyro only,
    magnitudes only, single best axis. The single axis is picked on TRAIN only with 5-fold
    StratifiedGroupKFold by flight (3-class macro-F1), never on validation.

H5  evaluation protocol: random window-level split vs flight-grouped split. Data = 375 Hz train + val
    pooled, binary normal vs abnormal_vibration (stored real windows only, impacts dropped).
      (i)  random: StratifiedKFold(5, shuffle, seed 0) over windows -> each fold is an 80/20 window split;
           windows overlap by 50% (stride 64, window 128) and 3 IMUs log the same flight, so near-duplicate
           windows land on both sides (leakage by construction).
      (ii) grouped: StratifiedGroupKFold(5, shuffle, seed 0) with group = flight id (a GroupKFold variant
           that also balances labels; with 4 normal flights in 14 one fold necessarily has no normal flight).
    Models: RandomForest on E01 features, and TinyMotionNet widths [8,16,32] (15 epochs, CPU, 2 threads,
    seed 0, one run per fold, last-epoch weights, normalisation stats from the training fold only).
    Reported: mean +- std of per-fold macro-F1 and macro-F1 of pooled out-of-fold predictions.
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
for _p in (ROOT / "src", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from tiny_aero.metrics import classification_report  # noqa: E402
from training.baselines import (CHANNELS, N_JOBS, extract_features, feature_columns, load_dataset,  # noqa: E402
                                load_split, make_rf, short)

RATE = 375
SEED = 0


def _cv(protocol: str, y: np.ndarray, g: np.ndarray, n_splits: int = 5, seed: int = SEED):
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

    if protocol == "random":
        return list(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))
    if protocol == "grouped":
        return list(StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, g))
    raise ValueError(protocol)


# --------------------------------------------------------------------------- H2


def run_h2() -> Dict[str, object]:
    t0 = time.time()
    D = load_dataset(RATE)
    classes, fs, imp = D["classes"], D["fs"], D["imp"]
    Ftr, names = extract_features(D["xtr"], fs)
    Fva, _ = extract_features(D["xva"], fs)
    ytr, yva, gtr = D["ytr"], D["yva"], D["gtr"]
    bmask_tr, bmask_va = ytr != imp, yva != imp

    # single best axis on TRAIN via flight-grouped CV (3-class macro-F1)
    folds = _cv("grouped", ytr, gtr)
    axis_cv = {}
    for ax in CHANNELS[:6]:
        cols = feature_columns(names, [ax])
        f1s = []
        for tr, te in folds:
            m = make_rf().fit(Ftr[tr][:, cols], ytr[tr])
            f1s.append(classification_report(ytr[te], m.predict(Ftr[te][:, cols]), classes)["macro_f1"])
        axis_cv[ax] = {"cv_macro_f1_mean": float(np.mean(f1s)), "cv_macro_f1_folds": [float(v) for v in f1s]}
        print(f"  H2 axis CV {ax}: {np.mean(f1s):.3f}", flush=True)
    best_axis = max(axis_cv, key=lambda a: axis_cv[a]["cv_macro_f1_mean"])

    subsets = {
        "all6_axes": CHANNELS[:6],
        "all6_axes+magnitudes": CHANNELS,
        "accel_only": ["ax", "ay", "az"],
        "gyro_only": ["gx", "gy", "gz"],
        "magnitudes_only": ["acc_mag", "gyr_mag"],
        f"single_best_axis({best_axis})": [best_axis],
    }
    res = {}
    for sname, chans in subsets.items():
        cols = feature_columns(names, chans)
        m3 = make_rf().fit(Ftr[:, cols], ytr)
        m2 = make_rf().fit(Ftr[bmask_tr][:, cols], ytr[bmask_tr])
        res[sname] = {"channels": list(chans), "n_features": int(len(cols)),
                      "3class": short(classification_report(yva, m3.predict(Fva[:, cols]), classes)),
                      "binary": short(classification_report(yva[bmask_va], m2.predict(Fva[bmask_va][:, cols]), classes[:2]))}
        print(f"  H2 {sname}: 3c {res[sname]['3class']['macro_f1']:.3f} bin {res[sname]['binary']['macro_f1']:.3f}", flush=True)
    return {"rate_hz": RATE, "model": "RandomForest(300 trees, min_samples_leaf=2, balanced, seed 0)",
            "axis_selection": {"method": "5-fold StratifiedGroupKFold by flight on TRAIN, 3-class macro-F1",
                               "per_axis": axis_cv, "best_axis": best_axis},
            "val": res, "seconds": time.time() - t0}


# --------------------------------------------------------------------------- H5


def _pooled_binary():
    proc = Path(f"~/code/tiny-aero-data/processed/uavfd_{RATE}hz_w128").expanduser()
    dman = json.loads((proc / "dataset_manifest.json").read_text())
    imp = dman["classes"].index("impact_or_shock")
    xs, ys, gs = [], [], []
    for s in ("train", "val"):
        x, y, g = load_split(proc, s)
        k = y != imp
        xs.append(x[k])
        ys.append(y[k])
        gs.append(g[k])
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(gs), float(dman["config"]["sample_rate_hz"])


def _train_cnn(xtr, ytr, xte, seed: int = SEED, epochs: int = 15) -> np.ndarray:
    import torch
    from torch import nn

    from training.tinymotionnet import TinyMotionNet
    from training.train import augment_batch, predict, to_nchw

    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mean = xtr.reshape(-1, 6).mean(0).astype(np.float32)
    std = xtr.reshape(-1, 6).std(0).astype(np.float32)
    model = TinyMotionNet(n_classes=2, widths=[8, 16, 32])
    counts = np.bincount(ytr, minlength=2).astype(np.float64)
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(counts.sum() / (2 * counts), dtype=torch.float32),
                                label_smoothing=0.05)
    bs, lr = 256, 0.003
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * int(np.ceil(len(xtr) / bs)))
    aug = {"rotate": 0.0, "scale": 0.1, "noise": 0.02}
    for _ in range(epochs):
        model.train()
        perm = rng.permutation(len(xtr))
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            xb = to_nchw(augment_batch(xtr[idx], rng, aug), mean, std)
            opt.zero_grad()
            lossf(model(xb), torch.from_numpy(ytr[idx])).backward()
            opt.step()
            sched.step()
    return predict(model, xte, mean, std, torch.device("cpu")).argmax(1)


def run_h5(use_cnn: bool = True, out_partial: Path | None = None) -> Dict[str, object]:
    t0 = time.time()
    x, y, g, fs = _pooled_binary()
    classes = ["normal", "abnormal_vibration"]
    F, _ = extract_features(x, fs)
    res: Dict[str, object] = {"rate_hz": RATE, "n_windows": int(len(y)), "class_counts": np.bincount(y).tolist(),
                              "flights": sorted(set(g.tolist())), "protocols": {}}
    for protocol in ("random", "grouped"):
        folds = _cv(protocol, y, g)
        P = {"folds": [{"n_train": int(len(tr)), "n_test": int(len(te)),
                        "test_flights": sorted(set(g[te].tolist())) if protocol == "grouped" else "mixed",
                        "test_class_counts": np.bincount(y[te], minlength=2).tolist()} for tr, te in folds]}
        models = {"random_forest": lambda tr, te: make_rf().fit(F[tr], y[tr]).predict(F[te])}
        if use_cnn:
            models["tinymotionnet_8_16_32"] = lambda tr, te: _train_cnn(x[tr], y[tr], x[te])
        for mname, fn in models.items():
            t1 = time.time()
            oof = np.full(len(y), -1)
            f1s = []
            for k, (tr, te) in enumerate(folds):
                oof[te] = fn(tr, te)
                f1s.append(classification_report(y[te], oof[te], classes)["macro_f1"])
                print(f"  H5 {protocol} {mname} fold {k}: macroF1 {f1s[-1]:.3f} ({time.time()-t1:.0f}s)", flush=True)
            rep = classification_report(y, oof, classes)
            P[mname] = {"fold_macro_f1": [float(v) for v in f1s], "mean_macro_f1": float(np.mean(f1s)),
                        "std_macro_f1": float(np.std(f1s)), "pooled_oof": short(rep), "seconds": time.time() - t1}
            if out_partial is not None:
                out_partial.write_text(json.dumps({**res, "protocols": {**res["protocols"], protocol: P}}, indent=2))
        res["protocols"][protocol] = P
    res["gap_random_minus_grouped"] = {
        m: {"mean_macro_f1": res["protocols"]["random"][m]["mean_macro_f1"] - res["protocols"]["grouped"][m]["mean_macro_f1"],
            "pooled_oof_macro_f1": res["protocols"]["random"][m]["pooled_oof"]["macro_f1"]
            - res["protocols"]["grouped"][m]["pooled_oof"]["macro_f1"]}
        for m in res["protocols"]["random"] if m != "folds"}
    res["seconds"] = time.time() - t0
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", default=["H2", "H5"])
    ap.add_argument("--no-cnn", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "baselines")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / "hypotheses.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    out.setdefault("experiment_id", "E01_hypotheses_H2_H5")
    out["sklearn_n_jobs"] = N_JOBS
    if "H2" in a.only:
        print("H2 ...", flush=True)
        out["H2"] = run_h2()
        path.write_text(json.dumps(out, indent=2))
    if "H5" in a.only:
        print("H5 ...", flush=True)
        out["H5"] = run_h5(use_cnn=not a.no_cnn, out_partial=a.out / "hypotheses_H5_partial.json")
        path.write_text(json.dumps(out, indent=2))
    summary: List[str] = []
    if "H2" in out:
        for k, v in out["H2"]["val"].items():
            summary.append(f"H2 {k:28s} 3c macroF1 {v['3class']['macro_f1']:.3f}  bin macroF1 {v['binary']['macro_f1']:.3f}")
    if "H5" in out:
        for p, P in out["H5"]["protocols"].items():
            for m, v in P.items():
                if m != "folds":
                    summary.append(f"H5 {p:8s} {m:22s} mean {v['mean_macro_f1']:.3f} +- {v['std_macro_f1']:.3f}  pooled OOF {v['pooled_oof']['macro_f1']:.3f}")
    print("\n".join(summary))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
