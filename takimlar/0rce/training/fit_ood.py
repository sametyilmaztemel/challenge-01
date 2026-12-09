"""Fit the novelty (OOD) detector on TRAIN operating windows and evaluate it on VALIDATION only.

python -m training.fit_ood [--data-dir ~/code/tiny-aero-data/processed/uavfd_375hz_w128]

* fit: per-class means (normal, abnormal_vibration) + shared Ledoit-Wolf shrinkage covariance of the
  32-dim features of src/tiny_aero/ood.py; threshold = 99.5th percentile of TRAIN scores
  (99th / 99.9th also stored). Written to model/ood.json together with the sha256 of the ONNX model.
* train-only sanity: leave-one-flight-out false-novel rate (refit without the flight, score it).
* validation (never test): false-novel rate on val operating windows, and detection rate / AUROC on
  'unseen anomaly' families built from val normal windows with fixed seeds; the CNN prediction for each
  family shows which windows the classifier would silently accept as 'normal'.
  Output: runs/ood_validation.json + a printed table.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tiny_aero.inference import OnnxModel, softmax  # noqa: E402
from tiny_aero.ood import NoveltyDetector, features_batch, sha256_file  # noqa: E402
from tiny_aero.preprocessing import ValidatorConfig, batch_to_input, is_idle, validate_window  # noqa: E402
from training.prepare_data import inject_impact  # noqa: E402

G0 = 9.80665
DEG = np.pi / 180.0
PCTS = (99.0, 99.5, 99.9)
OPERATING = ("normal", "abnormal_vibration")


# --------------------------------------------------------------------------- fitting


def ledoit_wolf(xc: np.ndarray):
    """Ledoit-Wolf shrinkage towards mu*I for centered data xc[n,d] -> (cov, alpha)."""
    n, d = xc.shape
    s = xc.T @ xc / n
    mu = np.trace(s) / d
    target = mu * np.eye(d)
    delta = np.sum((s - target) ** 2) / d
    x2 = xc ** 2
    beta_bar = (np.sum(x2.T @ x2) / n - np.sum(s ** 2)) / (d * n)
    beta = min(beta_bar, delta)
    alpha = float(beta / delta) if delta > 0 else 1.0
    return (1 - alpha) * s + alpha * target, alpha


def fit_params(f: np.ndarray, y: np.ndarray, classes: List[str]):
    means = np.stack([f[y == classes.index(c)].mean(axis=0) for c in OPERATING])
    xc = np.concatenate([f[y == classes.index(c)] - means[i] for i, c in enumerate(OPERATING)])
    cov, alpha = ledoit_wolf(xc)
    return means, np.linalg.inv(cov), np.sqrt(np.diag(cov)), alpha


def mahal_min(f: np.ndarray, means: np.ndarray, prec: np.ndarray) -> np.ndarray:
    diff = f[:, None, :] - means[None]
    return np.sqrt(np.maximum(np.einsum("bcd,de,bce->bc", diff, prec, diff), 0)).min(axis=1)


# --------------------------------------------------------------------------- metrics


def rankdata(a: np.ndarray) -> np.ndarray:
    """Average ranks (1-based), ties averaged."""
    order = np.argsort(a, kind="mergesort")
    s = a[order]
    ranks = np.empty(len(a), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def auroc(neg: np.ndarray, pos: np.ndarray) -> float:
    """P(score_pos > score_neg) (Mann-Whitney U / (n_pos n_neg)), ties count 1/2. inf scores allowed."""
    neg = np.nan_to_num(np.asarray(neg, float), posinf=1e300)
    pos = np.nan_to_num(np.asarray(pos, float), posinf=1e300)
    r = rankdata(np.concatenate([neg, pos]))
    n0, n1 = len(neg), len(pos)
    return float((r[n0:].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))


# --------------------------------------------------------------------------- unseen families (val only)


def fam_sine(base, rng, fs, freq, amp):
    out = base.astype(np.float64).copy()
    t = np.arange(base.shape[1]) / fs
    for i in range(len(out)):
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        out[i, :, :3] += np.outer(amp * np.sin(2 * np.pi * freq * t + rng.uniform(0, 2 * np.pi)), d)
    return out.astype(np.float32)


def fam_noise_burst(base, rng):
    out = base.astype(np.float64).copy()
    n = base.shape[1]
    for i in range(len(out)):
        ln = int(rng.integers(10, 41))
        s = int(rng.integers(0, n - ln + 1))
        out[i, s : s + ln, :3] += rng.normal(0, rng.uniform(0.5, 3.0), (ln, 3))
        out[i, s : s + ln, 3:] += rng.normal(0, rng.uniform(0.05, 0.3), (ln, 3))
    return out.astype(np.float32)


def fam_gyro_bias(base, rng, lo_dps, hi_dps):
    out = base.astype(np.float64).copy()
    n = base.shape[1]
    ramp = np.linspace(0.0, 1.0, n)
    for i in range(len(out)):
        ax = 3 + int(rng.integers(0, 3))
        b = rng.uniform(lo_dps, hi_dps) * DEG * rng.choice([-1.0, 1.0])
        out[i, :, ax] += b * (0.8 + 0.2 * ramp)  # offset that keeps growing slowly inside the window
    return out.astype(np.float32)


def fam_freeze_axis(base, rng):
    out = base.copy()
    n = base.shape[1]
    for i in range(len(out)):
        ax = int(rng.integers(0, 6))
        ln = int(rng.integers(64, n + 1))
        s = int(rng.integers(0, n - ln + 1))
        out[i, s : s + ln, ax] = out[i, s, ax]
    return out


def fam_impact(base, rng, fs):
    return np.stack([inject_impact(b, rng, fs)[0] for b in base])


def fam_desk_rest(n, w, rng):
    """Same generator as training/robustness.py: gravity +z, ICM-20948-like noise."""
    acc_sigma = 230e-6 * G0 * np.sqrt(24 * 1.57)
    gyr_sigma = 0.015 * DEG * np.sqrt(51 * 1.57)
    rest = np.zeros((n, w, 6), np.float32)
    tilt = rng.normal(0, 0.05, size=(n, 3))
    g = np.stack([tilt[:, 0], tilt[:, 1], np.ones(n)], 1)
    g = g / np.linalg.norm(g, axis=1, keepdims=True) * G0
    rest[:, :, :3] = g[:, None, :] + rng.normal(0, acc_sigma, (n, w, 3))
    rest[:, :, 3:] = rng.normal(0, gyr_sigma, (n, w, 3)) + rng.normal(0, 0.005, (n, 1, 3))
    return rest


# --------------------------------------------------------------------------- main


def cnn_predict(model: OnnxModel, xs: np.ndarray) -> np.ndarray:
    m = model.manifest
    t = batch_to_input(xs, model.mean, model.std, m.accel_dc_removal)
    return np.stack([softmax(model.logits(t[i : i + 1]))[0] for i in range(len(t))])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("~/code/tiny-aero-data/processed/uavfd_375hz_w128"))
    ap.add_argument("--model-dir", type=Path, default=ROOT / "model")
    ap.add_argument("--n-family", type=int, default=500, help="windows per unseen-anomaly family")
    ap.add_argument("--seed", type=int, default=20261209)
    a = ap.parse_args()
    data_dir = a.data_dir.expanduser()
    model = OnnxModel(a.model_dir, backend="cpu")
    man = model.manifest
    classes = list(man.classes)
    fs, W = float(man.sample_rate_hz), int(man.window)
    onnx_sha = sha256_file(a.model_dir / man.onnx_file)
    assert onnx_sha == man.onnx_sha256

    tr = np.load(data_dir / "train.npz")
    keep = np.isin(tr["y"], [classes.index(c) for c in OPERATING])
    xtr, ytr, gtr = tr["x"][keep], tr["y"][keep], tr["g"][keep]
    ftr = features_batch(xtr, fs)
    means, prec, fstd, alpha = fit_params(ftr, ytr, classes)
    s_tr = mahal_min(ftr, means, prec)
    thr = {f"p{p:g}": float(np.percentile(s_tr, p)) for p in PCTS}

    # leave-one-flight-out on TRAIN (estimate of out-of-flight false-novel rate at p99.5)
    lofo = {}
    for fl in sorted(set(gtr.tolist())):
        m = gtr == fl
        mu_, pr_, _, _ = fit_params(ftr[~m], ytr[~m], classes)
        t_ = np.percentile(mahal_min(ftr[~m], mu_, pr_), 99.5)
        lofo[fl] = float(np.mean(mahal_min(ftr[m], mu_, pr_) > t_))
    lofo_all = float(np.mean(list(lofo.values())))

    det = NoveltyDetector(means, prec, thr["p99.5"], fs=fs, class_names=list(OPERATING), feature_std=fstd,
                          thresholds=thr, window=W, onnx_sha256=onnx_sha, meta={
                              "version": "ood-maha-lw-v1",
                              "model_version": man.model_version,
                              "fit_split": "train (operating windows: normal + abnormal_vibration)",
                              "n_train": {c: int((ytr == classes.index(c)).sum()) for c in OPERATING},
                              "train_flights": sorted(set(gtr.tolist())),
                              "shrinkage": "ledoit-wolf", "shrinkage_alpha": round(alpha, 6),
                              "threshold_rule": "99.5th percentile of train scores",
                              "train_score": {"median": round(float(np.median(s_tr)), 4),
                                              "max": round(float(s_tr.max()), 4)},
                              "lofo_false_novel_rate_p99_5": round(lofo_all, 4),
                          })
    out_json = a.model_dir / "ood.json"
    det.save(out_json)
    det = NoveltyDetector.load(out_json, expected_onnx_sha256=man.onnx_sha256)  # evaluate the rounded file

    # ---------------- validation
    va = np.load(data_dir / "val.npz")
    xv, yv = va["x"], va["y"]
    sv = det.score_batch(xv)
    ops = np.isin(yv, [classes.index(c) for c in OPERATING])
    s_ops = sv[ops]
    res: Dict[str, object] = {
        "model_version": man.model_version, "onnx_sha256": onnx_sha, "split": "val",
        "thresholds": det.thresholds, "threshold_used": det.threshold,
        "train_false_novel_rate": {k: float(np.mean(s_tr > v)) for k, v in thr.items()},
        "train_lofo_false_novel_rate_p99_5": {"mean_over_flights": lofo_all, "per_flight": lofo},
        "val_false_novel_rate": {},
    }
    for c in classes:
        m = yv == classes.index(c)
        res["val_false_novel_rate"][c] = {"n": int(m.sum()), **{k: float(np.mean(sv[m] > v))
                                                                for k, v in det.thresholds.items()}}
    res["val_false_novel_rate"]["note"] = ("impact_or_shock windows are a KNOWN CNN class but are not in the OOD "
                                           "fit (operating windows only); flagging them is expected")

    rng = np.random.default_rng(a.seed)
    normal_idx = np.where(yv == classes.index("normal"))[0]
    base = xv[rng.choice(normal_idx, size=min(a.n_family, len(normal_idx)), replace=False)]
    fams = {}
    for f in (30.0, 160.0):
        for amp in (0.5, 2.0):
            fams[f"sine_{f:g}Hz_{amp:g}ms2"] = fam_sine(base, np.random.default_rng([a.seed, int(f), int(amp * 10)]),
                                                         fs, f, amp)
    fams["noise_burst"] = fam_noise_burst(base, np.random.default_rng([a.seed, 2]))
    fams["gyro_bias_0.5-2dps"] = fam_gyro_bias(base, np.random.default_rng([a.seed, 3, 1]), 0.5, 2.0)
    fams["gyro_bias_2-5dps"] = fam_gyro_bias(base, np.random.default_rng([a.seed, 3, 2]), 2.0, 5.0)
    fams["freeze_one_axis"] = fam_freeze_axis(base, np.random.default_rng([a.seed, 4]))
    fams["impact_semisynthetic(ref)"] = fam_impact(base, np.random.default_rng([a.seed, 5]), fs)
    fams["desk_rest"] = fam_desk_rest(len(base), W, np.random.default_rng([a.seed, 6]))

    vcfg = ValidatorConfig(sample_rate_hz=fs)
    t = np.arange(W) / fs
    thr_unknown = float(man.unknown_threshold)
    p_base = cnn_predict(model, base)
    res["base_clean_val_normal"] = {"n": len(base), "ood_detect": float(np.mean(det.score_batch(base) > det.threshold)),
                                    "cnn_pred": {c: float(np.mean(p_base.argmax(1) == k)) for k, c in enumerate(classes)}}
    res["families"] = {}
    for name, xf in fams.items():
        s = det.score_batch(xf)
        flag = s > det.threshold
        p = cnn_predict(model, xf)
        pred, conf = p.argmax(1), p.max(1)
        silent_normal = (pred == classes.index("normal")) & (conf >= thr_unknown)
        val_bad = np.array([not validate_window(t, w, vcfg).ok for w in xf])
        idle = np.array([is_idle(w, man.idle_gate) for w in xf])
        res["families"][name] = {
            "n": int(len(xf)),
            "ood_detection_rate": float(flag.mean()),
            "ood_detection_rate_p99_9": float(np.mean(s > det.thresholds["p99.9"])),
            "auroc_vs_val_operating": auroc(s_ops, s),
            "cnn_pred": {c: float(np.mean(pred == k)) for k, c in enumerate(classes)},
            "cnn_unknown_rate": float(np.mean(conf < thr_unknown)),
            "cnn_silent_normal": float(silent_normal.mean()),
            "ood_flags_among_cnn_silent_normal": float(flag[silent_normal].mean()) if silent_normal.any() else None,
            "validator_invalid_rate": float(val_bad.mean()),
            "idle_gate_rate": float(idle.mean()),
        }

    out = ROOT / "runs" / "ood_validation.json"
    out.write_text(json.dumps(res, indent=2) + "\n")

    print(f"ood.json: {out_json.stat().st_size} bytes; LW alpha={alpha:.4f}; thresholds="
          + ", ".join(f"{k}={v:.3f}" for k, v in det.thresholds.items()))
    print("train false-novel:", {k: round(v, 4) for k, v in res["train_false_novel_rate"].items()},
          f"| train LOFO @p99.5: {lofo_all:.4f}")
    for c, r in res["val_false_novel_rate"].items():
        if isinstance(r, dict):
            print(f"val {c:20s} n={r['n']:5d} false-novel p99={r['p99']:.4f} p99.5={r['p99.5']:.4f} "
                  f"p99.9={r['p99.9']:.4f}")
    hdr = (f"{'family':28s} {'n':>4s} {'det@99.5':>8s} {'det@99.9':>8s} {'AUROC':>6s} {'cnn_norm':>8s} "
           f"{'cnn_vib':>7s} {'cnn_imp':>7s} {'cnn_unk':>7s} {'silentN':>7s} {'ood|sN':>6s} {'valid.':>6s} "
           f"{'idle':>5s}")
    print(hdr)
    for name, r in res["families"].items():
        cp = r["cnn_pred"]
        sn = r["ood_flags_among_cnn_silent_normal"]
        print(f"{name:28s} {r['n']:4d} {r['ood_detection_rate']:8.3f} {r['ood_detection_rate_p99_9']:8.3f} "
              f"{r['auroc_vs_val_operating']:6.3f} {cp['normal']:8.3f} {cp['abnormal_vibration']:7.3f} "
              f"{cp['impact_or_shock']:7.3f} {r['cnn_unknown_rate']:7.3f} {r['cnn_silent_normal']:7.3f} "
              f"{'-' if sn is None else f'{sn:.3f}':>6s} {r['validator_invalid_rate']:6.3f} {r['idle_gate_rate']:5.3f}")
    print("base clean val normal:", res["base_clean_val_normal"])
    print("wrote", out)


if __name__ == "__main__":
    main()
