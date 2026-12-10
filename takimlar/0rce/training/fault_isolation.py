"""Fault isolation research: which motor has the chipped blade? (ADR-0011, pre-registered, research only)

python -m training.fault_isolation [--out runs/fault_isolation] [--epochs 30] [--seeds 1 2 3]

Protocol (docs/adr/0011-fault-isolation-research.md):

* Data: real abnormal-vibration windows (y == 1) of FAULT_M{1,2,3,5,6}_{5,10} from train.npz and val.npz
  (M3 flights live in val.npz). Semi-synthetic impact windows (y == 2) and NO_FAULT windows are excluded.
  The official test flights (NO_FAULT5/6, FAULT_M4_5/10) are never loaded; test.npz is never opened and
  every loaded flight list is checked against FORBIDDEN_FLIGHTS (raises ForbiddenFlightError).
* Classes: motors M1, M2, M3, M5, M6 (chance = 0.2).
* Cross-severity folds: A = train on *_5 flights, evaluate on *_10 flights; B = the reverse.
* Selection inside each fold uses only the fold's training flights: per flight, the last 20 % of window start
  times (t0 from {split}_meta.json) is the inner validation block, the first 80 % the inner training block.
  Inner-training windows that overlap the validation block in time are purged (50 % window overlap).
* Models: (a) TinyMotionNet trained from scratch, direction preserving (no accel DC removal, no rotation
  augmentation; amplitude scale + small noise augmentation only), normalization from the fitted windows only,
  width and epoch chosen on the inner block, 3 seeds; the selected checkpoint (trained on the inner 80 % block)
  is evaluated once on the evaluation flights. (b) classical: per-axis band energies (tiny_aero.ood) +
  95-140 Hz cross-axis features + standardized logistic regression; C chosen on the inner block, then refit on
  all windows of the fold's training flights.
* Physics sanity check: principal direction of the 95-140 Hz accel x/y vibration per motor (training flights).

Outputs runs/fault_isolation/results.json. Nothing here is used by the product (src/ is untouched).
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from tiny_aero.contracts import CHANNELS  # noqa: E402
from tiny_aero.metrics import classification_report  # noqa: E402
from tiny_aero.ood import features_batch  # noqa: E402

DEFAULT_PROC = Path("~/code/tiny-aero-data/processed/uavfd_375hz_w128").expanduser()
DEFAULT_RAW = Path("~/code/tiny-aero-data/raw/uavfd").expanduser()
FORBIDDEN_FLIGHTS = frozenset({"NO_FAULT5", "NO_FAULT6", "FAULT_M4_5", "FAULT_M4_10"})
SPLITS_USED = ("train", "val")  # test.npz is never opened
MOTORS: Tuple[str, ...] = ("M1", "M2", "M3", "M5", "M6")
SEVERITIES = (5, 10)
VIB_LABEL = 1  # abnormal_vibration in the processed splits
FLIGHT_RE = re.compile(r"^FAULT_M([1-6])_(5|10)$")
CROSS_BAND_HZ = (95.0, 140.0)
CROSS_PAIRS: Tuple[Tuple[str, str], ...] = (("ax", "ay"), ("ax", "gz"), ("ay", "gz"), ("gx", "gy"),
                                            ("az", "gx"), ("az", "gy"))
INNER_VAL_FRACTION = 0.2
LR_C_GRID = (0.01, 0.1, 1.0, 10.0)
CNN_WIDTHS = ((8, 16, 32), (16, 32, 64))
# ArduPilot AP_MotorsMatrix hexa "X" motor angles (deg from forward, positive towards the right/clockwise seen
# from above). Used only as a hypothesis for the physics sanity check; the mapping of UAV-FD motor labels to
# ArduPilot motor numbers is not documented in the dataset and is NOT verified here.
ARDUPILOT_HEXA_X_DEG = {"M1": 90.0, "M2": -90.0, "M3": -30.0, "M4": 150.0, "M5": 30.0, "M6": -150.0}


class ForbiddenFlightError(RuntimeError):
    """A flight reserved for the official test split reached the fault-isolation experiment."""


# --------------------------------------------------------------------------- labels, guards, folds


def check_flights_allowed(flights: Iterable[str]) -> None:
    """Raise ForbiddenFlightError if any flight id belongs to the official test split."""
    bad = sorted(set(str(f) for f in flights) & FORBIDDEN_FLIGHTS)
    if bad:
        raise ForbiddenFlightError(f"ADR-0011 forbids these flights: {bad}")


def parse_fault_flight(flight: str) -> Tuple[str, int]:
    """'FAULT_M3_10' -> ('M3', 10). Raises for test flights, NO_FAULT and malformed ids."""
    check_flights_allowed([flight])
    m = FLIGHT_RE.match(str(flight))
    if not m:
        raise ValueError(f"not a fault flight id: {flight!r}")
    motor, sev = f"M{m.group(1)}", int(m.group(2))
    if motor not in MOTORS:
        raise ValueError(f"motor {motor} is not a fault-isolation class")
    return motor, sev


def motor_label(flight: str) -> int:
    return MOTORS.index(parse_fault_flight(flight)[0])


def motor_labels(flights: Sequence[str]) -> np.ndarray:
    return np.asarray([motor_label(f) for f in flights], dtype=np.int64)


def make_folds(flights: Iterable[str]) -> Dict[str, Dict[str, List[str]]]:
    """Fold A: train *_5 / eval *_10; fold B: train *_10 / eval *_5. Each fold must cover all 5 motors."""
    fl = sorted(set(flights))
    check_flights_allowed(fl)
    by_sev = {s: sorted(f for f in fl if parse_fault_flight(f)[1] == s) for s in SEVERITIES}
    folds = {"A": {"train": by_sev[5], "eval": by_sev[10]}, "B": {"train": by_sev[10], "eval": by_sev[5]}}
    for name, f in folds.items():
        for part in ("train", "eval"):
            motors = sorted(parse_fault_flight(x)[0] for x in f[part])
            if motors != sorted(MOTORS):
                raise ValueError(f"fold {name} {part} must hold exactly one flight per motor, got {f[part]}")
        if set(f["train"]) & set(f["eval"]):
            raise ValueError(f"fold {name}: train/eval flight overlap")
    return folds


def inner_split(flights: np.ndarray, t0: np.ndarray, window_s: float,
                val_fraction: float = INNER_VAL_FRACTION) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Per flight: last `val_fraction` of distinct window start times -> inner validation.

    Inner-training windows whose span [t0, t0 + window_s) reaches into the validation block are purged.
    Returns boolean masks (inner_train, inner_val) and the per-flight cut time.
    """
    flights = np.asarray(flights)
    t0 = np.asarray(t0, dtype=np.float64)
    tr = np.zeros(len(t0), bool)
    va = np.zeros(len(t0), bool)
    cuts = {}
    for f in np.unique(flights):
        m = flights == f
        u = np.unique(t0[m])
        n_val = max(1, int(math.ceil(val_fraction * len(u))))
        if n_val >= len(u):
            raise ValueError(f"flight {f}: too few windows for an inner split")
        cut = float(u[len(u) - n_val])
        cuts[str(f)] = cut
        va |= m & (t0 >= cut)
        tr |= m & (t0 + window_s <= cut + 1e-9)
    return tr, va, cuts


# --------------------------------------------------------------------------- data


def select_fault_windows(x: np.ndarray, y: np.ndarray, g: np.ndarray, meta: Sequence[dict]) -> Dict[str, np.ndarray]:
    """Keep real abnormal-vibration windows of motor-fault flights (classes MOTORS)."""
    g = np.asarray(g).astype(str)
    check_flights_allowed(g)  # the loaded split itself must not contain test flights
    if len(meta) != len(g):
        raise ValueError("meta / npz length mismatch")
    if any(str(m.get("flight", gi)) != gi for m, gi in zip(meta, g)):
        raise ValueError("meta flight ids do not match npz g")
    keep = np.zeros(len(g), bool)
    for i, f in enumerate(g):
        mm = FLIGHT_RE.match(f)
        keep[i] = bool(mm) and f"M{mm.group(1)}" in MOTORS and int(y[i]) == VIB_LABEL
    idx = np.flatnonzero(keep)
    return {
        "x": np.asarray(x)[idx].astype(np.float32),
        "label": motor_labels(g[idx]),
        "flight": g[idx],
        "t0": np.asarray([float(meta[i]["t0"]) for i in idx]),
        "imu": np.asarray([int(meta[i].get("imu", 0)) for i in idx]),
    }


def load_windows(proc: Path = DEFAULT_PROC) -> Dict[str, np.ndarray]:
    parts = []
    for split in SPLITS_USED:
        assert split != "test", "ADR-0011: test split is never loaded"
        d = np.load(proc / f"{split}.npz", allow_pickle=False)
        meta = json.loads((proc / f"{split}_meta.json").read_text())
        parts.append(select_fault_windows(d["x"], d["y"], d["g"], meta))
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    check_flights_allowed(out["flight"])
    return out


# --------------------------------------------------------------------------- classical features


def band_spectra(xs: np.ndarray, fs: float, band: Tuple[float, float]) -> np.ndarray:
    """Hann-windowed rfft of DC-removed windows restricted to `band` -> complex [B, F_band, 6]."""
    xs = np.asarray(xs, dtype=np.float64)
    x = xs - xs.mean(axis=1, keepdims=True)
    n = x.shape[1]
    spec = np.fft.rfft(x * np.hanning(n)[None, :, None], axis=1)
    f = np.fft.rfftfreq(n, 1.0 / fs)
    m = (f >= band[0]) & (f < band[1])
    return spec[:, m, :]


def principal_angle(spec: np.ndarray, i: int, j: int) -> Tuple[np.ndarray, np.ndarray]:
    """Axial principal direction (deg, in (-90, 90]) of the band-limited (ch_i, ch_j) vector and anisotropy.

    Uses the band-limited covariance (Parseval): Cii = sum|Xi|^2, Cij = sum Re(Xi conj Xj).
    Angle is atan2(j-axis, i-axis); for (ax, ay) in FRD that is degrees from forward towards the right.
    """
    sii = (np.abs(spec[:, :, i]) ** 2).sum(1)
    sjj = (np.abs(spec[:, :, j]) ** 2).sum(1)
    sij = np.real(spec[:, :, i] * np.conj(spec[:, :, j])).sum(1)
    two_theta = np.arctan2(2.0 * sij, sii - sjj)
    lam_diff = np.sqrt((sii - sjj) ** 2 + 4.0 * sij ** 2)
    aniso = lam_diff / np.maximum(sii + sjj, 1e-30)
    return np.degrees(0.5 * two_theta), aniso


def cross_feature_names(band: Tuple[float, float] = CROSS_BAND_HZ) -> List[str]:
    tag = f"{band[0]:g}-{band[1]:g}Hz"
    names = []
    for a, b in CROSS_PAIRS:
        names += [f"coh_{a}_{b}_{tag}", f"cosphase_{a}_{b}_{tag}", f"sinphase_{a}_{b}_{tag}"]
    for a, b in (("ax", "ay"), ("gx", "gy")):
        names += [f"cos2dir_{a}{b}_{tag}", f"sin2dir_{a}{b}_{tag}", f"aniso_{a}{b}_{tag}"]
    return names


def cross_features(xs: np.ndarray, fs: float = 375.0, band: Tuple[float, float] = CROSS_BAND_HZ) -> np.ndarray:
    """Normalized cross-spectral magnitude / phase for CROSS_PAIRS + principal direction of accel/gyro x-y."""
    spec = band_spectra(xs, fs, band)
    ch = {c: k for k, c in enumerate(CHANNELS)}
    cols = []
    for a, b in CROSS_PAIRS:
        xa, xb = spec[:, :, ch[a]], spec[:, :, ch[b]]
        s_ab = (xa * np.conj(xb)).sum(1)
        s_aa = (np.abs(xa) ** 2).sum(1)
        s_bb = (np.abs(xb) ** 2).sum(1)
        coh = np.abs(s_ab) / np.sqrt(s_aa * s_bb + 1e-30)
        ph = np.angle(s_ab)
        cols += [coh, np.cos(ph), np.sin(ph)]
    for a, b in (("ax", "ay"), ("gx", "gy")):
        ang, aniso = principal_angle(spec, ch[a], ch[b])
        cols += [np.cos(np.radians(2 * ang)), np.sin(np.radians(2 * ang)), aniso]
    return np.stack(cols, axis=1)


def classical_features(xs: np.ndarray, fs: float = 375.0, bands: Sequence[Tuple[float, float]] = (CROSS_BAND_HZ,)
                       ) -> np.ndarray:
    return np.concatenate([features_batch(xs, fs)] + [cross_features(xs, fs, b) for b in bands], axis=1)


# --------------------------------------------------------------------------- metrics helpers


def report(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, object]:
    r = classification_report(y_true, y_pred, list(MOTORS))
    return {"n": r["n"], "macro_f1": r["macro_f1"], "accuracy": r["accuracy"],
            "balanced_accuracy": r["balanced_accuracy"],
            "per_class_f1": {k: v["f1"] for k, v in r["per_class"].items()},
            "confusion_matrix": r["confusion_matrix"], "confusion_rows": "true " + ",".join(MOTORS),
            "confusion_cols": "pred " + ",".join(MOTORS)}


def flight_vote(y_true: np.ndarray, y_pred: np.ndarray, flights: np.ndarray) -> Dict[str, object]:
    """Exploratory (not pre-registered): majority vote of window predictions per evaluation flight."""
    out = {}
    for f in np.unique(flights):
        m = flights == f
        votes = np.bincount(y_pred[m], minlength=len(MOTORS))
        out[str(f)] = {"true": MOTORS[int(y_true[m][0])], "vote": MOTORS[int(votes.argmax())],
                       "vote_share": float(votes.max() / m.sum())}
    return {"flights": out, "n_correct": int(sum(v["true"] == v["vote"] for v in out.values())),
            "n_flights": len(out)}


def eval_block(y: np.ndarray, pred: np.ndarray, flights: np.ndarray, imu: np.ndarray) -> Dict[str, object]:
    r = report(y, pred)
    m0 = imu == 0
    r["imu0_only"] = {"n": int(m0.sum()), "macro_f1": report(y[m0], pred[m0])["macro_f1"]}
    r["flight_vote_exploratory"] = flight_vote(y, pred, flights)
    return r


# --------------------------------------------------------------------------- physics sanity check


def axial_mean_deg(angles_deg: np.ndarray, weights: np.ndarray = None) -> Tuple[float, float]:
    """Circular mean of axial angles (mod 180) and resultant length R in [0, 1]."""
    a = np.radians(2.0 * np.asarray(angles_deg, dtype=np.float64))
    w = np.ones_like(a) if weights is None else np.asarray(weights, dtype=np.float64)
    c, s = (w * np.cos(a)).sum() / w.sum(), (w * np.sin(a)).sum() / w.sum()
    return float(np.degrees(0.5 * math.atan2(s, c))), float(math.hypot(c, s))


def axial_diff_deg(a: float, b: float) -> float:
    d = abs((a - b) % 180.0)
    return float(min(d, 180.0 - d))


def physics_check(x: np.ndarray, label: np.ndarray, fs: float) -> Dict[str, object]:
    spec = band_spectra(x, fs, CROSS_BAND_HZ)
    ang, aniso = principal_angle(spec, CHANNELS.index("ax"), CHANNELS.index("ay"))
    per_motor = {}
    for k, mname in enumerate(MOTORS):
        m = label == k
        mean, r = axial_mean_deg(ang[m])
        sii = (np.abs(spec[m, :, 0]) ** 2).sum()
        sjj = (np.abs(spec[m, :, 1]) ** 2).sum()
        sij = np.real(spec[m, :, 0] * np.conj(spec[m, :, 1])).sum()
        pooled = float(np.degrees(0.5 * math.atan2(2 * sij, sii - sjj)))
        per_motor[mname] = {"n_windows": int(m.sum()), "mean_axial_angle_deg": round(mean, 1),
                            "resultant_length": round(r, 3), "pooled_cov_angle_deg": round(pooled, 1),
                            "median_anisotropy": round(float(np.median(aniso[m])), 3)}
    obs = {k: v["mean_axial_angle_deg"] for k, v in per_motor.items()}
    pair = {f"{a}-{b}": round(axial_diff_deg(obs[a], obs[b]), 1)
            for i, a in enumerate(MOTORS) for b in MOTORS[i + 1:]}
    pred = {k: ARDUPILOT_HEXA_X_DEG[k] for k in MOTORS}
    # best global rotation offset (sensor yaw / sign conventions) between observed and hypothesized axes
    offsets = np.arange(0.0, 180.0, 0.5)
    err = [np.mean([axial_diff_deg(obs[k], pred[k] + o) for k in MOTORS]) for o in offsets]
    best = int(np.argmin(err))
    return {
        "band_hz": list(CROSS_BAND_HZ),
        "angle_convention": "axial (mod 180), atan2(ay, ax) in body FRD: 0 = forward, +90 = right",
        "per_motor": per_motor,
        "pairwise_axial_separation_deg": pair,
        "hypothesis_ardupilot_hexa_x_deg": pred,
        "hypothesis_note": ("hexa-X arms are 60 deg apart; mod 180 opposite arms share an axis: M1/M2 (90), "
                            "M5/M6 (30), M3 (150). A purely linear vibration direction therefore cannot separate "
                            "opposite motors. UAV-FD motor label -> ArduPilot motor number mapping is unverified."),
        "hypothesis_mean_abs_axial_error_deg_at_offset0": round(float(err[0]), 1),
        "hypothesis_best_offset_deg": float(offsets[best]),
        "hypothesis_mean_abs_axial_error_deg_at_best_offset": round(float(err[best]), 1),
        "random_reference_mean_abs_axial_error_deg": 45.0,
    }


def frame_params(raw: Path, flights: Sequence[str]) -> Dict[str, object]:
    """FRAME_CLASS / FRAME_TYPE / AHRS_ORIENTATION from the PARM table of the used flights (if readable)."""
    check_flights_allowed(flights)
    out = {}
    try:
        import scipy.io as sio
    except ImportError:
        return {"error": "scipy not available"}
    for f in flights:
        p = raw / f"{f}.mat"
        if not p.exists():
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = sio.loadmat(p, squeeze_me=True, variable_names=["PARM"])
        d = {str(a): b for a, b in m.get("PARM", [])}
        out[f] = {k: (float(d[k]) if k in d and d[k] is not None else None)
                  for k in ("FRAME_CLASS", "FRAME_TYPE", "AHRS_ORIENTATION")}
    return out


# --------------------------------------------------------------------------- models


def fit_lr(xtr: np.ndarray, ytr: np.ndarray, c: float, seed: int = 0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    clf = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000, class_weight="balanced",
                                                             random_state=seed))
    return clf.fit(xtr, ytr)


def run_lr(feat: np.ndarray, data: Dict[str, np.ndarray], fold: Dict[str, List[str]], inner: Tuple[np.ndarray, ...]
           ) -> Dict[str, object]:
    y, fl = data["label"], data["flight"]
    trm, ivt, ivv = np.isin(fl, fold["train"]), inner[0], inner[1]
    evm = np.isin(fl, fold["eval"])
    sel = {}
    for c in LR_C_GRID:
        clf = fit_lr(feat[ivt], y[ivt], c)
        sel[str(c)] = report(y[ivv], clf.predict(feat[ivv]))["macro_f1"]
    best_c = max(LR_C_GRID, key=lambda c: (sel[str(c)], -c))  # ties -> stronger regularization
    clf = fit_lr(feat[trm], y[trm], best_c)
    pred = clf.predict(feat[evm])
    return {"inner_val_macro_f1_by_C": sel, "selected_C": best_c, "refit_on": "all windows of training flights",
            "eval": eval_block(y[evm], pred, fl[evm], data["imu"][evm])}


def train_cnn(xtr: np.ndarray, ytr: np.ndarray, xva: np.ndarray, yva: np.ndarray, widths: Sequence[int], seed: int,
              epochs: int, threads: int = 4) -> Dict[str, object]:
    import torch
    from torch import nn

    from training.tinymotionnet import TinyMotionNet

    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(seed)
    mean = xtr.reshape(-1, 6).mean(0).astype(np.float32)  # no accel DC removal (direction preserving)
    std = np.maximum(xtr.reshape(-1, 6).std(0), 1e-3).astype(np.float32)

    def to_t(x):
        xn = (x - mean) / std
        return torch.from_numpy(np.ascontiguousarray(np.transpose(xn, (0, 2, 1))[:, :, None, :]).astype(np.float32))

    model = TinyMotionNet(n_classes=len(MOTORS), widths=tuple(widths), kernels=(7, 5, 3), dropout=0.1, pool=True)
    counts = np.bincount(ytr, minlength=len(MOTORS)).astype(np.float64)
    wts = torch.tensor(counts.sum() / (len(MOTORS) * np.maximum(counts, 1)), dtype=torch.float32)
    lossf = nn.CrossEntropyLoss(weight=wts, label_smoothing=0.05)
    bs, lr = 256, 3e-3
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * int(np.ceil(len(xtr) / bs)))
    noise = np.array([0.02, 0.02, 0.02, 0.002, 0.002, 0.002], np.float32)
    xva_t = to_t(xva)
    best, best_ep, best_state, hist = -1.0, -1, None, []
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(xtr))
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            xb = xtr[idx] * rng.uniform(0.9, 1.1, size=(len(idx), 1, 1)).astype(np.float32)
            xb = xb + rng.normal(0, 1, size=xb.shape).astype(np.float32) * noise
            opt.zero_grad()
            loss = lossf(model(to_t(xb)), torch.from_numpy(ytr[idx]))
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            pv = model(xva_t).argmax(1).numpy()
        f1 = report(yva, pv)["macro_f1"]
        hist.append(round(f1, 4))
        if f1 > best:
            best, best_ep = f1, ep
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()

    def predict(x):
        with torch.no_grad():
            return np.concatenate([model(to_t(x[i:i + 2048])).argmax(1).numpy() for i in range(0, len(x), 2048)])

    return {"best_inner_val_macro_f1": best, "best_epoch": best_ep, "inner_val_history": hist, "predict": predict,
            "params": int(sum(p.numel() for p in model.parameters()))}


def run_cnn(data: Dict[str, np.ndarray], fold: Dict[str, List[str]], inner: Tuple[np.ndarray, ...],
            seeds: Sequence[int], epochs: int, threads: int) -> Dict[str, object]:
    x, y, fl = data["x"], data["label"], data["flight"]
    ivt, ivv = inner[0], inner[1]
    evm = np.isin(fl, fold["eval"])
    runs = {}
    for w in CNN_WIDTHS:
        runs[w] = [train_cnn(x[ivt], y[ivt], x[ivv], y[ivv], w, s, epochs, threads) for s in seeds]
    sel_score = {str(list(w)): float(np.mean([r["best_inner_val_macro_f1"] for r in rs])) for w, rs in runs.items()}
    best_w = max(CNN_WIDTHS, key=lambda w: (sel_score[str(list(w))], -w[0]))  # ties -> narrower
    per_seed = []
    for s, r in zip(seeds, runs[best_w]):
        pred = r["predict"](x[evm])
        per_seed.append({"seed": s, "best_epoch": r["best_epoch"], "inner_val_macro_f1": r["best_inner_val_macro_f1"],
                         "inner_val_history": r["inner_val_history"],
                         "eval": eval_block(y[evm], pred, fl[evm], data["imu"][evm])})
    f1s = [p["eval"]["macro_f1"] for p in per_seed]
    accs = [p["eval"]["accuracy"] for p in per_seed]
    return {"selection_mean_inner_val_macro_f1_by_width": sel_score, "selected_widths": list(best_w),
            "params": runs[best_w][0]["params"],
            "evaluated_model": "selected-epoch checkpoint trained on the inner 80 % block (no refit)",
            "per_seed": per_seed, "eval_macro_f1_mean": float(np.mean(f1s)), "eval_macro_f1_std": float(np.std(f1s)),
            "eval_accuracy_mean": float(np.mean(accs))}


# --------------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", type=Path, default=DEFAULT_PROC)
    ap.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "fault_isolation")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    t_start = time.time()
    dman = json.loads((a.proc / "dataset_manifest.json").read_text())
    fs = float(dman["config"]["sample_rate_hz"])
    window_s = int(dman["config"]["window"]) / fs
    data = load_windows(a.proc)
    flights = sorted(set(data["flight"].tolist()))
    check_flights_allowed(flights)
    folds = make_folds(flights)
    print(f"windows={len(data['x'])} flights={flights}", flush=True)

    feat = classical_features(data["x"], fs)
    feat_x = classical_features(data["x"], fs, bands=(CROSS_BAND_HZ, (50.0, 95.0)))
    results: Dict[str, object] = {
        "adr": "docs/adr/0011-fault-isolation-research.md",
        "classes": list(MOTORS), "chance_macro_f1_reference": 0.2,
        "forbidden_flights_never_loaded": sorted(FORBIDDEN_FLIGHTS), "splits_loaded": list(SPLITS_USED),
        "data": {"n_windows": int(len(data["x"])),
                 "per_flight": {f: int((data["flight"] == f).sum()) for f in flights},
                 "imus": sorted(set(data["imu"].tolist())), "window_s": window_s, "fs_hz": fs,
                 "time_source": "t0 from {split}_meta.json"},
        "classical_feature_names": None, "folds": {},
    }
    from tiny_aero.ood import feature_names

    results["classical_feature_names"] = feature_names() + cross_feature_names()
    for name, fold in folds.items():
        trm = np.isin(data["flight"], fold["train"])
        ivt_l, ivv_l, cuts = inner_split(data["flight"][trm], data["t0"][trm], window_s)
        ivt = np.zeros(len(trm), bool)
        ivv = np.zeros(len(trm), bool)
        ivt[np.flatnonzero(trm)[ivt_l]] = True
        ivv[np.flatnonzero(trm)[ivv_l]] = True
        n_purged = int(trm.sum() - ivt.sum() - ivv.sum())
        t_fold = time.time()
        lr = run_lr(feat, data, fold, (ivt, ivv))
        lr_x = run_lr(feat_x, data, fold, (ivt, ivv))
        print(f"fold {name} LR eval macro F1 {lr['eval']['macro_f1']:.3f} (C={lr['selected_C']})", flush=True)
        cnn = run_cnn(data, fold, (ivt, ivv), a.seeds, a.epochs, a.threads)
        print(f"fold {name} CNN eval macro F1 {cnn['eval_macro_f1_mean']:.3f} +- {cnn['eval_macro_f1_std']:.3f} "
              f"(widths {cnn['selected_widths']}) [{time.time()-t_fold:.0f}s]", flush=True)
        results["folds"][name] = {
            "train_flights": fold["train"], "eval_flights": fold["eval"],
            "inner_split": {"inner_train": int(ivt.sum()), "inner_val": int(ivv.sum()), "purged_overlap": n_purged,
                            "cut_t0_s": cuts},
            "n_eval": int(np.isin(data["flight"], fold["eval"]).sum()),
            "logreg": lr, "cnn": cnn,
            "exploratory_logreg_plus_50_95Hz_cross": {"selected_C": lr_x["selected_C"],
                                                      "eval_macro_f1": lr_x["eval"]["macro_f1"],
                                                      "eval_accuracy": lr_x["eval"]["accuracy"]},
            "physics_check_training_flights": physics_check(data["x"][trm], data["label"][trm], fs),
        }
    fa, fb = results["folds"]["A"], results["folds"]["B"]
    avg = {
        "logreg_macro_f1": (fa["logreg"]["eval"]["macro_f1"] + fb["logreg"]["eval"]["macro_f1"]) / 2,
        "logreg_accuracy": (fa["logreg"]["eval"]["accuracy"] + fb["logreg"]["eval"]["accuracy"]) / 2,
        "cnn_macro_f1_mean_over_seeds": (fa["cnn"]["eval_macro_f1_mean"] + fb["cnn"]["eval_macro_f1_mean"]) / 2,
        "cnn_accuracy_mean_over_seeds": (fa["cnn"]["eval_accuracy_mean"] + fb["cnn"]["eval_accuracy_mean"]) / 2,
        "exploratory_logreg_plus_50_95Hz_macro_f1": (fa["exploratory_logreg_plus_50_95Hz_cross"]["eval_macro_f1"]
                                                     + fb["exploratory_logreg_plus_50_95Hz_cross"]["eval_macro_f1"]) / 2,
    }
    results["average_over_folds"] = avg
    results["physics_check_all_used_flights"] = physics_check(data["x"], data["label"], fs)
    results["frame_params_from_logs"] = frame_params(a.raw, flights)
    best_pre = max(avg["logreg_macro_f1"], avg["cnn_macro_f1_mean_over_seeds"])
    results["adr_rule"] = {
        "threshold_macro_f1": 0.6,
        "pre_registered_models": {"cnn": avg["cnn_macro_f1_mean_over_seeds"], "logreg": avg["logreg_macro_f1"]},
        "verdict": ("promising research finding (README only, not added to product)" if best_pre >= 0.6
                    else "below threshold: report as limitation"),
        "note": "verdict uses the better of the two pre-registered models (fold-averaged); exploratory rows excluded",
    }
    results["env"] = {"python": platform.python_version(), "numpy": np.__version__,
                      "seconds": round(time.time() - t_start, 1), "seeds": a.seeds, "epochs": a.epochs}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps({"average_over_folds": avg, "adr_rule": results["adr_rule"]["verdict"]}, indent=2))


if __name__ == "__main__":
    main()
