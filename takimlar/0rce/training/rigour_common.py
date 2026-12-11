"""Shared helpers for the ADR-0020 study (in-domain statistical rigour; never touches the test flights).

Exact intervals (Poisson / Wilson / Clopper-Pearson), fast macro F1 with the same label-set semantics as
tiny_aero.metrics.classification_report, flight-block bootstrap, LOMO fold definitions, provenance.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "benchmarks" / "dogrulama_2026-12-12"
DATA_375 = Path("~/code/tiny-aero-data/processed/uavfd_375hz_w128").expanduser()
LOMO_DATA = Path("~/code/tiny-aero-data/lomo_375hz").expanduser()
LOMO_RUNS = Path("~/code/tiny-aero-data/lomo_runs").expanduser()
TEST_FLIGHTS = ("NO_FAULT5", "NO_FAULT6", "FAULT_M4_5", "FAULT_M4_10")
SEEDS = (1, 2, 3)
BOOT_N = 2000
BOOT_SEED = 20261212
BLOCK_S = 5.0

# ADR-0020 (a): held-out motor -> paired healthy flight (fixed before any run)
FOLDS: Dict[str, str] = {"M1": "NO_FAULT1", "M2": "NO_FAULT2", "M3": "NO_FAULT4", "M5": "NO_FAULT3",
                         "M6": "NO_FAULT1"}


def fold_heldout(fold: str) -> List[str]:
    return [FOLDS[fold], f"FAULT_{fold}_5", f"FAULT_{fold}_10"]


def assert_no_test(flights: Iterable[str]) -> None:
    bad = sorted(set(map(str, flights)) & set(TEST_FLIGHTS))
    if bad:
        raise RuntimeError(f"ADR-0020: test flights must never be loaded, got {bad}")


def git_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", ".", ":(exclude)benchmarks"], cwd=ROOT, capture_output=True,
                               text=True).stdout.strip()
        return sha + ("+dirty" if dirty else "")  # result files under benchmarks/ do not count as dirty
    except OSError:
        return "unknown"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_json(name: str, obj) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / name
    p.write_text(json.dumps(_clean(obj), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return p


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


# --------------------------------------------------------------------------- exact intervals


def poisson_exact_ci(k: int, conf: float = 0.95) -> Tuple[float, float]:
    """Garwood exact CI for a Poisson count k."""
    from scipy.stats import chi2

    a = 1.0 - conf
    lo = 0.0 if k == 0 else 0.5 * chi2.ppf(a / 2, 2 * k)
    hi = 0.5 * chi2.ppf(1 - a / 2, 2 * (k + 1))
    return float(lo), float(hi)


def wilson_ci(k: int, n: int, conf: float = 0.95) -> Tuple[float, float]:
    from scipy.stats import norm

    if n == 0:
        return float("nan"), float("nan")
    z = norm.ppf(1 - (1 - conf) / 2)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(max(0.0, c - h)), float(min(1.0, c + h))


def clopper_pearson_ci(k: int, n: int, conf: float = 0.95) -> Tuple[float, float]:
    from scipy.stats import beta

    a = 1 - conf
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


def prop(k: int, n: int) -> Dict[str, object]:
    lo, hi = wilson_ci(k, n)
    return {"k": int(k), "n": int(n), "p": round(k / n, 4) if n else None, "wilson95": [round(lo, 4), round(hi, 4)]}


# --------------------------------------------------------------------------- F1


def confusion(y: np.ndarray, p: np.ndarray, n: int = 3) -> np.ndarray:
    return np.bincount(np.asarray(y) * n + np.asarray(p), minlength=n * n).reshape(n, n)


def macro_f1_cm(cm: np.ndarray) -> float:
    """Same semantics as tiny_aero.metrics.classification_report: classes present in y_true OR y_pred."""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    sup = cm.sum(1)
    pred = cm.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(pred > 0, tp / np.maximum(pred, 1e-300), 0.0)
        rec = np.where(sup > 0, tp / np.maximum(sup, 1e-300), 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-300), 0.0)
    present = (sup > 0) | (pred > 0)
    return float(f1[present].mean()) if present.any() else 0.0


def macro_f1(y: np.ndarray, p: np.ndarray, n: int = 3) -> float:
    return macro_f1_cm(confusion(y, p, n))


def block_ids(flights: Sequence[str], t0: Sequence[float], block_s: float = BLOCK_S) -> np.ndarray:
    """Block = (flight, floor(t0 / block_s)); all IMU windows at the same time share a block."""
    keys = [f"{f}|{int(np.floor(t / block_s))}" for f, t in zip(flights, t0)]
    _, inv = np.unique(np.asarray(keys), return_inverse=True)
    return inv


def block_bootstrap(y: np.ndarray, p: np.ndarray, flights: np.ndarray, blocks: np.ndarray, n_cls: int = 3,
                    n_boot: int = BOOT_N, seed: int = BOOT_SEED, metric=None) -> Dict[str, object]:
    """Flight-stratified block bootstrap of macro F1: blocks are resampled with replacement inside each flight."""
    metric = macro_f1_cm if metric is None else metric
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    p = np.asarray(p)
    per_flight = []
    for f in sorted(set(flights.tolist())):
        bl = np.unique(blocks[flights == f])
        per_flight.append([np.where(blocks == b)[0] for b in bl])
    # per-block confusion matrices -> fast resampling
    cms = [[confusion(y[ix], p[ix], n_cls) for ix in fl] for fl in per_flight]
    vals = np.empty(n_boot)
    for r in range(n_boot):
        cm = np.zeros((n_cls, n_cls))
        for fl in cms:
            pick = rng.integers(0, len(fl), size=len(fl))
            for j in pick:
                cm += fl[j]
        vals[r] = metric(cm)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"point": round(metric(confusion(y, p, n_cls)), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "n_boot": n_boot, "n_blocks": int(sum(len(f) for f in per_flight)), "block_s": BLOCK_S}


def iid_bootstrap_cm(cm: np.ndarray, n_boot: int = BOOT_N, seed: int = BOOT_SEED) -> Tuple[float, float]:
    """Window-level multinomial bootstrap of macro F1 from a confusion matrix (ignores within-flight dependence)."""
    rng = np.random.default_rng(seed)
    cm = np.asarray(cm, dtype=np.int64)
    n = int(cm.sum())
    pr = (cm / n).reshape(-1)
    vals = np.array([macro_f1_cm(rng.multinomial(n, pr).reshape(cm.shape)) for _ in range(n_boot)])
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


# --------------------------------------------------------------------------- frozen jury model (CPU FP32)


class JuryOnnx:
    """Frozen model/ (ONNX, CPU FP32) with the runtime preprocessing; batch-1 graph run window by window."""

    def __init__(self, model_dir: Path = ROOT / "model", threads: int = 1):
        import onnxruntime as ort

        from tiny_aero.contracts import ModelManifest

        self.manifest = ModelManifest.load(model_dir / "manifest.json")
        self.onnx_path = model_dir / self.manifest.onnx_file
        self.onnx_sha256 = sha256_file(self.onnx_path)
        assert self.onnx_sha256 == self.manifest.onnx_sha256, "jury ONNX hash mismatch"
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(self.onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.names = [o.name for o in self.sess.get_outputs()]
        self.mean = np.asarray(self.manifest.norm_mean, np.float32)
        self.std = np.asarray(self.manifest.norm_std, np.float32)
        self.dc = bool(self.manifest.accel_dc_removal)
        self.classes = list(self.manifest.classes)

    def run(self, xs: np.ndarray) -> Dict[str, np.ndarray]:
        from tiny_aero.preprocessing import batch_to_input

        xin = batch_to_input(np.asarray(xs, np.float32), self.mean, self.std, self.dc)
        outs = {n: [] for n in self.names}
        for i in range(len(xin)):
            for n, v in zip(self.names, self.sess.run(self.names, {self.inp: xin[i:i + 1]})):
                outs[n].append(np.asarray(v).reshape(-1))
        return {n: np.stack(v) for n, v in outs.items()}

    def proba(self, xs: np.ndarray) -> np.ndarray:
        z = self.run(xs)["logits"]
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)


def real_f1_2class(y: np.ndarray, p: np.ndarray) -> float:
    """Mean of the normal and vibration F1 on real windows; a real window predicted 'impact' counts as an error
    for its true class but the (absent) impact class is not averaged in. Equals the official real-data F1 whenever
    no real window is predicted as impact (as on the test set); the official definition instead averages an
    impact F1 of 0 as soon as one real window is called impact."""
    return real_f1_2class_cm(confusion(y, p, 3))


def real_f1_2class_cm(cm: np.ndarray) -> float:
    cm = np.asarray(cm, dtype=np.float64)
    f = []
    for k in (0, 1):
        tp, sup, pr = cm[k, k], cm[k].sum(), cm[:, k].sum()
        prec = tp / pr if pr else 0.0
        rec = tp / sup if sup else 0.0
        f.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return float(np.mean(f))
