"""Novelty (out-of-distribution) detector for IMU windows: flags patterns unlike any training data.

The CNN can only choose among the classes it was trained on; a window unlike all of them is still
forced into one of them (often confidently). This module adds an independent, board-safe check:

* feature vector f(x) (32 dims): per-axis log band power in 5 bands
  [0-25, 25-50, 50-95, 95-140, 140-Nyquist] Hz (Hann window, rfft, accel per-window DC removed)
  for the 6 axes (30 dims) + log AC RMS of accel and gyro (2 dims);
* class-conditional Gaussian model fitted on TRAIN operating windows (normal + abnormal_vibration):
  per-class means, one shared shrinkage covariance (stored as its inverse, the precision matrix);
* score(x) = min over classes of the Mahalanobis distance; is_novel(x) = score > threshold
  (threshold = a high percentile of TRAIN scores, see model/ood.json).

Runtime dependencies: Python stdlib + numpy only. Fitting lives in training/fit_ood.py.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .contracts import CHANNELS

OOD_FORMAT = "tiny-aero-ood-v1"
DEFAULT_BANDS_HZ: Tuple[Tuple[float, float], ...] = ((0.0, 25.0), (25.0, 50.0), (50.0, 95.0), (95.0, 140.0),
                                                      (140.0, 187.5))
DEFAULT_EPS_POWER = 1e-8  # added to band power ((unit)^2) before log
DEFAULT_EPS_RMS = 1e-6  # added to AC RMS before log


class OodBindingError(RuntimeError):
    """ood.json was fitted alongside a different ONNX model."""


def feature_names(bands: Sequence[Sequence[float]] = DEFAULT_BANDS_HZ) -> List[str]:
    names = [f"{ch}_band{lo:g}-{hi:g}Hz" for ch in CHANNELS for lo, hi in bands]
    return names + ["acc_ac_rms", "gyro_ac_rms"]


def _band_masks(n: int, fs: float, bands: Sequence[Sequence[float]]) -> np.ndarray:
    f = np.fft.rfftfreq(n, 1.0 / fs)
    nyq = fs / 2.0
    masks = []
    for lo, hi in bands:
        m = (f >= lo) & (f < hi)
        if hi >= nyq - 1e-9:
            m |= (f >= lo) & (f <= nyq + 1e-9)
        masks.append(m)
    return np.stack(masks).astype(np.float64)  # [B, F]


def features_batch(xs: np.ndarray, fs: float = 375.0, bands: Sequence[Sequence[float]] = DEFAULT_BANDS_HZ,
                   eps_power: float = DEFAULT_EPS_POWER, eps_rms: float = DEFAULT_EPS_RMS) -> np.ndarray:
    """xs[B,N,6] (SI units) -> float64 features [B, 6*len(bands)+2]."""
    xs = np.asarray(xs, dtype=np.float64)
    if xs.ndim != 3 or xs.shape[2] != 6 or xs.shape[1] < 4:
        raise ValueError(f"expected [B,N,6] with N>=4, got {xs.shape}")
    b, n, _ = xs.shape
    x = xs.copy()
    x[:, :, :3] -= x[:, :, :3].mean(axis=1, keepdims=True)  # accel DC (gravity / tilt) removal
    w = np.hanning(n)
    spec = np.fft.rfft(x * w[None, :, None], axis=1)  # [B, F, 6]
    p = np.abs(spec) ** 2
    scale = np.full(p.shape[1], 2.0)
    scale[0] = 1.0
    if n % 2 == 0:
        scale[-1] = 1.0
    p *= (scale / (n * np.sum(w ** 2)))[None, :, None]  # one-sided; sum over bins ~ mean square
    masks = _band_masks(n, fs, bands)  # [Bands, F]
    bp = np.einsum("kf,bfc->bck", masks, p)  # [B, 6, Bands], channel-major order
    band_feat = np.log(bp + eps_power).reshape(b, -1)
    a = x[:, :, :3] - x[:, :, :3].mean(axis=1, keepdims=True)
    g = x[:, :, 3:] - x[:, :, 3:].mean(axis=1, keepdims=True)
    acc_rms = np.sqrt((a ** 2).sum(axis=2).mean(axis=1))
    gyr_rms = np.sqrt((g ** 2).sum(axis=2).mean(axis=1))
    rms_feat = np.log(np.stack([acc_rms, gyr_rms], axis=1) + eps_rms)
    return np.concatenate([band_feat, rms_feat], axis=1)


def features(x: np.ndarray, fs: float = 375.0, bands: Sequence[Sequence[float]] = DEFAULT_BANDS_HZ,
             eps_power: float = DEFAULT_EPS_POWER, eps_rms: float = DEFAULT_EPS_RMS) -> np.ndarray:
    """One window x[N,6] (SI units) -> float64 feature vector [32]."""
    x = np.asarray(x)
    if x.ndim != 2:
        raise ValueError(f"expected [N,6], got {x.shape}")
    return features_batch(x[None], fs, bands, eps_power, eps_rms)[0]


def _round_sig(v, sig: int = 6):
    """Round floats (nested lists) to `sig` significant digits for a compact, JSON-safe file."""
    if isinstance(v, (list, tuple)):
        return [_round_sig(u, sig) for u in v]
    v = float(v)
    if not math.isfinite(v):
        raise ValueError("non-finite value in OOD model")
    return float(f"{v:.{sig}g}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_binding(ood_onnx_sha256: str, onnx_sha256: str) -> bool:
    """True when the OOD model was fitted alongside the ONNX model with this sha256."""
    return bool(ood_onnx_sha256) and ood_onnx_sha256.lower() == str(onnx_sha256).lower()


class NoveltyDetector:
    """Class-conditional Mahalanobis novelty detector (numpy only)."""

    def __init__(self, means: np.ndarray, precision: np.ndarray, threshold: float, fs: float = 375.0,
                 bands: Sequence[Sequence[float]] = DEFAULT_BANDS_HZ, eps_power: float = DEFAULT_EPS_POWER,
                 eps_rms: float = DEFAULT_EPS_RMS, class_names: Optional[Sequence[str]] = None,
                 feature_std: Optional[np.ndarray] = None, thresholds: Optional[Dict[str, float]] = None,
                 window: int = 128, onnx_sha256: str = "", meta: Optional[Dict[str, object]] = None):
        self.means = np.asarray(means, dtype=np.float64)
        self.precision = np.asarray(precision, dtype=np.float64)
        self.fs = float(fs)
        self.bands = [tuple(float(v) for v in b) for b in bands]
        self.eps_power = float(eps_power)
        self.eps_rms = float(eps_rms)
        self.window = int(window)
        d = 6 * len(self.bands) + 2
        if self.means.ndim != 2 or self.means.shape[1] != d:
            raise ValueError(f"means must be [C,{d}], got {self.means.shape}")
        if self.precision.shape != (d, d):
            raise ValueError(f"precision must be [{d},{d}], got {self.precision.shape}")
        if not (np.all(np.isfinite(self.means)) and np.all(np.isfinite(self.precision))):
            raise ValueError("non-finite OOD parameters")
        self.precision = 0.5 * (self.precision + self.precision.T)
        self.threshold = float(threshold)
        if not math.isfinite(self.threshold) or self.threshold <= 0:
            raise ValueError("threshold must be finite and > 0")
        self.class_names = list(class_names) if class_names is not None else [f"c{i}" for i in range(len(self.means))]
        self.feature_std = (np.asarray(feature_std, dtype=np.float64) if feature_std is not None
                            else 1.0 / np.sqrt(np.clip(np.diag(self.precision), 1e-12, None)))
        self.thresholds = dict(thresholds or {})
        self.onnx_sha256 = str(onnx_sha256)
        self.meta = dict(meta or {})
        self.names = feature_names(self.bands)

    # ------------------------------------------------------------------ scoring
    def features(self, x: np.ndarray) -> np.ndarray:
        return features(x, self.fs, self.bands, self.eps_power, self.eps_rms)

    def _dist_feat(self, f: np.ndarray) -> np.ndarray:
        """f[B,D] -> Mahalanobis distance to each class mean [B,C]."""
        diff = f[:, None, :] - self.means[None, :, :]  # [B,C,D]
        q = np.einsum("bcd,de,bce->bc", diff, self.precision, diff)
        return np.sqrt(np.maximum(q, 0.0))

    def score_features(self, f: np.ndarray) -> np.ndarray:
        f = np.atleast_2d(np.asarray(f, dtype=np.float64))
        return self._dist_feat(f).min(axis=1)

    def score_batch(self, xs: np.ndarray) -> np.ndarray:
        return self.score_features(features_batch(xs, self.fs, self.bands, self.eps_power, self.eps_rms))

    def score(self, x: np.ndarray) -> float:
        """Novelty score of one window x[N,6]: min over classes of the Mahalanobis distance."""
        s = float(self.score_features(self.features(x))[0])
        return s if math.isfinite(s) else float("inf")

    def is_novel(self, x: np.ndarray, threshold: Optional[float] = None) -> bool:
        return self.score(x) > (self.threshold if threshold is None else float(threshold))

    def explain(self, x: np.ndarray, top: int = 3) -> Dict[str, object]:
        """Score plus the features that deviate most from the nearest class (in train std units).

        The per-feature z values are a readable attribution (which axis / band / RMS moved), not an
        exact decomposition of the Mahalanobis distance.
        """
        f = self.features(x)
        d = self._dist_feat(f[None])[0]
        k = int(np.argmin(d))
        z = (f - self.means[k]) / self.feature_std
        order = np.argsort(-np.abs(z))[: max(0, int(top))]
        score = float(d[k])
        return {
            "score": score,
            "novel": bool(score > self.threshold),
            "threshold": self.threshold,
            "nearest_class": self.class_names[k],
            "top_features": [{"feature": self.names[i], "z": round(float(z[i]), 2)} for i in order],
        }

    # ------------------------------------------------------------------ persistence
    def to_dict(self) -> Dict[str, object]:
        return {
            "format": OOD_FORMAT,
            "onnx_sha256": self.onnx_sha256,
            "feature_spec": {
                "sample_rate_hz": self.fs,
                "window": self.window,
                "bands_hz": [list(b) for b in self.bands],
                "spectrum": "hann window, rfft, one-sided power normalized to mean square",
                "accel_dc_removal": True,
                "eps_power": self.eps_power,
                "eps_rms": self.eps_rms,
                "names": self.names,
            },
            "class_names": self.class_names,
            "means": _round_sig(self.means.tolist()),
            "precision": _round_sig(self.precision.tolist()),
            "feature_std": _round_sig(self.feature_std.tolist()),
            "threshold": _round_sig(self.threshold),
            "thresholds": {k: _round_sig(v) for k, v in self.thresholds.items()},
            "meta": self.meta,
        }

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), separators=(",", ":"), ensure_ascii=False) + "\n",
                              encoding="utf-8")

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "NoveltyDetector":
        if data.get("format") != OOD_FORMAT:
            raise ValueError(f"unsupported OOD format: {data.get('format')!r}")
        spec = dict(data["feature_spec"])  # type: ignore[arg-type]
        return cls(means=np.asarray(data["means"]), precision=np.asarray(data["precision"]),
                   threshold=float(data["threshold"]), fs=float(spec["sample_rate_hz"]), bands=spec["bands_hz"],
                   eps_power=float(spec["eps_power"]), eps_rms=float(spec["eps_rms"]),
                   class_names=data.get("class_names"), feature_std=data.get("feature_std"),
                   thresholds=data.get("thresholds"), window=int(spec.get("window", 128)),
                   onnx_sha256=str(data.get("onnx_sha256", "")), meta=data.get("meta"))

    @classmethod
    def load(cls, path: Path, expected_onnx_sha256: Optional[str] = None) -> "NoveltyDetector":
        """Load model/ood.json. If `expected_onnx_sha256` is given (e.g. manifest.onnx_sha256), refuse a
        detector that was fitted alongside a different ONNX model."""
        det = cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
        if expected_onnx_sha256 is not None and not check_binding(det.onnx_sha256, expected_onnx_sha256):
            raise OodBindingError(f"ood.json fitted for onnx {det.onnx_sha256[:12]}..., "
                                  f"model is {str(expected_onnx_sha256)[:12]}...")
        return det


class NoveltyMonitor:
    """Debounce per-window novelty flags into episodes.

    An episode starts after ``k`` consecutive novel windows and ends after ``k`` consecutive
    non-novel ones. Windows that are invalid, idle or predicted as a known anomaly class
    (e.g. impact) should be passed as ``None`` (ignored: no change to the counters).
    """

    def __init__(self, k: int = 4):
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k = int(k)
        self.active = False
        self._run_on = 0
        self._run_off = 0
        self.episodes = 0

    def update(self, novel):
        """Returns "start", "end" or None."""
        if novel is None:
            return None
        if novel:
            self._run_on += 1
            self._run_off = 0
            if not self.active and self._run_on >= self.k:
                self.active = True
                self.episodes += 1
                return "start"
        else:
            self._run_off += 1
            self._run_on = 0
            if self.active and self._run_off >= self.k:
                self.active = False
                return "end"
        return None
