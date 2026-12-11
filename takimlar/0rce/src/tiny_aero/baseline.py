"""Device baseline learning ("Öğren ve izle", ADR-0009): learn a machine's own healthy behaviour, then
watch for deviation from it. No labels, no retraining.

* Learning: feature vectors f(x) of valid, non-idle windows are collected for ``seconds`` of operating
  time; mean + Ledoit-Wolf shrinkage covariance (numpy) are fitted. Score = Mahalanobis distance to the
  mean. Threshold = quantile(learning scores, 0.995) x 1.5 (both configurable). Stored as JSON
  (``device_baseline.json``).
* Monitoring: a window is "novel" when score > threshold; an episode (DEVICE_ANOMALY) starts after k=4
  consecutive novel windows and ends after k consecutive normal ones. Invalid / idle windows are ignored.
* Features: kind "bands" = ``tiny_aero.ood.features`` (32-d log band power + AC RMS) of the raw SI window;
  kind "embedding" = any caller-supplied ``feature_fn(x[N,6]) -> 1-D array`` (e.g. the ONNX ``embedding``
  output). The baseline stores the kind and dimension and refuses features of the wrong dimension.
* Optional kind "bands_native" (ADR-0019, research option, never the default): the same log band powers on a
  NATIVE-rate window (e.g. 1 kHz), bands extended to 500 Hz, plus rotor-harmonic ratios (2x/1x, 3x/1x for
  accel and gyro). The 375 Hz runtime Monitor does not accept it (it needs native-rate windows).
* Optional classifier input re-standardisation (ADR-0019, "AdaBN-style", off by default):
  ``fit_input_standardisation`` computes per-channel mean/std of the device's healthy learning windows and
  ``apply_input_standardisation`` swaps them into a loaded OnnxModel. Model weights are never changed.

This layer never changes the classifier's decision; it is reported separately.
Runtime dependencies: Python stdlib + numpy only.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .ood import DEFAULT_BANDS_HZ, DEFAULT_EPS_POWER, DEFAULT_EPS_RMS, NoveltyMonitor, feature_names, features
from .preprocessing import is_idle

BASELINE_FORMAT = "tiny-aero-device-baseline-v1"
FEATURE_KINDS = ("bands", "embedding", "bands_native")
NATIVE_BANDS_HZ: Tuple[Tuple[float, float], ...] = ((0.0, 25.0), (25.0, 50.0), (50.0, 95.0), (95.0, 140.0),
                                                     (140.0, 187.5), (187.5, 250.0), (250.0, 350.0),
                                                     (350.0, 500.0))
NATIVE_HARMONIC_SEARCH_HZ = (80.0, 166.0)  # 1x rotor line search band (3 x 166 < 500 Hz)
NATIVE_HARMONIC_HALFWIDTH_HZ = 5.0
DEFAULT_QUANTILE = 0.995
DEFAULT_MULTIPLIER = 1.5
DEFAULT_K = 4

FeatureFn = Callable[[np.ndarray], np.ndarray]
"""feature_fn(x) -> np.ndarray: x is one raw window [N,6] in SI units (as emitted by StreamWindower, NaNs
already replaced); returns a finite 1-D float vector of fixed length D."""


# --------------------------------------------------------------------------- math helpers


def ledoit_wolf(x: np.ndarray, assume_centered: bool = False) -> Tuple[np.ndarray, np.ndarray, float]:
    """Ledoit-Wolf shrinkage covariance (same estimator as sklearn.covariance.LedoitWolf).

    x[n,d] -> (mean[d], cov[d,d], shrinkage). Shrinks the empirical covariance (1/n) towards mu*I,
    mu = trace/d."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError(f"need x[n>=2, d], got {x.shape}")
    n, d = x.shape
    mean = np.zeros(d) if assume_centered else x.mean(axis=0)
    xc = x - mean
    s = xc.T @ xc / n
    mu = float(np.trace(s)) / d
    delta = float(np.sum((s - mu * np.eye(d)) ** 2)) / d
    x2 = xc ** 2
    beta_bar = (float(np.sum(x2.T @ x2)) / n - float(np.sum(s ** 2))) / (d * n)
    beta = min(beta_bar, delta)
    shrink = float(beta / delta) if delta > 0 else 1.0
    cov = (1.0 - shrink) * s + shrink * mu * np.eye(d)
    return mean, cov, shrink


def mahalanobis(f: np.ndarray, mean: np.ndarray, precision: np.ndarray) -> np.ndarray:
    """f[D] or f[B,D] -> distance (scalar array) or [B]."""
    diff = np.asarray(f, dtype=np.float64) - mean
    q = np.einsum("...d,de,...e->...", diff, precision, diff)
    return np.sqrt(np.maximum(q, 0.0))


def _round_sig(v, sig: int):
    if isinstance(v, (list, tuple)):
        return [_round_sig(u, sig) for u in v]
    v = float(v)
    if not math.isfinite(v):
        raise ValueError("non-finite value in device baseline")
    return float(f"{v:.{sig}g}")


# --------------------------------------------------------------------------- feature extractors


def bands_feature_fn(fs: float = 375.0, bands: Sequence[Sequence[float]] = DEFAULT_BANDS_HZ,
                     eps_power: float = DEFAULT_EPS_POWER, eps_rms: float = DEFAULT_EPS_RMS) -> FeatureFn:
    """Kind "bands": the 32-d novelty features of ood.py on the raw window."""
    bands_t = [tuple(float(v) for v in b) for b in bands]

    def fn(x: np.ndarray) -> np.ndarray:
        return features(np.asarray(x), fs=fs, bands=bands_t, eps_power=eps_power, eps_rms=eps_rms)

    return fn


def harmonic_ratios(x: np.ndarray, fs: float, search_hz: Sequence[float] = NATIVE_HARMONIC_SEARCH_HZ,
                    halfwidth_hz: float = NATIVE_HARMONIC_HALFWIDTH_HZ,
                    eps_power: float = DEFAULT_EPS_POWER) -> Tuple[np.ndarray, float]:
    """x[N,6] -> ([acc log(P2/P1), acc log(P3/P1), gyro log(P2/P1), gyro log(P3/P1)], f1).

    f1 = frequency of the largest summed accel power within ``search_hz``; Ph = power summed over the bins
    within +-halfwidth_hz of h*f1 (accel: 3 axes summed; gyro: 3 axes summed, same f1). Same spectrum as
    ood.features (Hann, rfft, accel DC removed per window)."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    xc = x.copy()
    xc[:, :3] -= xc[:, :3].mean(axis=0)
    w = np.hanning(n)
    p = np.abs(np.fft.rfft(xc * w[:, None], axis=0)) ** 2  # [F, 6]
    f = np.fft.rfftfreq(n, 1.0 / fs)
    pa, pg = p[:, :3].sum(axis=1), p[:, 3:].sum(axis=1)
    lo, hi = float(search_hz[0]), float(search_hz[1])
    sel = np.flatnonzero((f >= lo) & (f <= hi))
    if sel.size == 0:
        raise ValueError("harmonic search band contains no FFT bin")
    f1 = float(f[sel[np.argmax(pa[sel])]])

    def pw(ps: np.ndarray, h: int) -> float:
        return float(ps[np.abs(f - h * f1) <= halfwidth_hz].sum())

    out = []
    for ps in (pa, pg):
        p1 = pw(ps, 1) + eps_power
        out += [math.log((pw(ps, 2) + eps_power) / p1), math.log((pw(ps, 3) + eps_power) / p1)]
    return np.asarray(out, dtype=np.float64), f1


def native_bands_feature_fn(fs: float = 1000.0, bands: Sequence[Sequence[float]] = NATIVE_BANDS_HZ,
                            search_hz: Sequence[float] = NATIVE_HARMONIC_SEARCH_HZ,
                            halfwidth_hz: float = NATIVE_HARMONIC_HALFWIDTH_HZ,
                            eps_power: float = DEFAULT_EPS_POWER, eps_rms: float = DEFAULT_EPS_RMS) -> FeatureFn:
    """Kind "bands_native" (ADR-0019): log band power up to 500 Hz on a native-rate window + AC RMS (2) +
    harmonic ratios (4). With the default 8 bands: 6*8 + 2 + 4 = 54 dims."""
    bands_t = [tuple(float(v) for v in b) for b in bands]
    if max(b[1] for b in bands_t) > fs / 2.0 + 1e-9:
        raise ValueError(f"bands exceed Nyquist ({fs / 2.0} Hz)")
    if 3.0 * float(search_hz[1]) > fs / 2.0 + 1e-9:
        raise ValueError("3x harmonic of the search band exceeds Nyquist")

    def fn(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x)
        base = features(x, fs=fs, bands=bands_t, eps_power=eps_power, eps_rms=eps_rms)
        hr, _ = harmonic_ratios(x, fs, search_hz, halfwidth_hz, eps_power)
        return np.concatenate([base, hr])

    return fn


def native_bands_spec(fs: float = 1000.0) -> Dict[str, object]:
    return {"sample_rate_hz": fs, "bands_hz": [list(b) for b in NATIVE_BANDS_HZ],
            "harmonic_search_hz": list(NATIVE_HARMONIC_SEARCH_HZ),
            "harmonic_halfwidth_hz": NATIVE_HARMONIC_HALFWIDTH_HZ,
            "eps_power": DEFAULT_EPS_POWER, "eps_rms": DEFAULT_EPS_RMS,
            "spectrum": "tiny_aero.ood.features on the native-rate window + harmonic ratios (ADR-0019)",
            "names": feature_names(NATIVE_BANDS_HZ) + ["acc_h2_h1", "acc_h3_h1", "gyro_h2_h1", "gyro_h3_h1"]}


def make_feature_fn(kind: str, embedding_fn: Optional[FeatureFn] = None, fs: float = 375.0) -> FeatureFn:
    """"bands" -> bands_feature_fn(fs); "embedding" -> the supplied embedding_fn (required);
    "bands_native" -> native_bands_feature_fn(fs) (fs = the native sample rate, e.g. 1000)."""
    if kind == "bands":
        return bands_feature_fn(fs)
    if kind == "bands_native":
        return native_bands_feature_fn(fs)
    if kind == "embedding":
        if embedding_fn is None:
            raise ValueError("kind 'embedding' needs embedding_fn(x[N,6]) -> 1-D array")
        return embedding_fn
    raise ValueError(f"unknown feature kind {kind!r}; expected one of {FEATURE_KINDS}")


# --------------------------------------------------------------------------- baseline model


class DeviceBaseline:
    """Single-Gaussian (mean + shrinkage covariance) model of one device's healthy feature vectors."""

    def __init__(self, mean: np.ndarray, precision: np.ndarray, threshold: float, kind: str = "bands",
                 feature_std: Optional[np.ndarray] = None, quantile: float = DEFAULT_QUANTILE,
                 multiplier: float = DEFAULT_MULTIPLIER, train_quantile_score: Optional[float] = None,
                 shrinkage: Optional[float] = None, n_windows: int = 0, learn_seconds: float = 0.0,
                 feature_spec: Optional[Dict[str, object]] = None, meta: Optional[Dict[str, object]] = None):
        if kind not in FEATURE_KINDS:
            raise ValueError(f"unknown feature kind {kind!r}")
        self.mean = np.asarray(mean, dtype=np.float64).reshape(-1)
        d = self.mean.shape[0]
        self.precision = np.asarray(precision, dtype=np.float64)
        if self.precision.shape != (d, d):
            raise ValueError(f"precision must be [{d},{d}], got {self.precision.shape}")
        if not (np.all(np.isfinite(self.mean)) and np.all(np.isfinite(self.precision))):
            raise ValueError("non-finite baseline parameters")
        self.precision = 0.5 * (self.precision + self.precision.T)
        self.threshold = float(threshold)
        if not (math.isfinite(self.threshold) and self.threshold > 0):
            raise ValueError("threshold must be finite and > 0")
        self.kind = kind
        self.feature_std = (np.asarray(feature_std, dtype=np.float64).reshape(-1) if feature_std is not None
                            else np.ones(d))
        self.quantile = float(quantile)
        self.multiplier = float(multiplier)
        self.train_quantile_score = None if train_quantile_score is None else float(train_quantile_score)
        self.shrinkage = None if shrinkage is None else float(shrinkage)
        self.n_windows = int(n_windows)
        self.learn_seconds = float(learn_seconds)
        self.feature_spec = dict(feature_spec or {})
        self.meta = dict(meta or {})

    @property
    def dim(self) -> int:
        return int(self.mean.shape[0])

    # ------------------------------------------------------------------ fitting
    @classmethod
    def fit(cls, feats: np.ndarray, kind: str = "bands", quantile: float = DEFAULT_QUANTILE,
            multiplier: float = DEFAULT_MULTIPLIER, learn_seconds: float = 0.0,
            feature_spec: Optional[Dict[str, object]] = None,
            meta: Optional[Dict[str, object]] = None) -> "DeviceBaseline":
        """feats[N,D] healthy feature vectors -> fitted baseline (threshold from in-sample scores)."""
        f = np.asarray(feats, dtype=np.float64)
        if f.ndim != 2 or f.shape[0] < 2:
            raise ValueError(f"need feats[N>=2, D], got {f.shape}")
        if not np.all(np.isfinite(f)):
            raise ValueError("non-finite features")
        if not 0.0 < quantile <= 1.0 or multiplier <= 0:
            raise ValueError("quantile must be in (0,1] and multiplier > 0")
        mean, cov, shrink = ledoit_wolf(f)
        d = f.shape[1]
        floor = 1e-12 * max(1.0, float(np.trace(cov)) / d)  # guards the degenerate all-constant case
        cov = cov + floor * np.eye(d)
        precision = np.linalg.inv(cov)
        scores = mahalanobis(f, mean, precision)
        q = float(np.quantile(scores, quantile))
        thr = max(q * multiplier, 1e-9)
        if feature_spec is None and kind == "bands":
            feature_spec = default_bands_spec()
        elif feature_spec is None and kind == "bands_native":
            feature_spec = native_bands_spec()
        return cls(mean, precision, thr, kind=kind, feature_std=np.sqrt(np.diag(cov)), quantile=quantile,
                   multiplier=multiplier, train_quantile_score=q, shrinkage=shrink, n_windows=f.shape[0],
                   learn_seconds=learn_seconds, feature_spec=feature_spec, meta=meta)

    # ------------------------------------------------------------------ scoring
    def _check(self, f: np.ndarray) -> np.ndarray:
        f = np.asarray(f, dtype=np.float64)
        if f.shape[-1] != self.dim:
            raise ValueError(f"feature dim {f.shape[-1]} != baseline dim {self.dim} (kind {self.kind})")
        return f

    def score(self, f: np.ndarray) -> float:
        """Mahalanobis distance of one feature vector f[D]; non-finite input -> inf."""
        f = self._check(f)
        if not np.all(np.isfinite(f)):
            return float("inf")
        return float(mahalanobis(f.reshape(-1), self.mean, self.precision))

    def score_batch(self, feats: np.ndarray) -> np.ndarray:
        f = self._check(feats)
        out = mahalanobis(np.nan_to_num(f, nan=0.0), self.mean, self.precision)
        out[~np.all(np.isfinite(f), axis=1)] = np.inf
        return out

    def is_novel(self, f: np.ndarray) -> bool:
        return self.score(f) > self.threshold

    def feature_names(self) -> List[str]:
        names = self.feature_spec.get("names")
        if isinstance(names, list) and len(names) == self.dim:
            return [str(n) for n in names]
        return [f"{self.kind}_{i}" for i in range(self.dim)]

    def explain(self, f: np.ndarray, top: int = 3) -> Dict[str, object]:
        """Score, threshold and the features with the largest |z| w.r.t. the learned mean/std."""
        f = self._check(f).reshape(-1)
        z = (f - self.mean) / np.maximum(self.feature_std, 1e-12)
        order = np.argsort(-np.abs(np.nan_to_num(z, nan=0.0)))[:top]
        names = self.feature_names()
        return {"score": round(self.score(f), 3), "threshold": round(self.threshold, 3),
                "top_features": [{"feature": names[i], "z": round(float(z[i]), 2)} for i in order]}

    def default_feature_fn(self) -> FeatureFn:
        """Feature extractor matching this baseline ("bands" / "bands_native"; embeddings come from the caller)."""
        if self.kind == "bands_native":
            spec = self.feature_spec or native_bands_spec()
            return native_bands_feature_fn(float(spec.get("sample_rate_hz", 1000.0)),  # type: ignore[arg-type]
                                           spec.get("bands_hz", NATIVE_BANDS_HZ),  # type: ignore[arg-type]
                                           spec.get("harmonic_search_hz", NATIVE_HARMONIC_SEARCH_HZ),  # type: ignore[arg-type]
                                           float(spec.get("harmonic_halfwidth_hz",  # type: ignore[arg-type]
                                                          NATIVE_HARMONIC_HALFWIDTH_HZ)),
                                           float(spec.get("eps_power", DEFAULT_EPS_POWER)),  # type: ignore[arg-type]
                                           float(spec.get("eps_rms", DEFAULT_EPS_RMS)))  # type: ignore[arg-type]
        if self.kind != "bands":
            raise ValueError("kind 'embedding' needs a caller-supplied feature_fn")
        spec = self.feature_spec or default_bands_spec()
        return bands_feature_fn(float(spec.get("sample_rate_hz", 375.0)),
                                spec.get("bands_hz", DEFAULT_BANDS_HZ),  # type: ignore[arg-type]
                                float(spec.get("eps_power", DEFAULT_EPS_POWER)),
                                float(spec.get("eps_rms", DEFAULT_EPS_RMS)))

    # ------------------------------------------------------------------ persistence
    def to_dict(self, sig: int = 9) -> Dict[str, object]:
        return {
            "format": BASELINE_FORMAT,
            "feature_kind": self.kind,
            "feature_dim": self.dim,
            "feature_spec": self.feature_spec,
            "mean": _round_sig(self.mean.tolist(), sig),
            "precision": _round_sig(self.precision.tolist(), sig),
            "feature_std": _round_sig(self.feature_std.tolist(), sig),
            "threshold": _round_sig(self.threshold, sig),
            "rule": {"quantile": self.quantile, "multiplier": self.multiplier,
                     "train_quantile_score": (None if self.train_quantile_score is None
                                              else _round_sig(self.train_quantile_score, sig))},
            "shrinkage": None if self.shrinkage is None else _round_sig(self.shrinkage, sig),
            "n_windows": self.n_windows,
            "learn_seconds": round(self.learn_seconds, 3),
            "meta": self.meta,
        }

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), separators=(",", ":"), ensure_ascii=False) + "\n",
                              encoding="utf-8")

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "DeviceBaseline":
        if data.get("format") != BASELINE_FORMAT:
            raise ValueError(f"unsupported device baseline format: {data.get('format')!r}")
        rule = dict(data.get("rule") or {})  # type: ignore[arg-type]
        b = cls(mean=np.asarray(data["mean"]), precision=np.asarray(data["precision"]),
                threshold=float(data["threshold"]),  # type: ignore[arg-type]
                kind=str(data.get("feature_kind", "bands")), feature_std=data.get("feature_std"),  # type: ignore[arg-type]
                quantile=float(rule.get("quantile", DEFAULT_QUANTILE)),
                multiplier=float(rule.get("multiplier", DEFAULT_MULTIPLIER)),
                train_quantile_score=rule.get("train_quantile_score"),  # type: ignore[arg-type]
                shrinkage=data.get("shrinkage"),  # type: ignore[arg-type]
                n_windows=int(data.get("n_windows", 0)),  # type: ignore[arg-type]
                learn_seconds=float(data.get("learn_seconds", 0.0)),  # type: ignore[arg-type]
                feature_spec=data.get("feature_spec"), meta=data.get("meta"))  # type: ignore[arg-type]
        if "feature_dim" in data and int(data["feature_dim"]) != b.dim:  # type: ignore[arg-type]
            raise ValueError("feature_dim does not match mean length")
        return b

    @classmethod
    def load(cls, path: Path) -> "DeviceBaseline":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def default_bands_spec(fs: float = 375.0) -> Dict[str, object]:
    return {"sample_rate_hz": fs, "bands_hz": [list(b) for b in DEFAULT_BANDS_HZ],
            "eps_power": DEFAULT_EPS_POWER, "eps_rms": DEFAULT_EPS_RMS,
            "spectrum": "tiny_aero.ood.features (hann, rfft, accel per-window DC removed)",
            "names": feature_names(DEFAULT_BANDS_HZ)}


# --------------------------------------------------------------------------- input re-standardisation


def fit_input_standardisation(windows: np.ndarray, accel_dc_removal: bool = True,
                              min_std: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    """AdaBN-style input statistics (ADR-0019, optional): windows[B,N,6] = the device's healthy learning
    windows (SI). Returns per-channel (mean[6], std[6]) over all samples, after the same per-window accel DC
    removal the classifier input uses. Feed them to ``apply_input_standardisation``."""
    xs = np.asarray(windows, dtype=np.float64)
    if xs.ndim != 3 or xs.shape[2] != 6 or xs.shape[0] < 1:
        raise ValueError(f"expected windows[B>=1,N,6], got {xs.shape}")
    if not np.all(np.isfinite(xs)):
        raise ValueError("non-finite learning windows")
    if accel_dc_removal:
        xs = xs.copy()
        xs[:, :, :3] -= xs[:, :, :3].mean(axis=1, keepdims=True)
    flat = xs.reshape(-1, 6)
    return flat.mean(axis=0), np.maximum(flat.std(axis=0), float(min_std))


def apply_input_standardisation(model, mean: Optional[np.ndarray], std: Optional[np.ndarray]):
    """Swap the classifier input normalisation of a loaded OnnxModel (weights untouched). ``None`` restores
    the manifest values. Returns the previous (mean, std) so the caller can restore them."""
    prev = (np.array(model.mean, copy=True), np.array(model.std, copy=True))
    if mean is None or std is None:
        model.mean = np.asarray(model.manifest.norm_mean, dtype=np.float32)
        model.std = np.asarray(model.manifest.norm_std, dtype=np.float32)
        return prev
    mean = np.asarray(mean, dtype=np.float32).reshape(-1)
    std = np.asarray(std, dtype=np.float32).reshape(-1)
    if mean.shape != (6,) or std.shape != (6,) or not np.all(std > 0) or not np.all(np.isfinite(mean)):
        raise ValueError("need finite mean[6] and std[6] > 0")
    model.mean, model.std = mean, std
    return prev


# --------------------------------------------------------------------------- learning


class BaselineLearner:
    """Accumulate features of valid, non-idle windows until ``seconds`` of operating time are covered,
    then fit a DeviceBaseline.

    Operating time counts the signal span actually covered by accepted windows: the first window of a
    contiguous run adds its own length (len(x)/fs), each following accepted window adds the hop since the
    previous one (capped at the window length). A skipped (invalid/idle) window breaks the run, so idle
    periods never count as learned time.
    """

    def __init__(self, seconds: float, feature_fn: FeatureFn, kind: str = "bands", fs: float = 375.0,
                 idle_gate: Optional[Dict[str, float]] = None, min_windows: int = 32,
                 quantile: float = DEFAULT_QUANTILE, multiplier: float = DEFAULT_MULTIPLIER,
                 feature_spec: Optional[Dict[str, object]] = None, meta: Optional[Dict[str, object]] = None):
        if seconds <= 0:
            raise ValueError("seconds must be > 0")
        if kind not in FEATURE_KINDS:
            raise ValueError(f"unknown feature kind {kind!r}")
        self.seconds = float(seconds)
        self.feature_fn = feature_fn
        self.kind = kind
        self.fs = float(fs)
        self.idle_gate = idle_gate
        self.min_windows = max(2, int(min_windows))
        self.quantile = quantile
        self.multiplier = multiplier
        self.feature_spec = feature_spec
        self.meta = dict(meta or {})
        self._feats: List[np.ndarray] = []
        self._prev_t: Optional[float] = None
        self.learned_s = 0.0
        self.skipped_invalid = 0
        self.skipped_idle = 0
        self.baseline: Optional[DeviceBaseline] = None

    @property
    def done(self) -> bool:
        return self.baseline is not None

    @property
    def n_windows(self) -> int:
        return len(self._feats)

    @property
    def progress(self) -> float:
        return 1.0 if self.done else min(1.0, self.learned_s / self.seconds)

    def update(self, t_end: float, x: np.ndarray, valid: bool = True,
               idle: Optional[bool] = None) -> Optional[DeviceBaseline]:
        """Feed one window (t_end = timestamp of its last sample). Returns the fitted baseline exactly once
        (on the window that completes learning), otherwise None. ``idle=None`` -> use idle_gate."""
        if self.done:
            return None
        x = np.asarray(x)
        if not valid or not np.all(np.isfinite(x)):
            self.skipped_invalid += 1
            self._prev_t = None
            return None
        if idle is None:
            idle = is_idle(x, self.idle_gate)
        if idle:
            self.skipped_idle += 1
            self._prev_t = None
            return None
        f = np.asarray(self.feature_fn(x), dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(f)):
            self.skipped_invalid += 1
            self._prev_t = None
            return None
        if self._feats and f.shape[0] != self._feats[0].shape[0]:
            raise ValueError("feature_fn returned a different dimension than before")
        win_s = len(x) / self.fs
        t_end = float(t_end)
        if self._prev_t is None:
            self.learned_s += win_s
        else:
            self.learned_s += min(max(t_end - self._prev_t, 0.0), win_s)
        self._prev_t = t_end
        self._feats.append(f)
        if self.learned_s >= self.seconds and len(self._feats) >= self.min_windows:
            return self.finish()
        return None

    def finish(self) -> DeviceBaseline:
        """Fit now with whatever has been collected (raises if fewer than 2 windows)."""
        meta = {**self.meta, "skipped_invalid": self.skipped_invalid, "skipped_idle": self.skipped_idle}
        self.baseline = DeviceBaseline.fit(np.stack(self._feats), kind=self.kind, quantile=self.quantile,
                                           multiplier=self.multiplier, learn_seconds=self.learned_s,
                                           feature_spec=self.feature_spec, meta=meta)
        self._feats = []  # free memory; the baseline holds what is needed
        return self.baseline

    def status(self) -> Dict[str, object]:
        return {"learning": not self.done, "progress": round(self.progress, 3),
                "learned_s": round(self.learned_s, 2), "target_s": self.seconds,
                "windows": self.baseline.n_windows if self.baseline is not None else self.n_windows,
                "skipped_invalid": self.skipped_invalid, "skipped_idle": self.skipped_idle}


# --------------------------------------------------------------------------- monitoring


@dataclass
class DeviceAnomalyResult:
    score: Optional[float]  # None when the window was ignored (invalid / idle)
    novel: Optional[bool]
    change: Optional[str]  # "start" | "end" | None (debounced episode boundary)
    ratio: Optional[float] = None  # score / threshold


class DeviceAnomalyMonitor:
    """Per-window baseline deviation score + debounced DEVICE_ANOMALY episodes.

    Episode starts after ``k`` consecutive novel windows, ends after ``k`` consecutive normal ones
    (same debounce as NoveltyMonitor). Ignored windows (invalid / idle) do not touch the counters.
    """

    def __init__(self, baseline: DeviceBaseline, feature_fn: Optional[FeatureFn] = None, k: int = DEFAULT_K):
        self.baseline = baseline
        self.feature_fn = feature_fn if feature_fn is not None else baseline.default_feature_fn()
        self._deb = NoveltyMonitor(k=k)
        self.k = int(k)
        self.windows = 0
        self.novel_windows = 0
        self.last_score: Optional[float] = None

    @property
    def active(self) -> bool:
        return self._deb.active

    @property
    def episodes(self) -> int:
        return self._deb.episodes

    def update_features(self, f: Optional[np.ndarray]) -> DeviceAnomalyResult:
        """Score a precomputed feature vector (None or non-finite = ignored window)."""
        if f is not None and not np.all(np.isfinite(np.asarray(f, dtype=np.float64))):
            f = None
        if f is None:
            self._deb.update(None)
            return DeviceAnomalyResult(None, None, None)
        s = self.baseline.score(f)
        if not np.isfinite(s):
            self._deb.update(None)
            return DeviceAnomalyResult(None, None, None)
        novel = s > self.baseline.threshold
        self.windows += 1
        self.novel_windows += int(novel)
        self.last_score = s
        change = self._deb.update(novel)
        return DeviceAnomalyResult(s, novel, change, s / self.baseline.threshold)

    def update(self, x: np.ndarray, valid: bool = True, idle: bool = False) -> DeviceAnomalyResult:
        """Score one raw window x[N,6] (SI); invalid or idle windows are ignored."""
        if not valid or idle or not np.all(np.isfinite(np.asarray(x))):
            return self.update_features(None)
        return self.update_features(np.asarray(self.feature_fn(x), dtype=np.float64))

    def event_record(self, t_mono: float, res: DeviceAnomalyResult,
                     x: Optional[np.ndarray] = None) -> Optional[Dict[str, object]]:
        """JSON-ready record for an episode boundary (None if res.change is None)."""
        if res.change == "start":
            rec: Dict[str, object] = {"t_mono": float(t_mono), "state": "DEVICE_ANOMALY",
                                      "feature_kind": self.baseline.kind,
                                      "score": round(float(res.score or 0.0), 3),
                                      "threshold": round(self.baseline.threshold, 3)}
            if x is not None:
                f = np.asarray(self.feature_fn(x), dtype=np.float64)
                rec["top_features"] = self.baseline.explain(f)["top_features"]
            return rec
        if res.change == "end":
            return {"t_mono": float(t_mono), "state": "DEVICE_ANOMALY_END"}
        return None

    def snapshot(self) -> Dict[str, object]:
        return {"feature_kind": self.baseline.kind, "threshold": round(self.baseline.threshold, 3),
                "last_score": None if self.last_score is None else round(self.last_score, 3),
                "active": self.active, "episodes": self.episodes, "windows": self.windows,
                "novel_windows": self.novel_windows}
