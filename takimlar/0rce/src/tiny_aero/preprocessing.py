"""Signal preprocessing: resampling, rule-based validation, windowing and normalization.

Design rules (see docs/ARCHITECTURE.md):
* Normalization uses fixed per-channel statistics computed on the TRAIN split only and stored in
  the model manifest. No per-window normalization: it would erase vibration amplitude.
* The signal validator is rule-based and independent of the neural network. Its findings are
  reported separately and are never counted as model accuracy.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Iterator, List, Optional, Tuple

import numpy as np

from .contracts import N_CHANNELS, SensorSample

# --------------------------------------------------------------------------- resampling


def lowpass_fir(cutoff_ratio: float, taps: int = 31) -> np.ndarray:
    """Windowed-sinc low-pass FIR; cutoff_ratio = cutoff / fs (0, 0.5)."""
    if not 0.0 < cutoff_ratio < 0.5:
        raise ValueError("cutoff_ratio must be in (0, 0.5)")
    n = np.arange(taps) - (taps - 1) / 2.0
    h = 2 * cutoff_ratio * np.sinc(2 * cutoff_ratio * n) * np.hamming(taps)
    return (h / h.sum()).astype(np.float64)


def resample_uniform(t: np.ndarray, x: np.ndarray, target_hz: float, anti_alias: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Resample (possibly irregular) samples to a uniform grid by linear interpolation.

    When downsampling, a low-pass FIR at 0.45*target_hz is applied on the source grid first.
    """
    t = np.asarray(t, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if len(t) < 2:
        raise ValueError("need at least 2 samples")
    order = np.argsort(t, kind="stable")
    t, x = t[order], x[order]
    keep = np.concatenate([[True], np.diff(t) > 0])
    t, x = t[keep], x[keep]
    if len(t) < 2 or not t[-1] > t[0]:
        raise ValueError("need at least 2 distinct timestamps")
    src_hz = (len(t) - 1) / (t[-1] - t[0])
    if anti_alias and src_hz > target_hz * 1.05:
        h = lowpass_fir(min(0.45 * target_hz / src_hz, 0.49))
        pad = len(h) // 2
        xp = np.pad(x, ((pad, pad), (0, 0)), mode="edge")
        x = np.stack([np.convolve(xp[:, c], h, mode="valid") for c in range(x.shape[1])], axis=1)
    n_out = int(np.floor((t[-1] - t[0]) * target_hz)) + 1
    tg = t[0] + np.arange(n_out) / target_hz
    xg = np.stack([np.interp(tg, t, x[:, c]) for c in range(x.shape[1])], axis=1)
    return tg, xg.astype(np.float32)


# --------------------------------------------------------------------------- validation


@dataclass
class ValidatorConfig:
    sample_rate_hz: float = 375.0
    max_gap_factor: float = 3.0  # gap > factor * nominal period -> timestamp gap
    max_jitter_ratio: float = 0.5  # std(dt)/nominal above this -> excessive jitter
    freeze_min_run: int = 25  # identical consecutive vectors on a channel group -> frozen
    accel_limit: float = 8 * 9.80665 * 0.995  # near ICM-20948 full scale (+-8 g) -> saturation (m/s^2)
    gyro_limit: float = 2000 * np.pi / 180 * 0.995  # rad/s (raw +32767 -> 34.871 rad/s must trip it)
    accel_impossible: float = 64 * 9.80665  # physically implausible for the sensor range
    gyro_impossible: float = 80.0  # rad/s


# Soft findings are reported but do not invalidate a window: a hard knock may legitimately clip
# the sensor, and the model should still classify it (as impact) instead of SENSOR_INVALID.
SOFT_ISSUES = frozenset({"saturation", "excessive_jitter", "sensor_flag_partial"})


@dataclass
class ValidationReport:
    ok: bool  # False only for hard issues
    issues: List[str] = field(default_factory=list)
    stats: Dict[str, float] = field(default_factory=dict)


def validate_window(t: Optional[np.ndarray], x: np.ndarray, cfg: ValidatorConfig = ValidatorConfig()) -> ValidationReport:
    """Rule-based data-quality checks on a window x[N,6] (SI units)."""
    issues: List[str] = []
    stats: Dict[str, float] = {}
    if x.ndim != 2 or x.shape[1] != N_CHANNELS or x.shape[0] == 0:
        return ValidationReport(False, ["bad_shape"])
    finite = np.isfinite(x)
    if not finite.all():
        issues.append("non_finite")
        stats["non_finite_count"] = float((~finite).sum())
    xf = np.where(finite, x, 0.0)
    acc, gyr = xf[:, :3], xf[:, 3:]
    if np.abs(acc).max() >= cfg.accel_impossible or np.abs(gyr).max() >= cfg.gyro_impossible:
        issues.append("impossible_value")
    sat = (np.abs(acc) >= cfg.accel_limit).any(axis=1) | (np.abs(gyr) >= cfg.gyro_limit).any(axis=1)
    if sat.any():
        issues.append("saturation")
        stats["saturated_samples"] = float(sat.sum())
    for name, grp in (("accel", acc), ("gyro", gyr)):
        same = np.all(np.diff(grp, axis=0) == 0, axis=1)
        run = _longest_true_run(same) + 1 if len(same) else 0
        if run >= cfg.freeze_min_run:
            issues.append(f"frozen_{name}")
            stats[f"frozen_{name}_run"] = float(run)
    if t is not None and len(t) >= 2:
        dt = np.diff(np.asarray(t, dtype=np.float64))
        nominal = 1.0 / cfg.sample_rate_hz
        if (dt <= 0).any():
            issues.append("out_of_order_or_duplicate")
        if (dt > cfg.max_gap_factor * nominal).any():
            issues.append("timestamp_gap")
            stats["max_gap_s"] = float(dt.max())
        pos = dt[dt > 0]
        if len(pos) > 2 and pos.std() / nominal > cfg.max_jitter_ratio:
            issues.append("excessive_jitter")
            stats["jitter_ratio"] = float(pos.std() / nominal)
    return ValidationReport(not any(i not in SOFT_ISSUES for i in issues), issues, stats)


def _longest_true_run(mask: np.ndarray) -> int:
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


# --------------------------------------------------------------------------- normalization / tensors


def remove_accel_dc(x: np.ndarray) -> np.ndarray:
    """Subtract the per-window mean of the accelerometer channels (x[..., N, 6]).

    Removes gravity and static tilt (orientation dependence) while keeping vibration/shock
    amplitude intact. Gyro channels are left untouched. This is NOT per-window normalization.
    """
    x = np.asarray(x, dtype=np.float32).copy()
    x[..., :3] -= x[..., :3].mean(axis=-2, keepdims=True)
    return x


def to_input_tensor(x: np.ndarray, mean: np.ndarray, std: np.ndarray, accel_dc_removal: bool = False) -> np.ndarray:
    """x[N,6] -> float32 NCHW [1,6,1,N] normalized with fixed train statistics."""
    if accel_dc_removal:
        x = remove_accel_dc(x)
    xn = (np.asarray(x, dtype=np.float32) - mean.astype(np.float32)) / std.astype(np.float32)
    return np.ascontiguousarray(xn.T[np.newaxis, :, np.newaxis, :], dtype=np.float32)


def batch_to_input(xs: np.ndarray, mean: np.ndarray, std: np.ndarray, accel_dc_removal: bool = False) -> np.ndarray:
    """xs[B,N,6] -> float32 [B,6,1,N]."""
    if accel_dc_removal:
        xs = remove_accel_dc(xs)
    xn = (np.asarray(xs, dtype=np.float32) - mean.astype(np.float32)) / std.astype(np.float32)
    return np.ascontiguousarray(np.transpose(xn, (0, 2, 1))[:, :, np.newaxis, :], dtype=np.float32)


def fit_window(x: np.ndarray, window: int) -> np.ndarray:
    """Center-crop or edge-pad a window to exactly `window` rows."""
    n = len(x)
    if n == window:
        return x
    if n > window:
        s = (n - window) // 2
        return x[s : s + window]
    pad_before = (window - n) // 2
    return np.pad(x, ((pad_before, window - n - pad_before), (0, 0)), mode="edge")


def sliding_windows(x: np.ndarray, window: int, stride: int) -> Iterator[Tuple[int, np.ndarray]]:
    for start in range(0, len(x) - window + 1, stride):
        yield start, x[start : start + window]


# --------------------------------------------------------------------------- streaming


class StreamWindower:
    """Bounded ring buffer that emits a window every `stride` accepted samples."""

    def __init__(self, window: int = 128, stride: int = 32, max_dt: Optional[float] = None):
        if window <= 0 or stride <= 0:
            raise ValueError("window and stride must be positive")
        self.window = window
        self.stride = stride
        self.max_dt = max_dt
        self._buf: Deque[SensorSample] = deque(maxlen=window)
        self._since_emit = 0
        self.dropped = 0
        self.resets = 0
        self.last_valid_min = 3  # min SensorSample.valid over the last emitted window (3 = all valid)
        self._last_t: Optional[float] = None

    def push(self, s: SensorSample) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if self._last_t is not None and s.t_mono <= self._last_t:
            self.dropped += 1  # out-of-order / duplicate timestamp
            return None
        if self.max_dt is not None and self._last_t is not None and s.t_mono - self._last_t > self.max_dt:
            self._buf.clear()  # gap: restart the window instead of stitching across it
            self._since_emit = 0
            self.resets += 1
        self._last_t = s.t_mono
        self._buf.append(s)
        self._since_emit += 1
        if len(self._buf) == self.window and self._since_emit >= self.stride:
            self._since_emit = 0
            t = np.fromiter((b.t_mono for b in self._buf), dtype=np.float64, count=self.window)
            x = np.asarray([b.vector() for b in self._buf], dtype=np.float32)
            self.last_valid_min = min(b.valid for b in self._buf)
            return t, x
        return None


def ac_rms(x: np.ndarray):
    """(accel AC RMS m/s^2, gyro AC RMS rad/s) of a window x[N,6] (vector norm, mean removed)."""
    x = np.asarray(x, dtype=np.float64)
    a = x[:, :3] - x[:, :3].mean(axis=0)
    g = x[:, 3:] - x[:, 3:].mean(axis=0)
    return float(np.sqrt((a ** 2).sum(axis=1).mean())), float(np.sqrt((g ** 2).sum(axis=1).mean()))


def is_idle(x: np.ndarray, gate) -> bool:
    """True when both accel and gyro AC energy are below the idle gate (machine not operating)."""
    if not gate:
        return False
    a, g = ac_rms(x)
    return a < float(gate["acc_ac_rms"]) and g < float(gate["gyro_ac_rms"])
