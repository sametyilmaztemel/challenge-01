"""Confidence calibration: temperature scaling and calibration metrics (ADR-0010).

Board-safe: pure numpy (no scipy / torch). The temperature is fitted offline on the validation split
(training/calibrate.py) and stored in manifest.json; on the board only ``apply_temperature`` is used.
Dividing logits by a positive T never changes the argmax, so class decisions (and macro F1) are unchanged.

Conventions
-----------
* ``probs``  : float array [N, C], rows sum to 1.
* ``labels`` : int array [N], values in [0, C).
* ECE uses equal-width confidence bins over [0, 1]; bin k holds confidences in (k/B, (k+1)/B]
  (confidence 0 falls into the first bin). Confidence = max class probability, accuracy = argmax == label.
* Brier = mean over samples of sum_k (p_k - onehot_k)^2  (multi-class form, range [0, 2]).
* NLL = mean over samples of -ln p_label (probabilities clipped at ``eps``).
"""

from __future__ import annotations

import math
from typing import Dict

import numpy as np

EPS = 1e-12
LOG_T_RANGE = (math.log(0.05), math.log(20.0))


def apply_temperature(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """softmax(logits / T) along the last axis. T must be a finite positive number."""
    t = float(temperature)
    if not (math.isfinite(t) and t > 0.0):
        raise ValueError(f"temperature must be finite and > 0, got {temperature!r}")
    z = np.asarray(logits, dtype=np.float64) / t
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def _check(probs: np.ndarray, labels: np.ndarray):
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if p.ndim != 2 or p.shape[0] != y.shape[0]:
        raise ValueError(f"probs must be [N, C] matching labels [N]; got {p.shape} and {y.shape}")
    if p.shape[0] == 0:
        raise ValueError("empty input")
    if y.min() < 0 or y.max() >= p.shape[1]:
        raise ValueError("labels out of range")
    return p, y


def reliability_bins(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> Dict[str, np.ndarray]:
    """Per-bin statistics for a reliability diagram.

    Returns edges [B+1], count [B], confidence [B] (mean max-prob, NaN if empty), accuracy [B] (NaN if empty).
    """
    p, y = _check(probs, labels)
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    conf = p.max(axis=1)
    correct = (p.argmax(axis=1) == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # (lo, hi] bins; ceil-based index, conf == 0 -> bin 0, conf == 1 -> last bin
    idx = np.clip(np.ceil(conf * n_bins).astype(np.int64) - 1, 0, n_bins - 1)
    count = np.bincount(idx, minlength=n_bins).astype(np.int64)
    sum_conf = np.bincount(idx, weights=conf, minlength=n_bins)
    sum_acc = np.bincount(idx, weights=correct, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_conf = np.where(count > 0, sum_conf / np.maximum(count, 1), np.nan)
        acc = np.where(count > 0, sum_acc / np.maximum(count, 1), np.nan)
    return {"edges": edges, "count": count, "confidence": mean_conf, "accuracy": acc}


def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error: sum_b (n_b / N) * |acc_b - conf_b| over non-empty bins."""
    b = reliability_bins(probs, labels, n_bins)
    n = b["count"].sum()
    m = b["count"] > 0
    return float(np.sum(b["count"][m] / n * np.abs(b["accuracy"][m] - b["confidence"][m])))


def brier(probs: np.ndarray, labels: np.ndarray) -> float:
    """Multi-class Brier score: mean_i sum_k (p_ik - 1[y_i == k])^2."""
    p, y = _check(probs, labels)
    onehot = np.zeros_like(p)
    onehot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((p - onehot) ** 2, axis=1)))


def nll(probs: np.ndarray, labels: np.ndarray, eps: float = EPS) -> float:
    """Mean negative log-likelihood of the true class (natural log)."""
    p, y = _check(probs, labels)
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], eps, 1.0))))


def _check_t(temperature):
    if not (isinstance(temperature, (int, float)) and math.isfinite(temperature) and temperature > 0):
        raise ValueError("temperature must be a finite number > 0")


def nll_from_logits(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> float:
    """Numerically stable mean NLL of softmax(logits / T) (log-sum-exp, no probability clipping)."""
    _check_t(temperature)
    z = np.asarray(logits, dtype=np.float64) / float(temperature)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    zmax = z.max(axis=1, keepdims=True)
    lse = (zmax + np.log(np.exp(z - zmax).sum(axis=1, keepdims=True)))[:, 0]
    return float(np.mean(lse - z[np.arange(len(y)), y]))


def fit_temperature(logits: np.ndarray, labels: np.ndarray, log_t_range=LOG_T_RANGE, tol: float = 1e-6,
                    max_iter: int = 200) -> float:
    """T minimizing validation NLL, by golden-section search on log T.

    NLL is convex in 1/T, hence unimodal in log T, so golden-section search finds the minimum within
    ``log_t_range`` (default T in [0.05, 20]). If the minimum lies at a boundary, the boundary is returned.
    """
    lo, hi = float(log_t_range[0]), float(log_t_range[1])
    if not lo < hi:
        raise ValueError("invalid log_t_range")
    f = lambda s: nll_from_logits(logits, labels, math.exp(s))  # noqa: E731
    g = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(max_iter):
        if b - a < tol:
            break
        if fc <= fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    s = (a + b) / 2.0
    # golden section never evaluates the end points; compare with them explicitly
    best = min((f(s), s), (f(lo), lo), (f(hi), hi))
    return float(math.exp(best[1]))


def calibration_summary(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> Dict[str, float]:
    """ECE / Brier / NLL / accuracy / mean confidence in one dict (JSON friendly)."""
    p, y = _check(probs, labels)
    return {"ece": ece(p, y, n_bins), "brier": brier(p, y), "nll": nll(p, y),
            "accuracy": float(np.mean(p.argmax(1) == y)), "mean_confidence": float(np.mean(p.max(1))),
            "n": int(len(y))}
