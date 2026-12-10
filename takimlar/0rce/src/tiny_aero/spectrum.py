"""Cheap per-window spectrum for the live dashboard spectrogram (display only, not used for decisions).

Per sensor group (accel = columns 0-2, gyro = columns 3-5) the per-axis DC (mean) is removed, a Hann
window is applied, and the per-axis power spectra are summed. The result is re-sampled to ``n_bins``
uniformly spaced frequencies up to Nyquist and returned as log10 power (JSON-safe, 3 decimals).
Stdlib + numpy only.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, Tuple

import numpy as np

_EPS = 1e-12


@lru_cache(maxsize=8)
def _plan(n: int, fs: float, n_bins: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    win = np.hanning(n).astype(np.float64)
    norm = float(np.sum(win ** 2))
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    edges = np.linspace(0.0, fs / 2.0, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return win, freqs, edges, centers, norm


def _group(x: np.ndarray, win: np.ndarray, norm: float) -> np.ndarray:
    ac = x - x.mean(axis=0, keepdims=True)
    spec = np.fft.rfft(ac * win[:, None], axis=0)
    return (spec.real ** 2 + spec.imag ** 2).sum(axis=1) / norm


def window_spectrum(x, fs: float, n_bins: int = 48) -> Dict[str, object]:
    """x: [N, 6] SI (ax, ay, az, gx, gy, gz). Returns JSON-safe dict:
    freq_edges (n_bins+1, Hz), accel / gyro (n_bins log10 power), dominant_hz_accel, dominant_hz_gyro
    (peak frequency excluding DC), fs_hz."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 6 or x.shape[0] < 8:
        raise ValueError("x must be [N>=8, 6]")
    n = x.shape[0]
    win, freqs, edges, centers, norm = _plan(n, float(fs), int(n_bins))
    out: Dict[str, object] = {"freq_edges": [round(float(e), 2) for e in edges], "fs_hz": float(fs)}
    for name, sl in (("accel", slice(0, 3)), ("gyro", slice(3, 6))):
        p = _group(x[:, sl], win, norm)
        p = np.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)
        binned = np.interp(centers, freqs, p)
        out[name] = [round(float(v), 3) for v in np.log10(binned + _EPS)]
        out["dominant_hz_" + name] = round(float(freqs[1 + int(np.argmax(p[1:]))]), 2)
    return out
