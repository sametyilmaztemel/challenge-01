"""Flight-level augmentations and test-time BatchNorm adaptation (pre-registered: docs/adr/0021-generalisation-lomo.md).

All augmentations take x[B, W, 6] (accel m/s^2 in 0..2, gyro rad/s in 3..5) and return a new float32 array.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def group_gain(x: np.ndarray, rng: np.random.Generator, lo: float = 0.75, hi: float = 1.25) -> np.ndarray:
    """Independent gain per sensor group (accel, gyro) and window, each ~ U(lo, hi)."""
    g = rng.uniform(lo, hi, size=(len(x), 2)).astype(np.float32)
    out = np.array(x, dtype=np.float32, copy=True)
    out[..., :3] *= g[:, None, 0:1]
    out[..., 3:] *= g[:, None, 1:2]
    return out


def time_scale(x: np.ndarray, rng: np.random.Generator, p: float = 0.5, lo: float = 0.9,
               hi: float = 1.1) -> np.ndarray:
    """Resample each selected window around its centre: x'[i] = x(c + (i - c) * s), edges clamped.

    s > 1 compresses time (raises frequencies), s < 1 stretches it. Same s for all six channels.
    """
    x = np.asarray(x, dtype=np.float32)
    B, W, C = x.shape
    s = np.where(rng.random(B) < p, rng.uniform(lo, hi, size=B), 1.0)
    c = (W - 1) / 2.0
    pos = np.clip(c + (np.arange(W)[None, :] - c) * s[:, None], 0.0, W - 1.0)  # [B, W]
    i0 = np.floor(pos).astype(np.int64)
    i1 = np.minimum(i0 + 1, W - 1)
    f = (pos - i0).astype(np.float32)[..., None]
    b = np.arange(B)[:, None]
    return ((1 - f) * x[b, i0] + f * x[b, i1]).astype(np.float32)


def band_noise(x: np.ndarray, rng: np.random.Generator, fs: float, p: float = 0.5, f_lo: float = 2.0,
               f_hi: float = 45.0, bw: float = 10.0, rel_max: float = 0.15) -> np.ndarray:
    """Add band-limited noise to selected windows: centre ~ U(f_lo, f_hi), width bw; per-channel RMS equals
    U(0, rel_max) times that channel's within-window standard deviation."""
    x = np.asarray(x, dtype=np.float32)
    B, W, C = x.shape
    sel = rng.random(B) < p
    out = x.copy()
    n = int(sel.sum())
    if n == 0:
        return out
    freqs = np.fft.rfftfreq(W, 1.0 / fs)
    fc = rng.uniform(f_lo, f_hi, size=n)
    mask = (np.abs(freqs[None, :] - fc[:, None]) <= bw / 2).astype(np.float64)  # [n, F]
    spec = np.fft.rfft(rng.normal(size=(n, W, C)), axis=1) * mask[:, :, None]
    noise = np.fft.irfft(spec, n=W, axis=1)
    rms = np.sqrt((noise ** 2).mean(axis=1, keepdims=True))
    noise = noise / np.maximum(rms, 1e-12)  # unit RMS per channel (zero if the band holds no bin)
    target = rng.uniform(0.0, rel_max, size=(n, 1, C)) * x[sel].std(axis=1, keepdims=True)
    out[sel] += (noise * target).astype(np.float32)
    return out


def mixup_lambda(rng: np.random.Generator, alpha: float) -> float:
    return float(rng.beta(alpha, alpha))


def adabn_proba(model, x_stats: np.ndarray, x_eval: np.ndarray, to_input, bs: int = 1024,
                max_stats: Optional[int] = None) -> np.ndarray:
    """Test-time BatchNorm adaptation (AdaBN) on a deep copy of `model`.

    Running mean/var of every BatchNorm layer are reset and re-estimated as a cumulative average over
    `x_stats` (label-free; dropout off), then `x_eval` is classified with the adapted copy. `to_input`
    maps x[B, W, 6] to the model input tensor. The original model is not modified.
    """
    import copy

    import torch
    from torch import nn

    m = copy.deepcopy(model)
    m.eval()
    bns = [mod for mod in m.modules() if isinstance(mod, nn.modules.batchnorm._BatchNorm)]
    for bn in bns:
        bn.reset_running_stats()
        bn.momentum = None  # cumulative moving average over all batches
    xs = x_stats if max_stats is None else x_stats[:max_stats]
    with torch.no_grad():
        for bn in bns:
            bn.train()
        for i in range(0, len(xs), bs):
            m(to_input(xs[i:i + bs]))
        m.eval()
        out = []
        for i in range(0, len(x_eval), bs):
            out.append(torch.softmax(m(to_input(x_eval[i:i + bs])), 1).numpy())
    return np.concatenate(out) if out else np.zeros((0, 0), np.float32)
