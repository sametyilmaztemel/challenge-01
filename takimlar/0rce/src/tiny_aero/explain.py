"""Occlusion-based explanation of one model decision (board-safe: numpy + stdlib only).

``explain_window(model, x)`` answers "which sensor, which axis, which frequency band and which part
of the window drove this alarm?" for a single raw window x[N,6] (SI units):

* axis_attribution: drop in the target-class probability when one axis is occluded, i.e. its
  normalized input is replaced by 0 (= the train mean after the optional accel DC removal). The
  occluded axis then carries "no information" in the model's own input space. 6 inferences.
* sensor_attribution: the same with the 3 accel axes / the 3 gyro axes occluded together. 2 inferences.
* spectrum: Hann-windowed rfft (DC removed) of the two most attributed axes: dominant frequency and
  the energy share in fixed bands. No inference.
* frequency_attribution: band-stop occlusion of each of the 5 bands on the top axis (FFT bins of the
  band zeroed in the normalized input). The band whose removal lowers the target probability most is
  the band the MODEL relies on. 5 inferences. Note (validation): on this UAV data the model relies on
  the 95-140 Hz rotor band for normal windows as well, so the band is not a fault-specific signature.
* time_focus: the 25%-length segment (all axes, stride 8 samples) whose occlusion drops the target
  probability the most. ceil((N - N/4) / 8) + 1 inferences (13 for N=128).
* signal_evidence: model-INDEPENDENT per-axis AC energy shares (accel / gyro) inside the time_focus
  segment. Single-axis occlusion saturates when a strong event (e.g. a shock) is visible on several
  accel axes, so the event direction is read from the signal, not from the attribution. No inference.

Total inferences for N=128: 1 (baseline) + 6 + 2 + 5 + 13 = 27 (budget: 30). Deterministic; the input
array is never modified. The explanation describes the MODEL's sensitivity, not ground-truth physics.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .contracts import CHANNELS
from .inference import softmax
from .preprocessing import to_input_tensor

DEFAULT_BANDS: Tuple[Tuple[float, float], ...] = (
    (0.0, 25.0), (25.0, 50.0), (50.0, 95.0), (95.0, 140.0), (140.0, 187.5))
TIME_FOCUS_FRACTION = 0.25
TIME_FOCUS_STRIDE = 8
MAX_INFERENCES = 30

AXIS_KIND_TR = {"a": "ivme", "g": "jiroskop"}
SENSOR_GROUPS = (("accel", (0, 1, 2)), ("gyro", (3, 4, 5)))


def _probs(model, t: np.ndarray) -> np.ndarray:
    return softmax(np.asarray(model.logits(t), dtype=np.float64))[0]


def axis_spectrum(sig: np.ndarray, fs: float, bands: Sequence[Tuple[float, float]] = DEFAULT_BANDS) -> Dict:
    """Dominant frequency (Hz, DC bin excluded) and per-band energy shares of a 1-D signal."""
    s = np.asarray(sig, dtype=np.float64)
    s = s - s.mean()
    n = len(s)
    spec = np.abs(np.fft.rfft(s * np.hanning(n))) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    total = float(spec.sum())
    shares = []
    last = len(bands) - 1
    for i, (lo, hi) in enumerate(bands):
        m = (freqs >= lo) & ((freqs <= hi) if i == last else (freqs < hi))
        shares.append(float(spec[m].sum() / total) if total > 0 else 0.0)
    dom = int(np.argmax(spec[1:]) + 1) if n > 2 and total > 0 else 0
    dom_hz = float(freqs[dom])
    dom_band = None
    for i, (lo, hi) in enumerate(bands):
        if lo <= dom_hz < hi or (i == last and dom_hz == hi):
            dom_band = i
            break
    return {
        "dominant_hz": round(dom_hz, 2),
        "dominant_band": [float(bands[dom_band][0]), float(bands[dom_band][1])] if dom_band is not None else None,
        "band_energy_share": [{"band_hz": [float(lo), float(hi)], "share": round(sh, 4)}
                              for (lo, hi), sh in zip(bands, shares)],
        "freq_resolution_hz": round(float(fs / n), 3),
    }


def _fmt_hz(v: float) -> str:
    return f"{v:g}".replace(".", ",")


def explain_window(model, x: np.ndarray, target: Optional[int] = None,
                   bands: Optional[Sequence[Tuple[float, float]]] = None) -> Dict:
    """Explain the model output for one raw window x[N,6] (SI). Returns a JSON-safe dict."""
    man = model.manifest
    xa = np.array(x, dtype=np.float32, copy=True)  # never touch the caller's array
    if xa.ndim != 2 or xa.shape[1] != len(CHANNELS):
        raise ValueError(f"x must be [N,{len(CHANNELS)}], got {xa.shape}")
    bands = tuple(tuple(map(float, b)) for b in (bands or DEFAULT_BANDS))
    fs = float(man.sample_rate_hz)
    n = xa.shape[0]
    n_inf = 0

    base_t = to_input_tensor(xa, model.mean, model.std, man.accel_dc_removal)
    base = _probs(model, base_t)
    n_inf += 1
    if target is None:
        target = int(np.argmax(base))
    target = int(target)
    if not 0 <= target < len(man.classes):
        raise ValueError(f"target {target} out of range")
    p0 = float(base[target])

    def drop_when(mask_fn) -> float:
        nonlocal n_inf
        t = base_t.copy()
        mask_fn(t)
        n_inf += 1
        return p0 - float(_probs(model, t)[target])

    # ---- per-axis occlusion
    raw_axis = []
    for c in range(len(CHANNELS)):
        def occ(t, c=c):
            t[0, c, 0, :] = 0.0
        raw_axis.append(drop_when(occ))
    pos = np.clip(np.asarray(raw_axis), 0.0, None)
    tot = float(pos.sum())
    shares = (pos / tot) if tot > 0 else np.zeros(len(CHANNELS))
    axis_attr = {ch: {"share": round(float(shares[i]), 4), "drop": round(float(raw_axis[i]), 5)}
                 for i, ch in enumerate(CHANNELS)}

    # ---- per-sensor occlusion
    raw_sensor = {}
    for name, idx in SENSOR_GROUPS:
        def occs(t, idx=idx):
            t[0, list(idx), 0, :] = 0.0
        raw_sensor[name] = drop_when(occs)
    spos = {k: max(v, 0.0) for k, v in raw_sensor.items()}
    stot = sum(spos.values())
    sensor_attr = {k: {"share": round(spos[k] / stot, 4) if stot > 0 else 0.0, "drop": round(v, 5)}
                   for k, v in raw_sensor.items()}

    # ---- spectrum of the top-2 axes (ties broken by channel order: deterministic)
    order = sorted(range(len(CHANNELS)), key=lambda i: (-raw_axis[i], i))
    top2 = order[:2]
    spectrum = []
    for i in top2:
        d = axis_spectrum(xa[:, i], fs, bands)
        d["axis"] = CHANNELS[i]
        spectrum.append(d)

    # ---- frequency attribution on the top axis: band-stop occlusion (FFT bins of that band set to 0
    # in the normalized input, DC bin kept). This is the band the MODEL relies on, which can differ
    # from the band with the most signal energy (flight dynamics dominate below 25 Hz).
    top_i = order[0]
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    band_drops = []
    for lo, hi in bands:
        sel = (freqs >= lo) & (freqs < hi) & (freqs > 0)
        if lo <= fs / 2 <= hi:
            sel |= freqs == fs / 2
        def occb(t, sel=sel, c=top_i):
            spec = np.fft.rfft(t[0, c, 0, :].astype(np.float64))
            spec[sel] = 0.0
            t[0, c, 0, :] = np.fft.irfft(spec, n=n).astype(np.float32)
        band_drops.append(drop_when(occb))
    best_band = int(np.argmax(band_drops))
    freq_attr = {"axis": CHANNELS[top_i],
                 "bands": [{"band_hz": [float(lo), float(hi)], "drop": round(float(d), 5)}
                           for (lo, hi), d in zip(bands, band_drops)],
                 "model_band_hz": [float(bands[best_band][0]), float(bands[best_band][1])],
                 "model_band_drop": round(float(band_drops[best_band]), 5)}

    # ---- time focus: 25% segment, stride 8, all axes occluded
    seg = max(1, int(round(n * TIME_FOCUS_FRACTION)))
    starts = list(range(0, n - seg + 1, TIME_FOCUS_STRIDE))
    if starts[-1] != n - seg:
        starts.append(n - seg)
    if n_inf + len(starts) > MAX_INFERENCES:  # keep the budget for unusually long windows
        step = int(np.ceil(len(starts) / (MAX_INFERENCES - n_inf)))
        starts = starts[::step]
    seg_drops = []
    for s in starts:
        def occt(t, s=s):
            t[0, :, 0, s:s + seg] = 0.0
        seg_drops.append(drop_when(occt))
    best = int(np.argmax(seg_drops))
    s0 = starts[best]
    time_focus = {"start": int(s0), "end": int(s0 + seg), "start_s": round(s0 / fs, 4),
                  "end_s": round((s0 + seg) / fs, 4), "drop": round(float(seg_drops[best]), 5),
                  "segment_len": int(seg), "stride": TIME_FOCUS_STRIDE}

    # ---- model-independent signal evidence inside the model-chosen segment (no inference).
    # Occlusion of single accel axes saturates when a strong event is visible on several axes
    # (measured in training/validate_explain.py); this reports where the AC energy of that segment actually is.
    xs = xa.astype(np.float64)
    xs = xs - xs.mean(axis=0, keepdims=True)
    segx = xs[s0:s0 + seg]
    evidence = {"segment": [int(s0), int(s0 + seg)]}
    for name, idx in SENSOR_GROUPS:
        e = (segx[:, list(idx)] ** 2).sum(axis=0)
        es = float(e.sum())
        evidence[f"{name}_energy_share"] = {CHANNELS[i]: round(float(e[k] / es), 4) if es > 0 else 0.0
                                            for k, i in enumerate(idx)}
        evidence[f"{name}_peak_abs"] = round(float(np.abs(segx[:, list(idx)]).max()), 4)

    # ---- Turkish one-line summary
    cls = man.classes[target]
    subject = "Tahmin (normal)" if cls == man.normal_class else "Alarm"
    top = order[0]
    if tot > 0 and raw_axis[top] > 0:
        ch = CHANNELS[top]
        kind = AXIS_KIND_TR[ch[0]]
        mb = freq_attr["model_band_hz"]
        band_txt = (f"; model en çok {_fmt_hz(mb[0])}–{_fmt_hz(mb[1])} Hz bandına dayanıyor"
                    if freq_attr["model_band_drop"] > 0 else "")
        summary = (f"{subject} kararı en çok {ch} eksenine duyarlı ({kind}, %{round(100 * float(shares[top]))})"
                   f"{band_txt}.")
        if cls == "impact_or_shock":
            acc = evidence.get("accel_energy_share", {})
            if acc:
                ax_dir = max(acc, key=lambda k: acc[k])
                summary += (f" Darbe enerjisinin %{round(100 * acc[ax_dir])}'i {ax_dir} ekseninde "
                            f"({time_focus['start_s']:.2f}–{time_focus['end_s']:.2f} s).")
    else:
        summary = f"{subject} tek bir eksene bağlanamıyor (hiçbir eksenin örtülmesi olasılığı düşürmüyor)."

    return {
        "target": target,
        "target_class": cls,
        "target_prob": round(p0, 5),
        "probs": {c: round(float(p), 5) for c, p in zip(man.classes, base)},
        "axis_attribution": axis_attr,
        "axis_ranking": [CHANNELS[i] for i in order],
        "sensor_attribution": sensor_attr,
        "spectrum": spectrum,
        "frequency_attribution": freq_attr,
        "time_focus": time_focus,
        "signal_evidence": evidence,
        "summary_tr": summary,
        "n_inferences": int(n_inf),
        "method": "occlusion (normalized input -> 0 = train mean)",
    }


def top_axis(expl: Dict, group: Optional[Sequence[str]] = None) -> str:
    """Most attributed axis (optionally restricted to a subset, e.g. ('ax','ay','az'))."""
    names: List[str] = list(group) if group else list(CHANNELS)
    return max(names, key=lambda c: (expl["axis_attribution"][c]["drop"], -names.index(c)))
