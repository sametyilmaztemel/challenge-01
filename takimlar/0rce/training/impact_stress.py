"""Impact stress test with out-of-family generators on VALIDATION windows only (ADR-0020 (d)).

python -m training.impact_stress   # -> benchmarks/dogrulama_2026-12-12/darbe_stres.json

Frozen jury model (CPU FP32). Base windows: real validation windows (NO_FAULT4, FAULT_M3_5, FAULT_M3_10).
Every pulse is simulated at 1 kHz, passed through the same 20 Hz (accel) / 46 Hz (gyro) low-pass chain as
training/prepare_data.inject_impact, and added to the real window. Direction, gyro coupling and onset are drawn
from the same distributions as inject_impact; only the waveform (or the amplitude range) differs.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Callable, Dict

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from training.prepare_data import G0, biquad_lowpass, inject_impact, lfilter  # noqa: E402
from training.rigour_common import DATA_375, JuryOnnx, assert_no_test, git_commit, prop, write_json  # noqa: E402

N_PER_CELL = 400
SIM_FS = 1000.0
SWEEP_G = (0.2, 0.3, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0)


def _halfsine(tau, dur):
    return np.where((tau >= 0) & (tau < dur), np.sin(np.pi * np.clip(tau, 0, dur) / dur), 0.0)


def wave_halfsine_ring(rng, tau):
    """In-family waveform (inject_impact): half-sine 3-25 ms + optional 15-40 Hz ringing."""
    dur = rng.uniform(0.003, 0.025)
    ring_f, ring_tau, ring_amp = rng.uniform(15, 40), rng.uniform(0.02, 0.12), rng.uniform(0.0, 0.4)
    ring = np.where(tau >= dur, np.exp(-(tau - dur) / ring_tau) * np.sin(2 * np.pi * ring_f * (tau - dur)), 0.0)
    return _halfsine(tau, dur) + ring_amp * ring


def wave_sawtooth(rng, tau):
    dur = rng.uniform(0.005, 0.025)
    return np.where((tau >= 0) & (tau < dur), np.clip(tau, 0, dur) / dur, 0.0)


def wave_triangle(rng, tau):
    dur = rng.uniform(0.005, 0.025)
    u = np.clip(tau, 0, dur) / dur
    return np.where((tau >= 0) & (tau < dur), 1 - np.abs(2 * u - 1), 0.0)


def wave_double_hit(rng, tau):
    d1, d2 = rng.uniform(0.003, 0.025), rng.uniform(0.003, 0.025)
    sep = rng.uniform(0.020, 0.080)
    return _halfsine(tau, d1) + rng.uniform(0.5, 1.0) * _halfsine(tau - sep, d2)


def wave_long_bump(rng, tau):
    return _halfsine(tau, rng.uniform(0.040, 0.100))


def wave_multimode_ring(rng, tau):
    n = int(rng.integers(2, 4))
    s = np.zeros_like(tau)
    for _ in range(n):
        f, tc, a = rng.uniform(15, 80), rng.uniform(0.020, 0.150), rng.uniform(0.3, 1.0)
        s += a * np.where(tau >= 0, np.exp(-np.clip(tau, 0, None) / tc) * np.sin(2 * np.pi * f * tau
                                                                                  + rng.uniform(0, 2 * np.pi)), 0.0)
    m = np.abs(s).max()
    return s / m if m > 0 else s


def wave_asymmetric(rng, tau):
    rise, tc = rng.uniform(0.001, 0.003), rng.uniform(0.005, 0.030)
    up = np.where((tau >= 0) & (tau < rise), np.clip(tau, 0, rise) / rise, 0.0)
    down = np.where(tau >= rise, np.exp(-(tau - rise) / tc), 0.0)
    return up + down


def inject_wave(x: np.ndarray, rng: np.random.Generator, fs: float, wave: Callable, amp_g=None,
                scale_gyro: bool = False) -> np.ndarray:
    """Generic version of inject_impact: same direction / gyro / onset / filter chain, custom waveform."""
    n = len(x)
    amp = (rng.uniform(1.5, 8.0) if amp_g is None else float(amp_g)) * G0
    onset = rng.uniform(0.15, 0.85) * n / fs
    d = rng.normal(size=3)
    d /= np.linalg.norm(d)
    w_axis = rng.normal(size=3)
    w_axis /= np.linalg.norm(w_axis)
    gyro_amp = rng.uniform(0.3, 3.0)
    if scale_gyro and amp_g is not None:  # gyro transient shrinks with the shock (ratio at the 4.75 g mid-range)
        gyro_amp *= float(amp_g) / 4.75
    ts = np.arange(0, n / fs, 1 / SIM_FS)
    s = wave(rng, ts - onset)
    acc_f = lfilter(*biquad_lowpass(20.0, SIM_FS), amp * s)
    gyr_f = lfilter(*biquad_lowpass(46.0, SIM_FS), gyro_amp * s)
    idx = np.clip(np.round(np.arange(n) / fs * SIM_FS).astype(int), 0, len(ts) - 1)
    y = x.astype(np.float64).copy()
    y[:, :3] += np.outer(acc_f[idx], d)
    y[:, 3:] += np.outer(gyr_f[idx], w_axis)
    return y.astype(np.float32)


FAMILIES: Dict[str, Callable] = {"sawtooth": wave_sawtooth, "triangle": wave_triangle, "double_hit": wave_double_hit,
                                 "long_bump_40_100ms": wave_long_bump, "multimode_ringing": wave_multimode_ring,
                                 "asymmetric_fast_rise_exp_decay": wave_asymmetric}


def rates(model: JuryOnnx, xs: np.ndarray) -> Dict[str, object]:
    pred = model.proba(xs).argmax(1)
    imp = model.classes.index("impact_or_shock")
    nrm = model.classes.index("normal")
    return {"impact": prop(int((pred == imp).sum()), len(pred)), "any_anomaly": prop(int((pred != nrm).sum()), len(pred))}


def a50_of(sweep):
    amps = np.array(SWEEP_G)
    det = np.array([sweep[str(a)]["impact"]["p"] for a in SWEEP_G])
    if det[0] >= 0.5:
        return f"<= {SWEEP_G[0]}"
    for k in range(1, len(amps)):
        if det[k - 1] < 0.5 <= det[k]:
            return round(float(amps[k - 1] + (0.5 - det[k - 1]) * (amps[k] - amps[k - 1]) / (det[k] - det[k - 1])), 3)
    return f"> {SWEEP_G[-1]}"


def verdict(p: float) -> str:
    return "generalises" if p >= 0.90 else ("generator_specific" if p < 0.50 else "partial")


def main() -> int:
    t_start = time.time()
    d = np.load(DATA_375 / "val.npz", allow_pickle=False)
    x, y, g = d["x"], d["y"], d["g"]
    assert_no_test(g)
    real = np.where(y != 2)[0]
    fs = 375.0
    model = JuryOnnx()
    res = {"protocol": "docs/adr/0020-in-domain-statistical-rigour.md (d)", "git_commit": git_commit(),
           "model": {"onnx_sha256": model.onnx_sha256, "model_version": model.manifest.model_version, "backend": "cpu"},
           "base": "real validation windows: " + ", ".join(sorted(set(g[real].tolist()))),
           "n_per_cell": N_PER_CELL, "detection": "argmax == impact_or_shock", "families": {}}

    def base_idx(seed):
        return np.random.default_rng(seed).choice(real, size=N_PER_CELL, replace=False)

    # 1. reference (the training generator itself)
    rng = np.random.default_rng(3000)
    xs = np.stack([inject_impact(x[j], rng, fs)[0] for j in base_idx(3000)])
    res["families"]["reference_inject_impact_1.5_8g"] = rates(model, xs)
    # 2. amplitude sweep (in-family half-sine + ringing, fixed amplitude). Primary: gyro transient drawn exactly as
    #    in the training generator (0.3-3 rad/s, independent of amplitude). Secondary (not pre-registered, added
    #    for interpretation): gyro transient scaled with the accel amplitude.
    for key, scale in (("amplitude_sweep_g", False), ("amplitude_sweep_g_gyro_scaled", True)):
        sweep = {}
        for i, a in enumerate(SWEEP_G):
            rng = np.random.default_rng(3001 + i)
            xs = np.stack([inject_wave(x[j], rng, fs, wave_halfsine_ring, amp_g=a, scale_gyro=scale)
                           for j in base_idx(3001 + i)])
            sweep[str(a)] = rates(model, xs)
            print(f"{key} {a} g: {sweep[str(a)]['impact']['p']}", flush=True)
        res[key] = sweep
        res[key.replace("amplitude_sweep_g", "amplitude_50pct_detection_g")] = a50_of(sweep)
    res["amplitude_sweep_note"] = ("primary sweep keeps the generator's gyro transient (0.3-3 rad/s) at every "
                                   "amplitude; the _gyro_scaled variant (not pre-registered) scales it by amp/4.75 g")
    # 3. out-of-family shapes
    for i, (name, fn) in enumerate(FAMILIES.items()):
        seed = 3100 + i
        rng = np.random.default_rng(seed)
        xs = np.stack([inject_wave(x[j], rng, fs, fn) for j in base_idx(seed)])
        r = rates(model, xs)
        r["verdict"] = verdict(r["impact"]["p"])
        res["families"][name] = r
        print(f"{name}: impact {r['impact']['p']} any {r['any_anomaly']['p']} -> {r['verdict']}", flush=True)
    # 4. false 'impact' on real, unmodified windows
    pred = model.proba(x[real]).argmax(1)
    yr = y[real]
    imp = model.classes.index("impact_or_shock")
    res["false_impact_on_real"] = {
        "normal_windows": prop(int((pred[yr == 0] == imp).sum()), int((yr == 0).sum())),
        "vibration_windows": prop(int((pred[yr == 1] == imp).sum()), int((yr == 1).sum()))}
    res["interpretation_rule"] = ">= 0.90 generalises; < 0.50 generator_specific; otherwise partial (ADR-0020)"
    res["seconds"] = round(time.time() - t_start, 1)
    p = write_json("darbe_stres.json", res)
    print("wrote", p, "a50:", res["amplitude_50pct_detection_g"], res["amplitude_50pct_detection_g_gyro_scaled"],
          res["false_impact_on_real"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
