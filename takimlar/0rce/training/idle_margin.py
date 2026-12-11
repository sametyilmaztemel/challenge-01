"""Idle gate vs classifier margin map under synthetic rack-fan vibration (ADR-0020 (g); off-board part of SCI-07).

python -m training.idle_margin   # -> benchmarks/dogrulama_2026-12-12/bosta_kapisi_marj.json

SYNTHETIC still board: gravity on +z, ICM-20948 datasheet white noise, current DLPF (accel 23.9 Hz / gyro 51.2 Hz,
2nd-order Butterworth approximation), 375 Hz. A rack fan adds an in-plane sinusoid (random direction) of frequency f
and pre-DLPF amplitude a, with gyro coupling a x 0.0167 rad/s per m/s^2 (ratio of validate_baseline.desk_stream).
Per cell: 25 s stream, windows of 128 every 32 samples; the manifest idle gate and the frozen jury model (CPU FP32).
The output is the pre-written expected-outcome table for the remote session (not a board measurement).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tiny_aero.preprocessing import is_idle  # noqa: E402
from training.prepare_data import biquad_lowpass, lfilter  # noqa: E402
from training.rigour_common import JuryOnnx, git_commit, write_json  # noqa: E402

G0 = 9.80665
FS = 375.0
WINDOW, STRIDE = 128, 32
ACC_NOISE = 230e-6 * G0
GYRO_NOISE = np.deg2rad(0.015)
ACC_BW, GYRO_BW = 23.9, 51.2
FREQS = (25, 30, 35, 40, 45, 50, 55, 60)
AMPS = (0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2)
GYRO_COUPLING = 0.005 / 0.3
DURATION_S = 25.0
WARMUP_S = 1.0


def still_board_stream(f: float, a: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int((DURATION_S + WARMUP_S) * FS)
    t = np.arange(n) / FS
    phi = 2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)
    th = rng.uniform(0, 2 * np.pi)
    s = a * np.sin(phi)
    x = np.zeros((n, 6))
    x[:, 0] = s * np.cos(th)
    x[:, 1] = s * np.sin(th)
    x[:, 2] = G0
    gs = GYRO_COUPLING * a * np.cos(phi)
    x[:, 3] = gs * np.sin(th)
    x[:, 4] = -gs * np.cos(th)
    x[:, :3] += rng.normal(0, ACC_NOISE * np.sqrt(FS / 2), (n, 3))
    x[:, 3:] += rng.normal(0, GYRO_NOISE * np.sqrt(FS / 2), (n, 3))
    ba, aa = biquad_lowpass(ACC_BW, FS)
    bg, ag = biquad_lowpass(GYRO_BW, FS)
    for c in range(3):
        x[:, c] = G0 * (c == 2) + lfilter(ba, aa, x[:, c] - G0 * (c == 2))
        x[:, c + 3] = lfilter(bg, ag, x[:, c + 3])
    return x[int(WARMUP_S * FS):].astype(np.float32)


def expected_state(idle_frac: float, anomaly_frac_nonidle) -> str:
    if idle_frac >= 0.95:
        return "NORMAL (idle)"
    if anomaly_frac_nonidle is not None and anomaly_frac_nonidle >= 0.5:
        return "ANOMALY risk"
    return "mixed"


def main() -> int:
    t0 = time.time()
    model = JuryOnnx()
    gate = model.manifest.idle_gate
    nrm = model.classes.index("normal")
    cells, table = [], {}
    k = 0
    for f in FREQS:
        row = {}
        for a in AMPS:
            x = still_board_stream(f, a, seed=k)
            k += 1
            starts = np.arange(0, len(x) - WINDOW + 1, STRIDE)
            xs = np.stack([x[s:s + WINDOW] for s in starts])
            idle = np.array([is_idle(w, gate) for w in xs])
            pred = model.proba(xs).argmax(1)
            non = ~idle
            dist = {c: round(float((pred[non] == i).mean()), 4) if non.any() else None for i, c in enumerate(model.classes)}
            dist_all = {c: round(float((pred == i).mean()), 4) for i, c in enumerate(model.classes)}
            an = float((pred[non] != nrm).mean()) if non.any() else None
            st = expected_state(float(idle.mean()), an)
            cells.append({"fan_hz": f, "acc_amp_m_s2_pre_dlpf": a, "windows": int(len(xs)),
                          "idle_fraction": round(float(idle.mean()), 4),
                          "classifier_on_non_idle": dist, "classifier_on_all_windows": dist_all,
                          "expected_state": st})
            row[str(a)] = st
        table[str(f)] = row
        brk = next((c["acc_amp_m_s2_pre_dlpf"] for c in cells if c["fan_hz"] == f and c["idle_fraction"] < 0.95), None)
        print(f"{f} Hz: gate breaks at a = {brk} m/s^2 | {row}", flush=True)
    breaks = {str(f): next((c["acc_amp_m_s2_pre_dlpf"] for c in cells if c["fan_hz"] == f and c["idle_fraction"] < 0.95),
                           None) for f in FREQS}
    res = {"protocol": "docs/adr/0020-in-domain-statistical-rigour.md (g)", "git_commit": git_commit(),
           "synthetic": True, "not_a_board_measurement": True,
           "model": {"onnx_sha256": model.onnx_sha256, "model_version": model.manifest.model_version, "backend": "cpu"},
           "idle_gate": gate, "dlpf": {"accel_hz": ACC_BW, "gyro_hz": GYRO_BW},
           "noise": {"accel_ug_rthz": 230.0, "gyro_dps_rthz": 0.015}, "gyro_coupling_rad_s_per_m_s2": GYRO_COUPLING,
           "rule": "idle_fraction >= 0.95 -> NORMAL (idle); else >= 50% of non-idle windows anomaly -> ANOMALY risk; "
                   "else mixed (ADR-0020)",
           "expected_outcome_table": table, "smallest_amp_where_gate_breaks": breaks, "cells": cells,
           "seconds": round(time.time() - t0, 1)}
    print("wrote", write_json("bosta_kapisi_marj.json", res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
