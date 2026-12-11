"""ICM-20948 DLPF sweep on VALIDATION windows (ADR-0020 (f); off-board part of SCI-10).

python -m training.dlpf_sweep   # -> benchmarks/dogrulama_2026-12-12/dlpf_taramasi.json

Chain per window (frozen jury model, CPU FP32): 375 Hz -> 1125 Hz polyphase upsampling; ICM-20948 datasheet white
noise (accel 230 ug/sqrt(Hz), gyro 0.015 dps/sqrt(Hz)) added at 1125 Hz; DLPF approximated by a 2nd-order
Butterworth at the datasheet 3 dB bandwidth (the on-chip filter type is not documented); decimation by 3
(ODR 375 Hz); quantisation to the +-8 g / +-2000 dps LSB. "Bypass" = no DLPF at 1125 Hz, either plain decimation
(aliasing) or a software anti-alias FIR before decimation.

Known limit: UAV-FD is already low-passed on the flight controller (20 Hz accel / 46 Hz gyro), so wider settings
cannot add high-frequency vibration content that is absent from the data; the sweep measures the added
attenuation / phase / noise / aliasing only.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from training.rigour_common import (DATA_375, JuryOnnx, assert_no_test, git_commit, macro_f1, prop,  # noqa: E402
                                    real_f1_2class, write_json)

G0 = 9.80665
FS, FS_INT = 375.0, 1125.0
ACC_NOISE = 230e-6 * G0  # m/s^2 / sqrt(Hz)
GYRO_NOISE = np.deg2rad(0.015)  # rad/s / sqrt(Hz)
ACC_LSB = 8 * G0 / 32768.0
GYRO_LSB = np.deg2rad(2000.0) / 32768.0
# ICM-20948 datasheet DLPF 3 dB bandwidths by DLPFCFG index 0..7 (Hz)
ACC_BW = (246.0, 246.0, 111.4, 50.4, 23.9, 11.5, 5.7, 473.0)
GYRO_BW = (196.6, 151.8, 119.5, 51.2, 23.9, 11.6, 5.7, 361.4)
NOISE_SEED = 7


def chain(x: np.ndarray, acc_bw, gyro_bw, rng, mode: str = "dlpf") -> np.ndarray:
    """x[B,128,6] at 375 Hz -> emulated ICM-20948 output at 375 Hz."""
    from scipy.signal import butter, decimate, lfilter, lfilter_zi, resample_poly

    B, N, _ = x.shape
    up = resample_poly(x.astype(np.float64), 3, 1, axis=1)  # [B, 3N, 6] at 1125 Hz
    nyq = FS_INT / 2
    up[..., :3] += rng.normal(0, ACC_NOISE * np.sqrt(nyq), up[..., :3].shape)
    up[..., 3:] += rng.normal(0, GYRO_NOISE * np.sqrt(nyq), up[..., 3:].shape)
    if mode == "dlpf":
        for sl, bw in ((slice(0, 3), acc_bw), (slice(3, 6), gyro_bw)):
            b, a = butter(2, min(bw, 0.99 * nyq) / nyq)
            zi = lfilter_zi(b, a)
            seg = up[..., sl]
            z0 = zi[None, :, None] * seg[:, 0:1, :]  # steady-state start (no step transient from the DC level)
            up[..., sl], _ = lfilter(b, a, seg, axis=1, zi=z0)
        y = up[:, ::3]
    elif mode == "bypass_naive":
        y = up[:, ::3]
    elif mode == "bypass_fir":
        y = decimate(up, 3, ftype="fir", axis=1, zero_phase=True)
    else:
        raise ValueError(mode)
    y = y[:, :N].copy()
    y[..., :3] = np.round(y[..., :3] / ACC_LSB) * ACC_LSB
    y[..., 3:] = np.round(y[..., 3:] / GYRO_LSB) * GYRO_LSB
    return y.astype(np.float32)


def chain_replace(x: np.ndarray, acc_bw, gyro_bw, rng) -> np.ndarray:
    """Equalise the training filter away and apply the DLPF instead (same noise / decimation / quantisation)."""
    from scipy.signal import bilinear, lfilter, lfilter_zi, resample_poly

    B, N, _ = x.shape
    up = resample_poly(x.astype(np.float64), 3, 1, axis=1)
    nyq = FS_INT / 2
    for sl, bw, train_bw in ((slice(0, 3), acc_bw, 20.0), (slice(3, 6), gyro_bw, 46.0)):
        w1 = 2 * FS_INT * np.tan(np.pi * bw / FS_INT)  # pre-warped analog corners
        w0 = 2 * FS_INT * np.tan(np.pi * train_bw / FS_INT)
        num = np.array([1.0, np.sqrt(2) * w0, w0 * w0]) * (w1 * w1) / (w0 * w0)
        den = np.array([1.0, np.sqrt(2) * w1, w1 * w1])
        b, a = bilinear(num, den, FS_INT)
        zi = lfilter_zi(b, a)
        seg = up[..., sl]
        up[..., sl], _ = lfilter(b, a, seg, axis=1, zi=zi[None, :, None] * seg[:, 0:1, :])
    up[..., :3] += lfilt_noise(rng, up[..., :3].shape, ACC_NOISE * np.sqrt(nyq), acc_bw)
    up[..., 3:] += lfilt_noise(rng, up[..., 3:].shape, GYRO_NOISE * np.sqrt(nyq), gyro_bw)
    y = up[:, ::3][:, :N].copy()
    y[..., :3] = np.round(y[..., :3] / ACC_LSB) * ACC_LSB
    y[..., 3:] = np.round(y[..., 3:] / GYRO_LSB) * GYRO_LSB
    return y.astype(np.float32)


def lfilt_noise(rng, shape, sigma, bw):
    from scipy.signal import butter, lfilter

    b, a = butter(2, bw / (FS_INT / 2))
    return lfilter(b, a, rng.normal(0, sigma, shape), axis=1)


def scores(model: JuryOnnx, x, y):
    pred = model.proba(x).argmax(1)
    real = y != 2
    return {"macro_f1_3class": round(macro_f1(y, pred), 4), "real_macro_f1": round(macro_f1(y[real], pred[real]), 4),
            "real_macro_f1_2class": round(real_f1_2class(y[real], pred[real]), 4),
            "recall": {c: prop(int((pred[y == k] == k).sum()), int((y == k).sum())) for k, c in enumerate(model.classes)},
            "real_windows_called_impact": int((pred[real] == 2).sum())}


def main() -> int:
    t0 = time.time()
    d = np.load(DATA_375 / "val.npz", allow_pickle=False)
    x, y, g = d["x"], d["y"], d["g"]
    assert_no_test(g)
    model = JuryOnnx()
    res = {"protocol": "docs/adr/0020-in-domain-statistical-rigour.md (f)", "git_commit": git_commit(),
           "model": {"onnx_sha256": model.onnx_sha256, "model_version": model.manifest.model_version, "backend": "cpu"},
           "data": f"validation split, all {len(y)} windows (real + semi-synthetic impacts)",
           "dlpf_model": "2nd-order Butterworth at the datasheet 3 dB bandwidth (approximation)",
           "noise": {"accel_ug_rthz": 230.0, "gyro_dps_rthz": 0.015, "seed": NOISE_SEED},
           "settings": {}}
    ref = scores(model, x, y)
    res["reference_no_chain"] = ref
    cases = [(f"DLPFCFG{i}", ACC_BW[i], GYRO_BW[i], "dlpf") for i in range(8)]
    cases += [("current_acc23.9_gyro51.2", 23.9, 51.2, "dlpf"), ("bypass_1125_naive_decimation", None, None,
                                                                 "bypass_naive"),
              ("bypass_1125_software_fir", None, None, "bypass_fir")]
    for name, ab, gb, mode in cases:
        rng = np.random.default_rng(NOISE_SEED)
        xe = chain(x, ab, gb, rng, mode)
        s = scores(model, xe, y)
        s.update({"accel_bw_hz": ab, "gyro_bw_hz": gb, "mode": mode,
                  "delta_real_f1_vs_reference": round(s["real_macro_f1"] - ref["real_macro_f1"], 4),
                  "delta_real_f1_2class_vs_reference": round(s["real_macro_f1_2class"] - ref["real_macro_f1_2class"], 4)})
        s["verdict"] = "risky" if s["delta_real_f1_vs_reference"] < -0.05 else "ok"
        res["settings"][name] = s
        print(f"{name:32s} F1 {s['macro_f1_3class']:.4f} real {s['real_macro_f1']:.4f} "
              f"real2 {s['real_macro_f1_2class']:.4f} "
              f"(delta {s['delta_real_f1_vs_reference']:+.4f}) {s['verdict']}", flush=True)
    # ---- additional, NOT pre-registered: replace (rather than cascade) the training-chain filter. UAV-FD already
    # passed a 2nd-order 20 Hz (accel) / 46 Hz (gyro) low-pass; cascading the DLPF on top double-filters. Here
    # the window is equalised by H_dlpf(f) / H_train(f) (both 2nd-order Butterworth, bilinear at 1125 Hz), which
    # emulates "board DLPF instead of the flight-controller filter". Only for settings with bandwidth <= ~2.6x the
    # training corner (larger ratios would mainly amplify noise that the data do not contain as signal).
    rep = {}
    for name, ab, gb in (("current_acc23.9_gyro51.2", 23.9, 51.2), ("DLPFCFG4", 23.9, 23.9),
                         ("DLPFCFG5", 11.5, 11.6), ("DLPFCFG6", 5.7, 5.7)):
        rng = np.random.default_rng(NOISE_SEED)
        xe = chain_replace(x, ab, gb, rng)
        s = scores(model, xe, y)
        s.update({"accel_bw_hz": ab, "gyro_bw_hz": gb,
                  "delta_real_f1_vs_reference": round(s["real_macro_f1"] - ref["real_macro_f1"], 4),
                  "delta_real_f1_2class_vs_reference": round(s["real_macro_f1_2class"] - ref["real_macro_f1_2class"], 4)})
        rep[name] = s
        print(f"[replace] {name:24s} F1 {s['macro_f1_3class']:.4f} real {s['real_macro_f1']:.4f} "
              f"real2 {s['real_macro_f1_2class']:.4f}", flush=True)
    res["additional_not_preregistered_replace_training_filter"] = rep
    res["interpretation_rule"] = "real-data F1 drop > 0.05 vs reference -> risky (ADR-0020)"
    res["limitation"] = ("UAV-FD is already filtered at 20/46 Hz; settings wider than that cannot reproduce real "
                         "high-frequency vibration content, only noise/aliasing.")
    res["seconds"] = round(time.time() - t0, 1)
    print("wrote", write_json("dlpf_taramasi.json", res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
