"""UAV-FD -> windowed, flight-grouped train/val/test arrays + the competition test set.

Dataset: UAV-FD (Baldini et al., ICUAS 2023), Zenodo 10.5281/zenodo.7648996, CC BY 4.0.
Real hexarotor (ArduPilot), 18 flights: NO_FAULT1..6, FAULT_M{1..6}_{5,10} (chipped propeller blade on
motor m, 5% / 10%). IMU messages: ~387 Hz, irregular, already low-pass filtered on board
(INS_ACCEL_FILTER=20 Hz, INS_GYRO_FILTER=46 Hz), units m/s^2 and rad/s, body frame FRD.

Pipeline (deterministic; see docs/DATASET_CARD.md):
 1. per flight, per IMU instance: airborne segment = median ESC RPM > rpm_threshold, minus margins
 2. anti-aliased resampling to `sample_rate_hz` on a uniform grid
 3. windows of `window` samples (train/val stride `stride`; test stride `test_stride`, IMU 0 only)
 4. FLIGHT-level split (fixed, pre-registered before any model training): no flight contributes to
    more than one split; all IMU instances of a flight share its split
 5. normalization stats from train only
 6. semi-synthetic impact/shock windows: a physically-shaped shock pulse (half-sine, filtered with the
    same on-board LPF bandwidths) injected into real windows of the SAME split, with fixed seeds

python -m training.prepare_data --config training/configs/dataset.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tiny_aero.io_csv import write_imu_csv  # noqa: E402
from tiny_aero.preprocessing import resample_uniform  # noqa: E402

G0 = 9.80665
FLIGHTS = [f"NO_FAULT{i}" for i in range(1, 7)] + [f"FAULT_M{m}_{s}" for m in range(1, 7) for s in (5, 10)]
RAW_MANIFEST = ROOT / "training" / "configs" / "uavfd_files.json"


def verify_raw_files(raw: Path, flights: List[str], manifest: Path = RAW_MANIFEST) -> None:
    """Check raw .mat files against the committed size/md5/sha256 list BEFORE any loadmat (REP-02).

    Verification only: it reads the bytes and raises on mismatch; it never changes any output.
    """
    expected = {e["name"]: e for e in json.loads(manifest.read_text(encoding="utf-8"))["files"]}
    bad = []
    for f in flights:
        name = f"{f}.mat"
        e = expected.get(name)
        p = raw / name
        if e is None:
            bad.append(f"{name}: not in {manifest.name}")
            continue
        if not p.is_file():
            bad.append(f"{name}: missing")
            continue
        md5, sha, n = hashlib.md5(), hashlib.sha256(), 0
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                md5.update(chunk)
                sha.update(chunk)
                n += len(chunk)
        if n != e["bytes"] or md5.hexdigest() != e["md5"] or sha.hexdigest() != e["sha256"]:
            bad.append(f"{name}: checksum/size mismatch")
    if bad:
        raise SystemExit("raw UAV-FD verification failed (" + manifest.name + "):\n  " + "\n  ".join(bad))
    print(f"raw UAV-FD verified: {len(flights)} files match {manifest.name}", flush=True)


# --------------------------------------------------------------------------- loading


def load_flight(path: Path, imu_ids=(0, 1, 2), rpm_threshold=3000.0, margin_s=3.0):
    import scipy.io as sio

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = sio.loadmat(path, squeeze_me=True, variable_names=["IMU_label", "ESC_label", "IMU_0", "IMU_1", "IMU_2",
                                                                "ESC_0", "ESC_1", "ESC_2", "ESC_3", "ESC_4", "ESC_5"])
    lab = list(m["IMU_label"])
    elab = list(m["ESC_label"])
    # airborne mask from ESC RPM (median over the 6 motors on a common grid)
    esc_t, esc_rpm = [], []
    for k in range(6):
        e = m.get(f"ESC_{k}")
        if e is None or np.ndim(e) != 2:
            continue
        esc_t.append(e[:, elab.index("TimeUS")] * 1e-6)
        esc_rpm.append(e[:, elab.index("RPM")])
    out = {}
    for i in imu_ids:
        x = m.get(f"IMU_{i}")
        if x is None or np.ndim(x) != 2:
            continue
        t = x[:, lab.index("TimeUS")] * 1e-6
        acc = x[:, [lab.index(c) for c in ("AccX", "AccY", "AccZ")]]
        gyr = x[:, [lab.index(c) for c in ("GyrX", "GyrY", "GyrZ")]]
        rpm = np.median(np.stack([np.interp(t, et, er, left=0, right=0) for et, er in zip(esc_t, esc_rpm)]), axis=0)
        air = rpm > rpm_threshold
        if not air.any():
            continue
        t0, t1 = t[air][0] + margin_s, t[air][-1] - margin_s
        sel = (t >= t0) & (t <= t1) & air
        out[i] = (t[sel], np.concatenate([acc[sel], gyr[sel]], axis=1).astype(np.float64))
    return out


def contiguous_segments(t: np.ndarray, max_gap: float) -> List[slice]:
    breaks = np.where(np.diff(t) > max_gap)[0]
    starts = np.concatenate([[0], breaks + 1])
    ends = np.concatenate([breaks + 1, [len(t)]])
    return [slice(s, e) for s, e in zip(starts, ends)]


def windows_from_flight(data, fs: float, window: int, stride: int) -> Tuple[np.ndarray, List[Dict]]:
    xs, meta = [], []
    for imu, (t, x) in data.items():
        for seg in contiguous_segments(t, max_gap=0.05):
            if t[seg][-1] - t[seg][0] < window / fs:
                continue
            tg, xg = resample_uniform(t[seg], x[seg], fs)
            for s in range(0, len(xg) - window + 1, stride):
                xs.append(xg[s : s + window])
                meta.append({"imu": int(imu), "t0": float(tg[s])})
    return (np.stack(xs).astype(np.float32) if xs else np.zeros((0, window, 6), np.float32)), meta


# --------------------------------------------------------------------------- semi-synthetic impact


def biquad_lowpass(fc: float, fs: float):
    """2nd-order Butterworth low-pass (bilinear transform) -> (b, a)."""
    k = np.tan(np.pi * fc / fs)
    q = 1 / np.sqrt(2)
    norm = 1 / (1 + k / q + k * k)
    b = np.array([k * k * norm, 2 * k * k * norm, k * k * norm])
    a = np.array([1.0, 2 * (k * k - 1) * norm, (1 - k / q + k * k) * norm])
    return b, a


def lfilter(b, a, x):
    try:
        from scipy.signal import lfilter as _lf

        return _lf(b, a, x)
    except ImportError:  # pure-numpy fallback (slow, identical result)
        pass
    y = np.zeros_like(x)
    for n in range(len(x)):
        y[n] = b[0] * x[n] + (b[1] * x[n - 1] if n >= 1 else 0) + (b[2] * x[n - 2] if n >= 2 else 0) \
            - (a[1] * y[n - 1] if n >= 1 else 0) - (a[2] * y[n - 2] if n >= 2 else 0)
    return y


def inject_impact(x: np.ndarray, rng: np.random.Generator, fs: float, sim_fs: float = 1000.0) -> Tuple[np.ndarray, Dict]:
    """Add a filtered half-sine shock to a real window (accel + coupled gyro transient).

    Pulse simulated at 1 kHz, low-passed with the on-board bandwidths (accel 20 Hz, gyro 46 Hz),
    then sampled at `fs`. Amplitude 1.5-8 g, duration 3-25 ms, random direction, random onset in the
    middle 70% of the window, optional decaying 15-40 Hz structural ringing.
    """
    n = len(x)
    dur = rng.uniform(0.003, 0.025)
    amp = rng.uniform(1.5, 8.0) * G0
    onset = rng.uniform(0.15, 0.85) * n / fs
    d = rng.normal(size=3)
    d /= np.linalg.norm(d)
    w_axis = rng.normal(size=3)
    w_axis /= np.linalg.norm(w_axis)
    gyro_amp = rng.uniform(0.3, 3.0)  # rad/s peak angular-rate transient
    ring_f = rng.uniform(15, 40)
    ring_tau = rng.uniform(0.02, 0.12)
    ring_amp = rng.uniform(0.0, 0.4)
    T = n / fs
    ts = np.arange(0, T, 1 / sim_fs)
    tau = ts - onset
    pulse = np.where((tau >= 0) & (tau < dur), np.sin(np.pi * np.clip(tau, 0, dur) / dur), 0.0)
    ring = np.where(tau >= dur, np.exp(-(tau - dur) / ring_tau) * np.sin(2 * np.pi * ring_f * (tau - dur)), 0.0)
    acc_sig = amp * (pulse + ring_amp * ring)
    gyr_sig = gyro_amp * (pulse + ring_amp * ring)
    acc_f = lfilter(*biquad_lowpass(20.0, sim_fs), acc_sig)
    gyr_f = lfilter(*biquad_lowpass(46.0, sim_fs), gyr_sig)
    idx = np.clip(np.round(np.arange(n) / fs * sim_fs).astype(int), 0, len(ts) - 1)
    y = x.astype(np.float64).copy()
    y[:, :3] += np.outer(acc_f[idx], d)
    y[:, 3:] += np.outer(gyr_f[idx], w_axis)
    params = {"dur_ms": dur * 1e3, "amp_g": amp / G0, "onset_s": onset, "gyro_amp": gyro_amp,
              "ring_hz": ring_f, "ring_amp": ring_amp}
    return y.astype(np.float32), params


# --------------------------------------------------------------------------- main


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def array_hash(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "training/configs/dataset_375hz.json")
    ap.add_argument("--force", action="store_true", help="allow overwriting a test set with a different rate")
    ap.add_argument("--export-test-set", action="store_true", help="(re)write test-seti/ from the test split")
    ap.add_argument("--skip-raw-verify", action="store_true",
                    help="do not check raw .mat files against training/configs/uavfd_files.json (not recommended)")
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    raw = Path(cfg["raw_dir"]).expanduser()
    out = Path(cfg["out_dir"]).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    fs, W = float(cfg["sample_rate_hz"]), int(cfg["window"])
    classes = cfg["classes"]
    split_of = {f: s for s, fl in cfg["split"].items() for f in fl}
    assert sorted(split_of) == sorted(FLIGHTS), "every flight must be assigned to exactly one split"
    if not a.skip_raw_verify:
        verify_raw_files(raw, FLIGHTS)

    per_split: Dict[str, Dict[str, list]] = {s: {"x": [], "y": [], "g": [], "meta": []} for s in ("train", "val", "test")}
    flight_stats = {}
    for f in FLIGHTS:
        s = split_of[f]
        data = load_flight(raw / f"{f}.mat", rpm_threshold=cfg["rpm_threshold"], margin_s=cfg["airborne_margin_s"])
        if s == "test":
            data = {k: v for k, v in data.items() if k in cfg["test_imu_ids"]}
        stride = int(cfg.get("test_stride", W)) if s == "test" else int(cfg["stride"])
        xw, meta = windows_from_flight(data, fs, W, stride)
        label = classes.index("normal") if f.startswith("NO_FAULT") else classes.index("abnormal_vibration")
        per_split[s]["x"].append(xw)
        per_split[s]["y"] += [label] * len(xw)
        per_split[s]["g"] += [f] * len(xw)
        per_split[s]["meta"] += [{**mm, "flight": f} for mm in meta]
        flight_stats[f] = {"split": s, "windows": len(xw),
                           "airborne_s": float(sum(v[0][-1] - v[0][0] for v in data.values()) / max(len(data), 1))}
        print(f"{f:14s} {s:5s} windows={len(xw)}", flush=True)

    arrays = {}
    for s, d in per_split.items():
        x = np.concatenate(d["x"])
        arrays[s] = {"x": x, "y": np.asarray(d["y"], np.int64), "g": np.asarray(d["g"]), "meta": d["meta"]}

    # leakage guards
    for s1 in arrays:
        for s2 in arrays:
            if s1 < s2:
                inter = set(arrays[s1]["g"]) & set(arrays[s2]["g"])
                assert not inter, f"flight leakage between {s1} and {s2}: {inter}"

    xtr = arrays["train"]["x"].reshape(-1, 6)
    mean = xtr.mean(axis=0).astype(np.float64)
    std = xtr.std(axis=0).astype(np.float64)
    std = np.maximum(std, 1e-3)

    # fixed semi-synthetic impact windows for val/test (train impacts are generated on the fly)
    impact_idx = classes.index("impact_or_shock")
    for s, seed in (("val", cfg["seeds"]["val_impact"]), ("test", cfg["seeds"]["test_impact"])):
        rng = np.random.default_rng(seed)
        base = arrays[s]
        n_imp = int(cfg["impact_fraction"] * len(base["x"]) / (1 - cfg["impact_fraction"]))
        src = rng.choice(len(base["x"]), size=n_imp, replace=n_imp > len(base["x"]))
        xi, mi = [], []
        for j in src:
            y, p = inject_impact(base["x"][j], rng, fs)
            xi.append(y)
            mi.append({**base["meta"][j], "base_label": classes[int(base["y"][j])], "impact": p})
        base["x"] = np.concatenate([base["x"], np.stack(xi)])
        base["y"] = np.concatenate([base["y"], np.full(n_imp, impact_idx)])
        base["g"] = np.concatenate([base["g"], base["g"][src]])
        base["meta"] = base["meta"] + mi

    manifest = {"dataset": "UAV-FD", "doi": "10.5281/zenodo.7648996", "license": "CC-BY-4.0", "config": cfg,
                "classes": classes, "norm_mean": mean.tolist(), "norm_std": std.tolist(), "flights": flight_stats,
                "splits": {}}
    for s, d in arrays.items():
        np.savez_compressed(out / f"{s}.npz", x=d["x"], y=d["y"], g=d["g"])
        (out / f"{s}_meta.json").write_text(json.dumps(d["meta"]))
        counts = {classes[k]: int((d["y"] == k).sum()) for k in range(len(classes))}
        manifest["splits"][s] = {"n": int(len(d["y"])), "counts": counts, "flights": sorted(set(d["g"].tolist())),
                                 "sha256": array_hash(d["x"], d["y"])}
        print(s, counts)
    (out / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("manifest:", out / "dataset_manifest.json")

    if a.export_test_set:
        existing = ROOT / "test-seti" / "etiketler.csv"
        if existing.is_file() and not a.force:
            rates = {line.split(",")[5] for line in existing.read_text().splitlines()[1:] if line}
            if rates and rates != {str(int(fs))}:
                raise SystemExit(f"refusing to overwrite the {sorted(rates)} Hz test set with {fs} Hz (use --force)")
        export_test_set(arrays["test"], classes, fs, cfg, ROOT / "test-seti")


def export_test_set(test, classes, fs, cfg, dest: Path) -> None:
    """Pre-registered, label-stratified random subsample (seeded) -> test-seti/ CSV files."""
    rng = np.random.default_rng(cfg["seeds"]["test_subsample"])
    per_class = int(cfg["test_set_per_class"])
    chosen = []
    for k in range(len(classes)):
        idx = np.where(test["y"] == k)[0]
        take = min(per_class, len(idx))
        chosen += sorted(rng.choice(idx, size=take, replace=False).tolist())
    rng.shuffle(chosen)
    samples = dest / "ornekler"
    if samples.exists():
        for p in samples.glob("*.csv"):
            p.unlink()
    samples.mkdir(parents=True, exist_ok=True)
    (dest / "siniflar.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")
    rows = ["dosya_adi,sinif_no,sinif,grup,kaynak,ornekleme_hz,sha256"]
    t = np.arange(cfg["window"]) / fs
    prov = []
    for n, j in enumerate(chosen, start=1):
        name = f"ornek_{n:04d}.csv"
        write_imu_csv(samples / name, t, test["x"][j])
        y = int(test["y"][j])
        kaynak = "uavfd-gercek" if classes[y] != "impact_or_shock" else "uavfd-gercek+sentetik-darbe"
        flight = str(test["g"][j]).lower().replace("_", "-")
        rows.append(f"{name},{y},{classes[y]},{flight},{kaynak},{int(fs)},{sha256_bytes((samples / name).read_bytes())}")
        prov.append({"dosya_adi": name, **test["meta"][j]})
    (dest / "etiketler.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (dest / "kaynak_bilgisi.json").write_text(json.dumps(prov, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"test-seti: {len(chosen)} samples written to {dest}")


if __name__ == "__main__":
    main()
