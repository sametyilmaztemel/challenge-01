"""Sensor-chain-matched external validation and label-free adaptation on DronePropA
(pre-registered: docs/adr/0019-external-validation-matched-chain.md).

python -m training.external.eval_dronepropa_v2 --check   # raw-signal sanity only (healthy files; no model output)
python -m training.external.eval_dronepropa_v2           # ONE run on SP2 (confirmation) + SP1 (secondary)

Chains: raw (ADR-0018: 1 kHz -> 375 Hz), matched (2nd-order Butterworth 20 Hz accel / 46 Hz gyro at 1 kHz,
causal, BEFORE resampling), native (unfiltered 1 kHz windows, learn-and-monitor only).
A (frozen classifier): A1 raw/manifest, A2 matched/manifest, A3 raw/AdaBN-style, A4 matched/AdaBN-style.
B (learn-and-monitor): B1 bands375 raw R1, B2 bands375 raw LORO, B3 bands375 matched LORO,
   B4 bands_native R1, B5 bands_native LORO.
IMU unit 1 is primary, unit 2 is the replica. Nothing is trained or tuned on DronePropA.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from tiny_aero.baseline import (  # noqa: E402
    DeviceBaseline,
    apply_input_standardisation,
    bands_feature_fn,
    fit_input_standardisation,
    harmonic_ratios,
    native_bands_feature_fn,
)
from tiny_aero.inference import softmax  # noqa: E402
from tiny_aero.preprocessing import (  # noqa: E402
    ValidatorConfig,
    ac_rms,
    is_idle,
    resample_uniform,
    to_input_tensor,
    validate_window,
)
from training.external.eval_dronepropa import airborne, auroc, load  # noqa: E402  (ADR-0018 helpers, unchanged)

DATA = {2: Path("~/code/tiny-aero-data/external/dronepropa_sp2").expanduser(),
        1: Path("~/code/tiny-aero-data/external/dronepropa").expanduser()}
UAVFD_TRAIN = Path("~/code/tiny-aero-data/processed/uavfd_375hz_w128/train.npz").expanduser()
OUT = ROOT / "benchmarks" / "dis_dogrulama_dronepropa_v2.json"
FS, WIN, STRIDE = 375.0, 128, 32
NAT_FS, NAT_WIN, NAT_HOP = 1000.0, 341, 85
ACC_FC, GYRO_FC = 20.0, 46.0
K = 4
BUDGET_EPISODES_PER_S = 1.0 / 600.0  # 1 false-alarm episode per 10 min of held-out healthy flight
NAME = re.compile(r"F(?P<f>\d)_SV(?P<sv>\d)_SP(?P<sp>\d)_t(?P<t>\d)(?:_D1_R(?P<r>\d))?\.mat$")


def expected(speed: int) -> set:
    return ({f"F0_SV0_SP{speed}_t{t}_D1_R{r}.mat" for t in range(1, 6) for r in (1, 2, 3)}
            | {f"F{f}_SV{s}_SP{speed}_t{t}.mat" for f in (1, 2, 3) for s in (1, 2, 3) for t in range(1, 6)})


def meta(name: str) -> Dict[str, Optional[int]]:
    m = NAME.search(name)
    if m is None:
        raise ValueError(f"unexpected file name {name}")
    return {"fault": int(m["f"]), "severity": int(m["sv"]), "speed": int(m["sp"]), "traj": int(m["t"]),
            "rep": int(m["r"]) if m["r"] else None}


# --------------------------------------------------------------------------- sensor chain


def butter2_lowpass(x: np.ndarray, fc: float, fs: float) -> np.ndarray:
    """Causal 2nd-order Butterworth low-pass (bilinear; same coefficients as prepare_data.biquad_lowpass),
    state initialised at the first sample so the gravity step causes no transient. x[T, C] -> y[T, C]."""
    from scipy.signal import lfilter, lfilter_zi

    from training.prepare_data import biquad_lowpass

    b, a = biquad_lowpass(fc, fs)
    zi = lfilter_zi(b, a)
    x = np.asarray(x, dtype=np.float64)
    return np.stack([lfilter(b, a, x[:, c], zi=zi * x[0, c])[0] for c in range(x.shape[1])], axis=1)


def matched_chain(x: np.ndarray, fs: float) -> np.ndarray:
    """x[T,6] (acc, gyro) at fs -> ArduPilot-like filtered copy (accel 20 Hz, gyro 46 Hz)."""
    return np.concatenate([butter2_lowpass(x[:, :3], ACC_FC, fs), butter2_lowpass(x[:, 3:], GYRO_FC, fs)], axis=1)


def prepare(t: np.ndarray, acc: np.ndarray, gyr: np.ndarray, h: np.ndarray) -> Dict[str, object]:
    """Raw record -> {"raw": (tg, xg), "matched": (tg, xg), "native": x[T,6] at 1 kHz, stats}."""
    dt = np.diff(t)
    fs_src = 1.0 / float(np.median(dt))
    if abs(fs_src - NAT_FS) > 0.01 * NAT_FS:
        raise ValueError(f"expected a {NAT_FS:g} Hz record, got median {fs_src:.2f} Hz")
    x = np.concatenate([acc, gyr], axis=1).astype(np.float64)
    regularised = bool(dt.min() <= 0 or (dt.max() - dt.min()) > 0.05 / NAT_FS)
    if regularised:  # jittered / gapped stamps: linear interpolation onto a uniform 1 kHz grid (no filtering)
        tu, xu = resample_uniform(t - t[0], np.concatenate([x, h[:, None]], axis=1), NAT_FS, anti_alias=False)
        t, x, h, fs_src = tu, xu[:, :6].astype(np.float64), xu[:, 6].astype(np.float64), NAT_FS
    xm = matched_chain(x, fs_src)  # whole record (incl. ground), then airborne selection
    sel = airborne(t, h)
    if sel.sum() < 2:
        return {"airborne_s": 0.0}
    ts = t[sel] - t[sel][0]
    xr, xm = x[sel], xm[sel]
    flip = bool(np.mean(xr[:, 2]) > 0)  # ADR-0018: 180 deg about x -> (x, -y, -z) for accel and gyro
    mean_acc_preflip = xr[:, :3].mean(axis=0)
    if flip:
        f = np.array([1.0, -1.0, -1.0, 1.0, -1.0, -1.0])
        xr, xm = xr * f, xm * f
    return {"raw": resample_uniform(ts, xr, FS), "matched": resample_uniform(ts, xm, FS), "native": xr,
            "airborne_s": float(ts[-1]), "flip": flip, "regularised": regularised, "mean_acc_preflip": mean_acc_preflip,
            "axis_ac_std": np.concatenate([xr[:, :3].std(axis=0), xr[:, 3:].std(axis=0)])}


def windows375(tg: np.ndarray, xg: np.ndarray, idle_gate) -> Tuple[np.ndarray, np.ndarray]:
    """-> (windows[n,128,6] float32, use[n] = valid and not idle)."""
    vcfg = ValidatorConfig(sample_rate_hz=FS)
    xs, use = [], []
    for s in range(0, len(tg) - WIN + 1, STRIDE):
        xw = np.nan_to_num(xg[s:s + WIN], nan=0.0, posinf=0.0, neginf=0.0)
        rep = validate_window(tg[s:s + WIN], xg[s:s + WIN], vcfg)
        xs.append(xw)
        use.append(bool(rep.ok) and not is_idle(xw, idle_gate))
    if not xs:
        return np.zeros((0, WIN, 6), np.float32), np.zeros(0, bool)
    return np.stack(xs).astype(np.float32), np.array(use)


def native_windows(xn: np.ndarray, idle_gate):
    for s in range(0, len(xn) - NAT_WIN + 1, NAT_HOP):
        xw = xn[s:s + NAT_WIN]
        yield xw, bool(np.all(np.isfinite(xw))) and not is_idle(xw, idle_gate)


# --------------------------------------------------------------------------- classifier


def classify(model, xs: np.ndarray, use: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Windows -> (score = 1 - P(normal) from unrounded logits, argmax-anomaly flag); NaN where not used."""
    man = model.manifest
    ni = man.classes.index(man.normal_class)
    sc = np.full(len(xs), np.nan)
    an = np.zeros(len(xs), bool)
    for i in np.flatnonzero(use):
        p = softmax(model.outputs(to_input_tensor(xs[i], model.mean, model.std, man.accel_dc_removal))
                    [model.output_names[0]])[0]
        sc[i] = 1.0 - float(p[ni])
        k = int(np.argmax(p))
        an[i] = k != ni and float(p[k]) >= man.unknown_threshold
    return sc, an


# --------------------------------------------------------------------------- episodes / operating point


def _runs(b: np.ndarray):
    if len(b) == 0:
        return [], []
    edges = np.flatnonzero(np.diff(b.astype(np.int8))) + 1
    starts = np.concatenate([[0], edges])
    lens = np.diff(np.concatenate([starts, [len(b)]]))
    return b[starts], lens


def episodes(stream: np.ndarray, tau: float, k: int = K) -> Tuple[int, int, int]:
    """Debounced episodes (NoveltyMonitor semantics: start after k consecutive novel, end after k consecutive
    normal; NaN = ignored window). Returns (episodes, windows in alarm, used windows)."""
    s = np.asarray(stream, float)
    s = s[np.isfinite(s)]
    vals, lens = _runs(s > tau)
    active, eps, alarm = False, 0, 0
    for v, n in zip(vals, lens):
        if v:
            if active:
                alarm += n
            elif n >= k:
                active, eps, alarm = True, eps + 1, alarm + n - (k - 1)
        elif active:
            if n >= k:
                active, alarm = False, alarm + k - 1
            else:
                alarm += n
    return eps, alarm, len(s)


def operating_point(healthy: Sequence[np.ndarray], healthy_seconds: float) -> Tuple[float, int, float]:
    """Smallest tau (a healthy score) such that at tau and every larger candidate the healthy episode count
    stays within the budget. Returns (tau, healthy episodes at tau, allowed episodes)."""
    allowed = healthy_seconds * BUDGET_EPISODES_PER_S
    cand = np.unique(np.concatenate([np.asarray(h, float)[np.isfinite(h)] for h in healthy]))[::-1]
    if len(cand) == 0:
        return float("inf"), 0, allowed
    tau, eps_at = float(cand[0]), 0
    for c in cand:
        n = sum(episodes(h, float(c))[0] for h in healthy)
        if n > allowed:
            break
        tau, eps_at = float(c), n
    return tau, eps_at, allowed


def summarise(rows: List[Dict], fixed_tau: Optional[float]) -> Dict[str, object]:
    """rows: one per evaluated stream {"group": healthy|faulty, "fault", "severity", "seconds", "scores"}."""
    hs = [r for r in rows if r["group"] == "healthy"]
    fs = [r for r in rows if r["group"] == "faulty"]
    h_all = np.concatenate([r["scores"] for r in hs])
    h_all = h_all[np.isfinite(h_all)]

    def fcat(sub):
        v = np.concatenate([r["scores"] for r in sub]) if sub else np.zeros(0)
        return v[np.isfinite(v)]

    f_all = fcat(fs)
    h_sec = float(sum(r["seconds"] for r in hs))
    out: Dict[str, object] = {
        "n_healthy_streams": len(hs), "n_faulty_streams": len(fs), "healthy_seconds": round(h_sec, 1),
        "n_healthy_windows": int(len(h_all)), "n_faulty_windows": int(len(f_all)),
        "window_auroc": auroc(h_all, f_all),
        "per_fault_type_auroc": {f"F{k}": auroc(h_all, fcat([r for r in fs if r["fault"] == k])) for k in (1, 2, 3)},
        "per_severity_auroc": {f"SV{k}": auroc(h_all, fcat([r for r in fs if r["severity"] == k])) for k in (1, 2, 3)},
    }
    tau, eps_h, allowed = operating_point([r["scores"] for r in hs], h_sec)
    det = [episodes(r["scores"], tau)[0] >= 1 for r in fs]
    out["at_budget"] = {"budget": "<= 1 episode / 10 min on held-out healthy", "tau": tau,
                        "allowed_episodes": round(allowed, 2), "healthy_episodes": eps_h,
                        "detection_rate": round(float(np.mean(det)), 4) if det else None,
                        "detected_streams": int(sum(det)),
                        "faulty_window_fraction_above_tau": round(float(np.mean(f_all > tau)), 4) if len(f_all) else None,
                        "detection_rate_per_fault_type": {
                            f"F{k}": round(float(np.mean([d for d, r in zip(det, fs) if r["fault"] == k])), 4)
                            for k in (1, 2, 3) if any(r["fault"] == k for r in fs)}}
    if fixed_tau is not None:
        he = [episodes(r["scores"], fixed_tau) for r in hs]
        fe = [episodes(r["scores"], fixed_tau) for r in fs]
        out["fixed_rule"] = {
            "rule": "score/threshold > 1 (q99.5 x 1.5), k=4",
            "healthy_episodes": int(sum(e[0] for e in he)),
            "healthy_episodes_per_10min": round(sum(e[0] for e in he) / max(h_sec, 1e-9) * 600.0, 3),
            "healthy_time_in_alarm": round(sum(e[1] for e in he) / max(1, sum(e[2] for e in he)), 4),
            "detection_rate": round(float(np.mean([e[0] >= 1 for e in fe])), 4) if fe else None,
            "faulty_time_in_alarm": round(sum(e[1] for e in fe) / max(1, sum(e[2] for e in fe)), 4)}
    return out


# --------------------------------------------------------------------------- per-unit evaluation


def folds(files: Dict[str, Dict], protocol: str):
    """-> list of (fold_id, learn_files, healthy_eval_files, faulty_eval_files), per trajectory."""
    out = []
    for tr in sorted({m["traj"] for m in files.values()}):
        healthy = {n: m for n, m in files.items() if m["fault"] == 0 and m["traj"] == tr}
        faulty = sorted(n for n, m in files.items() if m["fault"] > 0 and m["traj"] == tr)
        reps = sorted(m["rep"] for m in healthy.values())
        if protocol == "R1":
            if 1 not in reps:
                continue
            out.append((f"t{tr}_R1", [n for n, m in healthy.items() if m["rep"] == 1],
                        sorted(n for n, m in healthy.items() if m["rep"] != 1), faulty))
        else:  # LORO
            for r in reps:
                learn = [n for n, m in healthy.items() if m["rep"] != r]
                if learn:
                    out.append((f"t{tr}_hold{r}", sorted(learn), [n for n, m in healthy.items() if m["rep"] == r],
                                faulty))
    return out


def process_unit(model, records: Dict[str, Dict], files: Dict[str, Dict]) -> Dict[str, object]:
    """records[name] = prepare(...) output for this unit. Returns diagnostics + variant streams + summaries."""
    gate = model.manifest.idle_gate
    f375 = bands_feature_fn(FS)
    fnat = native_bands_feature_fn(NAT_FS)
    P: Dict[str, Dict[str, object]] = {}
    for name, rec in records.items():
        if rec.get("airborne_s", 0.0) <= 0.0:
            raise ValueError(f"{name}: no airborne segment")
        d: Dict[str, object] = {"seconds": rec["airborne_s"]}
        for chain in ("raw", "matched"):
            tg, xg = rec[chain]
            xs, use = windows375(tg, xg, gate)
            d[f"{chain}_x"], d[f"{chain}_use"] = xs, use
            d[f"{chain}_cls"] = classify(model, xs, use)
            feats = np.full((len(xs), 32), np.nan)
            for i in np.flatnonzero(use):
                feats[i] = f375(xs[i])
            d[f"{chain}_bands"] = feats
            d[f"{chain}_acrms"] = np.array([ac_rms(xs[i]) for i in np.flatnonzero(use)]).reshape(-1, 2)
        nf, f1s = [], []
        for xw, ok in native_windows(rec["native"], gate):
            if ok:
                nf.append(fnat(xw))
                f1s.append(harmonic_ratios(xw, NAT_FS)[1])
            else:
                nf.append(np.full(54, np.nan))
        d["native_feats"] = np.array(nf).reshape(-1, 54)
        d["f1"] = np.array(f1s)
        P[name] = d

    variants: Dict[str, Dict[str, object]] = {}
    streams: Dict[str, Dict[Tuple[str, str], np.ndarray]] = {}

    def row(name, fold_id, scores):
        m = files[name]
        return {"group": "healthy" if m["fault"] == 0 else "faulty", "fault": m["fault"], "severity": m["severity"],
                "seconds": P[name]["seconds"], "scores": scores, "file": name, "fold": fold_id}

    # ---- A: classifier
    for vid, chain, adapt in (("A1", "raw", False), ("A2", "matched", False), ("A3", "raw", True),
                              ("A4", "matched", True)):
        rows, argmax_h, argmax_f, stats = [], [], [], []
        for fold_id, learn, h_eval, f_eval in folds(files, "LORO"):
            prev = None
            if adapt:
                lw = np.concatenate([P[n][f"{chain}_x"][P[n][f"{chain}_use"]] for n in learn])
                mean, std = fit_input_standardisation(lw, model.manifest.accel_dc_removal)
                stats.append({"fold": fold_id, "mean": np.round(mean, 5).tolist(), "std": np.round(std, 5).tolist()})
                prev = apply_input_standardisation(model, mean, std)
            try:
                for n in h_eval + f_eval:
                    if adapt:
                        sc, an = classify(model, P[n][f"{chain}_x"], P[n][f"{chain}_use"])
                    else:
                        sc, an = P[n][f"{chain}_cls"]
                    rows.append(row(n, fold_id, sc))
                    (argmax_h if files[n]["fault"] == 0 else argmax_f).append(an[P[n][f"{chain}_use"]])
            finally:
                if prev is not None:
                    apply_input_standardisation(model, None, None)
        s = summarise(rows, None)
        s["argmax_anomaly_fraction_healthy"] = round(float(np.mean(np.concatenate(argmax_h))), 4)
        s["argmax_anomaly_fraction_faulty"] = round(float(np.mean(np.concatenate(argmax_f))), 4)
        s["chain"], s["standardisation"] = chain, "adabn_device" if adapt else "manifest"
        if stats:
            s["adabn_stats_median"] = {"mean": np.median([q["mean"] for q in stats], axis=0).round(5).tolist(),
                                       "std": np.median([q["std"] for q in stats], axis=0).round(5).tolist()}
        variants[vid] = s
        streams[vid] = {(r["fold"], r["file"]): r["scores"] for r in rows}

    # ---- B: learn-and-monitor
    for vid, key, use_key, protocol, kind in (
            ("B1", "raw_bands", "raw_use", "R1", "bands"), ("B2", "raw_bands", "raw_use", "LORO", "bands"),
            ("B3", "matched_bands", "matched_use", "LORO", "bands"),
            ("B4", "native_feats", None, "R1", "bands_native"), ("B5", "native_feats", None, "LORO", "bands_native")):
        rows, thr = [], []
        for fold_id, learn, h_eval, f_eval in folds(files, protocol):
            lf = np.concatenate([P[n][key] for n in learn])
            lf = lf[np.all(np.isfinite(lf), axis=1)]
            bl = DeviceBaseline.fit(lf, kind=kind, meta={"learned_on": learn})
            thr.append(bl.threshold)
            for n in h_eval + f_eval:
                F = P[n][key]
                ok = np.all(np.isfinite(F), axis=1)
                if use_key is not None:
                    ok &= P[n][use_key]
                sc = np.full(len(F), np.nan)
                if ok.any():
                    sc[ok] = bl.score_batch(F[ok]) / bl.threshold
                rows.append(row(n, fold_id, sc))
        s = summarise(rows, 1.0)
        s["feature_kind"], s["learning"] = kind, protocol
        s["threshold_median"] = round(float(np.median(thr)), 3)
        variants[vid] = s
        streams[vid] = {(r["fold"], r["file"]): r["scores"] for r in rows}

    # ---- diagnostics
    def med(names, key, col):
        v = np.concatenate([P[n][key][:, col] for n in names]) if names else np.zeros(0)
        return round(float(np.median(v)), 4) if len(v) else None

    hn = [n for n in files if files[n]["fault"] == 0]
    fn = [n for n in files if files[n]["fault"] > 0]
    diag = {"acc_ac_rms_median": {c: {"healthy": med(hn, f"{c}_acrms", 0), "faulty": med(fn, f"{c}_acrms", 0)}
                                  for c in ("raw", "matched")},
            "gyro_ac_rms_median": {c: {"healthy": med(hn, f"{c}_acrms", 1), "faulty": med(fn, f"{c}_acrms", 1)}
                                   for c in ("raw", "matched")},
            "used_window_fraction": {c: round(float(np.mean(np.concatenate([P[n][f"{c}_use"] for n in files]))), 4)
                                     for c in ("raw", "matched")},
            "native_used_window_fraction": round(float(np.mean(np.concatenate(
                [np.all(np.isfinite(P[n]["native_feats"]), axis=1) for n in files]))), 4),
            "harmonic_f1_hz_median": {"healthy": round(float(np.median(np.concatenate([P[n]["f1"] for n in hn]))), 2),
                                      "faulty": round(float(np.median(np.concatenate([P[n]["f1"] for n in fn]))), 2)},
            "healthy_mean_acc_preflip_median": np.median([records[n]["mean_acc_preflip"] for n in hn], axis=0)
            .round(3).tolist(),
            "healthy_axis_ac_std_1khz_median": dict(zip(["ax", "ay", "az", "gx", "gy", "gz"], np.median(
                [records[n]["axis_ac_std"] for n in hn], axis=0).round(4).tolist())),
            "flip_applied_files": int(sum(bool(records[n]["flip"]) for n in files)),
            "airborne_seconds": {"healthy": round(sum(P[n]["seconds"] for n in hn), 1),
                                 "faulty": round(sum(P[n]["seconds"] for n in fn), 1)}}
    return {"diagnostics": diag, "variants": variants, "_streams": streams}


def imu_agreement(u1: Dict, u2: Dict) -> Dict[str, object]:
    """Per variant: Spearman of window scores IMU1 vs IMU2 and decision agreement at each unit's own tau."""
    from scipy.stats import spearmanr

    out = {}
    for vid in u1["variants"]:
        s1, s2 = u1["_streams"][vid], u2["_streams"][vid]
        t1, t2 = u1["variants"][vid]["at_budget"]["tau"], u2["variants"][vid]["at_budget"]["tau"]
        a, b = [], []
        for key, v1 in s1.items():
            v2 = s2.get(key)
            if v2 is None or len(v2) != len(v1):
                continue
            ok = np.isfinite(v1) & np.isfinite(v2)
            a.append(v1[ok])
            b.append(v2[ok])
        a, b = np.concatenate(a), np.concatenate(b)
        rho = spearmanr(a, b).statistic if len(a) > 2 else None
        out[vid] = {"windows": int(len(a)), "spearman": None if rho is None or not np.isfinite(rho) else round(float(rho), 4),
                    "decision_agreement_at_tau": round(float(np.mean((a > t1) == (b > t2))), 4) if len(a) else None}
    return out


# --------------------------------------------------------------------------- driver


def uavfd_reference() -> Dict[str, float]:
    d = np.load(UAVFD_TRAIN)
    x = d["x"][d["y"] == 0]
    r = np.array([ac_rms(w) for w in x])
    return {"source": "UAV-FD train split, normal windows, 375 Hz (no test flights)", "windows": int(len(x)),
            "acc_ac_rms_median": round(float(np.median(r[:, 0])), 4),
            "gyro_ac_rms_median": round(float(np.median(r[:, 1])), 4)}


def verify(speed: int) -> Tuple[List[Path], Dict[str, str]]:
    d = DATA[speed]
    files = sorted(d.glob("*.mat"))
    man_path = d / "manifest.json"
    if {f.name for f in files} != expected(speed) or not man_path.is_file():
        raise SystemExit(f"refusing: SP{speed} subset incomplete ({len(files)}/{len(expected(speed))} files, "
                         f"manifest {'present' if man_path.is_file() else 'missing'})")
    man = {m["file"]: m for m in json.loads(man_path.read_text())["files"]}
    crcs = {}
    for f in files:
        crc = f"{zlib.crc32(f.read_bytes()) & 0xFFFFFFFF:08x}"
        if man.get(f.name, {}).get("crc32") != crc:
            raise SystemExit(f"refusing: CRC32 mismatch for {f.name}")
        crcs[f.name] = crc
    return files, crcs


def provenance() -> Dict[str, object]:
    def git(*a):
        try:
            return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception:  # noqa: BLE001
            return "unknown"

    return {"git_commit": git("rev-parse", "HEAD"), "git_dirty_team_dir": bool(git("status", "--porcelain", "--", ".")),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def evaluate_speed(model, paths: Sequence[Path], unit: int, loader=load) -> Dict[str, object]:
    records = {p.name: prepare(*loader(p, unit)) for p in paths}
    min_s = NAT_WIN / NAT_FS + 1.0  # at least one native window plus margin
    skipped = sorted(n for n, r in records.items() if r.get("airborne_s", 0.0) < min_s)
    records = {n: r for n, r in records.items() if n not in skipped}
    files = {n: meta(n) for n in records}
    out = process_unit(model, records, files)
    out["diagnostics"]["skipped_files_short_airborne"] = skipped
    out["diagnostics"]["regularised_timestamp_files"] = int(sum(bool(r["regularised"]) for r in records.values()))
    return out


def strip(u: Dict) -> Dict:
    return {k: v for k, v in u.items() if not k.startswith("_")}


def check() -> int:
    """Raw-signal sanity on SP1 HEALTHY files only (no model, no labels compared; SP2 is never inspected)."""
    ref = uavfd_reference()
    print("UAV-FD reference:", ref)
    for speed in (1,):
        hp = sorted(p for p in DATA[speed].glob("F0_*.mat"))
        print(f"SP{speed}: {len(list(DATA[speed].glob('*.mat')))} files, {len(hp)} healthy")
        for p in hp[:3]:
            rec = prepare(*load(p, 1))
            for c in ("raw", "matched"):
                xs, use = windows375(*rec[c], None)
                r = np.array([ac_rms(w) for w in xs[use]])
                print(f"  {p.name} {c}: airborne {rec['airborne_s']:.1f} s, windows {len(xs)}, "
                      f"acc AC RMS median {np.median(r[:, 0]):.3f} gyro {np.median(r[:, 1]):.3f}")
    return 0


def run(after_crash: bool = False) -> int:
    if OUT.exists():
        print(f"refusing: {OUT.name} exists (single-run rule, ADR-0019)", file=sys.stderr)
        return 2
    marker = OUT.with_suffix(".started")
    if marker.exists() and not after_crash:
        print(f"refusing: a previous run started ({marker.name}) but did not finish; re-run only with "
              "--after-crash (recorded in the result)", file=sys.stderr)
        return 2
    sets = {speed: verify(speed) for speed in (2, 1)}
    from tiny_aero.inference import OnnxModel

    model = OnnxModel(ROOT / "model", backend="cpu")
    # Capture provenance before the run marker exists, so git_dirty_team_dir reflects the tree, not the marker.
    prov = provenance()
    marker.write_text(json.dumps({"started": time.time(), "after_crash": after_crash}) + "\n")
    t0 = time.time()
    res: Dict[str, object] = {
        "protocol": "docs/adr/0019-external-validation-matched-chain.md", "after_crash_rerun": after_crash,
        "data": "DronePropA doi:10.17632/ftdyxrr3c5.1 (CC BY 4.0), drone 1",
        "model_version": model.manifest.model_version, "onnx_sha256": model.manifest.onnx_sha256, "backend": "cpu",
        "provenance": prov, "uavfd_reference": uavfd_reference(),
        "settings": {"fs": FS, "window": WIN, "stride": STRIDE, "native_fs": NAT_FS, "native_window": NAT_WIN,
                     "native_hop": NAT_HOP, "matched_chain": f"butter2 lowpass {ACC_FC:g} Hz accel / {GYRO_FC:g} Hz "
                     "gyro at 1 kHz, causal, before resampling", "k": K, "budget": "1 episode / 10 min"},
        "speeds": {}}
    for speed, (paths, crcs) in sets.items():
        role = "confirmation (never touched before)" if speed == 2 else "secondary (already seen in ADR-0018)"
        units = {}
        for unit in (1, 2):
            units[unit] = evaluate_speed(model, paths, unit)
            v = units[unit]["variants"]
            print(f"SP{speed} IMU{unit}: " + ", ".join(f"{k} {v[k]['window_auroc']:.3f}" for k in v), flush=True)
        ref = res["uavfd_reference"]
        for unit in (1, 2):
            dg = units[unit]["diagnostics"]
            dg["acc_ac_rms_ratio_vs_uavfd"] = {c: round(dg["acc_ac_rms_median"][c]["healthy"] / ref["acc_ac_rms_median"], 3)
                                               for c in ("raw", "matched")}
            dg["gyro_ac_rms_ratio_vs_uavfd"] = {c: round(dg["gyro_ac_rms_median"][c]["healthy"] / ref["gyro_ac_rms_median"], 3)
                                                for c in ("raw", "matched")}
        res["speeds"][f"SP{speed}"] = {"role": role, "n_files": len(paths), "file_crc32": crcs,
                                       "imu1": strip(units[1]), "imu2": strip(units[2]),
                                       "imu_agreement": imu_agreement(units[1], units[2])}
    res["seconds"] = round(time.time() - t0, 1)
    res["note"] = ("nothing trained on DronePropA; AdaBN-style stats and baselines use only healthy learning "
                   "reps; tau at budget is read off held-out healthy streams (ROC operating point, not a field "
                   "threshold); not an O1 measurement")
    OUT.write_text(json.dumps(res, indent=2) + "\n")
    marker.unlink(missing_ok=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--after-crash", action="store_true", help="re-run after a crashed run (recorded in the result)")
    a = ap.parse_args(argv)
    return check() if a.check else run(a.after_crash)


if __name__ == "__main__":
    sys.exit(main())
