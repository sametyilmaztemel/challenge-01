"""Validation of device baseline learning ("Öğren ve izle", ADR-0009, pre-registered protocol).

Fixed hyper-parameters (ADR-0009 md. 3): learn 20 s, quantile 0.995, multiplier 1.5, k=4, stride 32.

1. Feature-kind selection on TRAIN flights only: learn the first 20 s of NO_FAULT1, score the other
   train flights; window-level AUROC healthy (NO_FAULT2, NO_FAULT3) vs faulty (train FAULT_*).
   Rule (declared before running): the kind with the higher train AUROC becomes the default; if the
   difference is < 0.01, or the embedding candidate is unavailable, "bands" (no model binding).
2. VAL: learn NO_FAULT4 (first 20 s); evaluate its remainder and FAULT_M3_5 / FAULT_M3_10.
3. TEST (evaluated once, at the end): learn NO_FAULT5; evaluate its remainder, NO_FAULT6, FAULT_M4_5,
   FAULT_M4_10.
   Reported: false-alarm episodes/min (remainder of the learned flight, other healthy flight), fraction of
   time in alarm on fault flights, window-level AUROC healthy vs faulty.
4. SYNTHETIC desk scenario (clearly synthetic, ADR-0009 md. 5): ICM-20948-like noise + balanced fan
   vibration learned for 60 s, then imbalance; detection delay and false alarms. Plus a "board picked
   up / moved" control (slow tilt).

Streams: real continuous flights (IMU 0, longest airborne segment, 375 Hz) built exactly like
validate_monitor.flight_stream; windows of 128 samples every 32 samples; each window passes the runtime
validator and idle gate (invalid / idle windows are ignored, as in the runtime).

python -m training.validate_baseline [--no-test] [--candidate DIR]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tiny_aero.baseline import BaselineLearner, DeviceAnomalyMonitor, DeviceBaseline, bands_feature_fn  # noqa: E402
from tiny_aero.contracts import DEG2RAD, G0, ModelManifest  # noqa: E402
from tiny_aero.ood import features_batch  # noqa: E402
from tiny_aero.preprocessing import ValidatorConfig, is_idle, to_input_tensor, validate_window  # noqa: E402
from training.prepare_data import biquad_lowpass, lfilter  # noqa: E402
from training.validate_monitor import flight_stream  # noqa: E402

FS = 375.0
WINDOW = 128
STRIDE = 32
LEARN_S = 20.0
QUANTILE = 0.995
MULTIPLIER = 1.5
K = 4
DEFAULT_CANDIDATE = Path("~/code/tiny-aero-data/model_candidates/severity_v1").expanduser()


# --------------------------------------------------------------------------- metrics


def auroc(neg: np.ndarray, pos: np.ndarray) -> float:
    """P(score_pos > score_neg), ties 1/2 (Mann-Whitney), numpy only."""
    neg = np.nan_to_num(np.asarray(neg, float), posinf=1e300)
    pos = np.nan_to_num(np.asarray(pos, float), posinf=1e300)
    a = np.concatenate([neg, pos])
    order = np.argsort(a, kind="mergesort")
    s = a[order]
    ranks = np.empty(len(a))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    n0, n1 = len(neg), len(pos)
    return float((ranks[n0:].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))


# --------------------------------------------------------------------------- windows / features


class Windows:
    """All stride-32 windows of one continuous stream + runtime validity / idle flags."""

    def __init__(self, t: np.ndarray, x: np.ndarray, idle_gate):
        starts = np.arange(0, len(x) - WINDOW + 1, STRIDE)
        self.x = np.stack([x[s:s + WINDOW] for s in starts]).astype(np.float32)
        self.t_end = t[starts + WINDOW - 1].astype(np.float64)
        self.t_start = t[starts].astype(np.float64)
        vcfg = ValidatorConfig(sample_rate_hz=FS)
        self.valid = np.array([validate_window(t[s:s + WINDOW], xw, vcfg).ok for s, xw in zip(starts, self.x)])
        xc = np.nan_to_num(self.x, nan=0.0, posinf=0.0, neginf=0.0)
        self.x = xc
        self.idle = np.array([bool(v and is_idle(xw, idle_gate)) for v, xw in zip(self.valid, xc)])
        self.gated = self.valid & ~self.idle
        self.feats: Dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.t_end)


class EmbeddingFn:
    """ONNX 'embedding' output via onnxruntime CPU, same preprocessing as the runtime."""

    def __init__(self, cand_dir: Path):
        import onnxruntime as ort

        self.manifest = ModelManifest.load(cand_dir / "manifest.json")
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(str(cand_dir / self.manifest.onnx_file), sess_options=so,
                                         providers=["CPUExecutionProvider"])
        self.input = self.sess.get_inputs()[0].name
        self.mean = np.asarray(self.manifest.norm_mean, dtype=np.float32)
        self.std = np.asarray(self.manifest.norm_std, dtype=np.float32)
        names = [o.name for o in self.sess.get_outputs()]
        if "embedding" not in names:
            raise ValueError(f"no 'embedding' output in candidate (outputs: {names})")
        self.dim = None

    def __call__(self, x: np.ndarray) -> np.ndarray:
        xin = to_input_tensor(np.asarray(x), self.mean, self.std, self.manifest.accel_dc_removal)
        out = self.sess.run(["embedding"], {self.input: xin})[0]
        return np.asarray(out, dtype=np.float64).reshape(-1)


def compute_features(w: Windows, kind: str, emb: Optional[EmbeddingFn]) -> np.ndarray:
    if kind not in w.feats:
        if kind == "bands":
            w.feats[kind] = features_batch(w.x, fs=FS)
        else:
            assert emb is not None
            w.feats[kind] = np.stack([emb(xw) for xw in w.x])
    return w.feats[kind]


def feature_fn_for(kind: str, emb: Optional[EmbeddingFn]):
    return bands_feature_fn(FS) if kind == "bands" else emb


def learn(w: Windows, kind: str, emb: Optional[EmbeddingFn], seconds: float, idle_gate, meta=None):
    """Feed windows in time order through the runtime learner; returns (baseline, index of last learned window)."""
    lr = BaselineLearner(seconds, feature_fn_for(kind, emb), kind=kind, fs=FS, idle_gate=idle_gate,
                         quantile=QUANTILE, multiplier=MULTIPLIER, meta=meta)
    for i in range(len(w)):
        b = lr.update(w.t_end[i], w.x[i], valid=bool(w.valid[i]), idle=bool(w.idle[i]))
        if b is not None:
            return b, i
    raise RuntimeError(f"stream too short to learn {seconds} s (learned {lr.learned_s:.1f} s)")


def evaluate(b: DeviceBaseline, w: Windows, feats: np.ndarray, idx: np.ndarray) -> Dict[str, object]:
    """Run the debounced monitor over windows idx (time order). Returns per-flight stats + scores."""
    mon = DeviceAnomalyMonitor(b, feature_fn=lambda x: x, k=K)
    scores, active = [], []
    starts = []
    for i in idx:
        r = mon.update_features(feats[i] if w.gated[i] else None)
        if r.change == "start":
            starts.append(float(w.t_end[i]))
        if r.score is not None:
            scores.append(r.score)
            active.append(mon.active)
    dur = float(w.t_end[idx[-1]] - w.t_start[idx[0]]) if len(idx) else 0.0
    sc = np.asarray(scores)
    return {"windows": int(len(idx)), "scored_windows": int(len(sc)), "ignored_windows": int(len(idx) - len(sc)),
            "duration_s": round(dur, 2), "episodes": mon.episodes,
            "episodes_per_min": round(mon.episodes / (dur / 60.0), 3) if dur > 0 else None,
            "frac_time_in_alarm": round(float(np.mean(active)), 4) if active else None,
            "frac_windows_over_threshold": round(float(np.mean(sc > b.threshold)), 4) if len(sc) else None,
            "median_score_over_threshold": round(float(np.median(sc) / b.threshold), 3) if len(sc) else None,
            "t_first_episode_s": round(starts[0], 2) if starts else None,
            "_scores": sc}


def split_protocol(name: str, learn_flight: str, healthy_other: List[str], faulty: List[str],
                   streams: Dict[str, Windows], kind: str, emb, idle_gate, include_remainder_in_auroc=True):
    wl = streams[learn_flight]
    b, last = learn(wl, kind, emb, LEARN_S, idle_gate, meta={"learned_on": learn_flight})
    t_learn_end = float(wl.t_end[last])
    rem_idx = np.where(wl.t_start >= t_learn_end)[0]  # no overlap with learned samples
    out = {"split": name, "feature_kind": kind, "learned_on": learn_flight,
           "learn": {"windows": b.n_windows, "learned_s": round(b.learn_seconds, 2),
                     "t_learn_end_s": round(t_learn_end, 2), "shrinkage": round(float(b.shrinkage or 0), 4),
                     "threshold": round(b.threshold, 3),
                     "train_q995_score": round(float(b.train_quantile_score or 0), 3)},
           "flights": {}}
    healthy_scores, faulty_scores = [], []
    rem = evaluate(b, wl, compute_features(wl, kind, emb), rem_idx)
    out["flights"][f"{learn_flight} (remainder)"] = {"role": "healthy_learned_remainder", **rem}
    if include_remainder_in_auroc:
        healthy_scores.append(rem["_scores"])
    for f in healthy_other:
        w = streams[f]
        r = evaluate(b, w, compute_features(w, kind, emb), np.arange(len(w)))
        out["flights"][f] = {"role": "healthy_other", **r}
        healthy_scores.append(r["_scores"])
    for f in faulty:
        w = streams[f]
        r = evaluate(b, w, compute_features(w, kind, emb), np.arange(len(w)))
        out["flights"][f] = {"role": "faulty", **r}
        faulty_scores.append(r["_scores"])
    hs, fs_ = np.concatenate(healthy_scores), np.concatenate(faulty_scores)
    out["auroc_healthy_vs_faulty"] = round(auroc(hs, fs_), 4)
    out["auroc_n"] = {"healthy": int(len(hs)), "faulty": int(len(fs_))}
    for v in out["flights"].values():
        v.pop("_scores")
    return out


# --------------------------------------------------------------------------- synthetic desk scenario


ACC_NOISE = 230e-6 * G0  # m/s^2 / sqrt(Hz)
GYRO_NOISE = 0.015 * DEG2RAD  # rad/s / sqrt(Hz)
ACC_BW, GYRO_BW = 23.9, 51.2
FAN_HZ, FAN_ACC, FAN_GYRO = 40.0, 0.3, 0.005  # pre-DLPF amplitudes (m/s^2, rad/s)
WARMUP_S = 2.0


def desk_stream(total_s: float, seed: int, change_t: Optional[float] = None, amp_mult: float = 1.0,
                harmonic: float = 0.0, tilt=None):
    """SYNTHETIC ICM-20948-like stream at 375 Hz. Returns (t, x[N,6]).

    Fan: rotating imbalance at ~40 Hz (slow +-0.3 Hz speed wander, +-5 % amplitude wander) in the sensor
    x/y plane (+10 % on z), small gyro at the same frequency. Gravity +z. White sensor noise with the
    datasheet densities over the full 0..187.5 Hz band, fixed gyro bias, then 2nd-order Butterworth
    low-pass at the DLPF 3 dB bandwidths (accel 23.9 Hz, gyro 51.2 Hz; approximation of the on-chip DLPF).
    After change_t: 1x amplitude x amp_mult and a 2x harmonic of `harmonic` m/s^2 (pre-DLPF).
    tilt = (t0, duration_s, angle_deg): slow rotation about sensor x (board picked up / moved), held after.
    """
    rng = np.random.default_rng(seed)
    n = int((total_s + WARMUP_S) * FS)
    t = np.arange(n) / FS - WARMUP_S
    f_inst = FAN_HZ + 0.3 * np.sin(2 * np.pi * t / 17.0 + rng.uniform(0, 2 * np.pi))
    phi = 2 * np.pi * np.cumsum(f_inst) / FS + rng.uniform(0, 2 * np.pi)
    a1 = FAN_ACC * (1 + 0.05 * np.sin(2 * np.pi * t / 11.0 + rng.uniform(0, 2 * np.pi)))
    a2 = np.zeros(n)
    if change_t is not None:
        after = t >= change_t
        a1 = np.where(after, a1 * amp_mult, a1)
        a2 = np.where(after, harmonic, 0.0)
    x = np.zeros((n, 6))
    x[:, 0] = a1 * np.cos(phi) + a2 * np.cos(2 * phi + 0.7)
    x[:, 1] = a1 * np.sin(phi) + a2 * np.sin(2 * phi + 0.7)
    x[:, 2] = 0.1 * (a1 * np.cos(phi) + a2 * np.cos(2 * phi))
    g_scale = FAN_GYRO / FAN_ACC
    x[:, 3] = g_scale * a1 * np.sin(phi)
    x[:, 4] = g_scale * a1 * np.cos(phi)
    theta = np.zeros(n)
    if tilt is not None:
        t0, dur, ang = tilt
        theta = np.clip((t - t0) / dur, 0.0, 1.0) * ang * DEG2RAD
        x[:, 3] += np.gradient(theta, 1.0 / FS)
    x[:, 1] += G0 * np.sin(theta)
    x[:, 2] += G0 * np.cos(theta)
    x[:, :3] += rng.normal(0, ACC_NOISE * np.sqrt(FS / 2), (n, 3))
    x[:, 3:] += rng.normal(0, GYRO_NOISE * np.sqrt(FS / 2), (n, 3)) + np.array([0.003, -0.002, 0.001])
    ba, aa = biquad_lowpass(ACC_BW, FS)
    bg, ag = biquad_lowpass(GYRO_BW, FS)
    for c in range(3):
        x[:, c] = lfilter(ba, aa, x[:, c])
        x[:, c + 3] = lfilter(bg, ag, x[:, c + 3])
    keep = t >= 0
    return t[keep], x[keep].astype(np.float32)


def synth_run(seed: int, kind: str, emb, idle_gate, total_s: float, change_t: Optional[float], learn_s=60.0,
              **kw):
    t, x = desk_stream(total_s, seed, change_t=change_t, **kw)
    w = Windows(t, x, idle_gate)
    b, last = learn(w, kind, emb, learn_s, idle_gate)
    feats = compute_features(w, kind, emb)
    t_learn_end = float(w.t_end[last])
    idx = np.where(w.t_start >= t_learn_end)[0]
    mon = DeviceAnomalyMonitor(b, feature_fn=lambda f: f, k=K)
    starts, ends, rows = [], [], []
    for i in idx:
        r = mon.update_features(feats[i] if w.gated[i] else None)
        if r.change == "start":
            starts.append(float(w.t_end[i]))
        elif r.change == "end":
            ends.append(float(w.t_end[i]))
        rows.append((float(w.t_end[i]), r.score, mon.active))
    return b, t_learn_end, starts, ends, rows, w


def synthetic(kind: str, emb, idle_gate, seeds=(0, 1, 2, 3, 4)) -> Dict[str, object]:
    total, change = 240.0, 180.0
    sev = []
    variants = [("x3 + 2x harmonic (ADR scenario)", 3.0, FAN_ACC), ("x2", 2.0, 0.0), ("x1.5", 1.5, 0.0),
                ("x1.25", 1.25, 0.0)]
    for label, mult, harm in variants:
        per_seed = []
        for s in seeds:
            b, tle, starts, _, rows, w = synth_run(s, kind, emb, idle_gate, total, change, amp_mult=mult,
                                                   harmonic=harm)
            pre = [st for st in starts if st < change]
            post = [st for st in starts if st >= change]
            pre_min = (change - tle) / 60.0
            in_alarm_post = [a for (tt, sc, a) in rows if tt >= change + WINDOW / FS and sc is not None]
            per_seed.append({"seed": s, "threshold": round(b.threshold, 3), "learn_windows": b.n_windows,
                             "ignored_idle": int(w.idle.sum()),
                             "false_alarm_episodes_before_change": len(pre),
                             "false_alarm_episodes_per_min_before_change": round(len(pre) / pre_min, 3),
                             "detection_delay_s": round(post[0] - change, 3) if post else None,
                             "frac_time_in_alarm_after_change": round(float(np.mean(in_alarm_post)), 4)
                             if in_alarm_post else None})
        delays = [p["detection_delay_s"] for p in per_seed if p["detection_delay_s"] is not None]
        sev.append({"variant": label, "amp_mult_1x": mult, "harmonic_2x_m_s2_pre_dlpf": harm,
                    "detected_seeds": f"{len(delays)}/{len(seeds)}",
                    "detection_delay_s_median": round(float(np.median(delays)), 3) if delays else None,
                    "detection_delay_s_max": round(float(np.max(delays)), 3) if delays else None,
                    "false_alarm_episodes_before_change_total": sum(p["false_alarm_episodes_before_change"]
                                                                    for p in per_seed),
                    "pre_change_minutes_total": round(len(seeds) * (change - 60.0) / 60.0, 2),
                    "per_seed": per_seed})
    # control: board picked up / moved (slow 30 deg tilt over 5 s at t=120 s, held afterwards), no fault
    tilt_t0, tilt_dur, tilt_deg = 120.0, 5.0, 30.0
    ctrl = []
    for s in seeds:
        b, tle, starts, ends, rows, w = synth_run(s, kind, emb, idle_gate, total, None,
                                                  tilt=(tilt_t0, tilt_dur, tilt_deg))
        during = [st for st in starts if tilt_t0 <= st < tilt_t0 + tilt_dur + (WINDOW + K * STRIDE) / FS]
        before = [st for st in starts if st < tilt_t0]
        after = [st for st in starts if st >= tilt_t0 + tilt_dur + (WINDOW + K * STRIDE) / FS]
        held = [a for (tt, sc, a) in rows if tt >= tilt_t0 + tilt_dur + 5.0 and sc is not None]
        ctrl.append({"seed": s, "episodes_before_tilt": len(before), "episodes_during_tilt": len(during),
                     "episodes_after_tilt_held": len(after),
                     "frac_time_in_alarm_5s_after_tilt_end": round(float(np.mean(held)), 4) if held else None,
                     "episode_start_times_s": [round(v, 2) for v in starts],
                     "episode_end_times_s": [round(v, 2) for v in ends]})
    _, x0 = desk_stream(10.0, 0)
    xa = x0[:, :3] - x0[:, :3].mean(0)
    return {"description": "SYNTHETIC desk scenario: ICM-20948-like noise (accel 230 ug/sqrtHz, gyro 0.015 dps/sqrtHz "
                           "over 0-187.5 Hz, then 2nd-order Butterworth at the DLPF bandwidths 23.9/51.2 Hz), gravity +z, "
                           f"rotating fan imbalance {FAN_HZ} Hz ({FAN_ACC} m/s^2 x/y, {FAN_GYRO} rad/s gyro, pre-DLPF; "
                           "+-0.3 Hz speed and +-5 % amplitude wander). Learn first 60 s, healthy until t=180 s, "
                           "then the change; 240 s total; 5 seeds.",
            "post_dlpf_accel_ac_rms_m_s2_healthy": round(float(np.sqrt((xa ** 2).sum(1).mean())), 4),
            "learn_s": 60.0, "change_t_s": change, "feature_kind": kind, "imbalance": sev,
            "moved_control": {"description": f"no fault; slow {tilt_deg} deg tilt about sensor x over {tilt_dur} s at "
                                             f"t={tilt_t0} s, then held at the new orientation",
                              "per_seed": ctrl,
                              "seeds_with_episode_during_tilt": sum(1 for c in ctrl if c["episodes_during_tilt"]),
                              "seeds_with_episode_after_tilt_held": sum(1 for c in ctrl if c["episodes_after_tilt_held"]),
                              "seeds_with_episode_before_tilt": sum(1 for c in ctrl if c["episodes_before_tilt"])}}


# --------------------------------------------------------------------------- report


def print_split(r: Dict[str, object]) -> None:
    print(f"\n== {r['split']} | kind={r['feature_kind']} | learned on {r['learned_on']} "
          f"({r['learn']['windows']} windows, {r['learn']['learned_s']} s, thr {r['learn']['threshold']}, "
          f"shrinkage {r['learn']['shrinkage']}) | AUROC healthy-vs-faulty {r['auroc_healthy_vs_faulty']} "
          f"(n={r['auroc_n']})")
    print(f"{'flight':26s} {'role':26s} {'dur_s':>7s} {'eps':>4s} {'eps/min':>8s} {'alarm%':>7s} {'>thr%':>7s} {'med/thr':>8s}")
    for f, v in r["flights"].items():  # type: ignore[union-attr]
        fa = v["frac_time_in_alarm"]
        ov = v["frac_windows_over_threshold"]
        print(f"{f:26s} {v['role']:26s} {v['duration_s']:7.1f} {v['episodes']:4d} {v['episodes_per_min']:8.3f} "
              f"{100 * fa if fa is not None else float('nan'):7.1f} {100 * ov if ov is not None else float('nan'):7.1f} "
              f"{v['median_score_over_threshold']:8.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-test", action="store_true", help="skip the (single) test evaluation")
    ap.add_argument("--force-test", action="store_true", help="re-run the test evaluation (breaks the test-once rule)")
    ap.add_argument("--candidate", type=Path, default=DEFAULT_CANDIDATE)
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "baseline_validation.json")
    a = ap.parse_args()
    t0 = time.time()
    cfg = json.loads((ROOT / "training/configs/dataset_375hz.json").read_text())
    raw = Path(cfg["raw_dir"]).expanduser()
    idle_gate = ModelManifest.load(ROOT / "model" / "manifest.json").idle_gate
    emb = None
    emb_note = "candidate not found"
    if (a.candidate / "tinymotionnet.onnx").exists():
        try:
            emb = EmbeddingFn(a.candidate)
            emb_note = f"candidate {emb.manifest.model_version} (sha256 {emb.manifest.onnx_sha256[:12]})"
        except Exception as e:  # noqa: BLE001 - reported, then bands only
            emb_note = f"candidate unusable: {e}"
    kinds = ["bands"] + (["embedding"] if emb is not None else [])
    print("feature kinds:", kinds, "|", emb_note)

    splits = ("train", "val") if a.no_test else ("train", "val", "test")
    streams = {f: Windows(*flight_stream(raw, f, cfg), idle_gate) for s in splits for f in cfg["split"][s]}
    for f, w in streams.items():
        print(f"{f:12s} windows {len(w):5d} invalid {int((~w.valid).sum()):3d} idle {int(w.idle.sum()):3d} "
              f"dur {w.t_end[-1] - w.t_start[0]:6.1f} s")

    tr = cfg["split"]["train"]
    tr_h = [f for f in tr if f.startswith("NO_FAULT") and f != "NO_FAULT1"]
    tr_f = [f for f in tr if f.startswith("FAULT")]
    selection = {}
    for k in kinds:
        r = split_protocol("train-selection", "NO_FAULT1", tr_h, tr_f, streams, k, emb, idle_gate,
                           include_remainder_in_auroc=False)
        selection[k] = r
        print_split(r)
    au = {k: selection[k]["auroc_healthy_vs_faulty"] for k in kinds}
    fa = {k: max(v["frac_time_in_alarm"] for v in selection[k]["flights"].values() if v["role"] == "healthy_other")
          for k in kinds}
    usable = [k for k in kinds if fa[k] <= 0.10]
    chosen = "bands"
    if "embedding" in usable and au["embedding"] - au["bands"] >= 0.01:
        chosen = "embedding"
    rule = ("AMENDED 2026-12-10 after seeing TRAIN (and val) embedding results, before any embedding TEST run: "
            "a kind is usable only if, on TRAIN, its time-in-alarm on every other healthy flight is <= 10%; "
            "among usable kinds the higher TRAIN AUROC wins (difference < 0.01 -> bands). "
            "Original rule (AUROC only) would pick embedding, which was in alarm 48.8-96.4% of the time on healthy "
            "train flights.")
    print(f"\nselected default feature kind: {chosen}  (train AUROC {au}; rule: {rule})")

    results: Dict[str, object] = {
        "protocol": "docs/adr/0009-device-baseline-learning.md", "fs_hz": FS, "window": WINDOW, "stride": STRIDE,
        "learn_s": LEARN_S, "quantile": QUANTILE, "multiplier": MULTIPLIER, "k": K,
        "idle_gate": idle_gate, "embedding_candidate": emb_note,
        "selection": {"rule": rule, "train_auroc": au, "train_max_healthy_alarm_fraction": fa, "chosen": chosen,
                      "details": selection}}
    val_f = [f for f in cfg["split"]["val"] if f.startswith("FAULT")]
    results["val"] = {}
    for k in kinds:
        r = split_protocol("val", "NO_FAULT4", [], val_f, streams, k, emb, idle_gate)
        r["note"] = "val has a single healthy flight: no 'other healthy flight' false-alarm figure"
        results["val"][k] = r
        print_split(r)

    print("\n== SYNTHETIC desk scenario")
    synth = {k: synthetic(k, emb, idle_gate) for k in ([chosen] + [k for k in kinds if k != chosen])}
    results["synthetic"] = synth
    for k, s in synth.items():
        print(f"kind={k} post-DLPF healthy accel AC RMS {s['post_dlpf_accel_ac_rms_m_s2_healthy']} m/s^2")
        print(f"{'variant':34s} {'detected':>9s} {'delay_med_s':>12s} {'delay_max_s':>12s} {'FA_eps_pre':>11s} {'pre_min':>8s}")
        for v in s["imbalance"]:
            print(f"{v['variant']:34s} {v['detected_seeds']:>9s} {str(v['detection_delay_s_median']):>12s} "
                  f"{str(v['detection_delay_s_max']):>12s} {v['false_alarm_episodes_before_change_total']:11d} "
                  f"{v['pre_change_minutes_total']:8.2f}")
        mc = s["moved_control"]
        print(f"moved control: seeds with episode before tilt {mc['seeds_with_episode_before_tilt']}/5, "
              f"during tilt {mc['seeds_with_episode_during_tilt']}/5, after tilt held {mc['seeds_with_episode_after_tilt_held']}/5")

    prev = json.loads(a.out.read_text()) if a.out.is_file() else {}
    if prev.get("test") and not a.force_test:  # test-once guard: keep the recorded test result untouched
        results["test"] = prev["test"]
        print("TEST already evaluated once; carried over unchanged (", [k for k in prev["test"] if k != "note"], ")")
    elif not a.no_test:
        test_f = [f for f in cfg["split"]["test"] if f.startswith("FAULT")]
        results["test"] = {"note": "TEST: evaluated once, after the feature kind and all settings were fixed; "
                                   "only the default kind is evaluated"}
        for k in [chosen]:
            r = split_protocol("TEST (single evaluation)", "NO_FAULT5", ["NO_FAULT6"], test_f, streams, k, emb,
                               idle_gate)
            results["test"][k] = r
            print_split(r)
    results["limitations"] = ["cross-flight evaluation: battery, wind and payload conditions differ between flights",
                              "learning uses only 20 s (UAV flights are short); in-sample threshold",
                              "synthetic desk scenario is synthetic; DLPF approximated by a 2nd-order Butterworth"]
    results["wall_s"] = round(time.time() - t0, 1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print(f"\nwritten {a.out.relative_to(ROOT) if a.out.is_relative_to(ROOT) else a.out.name}")


if __name__ == "__main__":
    main()
