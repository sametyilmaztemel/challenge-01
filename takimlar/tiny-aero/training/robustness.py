"""Robustness / domain-shift checks for a trained run, on the VALIDATION split only.

python -m training.robustness --run runs/E07dc_s1 [--run ...]

Checks
* clean: validation macro-F1 (reference)
* flip180x: board mounted upside down relative to the training frame (y -> -y, z -> -z, both sensors)
* rot_random: random rigid 3D rotation per window (seeded)
* desk_rest: synthetic stationary board (gravity +z, ICM-20948-like noise) -> fraction predicted "normal"
  and fraction rejected as UNKNOWN. This is a proxy for the live desk demo, not a real measurement.
* sensor_faults: rule-based validator detection rate on validation windows with injected freeze /
  saturation / dropout-gap (validator only; never counted as model accuracy).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tiny_aero.metrics import classification_report  # noqa: E402
from tiny_aero.preprocessing import ValidatorConfig, batch_to_input, validate_window  # noqa: E402
from training.prepare_data import inject_impact  # noqa: E402
from training.tinymotionnet import TinyMotionNet  # noqa: E402
from training.train import random_rotation, yaw_flip_rotation  # noqa: E402

G0 = 9.80665


def load(run: Path):
    ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    m = TinyMotionNet(**ck["model_cfg"])
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, ck


@torch.no_grad()
def probs(model, ck, x):
    z = batch_to_input(x, np.asarray(ck["norm_mean"], np.float32), np.asarray(ck["norm_std"], np.float32),
                       bool(ck.get("accel_dc_removal", False)))
    return torch.softmax(model(torch.from_numpy(z)), 1).numpy()


def rotate(x, R):
    y = x.copy()
    y[..., :3] = x[..., :3] @ R.T
    y[..., 3:] = x[..., 3:] @ R.T
    return y


def evaluate_run(run: Path, unknown_threshold: float):
    model, ck = load(run)
    classes = ck["classes"]
    fs = float(ck["sample_rate_hz"])
    data_dir = Path(json.loads((run / "run.json").read_text())["config"]["data_dir"]).expanduser()
    v = np.load(data_dir / "val.npz")
    x, y = v["x"], v["y"]
    out = {}
    p = probs(model, ck, x)
    out["clean_macro_f1"] = classification_report(y, p.argmax(1), classes)["macro_f1"]
    flip = np.diag([1.0, -1.0, -1.0])
    out["flip180x_macro_f1"] = classification_report(y, probs(model, ck, rotate(x, flip)).argmax(1), classes)["macro_f1"]
    rng = np.random.default_rng(0)
    xr = np.stack([rotate(xi[None], random_rotation(rng))[0] for xi in x])
    out["rot_random_macro_f1"] = classification_report(y, probs(model, ck, xr).argmax(1), classes)["macro_f1"]
    xyf = np.stack([rotate(xi[None], yaw_flip_rotation(rng))[0] for xi in x])
    out["yaw_flip_macro_f1"] = classification_report(y, probs(model, ck, xyf).argmax(1), classes)["macro_f1"]

    # desk-rest proxy: ICM-20948 noise density ~230 ug/sqrtHz (accel), 0.015 dps/sqrtHz (gyro) at ~24/51 Hz BW
    n, W = 400, int(ck["window"])
    acc_sigma = 230e-6 * G0 * np.sqrt(24 * 1.57)
    gyr_sigma = 0.015 * np.pi / 180 * np.sqrt(51 * 1.57)
    rest = np.zeros((n, W, 6), np.float32)
    tilt = rng.normal(0, 0.05, size=(n, 3))
    g = np.stack([tilt[:, 0], tilt[:, 1], np.ones(n)], 1)
    g = g / np.linalg.norm(g, axis=1, keepdims=True) * G0
    rest[:, :, :3] = g[:, None, :] + rng.normal(0, acc_sigma, (n, W, 3))
    rest[:, :, 3:] = rng.normal(0, gyr_sigma, (n, W, 3)) + rng.normal(0, 0.005, (n, 1, 3))
    pr = probs(model, ck, rest)
    conf = pr.max(1)
    pred = pr.argmax(1)
    out["desk_rest_pred_normal"] = float(np.mean((pred == classes.index("normal")) & (conf >= unknown_threshold)))
    out["desk_rest_unknown"] = float(np.mean(conf < unknown_threshold))
    out["desk_rest_pred_counts"] = {c: int((pred == k).sum()) for k, c in enumerate(classes)}
    # desk knock proxy: impact injected on desk-rest windows -> fraction predicted impact
    knock = np.stack([inject_impact(r, rng, fs)[0] for r in rest[:200]])
    out["desk_knock_pred_impact"] = float(np.mean(probs(model, ck, knock).argmax(1) == classes.index("impact_or_shock")))

    # rule-based validator on injected sensor faults (validator only)
    vcfg = ValidatorConfig(sample_rate_hz=fs)
    t = np.arange(W) / fs
    det = {"freeze": 0, "saturation": 0, "gap": 0, "clean_false_alarm": 0}
    sel = rng.choice(len(x), size=min(300, len(x)), replace=False)
    for j in sel:
        xi = x[j].copy()
        det["clean_false_alarm"] += int(not validate_window(t, xi, vcfg).ok)
        xf = xi.copy()
        s = rng.integers(0, W - 40)
        xf[s:s + 40] = xf[s]
        det["freeze"] += int("frozen_accel" in validate_window(t, xf, vcfg).issues)
        xs = xi.copy()
        xs[rng.integers(0, W), rng.integers(0, 3)] = 16 * G0
        det["saturation"] += int("saturation" in validate_window(t, xs, vcfg).issues)
        tg = t.copy()
        tg[rng.integers(10, W - 10):] += 0.1
        det["gap"] += int("timestamp_gap" in validate_window(tg, xi, vcfg).issues)
    out["validator_detection_rate"] = {k: v / len(sel) for k, v in det.items()}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, action="append", required=True)
    a = ap.parse_args()
    res = {}
    for r in a.run:
        rj = json.loads((r / "run.json").read_text())
        res[r.name] = evaluate_run(r, float(rj.get("unknown_threshold", 0.0)))
        print(r.name, json.dumps(res[r.name]))
    out = ROOT / "runs" / "robustness.json"
    old = json.loads(out.read_text()) if out.is_file() else {}
    old.update(res)
    out.write_text(json.dumps(old, indent=2))


if __name__ == "__main__":
    main()
