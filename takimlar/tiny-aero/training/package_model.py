"""Package a trained checkpoint into model/: ONNX (FP32, BN folded) + manifest.json + TIDL calibration set.

python -m training.package_model --run runs/E03_s1 --version tmn-std-375hz-v1 [--model-dir model]

The TIDL calibration set is drawn ONLY from the training split (stratified, seeded) and written outside
the repo (calib .npy) for training/tidl/compile_tidl.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tiny_aero.contracts import CHANNELS, ModelManifest  # noqa: E402
from training.export_onnx import export, parity  # noqa: E402
from training.prepare_data import inject_impact  # noqa: E402
from training.tinymotionnet import TinyMotionNet, count_macs, count_params  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--model-dir", type=Path, default=ROOT / "model")
    ap.add_argument("--calib-out", type=Path, default=Path("~/code/tiny-aero-data/calib").expanduser())
    ap.add_argument("--calib-per-class", type=int, default=40)
    a = ap.parse_args()
    run = json.loads((a.run / "run.json").read_text())
    ck = torch.load(a.run / "best.pt", map_location="cpu", weights_only=False)
    model = TinyMotionNet(**ck["model_cfg"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    ref = TinyMotionNet(**ck["model_cfg"])
    ref.load_state_dict(ck["state_dict"])
    ref.eval()
    a.model_dir.mkdir(parents=True, exist_ok=True)
    onnx_name = "tinymotionnet.onnx"
    onnx_path = a.model_dir / onnx_name
    export(model, onnx_path, ck["window"])
    err = parity(ref, onnx_path, ck["window"])
    if err > 1e-4:
        raise SystemExit(f"ONNX parity failed: {err}")
    digest = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    man = ModelManifest(
        model_version=a.version, onnx_file=onnx_name, onnx_sha256=digest, classes=list(ck["classes"]),
        sample_rate_hz=float(ck["sample_rate_hz"]), window=int(ck["window"]), channels=list(CHANNELS),
        norm_mean=[float(v) for v in ck["norm_mean"]], norm_std=[float(v) for v in ck["norm_std"]],
        input_shape=[1, 6, 1, int(ck["window"])], tidl_artifacts_dir="tidl",
        unknown_threshold=round(float(run["unknown_threshold"]), 4), normal_class="normal",
        accel_dc_removal=bool(ck.get("accel_dc_removal", False)),
        idle_gate=None,
        extra={"experiment_id": run["experiment_id"], "seed": run["seed"], "git_sha": run["git_sha"],
               "params": count_params(ref), "macs": count_macs(ref, int(ck["window"])),
               "val_macro_f1": run["val"]["macro_f1"], "checkpoint_sha256": run["checkpoint_sha256"],
               "onnx_parity_max_abs": err, "dataset_sha256": run["dataset_sha256"]},
    )
    # idle gate from TRAIN operating windows only: half of the minimum AC RMS
    from tiny_aero.preprocessing import ac_rms

    dtr = np.load(Path(run["config"]["data_dir"]).expanduser() / "train.npz")
    rms = np.array([ac_rms(w) for w in dtr["x"][dtr["y"] < 2]])
    man.idle_gate = {"acc_ac_rms": round(0.5 * float(rms[:, 0].min()), 5),
                     "gyro_ac_rms": round(0.5 * float(rms[:, 1].min()), 5),
                     "source": "0.5 x min over train operating windows"}
    man.save(a.model_dir / "manifest.json")

    # calibration tensors from TRAIN only, normalized exactly like the runtime does
    data_dir = Path(run["config"]["data_dir"]).expanduser()
    d = np.load(data_dir / "train.npz")
    x, y = d["x"], d["y"]
    rng = np.random.default_rng(7)
    sel = []
    for k in (0, 1):
        idx = np.where(y == k)[0]
        sel += rng.choice(idx, size=min(a.calib_per_class, len(idx)), replace=False).tolist()
    xs = [x[i] for i in sel]
    for j in rng.choice(len(x), size=a.calib_per_class, replace=False):
        xs.append(inject_impact(x[j], rng, man.sample_rate_hz)[0])
    xs = np.stack(xs)
    mean, std = np.asarray(man.norm_mean, np.float32), np.asarray(man.norm_std, np.float32)
    from tiny_aero.preprocessing import batch_to_input

    xn = batch_to_input(xs, mean, std, man.accel_dc_removal)
    rng.shuffle(xn)
    a.calib_out.mkdir(parents=True, exist_ok=True)
    calib = a.calib_out / f"{a.version}_calib.npy"
    np.save(calib, xn)
    print(json.dumps({"onnx": str(onnx_path), "sha256": digest, "parity": err, "manifest": str(a.model_dir / 'manifest.json'),
                      "calib": str(calib), "calib_shape": list(xn.shape)}, indent=2))


if __name__ == "__main__":
    main()
