"""Regenerate the TIDL host-emulation input set val_emul_258.npy (REP-02).

    python -m training.make_val_emul [--out ~/code/tiny-aero-data/calib]

86 windows per class from the VALIDATION split (never test), drawn with numpy default_rng(11), per class in
class order, without replacement, then normalised exactly like the runtime (manifest mean/std, accel DC
removal) into the ONNX layout [B, 6, 1, N]. Labels go to val_emul_258_labels.npy.

This recipe was reconstructed after the fact: the original file had no generating script. The output of this
script was checked (2026-12-11) to be byte-identical to the val_emul_258.npy / _labels.npy kept in the calib
data folder and used for the TIDL emulation runs (npy SHA256 129fddc4c21892ce..., labels 6fef7ccbe6611648...;
see docs/REPRODUCIBILITY.md §4). It prints the SHA256 of both outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tiny_aero.preprocessing import batch_to_input  # noqa: E402

SEED = 11
PER_CLASS = 86


def build(val_npz: Path, manifest: Path):
    m = json.loads(manifest.read_text(encoding="utf-8"))
    v = np.load(val_npz)
    y_all = v["y"]
    rng = np.random.default_rng(SEED)
    idx = np.concatenate([rng.choice(np.where(y_all == k)[0], PER_CLASS, replace=False)
                          for k in range(len(m["classes"]))])
    x = batch_to_input(v["x"][idx], np.asarray(m["norm_mean"]), np.asarray(m["norm_std"]),
                       bool(m.get("accel_dc_removal", False)))
    return x, y_all[idx], idx


def _npy_sha256(a: np.ndarray) -> str:
    buf = io.BytesIO()
    np.save(buf, a)
    return hashlib.sha256(buf.getvalue()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", type=Path, default=Path("~/code/tiny-aero-data/processed/uavfd_375hz_w128/val.npz"))
    ap.add_argument("--manifest", type=Path, default=ROOT / "model" / "manifest.json")
    ap.add_argument("--out", type=Path, default=Path("~/code/tiny-aero-data/calib"))
    a = ap.parse_args()
    x, y, _ = build(a.val.expanduser(), a.manifest)
    out = a.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "val_emul_258.npy", x)
    np.save(out / "val_emul_258_labels.npy", y)
    print(json.dumps({"x_shape": list(x.shape), "per_class": np.bincount(y).tolist(),
                      "val_emul_258.npy_sha256": _npy_sha256(x),
                      "val_emul_258_labels.npy_sha256": _npy_sha256(y)}, indent=2))


if __name__ == "__main__":
    main()
