"""Run the experiment matrix (validation split only) and collect results into runs/summary.json.

python -m training.run_experiments --only E03,E04 --seeds 1,2,3 --jobs 2

Every experiment is a set of overrides on training/configs/tinymotionnet.json. The test split is never
used here; final test numbers come only from `python -m tiny_aero evaluate` on test-seti/.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D100 = '"~/code/tiny-aero-data/processed/uavfd_100hz_w128"'
D375 = '"~/code/tiny-aero-data/processed/uavfd_375hz_w128"'

EXPERIMENTS = {
    # id: (description, overrides)
    "E02": ("lightweight 2-layer temporal CNN, 375 Hz", [f"data_dir={D375}", "model.widths=[16,32]", "model.kernels=[7,5]"]),
    "E03": ("TinyMotionNet standard (16-32-64, maxpool), 375 Hz", [f"data_dir={D375}"]),
    "E03np": ("TinyMotionNet standard without (1,2) maxpool, 375 Hz", [f"data_dir={D375}", "model.pool=false"]),
    "E04": ("TinyMotionNet narrow (8-16-32), 375 Hz", [f"data_dir={D375}", "model.widths=[8,16,32]"]),
    "E06": ("TinyMotionNet standard, no augmentation, 375 Hz", [f"data_dir={D375}", 'augment={}']),
    "E07": ("TinyMotionNet standard + random 3D rotation augmentation, 375 Hz",
            [f"data_dir={D375}", 'augment={"rotate":1.0,"scale":0.1,"noise":0.02}']),
    "E05dc": ("TinyMotionNet standard + per-window accel DC removal, 375 Hz",
              [f"data_dir={D375}", 'preprocess={"accel_dc_removal":true}']),
    "E07dc": ("TinyMotionNet standard + accel DC removal + random 3D rotation augmentation, 375 Hz",
              [f"data_dir={D375}", 'preprocess={"accel_dc_removal":true}',
               'augment={"rotate":1.0,"scale":0.1,"noise":0.02}']),
    "E08yf": ("TinyMotionNet standard + accel DC removal + yaw/flip rotation augmentation (flat mounting), 375 Hz",
              [f"data_dir={D375}", 'preprocess={"accel_dc_removal":true}',
               'augment={"rotate":1.0,"rotate_mode":"yaw_flip","scale":0.1,"noise":0.02}']),
    "E08yfw": ("E08yf with wider net (24-48-96), 375 Hz",
               [f"data_dir={D375}", 'preprocess={"accel_dc_removal":true}', "model.widths=[24,48,96]",
                'augment={"rotate":1.0,"rotate_mode":"yaw_flip","scale":0.1,"noise":0.02}']),
    "R100": ("TinyMotionNet standard at 100 Hz (sample-rate ablation)", [f"data_dir={D100}"]),
}


def run_one(exp: str, seed: int, threads: int) -> dict:
    desc, ovs = EXPERIMENTS[exp]
    out = ROOT / "runs" / f"{exp}_s{seed}"
    if (out / "run.json").is_file():
        return json.loads((out / "run.json").read_text())
    cmd = [sys.executable, "-m", "training.train", "--config", "training/configs/tinymotionnet.json",
           "--seed", str(seed), "--out", str(out), "--set", f'experiment_id="{exp}"',
           "--set", f"train.threads={threads}"]
    for o in ovs:
        cmd += ["--set", o]
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "train.log", "w") as log:
        rc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        return {"experiment_id": exp, "seed": seed, "error": f"exit {rc}, see {out/'train.log'}"}
    return json.loads((out / "run.json").read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(EXPERIMENTS))
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    jobs = [(e, int(s)) for e in a.only.split(",") for s in a.seeds.split(",")]
    with ThreadPoolExecutor(a.jobs) as ex:
        results = list(ex.map(lambda js: run_one(*js, a.threads), jobs))
    summary = {}
    for r in results:
        if "error" in r:
            print("FAILED", r)
            continue
        e = r["experiment_id"]
        summary.setdefault(e, {"description": EXPERIMENTS[e][0], "runs": []})["runs"].append(
            {"seed": r["seed"], "val_macro_f1": r["val"]["macro_f1"], "val_bal_acc": r["val"]["balanced_accuracy"],
             "per_class_f1": {k: v["f1"] for k, v in r["val"]["per_class"].items()}, "params": r["params"],
             "macs": r["macs"], "best_epoch": r["best_epoch"], "train_seconds": r["train_seconds"]})
    import numpy as np

    for e, s in summary.items():
        f = np.array([x["val_macro_f1"] for x in s["runs"]])
        s["val_macro_f1_mean"] = float(f.mean())
        s["val_macro_f1_std"] = float(f.std(ddof=1)) if len(f) > 1 else 0.0
        print(f"{e:6s} F1 {f.mean():.4f} ± {s['val_macro_f1_std']:.4f} (n={len(f)}) {s['description']}")
    path = ROOT / "runs" / "summary.json"
    old = json.loads(path.read_text()) if path.is_file() else {}
    old.update(summary)
    path.write_text(json.dumps(old, indent=2))


if __name__ == "__main__":
    main()
