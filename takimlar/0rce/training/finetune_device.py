"""Fine-tune a UAV-trained TinyMotionNet on recordings made with the board's own ICM-20948.

Recordings come from `python -m tiny_aero record --out rec/normal_01.csv --label normal ...`
(CSV + sidecar JSON with the label). Each recording file is one group: windows of a recording never
end up in both the fine-tune and the held-out set. Evaluation is leave-one-recording-out per class.
Device recordings are NEVER added to test-seti/ (the official test set stays UAV-FD only).

python -m training.finetune_device --base runs/E07dc_s1 --recordings ~/code/tiny-aero-data/device \
    --out runs/FT_device_s1 [--freeze-features] [--epochs 30]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tiny_aero.io_csv import read_imu_csv  # noqa: E402
from tiny_aero.metrics import classification_report  # noqa: E402
from tiny_aero.preprocessing import batch_to_input, resample_uniform  # noqa: E402
from training.tinymotionnet import TinyMotionNet  # noqa: E402


def load_recordings(folder: Path, classes, fs: float, window: int, stride: int):
    xs, ys, gs = [], [], []
    for csv_path in sorted(folder.glob("*.csv")):
        side = csv_path.with_suffix(".json")
        if not side.is_file():
            print(f"skip {csv_path.name}: no label sidecar")
            continue
        meta = json.loads(side.read_text())
        if str(meta.get("source", "")).startswith("dryrun-sim:"):
            print(f"skip {csv_path.name}: simulated dry-run recording, not real sensor data")
            continue
        label = meta["label"]
        if label not in classes:
            print(f"skip {csv_path.name}: label {label!r} not in {classes}")
            continue
        t, x = read_imu_csv(csv_path)
        tg, xg = resample_uniform(t, x, fs)
        for s in range(0, len(xg) - window + 1, stride):
            xs.append(xg[s:s + window])
            ys.append(classes.index(label))
            gs.append(csv_path.stem)
    if not xs:
        raise SystemExit("no usable recordings")
    return np.stack(xs).astype(np.float32), np.asarray(ys), np.asarray(gs)


def train_model(base_ck, x, y, epochs, freeze, lr, seed):
    torch.manual_seed(seed)
    m = TinyMotionNet(**base_ck["model_cfg"])
    m.load_state_dict(base_ck["state_dict"])
    if freeze:
        for p in m.features.parameters():
            p.requires_grad = False
    mean = np.asarray(base_ck["norm_mean"], np.float32)
    std = np.asarray(base_ck["norm_std"], np.float32)
    dc = bool(base_ck.get("accel_dc_removal", False))
    xt = torch.from_numpy(batch_to_input(x, mean, std, dc))
    yt = torch.from_numpy(y).long()
    counts = np.bincount(y, minlength=base_ck["model_cfg"]["n_classes"]).astype(float)
    w = torch.tensor(np.where(counts > 0, counts.sum() / np.maximum(counts, 1) / len(counts), 0.0), dtype=torch.float32)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    lossf = nn.CrossEntropyLoss(weight=w)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        m.train()
        if freeze:
            m.features.eval()  # keep BN statistics from the UAV training
        perm = rng.permutation(len(xt))
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]
            opt.zero_grad()
            lossf(m(xt[idx]), yt[idx]).backward()
            opt.step()
    m.eval()
    return m, mean, std, dc


@torch.no_grad()
def predict(m, x, mean, std, dc):
    return m(torch.from_numpy(batch_to_input(x, mean, std, dc))).argmax(1).numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--recordings", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--freeze-features", action="store_true")
    ap.add_argument("--stride", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    ck = torch.load(a.base / "best.pt", map_location="cpu", weights_only=False)
    classes, fs, W = ck["classes"], float(ck["sample_rate_hz"]), int(ck["window"])
    x, y, g = load_recordings(a.recordings.expanduser(), classes, fs, W, a.stride)
    groups = sorted(set(g.tolist()))
    print(f"{len(x)} windows from {len(groups)} recordings; counts {np.bincount(y, minlength=len(classes)).tolist()}")

    # baseline (no fine-tuning) and leave-one-recording-out fine-tuning
    base_m = TinyMotionNet(**ck["model_cfg"])
    base_m.load_state_dict(ck["state_dict"])
    base_m.eval()
    mean, std = np.asarray(ck["norm_mean"], np.float32), np.asarray(ck["norm_std"], np.float32)
    dc = bool(ck.get("accel_dc_removal", False))
    base_rep = classification_report(y, predict(base_m, x, mean, std, dc), classes)
    y_true, y_pred = [], []
    for held in groups:
        tr, te = g != held, g == held
        if len(set(y[tr].tolist())) < 2:
            continue
        m, mu, sd, dcf = train_model(ck, x[tr], y[tr], a.epochs, a.freeze_features, a.lr, a.seed)
        y_true += y[te].tolist()
        y_pred += predict(m, x[te], mu, sd, dcf).tolist()
    loro = classification_report(y_true, y_pred, classes) if y_true else None
    final, *_ = train_model(ck, x, y, a.epochs, a.freeze_features, a.lr, a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    torch.save({**ck, "state_dict": final.state_dict(), "finetuned_on": groups}, a.out / "best.pt")
    res = {"experiment_id": "FT_device", "base": str(a.base), "recordings": groups, "seed": a.seed,
           "freeze_features": a.freeze_features, "no_finetune": base_rep, "leave_one_recording_out": loro,
           "note": "device recordings are separate from the UAV-FD test set"}
    (a.out / "finetune.json").write_text(json.dumps(res, indent=2))
    # run.json so training.package_model can package the fine-tuned model; the UNKNOWN threshold is
    # re-estimated on the device recordings (2nd percentile of correct max-softmax).
    with torch.no_grad():
        pr = torch.softmax(final(torch.from_numpy(batch_to_input(x, mean, std, dc))), 1).numpy()
    ok = pr.argmax(1) == y
    import hashlib
    import subprocess as _sp

    base_run = json.loads((a.base / "run.json").read_text())
    run = {**base_run, "experiment_id": "FT_device", "seed": a.seed,
           "unknown_threshold": float(np.percentile(pr.max(1)[ok], 2)) if ok.any() else 0.0,
           "val": loro or base_rep, "checkpoint": str(a.out / "best.pt"),
           "checkpoint_sha256": hashlib.sha256((a.out / "best.pt").read_bytes()).hexdigest(),
           "git_sha": _sp.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
           "finetune": {"recordings": groups, "freeze_features": a.freeze_features}}
    (a.out / "run.json").write_text(json.dumps(run, indent=2))
    print(json.dumps({"no_finetune_macro_f1": base_rep["macro_f1"],
                      "loro_macro_f1": loro["macro_f1"] if loro else None}))


if __name__ == "__main__":
    main()
