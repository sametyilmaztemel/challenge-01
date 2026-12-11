"""Train TinyMotionNet on the prepared UAV-FD windows (flight-level split).

python -m training.train --config training/configs/tinymotionnet.json [--seed 1] [--out runs/E03_s1]

Model selection uses the VALIDATION split only (macro F1). The test split is never loaded here.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tiny_aero.metrics import classification_report  # noqa: E402
from training.prepare_data import inject_impact  # noqa: E402
from training import flight_augment  # noqa: E402
from training.provenance import git_commit  # noqa: E402
from training.tinymotionnet import TinyMotionNet, count_macs, count_params  # noqa: E402


def git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        return "unknown"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    a, b, c, d = q
    return np.array([[a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)],
                     [2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)],
                     [2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d]])


def yaw_flip_rotation(rng: np.random.Generator) -> np.ndarray:
    """Board lying flat: arbitrary in-plane (yaw) angle, optionally upside down (180 deg about x)."""
    th = rng.uniform(0, 2 * np.pi)
    c, s = np.cos(th), np.sin(th)
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    flip = np.diag([1.0, -1.0, -1.0]) if rng.random() < 0.5 else np.eye(3)
    return rz @ flip


def augment_batch(x: np.ndarray, rng: np.random.Generator, cfg: dict, fs: float = 375.0) -> np.ndarray:
    """x[B,W,6] in SI units. Rigid rotations keep accel/gyro physically consistent.

    Optional flight-level augmentations (ADR-0021; off unless present in cfg, so default runs are unchanged):
    "group_gain": [lo, hi], "time_scale": {"p", "lo", "hi"}, "band_noise": {"p", "f_lo", "f_hi", "bw", "rel_max"}.
    """
    x = x.copy()
    if cfg.get("rotate"):
        for i in range(len(x)):
            gen = yaw_flip_rotation if cfg.get("rotate_mode", "so3") == "yaw_flip" else random_rotation
            R = gen(rng) if rng.random() < cfg["rotate"] else None
            if R is not None:
                x[i, :, :3] = x[i, :, :3] @ R.T
                x[i, :, 3:] = x[i, :, 3:] @ R.T
    if cfg.get("scale"):
        x *= rng.uniform(1 - cfg["scale"], 1 + cfg["scale"], size=(len(x), 1, 1)).astype(np.float32)
    if cfg.get("group_gain"):
        x = flight_augment.group_gain(x, rng, *cfg["group_gain"])
    if cfg.get("time_scale"):
        x = flight_augment.time_scale(x, rng, **cfg["time_scale"])
    if cfg.get("band_noise"):
        x = flight_augment.band_noise(x, rng, fs, **cfg["band_noise"])
    if cfg.get("noise"):
        x += rng.normal(0, cfg["noise"], size=x.shape).astype(np.float32) * np.array([1, 1, 1, 0.1, 0.1, 0.1], np.float32)
    return x


def load_split(proc: Path, name: str):
    d = np.load(proc / f"{name}.npz", allow_pickle=False)
    return d["x"].astype(np.float32), d["y"].astype(np.int64), d["g"]


DC_REMOVAL = False  # set from cfg["preprocess"]["accel_dc_removal"] in main()


def to_nchw(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> torch.Tensor:
    if DC_REMOVAL:
        x = x.copy()
        x[..., :3] -= x[..., :3].mean(axis=-2, keepdims=True)
    xn = (x - mean) / std
    return torch.from_numpy(np.ascontiguousarray(np.transpose(xn, (0, 2, 1))[:, :, None, :]).astype(np.float32))


@torch.no_grad()
def predict(model, x, mean, std, device, bs=1024):
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        out.append(torch.softmax(model(to_nchw(x[i:i+bs], mean, std).to(device)), dim=1).cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--set", action="append", default=[], help="override, e.g. model.widths=[8,16,32]")
    ap.add_argument("--save-last", action="store_true",
                    help="also save the final-epoch checkpoint as last.pt (ADR-0020 LOMO; training is unchanged)")
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    for ov in a.set:
        k, v = ov.split("=", 1)
        node = cfg
        *path, last = k.split(".")
        for p in path:
            node = node[p]
        node[last] = json.loads(v)
    seed = a.seed if a.seed is not None else cfg["seed"]
    set_seed(seed)
    rng = np.random.default_rng(seed)
    out = a.out or ROOT / "runs" / f"{cfg['experiment_id']}_s{seed}"
    out.mkdir(parents=True, exist_ok=True)

    proc = Path(cfg["data_dir"]).expanduser()
    dman = json.loads((proc / "dataset_manifest.json").read_text())
    classes = dman["classes"]
    mean = np.asarray(dman["norm_mean"], np.float32)
    std = np.asarray(dman["norm_std"], np.float32)
    fs = float(dman["config"]["sample_rate_hz"])
    global DC_REMOVAL
    DC_REMOVAL = bool(cfg.get("preprocess", {}).get("accel_dc_removal", False))
    xtr, ytr, gtr = load_split(proc, "train")
    if DC_REMOVAL:  # normalization stats must describe the DC-removed train signal (train only)
        xdc = xtr.copy()
        xdc[..., :3] -= xdc[..., :3].mean(axis=-2, keepdims=True)
        mean = xdc.reshape(-1, 6).mean(0).astype(np.float32)
        std = np.maximum(xdc.reshape(-1, 6).std(0), 1e-3).astype(np.float32)
        del xdc
    xva, yva, gva = load_split(proc, "val")
    assert not set(gtr.tolist()) & set(gva.tolist()), "train/val flight leakage"
    imp = classes.index("impact_or_shock")

    # fixed pool of train impacts (from train windows only)
    t0 = time.time()
    n_imp = int(len(xtr) * cfg["train"]["impact_fraction"] / (1 - cfg["train"]["impact_fraction"]))
    pool_rng = np.random.default_rng(seed + 1000)
    src = pool_rng.choice(len(xtr), size=n_imp, replace=False)
    ximp = np.stack([inject_impact(xtr[j], pool_rng, fs)[0] for j in src])
    xall = np.concatenate([xtr, ximp])
    yall = np.concatenate([ytr, np.full(n_imp, imp)])
    print(f"train={len(xall)} (impacts {n_imp}, built in {time.time()-t0:.1f}s) val={len(xva)}", flush=True)

    device = torch.device(cfg["train"].get("device", "cpu"))
    torch.set_num_threads(int(cfg["train"].get("threads", 4)))
    mcfg = {"n_classes": len(classes), **cfg["model"]}
    model = TinyMotionNet(**mcfg).to(device)
    counts = np.bincount(yall, minlength=len(classes)).astype(np.float64)
    weights = torch.tensor(counts.sum() / (len(classes) * counts), dtype=torch.float32, device=device)
    lossf = nn.CrossEntropyLoss(weight=weights, label_smoothing=cfg["train"].get("label_smoothing", 0.0))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])
    epochs = cfg["train"]["epochs"]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["train"]["lr"], total_steps=epochs * int(np.ceil(len(xall) / cfg["train"]["batch_size"])))
    mixup_alpha = float(cfg["train"].get("mixup_alpha", 0.0))
    best, best_ep, patience, hist = -1.0, -1, cfg["train"]["patience"], []
    t_start = time.time()
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(xall))
        tot, nb = 0.0, 0
        for i in range(0, len(perm), cfg["train"]["batch_size"]):
            idx = perm[i:i + cfg["train"]["batch_size"]]
            xb = augment_batch(xall[idx], rng, cfg.get("augment", {}), fs)
            xb_t = to_nchw(xb, mean, std).to(device)
            yb = torch.from_numpy(yall[idx]).to(device)
            opt.zero_grad()
            if mixup_alpha > 0:  # ADR-0021 (C): input mixup in the normalised space
                lam = flight_augment.mixup_lambda(rng, mixup_alpha)
                pi = torch.from_numpy(rng.permutation(len(idx))).to(device)
                logits = model(lam * xb_t + (1 - lam) * xb_t[pi])
                loss = lam * lossf(logits, yb) + (1 - lam) * lossf(logits, yb[pi])
            else:
                loss = lossf(model(xb_t), yb)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss)
            nb += 1
        pva = predict(model, xva, mean, std, device)
        with torch.no_grad():
            vloss = float(nn.functional.nll_loss(torch.log(torch.from_numpy(pva) + 1e-9), torch.from_numpy(yva)))
        rep = classification_report(yva, pva.argmax(1), classes)
        hist.append({"epoch": ep, "train_loss": tot / nb, "val_loss": vloss, "val_macro_f1": rep["macro_f1"],
                     "val_bal_acc": rep["balanced_accuracy"]})
        print(f"ep {ep:3d} loss {tot/nb:.4f} vloss {vloss:.4f} vF1 {rep['macro_f1']:.4f} vBA {rep['balanced_accuracy']:.4f}", flush=True)
        if rep["macro_f1"] > best:
            best, best_ep = rep["macro_f1"], ep
            torch.save({"state_dict": model.state_dict(), "model_cfg": mcfg, "classes": classes, "epoch": ep,
                        "norm_mean": mean.tolist(), "norm_std": std.tolist(), "sample_rate_hz": fs,
                        "accel_dc_removal": DC_REMOVAL,
                        "window": int(dman["config"]["window"])}, out / "best.pt")
        elif ep - best_ep >= patience:
            print(f"early stop at {ep} (best {best_ep})")
            break
    train_s = time.time() - t_start
    if a.save_last:
        torch.save({"state_dict": model.state_dict(), "model_cfg": mcfg, "classes": classes, "epoch": ep,
                    "norm_mean": mean.tolist(), "norm_std": std.tolist(), "sample_rate_hz": fs,
                    "accel_dc_removal": DC_REMOVAL, "window": int(dman["config"]["window"])}, out / "last.pt")

    ck = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["state_dict"])
    model.to(device)
    pva = predict(model, xva, mean, std, device)
    rep = classification_report(yva, pva.argmax(1), classes)
    # UNKNOWN threshold from validation: 2nd percentile of max-softmax on correctly classified windows
    conf = pva.max(1)
    correct = pva.argmax(1) == yva
    unk = float(np.percentile(conf[correct], 2)) if correct.any() else 0.0
    import hashlib

    run = {
        "experiment_id": cfg["experiment_id"], "seed": seed, "git_sha": git_sha(),
        "git_commit": git_commit(),  # full hash + "-dirty" if the tree had uncommitted changes
        "config": cfg,
        "dataset_sha256": {s: dman["splits"][s]["sha256"] for s in ("train", "val")},
        "classes": classes, "params": count_params(model), "macs": count_macs(model, int(dman["config"]["window"])),
        "best_epoch": best_ep, "train_seconds": train_s, "val": rep, "unknown_threshold": unk,
        "history": hist, "checkpoint": str(out / "best.pt"),
        "checkpoint_sha256": hashlib.sha256((out / "best.pt").read_bytes()).hexdigest(),
        "env": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
                "machine": platform.machine(), "device": str(device)},
    }
    (out / "run.json").write_text(json.dumps(run, indent=2))
    print(json.dumps({"experiment": cfg["experiment_id"], "seed": seed, "val_macro_f1": rep["macro_f1"],
                      "val_bal_acc": rep["balanced_accuracy"], "params": run["params"], "best_epoch": best_ep}))


if __name__ == "__main__":
    main()
