"""Board-day model update: adapt the deployed 3-output model to recordings made with the O1's own IMU.

Only the classification head (Linear 96->3) is re-fitted; the trunk is frozen. Consequences, checked below:
  * severity_logits and embedding outputs stay identical to the deployed model (severity head untouched);
  * the TIDL partitioning cannot change (same graph, only Gemm weights differ);
  * with few minutes of recordings the risk of over-fitting is limited to 291 parameters.

Forgetting control: UAV train windows (with injected impacts) are mixed in as rehearsal, and the
UAV VALIDATION macro F1 before/after is reported. The UAV test set is never read here.

Evaluation of the adaptation itself: leave-one-recording-out (each recording file is one group).

The result is a CANDIDATE model directory (never model/ itself):
    tinymotionnet.onnx, manifest.json (tidl_artifacts_dir=None until TIDL is recompiled),
    ood.json / health_calibration.json re-bound to the new ONNX (inherited, see notes), calib.npy,
    device_update.json (all numbers).

python -m training.device_update --recordings ~/code/tiny-aero-data/device --out ~/code/tiny-aero-data/model_candidates/ftdev
Then: TIDL compile (training/tidl/run_on_host.sh <out>/tinymotionnet.onnx <out>/calib.npy ...),
      python -m training.tidl.install_artifacts --compile-dir <...> --model-dir <out>,
      evaluate the candidate with --model-dir <out>, and only then replace model/.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tiny_aero.metrics import classification_report  # noqa: E402
from tiny_aero.preprocessing import batch_to_input  # noqa: E402
from training.finetune_device import load_recordings  # noqa: E402
from training.prepare_data import inject_impact  # noqa: E402
from training.severity import SeverityNet, export_multi  # noqa: E402
from training.tinymotionnet import TinyMotionNet  # noqa: E402

DEFAULT_BASE = ROOT / "runs" / "E08yfw_s2" / "best.pt"
DEFAULT_HEAD = ROOT / "runs" / "severity" / "chosen_head.pt"
DEFAULT_DATA = Path("~/code/tiny-aero-data/processed/uavfd_375hz_w128").expanduser()


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_model(base_path: Path, head_path: Path):
    ck = torch.load(base_path, map_location="cpu", weights_only=False)
    base = TinyMotionNet(**ck["model_cfg"])
    base.load_state_dict(ck["state_dict"])
    base.eval()
    hd = torch.load(head_path, map_location="cpu", weights_only=False)
    net = SeverityNet(base, hd["head_kind"])
    net.severity_head.load_state_dict(hd["severity_head"])
    net.eval()
    return net, ck, hd


@torch.no_grad()
def embed(net: SeverityNet, xn: np.ndarray, bs: int = 1024) -> torch.Tensor:
    out = [net.embed(torch.from_numpy(xn[i:i + bs])) for i in range(0, len(xn), bs)]
    return torch.cat(out) if out else torch.zeros(0, net.head.in_features)


def fit_head(head0: nn.Linear, emb: torch.Tensor, y: np.ndarray, sample_w: np.ndarray, epochs: int, lr: float,
             seed: int) -> nn.Linear:
    torch.manual_seed(seed)
    head = copy.deepcopy(head0)
    for p in head.parameters():  # SeverityNet freezes the original head; re-enable on the copy only
        p.requires_grad_(True)
    head.train()
    yt = torch.from_numpy(y).long()
    wt = torch.from_numpy(sample_w.astype(np.float32))
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        perm = rng.permutation(len(emb))
        for i in range(0, len(perm), 128):
            idx = torch.from_numpy(perm[i:i + 128])
            opt.zero_grad()
            loss = (nn.functional.cross_entropy(head(emb[idx]), yt[idx], reduction="none") * wt[idx]).sum() / wt[idx].sum()
            loss.backward()
            opt.step()
    head.eval()
    return head


def balanced_weights(y: np.ndarray, n_classes: int) -> np.ndarray:
    counts = np.bincount(y, minlength=n_classes).astype(float)
    per = np.where(counts > 0, counts.sum() / np.maximum(counts, 1) / max(1, (counts > 0).sum()), 0.0)
    return per[y]


def rehearsal_set(data_dir: Path, per_class: int, fs: float, seed: int):
    """UAV TRAIN windows (normal, vibration) + injected impacts; never val/test."""
    p = data_dir / "train.npz"
    if per_class <= 0 or not p.is_file():
        return None
    d = np.load(p, allow_pickle=False)
    x, y = d["x"], d["y"]
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for k in (0, 1):
        idx = np.where(y == k)[0]
        for i in rng.choice(idx, size=min(per_class, len(idx)), replace=False):
            xs.append(x[i])
            ys.append(k)
    for j in rng.choice(len(x), size=per_class, replace=False):
        xs.append(inject_impact(x[j], rng, fs)[0])
        ys.append(2)
    return np.stack(xs).astype(np.float32), np.asarray(ys)


def uav_val(data_dir: Path, fs: float, seed: int):
    p = data_dir / "val.npz"
    if not p.is_file():
        return None
    d = np.load(p, allow_pickle=False)
    x, y = d["x"], d["y"]
    rng = np.random.default_rng(seed + 1)
    imp = np.stack([inject_impact(x[j], rng, fs)[0] for j in rng.choice(len(x), size=min(len(x) // 3, 1000), replace=False)])
    return np.concatenate([x, imp]).astype(np.float32), np.concatenate([y, np.full(len(imp), 2)])


def run_onnx(path: Path, xn: np.ndarray) -> Dict[str, np.ndarray]:
    import onnxruntime as ort

    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    names = [o.name for o in s.get_outputs()]
    iname = s.get_inputs()[0].name
    outs = {n: [] for n in names}
    for i in range(len(xn)):
        for n, o in zip(names, s.run(None, {iname: xn[i:i + 1]})):
            outs[n].append(o[0])
    return {n: np.stack(v) for n, v in outs.items()}


def update(recordings: Path, out: Path, base_path: Path = DEFAULT_BASE, head_path: Path = DEFAULT_HEAD,
           model_dir: Path = ROOT / "model", data_dir: Path = DEFAULT_DATA, epochs: int = 60, lr: float = 3e-3,
           stride: int = 64, rehearsal_per_class: int = 600, seed: int = 0, calib_frames: int = 64,
           rehearsal_weight: float = 0.5,
           version_suffix: str = "-ftdev") -> Dict[str, object]:
    out = Path(out)
    if not 0.0 <= rehearsal_weight < 1.0:
        raise SystemExit("rehearsal_weight must be in [0, 1)")
    if out.resolve() == Path(model_dir).resolve():
        raise SystemExit("--out must not be the deployed model/ directory (write a candidate, then swap)")
    net, ck, hd = build_model(base_path, head_path)
    classes = list(ck["classes"])
    fs, W = float(ck["sample_rate_hz"]), int(ck["window"])
    mean, std = np.asarray(ck["norm_mean"], np.float32), np.asarray(ck["norm_std"], np.float32)
    dc = bool(ck.get("accel_dc_removal", False))
    deployed = json.loads((Path(model_dir) / "manifest.json").read_text())
    for k, v in (("classes", classes), ("window", W), ("sample_rate_hz", fs)):
        if deployed[k] != v:
            raise SystemExit(f"base checkpoint {k}={v} does not match deployed manifest {deployed[k]}")

    x, y, g = load_recordings(Path(recordings).expanduser(), classes, fs, W, stride)
    xn = batch_to_input(x, mean, std, dc)
    groups = sorted(set(g.tolist()))
    e_dev = embed(net, xn)
    reh = rehearsal_set(Path(data_dir), rehearsal_per_class, fs, seed)
    if reh is not None:
        e_reh = embed(net, batch_to_input(reh[0], mean, std, dc))
        y_reh = reh[1]
    else:
        e_reh, y_reh = torch.zeros(0, e_dev.shape[1]), np.zeros(0, int)

    def train_on(mask: np.ndarray) -> nn.Linear:
        e = torch.cat([e_dev[torch.from_numpy(mask)], e_reh])
        yy = np.concatenate([y[mask], y_reh])
        # device / rehearsal share of the loss = (1 - w) / w; classes balanced inside each part
        wd = balanced_weights(y[mask], len(classes))
        wr = balanced_weights(y_reh, len(classes)) if len(y_reh) else np.zeros(0)
        if len(wr):
            wd = (1.0 - rehearsal_weight) * wd / wd.sum()
            wr = rehearsal_weight * wr / wr.sum()
        return fit_head(net.head, e, yy, np.concatenate([wd, wr]), epochs, lr, seed)

    with torch.no_grad():
        pred0 = net.head(e_dev).argmax(1).numpy()
    no_ft = classification_report(y, pred0, classes)
    y_true, y_pred, skipped = [], [], []
    for held in groups:
        tr = g != held
        if len(set(y[tr].tolist())) < 2:
            skipped.append(held)
            continue
        h = train_on(tr)
        with torch.no_grad():
            y_pred += h(e_dev[torch.from_numpy(~tr)]).argmax(1).tolist()
        y_true += y[~tr].tolist()
    loro = classification_report(y_true, y_pred, classes) if y_true else None
    final_head = train_on(np.ones(len(y), bool))

    val = uav_val(Path(data_dir), fs, seed)
    forgetting = None
    if val is not None:
        e_val = embed(net, batch_to_input(val[0], mean, std, dc))
        with torch.no_grad():
            before = classification_report(val[1], net.head(e_val).argmax(1).numpy(), classes)
            after = classification_report(val[1], final_head(e_val).argmax(1).numpy(), classes)
        forgetting = {"uav_val_macro_f1_before": before["macro_f1"], "uav_val_macro_f1_after": after["macro_f1"],
                      "n": int(len(val[1])), "note": "UAV VALIDATION split + injected impacts; test set not read"}

    # ---- export candidate
    new = copy.deepcopy(net)
    new.head.load_state_dict(final_head.state_dict())
    new.eval()
    out.mkdir(parents=True, exist_ok=True)
    onnx_path = out / "tinymotionnet.onnx"
    export_multi(new, onnx_path, W, deployed.get("input_name", "imu"))
    digest = sha256(onnx_path)
    probe = xn[: min(len(xn), 64)]
    got = run_onnx(onnx_path, probe)
    ref = run_onnx(Path(model_dir) / deployed["onnx_file"], probe)
    with torch.no_grad():
        tl = new(torch.from_numpy(probe))[0].numpy()
    checks = {
        "onnx_vs_torch_logits_max_abs": float(np.abs(got["logits"] - tl).max()),
        "severity_vs_deployed_max_abs": float(np.abs(got["severity_logits"] - ref["severity_logits"]).max()),
        "embedding_vs_deployed_max_abs": float(np.abs(got["embedding"] - ref["embedding"]).max()),
        "logits_vs_deployed_max_abs": float(np.abs(got["logits"] - ref["logits"]).max()),
    }
    if checks["onnx_vs_torch_logits_max_abs"] > 1e-4:
        raise SystemExit(f"ONNX parity failed: {checks}")
    if max(checks["severity_vs_deployed_max_abs"], checks["embedding_vs_deployed_max_abs"]) > 1e-3:
        raise SystemExit(f"trunk/severity changed although frozen (wrong base checkpoint?): {checks}")

    # UNKNOWN threshold on the device recordings: 2nd percentile of correct max-softmax (as finetune_device)
    with torch.no_grad():
        pr = torch.softmax(final_head(e_dev), 1).numpy()
    ok = pr.argmax(1) == y
    unk = round(float(np.percentile(pr.max(1)[ok], 2)), 4) if ok.any() else deployed["unknown_threshold"]

    man = copy.deepcopy(deployed)
    man["model_version"] = deployed["model_version"] + version_suffix
    man["onnx_sha256"] = digest
    man["tidl_artifacts_dir"] = None  # until the candidate is compiled and installed
    man["unknown_threshold"] = unk
    man["calibration"] = None  # temperatures were fitted for the old head on UAV val; not valid any more
    extra = dict(man.get("extra") or {})
    extra.pop("tidl", None)
    extra["device_finetune"] = {
        "base_model_version": deployed["model_version"], "base_onnx_sha256": deployed["onnx_sha256"],
        "recordings": groups, "trained": "classification head only (trunk + severity head frozen)",
        "rehearsal_per_class": rehearsal_per_class if reh is not None else 0,
        "rehearsal_weight": rehearsal_weight, "epochs": epochs, "lr": lr,
        "seed": seed, "protocol": "training/device_update.py",
    }
    man["extra"] = extra
    (out / "manifest.json").write_text(json.dumps(man, indent=2) + "\n")

    notes = {}
    for name, why in (("ood.json", "band-energy features do not depend on the model; re-bound unchanged"),
                      ("health_calibration.json", "inherited from the base head (UAV train flights); "
                                                  "re-fit on device recordings if false health warnings appear")):
        src = Path(model_dir) / name
        if src.is_file():
            d = json.loads(src.read_text())
            d["onnx_sha256"] = digest
            d["inherited_from_onnx_sha256"] = deployed["onnx_sha256"]
            (out / name).write_text(json.dumps(d, indent=1) + "\n")
            notes[name] = why

    # TIDL calibration: half UAV train (incl. impacts), half device recordings; never test data
    rng = np.random.default_rng(seed + 7)
    parts = []
    if reh is not None:
        idx = rng.choice(len(reh[0]), size=min(calib_frames // 2, len(reh[0])), replace=False)
        parts.append(batch_to_input(reh[0][idx], mean, std, dc))
    idx = rng.choice(len(xn), size=min(calib_frames - sum(len(p) for p in parts), len(xn)), replace=False)
    parts.append(xn[idx])
    calib = np.concatenate(parts).astype(np.float32)
    rng.shuffle(calib)
    np.save(out / "calib.npy", calib)

    res = {"experiment_id": "device_update", "candidate_model_version": man["model_version"], "onnx_sha256": digest,
           "recordings": groups, "windows": int(len(x)), "class_counts": np.bincount(y, minlength=len(classes)).tolist(),
           "no_finetune": no_ft, "leave_one_recording_out": loro, "loro_skipped_recordings": skipped,
           "uav_forgetting": forgetting, "unknown_threshold": unk, "checks": checks, "sidecars": notes,
           "calib_shape": list(calib.shape), "base_checkpoint_sha256": sha256(base_path),
           "severity_head_sha256": sha256(head_path), "severity_head_kind": hd["head_kind"],
           "note": "device recordings are never added to test-seti/; candidate needs TIDL compile before use"}
    (out / "device_update.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--recordings", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--severity-head", type=Path, default=DEFAULT_HEAD)
    ap.add_argument("--model-dir", type=Path, default=ROOT / "model")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--stride", type=int, default=64)
    ap.add_argument("--rehearsal-per-class", type=int, default=600)
    ap.add_argument("--rehearsal-weight", type=float, default=0.5,
                    help="share of the loss given to UAV rehearsal windows (forgetting control), 0..1")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    res = update(a.recordings, a.out, a.base, a.severity_head, a.model_dir, a.data_dir, a.epochs, a.lr, a.stride,
                 a.rehearsal_per_class, a.seed, rehearsal_weight=a.rehearsal_weight)
    short = {k: res[k] for k in ("candidate_model_version", "windows", "class_counts", "checks", "uav_forgetting")}
    short["no_finetune_macro_f1"] = res["no_finetune"]["macro_f1"]
    short["loro_macro_f1"] = res["leave_one_recording_out"]["macro_f1"] if res["leave_one_recording_out"] else None
    print(json.dumps(short, indent=2))


if __name__ == "__main__":
    main()
