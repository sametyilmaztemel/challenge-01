"""Damage-severity head on the frozen TinyMotionNet trunk + multi-output ONNX (ADR-0008, pre-registered).

python -m training.severity select [--checkpoint runs/E08yfw_s2/best.pt] [--out runs/severity] \
    [--candidate ~/code/tiny-aero-data/model_candidates/severity_v1]
python -m training.severity test   # the single pre-registered TEST evaluation (refuses to run twice)

`select` uses the TRAIN split for fitting and the VALIDATION split for every choice (head type, epoch, seed,
logistic-regression C). The test split is never loaded by `select`.

Labels come from the flight id (real windows only, semi-synthetic impact windows y==2 excluded):
NO_FAULT* -> 0 "yok", FAULT_M*_5 -> 1 "hafif", FAULT_M*_10 -> 2 "agir".

Exported ONNX (opset 11, static [1,6,1,W], input "imu") outputs, in order:
"logits" (original classification head, unchanged), "severity_logits" [1,3], "embedding" [1,C] (GAP output).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tiny_aero.metrics import classification_report  # noqa: E402
from tiny_aero.preprocessing import batch_to_input  # noqa: E402
from training.export_onnx import OPSET, fold_bn  # noqa: E402
from training.tinymotionnet import TinyMotionNet  # noqa: E402
from training.train import augment_batch  # noqa: E402

SEVERITY_CLASSES = ["yok", "hafif", "agir"]
OUTPUT_NAMES = ["logits", "severity_logits", "embedding"]
AUGMENT = {"rotate": 1.0, "rotate_mode": "yaw_flip", "scale": 0.1, "noise": 0.02}
HEAD_TYPES = ("linear", "mlp32")
SEEDS = (1, 2, 3)
DATA_DIR = Path("~/code/tiny-aero-data/processed/uavfd_375hz_w128").expanduser()
DEFAULT_CKPT = ROOT / "runs" / "E08yfw_s2" / "best.pt"
DEFAULT_OUT = ROOT / "runs" / "severity"
DEFAULT_CANDIDATE = Path("~/code/tiny-aero-data/model_candidates/severity_v1").expanduser()
IMPACT_LABEL = 2  # y==2 in the processed splits marks semi-synthetic impact windows

_FAULT_RE = re.compile(r"^FAULT_M\d+_(5|10)$")


def severity_label(flight_id: str) -> int:
    """Flight id -> severity class index (0 yok, 1 hafif, 2 agir). Raises on unknown ids."""
    fid = str(flight_id)
    if fid.startswith("NO_FAULT"):
        return 0
    m = _FAULT_RE.match(fid)
    if m is None:
        raise ValueError(f"cannot derive severity from flight id {fid!r}")
    return 1 if m.group(1) == "5" else 2


def severity_labels(flight_ids: Sequence[str]) -> np.ndarray:
    return np.asarray([severity_label(g) for g in flight_ids], dtype=np.int64)


def real_severity_split(x: np.ndarray, y: np.ndarray, g: np.ndarray):
    """Keep real windows only (drop y==2 impact windows); return x, severity labels, flight ids."""
    keep = y != IMPACT_LABEL
    return x[keep], severity_labels(g[keep]), g[keep]


def make_head(kind: str, in_features: int, n_out: int = 3) -> nn.Module:
    if kind == "linear":
        return nn.Linear(in_features, n_out)
    if kind == "mlp32":
        return nn.Sequential(nn.Linear(in_features, 32), nn.ReLU(), nn.Linear(32, n_out))
    raise ValueError(f"unknown head type {kind!r}")


class SeverityNet(nn.Module):
    """Frozen TinyMotionNet trunk + original classification head + new severity head.

    forward(x) -> (logits, severity_logits, embedding).
    """

    def __init__(self, base: TinyMotionNet, head_kind: str):
        super().__init__()
        self.features = base.features
        self.gap = base.gap
        self.dropout = base.dropout
        self.head = base.head
        self.head_kind = head_kind
        self.severity_head = make_head(head_kind, base.head.in_features, len(SEVERITY_CLASSES))
        for mod in (self.features, self.head):
            for p in mod.parameters():
                p.requires_grad_(False)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return torch.flatten(self.gap(self.features(x)), 1)

    def forward(self, x: torch.Tensor):
        emb = self.embed(x)
        return self.head(self.dropout(emb)), self.severity_head(emb), emb

    def train(self, mode: bool = True):  # the trunk (BN stats, dropout) always stays in eval mode
        super().train(False)
        self.severity_head.train(mode)
        return self


def load_base(ckpt_path: Path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    base = TinyMotionNet(**ck["model_cfg"])
    base.load_state_dict(ck["state_dict"])
    base.eval()
    return base, ck


def load_split(name: str, data_dir: Path = DATA_DIR):
    d = np.load(data_dir / f"{name}.npz", allow_pickle=False)
    return d["x"].astype(np.float32), d["y"].astype(np.int64), d["g"]


class Prep:
    def __init__(self, ck: dict):
        self.mean = np.asarray(ck["norm_mean"], np.float32)
        self.std = np.asarray(ck["norm_std"], np.float32)
        self.dc = bool(ck.get("accel_dc_removal", False))

    def __call__(self, x: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(batch_to_input(x, self.mean, self.std, self.dc))


@torch.no_grad()
def predict_severity(model: SeverityNet, x: np.ndarray, prep: Prep, bs: int = 1024) -> np.ndarray:
    model.eval()
    out = [model(prep(x[i:i + bs]))[1].numpy() for i in range(0, len(x), bs)]
    return np.concatenate(out)


def report(y: np.ndarray, pred: np.ndarray) -> Dict[str, object]:
    rep = classification_report(y, pred, SEVERITY_CLASSES)
    return {k: rep[k] for k in ("macro_f1", "accuracy", "balanced_accuracy", "confusion_matrix")} | {
        "per_class_f1": {c: rep["per_class"][c]["f1"] for c in SEVERITY_CLASSES}}


def per_flight_accuracy(y: np.ndarray, pred: np.ndarray, g: np.ndarray) -> Dict[str, Dict[str, float]]:
    out = {}
    for f in sorted(set(g.tolist())):
        m = g == f
        out[f] = {"n": int(m.sum()), "label": SEVERITY_CLASSES[int(y[m][0])], "accuracy": float(np.mean(pred[m] == y[m])),
                  "pred_counts": {c: int(np.sum(pred[m] == i)) for i, c in enumerate(SEVERITY_CLASSES)}}
    return out


def train_head(base: TinyMotionNet, head_kind: str, seed: int, xtr, ytr, xva, yva, prep: Prep, epochs: int = 30,
               bs: int = 256, lr: float = 1e-3, wd: float = 1e-2, log=print):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SeverityNet(copy.deepcopy(base), head_kind)
    counts = np.bincount(ytr, minlength=3).astype(np.float64)
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(counts.sum() / (3 * counts), dtype=torch.float32))
    opt = torch.optim.AdamW(model.severity_head.parameters(), lr=lr, weight_decay=wd)
    best, best_ep, best_state, hist = -1.0, -1, None, []
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(xtr))
        tot, nb = 0.0, 0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            xb = prep(augment_batch(xtr[idx], rng, AUGMENT))
            with torch.no_grad():
                emb = model.embed(xb)
            loss = lossf(model.severity_head(emb), torch.from_numpy(ytr[idx]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss)
            nb += 1
        pred = predict_severity(model, xva, prep).argmax(1)
        f1 = float(classification_report(yva, pred, SEVERITY_CLASSES)["macro_f1"])
        hist.append({"epoch": ep, "train_loss": tot / nb, "val_macro_f1": f1})
        log(f"  [{head_kind} s{seed}] ep {ep:2d} loss {tot / nb:.4f} val sevF1 {f1:.4f}")
        if f1 > best:
            best, best_ep, best_state = f1, ep, copy.deepcopy(model.severity_head.state_dict())
    model.severity_head.load_state_dict(best_state)
    model.eval()
    return model, best_ep, hist


def lr_baseline(xtr, ytr, xva, yva, fs: float):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from tiny_aero.ood import features_batch

    ftr, fva = features_batch(xtr, fs), features_batch(xva, fs)
    sc = StandardScaler().fit(ftr)
    res = {}
    for c in (0.01, 0.1, 1.0, 10.0):
        clf = LogisticRegression(C=c, class_weight="balanced", max_iter=5000).fit(sc.transform(ftr), ytr)
        res[str(c)] = report(yva, clf.predict(sc.transform(fva)))
    best_c = max(res, key=lambda k: res[k]["macro_f1"])
    return {"features": f"tiny_aero.ood.features_batch ({ftr.shape[1]}-d)", "per_C": res, "chosen_C": best_c,
            "chosen_by": "val macro F1", "val": res[best_c]}


# ---------------------------------------------------------------- export / verification


def folded_copy(model: SeverityNet) -> SeverityNet:
    m = copy.deepcopy(model).eval()
    tmp = TinyMotionNet.__new__(TinyMotionNet)
    nn.Module.__init__(tmp)
    tmp.features = m.features
    fold_bn(tmp)
    m.features = tmp.features
    return m.eval()


def export_multi(model: SeverityNet, out: Path, window: int = 128, input_name: str = "imu") -> None:
    import onnx

    m = folded_copy(model)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(m, torch.zeros(1, 6, 1, window), str(out), input_names=[input_name], output_names=OUTPUT_NAMES,
                      opset_version=OPSET, do_constant_folding=True, dynamic_axes=None)
    om = onnx.load(str(out))
    onnx.checker.check_model(om)
    onnx.shape_inference.infer_shapes(om)


def onnx_op_types(path: Path) -> List[str]:
    import onnx

    return [n.op_type for n in onnx.load(str(path)).graph.node]


def run_onnx(path: Path, xs_nchw: np.ndarray, output: str = "logits") -> np.ndarray:
    """Run one window at a time (static batch 1); return the named output stacked [N, ...]."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    return np.concatenate([sess.run([output], {name: xs_nchw[i:i + 1]})[0] for i in range(len(xs_nchw))])


def logits_identity(onnx_a: Path, onnx_b: Path, xs_nchw: np.ndarray) -> float:
    """Max |logits_a - logits_b| over xs (FP32, CPU EP). 0.0 means bit-identical."""
    a = run_onnx(onnx_a, xs_nchw, "logits")
    b = run_onnx(onnx_b, xs_nchw, "logits")
    return float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max())


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- commands


def cmd_select(a) -> None:
    out: Path = a.out
    if (out / "test_once.json").exists() and not a.force:  # test-once guard (selection must precede the test)
        raise SystemExit("test_once.json exists: selection is frozen after the single test evaluation (use --force)")
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "select.log", "w")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")

    torch.set_num_threads(a.threads)
    base, ck = load_base(a.checkpoint)
    prep = Prep(ck)
    fs = float(ck["sample_rate_hz"])
    xtr, ytr, gtr = real_severity_split(*load_split("train"))
    xva, yva, gva = real_severity_split(*load_split("val"))
    assert not set(gtr.tolist()) & set(gva.tolist()), "train/val flight leakage"
    log(f"train real={len(xtr)} counts={np.bincount(ytr, minlength=3).tolist()} | "
        f"val real={len(xva)} counts={np.bincount(yva, minlength=3).tolist()}")

    t0 = time.time()
    lr = lr_baseline(xtr, ytr, xva, yva, fs)
    log(f"LR baseline: C={lr['chosen_C']} val {json.dumps(lr['val'])} ({time.time() - t0:.1f}s)")

    runs, models = {}, {}
    for kind in HEAD_TYPES:
        runs[kind] = {}
        for seed in SEEDS:
            t0 = time.time()
            model, best_ep, hist = train_head(base, kind, seed, xtr, ytr, xva, yva, prep, epochs=a.epochs, log=log)
            pred = predict_severity(model, xva, prep).argmax(1)
            rep = report(yva, pred)
            runs[kind][str(seed)] = {"best_epoch": best_ep, "val": rep, "per_flight": per_flight_accuracy(yva, pred, gva),
                                     "history": hist, "seconds": time.time() - t0}
            models[(kind, seed)] = model
            log(f"{kind} seed {seed}: best ep {best_ep} val macroF1 {rep['macro_f1']:.4f} acc {rep['accuracy']:.4f} "
                f"cm {rep['confusion_matrix']}")
    summary = {}
    for kind in HEAD_TYPES:
        f1s = np.array([runs[kind][str(s)]["val"]["macro_f1"] for s in SEEDS])
        accs = np.array([runs[kind][str(s)]["val"]["accuracy"] for s in SEEDS])
        summary[kind] = {"val_macro_f1_mean": float(f1s.mean()), "val_macro_f1_std": float(f1s.std(ddof=1)),
                         "val_acc_mean": float(accs.mean()), "val_acc_std": float(accs.std(ddof=1)),
                         "per_seed_macro_f1": f1s.tolist()}
        log(f"{kind}: val macroF1 {f1s.mean():.4f} +- {f1s.std(ddof=1):.4f} (seeds {f1s.round(4).tolist()})")
    chosen_kind = max(HEAD_TYPES, key=lambda k: summary[k]["val_macro_f1_mean"])
    chosen_seed = max(SEEDS, key=lambda s: runs[chosen_kind][str(s)]["val"]["macro_f1"])
    chosen = models[(chosen_kind, chosen_seed)]
    log(f"chosen head: {chosen_kind} (best mean val macroF1), deployed seed {chosen_seed} (best val seed)")
    torch.save({"head_kind": chosen_kind, "seed": chosen_seed, "severity_head": chosen.severity_head.state_dict(),
                "base_checkpoint": str(a.checkpoint.resolve().relative_to(ROOT)) if a.checkpoint.resolve().is_relative_to(ROOT)
                else a.checkpoint.name, "base_checkpoint_sha256": sha256(a.checkpoint),
                "best_epoch": runs[chosen_kind][str(chosen_seed)]["best_epoch"]}, out / "chosen_head.pt")

    # ---- export + verification
    cand: Path = a.candidate
    cand.mkdir(parents=True, exist_ok=True)
    onnx_path = cand / "tinymotionnet.onnx"
    export_multi(chosen, onnx_path, int(ck["window"]))
    ops = onnx_op_types(onnx_path)
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    outs = [(o.name, list(o.shape)) for o in sess.get_outputs()]
    deployed_onnx = ROOT / "model" / "tinymotionnet.onnx"
    deployed_man = json.loads((ROOT / "model" / "manifest.json").read_text())
    sel = np.random.default_rng(0).choice(len(xva), size=500, replace=False)
    xin = batch_to_input(xva[sel], np.asarray(deployed_man["norm_mean"], np.float32),
                         np.asarray(deployed_man["norm_std"], np.float32), bool(deployed_man["accel_dc_removal"]))
    norm_match = bool(np.array_equal(np.asarray(deployed_man["norm_mean"], np.float32), prep.mean)
                      and np.array_equal(np.asarray(deployed_man["norm_std"], np.float32), prep.std))
    logit_diff = logits_identity(onnx_path, deployed_onnx, xin)
    with torch.no_grad():
        t_logits, t_sev, t_emb = (v.numpy() for v in chosen.eval()(torch.from_numpy(xin)))
    o_sev = run_onnx(onnx_path, xin, "severity_logits")
    o_emb = run_onnx(onnx_path, xin, "embedding")
    o_log = run_onnx(onnx_path, xin, "logits")
    parity = {"n_val_windows": 500, "logits_vs_deployed_onnx_max_abs": logit_diff,
              "logits_bit_identical": logit_diff == 0.0,
              "logits_vs_torch_max_abs": float(np.abs(o_log - t_logits).max()),
              "severity_vs_torch_max_abs": float(np.abs(o_sev - t_sev).max()),
              "embedding_vs_torch_max_abs": float(np.abs(o_emb - t_emb).max()),
              "severity_argmax_agreement_vs_torch": float(np.mean(o_sev.argmax(1) == t_sev.argmax(1))),
              "manifest_norm_equals_checkpoint_norm": norm_match,
              "onnx_checker": "passed", "op_types": ops, "outputs": outs,
              "deployed_onnx_sha256": sha256(deployed_onnx)}
    log(f"parity: {json.dumps({k: v for k, v in parity.items() if k != 'op_types'})}")
    log(f"ops: {ops}")
    if logit_diff != 0.0:
        log("WARNING: logits not bit-identical; ADR-0008 acceptance criterion 6 requires max abs diff 0")

    man = copy.deepcopy(deployed_man)
    man["onnx_file"] = "tinymotionnet.onnx"
    man["onnx_sha256"] = sha256(onnx_path)
    man.setdefault("extra", {}).pop("tidl", None)
    man["extra"]["outputs"] = OUTPUT_NAMES
    cr = runs[chosen_kind][str(chosen_seed)]
    man["extra"]["severity"] = {
        "classes": SEVERITY_CLASSES, "head": chosen_kind,
        "head_arch": "Gemm(96->3)" if chosen_kind == "linear" else "Gemm(96->32)-Relu-Gemm(32->3)",
        "seed": chosen_seed, "seeds": list(SEEDS), "best_epoch": cr["best_epoch"], "chosen_by": "val macro F1",
        "val_macro_f1": cr["val"]["macro_f1"], "val_accuracy": cr["val"]["accuracy"],
        "val_confusion_matrix": cr["val"]["confusion_matrix"],
        "val_macro_f1_mean_3seeds": summary[chosen_kind]["val_macro_f1_mean"],
        "val_macro_f1_std_3seeds": summary[chosen_kind]["val_macro_f1_std"],
        "lr_baseline_val_macro_f1": lr["val"]["macro_f1"],
        "logits_vs_deployed_max_abs": logit_diff, "severity_parity_max_abs": parity["severity_vs_torch_max_abs"],
        "protocol": "docs/adr/0008-damage-severity-head.md",
        "note": "trained on train real windows only; flight-level confounds (one 5%/10% flight per motor) possible",
    }
    man["extra"]["embedding_dim"] = int(t_emb.shape[1])
    (cand / "manifest.json").write_text(json.dumps(man, indent=2) + "\n")

    result = {"checkpoint": str(a.checkpoint.name), "checkpoint_sha256": sha256(a.checkpoint),
              "augment": AUGMENT, "epochs_max": a.epochs, "optimizer": "AdamW lr 1e-3 wd 1e-2 bs 256, class-weighted CE",
              "train_counts": np.bincount(ytr, minlength=3).tolist(), "val_counts": np.bincount(yva, minlength=3).tolist(),
              "runs": runs, "summary": summary, "lr_baseline": lr, "chosen": {"head": chosen_kind, "seed": chosen_seed},
              "parity": parity, "candidate_dir": str(cand), "candidate_onnx_sha256": man["onnx_sha256"]}
    (out / "selection.json").write_text(json.dumps(result, indent=2))
    log(f"wrote {out / 'selection.json'} and candidate {cand}")
    logf.close()


def cmd_test(a) -> None:
    """Single pre-registered TEST evaluation of the frozen chosen head (ADR-0008 step 5)."""
    out: Path = a.out
    dest = out / "test_once.json"
    if dest.exists() and not a.force:
        raise SystemExit(f"{dest} exists: the pre-registered test evaluation was already run (use --force to overwrite)")
    hp = torch.load(out / "chosen_head.pt", map_location="cpu", weights_only=False)
    base, ck = load_base(a.checkpoint)
    model = SeverityNet(base, hp["head_kind"])
    model.severity_head.load_state_dict(hp["severity_head"])
    model.eval()
    prep = Prep(ck)
    xte, yte, gte = real_severity_split(*load_split("test"))
    pred = predict_severity(model, xte, prep).argmax(1)
    res = {"label": "SINGLE PRE-REGISTERED TEST EVALUATION (ADR-0008 step 5); head frozen before this run",
           "head": hp["head_kind"], "seed": hp["seed"], "n": int(len(yte)),
           "counts": np.bincount(yte, minlength=3).tolist(), "test": report(yte, pred),
           "per_flight": per_flight_accuracy(yte, pred, gte)}
    onnx_path = a.candidate / "tinymotionnet.onnx"
    if onnx_path.exists():  # deployed artifact must agree with the torch head on the same windows
        o = run_onnx(onnx_path, prep(xte).numpy(), "severity_logits").argmax(1)
        res["onnx_candidate_argmax_agreement"] = float(np.mean(o == pred))
        res["onnx_candidate_test_macro_f1"] = float(classification_report(yte, o, SEVERITY_CLASSES)["macro_f1"])
    import hashlib

    res["chosen_head_sha256"] = hashlib.sha256((out / "chosen_head.pt").read_bytes()).hexdigest() \
        if (out / "chosen_head.pt").exists() else None
    res["candidate_onnx_sha256"] = hashlib.sha256(onnx_path.read_bytes()).hexdigest() if onnx_path.exists() else None
    dest.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["select", "test"])
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--candidate", type=Path, default=DEFAULT_CANDIDATE)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    a.candidate = a.candidate.expanduser()
    cmd_select(a) if a.command == "select" else cmd_test(a)


if __name__ == "__main__":
    main()
