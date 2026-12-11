"""Severity-head confound controls (ADR-0020 (e); SCI-06). Never loads the test flights.

python -m training.severity_controls controls   # e1 negative control, e2 val per-flight, e3 ESC covariates
python -m training.severity_controls lomo       # e4 LOMO severity distribution (needs training.cv_lomo models)
-> benchmarks/dogrulama_2026-12-12/siddet_kontrolleri.json (both parts merged into one file)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from training.rigour_common import (DATA_375, FOLDS, LOMO_DATA, LOMO_RUNS, OUT_DIR, JuryOnnx, assert_no_test,  # noqa: E402
                                    fold_heldout, git_commit, macro_f1, prop, write_json)

SEV = ["yok", "hafif", "agir"]
OUT_NAME = "siddet_kontrolleri.json"
NEG_FLIGHTS = ("NO_FAULT1", "NO_FAULT2", "NO_FAULT3")


def sev_label(f: str) -> int:
    return 0 if f.startswith("NO_FAULT") else (1 if f.endswith("_5") else 2)


def load_real(split: str):
    d = np.load(DATA_375 / f"{split}.npz", allow_pickle=False)
    meta = json.loads((DATA_375 / f"{split}_meta.json").read_text())
    real = np.where(d["y"] != 2)[0]
    assert_no_test(d["g"])
    return d["x"][real], d["g"][real], np.array([meta[i]["t0"] for i in real])


def train_mlp(xtr, ytr, seed, n_out=3, epochs=30, bs=256, lr=1e-3, wd=1e-2):
    """Same head architecture / optimiser as training/severity.py (mlp32), last epoch, on fixed embeddings."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    head = nn.Sequential(nn.Linear(xtr.shape[1], 32), nn.ReLU(), nn.Linear(32, n_out))
    counts = np.bincount(ytr, minlength=n_out).astype(np.float64)
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(counts.sum() / (n_out * np.maximum(counts, 1)), dtype=torch.float32))
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    xt = torch.from_numpy(xtr.astype(np.float32))
    yt = torch.from_numpy(ytr.astype(np.int64))
    for _ in range(epochs):
        perm = rng.permutation(len(xt))
        for i in range(0, len(perm), bs):
            idx = torch.from_numpy(perm[i:i + bs])
            loss = lossf(head(xt[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    head.eval()
    return head


def predict_mlp(head, x):
    import torch

    with torch.no_grad():
        return head(torch.from_numpy(x.astype(np.float32))).numpy().argmax(1)


def balanced_acc(y, p, n=3):
    return float(np.mean([np.mean(p[y == k] == k) for k in range(n) if (y == k).any()]))


def esc_covariates(flight: str, t_mid: np.ndarray) -> np.ndarray:
    """Per window: mean RPM over 6 motors, total current, mean voltage, RPM spread across motors."""
    import scipy.io as sio

    raw = Path("~/code/tiny-aero-data/raw/uavfd").expanduser()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = sio.loadmat(raw / f"{flight}.mat", squeeze_me=True,
                        variable_names=["ESC_label"] + [f"ESC_{k}" for k in range(6)])
    lab = list(m["ESC_label"])
    rpm, cur, volt = [], [], []
    for k in range(6):
        e = m[f"ESC_{k}"]
        t = e[:, lab.index("TimeUS")] * 1e-6
        rpm.append(np.interp(t_mid, t, e[:, lab.index("RPM")]))
        cur.append(np.interp(t_mid, t, e[:, lab.index("Curr")]))
        volt.append(np.interp(t_mid, t, e[:, lab.index("Volt")]))
    rpm, cur, volt = np.stack(rpm), np.stack(cur), np.stack(volt)
    return np.stack([rpm.mean(0), cur.sum(0), volt.mean(0), rpm.std(0)], axis=1)


def ols(y, X):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    r2 = 1 - (r @ r) / ((y - y.mean()) @ (y - y.mean()))
    return beta, float(r2)


def cmd_controls(_a) -> dict:
    model = JuryOnnx()
    xtr, gtr, ttr = load_real("train")
    xva, gva, tva = load_real("val")
    out = {"model": {"onnx_sha256": model.onnx_sha256, "model_version": model.manifest.model_version}}
    # ---- e1 negative control: flight identity among three healthy flights, time split inside each flight
    sel = np.isin(gtr, NEG_FLIGHTS)
    x1, g1, t1 = xtr[sel], gtr[sel], ttr[sel]
    emb = model.run(x1)["embedding"]
    y1 = np.array([NEG_FLIGHTS.index(f) for f in g1])
    tr = np.zeros(len(y1), bool)
    te = np.zeros(len(y1), bool)
    for k, f in enumerate(NEG_FLIGHTS):
        m = g1 == f
        ts = np.quantile(t1[m], 0.7)
        tr |= m & (t1 < ts - 1.0)
        te |= m & (t1 > ts + 1.0)
    per_seed = {}
    for s in (1, 2, 3):
        head = train_mlp(emb[tr], y1[tr], s)
        p = predict_mlp(head, emb[te])
        per_seed[str(s)] = {"balanced_accuracy": round(balanced_acc(y1[te], p), 4),
                            "per_flight_recall": {f: prop(int((p[y1[te] == k] == k).sum()), int((y1[te] == k).sum()))
                                                  for k, f in enumerate(NEG_FLIGHTS)}}
    ba = float(np.mean([v["balanced_accuracy"] for v in per_seed.values()]))
    out["e1_negative_control_flight_identity"] = {
        "flights": list(NEG_FLIGHTS), "split": "per flight: first 70% train / last 30% eval, 1 s gap",
        "n_train": int(tr.sum()), "n_eval": int(te.sum()), "chance": round(1 / 3, 4), "per_seed": per_seed,
        "balanced_accuracy_mean": round(ba, 4),
        "verdict": ("strong_flight_identity (severity claim cannot exclude the confound; stays conservative)"
                    if ba >= 0.80 else "weak_flight_identity" if ba <= 0.50 else "inconclusive"),
        "rule": ">= 0.80 strong; <= 0.50 weak; otherwise inconclusive (ADR-0020)"}
    print("e1", out["e1_negative_control_flight_identity"]["balanced_accuracy_mean"], flush=True)
    # ---- e2 validation flights: jury severity head per flight and per thirds of the flight
    sv = model.run(xva)["severity_logits"].argmax(1)
    yv = np.array([sev_label(f) for f in gva])
    e2 = {}
    for f in sorted(set(gva.tolist())):
        m = gva == f
        tt = tva[m]
        edges = np.quantile(tt, [1 / 3, 2 / 3])
        part = np.digitize(tt, edges)
        e2[f] = {"label": SEV[sev_label(f)], **prop(int((sv[m] == yv[m]).sum()), int(m.sum())),
                 "pred_counts": {c: int((sv[m] == i).sum()) for i, c in enumerate(SEV)},
                 "accuracy_by_third": [prop(int((sv[m][part == j] == yv[m][part == j]).sum()), int((part == j).sum()))
                                       for j in range(3)]}
    out["e2_validation_per_flight"] = {"macro_f1": round(macro_f1(yv, sv), 4), "flights": e2,
                                       "note": "validation was used to choose the severity head (ADR-0008); not unbiased"}
    print("e2", out["e2_validation_per_flight"]["macro_f1"], flush=True)
    # ---- e3 ESC covariates on the 10 non-test faulty flights
    xs, gs, ts = (np.concatenate([a, b]) for a, b in ((xtr, xva), (gtr, gva), (ttr, tva)))
    fm = np.array([f.startswith("FAULT") for f in gs])
    xs, gs, ts = xs[fm], gs[fm], ts[fm]
    sl = model.run(xs)["severity_logits"]
    d = sl[:, 2] - sl[:, 1]
    cov = np.concatenate([esc_covariates(f, ts[gs == f] + 64 / 375.0) for f in sorted(set(gs.tolist()))])
    order = np.concatenate([np.where(gs == f)[0] for f in sorted(set(gs.tolist()))])
    d, gs_o = d[order], gs[order]
    heavy = np.array([f.endswith("_10") for f in gs_o], float)
    motors = sorted({f.split("_")[1] for f in gs_o})
    fe = np.stack([np.array([f.split("_")[1] == mo for f in gs_o], float) for mo in motors], 1)
    covz = (cov - cov.mean(0)) / np.maximum(cov.std(0), 1e-9)
    b0, r20 = ols(d, np.column_stack([heavy, fe]))
    b1, r21 = ols(d, np.column_stack([heavy, covz, fe]))
    names = ["rpm_mean", "current_total", "voltage_mean", "rpm_spread"]
    per_flight_cov = {f: {n: round(float(cov[gs_o == f][:, i].mean()), 2) for i, n in enumerate(names)}
                      for f in sorted(set(gs_o.tolist()))}
    out["e3_esc_covariates"] = {
        "flights": sorted(set(gs_o.tolist())), "n_windows": int(len(d)),
        "response": "severity_logit[agir] - severity_logit[hafif] (jury head)",
        "heavy_coef_without_covariates": round(float(b0[0]), 3), "r2_without": round(r20, 4),
        "heavy_coef_with_covariates": round(float(b1[0]), 3), "r2_with": round(r21, 4),
        "covariate_coefs_per_sd": {n: round(float(b1[1 + i]), 3) for i, n in enumerate(names)},
        "heavy_coef_retained_fraction": round(float(b1[0] / b0[0]), 3) if b0[0] else None,
        "corr_heavy_vs_covariate": {n: round(float(np.corrcoef(heavy, cov[:, i])[0, 1]), 3) for i, n in enumerate(names)},
        "per_flight_mean_covariates": per_flight_cov,
        "caveats": ["window-level OLS; windows are dependent and there is one 5% and one 10% flight per motor, so "
                    "standard errors are not reported", "train flights are the head's training data (in-sample)",
                    "motor fixed effects included in both models"]}
    print("e3", out["e3_esc_covariates"]["heavy_coef_without_covariates"],
          out["e3_esc_covariates"]["heavy_coef_with_covariates"], flush=True)
    return out


def cmd_lomo(a) -> dict:
    import torch

    from training.cv_lomo import load_model
    from tiny_aero.preprocessing import batch_to_input

    torch.set_num_threads(a.threads)
    rows, vals = {}, []
    for fold in FOLDS:
        tr = np.load(LOMO_DATA / fold / "train.npz", allow_pickle=False)
        va = np.load(LOMO_DATA / fold / "val.npz", allow_pickle=False)
        assert_no_test(tr["g"])
        assert_no_test(va["g"])
        rv = va["y"] != 2
        xtr, gtr = tr["x"], tr["g"]
        xva, gva = va["x"][rv], va["g"][rv]
        ytr = np.array([sev_label(f) for f in gtr])
        yva = np.array([sev_label(f) for f in gva])
        for seed in a.seeds:
            ck_path = LOMO_RUNS / f"{fold}_s{seed}" / "last.pt"
            if not ck_path.is_file():
                continue
            base, ck = load_model(ck_path)
            mean, std = np.asarray(ck["norm_mean"], np.float32), np.asarray(ck["norm_std"], np.float32)

            def embed(x):
                outs = []
                with torch.no_grad():
                    for i in range(0, len(x), 2048):
                        xin = torch.from_numpy(batch_to_input(x[i:i + 2048], mean, std, bool(ck["accel_dc_removal"])))
                        outs.append(torch.flatten(base.gap(base.features(xin)), 1).numpy())
                return np.concatenate(outs)

            head = train_mlp(embed(xtr), ytr, seed)
            p = predict_mlp(head, embed(xva))
            f1 = macro_f1(yva, p)
            vals.append(f1)
            rows[f"{fold}_s{seed}"] = {"heldout": fold_heldout(fold), "severity_macro_f1": round(f1, 4),
                                       "per_flight": {f: prop(int((p[gva == f] == yva[gva == f]).sum()),
                                                              int((gva == f).sum())) for f in sorted(set(gva.tolist()))}}
            print(fold, seed, round(f1, 4), flush=True)
    v = np.array(vals)
    return {"e4_lomo_severity": {
        "head": "mlp32 on the fold's last-epoch trunk, 30 epochs, last epoch, no augmentation (fixed embeddings)",
        "deviation": "training/severity.py trains through the trunk with yaw/flip augmentation and picks the epoch "
                     "on validation; here the embeddings are fixed and the last epoch is used (no held-out "
                     "selection)",
        "runs": rows, "median": round(float(np.median(v)), 4) if len(v) else None,
        "min": round(float(v.min()), 4) if len(v) else None, "max": round(float(v.max()), 4) if len(v) else None,
        "test_reference_macro_f1": 0.802}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("controls", "lomo"))
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seeds", type=lambda s: [int(v) for v in s.split(",")], default=[1, 2, 3])
    a = ap.parse_args(argv)
    t0 = time.time()
    path = OUT_DIR / OUT_NAME
    res = json.loads(path.read_text()) if path.is_file() else {}
    res.update({"protocol": "docs/adr/0020-in-domain-statistical-rigour.md (e)", "git_commit": git_commit(),
                "test_flights_used": False})
    res.update(cmd_controls(a) if a.command == "controls" else cmd_lomo(a))
    res[f"seconds_{a.command}"] = round(time.time() - t0, 1)
    print("wrote", write_json(OUT_NAME, res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
