"""Leave-one-motor-out CV with the exact E08yfw recipe (pre-registered: docs/adr/0020-in-domain-statistical-rigour.md (a)).

python -m training.cv_lomo prepare            # fold datasets under ~/code/tiny-aero-data/lomo_375hz/<fold>/
python -m training.cv_lomo train --jobs 4     # 5 folds x 3 seeds via training/train.py (unchanged recipe)
python -m training.cv_lomo evaluate           # -> benchmarks/dogrulama_2026-12-12/lomo_cv.json (+ OOF arrays)

Only the 14 non-test flights are used; the test flights are never loaded (asserted).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from training.prepare_data import FLIGHTS, array_hash, inject_impact  # noqa: E402
from training.rigour_common import (DATA_375, FOLDS, LOMO_DATA, LOMO_RUNS, SEEDS, TEST_FLIGHTS,  # noqa: E402
                                    assert_no_test, block_bootstrap, block_ids, confusion, fold_heldout,
                                    git_commit, macro_f1, prop, real_f1_2class, real_f1_2class_cm,
                                    write_json)

E08YFW = ['data_dir="{data}"', 'preprocess={"accel_dc_removal":true}', "model.widths=[24,48,96]",
          'augment={"rotate":1.0,"rotate_mode":"yaw_flip","scale":0.1,"noise":0.02}']
IMPACT = 2
VAL_IMPACT_SEED = 101


def load_real_windows():
    """All real (non-impact) windows of the 14 non-test flights: x, y, flight, meta (imu, t0)."""
    out = {}
    for split in ("train", "val"):
        d = np.load(DATA_375 / f"{split}.npz", allow_pickle=False)
        meta = json.loads((DATA_375 / f"{split}_meta.json").read_text())
        x, y, g = d["x"], d["y"], d["g"]
        real = y != IMPACT
        assert_no_test(g)
        for f in sorted(set(g[real].tolist())):
            m = real & (g == f)
            idx = np.where(m)[0]
            out[f] = (x[idx], y[idx], [meta[i] for i in idx])
    assert set(out) == set(FLIGHTS) - set(TEST_FLIGHTS)
    return out


def cmd_prepare(_a) -> None:
    man0 = json.loads((DATA_375 / "dataset_manifest.json").read_text())
    W = load_real_windows()
    fs = float(man0["config"]["sample_rate_hz"])
    for fold in FOLDS:
        held = fold_heldout(fold)
        train_f = [f for f in FLIGHTS if f in W and f not in held]
        dest = LOMO_DATA / fold
        dest.mkdir(parents=True, exist_ok=True)
        xtr = np.concatenate([W[f][0] for f in train_f])
        ytr = np.concatenate([W[f][1] for f in train_f])
        gtr = np.concatenate([[f] * len(W[f][0]) for f in train_f])
        if fold == "M3":  # identical to the original split -> reuse the original val (impacts seed 101)
            assert array_hash(xtr, ytr) == man0["splits"]["train"]["sha256"], "M3 fold must equal the original train"
            d = np.load(DATA_375 / "val.npz", allow_pickle=False)
            xva, yva, gva = d["x"], d["y"], d["g"]
            mva = json.loads((DATA_375 / "val_meta.json").read_text())
        else:
            ho = [f for f in FLIGHTS if f in held]
            xva = np.concatenate([W[f][0] for f in ho])
            yva = np.concatenate([W[f][1] for f in ho])
            gva = np.concatenate([[f] * len(W[f][0]) for f in ho])
            mva = [m for f in ho for m in W[f][2]]
            rng = np.random.default_rng(VAL_IMPACT_SEED)
            frac = float(man0["config"]["impact_fraction"])
            n_imp = int(frac * len(xva) / (1 - frac))
            src = rng.choice(len(xva), size=n_imp, replace=n_imp > len(xva))
            xi, mi = [], []
            for j in src:
                yj, p = inject_impact(xva[j], rng, fs)
                xi.append(yj)
                mi.append({**mva[j], "base_label": int(yva[j]), "impact": p})
            xva = np.concatenate([xva, np.stack(xi)])
            yva = np.concatenate([yva, np.full(n_imp, IMPACT)])
            gva = np.concatenate([gva, gva[src]])
            mva = mva + mi
        assert_no_test(gtr)
        assert_no_test(gva)
        assert not set(gtr.tolist()) & set(gva.tolist())
        np.savez_compressed(dest / "train.npz", x=xtr, y=ytr, g=gtr)
        np.savez_compressed(dest / "val.npz", x=xva, y=yva, g=gva)
        (dest / "val_meta.json").write_text(json.dumps(mva))
        man = {"dataset": "UAV-FD LOMO fold (ADR-0020)", "fold": fold, "heldout": held, "train_flights": train_f,
               "classes": man0["classes"], "norm_mean": man0["norm_mean"], "norm_std": man0["norm_std"],
               "config": man0["config"],
               "splits": {"train": {"n": int(len(ytr)), "sha256": array_hash(xtr, ytr)},
                          "val": {"n": int(len(yva)), "sha256": array_hash(xva, yva)}}}
        (dest / "dataset_manifest.json").write_text(json.dumps(man, indent=1))
        print(f"{fold}: train {len(ytr)} ({len(train_f)} flights) heldout {len(yva)} {held}", flush=True)


def run_one(fold: str, seed: int, threads: int) -> Dict:
    out = LOMO_RUNS / f"{fold}_s{seed}"
    if (out / "run.json").is_file() and (out / "last.pt").is_file():
        return {"fold": fold, "seed": seed, "cached": True}
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "training.train", "--config", "training/configs/tinymotionnet.json",
           "--seed", str(seed), "--out", str(out), "--save-last", "--set", f'experiment_id="LOMO_{fold}"',
           "--set", f"train.threads={threads}", "--set", "train.patience=1000"]
    for o in E08YFW:
        cmd += ["--set", o.replace("{data}", str(LOMO_DATA / fold))]
    t0 = time.time()
    with open(out / "train.log", "w") as log:
        rc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
    print(f"{fold} s{seed}: exit {rc} in {time.time() - t0:.0f}s", flush=True)
    return {"fold": fold, "seed": seed, "rc": rc, "seconds": time.time() - t0}


def cmd_train(a) -> None:
    jobs = [(f, s) for s in a.seeds for f in (a.folds or FOLDS)]
    with ThreadPoolExecutor(a.jobs) as ex:
        res = list(ex.map(lambda j: run_one(*j, a.threads), jobs))
    print(json.dumps(res))


def load_model(ckpt: Path):
    import torch

    from training.tinymotionnet import TinyMotionNet

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = TinyMotionNet(**ck["model_cfg"])
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, ck


def predict_proba(model, ck, x: np.ndarray, bs: int = 2048) -> np.ndarray:
    import torch

    from tiny_aero.preprocessing import batch_to_input

    mean = np.asarray(ck["norm_mean"], np.float32)
    std = np.asarray(ck["norm_std"], np.float32)
    out = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            xin = torch.from_numpy(batch_to_input(x[i:i + bs], mean, std, bool(ck["accel_dc_removal"])))
            out.append(torch.softmax(model(xin), 1).numpy())
    return np.concatenate(out)


def summarize(vals):
    v = np.asarray(vals, float)
    return {"median": round(float(np.median(v)), 4), "min": round(float(v.min()), 4), "max": round(float(v.max()), 4),
            "mean": round(float(v.mean()), 4), "n": int(len(v))}


def cmd_evaluate(a) -> None:
    import torch

    SEEDS = tuple(a.seeds)  # noqa: N806  (ADR-0020 budget rule may reduce the seeds to (1,))
    summ = json.loads((ROOT / "benchmarks/dogrulama_2026-12-09/deneyler_dogrulama_ozeti.json").read_text())
    ORIG = {r["run"]: round(r["val_macro_f1"], 4) for r in summ["E08yfw"]["runs"]}  # noqa: N806

    torch.set_num_threads(a.threads)
    res = {"protocol": "docs/adr/0020-in-domain-statistical-rigour.md (a)", "git_commit": git_commit(),
           "recipe": "E08yfw (training/run_experiments.py) via training/train.py, 60 epochs, early stopping disabled "
                     "(patience=1000) so that no held-out information selects the primary checkpoint",
           "folds": FOLDS, "seeds": list(SEEDS), "test_flights_used": False, "runs": {}}
    oof = {ck: {s: {"y": [], "p": [], "g": [], "blk": [], "fold": []} for s in SEEDS} for ck in ("last", "best")}
    primary, primary2, secondary, three_cls = [], [], [], []
    for fold in FOLDS:
        d = np.load(LOMO_DATA / fold / "val.npz", allow_pickle=False)
        meta = json.loads((LOMO_DATA / fold / "val_meta.json").read_text())
        man = json.loads((LOMO_DATA / fold / "dataset_manifest.json").read_text())
        x, y, g = d["x"], d["y"], d["g"]
        assert_no_test(g)
        real = y != 2
        t0 = np.array([m["t0"] for m in meta])
        blk = block_ids([f"{fold}:{f}" for f in g], t0)
        for seed in SEEDS:
            rdir = LOMO_RUNS / f"{fold}_s{seed}"
            run = json.loads((rdir / "run.json").read_text())
            entry = {"dataset_sha256": man["splits"], "train_seconds": round(run["train_seconds"], 1),
                     "best_heldout_epoch": run["best_epoch"], "epochs_run": len(run["history"])}
            for ckname in ("last", "best"):
                model, ck = load_model(rdir / f"{ckname}.pt")
                pr = predict_proba(model, ck, x)
                pred = pr.argmax(1)
                rf1 = macro_f1(y[real], pred[real])
                f3 = macro_f1(y, pred)
                per_flight = {}
                for f in sorted(set(g[real].tolist())):
                    m = real & (g == f)
                    per_flight[f] = prop(int((pred[m] == y[m]).sum()), int(m.sum()))
                cm = confusion(y, pred)
                r2 = real_f1_2class(y[real], pred[real])
                e = {"epoch": int(ck["epoch"]), "real_macro_f1": round(rf1, 4),
                     "real_macro_f1_2class": round(r2, 4), "macro_f1_3class": round(f3, 4),
                     "impact_recall": round(float((pred[~real] == 2).mean()), 4),
                     "real_windows_called_impact": int((pred[real] == 2).sum()),
                     "confusion_3class": cm.tolist(), "per_flight_accuracy": per_flight}
                if ckname == "last":
                    e["real_macro_f1_block_bootstrap"] = block_bootstrap(y[real], pred[real], g[real], blk[real])
                    e["real_macro_f1_2class_block_bootstrap"] = block_bootstrap(y[real], pred[real], g[real], blk[real],
                                                                                metric=real_f1_2class_cm)
                    primary.append(rf1)
                    primary2.append(r2)
                    three_cls.append(f3)
                    np.savez_compressed(rdir / "heldout_proba_last.npz", p=pr.astype(np.float32), y=y, g=g)
                else:
                    secondary.append(rf1)
                entry[ckname] = e
                o = oof[ckname][seed]
                o["y"].append(y[real])
                o["p"].append(pred[real])
                o["g"].append(np.array([f"{fold}:{f}" for f in g[real]]))
                o["blk"].append(np.array([f"{fold}:{b}" for b in blk[real]]))
                o["fold"].append(np.full(int(real.sum()), fold))
            res["runs"][f"{fold}_s{seed}"] = entry
            print(f"{fold} s{seed}: real F1 last {entry['last']['real_macro_f1']} best {entry['best']['real_macro_f1']}"
                  f" (best ep {run['best_epoch']})", flush=True)
    # per-motor (mean over seeds)
    per_motor = {}
    for fold in FOLDS:
        v = [res["runs"][f"{fold}_s{s}"]["last"]["real_macro_f1"] for s in SEEDS]
        per_motor[fold] = {"heldout": fold_heldout(fold), "real_macro_f1_per_seed": v,
                           "mean": round(float(np.mean(v)), 4)}
    pooled = {}
    for ckname in ("last", "best"):
        pooled[ckname] = {}
        for s in SEEDS:
            o = oof[ckname][s]
            yy, pp, gg = (np.concatenate(o[k]) for k in ("y", "p", "g"))
            _, bb = np.unique(np.concatenate(o["blk"]), return_inverse=True)
            pooled[ckname][str(s)] = ({"official": block_bootstrap(yy, pp, gg, bb),
                                       "2class": block_bootstrap(yy, pp, gg, bb, metric=real_f1_2class_cm)}
                                      if ckname == "last" else {"official": round(macro_f1(yy, pp), 4),
                                                                "2class": round(real_f1_2class(yy, pp), 4)})
    test_ref = 0.9249
    dist = summarize(primary)
    d2 = summarize(primary2)
    verdict2 = ("consistent" if d2["min"] <= test_ref <= d2["max"] else
                "test_above_lomo_max" if test_ref > d2["max"] else "test_below_lomo_min")
    verdict = ("consistent" if dist["min"] <= test_ref <= dist["max"] else
               "test_above_lomo_max (test motor favourable; test may be optimistic)" if test_ref > dist["max"] else
               "test_below_lomo_min (test pessimistic)")
    res.update({"per_motor": per_motor,
                "distribution_real_macro_f1_last": dist,
                "distribution_real_macro_f1_2class_last": summarize(primary2),
                "distribution_real_macro_f1_best_heldout_selected": summarize(secondary),
                "distribution_macro_f1_3class_last": summarize(three_cls),
                "pooled_oof_real_macro_f1": pooled,
                "reproduction_check_M3": {
                    "note": "fold M3 == original train/val split; best-held-out F1 vs runs/E08yfw_s* val F1 "
                            "(3-class, incl. impacts)",
                    "lomo_best_3class": {s: res["runs"][f"M3_s{s}"]["best"]["macro_f1_3class"] for s in SEEDS},
                    "original_E08yfw_val_macro_f1": {s: ORIG[f"E08yfw_s{s}"] for s in SEEDS}},
                "test_reference_real_macro_f1": test_ref,
                "interpretation_rule_result": verdict,
                "interpretation_2class_view": verdict2,
                "definition_note": "real_macro_f1 = official definition (classification_report over classes present in "
                                   "y_true or y_pred; one real window predicted 'impact' adds an impact F1 of 0 to the "
                                   "average). real_macro_f1_2class = mean of normal and vibration F1 (impact "
                                   "predictions still count as errors). Both equal 0.9249 on test, where no real "
                                   "window was predicted impact.",
                "notes": ["NO_FAULT1 is held out in two folds (M1 and M6); the pooled OOF set contains it twice "
                          "(different models).",
                          "Held-out impacts are semi-synthetic (inject_impact, seed 101); real-data F1 excludes them."]})
    p = write_json("lomo_cv.json", res)
    print("wrote", p, "| primary", dist, "| verdict", verdict)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("prepare", "train", "evaluate"))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seeds", type=lambda s: [int(v) for v in s.split(",")], default=list(SEEDS))
    ap.add_argument("--folds", type=lambda s: s.split(","), default=None)
    a = ap.parse_args(argv)
    {"prepare": cmd_prepare, "train": cmd_train, "evaluate": cmd_evaluate}[a.command](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
