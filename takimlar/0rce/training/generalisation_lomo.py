"""Cross-motor generalisation interventions under the ADR-0020 LOMO protocol (pre-registered: docs/adr/0021-generalisation-lomo.md).

python -m training.generalisation_lomo train --cand B --jobs 2      # 5 folds, seed 1, nice'd
python -m training.generalisation_lomo train --cand C --jobs 2
python -m training.generalisation_lomo evaluate                     # -> benchmarks/dogrulama_2026-12-13/genelleme_lomo.json

Candidates: A = per-flight test-time BatchNorm adaptation on the ADR-0020 seed-1 last-epoch checkpoints (no training);
B = flight-level augmentation; C = mixup. BASE30 = the unchanged recipe at 30 epochs (only for the pre-registered
fallback). The test flights and test-seti/ are never loaded (asserted).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from training.cv_lomo import E08YFW, load_model, predict_proba, summarize  # noqa: E402
from training.prepare_data import array_hash  # noqa: E402
from training.rigour_common import (FOLDS, LOMO_DATA, LOMO_RUNS, _clean, assert_no_test, block_bootstrap,  # noqa: E402
                                    block_ids, confusion, git_commit, macro_f1, prop, real_f1_2class,
                                    real_f1_2class_cm)

OUT_DIR = ROOT / "benchmarks" / "dogrulama_2026-12-13"
RUNS = Path("~/code/tiny-aero-data/lomo_runs_adr0021").expanduser()
SEED = 1
BASE_JSON = ROOT / "benchmarks" / "dogrulama_2026-12-12" / "lomo_cv.json"

CANDIDATES: Dict[str, List[str]] = {
    "B": ['augment={"rotate":1.0,"rotate_mode":"yaw_flip","scale":0.1,"noise":0.02,"group_gain":[0.75,1.25],'
          '"time_scale":{"p":0.5,"lo":0.9,"hi":1.1},'
          '"band_noise":{"p":0.5,"f_lo":2.0,"f_hi":45.0,"bw":10.0,"rel_max":0.15}}'],
    "C": ["train.mixup_alpha=0.2"],
    "BASE30": [],
}
# decision rule (ADR-0021)
MEDIAN_GAIN = 0.05
FOLD_DROP = 0.05
INDOMAIN_DROP = 0.01


def run_dir(cand: str, fold: str) -> Path:
    return RUNS / cand / f"{fold}_s{SEED}"


def train_cmd(cand: str, fold: str, epochs: int, threads: int) -> List[str]:
    cmd = ["nice", "-n", "10", sys.executable, "-m", "training.train", "--config",
           "training/configs/tinymotionnet.json", "--seed", str(SEED), "--out", str(run_dir(cand, fold)),
           "--save-last", "--set", f'experiment_id="ADR0021_{cand}_{fold}"', "--set", f"train.threads={threads}",
           "--set", "train.patience=1000", "--set", f"train.epochs={epochs}"]
    for o in E08YFW:  # base recipe first; candidate overrides (later --set wins) after it
        cmd += ["--set", o.replace("{data}", str(LOMO_DATA / fold))]
    for o in CANDIDATES[cand]:
        cmd += ["--set", o]
    return cmd


def run_one(cand: str, fold: str, epochs: int, threads: int) -> Dict:
    out = run_dir(cand, fold)
    if (out / "run.json").is_file() and (out / "last.pt").is_file():
        return {"cand": cand, "fold": fold, "cached": True}
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(out / "train.log", "w") as log:
        rc = subprocess.run(train_cmd(cand, fold, epochs, threads), cwd=ROOT, stdout=log,
                            stderr=subprocess.STDOUT, env={**os.environ, "OMP_NUM_THREADS": str(threads)}).returncode
    print(f"{cand} {fold}: exit {rc} in {time.time() - t0:.0f}s", flush=True)
    return {"cand": cand, "fold": fold, "rc": rc, "seconds": round(time.time() - t0, 1)}


def cmd_train(a) -> None:
    jobs = [(c, f) for c in a.cand for f in (a.folds or list(FOLDS))]
    with ThreadPoolExecutor(a.jobs) as ex:
        res = list(ex.map(lambda j: run_one(*j, a.epochs, a.threads), jobs))
    print(json.dumps(res))


def check_fold_data(fold: str, base: Dict) -> Dict:
    """Fold data must be the ADR-0020 data (hashes recomputed and compared with lomo_cv.json)."""
    man = json.loads((LOMO_DATA / fold / "dataset_manifest.json").read_text())
    ref = base["runs"][f"{fold}_s{SEED}"]["dataset_sha256"]
    for split in ("train", "val"):
        d = np.load(LOMO_DATA / fold / f"{split}.npz", allow_pickle=False)
        assert_no_test(d["g"])
        h = array_hash(d["x"], d["y"])
        if h != man["splits"][split]["sha256"] or h != ref[split]["sha256"]:
            raise RuntimeError(f"{fold}/{split}: data differ from ADR-0020")
    return man["splits"]


def fold_metrics(x_y_g_blk, pr: np.ndarray) -> Dict:
    y, g, blk = x_y_g_blk
    real = y != 2
    pred = pr.argmax(1)
    per_flight = {}
    for f in sorted(set(g[real].tolist())):
        m = real & (g == f)
        per_flight[f] = prop(int((pred[m] == y[m]).sum()), int(m.sum()))
    return {"real_macro_f1": round(macro_f1(y[real], pred[real]), 4),
            "real_macro_f1_2class": round(real_f1_2class(y[real], pred[real]), 4),
            "macro_f1_3class": round(macro_f1(y, pred), 4),
            "impact_recall": round(float((pred[~real] == 2).mean()), 4),
            "real_windows_called_impact": int((pred[real] == 2).sum()),
            "confusion_3class": confusion(y, pred).tolist(), "per_flight_accuracy": per_flight,
            "real_macro_f1_2class_block_bootstrap": block_bootstrap(y[real], pred[real], g[real], blk[real],
                                                                    metric=real_f1_2class_cm)}


def adabn_fold(model, ck, x: np.ndarray, y: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Candidate A: per held-out flight, BN statistics from that flight's real windows, then classify all its windows."""
    import torch

    from tiny_aero.preprocessing import batch_to_input
    from training.flight_augment import adabn_proba

    mean = np.asarray(ck["norm_mean"], np.float32)
    std = np.asarray(ck["norm_std"], np.float32)
    dc = bool(ck["accel_dc_removal"])

    def to_input(xb):
        return torch.from_numpy(batch_to_input(xb, mean, std, dc))

    pr = np.zeros((len(x), 3), np.float32)
    for f in sorted(set(g.tolist())):
        m = g == f
        pr[m] = adabn_proba(model, x[m & (y != 2)], x[m], to_input)
    return pr


def adabn_train_stats_control(model, ck, fold: str, x: np.ndarray, y: np.ndarray) -> Dict:
    """Exploratory (not pre-registered): BN statistics from the fold's own TRAINING real windows (no augmentation,
    no impacts) instead of the held-out flight. Separates 'per-flight adaptation' from 'BN re-estimation as such'."""
    import torch

    from tiny_aero.preprocessing import batch_to_input
    from training.flight_augment import adabn_proba

    mean = np.asarray(ck["norm_mean"], np.float32)
    std = np.asarray(ck["norm_std"], np.float32)
    dc = bool(ck["accel_dc_removal"])
    tr = np.load(LOMO_DATA / fold / "train.npz", allow_pickle=False)
    assert_no_test(tr["g"])
    xt = tr["x"][np.random.default_rng(0).permutation(len(tr["x"]))]
    pred = adabn_proba(model, xt, x, lambda xb: torch.from_numpy(batch_to_input(xb, mean, std, dc))).argmax(1)
    real = y != 2
    return {"real_macro_f1_2class": round(real_f1_2class(y[real], pred[real]), 4),
            "macro_f1_3class": round(macro_f1(y, pred), 4)}


def decide(base: Dict[str, float], cand: Dict[str, float], base_in: float, cand_in: float) -> Dict:
    b_med = float(np.median(list(base.values())))
    c_med = float(np.median(list(cand.values())))
    drops = {f: round(base[f] - cand[f], 4) for f in base}
    c1 = c_med - b_med >= MEDIAN_GAIN - 1e-12
    c2 = all(d <= FOLD_DROP + 1e-12 for d in drops.values())
    c3 = base_in - cand_in <= INDOMAIN_DROP + 1e-12
    return {"median_2class_base": round(b_med, 4), "median_2class_cand": round(c_med, 4),
            "median_gain": round(c_med - b_med, 4), "fold_drop_2class": drops,
            "indomain_3class_base": round(base_in, 4), "indomain_3class_cand": round(cand_in, 4),
            "c1_median_gain_ge_0.05": bool(c1), "c2_no_fold_drop_gt_0.05": bool(c2),
            "c3_indomain_drop_le_0.01": bool(c3), "verdict": "better" if (c1 and c2 and c3) else "negative"}


def cmd_evaluate(a) -> None:
    import torch

    torch.set_num_threads(a.threads)
    base = json.loads(BASE_JSON.read_text())
    cands = [c for c in ("A", "B", "C", "BASE30") if c == "A" or all(
        (run_dir(c, f) / "last.pt").is_file() for f in FOLDS)]
    res = {"protocol": "docs/adr/0021-generalisation-lomo.md", "git_commit": git_commit(), "seed": SEED,
           "folds": FOLDS, "test_flights_used": False, "baseline_source": "benchmarks/dogrulama_2026-12-12/lomo_cv.json",
           "candidates_evaluated": cands, "runs": {}, "baseline_recomputed": {}}
    data = {}
    for fold in FOLDS:
        splits = check_fold_data(fold, base)
        d = np.load(LOMO_DATA / fold / "val.npz", allow_pickle=False)
        meta = json.loads((LOMO_DATA / fold / "val_meta.json").read_text())
        x, y, g = d["x"], d["y"], d["g"]
        blk = block_ids([f"{fold}:{f}" for f in g], np.array([m["t0"] for m in meta]))
        data[fold] = (x, y, g, blk, splits)
        # baseline re-check: the ADR-0020 last-epoch checkpoint must reproduce the committed numbers
        model, ck = load_model(LOMO_RUNS / f"{fold}_s{SEED}" / "last.pt")
        mb = fold_metrics((y, g, blk), predict_proba(model, ck, x))
        committed = base["runs"][f"{fold}_s{SEED}"]["last"]
        ok = all(mb[k] == committed[k] for k in ("real_macro_f1", "real_macro_f1_2class", "macro_f1_3class"))
        res["baseline_recomputed"][fold] = {"matches_committed": ok, **{k: mb[k] for k in (
            "real_macro_f1", "real_macro_f1_2class", "macro_f1_3class")}}
        print(f"baseline {fold}: {mb['real_macro_f1_2class']} matches={ok}", flush=True)
        for c in cands:
            if c == "A":
                pr = adabn_fold(model, ck, x, y, g)
                entry = {"checkpoint": "ADR-0020 lomo_runs/<fold>_s1/last.pt (epoch %d)" % int(ck["epoch"]),
                         "exploratory_control_bn_stats_from_training_flights": adabn_train_stats_control(
                             model, ck, fold, x, y)}
            else:
                rd = run_dir(c, fold)
                run = json.loads((rd / "run.json").read_text())
                m2, ck2 = load_model(rd / "last.pt")
                pr = predict_proba(m2, ck2, x)
                mbest, ckb = load_model(rd / "best.pt")
                pb = predict_proba(mbest, ckb, x).argmax(1)
                real = y != 2
                entry = {"epoch_last": int(ck2["epoch"]), "train_seconds": round(run["train_seconds"], 1),
                         "git_commit": run.get("git_commit"), "config_augment": run["config"].get("augment"),
                         "config_train": run["config"]["train"],
                         "best_heldout_epoch_info_only": {"epoch": run["best_epoch"],
                                                          "real_macro_f1_2class": round(real_f1_2class(y[real], pb[real]), 4)}}
            entry["dataset_sha256"] = splits
            entry["last"] = fold_metrics((y, g, blk), pr)
            res["runs"][f"{c}_{fold}"] = entry
            print(f"{c} {fold}: 2class {entry['last']['real_macro_f1_2class']} official {entry['last']['real_macro_f1']}"
                  f" 3class {entry['last']['macro_f1_3class']}", flush=True)
    # baselines for the decision: ADR-0020 (60 epochs) for A/B/C; BASE30 only if the fallback was used
    b60 = {f: base["runs"][f"{f}_s{SEED}"]["last"] for f in FOLDS}
    use30 = a.fallback30 and "BASE30" in cands
    summary = {}
    for c in cands:
        last = {f: res["runs"][f"{c}_{f}"]["last"] for f in FOLDS}
        s = {"distribution_real_macro_f1_2class_last": summarize([v["real_macro_f1_2class"] for v in last.values()]),
             "distribution_real_macro_f1_official_last": summarize([v["real_macro_f1"] for v in last.values()]),
             "distribution_macro_f1_3class_last": summarize([v["macro_f1_3class"] for v in last.values()]),
             "per_fold_2class": {f: v["real_macro_f1_2class"] for f, v in last.items()},
             "per_fold_official": {f: v["real_macro_f1"] for f, v in last.items()}}
        if c != "BASE30":
            ref = ({f: res["runs"][f"BASE30_{f}"]["last"] for f in FOLDS} if (use30 and c in ("B", "C")) else b60)
            s["baseline_used"] = "BASE30" if (use30 and c in ("B", "C")) else "ADR-0020 lomo_cv.json (60 epochs)"
            s["decision"] = decide({f: ref[f]["real_macro_f1_2class"] for f in FOLDS},
                                   s["per_fold_2class"], ref["M3"]["macro_f1_3class"], last["M3"]["macro_f1_3class"])
        summary[c] = s
    res["baseline_adr0020"] = {
        "distribution_real_macro_f1_2class_last": summarize([b60[f]["real_macro_f1_2class"] for f in FOLDS]),
        "distribution_real_macro_f1_official_last": summarize([b60[f]["real_macro_f1"] for f in FOLDS]),
        "indomain_val_3class_M3_last": b60["M3"]["macro_f1_3class"]}
    res["summary"] = summary
    res["decision_rule"] = ("better iff 2-class LOMO median gain >= 0.05 AND no fold 2-class drop > 0.05 AND in-domain "
                            "validation (fold M3 held-out = original val split) 3-class macro F1 drop <= 0.01")
    res["indomain_note"] = "in-domain validation = original validation split (NO_FAULT4, FAULT_M3_5, FAULT_M3_10 + " \
                           "impacts seed 101), which is also the M3 LOMO fold"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / "genelleme_lomo.json"
    p.write_text(json.dumps(_clean(res), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", p, json.dumps({c: s.get("decision", {}).get("verdict") for c, s in summary.items()}))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("train", "evaluate"))
    ap.add_argument("--cand", type=lambda s: s.split(","), default=["B"])
    ap.add_argument("--folds", type=lambda s: s.split(","), default=None)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--fallback30", action="store_true", help="pre-registered fallback: compare B/C with BASE30")
    a = ap.parse_args(argv)
    {"train": cmd_train, "evaluate": cmd_evaluate}[a.command](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
