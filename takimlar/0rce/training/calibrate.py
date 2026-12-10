"""Confidence calibration by temperature scaling (ADR-0010, pre-registered).

python -m training.calibrate [--model-dir model] [--test-dir test-seti] [--out runs/calibration]

* Runs the deployed ONNX (CPU, FP32) on the VALIDATION split: classification logits on all validation windows
  (labels y), severity logits on real validation windows (labels from the flight id).
* Fits one temperature per head by minimizing validation NLL (golden section on log T, T in [0.05, 20]).
  ADR-0010 item 5: if validation ECE does not decrease, T is left at 1 and this is reported.
* Recomputes the UNKNOWN threshold from calibrated probabilities with the same rule as training
  (2nd percentile of max-prob on correctly classified validation windows).
* Computes the same metrics on test-seti/ (preprocessed exactly like tiny_aero.evaluate) for REPORTING ONLY;
  nothing on the test set influences any choice (T and the threshold are fixed before it is loaded).
* Writes runs/calibration/{results.json, manifest_patch.json, reliability.png}. model/manifest.json is NOT edited.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tiny_aero.calibration import (  # noqa: E402
    LOG_T_RANGE, apply_temperature, calibration_summary, fit_temperature, reliability_bins,
)
from tiny_aero.evaluate import load_test_set, severity_label as test_severity_label  # noqa: E402
from tiny_aero.inference import OnnxModel  # noqa: E402
from tiny_aero.io_csv import read_imu_csv  # noqa: E402
from tiny_aero.preprocessing import batch_to_input, fit_window, to_input_tensor  # noqa: E402
from training.severity import IMPACT_LABEL, severity_labels  # noqa: E402

DATA_DIR = Path("~/code/tiny-aero-data/processed/uavfd_375hz_w128").expanduser()
N_BINS = 15
UNKNOWN_PERCENTILE = 2.0


def run_outputs(model: OnnxModel, tensors: np.ndarray):
    """Batch-1 inference over [N,6,1,W] tensors -> (logits [N,C], severity_logits [N,3] or None)."""
    has_sev = "severity_logits" in model.output_names
    z, s = [], []
    for i in range(len(tensors)):
        o = model.outputs(tensors[i:i + 1])
        z.append(o[model.output_names[0]][0])
        if has_sev:
            s.append(o["severity_logits"][0])
    return np.asarray(z, np.float64), (np.asarray(s, np.float64) if has_sev else None)


def unknown_threshold(probs: np.ndarray, labels: np.ndarray) -> float:
    conf = probs.max(1)
    correct = probs.argmax(1) == labels
    return float(np.percentile(conf[correct], UNKNOWN_PERCENTILE)) if correct.any() else 0.0


def before_after(logits: np.ndarray, labels: np.ndarray, t: float):
    return {"before": calibration_summary(apply_temperature(logits, 1.0), labels, N_BINS),
            "after": calibration_summary(apply_temperature(logits, t), labels, N_BINS)}


def fit_head(logits: np.ndarray, labels: np.ndarray):
    t_fit = fit_temperature(logits, labels)
    ece0 = calibration_summary(apply_temperature(logits, 1.0), labels, N_BINS)["ece"]
    ece1 = calibration_summary(apply_temperature(logits, t_fit), labels, N_BINS)["ece"]
    accepted = ece1 < ece0
    return {"temperature_fitted": t_fit, "accepted": bool(accepted),
            "temperature": t_fit if accepted else 1.0,
            "acceptance_rule": "ADR-0010 item 5: keep T=1 unless validation ECE decreases",
            "at_search_boundary": bool(min(abs(np.log(t_fit) - b) for b in LOG_T_RANGE) < 1e-4)}


def load_test_tensors(model: OnnxModel, test_dir: Path):
    """Same preprocessing as tiny_aero.evaluate.evaluate (checksums verified)."""
    ts = load_test_set(test_dir)
    m = model.manifest
    if ts["classes"] != m.classes:
        raise SystemExit(f"test set classes {ts['classes']} != model classes {m.classes}")
    tensors, labels, sev = [], [], []
    for it in ts["items"]:
        if it["sha256"] and hashlib.sha256(Path(it["path"]).read_bytes()).hexdigest() != it["sha256"]:
            raise SystemExit(f"checksum mismatch: {Path(it['path']).name}")
        _, x = read_imu_csv(it["path"])
        x = fit_window(np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), m.window)
        tensors.append(to_input_tensor(x, model.mean, model.std, m.accel_dc_removal)[0])
        labels.append(it["label"])
        sv = test_severity_label(it["group"], it.get("source", ""))
        sev.append(-1 if sv is None else sv)
    return np.asarray(tensors, np.float32), np.asarray(labels, np.int64), np.asarray(sev, np.int64)


def plot_reliability(path: Path, panels):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c_before, c_after, ink, grid = "#257de0", "#f47230", "#333333", "#d9d9d9"
    fig, axes = plt.subplots(2, 2, figsize=(9, 8.2), constrained_layout=True)
    for ax, (title, logits, labels, t) in zip(axes.ravel(), panels):
        ax.plot([0, 1], [0, 1], color=grid, lw=1.5, zorder=1)
        for tt, col, name in ((1.0, c_before, "önce (T=1)"), (t, c_after, f"sonra (T={t:.3f})")):
            p = apply_temperature(logits, tt)
            b = reliability_bins(p, labels, N_BINS)
            s = calibration_summary(p, labels, N_BINS)
            mm = b["count"] > 0
            ax.plot(b["confidence"][mm], b["accuracy"][mm], "-o", color=col, lw=2, ms=6, zorder=3,
                    markeredgecolor="white", markeredgewidth=1.5, label=f"{name}  ECE={s['ece']:.3f}")
        ax.set_title(title, fontsize=10, color=ink, loc="left")
        ax.set_xlim(0, 1.0)
        ax.set_ylim(0, 1.0)
        ax.set_xlabel("ortalama güven (kutu)", fontsize=9, color=ink)
        ax.set_ylabel("doğruluk (kutu)", fontsize=9, color=ink)
        ax.grid(color=grid, lw=0.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle("Güvenilirlik diyagramı (15 eşit kutu; boş kutular çizilmez). T yalnızca doğrulamada uyduruldu.",
                 fontsize=10, color=ink)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model-dir", default=str(ROOT / "model"))
    ap.add_argument("--test-dir", default=str(ROOT / "test-seti"))
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--out", default=str(ROOT / "runs" / "calibration"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    model = OnnxModel(Path(a.model_dir), backend="cpu")
    m = model.manifest
    if "severity_logits" not in model.output_names:
        raise SystemExit("model has no severity_logits output")

    # ---- VALIDATION: every choice is made here --------------------------------------------------------
    d = np.load(Path(a.data_dir) / "val.npz", allow_pickle=False)
    xva, yva, gva = d["x"], d["y"].astype(np.int64), d["g"]
    tva = batch_to_input(xva, model.mean, model.std, m.accel_dc_removal)
    zva, sva = run_outputs(model, tva)
    real = yva != IMPACT_LABEL
    ysev_va = severity_labels(gva[real])
    sva = sva[real]

    cls_fit = fit_head(zva, yva)
    sev_fit = fit_head(sva, ysev_va)
    t1, t2 = cls_fit["temperature"], sev_fit["temperature"]
    unk_before = unknown_threshold(apply_temperature(zva, 1.0), yva)
    unk_after = unknown_threshold(apply_temperature(zva, t1), yva)

    pva = apply_temperature(zva, 1.0)
    acc_cls = float(np.mean(pva.argmax(1) == yva))
    acc_sev = float(np.mean(sva.argmax(1) == ysev_va))
    parity = {
        "unknown_threshold_T1_recomputed": unk_before,
        "unknown_threshold_manifest": m.unknown_threshold,
        "severity_val_accuracy_recomputed": acc_sev,
        "severity_val_accuracy_manifest": m.extra.get("severity", {}).get("val_accuracy"),
        "classification_val_accuracy": acc_cls,
        "argmax_unchanged_after_T_val": bool(np.array_equal(pva.argmax(1), apply_temperature(zva, t1).argmax(1))),
    }
    val_res = {
        "n_windows": int(len(yva)), "n_real_windows_severity": int(real.sum()),
        "classification": before_after(zva, yva, t1),
        "severity": before_after(sva, ysev_va, t2),
        "unknown_rate_before": float(np.mean(pva.max(1) < unk_before)),
        "unknown_rate_after": float(np.mean(apply_temperature(zva, t1).max(1) < unk_after)),
    }

    # ---- TEST-SETI: reporting only (T and threshold already fixed above) --------------------------------
    tte, yte, sev_te = load_test_tensors(model, Path(a.test_dir))
    zte, ste = run_outputs(model, tte)
    rs = sev_te >= 0
    pte0, pte1 = apply_temperature(zte, 1.0), apply_temperature(zte, t1)
    test_res = {
        "n_samples": int(len(yte)), "n_real_samples_severity": int(rs.sum()),
        "classification": before_after(zte, yte, t1),
        "severity": before_after(ste[rs], sev_te[rs], t2),
        "unknown_rate_before": float(np.mean(pte0.max(1) < m.unknown_threshold)),
        "unknown_rate_after": float(np.mean(pte1.max(1) < unk_after)),
        "unknown_rate_before_threshold": m.unknown_threshold,
        "unknown_rate_after_threshold": unk_after,
        "argmax_unchanged_after_T": bool(np.array_equal(pte0.argmax(1), pte1.argmax(1))),
        "note": "reporting only; never used for any choice (ADR-0010 item 4)",
    }

    results = {
        "protocol": "docs/adr/0010-confidence-calibration.md",
        "model_version": m.model_version, "onnx_sha256": m.onnx_sha256, "backend": model.info.active,
        "method": "temperature scaling (NLL), golden-section search on log T, T in [0.05, 20]",
        "ece_bins": N_BINS, "ece_binning": "equal width, (lo, hi], confidence = max prob",
        "brier_definition": "multi-class: mean_i sum_k (p_ik - onehot_ik)^2",
        "fitted_on": "val",
        "classification_head": cls_fit, "severity_head": sev_fit,
        "unknown_threshold": {"rule": "2nd percentile of max-prob on correctly classified val windows",
                              "before_T1": unk_before, "after_calibrated": unk_after},
        "parity_checks": parity,
        "val": val_res, "test_seti": test_res,
    }
    patch = {"calibration": {"temperature_logits": t1, "temperature_severity": t2,
                             "unknown_threshold_calibrated": unk_after, "fitted_on": "val",
                             "method": "temperature scaling (NLL)"}}
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "manifest_patch.json").write_text(json.dumps(patch, indent=2) + "\n", encoding="utf-8")
    plot_reliability(out / "reliability.png", [
        ("Sınıflandırma - doğrulama (uydurma kümesi)", zva, yva, t1),
        ("Sınıflandırma - test-seti (yalnızca rapor)", zte, yte, t1),
        ("Hasar şiddeti - doğrulama, gerçek pencereler", sva, ysev_va, t2),
        ("Hasar şiddeti - test-seti, gerçek örnekler", ste[rs], sev_te[rs], t2),
    ])
    print(json.dumps({"T_logits": t1, "T_severity": t2, "unknown_threshold": unk_after,
                      "val": {h: val_res[h] for h in ("classification", "severity")},
                      "test_seti": {h: test_res[h] for h in ("classification", "severity")},
                      "parity": parity}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
