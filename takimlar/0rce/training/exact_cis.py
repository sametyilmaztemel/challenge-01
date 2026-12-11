"""Exact / bootstrap intervals for already-reported numbers, from committed files only (ADR-0020 (b)).

python -m training.exact_cis   # -> benchmarks/dogrulama_2026-12-12/guven_araliklari.json

No model is run and no test data is loaded: only committed summary JSONs are read.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tiny_aero.metrics import classification_report  # noqa: E402
from training.rigour_common import (clopper_pearson_ci, git_commit, iid_bootstrap_cm, poisson_exact_ci, prop,  # noqa: E402
                                    sha256_file, write_json)

B = ROOT / "benchmarks"
FILES = {
    "final_v2_cpu": B / "final_test_2026-12-10_v2" / "arm64_cpu_calistir_sonuc.json",
    "event_adr15": B / "dogrulama_2026-12-09" / "olay_duzeyi_test.json",
    "event_adr16": B / "dogrulama_2026-12-09" / "alarm_kaliciligi_test.json",
    "severity_test": B / "dogrulama_2026-12-09" / "hasar_siddeti_test_tek_sefer.json",
    "learn_monitor": B / "dogrulama_2026-12-09" / "ogren_izle_cihaz_tabani.json",
}
CLASSES = ["normal", "abnormal_vibration", "impact_or_shock"]


def rate_ci(k: int, seconds: float):
    lo, hi = poisson_exact_ci(k)
    h = seconds / 3600.0
    return {"episodes": k, "exposure_s": round(seconds, 1), "count_ci95": [round(lo, 2), round(hi, 2)],
            "per_hour": round(k / h, 1), "per_hour_ci95": [round(lo / h, 1), round(hi / h, 1)]}


def reconstruct_test_cm(ek: dict, n_per_class: int = 160):
    """Rebuild the 3x3 test confusion matrix from committed per-class recall/F1 (exact check against all metrics)."""
    rn = round(ek["recall_normal"] * n_per_class)
    rv = round(ek["recall_abnormal_vibration"] * n_per_class)
    ri = round(ek["recall_impact_or_shock"] * n_per_class)
    cands = []
    # enumerate how each class's errors split between the two other classes
    for a in range(n_per_class - rn + 1):          # normal -> vib (rest -> impact)
        for b in range(n_per_class - rv + 1):      # vib -> normal (rest -> impact)
            for c in range(n_per_class - ri + 1):  # impact -> normal (rest -> vib)
                cm = np.array([[rn, a, n_per_class - rn - a], [b, rv, n_per_class - rv - b],
                               [c, n_per_class - ri - c, ri]])
                y = np.repeat(np.arange(3), cm.sum(1))
                p = np.concatenate([np.repeat(np.arange(3), cm[i]) for i in range(3)])
                rep = classification_report(y, p, CLASSES)
                ok = abs(rep["macro_f1"] - 0.949951) < 1e-5 and all(
                    abs(rep["per_class"][k]["f1"] - ek[f"f1_{k}"]) < 1e-5 for k in CLASSES)
                if ok:
                    cands.append(cm)
    return cands


def main() -> int:
    d = {k: json.loads(p.read_text()) for k, p in FILES.items()}
    ek = d["final_v2_cpu"]["ek_metrikler"]
    res = {"protocol": "docs/adr/0020-in-domain-statistical-rigour.md (b)", "git_commit": git_commit(),
           "inputs": {k: {"path": str(p.relative_to(ROOT)), "sha256": sha256_file(p)} for k, p in FILES.items()},
           "test_rerun": False}

    # ---- false alarms (Poisson exact)
    m1_15 = d["event_adr15"]["M1_healthy"]
    m1_16 = d["event_adr16"]["per_flight"]["M1"]
    exp15 = sum(r["duration_s"] for r in m1_15)
    exp16 = sum(r["duration_s"] for r in m1_16)
    res["false_alarms"] = {
        "adr15_enter2_exit3_test": rate_ci(sum(r["anomaly_episodes"] for r in m1_15), exp15),
        "adr16_enter6_exit3_test": rate_ci(sum(r["anomaly_episodes"] for r in m1_16), exp16),
    }
    lm = d["learn_monitor"]["test"]["bands"]["flights"]
    healthy = [v for v in lm.values() if v["role"].startswith("healthy")]
    res["false_alarms"]["learn_monitor_test_healthy"] = rate_ci(sum(v["episodes"] for v in healthy),
                                                                sum(v["duration_s"] for v in healthy))

    # ---- onset detection 4/4
    on = d["event_adr16"]["per_flight"]["M3"]
    k = sum(1 for r in on if not r["missed"])
    res["onset_detection_adr16_test"] = {**prop(k, len(on)),
                                         "clopper_pearson95": [round(v, 4) for v in clopper_pearson_ci(k, len(on))]}

    # ---- class recalls (Wilson), confusion matrix reconstruction, iid bootstrap of F1
    cands = reconstruct_test_cm(ek)
    cls = {}
    for c in CLASSES:
        kk = round(ek[f"recall_{c}"] * 160)
        cls[c] = {**prop(kk, 160), "clopper_pearson95": [round(v, 4) for v in clopper_pearson_ci(kk, 160)]}
    res["test_class_recall"] = cls
    if len(cands) == 1:
        cm = cands[0]
        real = cm[:2, :]
        lo3, hi3 = iid_bootstrap_cm(cm)
        # real-data view: only rows 0-1 (true normal / vibration); predicted impact column kept
        lor, hir = iid_bootstrap_cm(real if real[:, 2].sum() else real[:, :2])
        res["test_f1"] = {
            "confusion_matrix_reconstructed": cm.tolist(), "reconstruction": "unique, matches committed metrics (1e-5)",
            "macro_f1_3class": {"point": d["final_v2_cpu"]["metrik_degeri"],
                                "iid_bootstrap95": [round(lo3, 4), round(hi3, 4)]},
            "real_macro_f1": {"point": ek["gercek_veri_macro_f1"], "iid_bootstrap95": [round(lor, 4), round(hir, 4)]},
            "caveat": "window-level iid bootstrap ignores within-flight dependence (4 flights); the interval is "
                      "OPTIMISTIC (too narrow). Flight-block bootstrap is only available for the LOMO results "
                      "(lomo_cv.json), because test window predictions were not committed and test is not re-run."}
    else:
        res["test_f1"] = {"reconstruction": f"not reconstructible ({len(cands)} candidate matrices)"}

    # ---- severity
    sv = d["severity_test"]
    scm = np.asarray(sv["test"]["confusion_matrix"])
    lo, hi = iid_bootstrap_cm(scm)
    res["severity_test"] = {
        "macro_f1": {"point": round(sv["test"]["macro_f1"], 4), "iid_bootstrap95": [round(lo, 4), round(hi, 4)],
                     "caveat": "window-level iid bootstrap; optimistic"},
        "per_flight_accuracy": {f: prop(int(round(v["accuracy"] * v["n"])), v["n"]) for f, v in sv["per_flight"].items()},
        "test_seti_320_accuracy": prop(int(round(ek["siddet_dogruluk"] * ek["siddet_ornek_sayisi"])),
                                       int(ek["siddet_ornek_sayisi"])),
        "note": "committed head evaluation (n=682, all real test windows); README's 0.802 is the 320-sample "
                "test-seti subset of the v2 run"}
    p = write_json("guven_araliklari.json", res)
    print(json.dumps(res, indent=1, ensure_ascii=False))
    print("wrote", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
