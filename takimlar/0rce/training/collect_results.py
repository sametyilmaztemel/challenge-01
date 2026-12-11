"""Collect validation-side raw results into the repo (benchmarks/dogrulama_<date>/), path-scrubbed.

python -m training.collect_results [--date 2026-12-09]

runs/ is git-ignored (checkpoints, logs). This copies the small JSON summaries a juror needs to check
every validation number in README/docs/EXPERIMENTS.md, removing absolute/home paths.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.provenance import provenance  # noqa: E402

PATH_RE = re.compile(r"(?:/U[s]ers/|/ho[m]e/|~/)[^\s\"']*")


def scrub(o):
    if isinstance(o, str):
        return PATH_RE.sub(lambda m: "<yol>/" + Path(m.group(0)).name, o)
    if isinstance(o, dict):
        return {k: scrub(v) for k, v in o.items()}
    if isinstance(o, list):
        return [scrub(v) for v in o]
    return o


def runs_summary(runs: Path) -> dict:
    exps: dict = {}
    for rj in sorted(runs.glob("*/run.json")):
        r = json.loads(rj.read_text())
        e = re.sub(r"_s\d+$", "", rj.parent.name)  # group by run folder (legacy runs share an experiment_id)
        exps.setdefault(e, []).append({
            "run": rj.parent.name, "seed": r.get("seed"),
            # run-time code version as recorded by train.py (git_commit since REP-01; older runs only git_sha)
            "git_commit": r.get("git_commit"), "git_sha": r.get("git_sha"),
            "val_macro_f1": r["val"]["macro_f1"],
            "val_balanced_accuracy": r["val"]["balanced_accuracy"],
            "per_class_f1": {k: v["f1"] for k, v in r["val"]["per_class"].items()},
            "params": r.get("params"), "macs": r.get("macs"), "best_epoch": r.get("best_epoch"),
            "train_seconds": round(r.get("train_seconds", 0.0), 1),
            "config": {k: r["config"].get(k) for k in ("model", "augment", "preprocess", "data_dir") if k in r["config"]},
        })
    out = {}
    for e, rs in exps.items():
        f = [x["val_macro_f1"] for x in rs]
        out[e] = {"n_runs": len(rs), "val_macro_f1_mean": statistics.mean(f),
                  "val_macro_f1_std": statistics.stdev(f) if len(f) > 1 else 0.0, "runs": rs}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="2026-12-09")
    ap.add_argument("--soak-dir", type=Path, default=Path("~/code/tiny-aero-data/final_eval/arm64_soak").expanduser())
    a = ap.parse_args()
    runs = ROOT / "runs"
    dst = ROOT / "benchmarks" / f"dogrulama_{a.date}"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)

    prov = provenance()

    def put(name, data):
        if isinstance(data, dict):  # code-version provenance on every collected JSON (REP-02)
            # NOTE: this is the code version at COLLECTION time, not the commit that produced the run;
            # per-run commits are carried in each run entry ("git_commit"/"git_sha") where run.json has them.
            data = {**data, "_provenance": {**prov, "collected_by": "training.collect_results",
                                            "scope": "collection_time"}}
        (dst / name).write_text(json.dumps(scrub(data), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    put("deneyler_dogrulama_ozeti.json", runs_summary(runs))
    for src, name in (("robustness.json", "dayaniklilik.json"), ("monitor_validation.json", "izleme_gercek_ucus_akislari.json"),
                      ("explain_validation.json", "aciklanabilirlik.json"), ("ood_validation.json", "bilinmeyen_oruntu.json"),
                      ("baselines/baselines.json", "klasik_yontemler.json"), ("baselines/hypotheses.json", "hipotezler_h2_h5.json"),
                      ("baseline_validation.json", "ogren_izle_cihaz_tabani.json"),
                      ("severity/selection.json", "hasar_siddeti_secim.json"),
                      ("severity/test_once.json", "hasar_siddeti_test_tek_sefer.json"),
                      ("tidl_mixed_precision.json", "tidl_karisik_hassasiyet.json"),
                      ("calibration/results.json", "guven_kalibrasyonu.json"),
                      ("fault_isolation/results.json", "ariza_izolasyonu.json"),
                      ("profile_dev.json", "asama_gecikme_profili_gelistirme.json"),
                      ("profile_arm64.json", "asama_gecikme_profili_arm64.json")):
        p = runs / src
        if p.is_file():
            put(name, json.loads(p.read_text()))
        else:
            print("missing:", p)
    soak = {"ortam": "ARM64 Neoverse-N1 sunucu, ubuntu:22.04 konteyner, CPU, 1 iş parçacığı (O1 DEĞİLDİR)",
            "komut": "python -m tiny_aero synth --mode <mod> --seconds 1200 --backend cpu", "modlar": {}}
    for f in sorted(a.soak_dir.glob("soak_*.jsonl")):
        last = f.read_text().strip().splitlines()[-1]
        soak["modlar"][f.stem.replace("soak_", "")] = json.loads(last)
    put("uzun_sureli_akis_arm64.json", soak)
    bench = subprocess.run([sys.executable, "-m", "tiny_aero", "benchmark", "--backend", "cpu", "--iterations", "3000"],
                           cwd=ROOT, env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"},
                           capture_output=True, text=True)
    if bench.returncode == 0:
        put("gelistirme_makinesi_gecikme.json", {"ortam": "geliştirme makinesi (Apple M2, macOS) CPU; O1 DEĞİLDİR",
                                                 **json.loads(bench.stdout)})
    (dst / "README.md").write_text(
        "# Doğrulama ham çıktıları\n\n"
        "README ve `docs/EXPERIMENTS.md`'deki doğrulama sayılarının ham kaynakları (test seti kullanılmadı;\n"
        "final test çıktıları `../final_test_2026-12-09/`). `python -m training.collect_results` ile `runs/`'tan\n"
        "üretilir; mutlak yollar `<yol>/` ile maskelenmiştir. Hiçbiri T3 Gemstone O1 üzerinde ölçülmemiştir.\n",
        encoding="utf-8")
    print("written", sorted(p.name for p in dst.iterdir()))


if __name__ == "__main__":
    main()
