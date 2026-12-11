"""Offline evaluation on test-seti/ -> sonuc.json (official schema) + sonuc_meta.json + tahminler.csv.

Test set layout (see test-seti/README.md):

    test-seti/
    ├── siniflar.txt      class names, one per line, model order, ids start at 0
    ├── etiketler.csv     dosya_adi,sinif_no,sinif,grup,kaynak,ornekleme_hz,sha256
    └── ornekler/         one CSV per window: header t,ax,ay,az,gx,gy,gz (SI units)

The primary metric is computed from real model predictions (argmax, closed-set). Rule-based
validator findings and the UNKNOWN rejection rate are reported separately and do not change it.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from . import __version__
from .contracts import read_lines
from .inference import OnnxModel, softmax
from .io_csv import read_imu_csv
from .metrics import classification_report, latency_summary
from .preprocessing import ValidatorConfig, fit_window, is_idle, to_input_tensor, validate_window
from .runtime import peak_rss_mb

PRIMARY_METRIC = "macro_f1"
WARMUP = 10


class TestSetError(ValueError):
    pass


def load_test_set(test_dir: Path) -> Dict[str, object]:
    test_dir = Path(test_dir).resolve()
    classes = read_lines(test_dir / "siniflar.txt")
    rows: List[Dict[str, str]] = []
    with open(test_dir / "etiketler.csv", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        need = {"dosya_adi", "sinif_no"}
        if not need.issubset(reader.fieldnames or []):
            raise TestSetError(f"etiketler.csv must contain columns {sorted(need)}")
        for r in reader:
            rows.append(r)
    samples_dir = (test_dir / "ornekler").resolve()
    items = []
    for r in rows:
        name = r["dosya_adi"].strip()
        if Path(name).name != name or name in ("", ".", ".."):
            raise TestSetError(f"invalid file name in etiketler.csv: {name!r}")
        path = (samples_dir / name).resolve()
        if not path.is_relative_to(samples_dir):
            raise TestSetError(f"path escapes test set: {name}")
        label = int(r["sinif_no"])
        if not 0 <= label < len(classes):
            raise TestSetError(f"{name}: sinif_no {label} out of range")
        hz = r.get("ornekleme_hz", "")
        items.append({"path": path, "label": label, "group": r.get("grup", ""), "sha256": r.get("sha256", ""),
                      "source": r.get("kaynak", ""),
                      "rate_hz": float(hz) if hz not in ("", None) else None})
    if not items:
        raise TestSetError("empty test set")
    return {"classes": classes, "items": items}


def severity_label(group: str, source: str):
    """Damage severity from the flight id in etiketler.csv 'grup' (real samples only; ADR-0008)."""
    if source and source != "uavfd-gercek":
        return None
    g = group.lower()
    if g.startswith("no-fault"):
        return 0
    if g.startswith("fault-") and g.endswith("-5"):
        return 1
    if g.startswith("fault-") and g.endswith("-10"):
        return 2
    return None


def evaluate(model: OnnxModel, test_dir: Path, out_dir: Path, verify_checksums: bool = True) -> Dict[str, object]:
    ts = load_test_set(test_dir)
    classes: List[str] = ts["classes"]  # type: ignore[assignment]
    if classes != model.manifest.classes:
        raise TestSetError(f"test set classes {classes} != model classes {model.manifest.classes}")
    m = model.manifest
    vcfg = ValidatorConfig(sample_rate_hz=m.sample_rate_hz)
    normal_idx = classes.index(m.normal_class)
    rates = {it["rate_hz"] for it in ts["items"] if it["rate_hz"] is not None}  # type: ignore[union-attr]
    if any(abs(r - m.sample_rate_hz) > 0.5 for r in rates):
        raise TestSetError(f"test set sampling rate {sorted(rates)} Hz != model {m.sample_rate_hz} Hz")

    # Load + preprocess everything first so latency measures inference only.
    tensors, labels, names, valid_flags, issues_all, idle_flags = [], [], [], [], [], []
    for it in ts["items"]:  # type: ignore[union-attr]
        if verify_checksums and it["sha256"]:
            digest = hashlib.sha256(Path(it["path"]).read_bytes()).hexdigest()
            if digest != it["sha256"]:
                raise TestSetError(f"checksum mismatch: {Path(it['path']).name}")
        t, x = read_imu_csv(it["path"])
        rep = validate_window(t, x, vcfg)
        x = fit_window(np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), m.window)
        idle_flags.append(is_idle(x, m.idle_gate))  # reported only; the metric uses the model output
        tensors.append(to_input_tensor(x, model.mean, model.std, m.accel_dc_removal))
        labels.append(it["label"])
        names.append(Path(it["path"]).name)
        valid_flags.append(rep.ok)
        issues_all.append(";".join(rep.issues))

    for i in range(min(WARMUP, len(tensors))):  # warm-up, excluded from timing
        model.predict_window(tensors[i])

    preds, confs, lat_ns, all_logits, sev_pred = [], [], [], [], []
    has_sev = "severity_logits" in model.output_names and isinstance(m.extra, dict) and "severity" in m.extra
    t_start = time.perf_counter()
    for x in tensors:
        t0 = time.perf_counter_ns()
        outs = model.outputs(x)
        lat_ns.append(time.perf_counter_ns() - t0)
        z = outs[model.output_names[0]]
        if has_sev:
            sev_pred.append(int(np.argmax(outs["severity_logits"][0])))
        probs = softmax(z)[0]
        all_logits.append(z[0])
        preds.append(int(np.argmax(probs)))
        confs.append(float(np.max(probs)))
    wall = time.perf_counter() - t_start
    if not np.all(np.isfinite(np.asarray(all_logits))):
        raise RuntimeError("model produced non-finite logits")

    # Evidence that the accelerator actually computed the outputs: compare with FP32 CPU logits.
    agreement = None
    if model.info.active == "tidl":
        ref = np.concatenate([model.cpu_reference_logits(x) for x in tensors])
        got = np.asarray(all_logits)
        agreement = {"tidl_cpu_argmax_uyumu": float(np.mean(ref.argmax(1) == got.argmax(1))),
                     "tidl_cpu_max_logit_farki": float(np.abs(ref - got).max()),
                     "tidl_cpu_ort_logit_farki": float(np.abs(ref - got).mean())}

    rep = classification_report(labels, preds, classes, normal_index=normal_idx)
    lat = latency_summary(lat_ns)
    unknown_rate = float(np.mean(np.asarray(confs) < m.unknown_threshold)) if m.unknown_threshold > 0 else 0.0

    ek = {
        "accuracy": rep["accuracy"],
        "balanced_accuracy": rep["balanced_accuracy"],
        "weighted_f1": rep["weighted_f1"],
        "macro_precision": rep["macro_precision"],
        "macro_recall": rep["macro_recall"],
        "anomaly_precision": rep["anomaly_precision"],
        "anomaly_recall": rep["anomaly_recall"],
        "false_positive_rate": rep["false_positive_rate"],
        "false_negative_rate": rep["false_negative_rate"],
        "gecikme_p99_ms": lat.get("p99_ms", 0.0),
        "gecikme_medyan_ms": lat.get("median_ms", 0.0),
        "peak_rss_mb": peak_rss_mb(),
        "tidl_aktif": 1.0 if model.info.active == "tidl" else 0.0,
        "gecersiz_pencere_orani": float(1.0 - np.mean(valid_flags)),
        "bilinmeyen_orani": unknown_rate,
        "bosta_kapisi_orani": float(np.mean(idle_flags)) if idle_flags else 0.0,
    }
    if agreement:
        ek.update(agreement)
    # confidence calibration metrics (ADR-0010): raw softmax and temperature-scaled (T fitted on validation)
    from .calibration import apply_temperature, brier, ece

    zl = np.asarray(all_logits, dtype=np.float64)
    yl = np.asarray(labels)
    ek["ece"] = ece(apply_temperature(zl, 1.0), yl)
    ek["brier"] = brier(apply_temperature(zl, 1.0), yl)
    cal = m.calibration or {}
    if cal.get("temperature_logits"):
        pc = apply_temperature(zl, float(cal["temperature_logits"]))
        ek["ece_kalibre"] = ece(pc, yl)
        ek["brier_kalibre"] = brier(pc, yl)
    sev_rep = None
    if has_sev:  # damage severity on real test samples (pre-registered, ADR-0008)
        sev_classes = list(m.extra["severity"]["classes"])
        pairs = [(severity_label(it["group"], it.get("source", "")), sp)
                 for it, sp in zip(ts["items"], sev_pred)]  # type: ignore[union-attr]
        pairs = [(y, p) for y, p in pairs if y is not None]
        if pairs:
            sev_rep = classification_report([y for y, _ in pairs], [p for _, p in pairs], sev_classes, normal_index=0)
            ek["siddet_macro_f1"] = sev_rep["macro_f1"]
            ek["siddet_dogruluk"] = sev_rep["accuracy"]
            ek["siddet_ornek_sayisi"] = float(len(pairs))
    # real-data-only view (excludes the semi-synthetic impact class) for transparency
    real = [i for i, y in enumerate(labels) if classes[y] != "impact_or_shock"]
    if real and "impact_or_shock" in classes:
        rr = classification_report([labels[i] for i in real], [preds[i] for i in real], classes, normal_index=normal_idx)
        ek["gercek_veri_macro_f1"] = rr["macro_f1"]
        ek["gercek_veri_ornek_sayisi"] = float(len(real))
    for name, pc in rep["per_class"].items():  # type: ignore[union-attr]
        ek[f"f1_{name}"] = pc["f1"]
        ek[f"recall_{name}"] = pc["recall"]

    sonuc = {
        "metrik_adi": "macro_f1",
        "metrik_degeri": round(float(rep[PRIMARY_METRIC]), 6),
        "fps": round(len(tensors) / wall, 3) if wall > 0 else 0.0,
        "gecikme_ort_ms": round(lat.get("mean_ms", 0.0), 4),
        "gecikme_p95_ms": round(lat.get("p95_ms", 0.0), 4),
        "ornek_sayisi": len(tensors),
        "ek_metrikler": {k: round(float(v), 6) for k, v in ek.items()},
    }
    meta = {
        "tiny_aero_version": __version__,
        "model_version": m.model_version,
        "onnx_sha256": m.onnx_sha256,
        "classes": classes,
        "backend": vars(model.info),
        "tidl_cpu_agreement": agreement,
        "severity": None if sev_rep is None else {"classes": m.extra["severity"]["classes"],
                                                  "confusion_matrix": sev_rep["confusion_matrix"],
                                                  "per_class": sev_rep["per_class"],
                                                  "note": "real test-seti samples only; label from flight id (grup)"},
        "tidl_compile": m.extra.get("tidl") if isinstance(m.extra, dict) else None,
        "confusion_matrix": rep["confusion_matrix"],
        "per_class": rep["per_class"],
        "latency": lat,
        "platform": {"machine": platform.machine(), "python": platform.python_version(),
                     "system": platform.platform(), "numpy": np.__version__},
        "note": "fps/latency measure model inference only (preprocessing excluded), batch size 1, after warm-up",
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sonuc.json").write_text(json.dumps(sonuc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "sonuc_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with open(out_dir / "tahminler.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["dosya_adi", "gercek", "tahmin", "guven", "gecerli", "dogrulayici_bulgulari"])
        for n, y, p, c, v, iss in zip(names, labels, preds, confs, valid_flags, issues_all):
            w.writerow([n, classes[y], classes[p], f"{c:.4f}", int(v), iss])
    return {"sonuc": sonuc, "meta": meta}


def main_evaluate(args) -> int:
    test_dir = Path(args.test_dir or os.environ.get("TEST_SETI", ""))
    out_dir = Path(args.out_dir or os.environ.get("CIKTI_DIZINI", "cikti"))
    model = OnnxModel(Path(args.model_dir), backend=args.backend, allow_cpu_fallback=args.allow_cpu_fallback,
                      threads=args.threads, probe_timeout_s=float(getattr(args, "probe_timeout", 180.0)))
    print(f"[tiny-aero] backend requested={model.info.requested} active={model.info.active} "
          f"providers={model.info.session_providers}", file=sys.stderr)
    if model.info.fallback_reason:
        print(f"[tiny-aero] WARNING: CPU fallback: {model.info.fallback_reason}", file=sys.stderr)
    res = evaluate(model, test_dir, out_dir, verify_checksums=not args.no_checksum)
    s = res["sonuc"]
    print(f"[tiny-aero] {s['metrik_adi']}={s['metrik_degeri']} n={s['ornek_sayisi']} "
          f"latency_mean={s['gecikme_ort_ms']}ms p95={s['gecikme_p95_ms']}ms fps={s['fps']}", file=sys.stderr)
    return 0
