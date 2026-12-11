"""Figures for docs/TEKNIK_RAPOR.md, generated ONLY from committed evidence files (no numbers typed by hand).

python -m training.make_report_figures            # -> docs/rapor/*.png
Palette: validated categorical slots (blue, orange, aqua), recessive grid, direct labels, one axis per chart.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "benchmarks"
V = B / "dogrulama_2026-12-09"
OUT = ROOT / "docs" / "rapor"

S1, S2, S3 = "#257de0", "#f47230", "#00b894"  # categorical slots 1-3 (validated, light mode)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e3e3e3"
SEQ = ["#f4f8fd", "#cfe2f8", "#8fbcef", "#4f94e6", "#257de0", "#1a5aa3"]  # one hue, light -> dark

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlecolor": TEXT, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
    "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def load(p: Path):
    return json.loads(p.read_text())


def _grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _bar_labels(ax, bars, fmt="{:.3f}", dy=0.01):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + dy, fmt.format(h).replace(".", ","), ha="center",
                va="bottom", fontsize=9, color=TEXT)


def fig_confusion():
    m = load(B / "final_test_2026-12-10_v2" / "arm64_cpu_calistir_meta.json")
    cm = np.array(m["confusion_matrix"])
    names = {"normal": "normal", "abnormal_vibration": "anormal\ntitreşim", "impact_or_shock": "darbe\n(yarı sentetik)"}
    labels = [names[c] for c in m["classes"]]
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    norm = cm / cm.sum(1, keepdims=True)
    from matplotlib.colors import LinearSegmentedColormap

    ax.imshow(norm, cmap=LinearSegmentedColormap.from_list("seq", SEQ), vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=11,
                    color="white" if norm[i, j] > 0.55 else TEXT)
    ax.set_xticks(range(3), labels, fontsize=8.5)
    ax.set_yticks(range(3), labels, fontsize=8.5)
    ax.set_xlabel("tahmin")
    ax.set_ylabel("gerçek")
    ax.set_title("Test seti karışıklık matrisi (480 örnek)")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.text(0.01, -0.09, "Kaynak: benchmarks/final_test_2026-12-10_v2/arm64_cpu_calistir_meta.json (CPU FP32)",
             fontsize=7, color=TEXT2)
    fig.savefig(OUT / "karisiklik_matrisi.png")
    plt.close(fig)


def fig_h5():
    p = load(V / "hipotezler_h2_h5.json")["H5"]["protocols"]
    models = [("random_forest", "RandomForest"), ("tinymotionnet_8_16_32", "Küçük CNN")]
    rnd = [p["random"][k]["pooled_oof"]["macro_f1"] for k, _ in models]
    grp = [p["grouped"][k]["pooled_oof"]["macro_f1"] for k, _ in models]
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    x = np.arange(len(models))
    w = 0.36
    b1 = ax.bar(x - w / 2 - 0.01, rnd, w, color=S1, label="rastgele pencere bölme")
    b2 = ax.bar(x + w / 2 + 0.01, grp, w, color=S2, label="uçuş bazlı bölme")
    _bar_labels(ax, b1)
    _bar_labels(ax, b2)
    ax.set_xticks(x, [n for _, n in models])
    ax.set_ylim(0, 1.25)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("macro F1 (katlar dışı, havuzlanmış)")
    ax.set_title("H5: Rastgele bölme başarımı şişiriyor")
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, 1.02))
    _grid(ax)
    fig.text(0.01, -0.09, "İkili görev, test dışı 14 uçuş, 5 kat. Kaynak: dogrulama_2026-12-09/hipotezler_h2_h5.json",
             fontsize=7, color=TEXT2)
    fig.savefig(OUT / "h5_bolme.png")
    plt.close(fig)


def fig_methods():
    e = load(V / "deneyler_dogrulama_ozeti.json")
    c = load(V / "klasik_yontemler.json")["results"]["375hz"]
    rf = None
    for k, v in c.items():
        if isinstance(v, dict) and "random_forest" in k.lower():
            rf = v
    rows = [
        ("100 Hz CNN (R100)", e["R100"]["val_macro_f1_mean"], S2),
        ("RandomForest (84 öznitelik)", None, S2),
        ("Seçilen CNN, montaja dayanıklı (E08yfw)", e["E08yfw"]["val_macro_f1_mean"], S1),
        ("Dar CNN, 2,7k parametre (E04)", e["E04"]["val_macro_f1_mean"], S1),
        ("Standart CNN (E03)", e["E03"]["val_macro_f1_mean"], S1),
    ]
    h2 = load(V / "hipotezler_h2_h5.json")["H2"]["val"]["all6_axes"]["3class"]["macro_f1"]
    rows[1] = (rows[1][0], h2, S2)
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    y = np.arange(len(rows))
    bars = ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.6)
    for b, r in zip(bars, rows):
        ax.text(b.get_width() + 0.01, b.get_y() + b.get_height() / 2, f"{r[1]:.3f}".replace(".", ","),
                va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=8.5)
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("doğrulama macro F1 (uçuş bazlı; CNN'ler 3 tohum ortalaması)")
    ax.set_title("Yöntem karşılaştırması (doğrulama verisi)")
    _grid(ax, "x")
    fig.text(0.01, -0.09, "Kaynak: deneyler_dogrulama_ozeti.json, hipotezler_h2_h5.json (RandomForest, 6 eksen, 3 sınıf)",
             fontsize=7, color=TEXT2)
    fig.savefig(OUT / "yontem_karsilastirma.png")
    plt.close(fig)
    _ = rf


def fig_robustness():
    r = load(V / "dayaniklilik.json")

    def mean(prefix, key):
        vals = [v[key] for k, v in r.items() if k.startswith(prefix + "_s") and key in v]
        return float(np.mean(vals)) if vals else None

    models = [("E03", "E03 (ilk model)"), ("E05dc", "E05dc (en yüksek temiz)"), ("E08yfw", "E08yfw (seçilen)")]
    conds = [("clean_macro_f1", "düz montaj", S1), ("flip180x_macro_f1", "ters montaj", S2)]
    fig, ax = plt.subplots(figsize=(6.0, 3.3))
    x = np.arange(len(models))
    w = 0.36
    for i, (key, lab, col) in enumerate(conds):
        vals = [mean(m, key) for m, _ in models]
        bars = ax.bar(x + (i - 0.5) * (w + 0.02), vals, w, color=col, label=lab)
        _bar_labels(ax, bars)
    ax.set_xticks(x, [n for _, n in models], fontsize=8.5)
    ax.set_ylim(0, 1.25)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("doğrulama macro F1 (tohum ort.)")
    ax.set_title("Montaj dayanıklılığı: seçim kuralı neden E08yfw'yi seçti")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    _grid(ax)
    fig.text(0.01, -0.09, "Kaynak: dogrulama_2026-12-09/dayaniklilik.json (ADR-0007 kuralı sonuçlardan önce yazıldı)",
             fontsize=7, color=TEXT2)
    fig.savefig(OUT / "dayaniklilik.png")
    plt.close(fig)


def fig_profile():
    p = load(V / "asama_gecikme_profili_arm64.json")
    names = {"window_push": "pencereleme", "validate": "doğrulayıcı", "input_tensor": "ön işleme",
             "inference": "model çıkarımı", "softmax_gate": "softmax + kapı", "event_fsm": "durum makinesi",
             "health_update": "sağlık", "novelty": "bilinmeyen örüntü", "spectrum": "spektrum"}
    st = sorted(p["stages"].items(), key=lambda kv: kv[1]["mean_ms"])
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    y = np.arange(len(st))
    cols = [S1 if k == "inference" else "#9db9de" for k, _ in st]
    bars = ax.barh(y, [v["mean_ms"] for _, v in st], color=cols, height=0.62)
    for b, (_, v) in zip(bars, st):
        ax.text(b.get_width() + 0.005, b.get_y() + b.get_height() / 2, f"{v['mean_ms']:.3f}".replace(".", ","),
                va="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(y, [names.get(k, k) for k, _ in st], fontsize=8.5)
    ax.set_xlabel("ortalama süre / pencere (ms)")
    tot = p["total"]["mean_ms"] if isinstance(p.get("total"), dict) else None
    ax.set_title(f"Aşama gecikmeleri, ARM64 CPU (toplam {tot:.2f} ms; bütçe {p['budget_ms']:.1f} ms)".replace(".", ","))
    _grid(ax, "x")
    fig.text(0.01, -0.09, "Kart değil: ARM64 sunucu konteyneri. Kaynak: asama_gecikme_profili_arm64.json",
             fontsize=7, color=TEXT2)
    fig.savefig(OUT / "gecikme_profili.png")
    plt.close(fig)


def fig_remote_demo():
    d = load(V / "uzaktan_demo_simulasyon.json")
    rows = d["rows"]
    mg = [r["assumed_st_accel_mg"] for r in rows]
    names = [("square 8", "8 Hz kare dalga", S1), ("square 3", "3 Hz kare dalga", S2), ("pulse 50", "50 ms darbe", S3)]
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    for i, (key, lab, col) in enumerate(names):
        lat = []
        for r in rows:
            seg = next(s for s in r["segments"] if s["stimulus"] == key)
            lat.append(seg["device_anomaly_latency_s"])
        xs = [m for m, v in zip(mg, lat) if v is not None]
        ys = [v for v in lat if v is not None]
        ax.plot(xs, ys, color=col, linewidth=2, marker="o", markersize=5, label=lab)
        miss = [m for m, v in zip(mg, lat) if v is None]
        if miss:
            ax.scatter(miss, [0.05] * len(miss), marker="x", color=col, s=36, zorder=3)
            ax.text(miss[-1] * 1.15, 0.05, f"{lab}: algılanmadı", va="center", fontsize=8, color=TEXT2)
    ax.set_xscale("log")
    ax.set_xticks(mg, [f"{m:g}" for m in mg])
    ax.set_ylim(0, 0.6)
    ax.set_xlabel("varsayılan öz-test tepkisi (mg, log ölçek)")
    ax.set_ylabel("cihaz anomalisi gecikmesi (s)")
    ax.set_title("Uzaktan demo simülasyonu (SİMÜLASYON, kart değil)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    _grid(ax)
    fig.text(0.01, -0.09, "x: algılanmadı. Dinlenmede yanlış bölüm her durumda 0. Kaynak: uzaktan_demo_simulasyon.json",
             fontsize=7, color=TEXT2)
    fig.savefig(OUT / "uzaktan_demo_simulasyon.png")
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (fig_confusion, fig_h5, fig_methods, fig_robustness, fig_profile, fig_remote_demo):
        f()
        print("ok", f.__name__)
    return 0


if __name__ == "__main__":
    sys.exit(main())
