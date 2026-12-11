"""Exact 95% intervals for numbers that are already committed (no model run, no new data access).

python -m training.confidence_intervals      # -> benchmarks/guven_araliklari.json

Reads only committed evidence files under benchmarks/ and derives:
- exact (Garwood) Poisson intervals for false-alarm episode counts on the healthy test flights
  (ADR-0015 old setting, ADR-0016 current default), as counts and as per-hour rates;
- Wilson score intervals for proportions: test-set accuracy and per-class recall (official harness,
  v2 run), and per-flight accuracy of the one-time severity test (ADR-0008).
Nothing here re-evaluates the model; the inputs are counts that the earlier single runs already wrote.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "benchmarks"
V = B / "dogrulama_2026-12-09"
OUT = B / "guven_araliklari.json"
Z95 = 1.959963984540054


def poisson_exact(k: int, conf: float = 0.95) -> tuple[float, float]:
    """Garwood exact interval for a Poisson count k."""
    a = 1.0 - conf
    lo = 0.0 if k == 0 else 0.5 * stats.chi2.ppf(a / 2, 2 * k)
    hi = 0.5 * stats.chi2.ppf(1 - a / 2, 2 * (k + 1))
    return float(lo), float(hi)


def wilson(x: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for x successes out of n."""
    if n <= 0:
        raise ValueError("n must be positive")
    p = x / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def _r(t: tuple[float, float], nd: int = 4) -> list[float]:
    return [round(t[0], nd), round(t[1], nd)]


def _load(p: Path) -> dict:
    return json.loads(p.read_text())


def build() -> dict:
    persist = _load(V / "alarm_kaliciligi_test.json")
    event = _load(V / "olay_duzeyi_test.json")
    sev = _load(V / "hasar_siddeti_test_tek_sefer.json")
    cpu = _load(B / "final_test_2026-12-10_v2" / "arm64_cpu_calistir_sonuc.json")

    healthy_s = sum(f["duration_s"] for f in persist["per_flight"]["M1"])
    hours = healthy_s / 3600.0
    alarms = {}
    for name, k, src in (
        ("varsayilan_6_pencere_ADR0016", int(persist["false_alarms"]), "dogrulama_2026-12-09/alarm_kaliciligi_test.json"),
        ("eski_2_pencere_ADR0015", int(event["summary"]["false_alarms_total"]), "dogrulama_2026-12-09/olay_duzeyi_test.json"),
    ):
        lo, hi = poisson_exact(k)
        alarms[name] = {
            "kaynak": src,
            "olay_sayisi": k,
            "saglam_sure_s": round(healthy_s, 1),
            "sayi_95_ga": _r((lo, hi), 2),
            "saat_basi_nokta": round(k / hours, 1),
            "saat_basi_95_ga": _r((lo / hours, hi / hours), 1),
        }

    n = int(cpu["ornek_sayisi"])
    per_class_n = n // 3  # test-seti is balanced: 160 per class (test-seti/README.md)
    props = {}
    acc_x = round(cpu["ek_metrikler"]["accuracy"] * n)
    props["test_dogruluk_3_sinif"] = {"x": acc_x, "n": n, "nokta": acc_x / n, "wilson_95": _r(wilson(acc_x, n))}
    for cls in ("normal", "abnormal_vibration", "impact_or_shock"):
        x = round(cpu["ek_metrikler"][f"recall_{cls}"] * per_class_n)
        props[f"test_duyarlilik_{cls}"] = {"x": x, "n": per_class_n, "nokta": x / per_class_n,
                                           "wilson_95": _r(wilson(x, per_class_n))}
    sev_flights = {}
    for flight, d in sev["per_flight"].items():
        x = int(d["pred_counts"][d["label"]])
        sev_flights[flight] = {"etiket": d["label"], "x": x, "n": int(d["n"]), "nokta": round(x / d["n"], 4),
                               "wilson_95": _r(wilson(x, int(d["n"])))}

    return {
        "not": "Derived only from committed single-run results; no model run, no new access to test data. "
               "Poisson: exact (Garwood) 95% CI; proportions: Wilson score 95% CI. Windows overlap "
               "(stride 32 of 128) and come from few flights, so window-level intervals are optimistic.",
        "yanlis_alarm_poisson": alarms,
        "test_seti_oranlar_kaynak": "final_test_2026-12-10_v2/arm64_cpu_calistir_sonuc.json",
        "test_seti_oranlar": props,
        "siddet_ucus_basina_dogruluk_kaynak": "dogrulama_2026-12-09/hasar_siddeti_test_tek_sefer.json",
        "siddet_ucus_basina_dogruluk": sev_flights,
    }


def main() -> None:
    res = build()
    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
    print(f"-> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
