"""Summarize a live JSONL log for the board-day rest check (scripts/board_day.sh).

python3 scripts/live_summary.py <live.jsonl> <ozet.json> [--expect-source icm20948] [--max-alarm 0.2]
Exit 0 when the log came from the expected source, the alarm share is below the limit, the run ended without an
error and the sensor counters are healthy (no SPI read errors, dropped sample slots <= 1 % of samples), else 3.
Unparsable lines (e.g. a truncated last line of a killed process) are skipped and counted.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

NON_ALARM = ("normal", "idle", "unknown")
MAX_DROPPED_SHARE = 0.01


def sensor_problems(stats, samples) -> list:
    """Reasons why the sensor counters are not healthy (empty list = healthy or not reported)."""
    if not isinstance(stats, dict):
        return []
    out = []
    if (stats.get("read_errors") or 0) > 0:
        out.append(f"read_errors={stats['read_errors']}")
    n = stats.get("samples") or samples or 0
    dropped = (stats.get("dropped") or 0) + (stats.get("queue_overflow") or 0)
    if n and dropped / n > MAX_DROPPED_SHARE:
        out.append(f"dropped={dropped}/{n}")
    return out


def summarize(path: Path) -> dict:
    labels, events, summary, src = collections.Counter(), collections.Counter(), {}, None
    identity, bad_lines = None, 0
    with open(path, errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except ValueError:
                bad_lines += 1
                continue
            if not isinstance(d, dict):
                bad_lines += 1
                continue
            k = d.get("kind")
            if k == "window":
                labels[d.get("predicted")] += 1
                src = d.get("source", src)
            elif k == "event":
                events[d.get("state")] += 1
            elif k == "summary":
                summary = d
            elif k == "identity" and identity is None:
                identity = d
    n = sum(labels.values())
    s = summary
    return {
        "kaynak": src, "pencere": n, "etiketler": dict(labels), "olay_durumlari": dict(events),
        "bosta_orani": labels.get("idle", 0) / n if n else None,
        "bilinmeyen_orani": labels.get("unknown", 0) / n if n else None,
        "alarm_orani": sum(v for c, v in labels.items() if c not in NON_ALARM) / n if n else None,
        "ornek": s.get("samples"), "sure_s": s.get("elapsed_s"),
        "olculen_hiz_hz": (s["samples"] / s["elapsed_s"]) if s.get("elapsed_s") else None,
        "infer_mean_ms": s.get("infer_mean_ms"), "infer_p99_ms": s.get("infer_p99_ms"),
        "e2e_p95_ms": s.get("e2e_p95_ms"), "peak_rss_mb": s.get("peak_rss_mb"),
        "sensor_stats": s.get("sensor_stats"), "sensor_sorunlari": sensor_problems(s.get("sensor_stats"),
                                                                                  s.get("samples")),
        "hata": s.get("error"), "ozet_var": bool(s), "bozuk_satir": bad_lines,
        "kimlik": None if identity is None else {k: identity.get(k) for k in (
            "board_model", "hostname", "kernel", "edgeai_version", "onnxruntime_version", "backend", "source")},
        "beklenen": "hareketsiz kartta büyük çoğunluk idle/normal; kaynak icm20948-spi; hız ~375 Hz",
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("log", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--expect-source", default="icm20948")
    ap.add_argument("--max-alarm", type=float, default=0.2)
    a = ap.parse_args(argv)
    out = summarize(a.log)
    a.out.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=2, ensure_ascii=False))
    ok = out["pencere"] > 0 and str(out["kaynak"] or "").startswith(a.expect_source) \
        and (out["alarm_orani"] or 0.0) < a.max_alarm and not out["hata"] and not out["sensor_sorunlari"]
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
