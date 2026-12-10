"""Summarize a live JSONL log for the board-day rest check (scripts/board_day.sh).

python3 scripts/live_summary.py <live.jsonl> <ozet.json> [--expect-source icm20948] [--max-alarm 0.2]
Exit 0 when the log came from the expected source and the alarm share is below the limit, else 3.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

NON_ALARM = ("normal", "idle", "unknown")


def summarize(path: Path) -> dict:
    labels, events, summary, src = collections.Counter(), collections.Counter(), {}, None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            k = d.get("kind")
            if k == "window":
                labels[d.get("predicted")] += 1
                src = d.get("source", src)
            elif k == "event":
                events[d.get("state")] += 1
            elif k == "summary":
                summary = d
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
        and (out["alarm_orani"] or 0.0) < a.max_alarm
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
