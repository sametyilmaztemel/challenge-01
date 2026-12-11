"""Summarize a scripted demo rehearsal log (scripts/remote_session.sh --rehearse, ADR-0013).

For every stimulus command in the log: did a device anomaly (learn-and-monitor) start while it was active,
after how long, and did it end after the stimulus was switched off? Plus false episodes at rest and the
classifier labels seen per segment. Pure standard library (runs on the board).

python3 scripts/rehearsal_summary.py <live.jsonl> <ozet.json>
Exit 0 if every SQUARE/ON segment produced a device anomaly whose last episode ended after the stimulus was
switched off, there was no false episode at rest, the run ended without an error and the sensor counters are healthy
(no SPI read errors, dropped sample slots <= 1 % of samples), else 3. Unparsable lines are skipped and counted. Pulse segments are reported but do not decide the
verdict: a 50 ms pulse touches only ~4 windows and is not expected to be detectable at small self-test
responses (simulation: only from ~25 mg).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

TAIL_S = 2.0  # window length (0.34 s) + debounce: detections/ends this long after a segment still count


BAD_LINES = "_bad_lines"


def load(path: Path):
    recs, bad = [], 0
    with open(path, errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    d = json.loads(line)
                except ValueError:
                    bad += 1
                    continue
                if isinstance(d, dict):
                    recs.append(d)
                else:
                    bad += 1
    if bad:
        recs.append({"kind": BAD_LINES, "count": bad})
    return recs


def sensor_problems(stats, samples) -> list:
    """Same rule as live_summary.py: SPI read errors or more than 1 % dropped sample slots."""
    if not isinstance(stats, dict):
        return []
    out = []
    if (stats.get("read_errors") or 0) > 0:
        out.append(f"read_errors={stats['read_errors']}")
    n = stats.get("samples") or samples or 0
    dropped = (stats.get("dropped") or 0) + (stats.get("queue_overflow") or 0)
    if n and dropped / n > 0.01:
        out.append(f"dropped={dropped}/{n}")
    return out


def segments(recs):
    """[(start, end, mode)] for every active stimulus command (end = next command)."""
    st = [r for r in recs if r.get("kind") == "stimulus"]
    t_last = max((r.get("t_mono", 0.0) for r in recs if "t_mono" in r), default=0.0)
    out = []
    for i, r in enumerate(st):
        if not r.get("active"):
            continue
        end = st[i + 1]["t_mono"] if i + 1 < len(st) else t_last
        out.append((r["t_mono"], end, r.get("mode", "?")))
    return out


def summarize(recs):
    segs = segments(recs)
    wins = [r for r in recs if r.get("kind") == "window"]
    dev = [r for r in recs if r.get("kind") == "device"]
    starts = [r["t_mono"] for r in dev if r.get("state") == "DEVICE_ANOMALY"]
    ends = [r["t_mono"] for r in dev if r.get("state") == "DEVICE_ANOMALY_END"]
    kinds = sorted({r.get("stimulus_kind") for r in recs if r.get("kind") == "stimulus" and r.get("active")})
    rows = []
    for i, (a, b, mode) in enumerate(segs):
        det = [s for s in starts if a <= s <= b + TAIL_S]
        labels = {}
        for w in wins:
            if a <= w["t_mono"] <= b + 0.5:
                labels[w.get("predicted")] = labels.get(w.get("predicted"), 0) + 1
        # the LAST episode started in this segment must end AFTER the stimulus went off (and before the next one)
        nxt = segs[i + 1][0] if i + 1 < len(segs) else float("inf")
        end_after = None
        if det:
            end_after = next((e for e in ends if e > det[-1] and e >= b and e < nxt), None)
        rows.append({"mode": mode, "start": a, "duration_s": round(b - a, 2),
                     "required": not str(mode).startswith("pulse"),
                     "device_anomaly_latency_s": round(det[0] - a, 3) if det else None,
                     "episodes_in_segment": len(det),
                     "episode_end_after_off_s": round(end_after - b, 3) if end_after is not None else None,
                     "labels": labels})

    def in_seg(t):
        return any(a <= t <= b + TAIL_S for a, b, _ in segs)

    false_eps = [s for s in starts if not in_seg(s)]
    rest = {}
    for w in wins:
        if not in_seg(w["t_mono"]):
            rest[w.get("predicted")] = rest.get(w.get("predicted"), 0) + 1
    src = next((w.get("source") for w in reversed(wins)), None)
    summ = next((r for r in reversed(recs) if r.get("kind") == "summary"), {})
    return {"source": src, "stimulus_kinds": kinds, "backend": summ.get("backend"), "windows": len(wins),
            "segments": rows, "device_false_episodes_at_rest": len(false_eps), "rest_labels": rest,
            "infer_mean_ms": summ.get("infer_mean_ms"), "infer_p99_ms": summ.get("infer_p99_ms"),
            "e2e_p95_ms": summ.get("e2e_p95_ms"), "peak_rss_mb": summ.get("peak_rss_mb"),
            "sensor_stats": summ.get("sensor_stats"),
            "sensor_problems": sensor_problems(summ.get("sensor_stats"), summ.get("samples")),
            "error": summ.get("error"),
            "bad_lines": sum(r.get("count", 0) for r in recs if r.get("kind") == BAD_LINES),
            "note": "rehearsal on the board; stimulus = sensor self-test or labelled software injection, not motion"}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print(__doc__)
        return 2
    out = summarize(load(Path(argv[0])))
    Path(argv[1]).write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=2, ensure_ascii=False))
    req = [s for s in out["segments"] if s["required"]]
    ok = bool(req) and all(s["device_anomaly_latency_s"] is not None and s["episode_end_after_off_s"] is not None
                           for s in req) and out["device_false_episodes_at_rest"] == 0 and out["backend"] is not None \
        and not out["error"] and not out["sensor_problems"]
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
