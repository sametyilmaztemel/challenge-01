"""Summarise a live JSONL soak log into a small JSON (per-minute latency, labels, health, RSS)."""
import collections
import json
import statistics
import sys

src, out = sys.argv[1], sys.argv[2]
wins, health, events, summary = [], [], [], None
for line in open(src):
    try:
        d = json.loads(line)
    except json.JSONDecodeError:
        continue
    k = d.get("kind")
    if k == "window":
        wins.append(d)
    elif k == "health":
        health.append(d)
    elif k == "event":
        events.append(d)
    elif k == "summary":
        summary = d


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(p * (len(v) - 1))))] if v else None


t0 = wins[0]["t_mono"] if wins else 0.0
per_min = collections.defaultdict(list)
for w in wins:
    per_min[int((w["t_mono"] - t0) // 60)].append(w["latency_ms"])
lat = [w["latency_ms"] for w in wins]
res = {
    "kaynak": wins[0]["source"] if wins else None,
    "backend": wins[0]["backend"] if wins else None,
    "model_version": wins[0]["model_version"] if wins else None,
    "pencere": len(wins),
    "sure_s": round(wins[-1]["t_mono"] - t0, 1) if wins else 0,
    "etiketler": dict(collections.Counter(w["predicted"] for w in wins)),
    "gecersiz_pencere": sum(1 for w in wins if not w["valid"]),
    "sorunlar": dict(collections.Counter(i for w in wins for i in w.get("issues", []))),
    "cikarim_ms": {"ort": statistics.mean(lat), "medyan": q(lat, .5), "p95": q(lat, .95),
                   "p99": q(lat, .99), "max": max(lat)} if lat else None,
    "dakika_bazinda_cikarim_ort_ms": {m: round(statistics.mean(v), 3) for m, v in sorted(per_min.items())},
    "durum_gecisleri": [(e.get("previous"), e.get("state"), e.get("reason")) for e in events],
    "saglik_min": min((h["health_index"] for h in health), default=None),
    "erken_uyari_sayisi": sum(1 for h in health if h.get("early_warning")),
    "ozet": summary,
}
json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ("dakika_bazinda_cikarim_ort_ms", "ozet")}, ensure_ascii=False))
print("ozet", {k: (summary or {}).get(k) for k in ("samples", "windows", "peak_rss_mb", "elapsed_s", "e2e_p95_ms",
                                                      "dropped_out_of_order", "queue_overflow")})
print("dakika", res["dakika_bazinda_cikarim_ort_ms"])
