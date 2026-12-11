"""Pre-registered go/no-go rule for the self-test stimulus (ADR-0013, amendment 2026-12-12).

python3 scripts/selftest_gate.py <selftest.json> [--requested selftest|selftest-accel|selftest-gyro|inject-*]

Reads the output of ``python -m tiny_aero selftest`` (DS-000189 §4.13 response = output(ST on) - output(ST off))
and prints the stimulus kind to use on stdout (one word); the reason goes to stderr.

Rule (fixed before the next board session; thresholds are not tuned on its result):
- ratio(group) = max over the x/y/z axes of |response| / noise_std, for group in accel, gyro.
- ``selftest``       -> allowed if ratio(accel) >= 5 OR ratio(gyro) >= 5
- ``selftest-accel`` -> allowed if ratio(accel) >= 5;  ``selftest-gyro`` -> allowed if ratio(gyro) >= 5
- otherwise, and when the file is missing or unreadable: ``inject-vibration`` (labelled software injection).
- A requested ``inject-*`` kind is always kept (it never claims a sensor response).
Exit code 0 when the decision was taken from a readable measurement, 2 when the file was missing/unreadable
(the fallback kind is still printed).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

RATIO_MIN = 5.0
FALLBACK = "inject-vibration"
KINDS = ("selftest", "selftest-accel", "selftest-gyro", "inject-vibration", "inject-impact")


def group_ratio(group: object) -> float | None:
    """max |response|/noise_std over the axes; None when the group has no usable numbers."""
    if not isinstance(group, dict):
        return None
    r, n = group.get("response_xyz"), group.get("noise_std_xyz")
    if not isinstance(r, list) or not isinstance(n, list) or not r or len(r) != len(n):
        return None
    best = None
    for ri, ni in zip(r, n):
        try:
            ri, ni = abs(float(ri)), float(ni)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(ri) or not math.isfinite(ni) or ni < 0:
            continue
        ratio = ri / ni if ni > 0 else (math.inf if ri > 0 else 0.0)
        best = ratio if best is None else max(best, ratio)
    return best


def decide(measurement: dict | None, requested: str = "selftest") -> tuple[str, str]:
    """Return (kind, reason)."""
    if requested.startswith("inject"):
        return requested, "yazılım enjeksiyonu istendi (etiketli; öz-test kuralı gerekmez)"
    if not isinstance(measurement, dict):
        return FALLBACK, "öz-test ölçümü yok ya da okunamadı -> etiketli yazılım enjeksiyonu"
    ratios = {g: group_ratio(measurement.get(g)) for g in ("accel", "gyro")}
    if all(v is None for v in ratios.values()):
        return FALLBACK, "öz-test ölçümünde tepki/gürültü değeri yok -> etiketli yazılım enjeksiyonu"
    need = {"selftest": ("accel", "gyro"), "selftest-accel": ("accel",), "selftest-gyro": ("gyro",)}[requested]
    shown = ", ".join(f"{g} {('-' if v is None else ('inf' if math.isinf(v) else f'{v:.1f}'))}"
                      for g, v in ratios.items())
    src = str(measurement.get("source") or "?")
    note = " [SİMÜLE ÇİP: kart ölçümü değil]" if src.startswith("dryrun-sim") else ""
    if any((ratios[g] or 0.0) >= RATIO_MIN for g in need):
        return requested, f"tepki/gürültü oranı ({shown}) >= {RATIO_MIN:g} -> {requested}{note}"
    return FALLBACK, f"tepki/gürültü oranı ({shown}) < {RATIO_MIN:g} -> etiketli yazılım enjeksiyonu{note}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("selftest_json")
    ap.add_argument("--requested", default="selftest", choices=KINDS)
    a = ap.parse_args(argv)
    data = None
    try:
        data = json.loads(Path(a.selftest_json).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = None
    kind, reason = decide(data, a.requested)
    print(kind)
    print(f"öz-test kuralı (ADR-0013 ek 2026-12-12): {reason}", file=sys.stderr)
    return 0 if isinstance(data, dict) else 2


if __name__ == "__main__":
    sys.exit(main())
