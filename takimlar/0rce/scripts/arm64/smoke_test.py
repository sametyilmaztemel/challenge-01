#!/usr/bin/env python3
"""ARM64 smoke test (stdlib + numpy + onnxruntime only).

Usage: smoke_test.py MODEL.onnx [--src DIR_WITH_tiny_aero] [--runs 1000] [--json OUT.json]
Results are generic ARM64 CPU numbers, NOT O1/TIDL benchmarks.
"""
import argparse
import hashlib
import json
import platform
import resource
import shutil
import sys
import tempfile
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx")
    ap.add_argument("--src", default=str(Path(__file__).resolve().parents[2] / "src"))
    ap.add_argument("--runs", type=int, default=1000)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    sys.path.insert(0, a.src)

    import numpy as np
    import onnxruntime as ort
    from tiny_aero.contracts import CHANNELS, ModelManifest
    from tiny_aero.inference import BackendUnavailable, OnnxModel
    from tiny_aero.metrics import latency_summary

    print("platform :", platform.platform())
    print("machine  :", platform.machine())
    print("python   :", sys.version.split()[0])
    print("numpy    :", np.__version__)
    print("ort      :", ort.__version__, "providers:", ort.get_available_providers())

    src = Path(a.onnx)
    tmp = Path(tempfile.mkdtemp(prefix="tiny_aero_smoke_"))
    ok = True
    result = {"model": src.name, "python": sys.version.split()[0], "numpy": np.__version__,
              "onnxruntime": ort.__version__, "machine": platform.machine()}
    try:
        shutil.copy(src, tmp / src.name)
        sha = hashlib.sha256((tmp / src.name).read_bytes()).hexdigest()
        ModelManifest(
            model_version="smoke", onnx_file=src.name, onnx_sha256=sha,
            classes=["normal", "anomaly"], sample_rate_hz=100.0, window=128,
            channels=list(CHANNELS), norm_mean=[0.0] * 6, norm_std=[1.0] * 6,
        ).save(tmp / "manifest.json")

        m = OnnxModel(tmp, backend="cpu", threads=1)
        print("cpu      : active=%s providers=%s" % (m.info.active, m.info.session_providers))
        assert m.info.active == "cpu"

        try:
            OnnxModel(tmp, backend="tidl")
            print("tidl     : FAIL - no exception raised")
            ok = False
        except BackendUnavailable as e:
            print("tidl     : OK raised BackendUnavailable:", e)
        except Exception as e:  # wrong exception type is a failure too
            print("tidl     : FAIL wrong exception %s: %s" % (type(e).__name__, e))
            ok = False

        try:
            OnnxModel(tmp, backend="auto", allow_cpu_fallback=False)
            print("auto/nofb: FAIL - no exception raised")
            ok = False
        except BackendUnavailable:
            print("auto/nofb: OK raised BackendUnavailable (no silent fallback)")

        am = OnnxModel(tmp, backend="auto", allow_cpu_fallback=True)
        good = am.info.active == "cpu" and bool(am.info.fallback_reason)
        print("auto/fb  : %s active=%s fallback_reason=%s" % ("OK" if good else "FAIL", am.info.active, am.info.fallback_reason))
        ok = ok and good

        rng = np.random.default_rng(0)
        x = rng.standard_normal((1, 6, 1, 128)).astype(np.float32)
        for _ in range(50):  # warm-up
            m.predict_window(x)
        lat = []
        for _ in range(a.runs):
            _, dt = m.predict_window(x)
            lat.append(dt)
        s = latency_summary(lat)
        p50 = s["median_ms"]
        print("latency  : n=%d mean=%.4f p50=%.4f p95=%.4f p99=%.4f max=%.4f ms (cpu, 1 thread)" % (
            len(lat), s["mean_ms"], p50, s["p95_ms"], s["p99_ms"], s["max_ms"]))
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # Linux: KiB
        print("peak RSS : %.1f MiB" % rss_mb)
        probs, _ = m.predict_window(x)
        print("probs    :", np.round(probs, 4).tolist())
        result.update(latency_ms=s, peak_rss_mib=rss_mb, runs=len(lat))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    result["ok"] = ok
    if a.json:
        Path(a.json).write_text(json.dumps(result, indent=2) + "\n")
    print("RESULT   :", "PASS" if ok else "FAIL")
    print("NOTE     : generic ARM64 CPU numbers, NOT O1/TIDL benchmarks")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
