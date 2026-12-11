"""Per-stage latency profiler (secondary speed evidence).

Replays a synthetic SI stream through the same stages the runtime executes for every window and
times each stage with ``time.perf_counter_ns``. The stream is computer generated (it only has to be
realistically shaped, the cost of every stage is data independent apart from branch effects), so the
numbers describe the machine they were measured on and nothing else.

Only on-board numbers (TIDL backend on the target SoC) count for the competition. A run on a
development PC (CPU backend) is a software sanity check, never a board result.

CLI: ``python -m tiny_aero.profiler --model-dir model --backend cpu|tidl|auto [--allow-cpu-fallback]
--out profile.json``. Board-safe: stdlib + numpy + onnxruntime only.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .events import EventConfig, EventStateMachine, WindowResult
from .health import HealthTracker
from .inference import OnnxModel, default_model_dir, softmax
from .monitor import load_health_config
from .preprocessing import StreamWindower, ValidatorConfig, is_idle, to_input_tensor, validate_window
from .spectrum import window_spectrum

STAGES = ("window_push", "validate", "input_tensor", "inference", "softmax_gate", "event_fsm",
          "health_update", "novelty", "spectrum")
NOTE = ("Dev-machine / software timing only. Only on-board TIDL numbers count for the competition. "
        "Synthetic input stream; total_ms excludes explain_window (runs on alarm entry only) and counts "
        "the spectrum stage on every window (runtime computes it every 0.25 s). Not counted: JSONL logging "
        "(about 0.1 ms per window on the dev machine) and the severity EWMA; novelty is scored on every window "
        "(the runtime gates it), so the total is conservative.")

_perf = time.perf_counter_ns


def _stats(ms: List[float]) -> Dict[str, float]:
    a = np.asarray(ms, dtype=np.float64)
    return {"mean_ms": float(a.mean()), "median_ms": float(np.median(a)),
            "p95_ms": float(np.percentile(a, 95)), "p99_ms": float(np.percentile(a, 99)),
            "n": int(a.size)}


def platform_info(model: Optional[OnnxModel] = None) -> Dict[str, object]:
    import onnxruntime as ort

    info: Dict[str, object] = {"machine": platform.machine(), "system": platform.system(),
                               "python": platform.python_version(), "numpy": np.__version__,
                               "onnxruntime": getattr(ort, "__version__", "?"),
                               "available_providers": list(ort.get_available_providers())}
    if model is not None:
        info["session_providers"] = list(model.info.session_providers)
        info["backend"] = model.info.active
        info["fallback_reason"] = model.info.fallback_reason
    return info


def profile(model: OnnxModel, n_windows: int = 2000, stride: int = 32, include_explain: bool = True,
            seed: int = 0, warmup: int = 50, n_explain: int = 50) -> Dict[str, object]:
    """Profile every per-window stage. Returns a JSON-safe dict (see module docstring)."""
    from .sensors.synthetic import SyntheticProvider

    if stride <= 0 or n_windows <= warmup:
        raise ValueError("stride must be > 0 and n_windows must exceed the warm-up count")
    m = model.manifest
    fs = float(m.sample_rate_hz)
    n_samples = m.window + stride * (n_windows - 1)
    with SyntheticProvider(mode="vibration", rate_hz=fs, seed=seed, n_samples=n_samples) as prov:
        samples = list(prov)

    win = StreamWindower(window=m.window, stride=stride, max_dt=5.0 / fs)
    vcfg = ValidatorConfig(sample_rate_hz=fs)
    fsm = EventStateMachine(EventConfig(latency_budget_ms=1000.0 * stride / fs, normal_class=m.normal_class))
    hc = load_health_config(model.model_dir)
    hc.nominal_dt_s = stride / fs
    health = HealthTracker(hc)
    detector = None
    if (model.model_dir / "ood.json").is_file():
        from .ood import NoveltyDetector

        detector = NoveltyDetector.load(model.model_dir / "ood.json", expected_onnx_sha256=m.onnx_sha256)
    stages = list(STAGES)
    if detector is None:
        stages.remove("novelty")
    ms: Dict[str, List[float]] = {k: [] for k in stages}
    kept: List[np.ndarray] = []
    out_name = model.output_names[0]
    push_ns = 0
    for s in samples:
        t0 = _perf()
        out = win.push(s)
        push_ns += _perf() - t0
        if out is None:
            continue
        t, x = out
        t_push = push_ns
        push_ns = 0
        t0 = _perf()
        rep = validate_window(t, x, vcfg)
        t1 = _perf()
        xc = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        xin = to_input_tensor(xc, model.mean, model.std, m.accel_dc_removal)
        t2 = _perf()
        outs = model.outputs(xin)
        t3 = _perf()
        probs = softmax(outs[out_name])[0]
        k = int(np.argmax(probs))
        conf = float(probs[k])
        label = m.classes[k] if conf >= m.unknown_threshold else "unknown"
        idle = bool(rep.ok and is_idle(xc, m.idle_gate))
        if idle:
            label = "idle"
        r = WindowResult(t_mono=float(t[-1]), source=s.source, predicted=label, confidence=conf,
                         probs={c: round(float(p), 4) for c, p in zip(m.classes, probs)}, valid=rep.ok,
                         issues=list(rep.issues), latency_ms=(t3 - t2) / 1e6, backend=model.info.active,
                         model_version=m.model_version)
        t4 = _perf()
        fsm.update(r)
        t5 = _perf()
        health.update(r, x=xc, is_idle=idle, fsm_state=fsm.state.value)
        t6 = _perf()
        if detector is not None:
            detector.score(xc)
        t7 = _perf()
        window_spectrum(xc, fs)
        t8 = _perf()
        row = {"window_push": t_push, "validate": t1 - t0, "input_tensor": t2 - t1, "inference": t3 - t2,
               "softmax_gate": t4 - t3, "event_fsm": t5 - t4, "health_update": t6 - t5,
               "novelty": t7 - t6, "spectrum": t8 - t7}
        for k_ in stages:
            ms[k_].append(row[k_] / 1e6)
        kept.append(xc)

    n_meas = len(kept) - warmup
    if n_meas < 1:
        raise RuntimeError("not enough windows produced after warm-up")
    for k_ in stages:
        ms[k_] = ms[k_][warmup:]
    total = [sum(ms[k_][i] for k_ in stages) for i in range(n_meas)]
    stage_out = {k_: _stats(ms[k_]) for k_ in stages}
    tot = _stats(total)
    budget_ms = 1000.0 * stride / fs
    res: Dict[str, object] = {
        "model_version": m.model_version, "backend": model.info.active, "n_windows": n_meas,
        "warmup_windows_excluded": warmup, "stride": stride, "window": m.window, "sample_rate_hz": fs,
        "input": "synthetic SI stream (SyntheticProvider, mode vibration)", "stages": stage_out,
        "total": tot, "budget_ms": budget_ms,
        "headroom_factor": budget_ms / tot["p99_ms"] if tot["p99_ms"] > 0 else None,
        "max_window_rate_hz": 1000.0 / tot["mean_ms"] if tot["mean_ms"] > 0 else None,
        "max_window_rate_p99_hz": 1000.0 / tot["p99_ms"] if tot["p99_ms"] > 0 else None,
        "platform": platform_info(model), "note": NOTE,
    }
    if include_explain:
        e: List[float] = []
        from .explain import explain_window

        for xc in kept[-min(n_explain, len(kept)):]:
            t0 = _perf()
            explain_window(model, xc)
            e.append((_perf() - t0) / 1e6)
        res["explain_window"] = _stats(e)
    return _json_safe(res)


def _json_safe(o):
    if isinstance(o, dict):
        return {str(k): _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


def format_table(res: Dict[str, object]) -> str:
    lines = [f"{'stage':<14}{'mean':>9}{'median':>9}{'p95':>9}{'p99':>9}  (ms)"]
    rows = dict(res["stages"])  # type: ignore[arg-type]
    rows["TOTAL/window"] = res["total"]
    if "explain_window" in res:
        rows["explain (alarm)"] = res["explain_window"]
    for k, v in rows.items():
        lines.append(f"{k:<14}{v['mean_ms']:>9.4f}{v['median_ms']:>9.4f}{v['p95_ms']:>9.4f}{v['p99_ms']:>9.4f}")
    lines.append(f"budget {res['budget_ms']:.1f} ms/window, headroom x{res['headroom_factor']:.1f} (p99), "
                 f"backend={res['backend']}")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="tiny_aero.profiler", description="per-stage latency profile")
    p.add_argument("--model-dir", default=str(default_model_dir()))
    p.add_argument("--backend", choices=("cpu", "tidl", "auto"), default="cpu")
    p.add_argument("--allow-cpu-fallback", action="store_true")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--probe-timeout", type=float, default=20.0, help="TIDL availability probe timeout, seconds")
    p.add_argument("--windows", type=int, default=2000)
    p.add_argument("--stride", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-explain", action="store_true")
    p.add_argument("--out", default=None, help="write the JSON result here")
    a = p.parse_args(argv)
    model = OnnxModel(Path(a.model_dir), backend=a.backend, allow_cpu_fallback=a.allow_cpu_fallback,
                      threads=a.threads, probe_timeout_s=a.probe_timeout)
    res = profile(model, n_windows=a.windows, stride=a.stride, include_explain=not a.no_explain, seed=a.seed)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(format_table(res))
    print(NOTE)
    return 0


if __name__ == "__main__":
    sys.exit(main())
