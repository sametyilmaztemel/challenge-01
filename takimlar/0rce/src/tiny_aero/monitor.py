"""Per-window system-health monitor: model + rules + event FSM + health index + novelty + explanations.

One ``Monitor.process()`` call per window. Used by the live/replay runtime (runtime.run_stream) and by
the offline validation (training/validate_monitor.py), so the validated logic is the deployed logic.

Layers (all on the board; only the CNN runs on the accelerator):
* rule-based validator (sensor faults)       -> SENSOR_INVALID, never counted as model accuracy
* rule-based idle gate (machine at rest)     -> "idle"
* TinyMotionNet (TIDL or CPU)                -> normal / abnormal_vibration / impact_or_shock (+ UNKNOWN)
* EventStateMachine                          -> NORMAL / SUSPECTED_ANOMALY / ANOMALY / ...
* HealthTracker                              -> health index 0-100, trend, EARLY_WARNING, gyro bias drift
* NoveltyDetector + NoveltyMonitor (CPU)     -> "novel pattern" episodes the CNN was not trained for
* explain_window (on alarm transitions only) -> which sensor/axis/frequency band/time segment
* severity head (accelerator, same inference)  -> yok / hafif / agir, smoothed, shown only while the
                                                classifier says abnormal_vibration (ADR-0008)
* DeviceBaseline (optional, CPU)             -> "learn and monitor": deviation from this machine's
                                                own learned normal (ADR-0009)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .events import EventConfig, EventStateMachine, State, WindowResult
from .health import HealthConfig, HealthTracker
from .inference import OnnxModel
from .inference import softmax
from .preprocessing import ValidationReport, is_idle, to_input_tensor

KNOWN_ANOMALY_CLASSES = ("impact_or_shock",)


def load_health_config(model_dir: Path) -> HealthConfig:
    """model/health_calibration.json (fitted on TRAIN flights) overrides HealthConfig defaults."""
    p = Path(model_dir) / "health_calibration.json"
    cfg = HealthConfig()
    if p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
        for k, v in dict(data.get("config", {})).items():
            if hasattr(cfg, k):
                setattr(cfg, k, type(getattr(cfg, k))(v))
    return cfg


class Monitor:
    def __init__(self, model: OnnxModel, stride: int = 32, event_cfg: Optional[EventConfig] = None,
                 health_cfg: Optional[HealthConfig] = None, novelty_k: int = 4, use_novelty: bool = True,
                 explain_alarms: bool = True, device_baseline: Optional[Path] = None,
                 severity_tau_s: float = 3.0):
        m = model.manifest
        self.model = model
        self.window_s = m.window / m.sample_rate_hz
        self.fsm = EventStateMachine(event_cfg or EventConfig(
            latency_budget_ms=1000.0 * stride / m.sample_rate_hz, normal_class=m.normal_class))
        hc = health_cfg or load_health_config(model.model_dir)
        hc.nominal_dt_s = stride / m.sample_rate_hz
        self.health = HealthTracker(hc)
        self.detector = None
        self.novelty = None
        if use_novelty and (model.model_dir / "ood.json").is_file():
            from .ood import NoveltyDetector, NoveltyMonitor

            self.detector = NoveltyDetector.load(model.model_dir / "ood.json",
                                                 expected_onnx_sha256=m.onnx_sha256)
            self.novelty = NoveltyMonitor(k=novelty_k)
        self.explain_alarms = explain_alarms
        self.n_explanations = 0
        # damage severity (ADR-0008): present only if the ONNX exposes severity_logits
        sev = m.extra.get("severity") if isinstance(m.extra, dict) else None
        self.severity_classes = list(sev["classes"]) if isinstance(sev, dict) and "classes" in sev else None
        self.has_severity = self.severity_classes is not None and "severity_logits" in model.output_names
        self.has_embedding = "embedding" in model.output_names
        self.severity_tau_s = severity_tau_s
        self._sev_ewma: Optional[np.ndarray] = None
        self._sev_t: Optional[float] = None
        self.severity_state: Optional[Dict[str, Any]] = None
        # device baseline (ADR-0009)
        self.device = None
        self.device_scores_idle = False
        if device_baseline is not None and not Path(device_baseline).is_file():
            # a typo must not silently switch the learn-and-monitor layer off (same rule as serve's config)
            raise FileNotFoundError(f"device baseline not found: {device_baseline}")
        if device_baseline is not None:
            from .baseline import DeviceAnomalyMonitor, DeviceBaseline

            bl = DeviceBaseline.load(Path(device_baseline))
            if bl.kind == "bands_native":
                raise ValueError("device baseline kind 'bands_native' needs native-rate windows (ADR-0019); "
                                 "the 375 Hz runtime does not support it")
            if bl.kind == "embedding":
                bound = (bl.meta or {}).get("onnx_sha256")
                if bound and bound != m.onnx_sha256:
                    raise ValueError("device baseline was learned with a different model (embedding features)")
            self.device = DeviceAnomalyMonitor(bl, feature_fn=None if bl.kind == "bands" else (lambda x: None))
            self.device_kind = bl.kind
            self.device_scores_idle = bool((bl.meta or {}).get("learned_with_idle", False))

    def process(self, t_end: float, x: np.ndarray, rep: ValidationReport, source: str
                ) -> Tuple[WindowResult, List[Tuple[str, Dict[str, Any]]]]:
        m = self.model.manifest
        records: List[Tuple[str, Dict[str, Any]]] = []
        xc = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        xin = to_input_tensor(xc, self.model.mean, self.model.std, m.accel_dc_removal)
        t0 = time.perf_counter_ns()
        outs = self.model.outputs(xin)
        dt_ns = time.perf_counter_ns() - t0
        probs = softmax(outs[self.model.output_names[0]])[0]
        k = int(np.argmax(probs))
        conf = float(probs[k])
        label = m.classes[k] if conf >= m.unknown_threshold else "unknown"
        idle = bool(rep.ok and is_idle(xc, m.idle_gate))
        if idle:  # rule-based gate, reported as such (never model accuracy)
            label = "idle"
        sev_out = self._severity(outs, float(t_end), label, rep.ok and not idle) if self.has_severity else None
        r = WindowResult(t_mono=float(t_end), source=source, predicted=label, confidence=conf,
                         probs={c: round(float(p), 4) for c, p in zip(m.classes, probs)}, valid=rep.ok,
                         issues=list(rep.issues), latency_ms=dt_ns / 1e6, backend=self.model.info.active,
                         model_version=m.model_version, severity=sev_out)
        prev = self.fsm.state
        ev = self.fsm.update(r)
        if ev is not None:
            records.append(("event", ev.__dict__))
            entering_alarm = (ev.state in (State.ANOMALY.value, State.SUSPECTED_ANOMALY.value)
                              and prev not in (State.ANOMALY, State.SUSPECTED_ANOMALY))
            if self.explain_alarms and entering_alarm:
                from .explain import explain_window

                expl = explain_window(self.model, xc)
                self.n_explanations += 1
                records.append(("explanation", {"t_mono": r.t_mono, "state": ev.state, **expl}))
        hev = self.health.update(r, x=xc, is_idle=idle, fsm_state=self.fsm.state.value)
        if hev is not None:
            records.append(("health_event", hev))
        if self.detector is not None and self.novelty is not None:
            gate = rep.ok and not idle and label not in KNOWN_ANOMALY_CLASSES
            novel = self.detector.is_novel(xc) if gate else None
            change = self.novelty.update(novel)
            if change == "start":
                records.append(("novelty", {"t_mono": r.t_mono, "state": "NOVEL_PATTERN",
                                            "cnn_prediction": label, **self.detector.explain(xc)}))
            elif change == "end":
                records.append(("novelty", {"t_mono": r.t_mono, "state": "NOVEL_PATTERN_END"}))
        if self.device is not None:
            dev_idle = idle and not self.device_scores_idle  # baseline learned at rest scores rest windows too
            gate_ok = rep.ok and not dev_idle
            if self.device_kind == "embedding":
                f = outs.get("embedding")
                res = self.device.update_features(f[0] if (gate_ok and f is not None) else None)
            else:
                res = self.device.update(xc, valid=rep.ok, idle=dev_idle)
            ev = self.device.event_record(r.t_mono, res, x=xc)
            if ev is not None:
                records.append(("device", ev))
        return r, records

    def _severity(self, outs, t: float, label: str, gate_ok: bool) -> Optional[Dict[str, Any]]:
        """Smoothed damage severity. Updated on valid, non-idle windows; reported only while the
        classifier says abnormal_vibration (a healthy machine has no severity)."""
        p = softmax(outs["severity_logits"])[0].astype(np.float64)
        if gate_ok and np.all(np.isfinite(p)):
            if self._sev_ewma is None:
                self._sev_ewma = p
            else:
                dt = min(max(t - (self._sev_t or t), 0.0), 1.0)
                a = 1.0 - math.exp(-dt / self.severity_tau_s) if self.severity_tau_s > 0 else 1.0
                self._sev_ewma = self._sev_ewma + a * (p - self._sev_ewma)
            self._sev_t = t
        if self._sev_ewma is None or label != "abnormal_vibration":
            self.severity_state = None
            return None
        damaged = self._sev_ewma[1:]  # hafif, agir (exclude "yok": the classifier already said vibration)
        j = int(np.argmax(damaged)) + 1
        self.severity_state = {"class": self.severity_classes[j],
                               "p_window": {c: round(float(v), 4) for c, v in zip(self.severity_classes, p)},
                               "p_smoothed": {c: round(float(v), 4) for c, v in zip(self.severity_classes, self._sev_ewma)}}
        return self.severity_state

    def snapshot(self) -> Dict[str, Any]:
        snap = {"fsm_state": self.fsm.state.value, **self.health.snapshot()}
        if self.novelty is not None:
            snap["novel_pattern_active"] = bool(self.novelty.active)
            snap["novel_episodes"] = int(self.novelty.episodes)
        if self.has_severity:
            snap["severity"] = self.severity_state
        if self.device is not None:
            ds = self.device.snapshot()
            snap["device_baseline"] = {k: (v if not isinstance(v, float) or math.isfinite(v) else None)
                                       for k, v in ds.items()}
        return snap
