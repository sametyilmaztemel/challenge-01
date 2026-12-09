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
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .events import EventConfig, EventStateMachine, State, WindowResult
from .health import HealthConfig, HealthTracker
from .inference import OnnxModel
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
                 explain_alarms: bool = True):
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

    def process(self, t_end: float, x: np.ndarray, rep: ValidationReport, source: str
                ) -> Tuple[WindowResult, List[Tuple[str, Dict[str, Any]]]]:
        m = self.model.manifest
        records: List[Tuple[str, Dict[str, Any]]] = []
        xc = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        xin = to_input_tensor(xc, self.model.mean, self.model.std, m.accel_dc_removal)
        probs, dt_ns = self.model.predict_window(xin)
        k = int(np.argmax(probs))
        conf = float(probs[k])
        label = m.classes[k] if conf >= m.unknown_threshold else "unknown"
        idle = bool(rep.ok and is_idle(xc, m.idle_gate))
        if idle:  # rule-based gate, reported as such (never model accuracy)
            label = "idle"
        r = WindowResult(t_mono=float(t_end), source=source, predicted=label, confidence=conf,
                         probs={c: round(float(p), 4) for c, p in zip(m.classes, probs)}, valid=rep.ok,
                         issues=list(rep.issues), latency_ms=dt_ns / 1e6, backend=self.model.info.active,
                         model_version=m.model_version)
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
        return r, records

    def snapshot(self) -> Dict[str, Any]:
        snap = {"fsm_state": self.fsm.state.value, **self.health.snapshot()}
        if self.novelty is not None:
            snap["novel_pattern_active"] = bool(self.novelty.active)
            snap["novel_episodes"] = int(self.novelty.episodes)
        return snap
