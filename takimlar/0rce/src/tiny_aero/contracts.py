"""Frozen data contracts shared by sensors, preprocessing, inference and evaluation.

Units are SI: acceleration in m/s^2, angular rate in rad/s, time in seconds.
Only the Python standard library and numpy are required at runtime.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

G0 = 9.80665  # m/s^2 per g
DEG2RAD = math.pi / 180.0

CHANNELS = ("ax", "ay", "az", "gx", "gy", "gz")
N_CHANNELS = len(CHANNELS)

# Validity mask bits (SensorSample.valid)
VALID_ACCEL = 0x1
VALID_GYRO = 0x2
VALID_ALL = VALID_ACCEL | VALID_GYRO


@dataclass(frozen=True)
class SensorSample:
    """One 6-axis IMU sample."""

    t_mono: float  # monotonic timestamp, seconds
    source: str  # e.g. "icm20948-spi", "csv-replay", "synthetic"
    seq: int  # sequence number assigned by the provider
    ax: float
    ay: float
    az: float
    gx: float
    gy: float
    gz: float
    valid: int = VALID_ALL
    meta: Optional[Dict[str, object]] = None

    def vector(self) -> List[float]:
        return [self.ax, self.ay, self.az, self.gx, self.gy, self.gz]


@dataclass
class ModelManifest:
    """Describes a deployable model. Stored as model/manifest.json."""

    model_version: str
    onnx_file: str
    onnx_sha256: str
    classes: List[str]
    sample_rate_hz: float
    window: int
    channels: List[str]
    norm_mean: List[float]
    norm_std: List[float]
    input_name: str = "imu"
    input_shape: List[int] = field(default_factory=lambda: [1, 6, 1, 128])
    tidl_artifacts_dir: Optional[str] = "tidl"
    unknown_threshold: float = 0.0  # max-softmax below this -> UNKNOWN (chosen on validation)
    normal_class: str = "normal"
    accel_dc_removal: bool = False  # subtract per-window accel mean (gravity/orientation) before normalization
    # Rule-based idle gate (not part of the model): windows whose AC RMS is below these limits (derived
    # from the TRAIN split: half the minimum seen while the machine operates) are reported as "idle".
    idle_gate: Optional[Dict[str, float]] = None
    # Temperature scaling fitted on VALIDATION (ADR-0010). Offline analysis: runtime decisions (UNKNOWN
    # threshold, health index) use uncalibrated probabilities; evaluate.py reports ECE/Brier with both.
    calibration: Optional[Dict[str, object]] = None
    extra: Dict[str, object] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> "ModelManifest":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"manifest has unknown keys: {sorted(unknown)}")
        m = cls(**data)
        m.validate()
        return m

    def save(self, path: Path) -> None:
        self.validate()
        Path(path).write_text(json.dumps(self.__dict__, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def validate(self) -> None:
        if list(self.channels) != list(CHANNELS):
            raise ValueError(f"channels must be {CHANNELS}")
        if len(self.norm_mean) != N_CHANNELS or len(self.norm_std) != N_CHANNELS:
            raise ValueError("norm_mean/norm_std must have 6 entries")
        if any((not math.isfinite(s)) or s <= 0 for s in self.norm_std):
            raise ValueError("norm_std must be finite and > 0")
        if self.window <= 0 or self.sample_rate_hz <= 0:
            raise ValueError("window and sample_rate_hz must be positive")
        if list(self.input_shape) != [1, N_CHANNELS, 1, self.window]:
            raise ValueError("input_shape must be [1, 6, 1, window]")
        if len(self.classes) < 2 or len(set(self.classes)) != len(self.classes):
            raise ValueError("classes must be >=2 unique names")
        if self.normal_class not in self.classes:
            raise ValueError("normal_class must be one of classes")
        if self.calibration is not None:
            for k in ("temperature_logits", "temperature_severity"):
                v = self.calibration.get(k)
                if v is not None and not (isinstance(v, (int, float)) and math.isfinite(v) and v > 0):
                    raise ValueError(f"calibration.{k} must be a finite number > 0")
        if Path(self.onnx_file).name != self.onnx_file:
            raise ValueError("onnx_file must be a bare file name")


def read_lines(path: Path) -> List[str]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.append(line)
    return out


def check_finite(values: Sequence[float]) -> bool:
    return all(math.isfinite(v) for v in values)


def json_safe(o):
    """Recursively replace NaN/inf with None (and numpy scalars with Python numbers) so that the result
    serialises as strict JSON (``allow_nan=False``). Containers are copied; other values pass through."""
    if isinstance(o, bool) or o is None or isinstance(o, str):
        return o
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, int):
        return o
    if isinstance(o, dict):
        return {k: json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_safe(v) for v in o]
    item = getattr(o, "item", None)  # numpy scalar -> Python scalar
    if callable(item) and getattr(o, "shape", None) == ():
        return json_safe(item())
    return o


def finite_float(v) -> Optional[float]:
    """``float(v)`` if that is a finite number, else None (None, strings, NaN, inf, objects)."""
    if isinstance(v, bool):
        return float(v)
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None
