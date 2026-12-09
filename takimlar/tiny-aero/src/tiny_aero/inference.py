"""Inference backends on top of ONNX Runtime.

* ``tidl``: TIDLExecutionProvider with precompiled artifacts (model/tidl/). Fails loudly when the
  provider or the artifacts are missing. Never silently falls back to CPU.
* ``cpu``: CPUExecutionProvider (development / reference).
* ``auto``: try ``tidl``; only if ``allow_cpu_fallback`` is set, fall back to ``cpu`` and record
  the reason. The backend actually used is always reported in ``BackendInfo``.
"""

from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .contracts import ModelManifest


class BackendUnavailable(RuntimeError):
    pass


class ModelIntegrityError(RuntimeError):
    pass


@dataclass
class BackendInfo:
    requested: str
    active: str  # "tidl" or "cpu"
    session_providers: List[str]
    available_providers: List[str]
    fallback_reason: Optional[str] = None
    onnxruntime_version: str = ""
    extra: Dict[str, str] = field(default_factory=dict)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class OnnxModel:
    """Loads model/manifest.json + ONNX file and runs batch-1 inference."""

    def __init__(self, model_dir: Path, backend: str = "cpu", allow_cpu_fallback: bool = False,
                 threads: int = 1, verify_hash: bool = True):
        import onnxruntime as ort  # imported lazily so pure-preprocessing tools work without it

        self.model_dir = Path(model_dir).resolve()
        self.manifest = ModelManifest.load(self.model_dir / "manifest.json")
        onnx_path = self.model_dir / self.manifest.onnx_file
        if not onnx_path.is_file():
            raise ModelIntegrityError(f"model file missing: {onnx_path}")
        if verify_hash:
            digest = sha256_file(onnx_path)
            if digest != self.manifest.onnx_sha256:
                raise ModelIntegrityError(f"sha256 mismatch for {onnx_path.name}: {digest}")
        self.mean = np.asarray(self.manifest.norm_mean, dtype=np.float32)
        self.std = np.asarray(self.manifest.norm_std, dtype=np.float32)
        available = list(ort.get_available_providers())
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, threads)
        so.inter_op_num_threads = 1
        so.log_severity_level = 3

        fallback_reason = None
        if backend not in ("tidl", "cpu", "auto"):
            raise ValueError("backend must be tidl, cpu or auto")
        active = None
        if backend in ("tidl", "auto"):
            try:
                self.session = self._tidl_session(ort, onnx_path, so, available)
                active = "tidl"
            except BackendUnavailable as exc:
                if backend == "tidl" or not allow_cpu_fallback:
                    raise
                fallback_reason = str(exc)
        if active is None:
            self.session = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
            active = "cpu"
        self.input_name = self.session.get_inputs()[0].name
        self.info = BackendInfo(
            requested=backend, active=active, session_providers=list(self.session.get_providers()),
            available_providers=available, fallback_reason=fallback_reason,
            onnxruntime_version=getattr(ort, "__version__", "?"),
        )

    def _tidl_session(self, ort, onnx_path: Path, so, available: List[str]):
        if "TIDLExecutionProvider" not in available:
            raise BackendUnavailable(f"TIDLExecutionProvider not available (providers: {available})")
        if not self.manifest.tidl_artifacts_dir:
            raise BackendUnavailable("manifest has no tidl_artifacts_dir")
        art = (self.model_dir / self.manifest.tidl_artifacts_dir).resolve()
        if not art.is_relative_to(self.model_dir):
            raise ModelIntegrityError("tidl_artifacts_dir escapes model directory")
        if not art.is_dir() or not any(art.glob("*.bin")):
            raise BackendUnavailable(f"TIDL artifacts not found in {art}")
        opts = {"artifacts_folder": str(art), "debug_level": 0}
        sess = ort.InferenceSession(str(onnx_path), sess_options=so,
                                    providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                    provider_options=[opts, {}])
        if "TIDLExecutionProvider" not in sess.get_providers():
            raise BackendUnavailable("session created but TIDLExecutionProvider not active")
        return sess

    def logits(self, x_nchw: np.ndarray) -> np.ndarray:
        out = self.session.run(None, {self.input_name: x_nchw})[0]
        return np.asarray(out, dtype=np.float32).reshape(x_nchw.shape[0], -1)

    def predict_window(self, x_nchw: np.ndarray):
        """Returns (probs[C], latency_ns) for one [1,6,1,W] tensor."""
        t0 = time.perf_counter_ns()
        z = self.logits(x_nchw)
        dt = time.perf_counter_ns() - t0
        return softmax(z)[0], dt


def default_model_dir() -> Path:
    env = os.environ.get("TINY_AERO_MODEL_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "model"
