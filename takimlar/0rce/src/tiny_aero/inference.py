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
import subprocess
import sys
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
                 threads: int = 1, verify_hash: bool = True, probe_timeout_s: float = 180.0):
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
        self._so = so
        self._onnx_path = onnx_path
        self._cpu_ref = None
        if backend in ("tidl", "auto"):
            try:
                self.session = self._tidl_session(ort, onnx_path, so, available, probe_timeout_s)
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

    def _check_tidl_artifacts(self, art: Path) -> None:
        """Artifacts must exist, be non-trivial and belong to THIS onnx file (hashes from packaging)."""
        if not art.is_dir() or not any(art.glob("*.bin")):
            raise BackendUnavailable(f"TIDL artifacts not found in {art}")
        allowed = art / "allowedNode.txt"
        if not allowed.is_file() or not allowed.read_text(errors="replace").strip():
            raise BackendUnavailable("allowedNode.txt missing or empty: no layer would run on the accelerator")
        info = self.manifest.extra.get("tidl") if isinstance(self.manifest.extra, dict) else None
        if not isinstance(info, dict):
            raise BackendUnavailable("manifest.extra.tidl (artifact hashes) missing; re-package the model")
        if info.get("onnx_sha256") != self.manifest.onnx_sha256:
            raise BackendUnavailable("TIDL artifacts were compiled from a different ONNX file")
        for rel, digest in dict(info.get("files", {})).items():
            p = (art / rel).resolve()
            if not p.is_relative_to(art) or not p.is_file() or sha256_file(p) != digest:
                raise BackendUnavailable(f"TIDL artifact missing or modified: {rel}")

    def _probe_tidl(self, onnx_path: Path, art: Path, timeout_s: float) -> None:
        """Create a TIDL session and run one window in a CHILD process first.

        A firmware/artifact mismatch can crash or hang inside native TIDL code, which no in-process
        except clause can catch; the probe turns that into BackendUnavailable (-> explicit fallback).
        """
        if os.environ.get("TINY_AERO_SKIP_TIDL_PROBE") == "1":
            return
        code = (
            "import sys,numpy as np,onnxruntime as ort\n"
            "s=ort.InferenceSession(sys.argv[1],providers=['TIDLExecutionProvider','CPUExecutionProvider'],"
            "provider_options=[{'artifacts_folder':sys.argv[2],'debug_level':0},{}])\n"
            "i=s.get_inputs()[0]\n"
            "o=s.run(None,{i.name:np.zeros([int(d) for d in i.shape],np.float32)})[0]\n"
            "assert np.all(np.isfinite(o)), 'non-finite output'\n"
            "print('TIDL_PROBE_OK', s.get_providers())\n"
        )
        try:
            r = subprocess.run([sys.executable, "-c", code, str(onnx_path), str(art)], capture_output=True,
                               text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            raise BackendUnavailable(f"TIDL probe timed out after {timeout_s:.0f} s") from None
        if r.returncode != 0 or "TIDL_PROBE_OK" not in r.stdout:
            tail = (r.stderr or r.stdout).strip().splitlines()[-3:]
            raise BackendUnavailable(f"TIDL probe failed (exit {r.returncode}): {' | '.join(tail)}")

    def _tidl_session(self, ort, onnx_path: Path, so, available: List[str], probe_timeout_s: float = 180.0):
        if "TIDLExecutionProvider" not in available:
            raise BackendUnavailable(f"TIDLExecutionProvider not available (providers: {available})")
        if not self.manifest.tidl_artifacts_dir:
            raise BackendUnavailable("manifest has no tidl_artifacts_dir")
        art = (self.model_dir / self.manifest.tidl_artifacts_dir).resolve()
        if not art.is_relative_to(self.model_dir):
            raise ModelIntegrityError("tidl_artifacts_dir escapes model directory")
        self._check_tidl_artifacts(art)
        self._probe_tidl(onnx_path, art, probe_timeout_s)
        opts = {"artifacts_folder": str(art), "debug_level": 0}
        try:
            sess = ort.InferenceSession(str(onnx_path), sess_options=so,
                                        providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                        provider_options=[opts, {}])
            if "TIDLExecutionProvider" not in sess.get_providers():
                raise BackendUnavailable("session created but TIDLExecutionProvider not active")
            inp = sess.get_inputs()[0]
            out = sess.run(None, {inp.name: np.zeros(self.manifest.input_shape, np.float32)})[0]
            if not np.all(np.isfinite(out)):
                raise BackendUnavailable("TIDL session produced non-finite output")
        except BackendUnavailable:
            raise
        except Exception as exc:  # any runtime error from the provider -> explicit, reported fallback
            raise BackendUnavailable(f"TIDL session failed: {type(exc).__name__}: {exc}") from None
        return sess

    def cpu_reference_logits(self, x_nchw: np.ndarray) -> np.ndarray:
        """FP32 CPU logits of the same ONNX model (used to check TIDL agreement)."""
        if self._cpu_ref is None:
            import onnxruntime as ort

            self._cpu_ref = ort.InferenceSession(str(self._onnx_path), sess_options=self._so,
                                                 providers=["CPUExecutionProvider"])
        out = self._cpu_ref.run(None, {self._cpu_ref.get_inputs()[0].name: x_nchw})[0]
        return np.asarray(out, dtype=np.float32).reshape(x_nchw.shape[0], -1)

    @property
    def output_names(self) -> List[str]:
        return [o.name for o in self.session.get_outputs()]

    def outputs(self, x_nchw: np.ndarray) -> Dict[str, np.ndarray]:
        """All model outputs in one inference (e.g. logits, severity_logits, embedding)."""
        outs = self.session.run(None, {self.input_name: x_nchw})
        return {n: np.asarray(o, dtype=np.float32).reshape(x_nchw.shape[0], -1)
                for n, o in zip(self.output_names, outs)}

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
