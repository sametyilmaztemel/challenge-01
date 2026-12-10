"""Install compiled TIDL artifacts into model/tidl/ and bind them to the packaged ONNX in manifest.json.

python -m training.tidl.install_artifacts --compile-dir <run_on_host output dir> [--model-dir model]

Checks that the artifacts were compiled from exactly model/<onnx_file> (sha256), copies only the runtime
files (no tempDir/ debug output), and writes manifest.extra.tidl = {onnx_sha256, files{sha256}, tools,
options, offload summary, not-delegated nodes, calibration source}. The runtime refuses TIDL when these
hashes do not match (src/tiny_aero/inference.py).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tiny_aero.contracts import ModelManifest  # noqa: E402

RUNTIME_FILES = ("allowedNode.txt", "onnxrtMetaData.txt")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compile-dir", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, default=ROOT / "model")
    a = ap.parse_args()
    rep = json.loads((a.compile_dir / "compile_report.json").read_text())
    if not rep.get("success"):
        raise SystemExit("compile_report.json says compilation failed")
    man = ModelManifest.load(a.model_dir / "manifest.json")
    if rep["onnx_sha256"] != man.onnx_sha256:
        raise SystemExit(f"artifacts compiled from {rep['onnx_sha256'][:12]}…, manifest ONNX is {man.onnx_sha256[:12]}…")
    src = a.compile_dir / "artifacts"
    man.tidl_artifacts_dir = man.tidl_artifacts_dir or "tidl"  # e.g. a device_update candidate (None until now)
    dst = a.model_dir / man.tidl_artifacts_dir
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    files = {}
    for p in sorted(src.iterdir()):
        if p.is_file() and (p.suffix == ".bin" or p.name in RUNTIME_FILES):
            shutil.copy2(p, dst / p.name)
            files[p.name] = sha(dst / p.name)
    if not any(n.endswith(".bin") for n in files) or "allowedNode.txt" not in files:
        raise SystemExit("artifacts incomplete (need *.bin and allowedNode.txt)")
    emu = {}
    if (a.compile_dir / "emulate_report.json").is_file():
        e = json.loads((a.compile_dir / "emulate_report.json").read_text())
        emu = {k: e.get(k) for k in ("n", "inputs", "max_abs_diff", "mean_abs_diff", "argmax_agreement", "ep_offload")}
    man.extra = dict(man.extra or {})
    man.extra["tidl"] = {
        "onnx_sha256": rep["onnx_sha256"],
        "files": files,
        "tools": rep.get("versions"),
        "options": rep.get("options"),
        "subgraphs": rep.get("subgraphs"),
        "nodes_delegated": rep.get("nodes_delegated"),
        "nodes_total": rep.get("nodes_total"),
        "not_delegated_nodes": rep.get("not_delegated_nodes"),
        "calibration": rep.get("calibration"),
        "host_emulation_vs_cpu": emu,
        "note": "compiled on x86-64 host; on-board C7x execution not yet verified",
    }
    man.save(a.model_dir / "manifest.json")
    total = sum((dst / n).stat().st_size for n in files)
    print(json.dumps({"installed": sorted(files), "bytes": total, "delegated": f"{rep.get('nodes_delegated')}/{rep.get('nodes_total')}",
                      "subgraphs": rep.get("subgraphs")}, indent=2))


if __name__ == "__main__":
    main()
