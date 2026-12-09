#!/usr/bin/env python3
"""Compile a TinyMotionNet ONNX model for TIDL (AM67A / J722S, SDK 11.00) on x86_64.

Runs inside the training/tidl Docker image (TI onnxruntime_tidl 1.15 wheel +
TIDL_TOOLS/AM67A from edgeai-tidl-tools 11_00_06_00, see Dockerfile). Writes the TIDL
artifacts plus compile_report.json (subgraph count, delegated nodes, nodes
left on CPU, tool versions, timings, artifact sizes).

Example:
  python3 compile_tidl.py --onnx model.onnx --out-dir out/std \
      --calib-npy calib.npy --frames 32 --tensor-bits 8
"""
import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import sys
import time

import numpy as np


def _cflush():
    """Flush C stdio buffers so native TIDL prints land inside the fd redirect."""
    try:
        import ctypes
        ctypes.CDLL(None).fflush(None)
    except Exception:
        pass

INPUT_NAME = "imu"
INPUT_SHAPE = (1, 6, 1, 128)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class FdCapture:
    """Capture native (C/C++) stdout+stderr written by the TIDL libraries."""

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        sys.stdout.flush()
        sys.stderr.flush()
        self.f = open(self.path, "wb")
        self.saved = (os.dup(1), os.dup(2))
        os.dup2(self.f.fileno(), 1)
        os.dup2(self.f.fileno(), 2)
        return self

    def __exit__(self, *exc):
        _cflush()
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(self.saved[0], 1)
        os.dup2(self.saved[1], 2)
        os.close(self.saved[0])
        os.close(self.saved[1])
        self.f.close()
        return False


def read_text(path):
    try:
        with open(path, "r", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def parse_allowed_nodes(path):
    """allowedNode.txt (TIDL 11.00): line 1 = number of subgraphs, then per subgraph
    a node count followed by that many ONNX graph node indices."""
    txt = read_text(path)
    if txt is None:
        return None, []
    vals = [int(t) for t in txt.split()]
    if not vals:
        return 0, []
    n_sub, pos, subs = vals[0], 1, []
    for _ in range(n_sub):
        cnt = vals[pos]
        subs.append(vals[pos + 1:pos + 1 + cnt])
        pos += 1 + cnt
    return n_sub, subs


def parse_log(log):
    """Extract parser verdicts, the C7x/CPU summary table and the optimization table."""
    clean = re.sub(r"\x1b\[[0-9;]*m", "", log)
    verdicts = [{"verdict": v.strip(), "op_type": t, "name": n} for v, t, n in re.findall(
        r"\[PARSER\]\s+([A-Z ]+?):.*?layer type - (\w+),\s*Node name - (\S+)", clean)]
    cores = {}
    for core, nodes_, subs in re.findall(r"\|\s*(C7x|CPU)\s*\|\s*(\d+)\s*\|\s*(\S+)\s*\|", clean):
        cores[core] = {"nodes": int(nodes_), "subgraphs": subs}
    opt = {name: {"before": int(b), "after": int(a)} for name, b, a in re.findall(
        r"\|\s*(TIDL_\w+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|", clean)}
    reasons = [{"op_type": t, "name": n, "reason": r.strip()} for t, n, r in re.findall(
        r"^\|\s*(\w+)\s*\|\s*(\S+)\s*\|\s*(Layer \d+ - .*?)\s*\|\s*$", clean, re.M)]
    errors = sorted(set(ln.strip() for ln in clean.splitlines() if "ERROR" in ln and "VX_ZONE" not in ln))
    m = re.search(r"Final number of subgraphs created are\s*:\s*(\d+),\s*- Offloaded Nodes - (\d+),\s*Total Nodes - (\d+)",
                  clean)
    final = {"subgraphs": int(m.group(1)), "offloaded": int(m.group(2)), "total": int(m.group(3))} if m else None
    return verdicts, cores, opt, errors, final, reasons


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--calib-npy", help="float32 array [N,6,1,128]")
    ap.add_argument("--random-calib", type=int, default=0,
                    help="placeholder only: use N random-normal frames instead of --calib-npy")
    ap.add_argument("--frames", type=int, default=32, help="advanced_options:calibration_frames")
    ap.add_argument("--c7x-firmware", default="11_00_00_00", help="advanced_options:c7x_firmware_version")
    ap.add_argument("--iterations", type=int, default=5, help="advanced_options:calibration_iterations")
    ap.add_argument("--tensor-bits", type=int, default=8, choices=(8, 16, 32))
    ap.add_argument("--accuracy-level", type=int, default=1)
    ap.add_argument("--debug-level", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-convert", type=int, default=3,
                    help="advanced_options:add_data_convert_ops (TI examples use 3; with 0 the x86 emulation returned "
                         "wrong values for ReLU/Flatten outputs in our tests)")
    ap.add_argument("--deny-op", action="append", default=[], metavar="OP",
                    help="keep this ONNX op type on CPU (deny_list:layer_type), e.g. Gemm (repeatable)")
    ap.add_argument("--opt", action="append", default=[], metavar="KEY=VALUE",
                    help="extra TIDL provider option, e.g. advanced_options:add_data_convert_ops=3 (repeatable)")
    args = ap.parse_args()

    import onnx
    import onnxruntime as rt

    tidl_tools = os.environ.get("TIDL_TOOLS_PATH")
    if not tidl_tools or not os.path.isdir(tidl_tools):
        sys.exit("TIDL_TOOLS_PATH not set or missing")

    if args.calib_npy:
        calib = np.load(args.calib_npy).astype(np.float32)
        calib_src = os.path.basename(args.calib_npy)
    elif args.random_calib > 0:
        calib = np.random.default_rng(args.seed).standard_normal(
            (args.random_calib,) + INPUT_SHAPE[1:]).astype(np.float32)
        calib_src = "random_normal(seed=%d) PLACEHOLDER" % args.seed
    else:
        sys.exit("need --calib-npy or --random-calib N")
    if calib.ndim != 4 or tuple(calib.shape[1:]) != INPUT_SHAPE[1:]:
        sys.exit("calibration array must be [N,6,1,128], got %s" % (calib.shape,))
    n_frames = min(args.frames, calib.shape[0])

    out_dir = os.path.abspath(args.out_dir)
    art_dir = os.path.join(out_dir, "artifacts")
    if os.path.isdir(art_dir):
        shutil.rmtree(art_dir)
    os.makedirs(art_dir)

    model_path = os.path.join(out_dir, "model.onnx")
    shutil.copyfile(args.onnx, model_path)
    onnx.shape_inference.infer_shapes_path(model_path, model_path)
    model = onnx.load(model_path)
    nodes = [{"name": n.name, "op_type": n.op_type, "outputs": list(n.output)} for n in model.graph.node]

    opts = {
        "tidl_tools_path": tidl_tools,
        "artifacts_folder": art_dir,
        "tensor_bits": args.tensor_bits,
        "accuracy_level": args.accuracy_level,
        "debug_level": args.debug_level,
        "advanced_options:calibration_frames": n_frames,
        "advanced_options:calibration_iterations": args.iterations,
        "advanced_options:add_data_convert_ops": args.data_convert,
        # O1 boards run C7x firmware 11_00_00_00 (forum topic 984): pin it explicitly.
        "advanced_options:c7x_firmware_version": args.c7x_firmware,
    }
    if args.deny_op:
        opts["deny_list:layer_type"] = ", ".join(args.deny_op)
    for kv in args.opt:
        k, v = kv.split("=", 1)
        opts[k] = int(v) if re.fullmatch(r"-?\d+", v) else v

    # TIDL needs a writable cwd (mkstemp) and enough /dev/shm (docker: --shm-size).
    log_path = os.path.join(out_dir, "compile.log")
    t0 = time.time()
    with FdCapture(log_path):
        so = rt.SessionOptions()
        sess = rt.InferenceSession(model_path, providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                                   provider_options=[opts, {}], sess_options=so)
        t_sess = time.time()
        in_name = sess.get_inputs()[0].name
        for i in range(n_frames):
            sess.run(None, {in_name: calib[i:i + 1]})
        del sess
    t1 = time.time()

    log = read_text(log_path) or ""
    sys.stdout.write(log)
    verdicts, cores, opt_table, errors, final, reasons = parse_log(log)
    n_sub, subs = parse_allowed_nodes(os.path.join(art_dir, "allowedNode.txt"))
    delegated_idx = sorted({i for sub in subs for i in sub})
    subgraphs = n_sub if n_sub is not None else (final or {}).get("subgraphs")
    delegated = len(delegated_idx)
    not_delegated = [n for i, n in enumerate(nodes) if i not in set(delegated_idx)]

    artifacts = []
    for root, _, files in os.walk(art_dir):
        for fn in sorted(files):
            p = os.path.join(root, fn)
            artifacts.append({"path": os.path.relpath(p, art_dir), "bytes": os.path.getsize(p),
                              "sha256": sha256(p) if os.path.getsize(p) < (64 << 20) else None})
    net_bins = [a for a in artifacts if a["path"].endswith("_tidl_net.bin")]

    try:
        import importlib.metadata as md
        ort_dist = md.version("onnxruntime_tidl")
    except Exception:
        ort_dist = None
    report = {
        "onnx": os.path.basename(args.onnx),
        "onnx_sha256": sha256(args.onnx),
        "success": bool(net_bins) and subgraphs is not None and subgraphs > 0,
        "subgraphs": subgraphs,
        "nodes_delegated": delegated,
        "nodes_total": len(nodes),
        "allowed_node_subgraphs": [[{"idx": i, "name": nodes[i]["name"], "op_type": nodes[i]["op_type"]}
                                    for i in sub] for sub in subs],
        "log_core_summary": cores,
        "log_final_line": final,
        "log_tidl_layer_optimization": opt_table,
        "log_parser_verdicts": verdicts,
        "log_errors": errors,
        "log_cpu_fallback_reasons": reasons,
        "not_delegated_nodes": [{"name": n["name"], "op_type": n["op_type"]} for n in not_delegated],
        "op_types": sorted({n["op_type"] for n in nodes}),
        "options": {k: v for k, v in opts.items() if k not in ("tidl_tools_path", "artifacts_folder")},
        "calibration": {"source": calib_src, "frames_used": n_frames, "available": int(calib.shape[0])},
        "versions": {
            "tidl_tools_tag": read_text("/opt/ti/TIDL_REL").strip() if read_text("/opt/ti/TIDL_REL") else None,
            "tidl_tools_version_txt": (read_text(os.path.join(tidl_tools, "version.txt")) or "").strip(),
            "onnxruntime": rt.__version__,
            "onnxruntime_tidl_dist": ort_dist,
            "onnx": onnx.__version__,
            "numpy": np.__version__,
            "python": platform.python_version(),
            "providers_available": rt.get_available_providers(),
        },
        "timings_s": {"session_create": round(t_sess - t0, 3), "total_compile": round(t1 - t0, 3)},
        "artifacts": artifacts,
    }
    with open(os.path.join(out_dir, "compile_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("\n== compile_report: success=%s subgraphs=%s delegated=%d/%d not_delegated=%s time=%.1fs"
          % (report["success"], subgraphs, delegated, len(nodes),
             [n["op_type"] for n in not_delegated], t1 - t0))
    return 0 if report["success"] else 2


if __name__ == "__main__":
    sys.exit(main())
