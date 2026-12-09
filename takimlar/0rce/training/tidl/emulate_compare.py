#!/usr/bin/env python3
"""Compare TIDL host emulation (INT8/16 on x86) against ONNX Runtime CPU FP32.

Uses the artifacts written by compile_tidl.py. On x86, TIDLExecutionProvider
runs the delegated subgraphs through the TIDL PC emulation library.

Example:
  python3 emulate_compare.py --out-dir out/std --inputs-npy test.npy
"""
import argparse
import json
import os
import re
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


class FdSilence:
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        sys.stdout.flush()
        self.f = open(self.path, "ab")
        self.saved = (os.dup(1), os.dup(2))
        os.dup2(self.f.fileno(), 1)
        os.dup2(self.f.fileno(), 2)

    def __exit__(self, *exc):
        _cflush()
        sys.stdout.flush()
        os.dup2(self.saved[0], 1)
        os.dup2(self.saved[1], 2)
        os.close(self.saved[0])
        os.close(self.saved[1])
        self.f.close()
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True, help="compile_tidl.py output dir (model.onnx + artifacts/)")
    ap.add_argument("--onnx", help="defaults to <out-dir>/model.onnx")
    ap.add_argument("--inputs-npy", help="float32 [N,6,1,128]")
    ap.add_argument("--random", type=int, default=0, help="placeholder only: N random-normal inputs")
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    import onnxruntime as rt

    out_dir = os.path.abspath(args.out_dir)
    model = args.onnx or os.path.join(out_dir, "model.onnx")
    art = os.path.join(out_dir, "artifacts")
    if args.inputs_npy:
        x = np.load(args.inputs_npy).astype(np.float32)
        src = os.path.basename(args.inputs_npy)
    elif args.random > 0:
        x = np.random.default_rng(args.seed).standard_normal((args.random, 6, 1, 128)).astype(np.float32)
        src = "random_normal(seed=%d) PLACEHOLDER" % args.seed
    else:
        sys.exit("need --inputs-npy or --random N")

    cpu = rt.InferenceSession(model, providers=["CPUExecutionProvider"])
    log = os.path.join(out_dir, "emulate.log")
    if os.path.exists(log):
        os.remove(log)
    with FdSilence(log):
        tidl = rt.InferenceSession(model, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                   provider_options=[{"artifacts_folder": art}, {}],
                                   sess_options=rt.SessionOptions())
    name = cpu.get_inputs()[0].name

    ref, emu = [], []
    t_cpu = t_emu = 0.0
    for i in range(x.shape[0]):
        xi = x[i:i + 1]
        t = time.time()
        ref.append(cpu.run(None, {name: xi})[0])
        t_cpu += time.time() - t
        t = time.time()
        with FdSilence(log):
            emu.append(tidl.run(None, {name: xi})[0])
        t_emu += time.time() - t
    ref = np.concatenate(ref).reshape(x.shape[0], -1)
    emu = np.concatenate(emu).reshape(x.shape[0], -1)
    diff = np.abs(ref - emu)
    rng = float(ref.max() - ref.min()) or 1.0
    res = {
        "inputs": src,
        "n": int(x.shape[0]),
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "max_abs_diff_rel_to_logit_range": float(diff.max() / rng),
        "logit_range_cpu": [float(ref.min()), float(ref.max())],
        "argmax_agreement": float(np.mean(ref.argmax(1) == emu.argmax(1))),
        "argmax_class_counts_cpu": np.bincount(ref.argmax(1), minlength=ref.shape[1]).tolist(),
        "argmax_class_counts_tidl": np.bincount(emu.argmax(1), minlength=emu.shape[1]).tolist(),
        "providers_tidl_session": tidl.get_providers(),
        "mean_ms_cpu": 1000 * t_cpu / x.shape[0],
        "mean_ms_tidl_emulation": 1000 * t_emu / x.shape[0],
        "note": "x86 emulation timing is NOT indicative of C7x latency",
    }
    with open(log, errors="replace") as f:
        m = re.search(r"Final number of subgraphs created are\s*:\s*(\d+),\s*- Offloaded Nodes - (\d+),"
                      r"\s*Total Nodes - (\d+)", f.read())
    res["ep_offload"] = ({"subgraphs": int(m.group(1)), "offloaded": int(m.group(2)), "total": int(m.group(3))}
                         if m else None)
    with open(os.path.join(out_dir, "emulate_report.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
