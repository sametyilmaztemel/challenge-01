"""Export a TinyMotionNet checkpoint to a static-shape ONNX model and verify parity.

python -m training.export_onnx --checkpoint runs/<exp>/best.pt --out model/tinymotionnet.onnx
python -m training.export_onnx --placeholder --classes 4 --out /tmp/placeholder.onnx   # untrained, for toolchain tests
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from training.tinymotionnet import TinyMotionNet

OPSET = 11  # conservative opset for TIDL (verified against TI docs, see docs/GEMSTONE_DEPLOYMENT.md)


def fold_bn(model: TinyMotionNet) -> TinyMotionNet:
    """Fold BatchNorm into the preceding conv (exact in eval mode)."""
    model = model.eval()
    for blk in model.features:
        conv, bn = blk.conv, blk.bn
        w = conv.weight.data
        std = torch.sqrt(bn.running_var + bn.eps)
        scale = bn.weight.data / std
        new_conv = torch.nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size,
                                   stride=conv.stride, padding=conv.padding, bias=True)
        new_conv.weight.data = w * scale.reshape(-1, 1, 1, 1)
        new_conv.bias.data = bn.bias.data - bn.running_mean * scale
        blk.conv = new_conv
        blk.bn = torch.nn.Identity()
    return model


def export(model: TinyMotionNet, out: Path, window: int = 128, input_name: str = "imu") -> None:
    model = fold_bn(model).eval()
    dummy = torch.zeros(1, 6, 1, window)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, dummy, str(out), input_names=[input_name], output_names=["logits"],
                      opset_version=OPSET, do_constant_folding=True, dynamic_axes=None)
    import onnx

    m = onnx.load(str(out))
    onnx.checker.check_model(m)
    onnx.shape_inference.infer_shapes(m)


def parity(model: TinyMotionNet, onnx_path: Path, window: int = 128, n: int = 64, seed: int = 0) -> float:
    import onnxruntime as ort

    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 1, 6, 1, window, generator=g)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    model = model.eval()
    worst = 0.0
    with torch.no_grad():
        for xi in x:
            ref = model(xi).numpy()
            got = sess.run(None, {name: xi.numpy()})[0]
            worst = max(worst, float(np.abs(ref - got).max()))
    return worst


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--placeholder", action="store_true")
    ap.add_argument("--classes", type=int, default=4)
    ap.add_argument("--widths", default="16,32,64")
    ap.add_argument("--window", type=int, default=128)
    ap.add_argument("--no-pool", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.placeholder:
        torch.manual_seed(0)
        model = TinyMotionNet(a.classes, widths=[int(v) for v in a.widths.split(",")], pool=not a.no_pool)
        model.eval()
    else:
        ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
        cfg = ck["model_cfg"]
        model = TinyMotionNet(**cfg)
        model.load_state_dict(ck["state_dict"])
    has_pool = any(isinstance(b.pool, torch.nn.MaxPool2d) for b in model.features)
    ref_model = TinyMotionNet(model.head.out_features, widths=[b.conv.out_channels for b in model.features],
                              kernels=[b.conv.kernel_size[1] for b in model.features], pool=has_pool)
    ref_model.load_state_dict(model.state_dict())
    export(model, a.out, a.window)
    err = parity(ref_model, a.out, a.window)
    print(json.dumps({"onnx": str(a.out), "opset": OPSET, "max_abs_diff_vs_torch": err}))
    if err > 1e-4:
        raise SystemExit(f"parity check failed: {err}")


if __name__ == "__main__":
    main()
