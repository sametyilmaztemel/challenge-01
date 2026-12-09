"""TinyMotionNet model family (PyTorch).

Temporal 1-D convolutions are expressed as Conv2d with kernel (1, k) on NCHW [B, 6, 1, W] tensors so
that the exported ONNX graph only contains operators commonly supported by TI TIDL
(Conv, Relu, MaxPool, GlobalAveragePool, Flatten, Gemm). BatchNorm is folded into Conv at export.
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int, k: int, pool: bool):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, kernel_size=(1, k), padding=(0, k // 2), bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.act = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)) if pool else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.act(self.bn(self.conv(x))))


class TinyMotionNet(nn.Module):
    """Conv(1x7) -> Conv(1x5) -> Conv(1x3) -> GAP -> Linear.

    widths=(16, 32, 64) is the "standard" variant; (8, 16, 32) the "narrow" variant.
    pool=False removes the (1,2) max-pools (TIDL validates only square pool/stride; see ADR-0003).
    """

    def __init__(self, n_classes: int, in_ch: int = 6, widths: Sequence[int] = (16, 32, 64),
                 kernels: Sequence[int] = (7, 5, 3), dropout: float = 0.1, pool: bool = True):
        super().__init__()
        layers = []
        cin = in_ch
        for i, (w, k) in enumerate(zip(widths, kernels)):
            layers.append(ConvBlock(cin, w, k, pool=pool and i < len(widths) - 1))
            cin = w
        self.features = nn.Sequential(*layers)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(cin, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.gap(self.features(x))
        x = torch.flatten(x, 1)
        return self.head(self.dropout(x))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_macs(model: TinyMotionNet, window: int = 128) -> int:
    """Multiply-accumulates for one [1,6,1,window] inference (conv + linear)."""
    macs = 0
    w = window
    for blk in model.features:
        conv = blk.conv
        macs += conv.in_channels * conv.out_channels * conv.kernel_size[1] * w
        if isinstance(blk.pool, nn.MaxPool2d):
            w //= 2
    macs += model.head.in_features * model.head.out_features
    return macs
