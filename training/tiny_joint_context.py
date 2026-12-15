"""Pair-conditioned 1/8 context before official Tiny RoMa correlation.

The official Tiny implementation and checkpoint are unchanged. Both context
arms have identical parameters; only which image supplies keys/values differs.
"""

import torch
from torch import nn
from torch.nn import functional as F


class PairContext(nn.Module):
    def __init__(self, mode: str):
        super().__init__()
        if mode not in {"cross", "self"}:
            raise ValueError(mode)
        self.mode = mode
        self.norm = nn.LayerNorm(64)
        self.attention = nn.MultiheadAttention(64, 4, dropout=0.0, batch_first=True)
        self.residual = nn.Conv2d(64, 64, 1)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    def forward(self, first: torch.Tensor, second: torch.Tensor):
        if first.shape != second.shape or first.ndim != 4 or first.shape[1] != 64:
            raise RuntimeError("Expected equal 64-channel Tiny 1/8 maps")
        h, w = first.shape[-2:]
        if h != 80 or w != 80:
            raise RuntimeError(f"Frozen 640-input/80-feature contract changed: {(h, w)}")
        a, b = (F.avg_pool2d(x, 2).flatten(2).transpose(1, 2) for x in (first, second))
        a, b = self.norm(a), self.norm(b)
        if self.mode == "cross":
            ka, kb = b, a
        else:
            ka, kb = a, b
        read_a = self.attention(a, ka, ka, need_weights=False)[0]
        read_b = self.attention(b, kb, kb, need_weights=False)[0]
        def inject(original, read):
            low = read.transpose(1, 2).reshape(original.shape[0], 64, 40, 40)
            return original + F.interpolate(self.residual(low), size=(80, 80),
                                            mode="bilinear", align_corners=False)
        return inject(first, read_a), inject(second, read_b)


def native_pair_forward(tiny, im_a, im_b, adapter=None, capture_corr=False):
    """Temporary, autograd-preserving hook at Tiny.forward_single output."""
    if im_a.shape != im_b.shape or im_a.ndim != 4 or tuple(im_a.shape[-2:]) not in ((640, 640), (768, 1024)):
        raise RuntimeError("This preflight supports equal 640x640 or native 768x1024 pairs only")
    original_single, original_corr = tiny.forward_single, tiny.corr_volume
    captured = {}

    def pair_single(images):
        fine, coarse = original_single(images)
        if adapter is None:
            return fine, coarse
        if (images.shape[0] < 2 or images.shape[0] % 2 or coarse.ndim != 4
                or coarse.shape[1] != 64 or coarse.shape[-2] % 2 or coarse.shape[-1] % 2):
            raise RuntimeError("Official Tiny pair batching/coarse geometry changed")
        pair_count = images.shape[0] // 2
        a, b = adapter(coarse[:pair_count], coarse[pair_count:])
        return fine, torch.cat((a, b), dim=0)

    def correlation(left, right):
        value = original_corr(left, right)
        if capture_corr:
            captured["corr"] = value
        return value

    tiny.forward_single, tiny.corr_volume = pair_single, correlation
    try:
        stages = tiny.forward({"im_A": im_a, "im_B": im_b})
        if set(stages) != {8, 4}:
            raise RuntimeError("Official Tiny stage outputs changed")
        return stages, captured.get("corr")
    finally:
        tiny.forward_single, tiny.corr_volume = original_single, original_corr
