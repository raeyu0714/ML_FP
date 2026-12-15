"""README §8 Hybrid: pair context before native Tiny coarse/fine matching.

The exact context operator follows the documented Tiny-Cross40 design.  The
coarse and fine operators are the installed official TinyRoMa methods; this
module adds no alternative correlation/refinement implementation.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class HybridContext(nn.Module):
    """Bidirectional shared 40x40 cross-attention injected at Tiny 1/8."""
    def __init__(self, channels: int = 64, heads: int = 4):
        super().__init__()
        if channels != 64 or heads != 4:
            raise ValueError("Pinned Tiny-Cross40 context is 64d / 4 heads")
        self.norm = nn.LayerNorm(channels)
        self.attention = nn.MultiheadAttention(channels, heads, dropout=0.0,
                                               batch_first=True)
        self.residual = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    def forward(self, first: torch.Tensor, second: torch.Tensor):
        if first.shape != second.shape or first.ndim != 4 or first.shape[1] != 64:
            raise ValueError("Expected equal [B,64,H,W] coarse feature maps")
        b, c, h, w = first.shape
        if h % 2 or w % 2:
            raise ValueError("Stride-8 map dimensions must be divisible by two")
        a, z = (self.norm(F.avg_pool2d(x, 2).flatten(2).transpose(1, 2))
                for x in (first, second))
        # Simultaneous updates ensure neither image direction gets ordering bias.
        read_a = self.attention(a, z, z, need_weights=False)[0]
        read_b = self.attention(z, a, a, need_weights=False)[0]

        def inject(original, read):
            low = read.transpose(1, 2).reshape(b, c, h // 2, w // 2)
            return original + F.interpolate(self.residual(low), size=(h, w),
                                             mode="bilinear", align_corners=False)

        return inject(first, read_a), inject(second, read_b)


class HybridTiny(nn.Module):
    """Native TinyRoMa backbone plus pre-correlation cross-image context."""
    def __init__(self, tiny: nn.Module, context: HybridContext | None = None):
        super().__init__()
        self.tiny = tiny
        self.context = context if context is not None else HybridContext()

    def forward(self, batch):
        if set(batch) != {"im_A", "im_B"}:
            raise ValueError("Expected TinyRoMa im_A/im_B input contract")
        first, second = batch["im_A"], batch["im_B"]
        if first.shape != second.shape or first.ndim != 4 or first.shape[1] != 3:
            raise ValueError("Expected equal RGB image batches")
        from tiny_joint_context import native_pair_forward
        stages, _ = native_pair_forward(self.tiny, first, second, adapter=self.context)
        return stages
