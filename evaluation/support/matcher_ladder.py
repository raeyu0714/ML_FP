"""Progressive official LG/Tiny matching cores on cached, frozen XFeat.

No pretrained matcher weights are copied into the controlled arms. Official
pretrained references belong to a separate experiment label. No trainer here.
"""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F


LG_ARMS = ('lg_head', 'lg_self1', 'lg_pair1', 'lg_pair2', 'lg_pair6')
TINY_ARMS = ('tiny_corr', 'tiny_coarse', 'tiny_full')
ARMS = LG_ARMS + TINY_ARMS


def lg_template(seed=53, flash=True):
    """Random official building blocks, without downloads or default mutation."""
    from kornia.feature.lightglue import LightGlue
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = LightGlue(None, input_dim=64, descriptor_dim=96, n_layers=6,
                          num_heads=1, flash=flash, mp=False, weights=None,
                          add_scale_ori=False, add_laf=False,
                          depth_confidence=-1, width_confidence=-1,
                          filter_threshold=0.1)
    # Identical readout initialization for every rung, including full depth.
    for head in model.log_assignment[1:]:
        head.load_state_dict(model.log_assignment[0].state_dict())
    return model


class LGLadder(nn.Module):
    def __init__(self, template, arm, detach_features=True):
        super().__init__()
        if arm not in LG_ARMS:
            raise ValueError(arm)
        self.arm = arm
        # The established pilot uses detached cached XFeat descriptors. The
        # paired fine-tuning matrix opts out explicitly to keep descriptor
        # gradients connected to its registered XFeat feature path.
        self.detach_features = bool(detach_features)
        self.input_proj = copy.deepcopy(template.input_proj)
        self.assignment = copy.deepcopy(template.log_assignment[0])
        self.posenc = None
        self.self_only = None
        self.layers = nn.ModuleList()
        if arm != 'lg_head':
            self.posenc = copy.deepcopy(template.posenc)
            if arm == 'lg_self1':
                self.self_only = copy.deepcopy(template.transformers[0].self_attn)
            else:
                depth = {'lg_pair1': 1, 'lg_pair2': 2, 'lg_pair6': 6}[arm]
                self.layers.extend(copy.deepcopy(template.transformers[:depth]))

    def forward(self, desc0, desc1, xy0, xy1, hw0, hw1):
        from kornia.feature.lightglue import normalize_keypoints
        if desc0.ndim != 3 or desc1.ndim != 3 or desc0.shape[0] != 1 or desc1.shape[0] != 1:
            raise ValueError('Unpadded single-pair [1,N,64] required')
        if desc0.shape[-1] != 64 or desc1.shape[-1] != 64:
            raise ValueError('Expected official 64D descriptors')
        if xy0.shape != desc0.shape[:2] + (2,) or xy1.shape != desc1.shape[:2] + (2,):
            raise ValueError('Keypoint/descriptor alignment changed')
        if self.detach_features:
            desc0, desc1 = desc0.detach(), desc1.detach()
        a, b = self.input_proj(desc0), self.input_proj(desc1)
        if self.posenc is not None:
            size0 = xy0.new_tensor([[hw0[1], hw0[0]]])
            size1 = xy1.new_tensor([[hw1[1], hw1[0]]])
            ea = self.posenc(normalize_keypoints(xy0.detach(), size0))
            eb = self.posenc(normalize_keypoints(xy1.detach(), size1))
            if self.self_only is not None:
                a, b = self.self_only(a, ea), self.self_only(b, eb)
            for layer in self.layers:
                a, b = layer(a, b, ea, eb)
        if not a.shape[1] or not b.shape[1]:
            # No matchable candidates; do not apply softmax over an empty axis.
            return a.new_zeros((1, a.shape[1] + 1, b.shape[1] + 1))
        return self.assignment(a, b)[0]


def decode_lg(scores, threshold=0.1):
    from kornia.feature.lightglue import filter_matches
    if scores.shape[1] <= 1 or scores.shape[2] <= 1:
        return torch.empty((0, 2), dtype=torch.long, device=scores.device)
    m0, _, _, _ = filter_matches(scores, threshold)
    i = torch.where(m0[0] >= 0)[0]
    return torch.stack((i, m0[0, i]), -1)


def assignment_loss(scores, labels0, labels1):
    """Bidirectional NLL: -2 ignore, -1 verified unmatched, >=0 target ID.

    Real-data geometry/visibility qualification is deliberately not inferred
    here. In particular missing depth is never silently labelled unmatched.
    """
    m, n = scores.shape[1] - 1, scores.shape[2] - 1
    if labels0.shape != (m,) or labels1.shape != (n,):
        raise ValueError('Label/support shape mismatch')
    terms = []
    for labels, limit, matrix in ((labels0, n, scores[0]),
                                   (labels1, m, scores[0].T)):
        if torch.any(labels < -2) or torch.any(labels >= limit):
            raise ValueError('Label outside candidate support')
        valid = labels != -2
        if valid.any():
            target = torch.where(labels == -1, limit, labels)
            terms.append(-matrix[torch.where(valid)[0], target[valid]].mean())
    if not terms:
        raise ValueError('No supervised candidates; skip explicitly in schedule')
    return torch.stack(terms).mean()


class TinyLadder(nn.Module):
    """Official Tiny operators, optional official coarse/fine CNNs.

    Frozen feature maps are supplied externally. The official Tiny template
    (containing the backbone) is not registered as a child or optimized.
    Official exact-training/approximate-eval readout and coarse->fine detach
    are retained, and replayed separately in tests.
    """
    def __init__(self, template, arm, detach_features=True):
        super().__init__()
        if arm not in TINY_ARMS:
            raise ValueError(arm)
        self.arm = arm
        # Defaults preserve the cached, frozen-feature pilot. The matrix
        # adapter sets this false only when live XFeat maps are registered.
        self.detach_features = bool(detach_features)
        # Bind original class methods without retaining an entire network.
        self._corr = type(template).corr_volume
        self._read = type(template).pos_embed
        self.exact_softmax = template.exact_softmax
        self.coarse = copy.deepcopy(template.coarse_matcher) if arm != 'tiny_corr' else None
        self.fine = copy.deepcopy(template.fine_matcher) if arm == 'tiny_full' else None

    def forward(self, coarse0, coarse1, fine0, fine1, target_hw):
        tensors = (coarse0, coarse1, fine0, fine1)
        if any(t.ndim != 4 or t.shape[0] != 1 for t in tensors):
            raise ValueError('Expected single-pair feature maps')
        if coarse0.shape != coarse1.shape or fine0.shape != fine1.shape:
            raise ValueError('This initial contract requires equal resized dimensions')
        if coarse0.shape[1] != 64 or fine0.shape[1] != 24:
            raise ValueError('Tiny expects coarse64/fine24')
        if coarse0.shape[-2] % 4 or coarse0.shape[-1] % 4:
            raise ValueError('Official approximate readout needs multiples of four')
        c0, c1, f0, f1 = ([x.detach() for x in tensors] if self.detach_features else tensors)
        corr = self._corr(self, c0, c1)
        initial = self._read(self, corr)
        matches = torch.cat((initial, torch.zeros_like(initial[:, :1])), 1)
        scale = matches.new_tensor((2 / target_hw[1], 2 / target_hw[0], 1))[None, :, None, None]
        if self.coarse is not None:
            warped = F.grid_sample(c1, initial.permute(0, 2, 3, 1), align_corners=False)
            matches = matches + self.coarse(torch.cat((c0, warped, initial), 1)) * scale
        result = {8: {'flow': matches[:, :2], 'certainty': matches[:, 2:]}}
        if self.fine is not None:
            up = F.interpolate(matches, size=f0.shape[-2:], mode='bilinear', align_corners=False).detach()
            warped = F.grid_sample(f1, up[:, :2].permute(0, 2, 3, 1), align_corners=False)
            full = up + self.fine(torch.cat((f0, warped, up[:, :2]), 1)) * scale
            result[4] = {'flow': full[:, :2], 'certainty': full[:, 2:]}
        return result


def tiny_engineering_loss(stages):
    """Artificial zero-flow/positive-confidence target; NOT geometry accuracy."""
    return sum(F.smooth_l1_loss(s['flow'], torch.zeros_like(s['flow']))
               + F.binary_cross_entropy_with_logits(s['certainty'], torch.ones_like(s['certainty']))
               for s in stages.values())


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def parameter_gradients(model):
    result = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            result[name] = None if p.grad is None else float(p.grad.detach().float().norm())
    return result
