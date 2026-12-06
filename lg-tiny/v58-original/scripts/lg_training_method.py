"""Versioned LG training-method candidate, not the historical final-only ladder.

Assignment/confidence math follows GlueFactory 2d17e3b3. Geometry remains the
existing conservative author-warp support, explicitly NOT official LG GT.
This module does not replace the deployed runtime or authorize training.
"""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from matcher_ladder import LGLadder
from shared_window_native_lg import native_lg_recipe

GLUEFACTORY_PIN = '2d17e3b3bd7d30f0c828d4c4d3eac4ecefbf283d'


def method_lg_recipe(arm, state):
    recipe = copy.deepcopy(native_lg_recipe(arm, state))
    depth = max(1, recipe['depth'])
    recipe.update(schema='shared-lg-method-candidate-v2',
        loss='GlueFactory-style layer-averaged assignment NLL + token confidence',
        auxiliary_losses=depth > 1, assignment_heads=depth,
        confidence_heads=depth - 1, assignment_nll_balancing=.5, layer_gamma=1.,
        official_lg_training_reproduction=False,
        method_source=GLUEFACTORY_PIN,
        ignore_policy='-2 excluded from assignment; confidence uses detached prediction stability',
        exposure_policy='keep input order and batch8 denominator, including all-ignore pairs',
        step_policy='one AdamW step per batch, including finite zero loss; no resampling',
        gradient_policy='finite gradients; zero allowed; missing ownership requires qualification',
        readiness='candidate only; not connected to shared-window runtime')
    recipe['geometry']['official_gluefactory_gt'] = False
    recipe['initialization'] = ('original XFeat; seed53 fresh LG; common assignment initialization; '
                                'no old v1 optimizer/checkpoint import')
    return recipe


def assignment_nll(scores, labels):
    """Sparse equivalent of official NLLLoss with nll_balancing=.5.

    Reciprocal positive assignments count ONCE, negative denominators clamp
    each side independently, and absent categories keep their fixed .5 weight.
    Empty reductions remain connected to scores: all-ignore gives finite zero
    and zero (not None) score gradients. This is not old category renormalizing.
    """
    if scores.ndim != 3 or scores.shape[0] != 1:
        raise ValueError('Unpadded single-pair assignment required')
    m, n = scores.shape[1] - 1, scores.shape[2] - 1
    if m <= 0 or n <= 0 or not scores.is_floating_point():
        raise ValueError('Nonempty floating point assignment required')
    if len(labels) != 2 or not bool(torch.isfinite(scores).all()):
        raise ValueError('Finite scores and two label vectors required')
    y0, y1 = labels
    for y, size, limit in ((y0, m, n), (y1, n, m)):
        if (y.shape != (size,) or y.dtype != torch.long or y.device != scores.device
                or y.requires_grad or bool((y < -2).any()) or bool((y >= limit).any())):
            raise ValueError('Assignment label/support contract changed')
    ids0, ids1 = torch.where(y0 >= 0)[0], torch.where(y1 >= 0)[0]
    if (not torch.equal(y1[y0[ids0]], ids0)
            or not torch.equal(y0[y1[ids1]], ids1)):
        raise ValueError('Positive assignments must be reciprocal')
    neg0, neg1 = torch.where(y0 == -1)[0], torch.where(y1 == -1)[0]
    pos = -scores[0, ids0, y0[ids0]].sum() / max(len(ids0), 1)
    neg = -(scores[0, neg0, n].sum() + scores[0, m, neg1].sum()) / (
        max(len(neg0), 1) + max(len(neg1), 1))
    counts = dict(matched_pairs=len(ids0), unmatched=[len(neg0), len(neg1)],
                  ignored=[int((y0 == -2).sum()), int((y1 == -2).sum())])
    return .5 * pos + .5 * neg, dict(nll_pos=pos, nll_neg=neg, counts=counts)


class StabilityConfidence(nn.Module):
    """Official detached final-vs-intermediate argmax agreement, not GT accuracy."""
    def __init__(self, dim):
        super().__init__()
        self.token = nn.Sequential(nn.Linear(dim, 1), nn.Sigmoid())

    def loss(self, desc0, desc1, now, final):
        logit0 = self.token[0](desc0.detach()).squeeze(-1)
        logit1 = self.token[0](desc1.detach()).squeeze(-1)
        now, final = now.detach(), final.detach()
        correct0 = final[:, :-1, :].max(-1).indices == now[:, :-1, :].max(-1).indices
        correct1 = final[:, :, :-1].max(-2).indices == now[:, :, :-1].max(-2).indices
        return (F.binary_cross_entropy_with_logits(logit0, correct0.float(), reduction='none').mean(-1)
                + F.binary_cross_entropy_with_logits(logit1, correct1.float(), reduction='none').mean(-1)) / 2.


class MethodAlignedLGLadder(LGLadder):
    """Same selected core plus one assignment per stage and confidence for earlier stages.

    head/self1/pair1 have one stage, hence no confidence. pair2 has 2/1 heads;
    pair6 has 6/5. Inference still returns final Tensor and computes no auxiliary
    scores/confidence. Small rungs are controlled deletions, not official models.
    """
    def __init__(self, template, arm, detach_features=True):
        super().__init__(template, arm, detach_features=detach_features)
        depth = max(1, len(self.layers))
        self.aux_assignment = nn.ModuleList(copy.deepcopy(template.log_assignment[:depth-1]))
        self.confidence = nn.ModuleList(StabilityConfidence(96) for _ in range(depth-1))

    def forward(self, desc0, desc1, xy0, xy1, hw0, hw1, *, return_training=False):
        from kornia.feature.lightglue import normalize_keypoints
        if (desc0.ndim != 3 or desc1.ndim != 3 or desc0.shape[0] != 1
                or desc1.shape[0] != 1 or desc0.shape[-1] != 64 or desc1.shape[-1] != 64
                or not desc0.shape[1] or not desc1.shape[1]):
            raise ValueError('Nonempty unpadded single-pair [1,N,64] required')
        if xy0.shape != desc0.shape[:2] + (2,) or xy1.shape != desc1.shape[:2] + (2,):
            raise ValueError('Keypoint/descriptor alignment changed')
        if return_training and not self.training:
            raise ValueError('Training output requires explicit train mode')
        if self.detach_features:
            desc0, desc1 = desc0.detach(), desc1.detach()
        a, b = self.input_proj(desc0), self.input_proj(desc1)
        stages = []
        if self.posenc is not None:
            ea = self.posenc(normalize_keypoints(xy0.detach(), xy0.new_tensor([[hw0[1], hw0[0]]])))
            eb = self.posenc(normalize_keypoints(xy1.detach(), xy1.new_tensor([[hw1[1], hw1[0]]])))
            if self.self_only is not None:
                a, b = self.self_only(a, ea), self.self_only(b, eb)
            for layer in self.layers:
                a, b = layer(a, b, ea, eb)
                if return_training:
                    stages.append((a, b))
        if return_training and not stages:
            stages.append((a, b))
        final = self.assignment(a, b)[0]
        if not return_training:
            return final
        return dict(log_assignment=final, stages=tuple(stages))

    def training_loss(self, output, labels, *, gamma=1.):
        if not self.training or not math.isfinite(gamma):
            raise ValueError('Train mode and finite layer gamma required')
        stages, final = output['stages'], output['log_assignment']
        if len(stages) != len(self.aux_assignment) + 1:
            raise ValueError('Training stages/registered heads differ')
        last, details = assignment_nll(final, labels)
        total, denominator = last, 1.
        confidence = final.new_zeros(())
        per_layer = []
        for index, (a, b) in enumerate(stages[:-1]):
            now = self.aux_assignment[index](a, b)[0]
            nll, _ = assignment_nll(now, labels)
            weight = gamma ** (len(stages) - index - 1) if gamma > 0 else index + 1
            total = total + weight * nll
            denominator += weight
            conf = self.confidence[index].loss(a, b, now, final).mean()
            confidence = confidence + conf / (len(stages) - 1)
            per_layer.append(nll.detach())
            del now
        assignment = total / denominator
        return dict(total=assignment + confidence, assignment=assignment,
                    confidence=confidence, last=last.detach(),
                    layer_assignment=tuple(per_layer) + (last.detach(),),
                    counts=details['counts'])
