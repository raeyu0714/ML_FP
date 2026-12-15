"""Frozen/unfrozen LG/Tiny matrix adapters; no training launcher lives here.

Unfrozen XFeat parameters are copied from the supplied, already-loaded
``xfeat.pt`` network. The original detector is external and fixed: LG callers
must pass its reference keypoints, so hard NMS/top-k never receives gradients.
"""
from __future__ import annotations

import copy
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from matcher_ladder import ARMS, LG_ARMS, TINY_ARMS, LGLadder, TinyLadder


FEATURE_STATES = ("frozen", "unfrozen")
EXTERNAL_REFERENCES = ("xfeat_mnn", "official_lg", "official_tiny_fixed_queries")
TRAINABLE_XFEAT_MODULES = (
    "skip1", "block1", "block2", "block3", "block4", "block5", "block_fusion",
)
FROZEN_XFEAT_MODULES = ("norm", "heatmap_head", "keypoint_head", "fine_matcher")


def matrix_cells():
    """Return the exact 8-rung × 2-feature-state training/eval matrix."""
    rows = []
    for arm in ARMS:
        for feature_state in FEATURE_STATES:
            targets = []
            if arm != "tiny_corr":
                targets.append("matcher")
            if feature_state == "unfrozen":
                targets.append("xfeat_backbone_fusion")
            rows.append({
                "cell_id": f"{arm}__{feature_state}",
                "arm": arm,
                "feature_state": feature_state,
                "optimizer_targets": targets,
                "optimizer_update": bool(targets),
                "detector_selection": "fixed original XFeat reference",
                "bn_policy": "eval mode; running buffers frozen",
            })
    return rows


def select_synthetic_cells(cell_ids=None):
    """Select real matrix adapters for a synthetic, no-optimizer invocation."""
    rows = matrix_cells()
    by_id = {row["cell_id"]: row for row in rows}
    zero_update = [row["cell_id"] for row in rows if not row["optimizer_update"]]
    expected_ids = {
        f"{arm}__{state}" for arm in ARMS for state in FEATURE_STATES
    }
    if (len(rows) != 16 or len(by_id) != 16 or set(by_id) != expected_ids
            or "tiny_corr__unfrozen" not in by_id
            or len(zero_update) != 1 or zero_update[0] != "tiny_corr__frozen"
            or by_id["tiny_corr__unfrozen"]["optimizer_targets"] != ["xfeat_backbone_fusion"]):
        raise AssertionError("Synthetic execution requires the fixed 16-cell/zero-update matrix")
    selected = list(by_id) if cell_ids is None else list(cell_ids)
    if not selected or len(selected) != len(set(selected)):
        raise ValueError("Synthetic cell selection must be nonempty and unique")
    unknown = sorted(set(selected) - set(by_id))
    if unknown:
        raise ValueError(f"Unknown synthetic matrix cells: {unknown}")
    return [by_id[cell_id] for cell_id in selected]


def matrix_contract():
    cells = matrix_cells()
    return {
        "contract_version": 1,
        "training_enabled": False,
        "status": "local_scaffold_only",
        "ladder_arms": list(ARMS),
        "feature_states": list(FEATURE_STATES),
        "cells": cells,
        "external_references": list(EXTERNAL_REFERENCES),
        "counts": {
            "ladder_cells": len(cells),
            "optimizer_cells": sum(row["optimizer_update"] for row in cells),
            "zero_update_cells": sum(not row["optimizer_update"] for row in cells),
            "pilot_evaluation_cells_per_seed": len(cells),
            "evaluation_endpoints_per_cell": 3,
            "catalogued_external_reference_labels_per_seed": len(EXTERNAL_REFERENCES),
            "catalogued_labels_per_seed": len(cells) + len(EXTERNAL_REFERENCES),
            "external_reference_evaluation_in_pilot": False,
        },
        "optimizer_budget": None,
        "model_seeds": None,
        "checkpoint_steps": None,
        "requires_astra_plan_before_training": True,
        "data_scope": {
            "existing_manifest_pairs": 1736,
            "dataset": "existing G2L MegaDepthX-derived training manifest",
            "official_tiny_training_images": 77659,
            "official_tiny_dataset_reproduction": False,
            "new_data_acquisition": False,
        },
        "unfrozen_scope": {
            "trainable_xfeat_modules": list(TRAINABLE_XFEAT_MODULES),
            "frozen_xfeat_modules": list(FROZEN_XFEAT_MODULES),
            "detector_selection": "separate original XFeat reference; fixed keypoints",
            "bn_policy": "eval mode; running buffers frozen",
            "lg_descriptor_sampler": "official XFeat bicubic grid_sample, align_corners=false, normalize twice",
            "tiny_corr_readout": "train mode exact full softmax + coordinate expectation",
            "deployment_cost_note": "LG needs the frozen reference detector and live descriptor network; count both in timing and memory",
        },
    }


class XFeatFeaturePath(nn.Module):
    """Live gradients through original XFeat blocks and fusion only.

    ``xfeat_net`` must already contain the original official ``xfeat.pt``
    initialization. The copy retains all weights, while only the dense
    descriptor path is trainable. Detector selection comes from the separate
    frozen original XFeat instance.
    """

    def __init__(self, xfeat_net: nn.Module):
        super().__init__()
        self.net = copy.deepcopy(xfeat_net)
        for parameter in self.net.parameters():
            parameter.requires_grad_(False)
        for name in TRAINABLE_XFEAT_MODULES:
            module = getattr(self.net, name, None)
            if not isinstance(module, nn.Module):
                raise ValueError(f"XFeat net is missing expected module {name!r}")
            for parameter in module.parameters():
                parameter.requires_grad_(True)
        self.eval()

    def train(self, mode: bool = True):
        # Autograd stays enabled for selected parameters, while BatchNorm
        # running buffers and all normalization/dropout policies stay fixed.
        super().train(False)
        self.net.eval()
        return self

    def forward(self, images):
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("Expected RGB/BGR float images shaped [B,3,H,W]")
        h, w = images.shape[-2:]
        if h < 32 or w < 32 or h % 32 or w % 32:
            raise ValueError("Images must already be resized to dimensions divisible by 32")

        # Match official XFeat/Tiny preprocessing: grayscale and InstanceNorm
        # are fixed; the copied conv blocks below retain their autograd graph.
        with torch.no_grad():
            gray = images.mean(dim=1, keepdim=True)
            gray = self.net.norm(gray)

        x1 = self.net.block1(gray)
        x2 = self.net.block2(x1 + self.net.skip1(gray))
        x3 = self.net.block3(x2)
        x4 = self.net.block4(x3)
        x5 = self.net.block5(x4)
        x4 = F.interpolate(x4, (x3.shape[-2], x3.shape[-1]), mode="bilinear")
        x5 = F.interpolate(x5, (x3.shape[-2], x3.shape[-1]), mode="bilinear")
        coarse = self.net.block_fusion(x3 + x4 + x5)
        # Official Tiny semantics: x2 is the stride-4 24-channel fine map;
        # fused descriptors are stride-8 / 64-channel coarse features.
        return x2, coarse

    def sparse_descriptors(self, images, fixed_xy):
        """Sample live descriptors at detached points from frozen XFeat NMS."""
        if fixed_xy.ndim != 3 or fixed_xy.shape[0] != images.shape[0] or fixed_xy.shape[-1] != 2:
            raise ValueError("fixed_xy must have shape [B,N,2]")
        if fixed_xy.requires_grad:
            raise ValueError("Detector/keypoint coordinates must stay detached")
        _, h8 = self(images)
        h, w = images.shape[-2:]
        descriptor_map = F.normalize(h8, dim=1)
        divisor = fixed_xy.new_tensor((w - 1, h - 1))
        grid = (2.0 * (fixed_xy / divisor) - 1.0).unsqueeze(-2).to(descriptor_map.dtype)
        sampled = F.grid_sample(descriptor_map, grid, mode="bicubic", align_corners=False)
        sampled = F.normalize(sampled.permute(0, 2, 3, 1).squeeze(-2), dim=-1)
        return sampled


class LadderMatrixCell(nn.Module):
    """One rung/state cell with explicit optimizer ownership.

    Frozen cells continue to consume the established detached feature cache.
    Unfrozen cells compute image features live. For LG, ``fixed_xy`` must come
    from the original frozen detector, isolating descriptor/backbone changes
    from hard non-differentiable keypoint reselection.
    """

    def __init__(self, arm: str, feature_state: str, matcher: nn.Module,
                 xfeat_net: nn.Module | None = None):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"Unknown ladder arm: {arm}")
        if feature_state not in FEATURE_STATES:
            raise ValueError(f"Unknown XFeat feature state: {feature_state}")
        expected_type = LGLadder if arm in LG_ARMS else TinyLadder
        if not isinstance(matcher, expected_type) or getattr(matcher, "arm", None) != arm:
            raise ValueError("Matcher type and rung must match the matrix cell")
        self.arm = arm
        self.feature_state = feature_state
        self.matcher = matcher
        self.xfeat_path = None
        if feature_state == "unfrozen":
            if xfeat_net is None:
                raise ValueError("Unfrozen cell requires the original initialized XFeat net")
            self.xfeat_path = XFeatFeaturePath(xfeat_net)
        elif xfeat_net is not None:
            raise ValueError("Frozen cells use cached features and must not copy XFeat")
        if hasattr(self.matcher, "detach_features"):
            self.matcher.detach_features = feature_state == "frozen"
        if arm == "tiny_corr" and any(p.requires_grad for p in self.matcher.parameters()):
            raise ValueError("tiny_corr has no trainable matcher parameters")
        if arm == "tiny_corr" and feature_state == "frozen" and self.optimizer_parameters():
            raise ValueError("Frozen tiny_corr is a zero-update evaluation/control cell")

    def optimizer_parameter_groups(self):
        groups = {}
        matcher = tuple(p for p in self.matcher.parameters() if p.requires_grad)
        if matcher:
            groups["matcher"] = matcher
        if self.xfeat_path is not None:
            xfeat = tuple(p for p in self.xfeat_path.parameters() if p.requires_grad)
            if xfeat:
                groups["xfeat_backbone_fusion"] = xfeat
        return groups

    def optimizer_parameters(self):
        return tuple(p for group in self.optimizer_parameter_groups().values() for p in group)

    def forward_cached(self, *features, **kwargs):
        if self.feature_state != "frozen":
            raise RuntimeError("Unfrozen cells may not consume detached feature-cache entries")
        return self.matcher(*features, **kwargs)

    def forward_lg(self, images, fixed_xy, *, return_training=False):
        if self.arm not in LG_ARMS or self.feature_state != "unfrozen":
            raise RuntimeError("forward_lg is only for unfrozen LG cells")
        if len(images) != 2 or len(fixed_xy) != 2:
            raise ValueError("Expected one image pair and its fixed reference keypoints")
        descriptions = []
        for image, points in zip(images, fixed_xy):
            if image.shape[0] != 1 or points.shape[0] != 1:
                raise ValueError("LG currently requires one unpadded pair")
            descriptions.append(self.xfeat_path.sparse_descriptors(image, points.detach()))
        hws = [tuple(map(int, image.shape[-2:])) for image in images]
        return self.matcher(descriptions[0], descriptions[1], fixed_xy[0].detach(),
                            fixed_xy[1].detach(), hws[0], hws[1],
                            **({'return_training': True} if return_training else {}))

    def forward_tiny(self, images, target_hw):
        if self.arm not in TINY_ARMS or self.feature_state != "unfrozen":
            raise RuntimeError("forward_tiny is only for unfrozen Tiny cells")
        if len(images) != 2 or images[0].shape != images[1].shape:
            raise ValueError("Tiny currently requires equal-sized image pairs")
        fine, coarse = self.xfeat_path(torch.cat(images, dim=0))
        fine0, fine1 = fine.chunk(2)
        coarse0, coarse1 = coarse.chunk(2)
        return self.matcher(coarse0, coarse1, fine0, fine1, target_hw)


def validate_matrix_catalog():
    """Cheap structural assertion used by bounded local review checks."""
    cells = matrix_cells()
    ids = [row["cell_id"] for row in cells]
    if len(cells) != 16 or len(set(ids)) != 16:
        raise AssertionError("Expected 16 unique ladder × feature-state cells")
    if sum(row["optimizer_update"] for row in cells) != 15:
        raise AssertionError("Expected only frozen tiny_corr to have zero updates")
    if sum(row["optimizer_update"] for row in cells if row["arm"] == "tiny_corr") != 1:
        raise AssertionError("Unfrozen tiny_corr must update XFeat through differentiable correlation")
    if len(cells) + len(EXTERNAL_REFERENCES) != 19:
        raise AssertionError("Expected 19 evaluation conditions per model seed")
    return True
