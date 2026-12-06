"""Raw-coordinate geometry and fixed, single-image region primitives.

Depth is camera-z; poses are camera-to-world. No EXIF rotation is performed.
Grid/raw conversion follows resize half-pixel centers, not a receptive-field claim.
"""
import numpy as np
import torch
from torch.nn import functional as F


def validate_camera(K, c2w):
    K, c2w = np.asarray(K, dtype=np.float64), np.asarray(c2w, dtype=np.float64)
    if K.shape != (3, 3) or c2w.shape != (4, 4) or not np.isfinite(K).all() or not np.isfinite(c2w).all():
        raise ValueError('Invalid camera shapes/values')
    if K[0, 0] <= 0 or K[1, 1] <= 0 or not np.allclose(K[2], [0, 0, 1]):
        raise ValueError('Expected pinhole intrinsics')
    R = c2w[:3, :3]
    if not np.allclose(c2w[3], [0, 0, 0, 1]) or not np.allclose(R.T @ R, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(R), 1, atol=1e-5):
        raise ValueError('Expected rigid camera-to-world transform')
    return K, c2w


def grid_to_raw(xy, grid_hw, raw_hw):
    xy = np.asarray(xy, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2 or min(*grid_hw, *raw_hw) <= 0:
        raise ValueError('Invalid coordinates or dimensions')
    return (xy + .5) * np.array(raw_hw[::-1]) / np.array(grid_hw[::-1]) - .5


def _sample(depth, xy):
    if depth.ndim != 2 or not depth.size:
        raise ValueError('Expected nonempty HxW camera-z depth')
    h, w = depth.shape
    valid = np.isfinite(xy).all(1) & (xy[:, 0] >= 0) & (xy[:, 0] <= w-1) & (xy[:, 1] >= 0) & (xy[:, 1] <= h-1)
    safe = np.nan_to_num(xy, nan=0, posinf=0, neginf=0)
    ij = np.rint(safe).clip([0, 0], [w-1, h-1]).astype(np.int64)
    z = np.asarray(depth[ij[:, 1], ij[:, 0]], dtype=np.float64)
    valid &= np.isfinite(z) & (z > 0)
    return np.where(valid, z, 0), valid


def project_visible(xy, depth_a, depth_b, K_a, K_b, pose_a, pose_b,
                    depth_tolerance=.1, cycle_radius=3., return_trace=False):
    """Forward depth test plus continuous-pixel reverse reprojection check.

    Invalid output coordinates are zero placeholders and MUST use returned mask.
    Target depths sampled nearest-neighbor; no interpolation across occlusions.
    """
    xy = np.asarray(xy, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError('Expected finite Nx2 raw pixels')
    if depth_tolerance <= 0 or cycle_radius <= 0:
        raise ValueError('Invalid tolerance')
    Ka, Pa = validate_camera(K_a, pose_a)
    Kb, Pb = validate_camera(K_b, pose_b)
    za, valid = _sample(depth_a, xy)
    source_valid = valid.copy()
    ray = np.linalg.solve(Ka, np.c_[xy, np.ones(len(xy))].T)
    ca = ray * za
    T = np.linalg.solve(Pb, Pa)
    cb = T[:3, :3] @ ca + T[:3, 3:4]
    pix = Kb @ cb
    uv = (pix[:2] / np.maximum(cb[2], 1e-12)).T
    zb, observed = _sample(depth_b, uv)
    h, w = depth_b.shape
    bounds = source_valid & (cb[2] > 1e-8) & np.isfinite(uv).all(1) & (uv[:,0]>=0) & (uv[:,0]<=w-1) & (uv[:,1]>=0) & (uv[:,1]<=h-1)
    valid &= observed & (cb[2] > 1e-8)
    target_valid = valid.copy()
    valid &= np.abs(zb - cb[2]) <= depth_tolerance * np.maximum(zb, 1e-12)
    depth_valid = valid.copy()
    reverse = np.linalg.solve(T, np.vstack((np.linalg.solve(Kb, np.c_[uv, np.ones(len(uv))].T) * zb, np.ones(len(uv)))))[:3]
    back = Ka @ reverse
    back_xy = (back[:2] / np.maximum(reverse[2], 1e-12)).T
    valid &= (reverse[2] > 1e-8) & (np.linalg.norm(back_xy - xy, axis=1) <= cycle_radius)
    if return_trace:
        # Independent arithmetic path adapted from legacy project_pair, SAME xy.
        world = Pa[:3,:3] @ ca + Pa[:3,3:4]
        inv = np.linalg.inv(Pb)
        old_camera = inv[:3,:3] @ world + inv[:3,3:4]
        old_pix = Kb @ old_camera
        old_uv = (old_pix[:2]/np.maximum(old_camera[2],1e-12)).T
        oz, ov = _sample(depth_b, old_uv)
        old_mask = source_valid & ov & (old_camera[2]>1e-6) & (np.abs(oz-old_camera[2])/np.maximum(np.maximum(oz,old_camera[2]),1e-6)<.1)
        common = bounds & np.isfinite(old_uv).all(1)
        trace = {'source_valid':source_valid.tolist(),'in_bounds':bounds.tolist(),
                 'target_depth_valid':target_valid.tolist(),'new_depth_valid':depth_valid.tolist(),
                 'cycle_valid':valid.tolist(),'legacy_depth_valid':old_mask.tolist(),
                 'legacy_new_depth_disagree':int(np.count_nonzero(old_mask != depth_valid)),
                 'projection_max_abs_difference_on_inbounds':float(np.max(np.abs(old_uv[common]-uv[common]))) if common.any() else None,
                 'projected_xy':np.where(bounds[:,None],uv,0).tolist(),
                 'cycle_error_on_depth_valid':np.linalg.norm(back_xy[depth_valid]-xy[depth_valid],axis=1).tolist()}
        return np.where(valid[:,None],uv,0.), valid, trace
    return np.where(valid[:, None], uv, 0.), valid


def footprint_visible(centers_raw, scale_hws, raw_hw, depth_a, depth_b,
                      K_a, K_b, pose_a, pose_b, threshold=.75):
    """3x3 per-scale footprint: out-of-image samples count as invalid.

    Returns all-scale pass and NxS coverage fractions. This measures visibility,
    not proof that independently pooled regions represent the same surface.
    """
    if not 0 < threshold <= 1 or not scale_hws or tuple(depth_a.shape) != tuple(raw_hw):
        raise ValueError('Invalid footprint contract')
    centers = np.asarray(centers_raw, dtype=np.float64)
    offsets = np.array([(x, y) for y in (-1, 0, 1) for x in (-1, 0, 1)])
    fractions = []
    for hw in scale_hws:
        if min(hw) <= 0:
            raise ValueError('Invalid feature shape')
        step = np.array(raw_hw[::-1]) / np.array(hw[::-1])
        xy = centers[:, None] + offsets[None] * step
        _, valid = project_visible(xy.reshape(-1, 2), depth_a, depth_b, K_a, K_b, pose_a, pose_b)
        fractions.append(valid.reshape(len(centers), 9).mean(1))
    values = np.stack(fractions, axis=1)
    return (values >= threshold).all(1), values


@torch.no_grad()
def select_regions(deep, count=16, radius=1):
    """Deterministic norm-score greedy NMS in a single frozen feature map.

    Baseline selector, not learned saliency. Tie-break is flattened raster order.
    Returns grid xy; no opposite view or geometry enters selection.
    """
    if deep.ndim != 3 or not torch.isfinite(deep).all() or count <= 0 or radius < 0:
        raise ValueError('Expected finite CxHxW and positive region budget')
    h, w = deep.shape[-2:]
    scores = deep.float().square().mean(0).flatten()
    order = torch.argsort(scores, descending=True, stable=True)
    blocked = torch.zeros((h, w), dtype=torch.bool, device=deep.device)
    selected = []
    for index in order.tolist():
        y, x = divmod(index, w)
        if blocked[y, x]:
            continue
        selected.append((x, y))
        blocked[max(0, y-radius):y+radius+1, max(0, x-radius):x+radius+1] = True
        if len(selected) == count:
            break
    return torch.tensor(selected, device=deep.device, dtype=torch.float32).reshape(-1, 2)


def pool_regions(features, centers_unit):
    """Per-scale 3x3 bilinear pool around unit [0,1] pixel-center locations.

    Border padding matches the frozen sampling contract. Caller projects stacked
    scale features; this function never changes learned parameters.
    """
    pooled = []
    for feature in features:
        if feature.ndim != 3 or centers_unit.ndim != 2 or centers_unit.shape[1] != 2:
            raise ValueError('Expected CxHxW and Kx2 centers')
        h, w = feature.shape[-2:]
        offsets = feature.new_tensor([(x/w, y/h) for y in (-1, 0, 1) for x in (-1, 0, 1)])
        grid = 2 * (centers_unit[:, None] + offsets[None]) - 1
        values = F.grid_sample(feature[None], grid[None], mode='bilinear', padding_mode='border', align_corners=False)
        pooled.append(values[0].mean(-1).T)
    return torch.cat(pooled, dim=-1)
